package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

type config struct {
	Vision           visionConfig `json:"vision,omitempty"`
	family           string
	DefaultPenalties *penaltyDefaults  `json:"default_penalties,omitempty"`
	DefaultSampling  *samplingDefaults `json:"default_sampling,omitempty"`
	DefaultTokens    int               `json:"max_tokens,omitempty"`
	BodyLimit        int64             `json:"max_request_bytes,omitempty"`
	AdaptiveVocab    bool              `json:"adaptive_vocab,omitempty"`
	DataDir          string            `json:"data_dir,omitempty"`
	Model            string            `json:"model_id"`
	Listen           string            `json:"listen"`
	Tokenizer        string            `json:"tokenizer_gguf,omitempty"`
	ProgressTimeout  int               `json:"progress_timeout_seconds,omitempty"`
	StartTimeout     int               `json:"startup_timeout_seconds,omitempty"`
	Engine           engineConfig      `json:"engine"`
}

func loadConfig(path string) (config, error) { return readConfig(path, false) }
func readConfig(path string, forLocalAI bool) (config, error) {
	var c config
	path, err := filepath.Abs(path)
	if err != nil {
		return c, err
	}
	f, err := os.Open(path)
	if err != nil {
		return c, err
	}
	defer f.Close()
	d := json.NewDecoder(io.LimitReader(f, 1<<20))
	d.DisallowUnknownFields()
	if err := d.Decode(&c); err != nil {
		return c, err
	}
	if d.Decode(new(any)) != io.EOF {
		return c, errors.New("expected one configuration object")
	}
	if (!forLocalAI && c.Model == "") || c.Engine.Executable == "" {
		return c, errors.New("model_id and engine.executable are required")
	}
	if c.DefaultPenalties != nil {
		var req chatRequest
		c.DefaultPenalties.apply(&req)
		if req.RepeatPenalty != nil && *req.RepeatPenalty == 0 {
			return c, errors.New("default_penalties: repeat_penalty must be positive")
		}
		if err := req.validateSampling(); err != nil {
			return c, fmt.Errorf("default_penalties: %w", err)
		}
	}
	if err := c.DefaultSampling.validate(false); err != nil {
		return c, fmt.Errorf("default_sampling: %w", err)
	}
	if c.Listen == "" {
		c.Listen = "127.0.0.1:8080"
	}
	host, _, err := net.SplitHostPort(c.Listen)
	if err != nil || net.ParseIP(host) == nil || !net.ParseIP(host).IsLoopback() {
		return c, errors.New("listen must use a loopback IP, such as 127.0.0.1:8080")
	}
	if c.DataDir != "" && c.DataDir != "-" {
		c.DataDir = resolve(filepath.Dir(path), c.DataDir)
	}
	c.Engine.Dir = resolve(filepath.Dir(path), c.Engine.Dir)
	if strings.ContainsRune(c.Engine.Executable, os.PathSeparator) || strings.ContainsAny(c.Engine.Executable, "/\\") {
		c.Engine.Executable = resolve(c.Engine.Dir, c.Engine.Executable)
	}
	if c.Vision.MMProj != "" {
		c.Vision.MMProj = resolve(c.Engine.Dir, c.Vision.MMProj)
	}
	if strings.ContainsRune(c.Vision.Executable, os.PathSeparator) {
		c.Vision.Executable = resolve(c.Engine.Dir, c.Vision.Executable)
	}
	if c.Tokenizer != "" {
		c.Tokenizer = resolve(filepath.Dir(path), c.Tokenizer)
	} else {
		for i, arg := range c.Engine.Args {
			if arg == "--model" && i+1 < len(c.Engine.Args) {
				c.Tokenizer = resolve(c.Engine.Dir, c.Engine.Args[i+1])
			}
		}
	}
	if !forLocalAI && c.Tokenizer == "" {
		return c, errors.New("provide tokenizer_gguf or engine.args with --model PATH")
	}
	if c.DefaultTokens < 0 || c.BodyLimit < 0 {
		return c, errors.New("invalid max_tokens or max_request_bytes")
	}
	if c.ProgressTimeout < 0 || c.ProgressTimeout > 86400 {
		return c, errors.New("progress_timeout_seconds must be between 0 and 86400")
	}
	if c.StartTimeout == 0 {
		c.StartTimeout = 1800
	}
	if c.StartTimeout < 1 || c.StartTimeout > 86400 {
		return c, errors.New("startup_timeout_seconds must be between 1 and 86400")
	}
	return c, nil
}

func resolve(base, path string) string {
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(base, path)
}

func run(path string, check bool) error {
	c, err := loadConfig(path)
	if err != nil {
		return err
	}
	m, err := readTokenizerMetadata(c.Tokenizer)
	if err != nil {
		return fmt.Errorf("read tokenizer from %s: %w", c.Tokenizer, err)
	}
	tok, err := newTokenizer(m)
	if err != nil {
		return err
	}
	if check {
		fmt.Printf("%s tokenizer loaded from %s (%d tokens)\n", m.pre, c.Tokenizer, len(tok.pieces))
		return nil
	}

	listener, err := net.Listen("tcp", c.Listen)
	if err != nil {
		return err
	}
	defer listener.Close()
	signals, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignals()
	loaded, err := launch(signals, c, m, tok)
	if err != nil {
		return err
	}
	defer loaded.close()
	a := loaded.api
	e := a.engine
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(errUnavailable)

	srv := &http.Server{
		Handler: a.routes(), ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 30 * time.Second,
		IdleTimeout: 90 * time.Second, BaseContext: func(net.Listener) context.Context { return ctx },
	}
	served := make(chan error, 1)
	go func() { served <- srv.Serve(listener) }()
	log.Printf("serving %s at http://%s/v1 (context %d)", c.Model, listener.Addr(), e.maxContext)
	var exitErr error
	select {
	case exitErr = <-served:
	case <-e.done:
		exitErr = fmt.Errorf("%w: %v\n%s", errEngineExit, e.waitErr, e.log.text())
	case <-signals.Done():
	}
	// Keep connected clients alive long enough for their handlers to report shutdown.
	cancel(errUnavailable)
	grace, end := context.WithTimeout(context.Background(), 25*time.Second)
	defer end()
	if err := srv.Shutdown(grace); err != nil {
		_ = srv.Close()
		return errors.Join(exitErr, err)
	}
	return exitErr
}

func main() {
	path := flag.String("config", "config.json", "JSON service configuration")
	check := flag.Bool("check-config", false, "check configuration and read the GGUF tokenizer")
	address := flag.String("addr", "", "LocalAI gRPC loopback address")
	flag.Parse()
	if *address != "" {
		if err := serveBackend(*address, *path); err != nil {
			log.Fatal(err)
		}
		return
	}
	for attempt := 0; ; attempt++ {
		err := run(*path, *check)
		if err == nil {
			return
		}
		if !errors.Is(err, errEngineExit) || attempt >= 3 {
			log.Fatal(err)
		}
		log.Printf("%v; restarting engine", err)
		time.Sleep(time.Second << attempt)
	}
}
