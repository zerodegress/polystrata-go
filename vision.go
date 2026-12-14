package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

var errImageInput = errors.New("invalid image input")

const defaultVisionIdle = 120 * time.Second

type visionConfig struct {
	Executable string   `json:"executable,omitempty"`
	MMProj     string   `json:"mmproj,omitempty"`
	Args       []string `json:"args,omitempty"`
	Limit      int      `json:"limit_images,omitempty"`
	disabled   bool
}

type contentPart struct {
	text, source string
	image        bool
	rows         int
}

type visionEncoder struct {
	mu          sync.Mutex
	cfg         visionConfig
	timeout     time.Duration
	idleTimeout time.Duration
	cmd         *exec.Cmd
	in          io.WriteCloser
	out         *bufio.Reader
	idleTimer   *time.Timer
	closed      bool
}

func newVisionEncoder(cfg visionConfig, timeout time.Duration) *visionEncoder {
	if timeout <= 0 {
		timeout = defaultProgressTimeout
	}
	return &visionEncoder{cfg: cfg, timeout: timeout, idleTimeout: defaultVisionIdle}
}

func visionTempDir() (string, error) {
	if runtime.GOOS == "linux" {
		if info, err := os.Stat("/dev/shm"); err == nil && info.IsDir() {
			if dir, err := os.MkdirTemp("/dev/shm", "polystrata-"); err == nil {
				return dir, nil
			}
		}
	}
	return os.MkdirTemp("", "polystrata-")
}

func (v *visionEncoder) start(ctx context.Context) error {
	if v.cmd != nil {
		return nil
	}
	args := append([]string{"--mmproj", v.cfg.MMProj}, v.cfg.Args...)
	cmd := exec.Command(v.cfg.Executable, args...)
	in, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		in.Close()
		return err
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		in.Close()
		return err
	}
	r := bufio.NewReader(stdout)
	readyCh := make(chan string, 1)
	errCh := make(chan error, 1)
	go func() {
		line, err := r.ReadString('\n')
		if err != nil {
			errCh <- err
			return
		}
		readyCh <- line
	}()
	timer := time.NewTimer(v.timeout)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return ctx.Err()
	case <-timer.C:
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return errors.New("vision encoder timed out before READY")
	case err := <-errCh:
		_ = cmd.Wait()
		return fmt.Errorf("vision encoder: %w: %.512s", err, stderr.String())
	case line := <-readyCh:
		if !strings.HasPrefix(line, "READY ") {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			return fmt.Errorf("invalid vision encoder response: %.512s", line)
		}
	}
	v.cmd = cmd
	v.in = in
	v.out = r
	return nil
}

func (v *visionEncoder) stopLocked() {
	if v.idleTimer != nil {
		v.idleTimer.Stop()
		v.idleTimer = nil
	}
	if v.cmd == nil {
		return
	}
	if v.in != nil {
		_, _ = io.WriteString(v.in, "QUIT\n")
		_ = v.in.Close()
	}
	done := make(chan error, 1)
	go func(c *exec.Cmd) { done <- c.Wait() }(v.cmd)
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		_ = v.cmd.Process.Kill()
		<-done
	}
	v.cmd = nil
	v.in = nil
	v.out = nil
}

func (v *visionEncoder) close() {
	if v == nil {
		return
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.closed = true
	v.stopLocked()
}

func (v *visionEncoder) resetIdleLocked() {
	if v.idleTimeout <= 0 {
		return
	}
	if v.idleTimer != nil {
		v.idleTimer.Stop()
	}
	v.idleTimer = time.AfterFunc(v.idleTimeout, func() {
		v.mu.Lock()
		defer v.mu.Unlock()
		v.stopLocked()
	})
}

func (v *visionEncoder) encodeOne(ctx context.Context, imgPath, recPath string) (string, error) {
	if err := v.start(ctx); err != nil {
		return "", err
	}
	if _, err := fmt.Fprintf(v.in, "ENC %s %s\n", imgPath, recPath); err != nil {
		v.stopLocked()
		if err := v.start(ctx); err != nil {
			return "", err
		}
		if _, err := fmt.Fprintf(v.in, "ENC %s %s\n", imgPath, recPath); err != nil {
			v.stopLocked()
			return "", err
		}
	}
	type readRes struct {
		line string
		err  error
	}
	ch := make(chan readRes, 1)
	go func(r *bufio.Reader) {
		line, err := r.ReadString('\n')
		ch <- readRes{line, err}
	}(v.out)
	timer := time.NewTimer(v.timeout)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		v.stopLocked()
		return "", ctx.Err()
	case <-timer.C:
		v.stopLocked()
		return "", errors.New("vision encoder timed out")
	case res := <-ch:
		if res.err != nil {
			v.stopLocked()
			return "", fmt.Errorf("vision encoder: %w", res.err)
		}
		return strings.TrimSpace(res.line), nil
	}
}

func imageBytes(source string) ([]byte, error) {
	source = strings.TrimSpace(source)
	if strings.HasPrefix(source, "data:") {
		header, data, ok := strings.Cut(source, ",")
		if !ok || !strings.HasPrefix(header, "data:image/") || !strings.HasSuffix(header, ";base64") {
			return nil, fmt.Errorf("%w: expected a base64 image data URL", errImageInput)
		}
		source = data
	}
	data, err := base64.StdEncoding.DecodeString(source)
	if err != nil || len(data) == 0 {
		return nil, fmt.Errorf("%w: expected an inline base64 image", errImageInput)
	}
	return data, nil
}

func (a *api) visionEncoder() *visionEncoder {
	a.visionOnce.Do(func() {
		timeout := defaultProgressTimeout
		if a.engine != nil && a.engine.progressTimeout > 0 {
			timeout = a.engine.progressTimeout
		}
		a.visionEnc = newVisionEncoder(a.vision, timeout)
	})
	return a.visionEnc
}

func (a *api) encodeImages(ctx context.Context, r *chatRequest, limit int) (func(), error) {
	var images []*contentPart
	for _, m := range r.Messages {
		for i := range m.parts {
			if m.parts[i].image {
				images = append(images, &m.parts[i])
			}
		}
	}
	if len(images) == 0 {
		return func() {}, nil
	}
	v := a.vision
	if v.disabled || v.MMProj == "" || v.Executable == "" {
		return nil, fmt.Errorf("%w: image input requires an enabled vision encoder and projector", errImageInput)
	}
	if v.Limit > 0 && len(images) > v.Limit {
		return nil, fmt.Errorf("%w: too many images", errImageInput)
	}
	dir, err := visionTempDir()
	if err != nil {
		return nil, err
	}
	if strings.ContainsAny(dir, " \t\r\n=") {
		os.RemoveAll(dir)
		return nil, errors.New("GENI requires a temporary path without whitespace or equals signs")
	}
	cleanup := func() { os.RemoveAll(dir) }
	success := false
	defer func() {
		if !success {
			cleanup()
		}
	}()

	enc := a.visionEncoder()
	enc.mu.Lock()
	defer enc.mu.Unlock()
	if enc.closed {
		return nil, errUnavailable
	}
	defer enc.resetIdleLocked()

	records := make([]string, len(images))
	for i, part := range images {
		data, err := imageBytes(part.source)
		if err != nil {
			return nil, err
		}
		imgPath := filepath.Join(dir, fmt.Sprintf("image%d", i))
		if err = os.WriteFile(imgPath, data, 0600); err != nil {
			return nil, err
		}
		recPath := filepath.Join(dir, fmt.Sprintf("record%d", i))
		line, err := enc.encodeOne(ctx, imgPath, recPath)
		if err != nil {
			return nil, err
		}
		if strings.HasPrefix(line, "ERR ") {
			return nil, fmt.Errorf("%w: %.512s", errImageInput, line)
		}
		var rows int
		if _, err := fmt.Sscanf(line, "OK %d", &rows); err != nil || rows < 1 {
			return nil, fmt.Errorf("vision encoder: %.512s", line)
		}
		if rows > limit {
			return nil, errPromptTooLong
		}
		limit -= rows
		part.rows = rows
		records[i] = recPath
	}

	if len(images) == 1 {
		if err := validateRecord(records[0], images[0].rows); err != nil {
			return nil, err
		}
		r.pictureFile = records[0]
		success = true
		return cleanup, nil
	}

	r.pictureFile = filepath.Join(dir, "embeddings")
	out, err := os.Create(r.pictureFile)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	for i, recPath := range records {
		if err = appendRecord(out, recPath, images[i].rows); err != nil {
			return nil, err
		}
	}
	success = true
	return cleanup, nil
}

func validateRecord(path string, rows int) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = readRecordHeader(f, rows)
	return err
}

func readRecordHeader(f *os.File, rows int) ([20]byte, error) {
	var h [20]byte
	if _, err := io.ReadFull(f, h[:]); err != nil {
		return h, err
	}
	n := int64(binary.LittleEndian.Uint32(h[4:8]))
	w := int64(binary.LittleEndian.Uint32(h[16:]))
	st, err := f.Stat()
	if err != nil {
		return h, err
	}
	if !bytes.Equal(h[:4], []byte("SVE1")) || n != int64(rows) || n > 1<<20 || w == 0 || int64(binary.LittleEndian.Uint32(h[8:12]))*int64(binary.LittleEndian.Uint32(h[12:16])) != n || st.Size() != 20+n*w*4 {
		return h, errors.New("invalid vision embedding record")
	}
	return h, nil
}

func appendRecord(out io.Writer, path string, rows int) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h, err := readRecordHeader(f, rows)
	if err != nil {
		return err
	}
	if _, err = out.Write(h[:]); err != nil {
		return err
	}
	_, err = io.Copy(out, f)
	return err
}
