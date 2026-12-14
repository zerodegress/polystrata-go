package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	errStalled     = errors.New("strata-poly stopped making progress")
	errQueueFull   = errors.New("inference queue is full")
	errUnavailable = errors.New("inference engine is unavailable")
)

const stopTimeout = 15 * time.Second
const defaultProgressTimeout = 300 * time.Second

type engineConfig struct {
	Executable   string   `json:"executable"`
	Args         []string `json:"args"`
	Dir          string   `json:"cwd,omitempty"`
	profileLease *os.File
	frequency    *tokenFrequency
}

type eventKind uint8

const (
	evLine eventKind = iota
	evToken
	evBadToken
)

type engineEvent struct {
	kind eventKind
	id   int
	line string
}

type engine struct {
	cmd             *exec.Cmd
	in              *os.File
	out             *os.File
	events          chan engineEvent
	lifetime        chan struct{}
	done            chan struct{}
	lane            chan struct{}
	queue           chan struct{}
	stopOnce        sync.Once
	maxContext      int
	progressTimeout time.Duration
	stopGrace       time.Duration
	stalled         atomic.Bool
	frequency       *tokenFrequency
	lastCompletion  atomic.Pointer[completionMetrics]
	waitErr         error
	readErr         error
	log             *engineLog
}

type engineLog struct {
	mu   sync.Mutex
	tail []byte
}

func (l *engineLog) Write(b []byte) (int, error) {
	l.mu.Lock()
	l.tail = append(l.tail, b...)
	if len(l.tail) > 4096 {
		n := copy(l.tail, l.tail[len(l.tail)-4096:])
		l.tail = l.tail[:n]
	}
	l.mu.Unlock()
	return os.Stderr.Write(b)
}

func (l *engineLog) text() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return strings.TrimSpace(string(l.tail))
}

func startEngine(ctx context.Context, cfg engineConfig) (*engine, error) {
	args := append([]string(nil), cfg.Args...)
	hasServe := false
	for _, arg := range args {
		hasServe = hasServe || arg == "--serve"
	}
	if !hasServe {
		args = append(args, "--serve")
	}
	cmd := exec.Command(cfg.Executable, args...)
	cmd.Dir = cfg.Dir
	if cfg.profileLease != nil {
		cmd.ExtraFiles = []*os.File{cfg.profileLease}
	}
	stderr := &engineLog{}
	cmd.Stderr = stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, writer, err := os.Pipe()
	if err != nil {
		in.Close()
		return nil, err
	}
	cmd.Stdout = writer
	err = cmd.Start()
	writer.Close()
	if err != nil {
		in.Close()
		out.Close()
		return nil, err
	}

	e := &engine{
		cmd: cmd, frequency: cfg.frequency, in: in.(*os.File), out: out, events: make(chan engineEvent, 128),
		lifetime: make(chan struct{}), done: make(chan struct{}),
		progressTimeout: defaultProgressTimeout, stopGrace: stopTimeout,
		lane: make(chan struct{}, 1), queue: make(chan struct{}, 17), log: stderr,
	}
	go func() {
		e.waitErr = cmd.Wait()
		close(e.done)
	}()
	go e.readLines()
	if err := e.waitReady(ctx); err != nil {
		e.kill()
		<-e.done
		return nil, fmt.Errorf("start strata-poly: %w (process: %v)\n%s", err, e.waitErr, stderr.text())
	}
	return e, nil
}

func parseTokenBytes(b []byte) (int, bool) {
	if len(b) < 3 || b[0] != 'T' || b[1] != ' ' {
		return 0, false
	}
	i := 2
	for i < len(b) && b[i] == ' ' {
		i++
	}
	if i == len(b) {
		return 0, false
	}
	neg := false
	if b[i] == '-' {
		neg = true
		i++
	}
	if i == len(b) {
		return 0, false
	}
	n := 0
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			for ; i < len(b); i++ {
				if b[i] != ' ' && b[i] != '\r' {
					return 0, false
				}
			}
			break
		}
		n = n*10 + int(c-'0')
	}
	if neg {
		n = -n
	}
	return n, true
}

func (e *engine) readLines() {
	defer close(e.events)
	s := bufio.NewScanner(e.out)
	s.Buffer(make([]byte, 8192), 1<<20)
	for s.Scan() {
		b := s.Bytes()
		var ev engineEvent
		if len(b) >= 2 && b[0] == 'T' && (b[1] == ' ' || b[1] == '\t') {
			if id, ok := parseTokenBytes(b); ok {
				ev = engineEvent{kind: evToken, id: id}
			} else {
				ev = engineEvent{kind: evBadToken, line: string(b)}
			}
		} else {
			ev = engineEvent{kind: evLine, line: string(b)}
		}
		select {
		case e.events <- ev:
		case <-e.lifetime:
			return
		}
	}
	e.readErr = s.Err()
}

func (e *engine) waitReady(ctx context.Context) error {
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case ev, ok := <-e.events:
			if !ok {
				if e.readErr != nil {
					return e.readErr
				}
				return errors.New("engine closed stdout before READY")
			}
			line := ev.line
			switch fields := strings.Fields(line); {
			case len(fields) >= 3 && fields[0] == "READY" && fields[2] == "stop":
				n, err := strconv.Atoi(fields[1])
				if err != nil || n < 1 {
					return fmt.Errorf("invalid context in %q", line)
				}
				e.maxContext = n
				return nil
			case strings.HasPrefix(line, "ERR "):
				return errors.New(line)
			}
		}
	}
}

func (e *engine) healthy() bool {
	if e.stalled.Load() {
		return false
	}
	select {
	case <-e.done:
		return false
	case <-e.lifetime:
		return false
	default:
		return true
	}
}

func (e *engine) kill() {
	e.stopOnce.Do(func() {
		close(e.lifetime)
		e.cmd.Process.Kill()
		e.out.Close()
	})
}

func (e *engine) send(command string) error {
	if err := e.in.SetWriteDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return err
	}
	_, err := io.WriteString(e.in, command)
	return err
}

func (e *engine) sendBytes(command []byte) error {
	if err := e.in.SetWriteDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return err
	}
	_, err := e.in.Write(command)
	return err
}

func (e *engine) close() {
	timer := time.NewTimer(stopTimeout)
	defer timer.Stop()
	select {
	case <-e.done:
	case e.lane <- struct{}{}:
		_ = e.send("QUIT\n")
		select {
		case <-e.done:
		case <-timer.C:
		}
	case <-timer.C:
	}
	e.kill()
	<-e.done
}

type generationResult struct {
	promptTokens int
	tokens       int
	finish       string
}

// Count reading, waiting and generating requests against the same capacity.
func (e *engine) admit() error {
	if !e.healthy() {
		return errUnavailable
	}
	select {
	case e.queue <- struct{}{}:
		return nil
	default:
		return errQueueFull
	}
}

// Only the request that owns the engine allocates BPE workspace.
func (e *engine) acquire(ctx context.Context) error {
	select {
	case e.lane <- struct{}{}:
		if err := ctx.Err(); err != nil {
			<-e.lane
			return err
		}
		if !e.healthy() {
			<-e.lane
			return errUnavailable
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-e.done:
		return errUnavailable
	case <-e.lifetime:
		return errUnavailable
	}
}

// The caller owns the lane until DONE, ERR or engine termination.
func (e *engine) generate(ctx context.Context, command string, onToken func(int) (bool, error)) (generationResult, error) {
	return e.generateBytes(ctx, []byte(command), onToken)
}

func (e *engine) generateBytes(ctx context.Context, command []byte, onToken func(int) (bool, error)) (generationResult, error) {
	var result generationResult
	var pending map[int]uint64
	if e.frequency != nil {
		pending = make(map[int]uint64)
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if err := e.sendBytes(command); err != nil {
		e.kill()
		return result, fmt.Errorf("send GEN: %w", err)
	}

	progress := time.NewTimer(e.progressTimeout)
	defer progress.Stop()
	progressDeadline := progress.C
	lastReset := time.Now()
	resetEvery := min(time.Second, e.progressTimeout/4)
	resetProgress := func() {
		now := time.Now()
		if now.Sub(lastReset) >= resetEvery {
			progress.Reset(e.progressTimeout)
			lastReset = now
		}
	}
	prefilled := -1
	requestDone := ctx.Done()
	var stopDeadline <-chan time.Time
	var stopTimer *time.Timer
	var requestErr error
	stop := func(err error) error {
		if stopTimer != nil {
			return nil
		}
		progress.Stop()
		progressDeadline = nil
		requestDone, requestErr = nil, err
		if err := e.send("STOP\n"); err != nil {
			e.kill()
			return err
		}
		stopTimer = time.NewTimer(e.stopGrace)
		stopDeadline = stopTimer.C
		return nil
	}
	defer func() {
		if stopTimer != nil {
			stopTimer.Stop()
		}
	}()
	for {
		select {
		case <-progressDeadline:
			e.stalled.Store(true)
			if err := stop(errStalled); err != nil {
				return result, errors.Join(errStalled, err)
			}
		case <-requestDone:
			if err := stop(ctx.Err()); err != nil {
				return result, err
			}
		case <-stopDeadline:
			e.kill()
			return result, errors.Join(requestErr, errors.New("strata-poly did not finish after STOP"))
		case ev, ok := <-e.events:
			if !ok {
				e.kill()
				return result, errors.Join(requestErr, errUnavailable, e.readErr)
			}
			switch ev.kind {
			case evToken:
				if stopTimer != nil {
					continue
				}
				resetProgress()
				if pending != nil {
					e.frequency.track(pending, ev.id)
				}
				if stopped, err := onToken(ev.id); stopped || err != nil {
					if err := stop(err); err != nil {
						return result, err
					}
				}
				continue
			case evBadToken:
				if stopTimer != nil {
					continue
				}
				e.kill()
				return result, fmt.Errorf("invalid token event %q", ev.line)
			}
			line := ev.line
			fields := strings.Fields(line)
			if len(fields) == 0 {
				continue
			}
			switch fields[0] {
			case "RESUME", "PP":
				if len(fields) >= 2 && stopTimer == nil {
					if n, err := strconv.Atoi(fields[1]); err == nil && n > prefilled {
						prefilled = n
						resetProgress()
					}
				}
			case "DONE":
				if len(fields) < 6 {
					e.kill()
					return result, fmt.Errorf("invalid completion event %q", line)
				}
				n, err := strconv.Atoi(fields[1])
				if err != nil || n < 0 {
					e.kill()
					return result, fmt.Errorf("invalid completion event %q", line)
				}
				prompt, err := strconv.Atoi(fields[2])
				if err != nil || prompt < 0 {
					e.kill()
					return result, fmt.Errorf("invalid prompt token count in %q", line)
				}
				e.lastCompletion.Store(parseCompletionMetrics(fields, n))
				if pending != nil && requestErr == nil {
					e.frequency.commit(pending)
				}
				finish := "stop"
				if fields[5] == "length" && stopTimer == nil {
					finish = "length"
				}
				e.stalled.Store(false)
				return generationResult{promptTokens: prompt, tokens: n, finish: finish}, requestErr
			case "ERR":
				e.stalled.Store(false)
				log.Printf("strata-poly: %s", line)
				if requestErr != nil {
					return result, requestErr
				}
				return result, fmt.Errorf("engine rejected generation: %s", strings.TrimSpace(strings.TrimPrefix(line, "ERR")))
			}
		case <-e.lifetime:
			return result, errUnavailable
		}
	}
}
