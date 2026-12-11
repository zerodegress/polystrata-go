package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type chatMessage struct {
	Role      string `json:"role"`
	Content   string `json:"content"`
	Reasoning string `json:"reasoning_content,omitempty"`
}

type stopSequences []string

func (s *stopSequences) UnmarshalJSON(raw []byte) error {
	if len(raw) > 0 && raw[0] == '"' {
		var one string
		if err := json.Unmarshal(raw, &one); err != nil {
			return err
		}
		*s = []string{one}
		return nil
	}
	return json.Unmarshal(raw, (*[]string)(s))
}

type chatRequest struct {
	Model               string        `json:"model"`
	Messages            []chatMessage `json:"messages"`
	Stream              bool          `json:"stream"`
	MaxTokens           *int          `json:"max_tokens"`
	MaxCompletionTokens *int          `json:"max_completion_tokens"`
	Temperature         *float64      `json:"temperature"`
	TopP                *float64      `json:"top_p"`
	FrequencyPenalty    *float64      `json:"frequency_penalty"`
	PresencePenalty     *float64      `json:"presence_penalty"`
	Seed                *uint64       `json:"seed"`
	Stop                stopSequences `json:"stop"`
	N                   *int          `json:"n"`
	Effort              string        `json:"reasoning_effort"`
	User                string        `json:"user"`
	StreamOptions       struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
}

func (r *chatRequest) validate(model string) error {
	if r.Model != model {
		return errors.New("model is required and must match the loaded model")
	}
	if len(r.Messages) == 0 {
		return errors.New("messages must contain at least one turn")
	}
	if r.Messages[len(r.Messages)-1].Role != "user" {
		return errors.New("the last message must have role user")
	}
	for _, m := range r.Messages {
		switch m.Role {
		case "user", "system", "developer", "assistant":
		default:
			return fmt.Errorf("unsupported message role %q", m.Role)
		}
		if m.Reasoning != "" && m.Role != "assistant" {
			return errors.New("reasoning_content requires an assistant message")
		}
	}
	if r.N != nil && *r.N != 1 {
		return errors.New("n must equal 1")
	}
	if r.MaxTokens != nil && r.MaxCompletionTokens != nil {
		return errors.New("provide only max_tokens or max_completion_tokens")
	}
	if r.MaxCompletionTokens != nil {
		r.MaxTokens = r.MaxCompletionTokens
		r.MaxCompletionTokens = nil
	}
	if r.MaxTokens != nil && *r.MaxTokens < 1 {
		return errors.New("generation budget must be positive")
	}
	if r.Effort == "" {
		r.Effort = "off"
	}
	switch r.Effort {
	case "off", "low", "high", "xhigh":
	default:
		return errors.New("reasoning_effort must be off, low, high, or xhigh")
	}
	if len(r.Stop) > 4 {
		return errors.New("stop supports at most four sequences")
	}
	for _, stop := range r.Stop {
		if stop == "" || len(stop) > 1024 {
			return errors.New("stop sequences must contain 1–1024 bytes")
		}
	}
	for _, param := range r.sampling() {
		if param.value != nil && (*param.value < param.min || *param.value > param.max) {
			return fmt.Errorf("%s must be between %g and %g", param.api, param.min, param.max)
		}
	}
	return nil
}

type samplingParam struct {
	api, native string
	value       *float64
	min, max    float64
}

func (r *chatRequest) sampling() []samplingParam {
	return []samplingParam{
		{"temperature", "temperature", r.Temperature, 0, 2},
		{"top_p", "top_p", r.TopP, 0, 1},
		{"frequency_penalty", "penalty_freq", r.FrequencyPenalty, -2, 2},
		{"presence_penalty", "penalty_present", r.PresencePenalty, -2, 2},
	}
}

func (r *chatRequest) command(ids []int, n int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "GEN %d", n)
	for _, param := range r.sampling() {
		if param.value != nil {
			fmt.Fprintf(&b, " %s=%s", param.native, strconv.FormatFloat(*param.value, 'g', -1, 64))
		}
	}
	if (r.FrequencyPenalty != nil && *r.FrequencyPenalty != 0) ||
		(r.PresencePenalty != nil && *r.PresencePenalty != 0) {
		b.WriteString(" penalty_last_n=64")
	}
	if r.Seed != nil {
		fmt.Fprintf(&b, " seed=%d", *r.Seed)
	}
	b.WriteByte(' ')
	for i, id := range ids {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(id))
	}
	b.WriteByte('\n')
	return b.String()
}

type usage struct {
	Prompt     int `json:"prompt_tokens"`
	Completion int `json:"completion_tokens"`
	Total      int `json:"total_tokens"`
}

type chunkDelta struct {
	Role      string `json:"role,omitempty"`
	Content   string `json:"content,omitempty"`
	Reasoning string `json:"reasoning_content,omitempty"`
}

type chatChoice struct {
	Index   int          `json:"index"`
	Message *chatMessage `json:"message,omitempty"`
	Delta   *chunkDelta  `json:"delta,omitempty"`
	Finish  *string      `json:"finish_reason"`
}

type response struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
	Usage   *usage       `json:"usage,omitempty"`
}

type api struct {
	model  string
	engine *engine
	tok    *qwenTokenizer
	nextID atomic.Uint64
}

func (a *api) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		if !a.engine.healthy() {
			sendError(w, http.StatusServiceUnavailable, "engine_unavailable", errUnavailable)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "context_size": a.engine.maxContext})
	})
	mux.HandleFunc("GET /stats", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"model": a.model, "last_completion": a.engine.lastCompletion.Load()})
	})
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{
			"object": "list", "data": []map[string]any{{"id": a.model, "object": "model", "owned_by": "local"}},
		})
	})
	mux.HandleFunc("POST /v1/chat/completions", a.chat)
	return mux
}

func writeJSON(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(data)
}

func sendError(w http.ResponseWriter, status int, kind string, err error) {
	writeJSON(w, status, map[string]any{"error": map[string]string{"message": err.Error(), "type": kind}})
}

func (a *api) chat(w http.ResponseWriter, req *http.Request) {
	ctx := req.Context()
	stream := &eventStream{w: w, control: http.NewResponseController(w)}
	if err := a.engine.admit(); err != nil {
		a.chatError(w, stream, ctx, err)
		return
	}
	defer func() { <-a.engine.queue }()
	var input chatRequest
	d := json.NewDecoder(http.MaxBytesReader(w, req.Body, 1<<20))
	d.DisallowUnknownFields()
	if err := d.Decode(&input); err != nil {
		sendError(w, http.StatusBadRequest, "invalid_request_error", err)
		return
	}
	if d.Decode(new(any)) != io.EOF {
		sendError(w, http.StatusBadRequest, "invalid_request_error", errors.New("expected one JSON object"))
		return
	}
	if err := input.validate(a.model); err != nil {
		sendError(w, http.StatusBadRequest, "invalid_request_error", err)
		return
	}
	created := time.Now()
	r := response{
		ID: fmt.Sprintf("chatcmpl-%x-%x", created.UnixNano(), a.nextID.Add(1)), Created: created.Unix(), Model: a.model,
		Object: "chat.completion",
	}
	var content, reasoning strings.Builder
	if input.Stream {
		r.Object = "chat.completion.chunk"
	}
	writeDelta := func(text string, thinking bool) error {
		if input.Stream {
			if err := stream.start(r); err != nil {
				return err
			}
			delta := &chunkDelta{Content: text}
			if thinking {
				delta = &chunkDelta{Reasoning: text}
			}
			r.Choices = []chatChoice{{Delta: delta}}
			return stream.send(r)
		}
		if thinking {
			reasoning.WriteString(text)
		} else {
			content.WriteString(text)
		}
		return nil
	}
	output := tokenOutput{tok: a.tok, thinking: input.Effort != "off", stops: input.Stop, emit: writeDelta}
	result, err := a.infer(ctx, &input, output.accept)
	if err == nil {
		_, err = output.flush(true)
	}
	if err != nil {
		a.chatError(w, stream, ctx, err)
		return
	}

	u := &usage{Prompt: result.promptTokens, Completion: result.tokens, Total: result.promptTokens + result.tokens}
	if !input.Stream {
		r.Choices = []chatChoice{{Message: &chatMessage{Role: "assistant", Content: content.String(), Reasoning: reasoning.String()}, Finish: &result.finish}}
		r.Usage = u
		writeJSON(w, http.StatusOK, r)
		return
	}
	if err := stream.start(r); err != nil {
		return
	}
	r.Choices = []chatChoice{{Delta: &chunkDelta{}, Finish: &result.finish}}
	if err := stream.send(r); err != nil {
		return
	}
	if input.StreamOptions.IncludeUsage {
		r.Choices, r.Usage = []chatChoice{}, u
		if err := stream.send(r); err != nil {
			return
		}
	}
	_ = stream.write([]byte("[DONE]"))
}

func (a *api) infer(ctx context.Context, input *chatRequest, onToken func(int) (bool, error)) (generationResult, error) {
	if err := a.engine.acquire(ctx); err != nil {
		return generationResult{}, err
	}
	defer func() { <-a.engine.lane }()
	reserve := 1
	if input.MaxTokens != nil {
		reserve = *input.MaxTokens
	}
	ids, err := a.tok.prompt(ctx, input.Messages, input.Effort, a.engine.maxContext-reserve)
	if err != nil {
		return generationResult{}, err
	}
	n := reserve
	if input.MaxTokens == nil {
		n = min(512, a.engine.maxContext-len(ids))
	}
	result, err := a.engine.generate(ctx, input.command(ids, n), onToken)
	result.promptTokens = len(ids)
	return result, err
}

func (a *api) chatError(w http.ResponseWriter, stream *eventStream, ctx context.Context, err error) {
	if errors.Is(context.Cause(ctx), errUnavailable) {
		if !errors.Is(err, errStalled) {
			err = errUnavailable
		}
	} else if ctx.Err() != nil {
		return
	}
	if errors.Is(err, errPromptTooLong) {
		sendError(w, http.StatusBadRequest, "invalid_request_error", err)
		return
	}
	if stream.started {
		_ = stream.send(map[string]any{"error": map[string]string{"message": err.Error(), "type": "engine_error"}})
		return
	}
	status := http.StatusBadGateway
	if errors.Is(err, errStalled) {
		status = http.StatusGatewayTimeout
	} else if errors.Is(err, errUnavailable) {
		status = http.StatusServiceUnavailable
	} else if errors.Is(err, errQueueFull) {
		status = http.StatusTooManyRequests
	}
	sendError(w, status, "engine_error", err)
}

type eventStream struct {
	w       http.ResponseWriter
	control *http.ResponseController
	started bool
}

func (s *eventStream) start(r response) error {
	if s.started {
		return nil
	}
	s.started = true
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-cache")
	r.Choices = []chatChoice{{Delta: &chunkDelta{Role: "assistant"}}}
	return s.send(r)
}

func (s *eventStream) send(data any) error {
	b, err := json.Marshal(data)
	if err != nil {
		return err
	}
	return s.write(b)
}

func (s *eventStream) write(b []byte) error {
	_ = s.control.SetWriteDeadline(time.Now().Add(10 * time.Second))
	defer s.control.SetWriteDeadline(time.Time{})
	if _, err := fmt.Fprintf(s.w, "data: %s\n\n", b); err != nil {
		return err
	}
	return s.control.Flush()
}

type tokenOutput struct {
	tok      *qwenTokenizer
	thinking bool
	stopped  bool
	stops    stopSequences
	pending  []byte
	emit     func(string, bool) error
}

func (o *tokenOutput) accept(id int) (bool, error) {
	if id < 0 || id >= len(o.tok.pieces) {
		return false, fmt.Errorf("engine generated token %d outside the vocabulary", id)
	}
	switch {
	case id == o.tok.special["</think>"]:
		stop, err := o.flush(true)
		o.thinking = false
		return stop, err
	case id == o.tok.eos || id == o.tok.special["<|im_end|>"]:
		return o.flush(true)
	case o.tok.control[id]:
		return false, nil
	}
	o.pending = append(o.pending, o.tok.pieces[id]...)
	return o.flush(false)
}

func (o *tokenOutput) flush(final bool) (bool, error) {
	if o.stopped {
		return true, nil
	}
	end := len(o.pending)
	if !o.thinking {
		for _, stop := range o.stops {
			if i := bytes.Index(o.pending, []byte(stop)); i >= 0 {
				end = min(end, i)
				o.stopped = true
			}
		}
		if !o.stopped && !final {
			// Retain any possible stop prefix at the end of the buffer.
			for _, stop := range o.stops {
				for n := min(len(stop)-1, len(o.pending)); n > 0; n-- {
					if bytes.HasSuffix(o.pending, []byte(stop[:n])) {
						end = min(end, len(o.pending)-n)
						break
					}
				}
			}
		}
	}
	var out strings.Builder
	at := 0
	for at < end {
		if !final && !o.stopped && !utf8.FullRune(o.pending[at:end]) {
			break
		}
		r, n := utf8.DecodeRune(o.pending[at:end])
		out.WriteRune(r)
		at += n
	}
	o.pending = o.pending[at:]
	if o.stopped {
		o.pending = nil
	}
	if out.Len() > 0 {
		return o.stopped, o.emit(out.String(), o.thinking)
	}
	return o.stopped, nil
}
