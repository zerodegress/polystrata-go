package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type chatMessage struct {
	parts      []contentPart
	ToolCalls  []toolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Reasoning  string     `json:"reasoning_content,omitempty"`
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

type penaltyDefaults struct {
	Repeat    *float64 `json:"repeat_penalty,omitempty"`
	Frequency *float64 `json:"frequency_penalty,omitempty"`
	LastN     *int     `json:"penalty_last_n,omitempty"`
}

func (d *penaltyDefaults) apply(r *chatRequest) {
	if r.RepeatPenalty == nil {
		r.RepeatPenalty = d.Repeat
	}
	if r.FrequencyPenalty == nil {
		r.FrequencyPenalty = d.Frequency
	}
	if r.LastN == nil {
		r.LastN = d.LastN
	}
}

type samplingDefaults struct {
	Temperature *float64          `json:"temperature,omitempty"`
	TopP        *float64          `json:"top_p,omitempty"`
	TopK        *int              `json:"top_k,omitempty"`
	MinP        *float64          `json:"min_p,omitempty"`
	Repeat      *float64          `json:"repeat_penalty,omitempty"`
	Frequency   *float64          `json:"frequency_penalty,omitempty"`
	Presence    *float64          `json:"presence_penalty,omitempty"`
	LastN       *int              `json:"penalty_last_n,omitempty"`
	Thinking    *samplingDefaults `json:"thinking,omitempty"`
	NonThinking *samplingDefaults `json:"non_thinking,omitempty"`
}

func (d *samplingDefaults) applyFields(r *chatRequest) {
	if d == nil {
		return
	}
	if r.Temperature == nil {
		r.Temperature = d.Temperature
	}
	if r.TopP == nil {
		r.TopP = d.TopP
	}
	if r.TopK == nil {
		r.TopK = d.TopK
	}
	if r.MinP == nil {
		r.MinP = d.MinP
	}
	if r.RepeatPenalty == nil {
		r.RepeatPenalty = d.Repeat
	}
	if r.FrequencyPenalty == nil {
		r.FrequencyPenalty = d.Frequency
	}
	if r.PresencePenalty == nil {
		r.PresencePenalty = d.Presence
	}
	if r.LastN == nil {
		r.LastN = d.LastN
	}
}

func (d *samplingDefaults) apply(r *chatRequest) {
	if d == nil {
		return
	}
	if r.Effort != "" && r.Effort != "off" {
		d.Thinking.applyFields(r)
	} else {
		d.NonThinking.applyFields(r)
	}
	d.applyFields(r)
}

func (d *samplingDefaults) validate(nested bool) error {
	if d == nil {
		return nil
	}
	if nested && (d.Thinking != nil || d.NonThinking != nil) {
		return errors.New("nested thinking/non_thinking profiles are not allowed")
	}
	var req chatRequest
	d.applyFields(&req)
	if req.RepeatPenalty != nil && *req.RepeatPenalty == 0 {
		return errors.New("repeat_penalty must be positive")
	}
	if err := req.validateSampling(); err != nil {
		return err
	}
	if err := d.Thinking.validate(true); err != nil {
		return fmt.Errorf("thinking: %w", err)
	}
	if err := d.NonThinking.validate(true); err != nil {
		return fmt.Errorf("non_thinking: %w", err)
	}
	return nil
}

type chatRequest struct {
	pictureFile         string
	imagePad            int
	TopK                *int            `json:"top_k"`
	MinP                *float64        `json:"min_p"`
	RepeatPenalty       *float64        `json:"repeat_penalty"`
	LastN               *int            `json:"penalty_last_n"`
	Bias                map[int]float64 `json:"logit_bias"`
	rawPrompt           *string
	Tools               []toolDefinition `json:"tools"`
	ToolChoice          json.RawMessage  `json:"tool_choice"`
	ParallelTools       *bool            `json:"parallel_tool_calls"`
	policy              toolPolicy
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
	if r.rawPrompt == nil && len(r.Messages) == 0 {
		return errors.New("messages must contain at least one turn")
	}
	if r.rawPrompt == nil && r.Messages[len(r.Messages)-1].Role != "user" && r.Messages[len(r.Messages)-1].Role != "tool" {
		return errors.New("the last message must have role user or tool")
	}
	for _, m := range r.Messages {
		switch m.Role {
		case "user", "system", "developer", "assistant", "tool":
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
	for id, v := range r.Bias {
		if id < 0 || id > 2147483647 || v < -100 || v > 100 {
			return errors.New("invalid logit_bias")
		}
	}
	if len(r.Stop) > 4 {
		return errors.New("stop supports at most four sequences")
	}
	for _, stop := range r.Stop {
		if stop == "" || len(stop) > 1024 {
			return errors.New("stop sequences must contain 1–1024 bytes")
		}
	}
	if err := r.validateSampling(); err != nil {
		return err
	}
	return r.validateTools()
}

func (r *chatRequest) validateSampling() error {
	for _, v := range []*int{r.TopK, r.LastN} {
		if v != nil && (*v < 0 || *v > 2147483647) {
			return errors.New("invalid top_k or penalty_last_n")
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
		{"min_p", "min_p", r.MinP, 0, 1},
		{"repeat_penalty", "penalty_repeat", r.RepeatPenalty, 0, 100},
		{"temperature", "temperature", r.Temperature, 0, 2},
		{"top_p", "top_p", r.TopP, 0, 1},
		{"frequency_penalty", "penalty_freq", r.FrequencyPenalty, -2, 2},
		{"presence_penalty", "penalty_present", r.PresencePenalty, -2, 2},
	}
}

func (r *chatRequest) command(ids []int, n int) string {
	return string(r.commandBytes(ids, n))
}

func (r *chatRequest) commandBytes(ids []int, n int) []byte {
	buf := make([]byte, 0, len(ids)*7+128)
	if r.pictureFile != "" {
		buf = append(buf, "GENI "...)
		buf = strconv.AppendInt(buf, int64(n), 10)
		buf = append(buf, " image_pad="...)
		buf = strconv.AppendInt(buf, int64(r.imagePad), 10)
	} else {
		buf = append(buf, "GEN "...)
		buf = strconv.AppendInt(buf, int64(n), 10)
	}
	for _, param := range r.sampling() {
		if param.value != nil {
			buf = append(buf, ' ')
			buf = append(buf, param.native...)
			buf = append(buf, '=')
			buf = strconv.AppendFloat(buf, *param.value, 'g', -1, 64)
		}
	}
	if r.TopK != nil {
		buf = append(buf, " top_k="...)
		buf = strconv.AppendInt(buf, int64(*r.TopK), 10)
	}
	if len(r.Bias) > 0 {
		buf = append(buf, " logit_bias="...)
		for i, id := range slices.Sorted(maps.Keys(r.Bias)) {
			if i > 0 {
				buf = append(buf, ',')
			}
			buf = strconv.AppendInt(buf, int64(id), 10)
			buf = append(buf, ':')
			buf = strconv.AppendFloat(buf, r.Bias[id], 'g', -1, 64)
		}
	}
	if r.LastN != nil {
		buf = append(buf, " penalty_last_n="...)
		buf = strconv.AppendInt(buf, int64(*r.LastN), 10)
	} else if (r.RepeatPenalty != nil && *r.RepeatPenalty != 1) || (r.FrequencyPenalty != nil && *r.FrequencyPenalty != 0) ||
		(r.PresencePenalty != nil && *r.PresencePenalty != 0) {
		buf = append(buf, " penalty_last_n=64"...)
	}
	if r.Seed != nil {
		buf = append(buf, " seed="...)
		buf = strconv.AppendUint(buf, *r.Seed, 10)
	}
	if r.pictureFile != "" {
		buf = append(buf, ' ')
		buf = append(buf, r.pictureFile...)
	}
	buf = append(buf, ' ')
	for i, id := range ids {
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = strconv.AppendInt(buf, int64(id), 10)
	}
	buf = append(buf, '\n')
	return buf
}

type usage struct {
	Prompt     int `json:"prompt_tokens"`
	Completion int `json:"completion_tokens"`
	Total      int `json:"total_tokens"`
}

type chunkDelta struct {
	ToolCalls []toolDelta `json:"tool_calls,omitempty"`
	Role      string      `json:"role,omitempty"`
	Content   string      `json:"content,omitempty"`
	Reasoning string      `json:"reasoning_content,omitempty"`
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
	vision           visionConfig
	defaultPenalties *penaltyDefaults
	defaultSampling  *samplingDefaults
	defaultTokens    int
	bodyLimit        int64
	model            string
	engine           *engine
	tok              *qwenTokenizer
	nextID           atomic.Uint64
	prepOnce         sync.Once
	prepSem          chan struct{}
	visionOnce       sync.Once
	visionEnc        *visionEncoder
}

func (a *api) acquirePrep(ctx context.Context) error {
	a.prepOnce.Do(func() { a.prepSem = make(chan struct{}, 2) })
	select {
	case a.prepSem <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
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
	mux.HandleFunc("POST /tokenize", a.tokenize)
	mux.HandleFunc("POST /detokenize", a.detokenize)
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
	d := json.NewDecoder(http.MaxBytesReader(w, req.Body, a.requestLimit()))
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
			return stream.sendDelta(text, thinking)
		}
		if thinking {
			reasoning.WriteString(text)
		} else {
			content.WriteString(text)
		}
		return nil
	}
	result, toolCalls, err := a.complete(ctx, &input, r.ID, writeDelta)
	if err != nil {
		a.chatError(w, stream, ctx, err)
		return
	}

	u := &usage{Prompt: result.promptTokens, Completion: result.tokens, Total: result.promptTokens + result.tokens}
	if !input.Stream {
		r.Choices = []chatChoice{{Message: &chatMessage{Role: "assistant", Content: content.String(), Reasoning: reasoning.String(), ToolCalls: toolCalls}, Finish: &result.finish}}
		r.Usage = u
		writeJSON(w, http.StatusOK, r)
		return
	}
	if err := stream.start(r); err != nil {
		return
	}
	for i, call := range toolCalls {
		delta := &chunkDelta{ToolCalls: []toolDelta{{Index: i, toolCall: call}}}
		r.Choices = []chatChoice{{Delta: delta}}
		if err := stream.send(r); err != nil {
			return
		}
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

func (a *api) complete(ctx context.Context, input *chatRequest, id string, writeDelta func(string, bool) error) (generationResult, []toolCall, error) {
	output := tokenOutput{tok: a.tok, thinking: input.Effort != "off" && input.policy.forced == "", stops: input.Stop, emit: writeDelta}
	calls := toolOutput{text: &output, policy: input.policy, prefix: id}
	accept := calls.accept
	if a.tok != nil && a.tok.inkling {
		ink := &inklingOutput{toolOutput: &calls}
		accept = ink.accept
		if name := forcedInklingName(input.policy); name != "" {
			ink.capturing = true
			ink.name.WriteString(name)
			ink.body.WriteString(inklingPrefix(name))
		}
	} else if input.policy.forced != "" {
		calls.capturing = true
		calls.body.WriteString(input.policy.forced)
	}
	result, err := a.infer(ctx, input, accept)
	if err == nil {
		result.finish, err = calls.finish(result.finish)
	}
	return result, calls.calls, err
}

func (a *api) infer(ctx context.Context, input *chatRequest, onToken func(int) (bool, error)) (generationResult, error) {
	if err := a.acquirePrep(ctx); err != nil {
		return generationResult{}, err
	}
	reserve := 1
	if input.MaxTokens != nil {
		reserve = *input.MaxTokens
	}
	cleanup, err := a.encodeImages(ctx, input, a.engine.maxContext-reserve)
	if err != nil {
		<-a.prepSem
		return generationResult{}, err
	}
	defer cleanup()
	var ids []int
	if input.rawPrompt != nil {
		ids, err = a.tok.encodeText(ctx, nil, *input.rawPrompt, a.engine.maxContext-reserve)
	} else {
		ids, err = a.tok.requestPrompt(ctx, input, a.engine.maxContext-reserve)
	}
	if err != nil {
		<-a.prepSem
		return generationResult{}, err
	}
	n := reserve
	if input.MaxTokens == nil {
		n = a.defaultTokens
		if n == 0 {
			n = 65536
		}
		n = min(n, a.engine.maxContext-len(ids))
	}
	if a.defaultSampling != nil {
		a.defaultSampling.apply(input)
	}
	if a.defaultPenalties != nil {
		a.defaultPenalties.apply(input)
	}
	cmd := input.commandBytes(ids, n)
	<-a.prepSem

	if err := a.engine.acquire(ctx); err != nil {
		return generationResult{}, err
	}
	defer func() { <-a.engine.lane }()
	return a.engine.generateBytes(ctx, cmd, onToken)
}

func (a *api) chatError(w http.ResponseWriter, stream *eventStream, ctx context.Context, err error) {
	if errors.Is(context.Cause(ctx), errUnavailable) {
		if !errors.Is(err, errStalled) {
			err = errUnavailable
		}
	} else if ctx.Err() != nil {
		return
	}
	if errors.Is(err, errPromptTooLong) || errors.Is(err, errImageInput) {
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
	w            http.ResponseWriter
	control      *http.ResponseController
	started      bool
	prefix       []byte
	buf          bytes.Buffer
	lastDeadline time.Time
}

func (s *eventStream) start(r response) error {
	if s.started {
		return nil
	}
	s.started = true
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-cache")
	var p bytes.Buffer
	p.WriteString(`data: {"id":`)
	enc := json.NewEncoder(&p)
	_ = enc.Encode(r.ID)
	p.Truncate(p.Len() - 1)
	p.WriteString(`,"object":"chat.completion.chunk","created":`)
	p.WriteString(strconv.FormatInt(r.Created, 10))
	p.WriteString(`,"model":`)
	_ = enc.Encode(r.Model)
	p.Truncate(p.Len() - 1)
	p.WriteString(`,"choices":[{"index":0,"delta":{"`)
	s.prefix = p.Bytes()
	r.Choices = []chatChoice{{Delta: &chunkDelta{Role: "assistant"}}}
	return s.send(r)
}

func (s *eventStream) sendDelta(text string, thinking bool) error {
	s.buf.Reset()
	s.buf.Write(s.prefix)
	if thinking {
		s.buf.WriteString(`reasoning_content":`)
	} else {
		s.buf.WriteString(`content":`)
	}
	enc := json.NewEncoder(&s.buf)
	_ = enc.Encode(text)
	s.buf.Truncate(s.buf.Len() - 1)
	s.buf.WriteString("}}]}\n\n")
	return s.writeRaw(s.buf.Bytes())
}

func (s *eventStream) send(data any) error {
	b, err := json.Marshal(data)
	if err != nil {
		return err
	}
	return s.write(b)
}

func (s *eventStream) write(b []byte) error {
	s.buf.Reset()
	s.buf.WriteString("data: ")
	s.buf.Write(b)
	s.buf.WriteString("\n\n")
	return s.writeRaw(s.buf.Bytes())
}

func (s *eventStream) writeRaw(b []byte) error {
	now := time.Now()
	if now.Sub(s.lastDeadline) >= time.Second {
		_ = s.control.SetWriteDeadline(now.Add(10 * time.Second))
		s.lastDeadline = now
	}
	if _, err := s.w.Write(b); err != nil {
		return err
	}
	return s.control.Flush()
}

type tokenOutput struct {
	tok       *qwenTokenizer
	thinking  bool
	stopped   bool
	stops     stopSequences
	stopBytes [][]byte
	pending   []byte
	emit      func(string, bool) error
}

func (o *tokenOutput) accept(id int) (bool, error) {
	if id < 0 || id >= len(o.tok.pieces) {
		return false, fmt.Errorf("engine generated token %d outside the vocabulary", id)
	}
	c := &o.tok.controls
	switch id {
	case c.think, c.contentThinking:
		stop, err := o.flush(true)
		o.thinking = true
		return stop, err
	case c.thinkEnd, c.contentText:
		stop, err := o.flush(true)
		o.thinking = false
		return stop, err
	case o.tok.eos, c.imEnd, c.endMessage:
		return o.flush(true)
	}
	if o.tok.control[id] {
		return false, nil
	}
	o.pending = append(o.pending, o.tok.pieces[id]...)
	return o.flush(false)
}

func (o *tokenOutput) flush(final bool) (bool, error) {
	if o.stopped {
		return true, nil
	}
	if len(o.stops) > 0 && len(o.stopBytes) == 0 {
		o.stopBytes = make([][]byte, len(o.stops))
		for i, stop := range o.stops {
			o.stopBytes[i] = []byte(stop)
		}
	}
	end := len(o.pending)
	if !o.thinking {
		for _, stop := range o.stopBytes {
			if i := bytes.Index(o.pending, stop); i >= 0 {
				end = min(end, i)
				o.stopped = true
			}
		}
		if !o.stopped && !final {
			// Retain any possible stop prefix at the end of the buffer.
			for _, stop := range o.stopBytes {
				for n := min(len(stop)-1, len(o.pending)); n > 0; n-- {
					if bytes.HasSuffix(o.pending, stop[:n]) {
						end = min(end, len(o.pending)-n)
						break
					}
				}
			}
		}
	}
	if !final && !o.stopped && end > 0 {
		for i := end - 1; i >= 0 && i >= end-3; i-- {
			if utf8.RuneStart(o.pending[i]) {
				if !utf8.FullRune(o.pending[i:end]) {
					end = i
				}
				break
			}
		}
	}
	var out string
	if end > 0 {
		if utf8.Valid(o.pending[:end]) {
			out = string(o.pending[:end])
		} else {
			out = strings.ToValidUTF8(string(o.pending[:end]), "\uFFFD")
		}
	}
	if o.stopped {
		o.pending = nil
	} else if end == len(o.pending) {
		o.pending = o.pending[:0]
	} else if end > 0 {
		n := copy(o.pending, o.pending[end:])
		o.pending = o.pending[:n]
	}
	if out != "" {
		return o.stopped, o.emit(out, o.thinking)
	}
	return o.stopped, nil
}
