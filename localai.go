package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	pb "polystrata-go/internal/backend"
)

type backend struct {
	pb.UnimplementedBackendServer
	mu      sync.RWMutex
	base    config
	current *loadedModel
}

func serveBackend(addr, path string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil || !net.ParseIP(host).IsLoopback() {
		return errors.New("gRPC requires a loopback IP")
	}
	c, err := readConfig(path, true)
	if err != nil {
		return err
	}
	l, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	defer l.Close()
	b := &backend{base: c}
	defer b.release()
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(int((&api{bodyLimit: c.BodyLimit}).requestLimit())))
	pb.RegisterBackendServer(srv, b)
	go func() { <-ctx.Done(); srv.Stop() }()
	return srv.Serve(l)
}

func (b *backend) Health(context.Context, *pb.HealthMessage) (*pb.Reply, error) {
	return &pb.Reply{Message: []byte("OK")}, nil
}
func (b *backend) Status(context.Context, *pb.HealthMessage) (*pb.StatusResponse, error) {
	if !b.mu.TryRLock() {
		return &pb.StatusResponse{State: pb.StatusResponse_BUSY}, nil
	}
	defer b.mu.RUnlock()
	state := pb.StatusResponse_UNINITIALIZED
	if b.current != nil {
		e := b.current.api.engine
		switch {
		case !e.healthy():
			state = pb.StatusResponse_ERROR
		case len(e.queue) > 0:
			state = pb.StatusResponse_BUSY
		default:
			state = pb.StatusResponse_READY
		}
	}
	return &pb.StatusResponse{State: state}, nil
}
func (b *backend) release() {
	if b.current != nil {
		b.current.close()
		b.current = nil
	}
}
func (b *backend) Free(context.Context, *pb.HealthMessage) (*pb.Result, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.release()
	return &pb.Result{Success: true}, nil
}

func (b *backend) LoadModel(ctx context.Context, o *pb.ModelOptions) (*pb.Result, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	c, err := modelConfig(b.base, o)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	m, err := readTokenizerMetadata(c.Tokenizer)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if c.family != "" && !(c.family == "inkling" && (m.architecture == "inkling2" || m.architecture == "inkling2_loop") || c.family == "qwen4" && m.architecture == "qwen4exp" || c.family == m.architecture) {
		return nil, status.Error(codes.InvalidArgument, "model family does not match GGUF")
	}
	tok, err := newTokenizer(m)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	b.release()
	b.current, err = launch(ctx, c, m, tok)
	if err != nil {
		return nil, err
	}
	return &pb.Result{Success: true}, nil
}

func (b *backend) model(identity string) (*api, error) {
	if b.current == nil {
		return nil, status.Error(codes.FailedPrecondition, "load a model first")
	}
	a := b.current.api
	if identity != "" && a.model != identity {
		return nil, status.Error(codes.FailedPrecondition, "model identity mismatch")
	}
	return a, nil
}

func (b *backend) TokenizeString(ctx context.Context, o *pb.PredictOptions) (*pb.TokenizationResponse, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	a, err := b.model(o.ModelIdentity)
	if err != nil {
		return nil, err
	}
	if err = a.engine.admit(); err != nil {
		return nil, status.Error(codes.ResourceExhausted, err.Error())
	}
	defer func() { <-a.engine.queue }()
	ids, err := a.tok.encodeText(ctx, nil, o.Prompt, a.engine.maxContext)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	resp := &pb.TokenizationResponse{Length: int32(len(ids)), Tokens: make([]int32, len(ids))}
	for i, id := range ids {
		resp.Tokens[i] = int32(id)
	}
	return resp, nil
}
func (b *backend) Detokenize(_ context.Context, o *pb.DetokenizeRequest) (*pb.DetokenizeResponse, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	a, err := b.model("")
	if err != nil {
		return nil, err
	}
	ids := make([]int, len(o.Tokens))
	for i, id := range o.Tokens {
		ids[i] = int(id)
	}
	content, err := a.tok.decodeIDs(ids)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	return &pb.DetokenizeResponse{Content: content}, nil
}

func predictRequest(o *pb.PredictOptions, model string) (*chatRequest, error) {
	if o.Grammar != "" || len(o.Audios)+len(o.Videos) > 0 || o.Logprobs != 0 || o.TopLogprobs != 0 || o.IgnoreEOS {
		return nil, errors.New("unsupported grammar, media, logprobs or ignore_eos")
	}
	r := &chatRequest{Model: model, Stop: o.StopPrompts, Effort: o.Metadata["reasoning_effort"]}
	for _, m := range o.Messages {
		msg := chatMessage{Role: m.Role, Content: m.Content, Reasoning: m.ReasoningContent, ToolCallID: m.ToolCallId}
		if m.ToolCalls != "" {
			if err := json.Unmarshal([]byte(m.ToolCalls), &msg.ToolCalls); err != nil {
				return nil, err
			}
		}
		r.Messages = append(r.Messages, msg)
	}
	if o.Tools != "" {
		if err := json.Unmarshal([]byte(o.Tools), &r.Tools); err != nil {
			return nil, err
		}
	}
	if o.ToolChoice != "" {
		r.ToolChoice = json.RawMessage(o.ToolChoice)
		if !json.Valid(r.ToolChoice) {
			r.ToolChoice, _ = json.Marshal(o.ToolChoice)
		}
	}
	if len(o.Images) > 0 {
		if len(r.Messages) == 0 {
			r.Messages = []chatMessage{{Role: "user", Content: o.Prompt}}
		}
		i := len(r.Messages) - 1
		for i >= 0 && r.Messages[i].Role != "user" {
			i--
		}
		if i < 0 {
			return nil, errors.New("images require a user message")
		}
		msg := &r.Messages[i]
		if msg.Content != "" {
			msg.parts = append(msg.parts, contentPart{text: msg.Content})
		}
		for _, src := range o.Images {
			msg.parts = append(msg.parts, contentPart{source: src, image: true})
		}
	}
	if len(r.Messages) == 0 {
		if o.Prompt == "" || len(r.Tools) != 0 {
			return nil, errors.New("provide messages for tool calling or a nonempty prompt")
		}
		r.rawPrompt = &o.Prompt
	}
	if o.Tokens > 0 {
		n := int(o.Tokens)
		r.MaxTokens = &n
	}
	if o.Seed > 0 {
		s := uint64(o.Seed)
		r.Seed = &s
	}
	if o.TopK > 0 {
		v := int(o.TopK)
		r.TopK = &v
	}
	if o.Repeat > 0 {
		v := int(o.Repeat)
		r.LastN = &v
	}
	number := func(v float32) *float64 { x := float64(v); return &x }
	r.Temperature = number(o.Temperature)
	if o.TopP != 0 {
		r.TopP = number(o.TopP)
	}
	if o.MinP != 0 {
		r.MinP = number(o.MinP)
	}
	if o.Penalty != 0 {
		r.RepeatPenalty = number(o.Penalty)
	}
	if o.FrequencyPenalty != 0 {
		r.FrequencyPenalty = number(o.FrequencyPenalty)
	}
	if o.PresencePenalty != 0 {
		r.PresencePenalty = number(o.PresencePenalty)
	}
	if o.LogitBias != "" {
		if err := json.Unmarshal([]byte(o.LogitBias), &r.Bias); err != nil {
			return nil, err
		}
	}
	return r, r.validate(model)
}

func (b *backend) Predict(ctx context.Context, o *pb.PredictOptions) (*pb.Reply, error) {
	return b.predict(ctx, o, nil)
}
func (b *backend) PredictStream(o *pb.PredictOptions, s grpc.ServerStreamingServer[pb.Reply]) error {
	last, err := b.predict(s.Context(), o, s.Send)
	if err != nil {
		return err
	}
	if len(last.ChatDeltas) > 0 {
		if err := s.Send(&pb.Reply{ChatDeltas: last.ChatDeltas, Message: last.Message}); err != nil {
			return err
		}
		last.ChatDeltas = nil
		last.Message = nil
	}
	return s.Send(last)
}
func (b *backend) predict(ctx context.Context, o *pb.PredictOptions, send func(*pb.Reply) error) (*pb.Reply, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	a, err := b.model(o.ModelIdentity)
	if err != nil {
		return nil, err
	}
	if err = a.engine.admit(); err != nil {
		return nil, status.Error(codes.ResourceExhausted, err.Error())
	}
	defer func() { <-a.engine.queue }()
	req, err := predictRequest(o, a.model)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	var text, thinking strings.Builder
	emit := func(s string, reason bool) error {
		if s == "" {
			return nil
		}
		if send != nil {
			delta := &pb.ChatDelta{Content: s}
			if reason {
				delta.Content = ""
				delta.ReasoningContent = s
			}
			reply := &pb.Reply{Message: []byte(delta.Content), ChatDeltas: []*pb.ChatDelta{delta}}
			return send(reply)
		}
		if reason {
			thinking.WriteString(s)
		} else {
			text.WriteString(s)
		}
		return nil
	}
	result, calls, err := a.complete(ctx, req, fmt.Sprintf("%x-%d", time.Now().UnixNano(), a.nextID.Add(1)), emit)
	if err != nil {
		if errors.Is(err, errImageInput) || errors.Is(err, errPromptTooLong) {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		return nil, err
	}
	reply := &pb.Reply{Message: []byte(text.String()), Tokens: int32(result.tokens), PromptTokens: int32(result.promptTokens)}
	if text.Len() > 0 || thinking.Len() > 0 || len(calls) > 0 {
		delta := &pb.ChatDelta{Content: text.String(), ReasoningContent: thinking.String()}
		for i, call := range calls {
			delta.ToolCalls = append(delta.ToolCalls, &pb.ToolCallDelta{Index: int32(i), Id: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments})
		}
		reply.ChatDeltas = []*pb.ChatDelta{delta}
	}
	return reply, nil
}
