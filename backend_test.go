package main

import (
	"context"
	"encoding/json"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"io"
	"net"
	"net/http/httptest"
	"os"
	pb "polystrata-go/internal/backend"
	"strings"
	"testing"
	"time"
)

func TestLocalAI(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	b := &backend{}
	live := os.Getenv("POLYSTRATA_GRPC_TEST_CONFIG")
	if live != "" {
		c, err := loadConfig(live)
		if err != nil {
			t.Fatal(err)
		}
		b.base = c
	} else {
		t.Setenv("POLYSTRATA_FAKE_ENGINE", "1")
		e, err := startEngine(ctx, engineConfig{Executable: os.Args[0], Args: []string{"-test.run=^TestEngineChild$", "--", "--native-test-arg"}})
		if err != nil {
			t.Fatal(err)
		}
		b.current = &loadedModel{api: &api{model: "test", engine: e, tok: testTokenizer(t)}}
	}
	defer b.release()
	l := bufconn.Listen(1 << 20)
	server := grpc.NewServer()
	pb.RegisterBackendServer(server, b)
	go server.Serve(l)
	defer server.Stop()
	conn, err := grpc.NewClient("passthrough:///test", grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) { return l.Dial() }))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	client := pb.NewBackendClient(conn)
	h := &pb.HealthMessage{}
	if r, err := client.Health(ctx, h); err != nil || string(r.Message) != "OK" {
		t.Fatal(r, err)
	}
	if live != "" {
		if r, err := client.LoadModel(ctx, &pb.ModelOptions{Model: "test", ModelFile: b.base.Tokenizer}); err != nil || !r.Success {
			t.Fatal(r, err)
		}
	}
	if r, err := client.Status(ctx, h); err != nil || r.State != pb.StatusResponse_READY {
		t.Fatal(r, err)
	}
	ids, err := client.TokenizeString(ctx, &pb.PredictOptions{Prompt: "世界"})
	if err != nil {
		t.Fatal(err)
	}
	if r, err := client.Detokenize(ctx, &pb.DetokenizeRequest{Tokens: ids.Tokens}); err != nil || r.Content != "世界" {
		t.Fatal(r, err)
	}
	o := &pb.PredictOptions{Tokens: 2, Messages: []*pb.Message{{Role: "user", Content: "Say OK."}}, ModelIdentity: "test"}
	if r, err := client.Predict(ctx, o); err != nil || len(r.Message) == 0 {
		t.Fatal(r, err)
	}
	stream, err := client.PredictStream(ctx, o)
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var final *pb.Reply
	for {
		r, err := stream.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		final = r
		if live == "" && len(r.ChatDeltas) > 0 && r.ChatDeltas[0].Content == "" && r.ChatDeltas[0].ReasoningContent == "" {
			t.Fatal("empty stream delta", r)
		}
		text += string(r.Message)
	}
	if live == "" && (final == nil || final.Tokens != 2 || final.PromptTokens != 20 || len(final.ChatDeltas) != 0) {
		t.Fatal("invalid final usage", final)
	}
	if text == "" {
		t.Fatal("empty stream")
	}
	if live == "" {
		raw, err := client.PredictStream(ctx, &pb.PredictOptions{Prompt: "raw", Tokens: 3})
		if err != nil {
			t.Fatal(err)
		}
		chunk, err := raw.Recv()
		if err != nil || len(chunk.ChatDeltas) != 1 || chunk.ChatDeltas[0].ReasoningContent != "R" || len(chunk.Message) != 0 {
			t.Fatal(chunk, err)
		}
		counts, err := raw.Recv()
		if err != nil || counts.PromptTokens != 21 || counts.Tokens != 3 || len(counts.ChatDeltas) != 0 {
			t.Fatal(counts, err)
		}
		if _, err = raw.Recv(); err != io.EOF {
			t.Fatal(err)
		}
	}
	if live != "" {
		o.Tokens = 100
		o.Messages[0].Content = "Use get_weather for Paris"
		o.ToolChoice = "required"
		o.Tools = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`
		r, err := client.Predict(ctx, o)
		if err != nil || len(r.ChatDeltas) == 0 || len(r.ChatDeltas[0].ToolCalls) == 0 || !strings.Contains(r.ChatDeltas[0].ToolCalls[0].Arguments, "Paris") {
			t.Fatal(r, err)
		}
	}
	if r, err := client.Free(ctx, h); err != nil || !r.Success {
		t.Fatal(r, err)
	}
	if _, err := client.Predict(ctx, o); err == nil {
		t.Fatal("predicted after Free")
	}
}

func TestRequestOptions(t *testing.T) {
	var r chatRequest
	if err := json.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"top_k":5,"min_p":0.1,"repeat_penalty":1.1,"penalty_last_n":32,"logit_bias":{"9":3,"2":-5}}`), &r); err != nil {
		t.Fatal(err)
	}
	if err := r.validate("m"); err != nil {
		t.Fatal(err)
	}
	if r.Messages[0].Content != "hi" || r.command([]int{1}, 2) != "GEN 2 min_p=0.1 penalty_repeat=1.1 top_k=5 logit_bias=2:-5,9:3 penalty_last_n=32 1\n" {
		t.Fatal(r.command([]int{1}, 2))
	}
	a := api{tok: testTokenizer(t), engine: &engine{maxContext: 512, queue: make(chan struct{}, 1)}}
	for path, body := range map[string]string{"/tokenize": `{"content":"Hi"}`, "/detokenize": `{"tokens":[72,105]}`} {
		w := httptest.NewRecorder()
		a.routes().ServeHTTP(w, httptest.NewRequest("POST", path, strings.NewReader(body)))
		if w.Code != 200 || !strings.Contains(w.Body.String(), "Hi") && !strings.Contains(w.Body.String(), "72,105") {
			t.Fatal(w.Body)
		}
	}
}
