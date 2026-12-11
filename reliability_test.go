package main

import (
	"context"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

func TestPenaltyWindow(t *testing.T) {
	zero, f, p := 0.0, 0.5, -1.0
	for _, tc := range []struct {
		request chatRequest
		want    string
	}{
		{chatRequest{}, "GEN 2 1,2\n"},
		{chatRequest{FrequencyPenalty: &zero}, "GEN 2 penalty_freq=0 1,2\n"},
		{chatRequest{PresencePenalty: &p}, "GEN 2 penalty_present=-1 penalty_last_n=64 1,2\n"},
		{chatRequest{FrequencyPenalty: &f}, "GEN 2 penalty_freq=0.5 penalty_last_n=64 1,2\n"},
		{chatRequest{FrequencyPenalty: &f, PresencePenalty: &p}, "GEN 2 penalty_freq=0.5 penalty_present=-1 penalty_last_n=64 1,2\n"},
	} {
		if got := tc.request.command([]int{1, 2}, 2); got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

func postChat(a *api, ctx context.Context, n int, stream bool) *httptest.ResponseRecorder {
	body := fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":"Hi"}],"max_completion_tokens":%d,"stream":%t}`, n, stream)
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)).WithContext(ctx)
	w := httptest.NewRecorder()
	a.routes().ServeHTTP(w, req)
	return w
}

func TestAdmissionAndShutdown(t *testing.T) {
	e := &engine{maxContext: 512, queue: make(chan struct{}, 2), lane: make(chan struct{}, 1)}
	// A nil tokenizer makes any accidental tokenization on these paths fail the test.
	a := &api{engine: e, model: "m"}
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)
	if err := e.admit(); err != nil {
		t.Fatal(err)
	}
	defer func() { <-e.queue }()
	if err := e.acquire(ctx); err != nil {
		t.Fatal(err)
	}
	defer func() { <-e.lane }()
	finished := make(chan *httptest.ResponseRecorder, 1)
	go func() { finished <- postChat(a, ctx, 2, false) }()
	deadline := time.Now().Add(2 * time.Second)
	for len(e.queue) < cap(e.queue) {
		if time.Now().After(deadline) {
			t.Fatal("second request did not queue")
		}
		time.Sleep(time.Millisecond)
	}
	if w := postChat(a, ctx, 2, false); w.Code != 429 {
		t.Fatalf("full queue returned %d", w.Code)
	}
	cancel(errUnavailable)
	select {
	case w := <-finished:
		if w.Code != 503 || !strings.Contains(w.Body.String(), `"error"`) {
			t.Fatalf("shutdown: %d %s", w.Code, w.Body)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("queued request did not drain")
	}
	if len(e.queue) != 1 {
		t.Fatal("queued request leaked a slot")
	}
}

func TestPromptBudgetAndCancellation(t *testing.T) {
	tok := testTokenizer(t)
	ctx := context.Background()
	messages := []chatMessage{{Role: "user", Content: "hellohello"}}
	ids, err := tok.prompt(ctx, messages, "off", 512)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tok.prompt(ctx, messages, "off", len(ids)); err != nil {
		t.Fatal(err)
	}
	if _, err := tok.prompt(ctx, messages, "off", len(ids)-1); !errors.Is(err, errPromptTooLong) {
		t.Fatalf("budget: %v", err)
	}
	if _, err := tok.encodeText(ctx, nil, strings.Repeat("a", 512<<10), 512); !errors.Is(err, errPromptTooLong) {
		t.Fatalf("oversized input: %v", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := tok.prompt(cancelled, messages, "off", 512); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: %v", err)
	}
}

func TestInferenceProgressAndRecovery(t *testing.T) {
	t.Setenv("POLYSTRATA_FAKE_ENGINE", "1")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	e, err := startEngine(ctx, engineConfig{Executable: os.Args[0], Args: []string{"-test.run=^TestEngineChild$", "--", "--native-test-arg"}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.close()
	a := &api{model: "m", engine: e, tok: testTokenizer(t)}
	e.progressTimeout = 200 * time.Millisecond
	e.stopGrace = 300 * time.Millisecond
	if w := postChat(a, ctx, 11, false); w.Code != 200 || !strings.Contains(w.Body.String(), `"content":"A"`) {
		t.Fatalf("prefill progress: %d %s", w.Code, w.Body)
	}
	if w := postChat(a, ctx, 7, false); w.Code != 504 {
		t.Fatalf("stalled before first token: %d %s", w.Code, w.Body)
	}
	if w := postChat(a, ctx, 5, true); w.Code != 200 || !strings.Contains(w.Body.String(), `"error"`) || strings.Contains(w.Body.String(), "[DONE]") {
		t.Fatalf("stalled SSE: %s", w.Body)
	}
	if w := postChat(a, ctx, 2, false); w.Code != 200 || !strings.Contains(w.Body.String(), `"content":"OK"`) {
		t.Fatalf("recovery: %d %s", w.Code, w.Body)
	}
	if w := postChat(a, ctx, 9, false); w.Code != 504 {
		t.Fatalf("unresponsive engine: %d %s", w.Code, w.Body)
	}
	select {
	case <-e.done:
	case <-ctx.Done():
		t.Fatal("engine survived STOP deadline")
	}
	if e.healthy() {
		t.Fatal("terminated engine marked healthy")
	}
}
