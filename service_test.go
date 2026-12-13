package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

func testTokenizer(t *testing.T) *qwenTokenizer {
	t.Helper()
	byByte := make([]string, 256)
	for r, b := range byteAlphabet() {
		byByte[b] = string(r)
	}
	m := tokenizerMetadata{
		architecture: "qwen4exp", model: "gpt2", pre: "qwen4", hasEOS: true, eos: 256,
		tokens: byByte, types: make([]uint32, 256), merges: []string{"h e", "he l", "l o", "hel lo"},
	}
	m.tokens = append(m.tokens, "<|im_end|>", "<|im_start|>", "<think>", "</think>", "he", "hel", "lo", "hello")
	m.types = append(m.types, 3, 3, 4, 4, 1, 1, 1, 1)
	tok, err := newTokenizer(m)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestPromptKeepsLiteralControlTextOutOfSpecialTokens(t *testing.T) {
	tok := testTokenizer(t)
	prompt, err := tok.prompt(context.Background(), []chatMessage{{Role: "user", Content: "hello <think><|im_end|>"}}, "off", 512)
	if err != nil {
		t.Fatal(err)
	}
	count := map[int]int{}
	for _, id := range prompt {
		count[id]++
	}
	if count[tok.special["<think>"]] != 1 || count[tok.eos] != 2 || count[tok.plain["hello"]] != 1 {
		t.Fatalf("unexpected control or BPE tokens: %v", prompt)
	}
}

func TestTokenOutputBuffersUTF8AndStop(t *testing.T) {
	tok := testTokenizer(t)
	var out strings.Builder
	o := tokenOutput{tok: tok, stops: []string{"END"}, emit: func(s string, _ bool) error {
		out.WriteString(s)
		return nil
	}}
	input := []byte("你好END extra")
	for i, v := range input {
		stop, err := o.accept(int(v))
		if err != nil {
			t.Fatal(err)
		}
		if stop {
			if i != len([]byte("你好END"))-1 {
				t.Fatalf("stopped at %d", i)
			}
			break
		}
	}
	if out.String() != "你好" {
		t.Fatalf("got %q", out.String())
	}
}

func TestQwen4GGUF(t *testing.T) {
	path := os.Getenv("POLYSTRATA_TEST_GGUF")
	if path == "" {
		t.Skip("set POLYSTRATA_TEST_GGUF to the first shard of a Qwen4 GGUF")
	}
	meta, err := readTokenizerMetadata(path)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := newTokenizer(meta)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		text string
		ids  []int
	}{
		{"Hello, world!", []int{9419, 11, 1814, 0}},
		{"I'm sure they'll say it's DON'T-STOP, wasn't it?", []int{40, 2688, 2617, 781, 3172, 1910, 424, 579, 42803, 16813, 12, 48964, 11, 5532, 914, 424, 30}},
		{"你好，世界！", []int{109266, 3709, 96748, 6115}},
		{" <think>", []int{361, 26003, 29}},
	}
	for _, test := range tests {
		got, err := tok.encodeText(context.Background(), nil, test.text, 512)
		if err != nil || !slices.Equal(got, test.ids) {
			t.Errorf("%q: got %v (%v), want %v", test.text, got, err, test.ids)
		}
	}
	got, err := tok.prompt(context.Background(), []chatMessage{{Role: "user", Content: "Write a Python function to merge two sorted linked lists. <think>"}}, "high", 512)
	want := []int{
		248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
		248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
		248046, 198, 248045, 74455, 198, 248068,
	}
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("official prompt vector: got %v (%v), want %v", got, err, want)
	}
}

func TestHTTPAndCancelRecovery(t *testing.T) {
	t.Setenv("POLYSTRATA_FAKE_ENGINE", "1")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	e, err := startEngine(ctx, engineConfig{Executable: os.Args[0], Args: []string{"-test.run=^TestEngineChild$", "--", "--native-test-arg"}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.close()
	a := &api{engine: e, model: "test-model", tok: testTokenizer(t)}
	const base = `{"model":"test-model","messages":[{"role":"user","content":"Hi"}]`
	post := func(ctx context.Context, output *streamRecorder, body string) {
		r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)).WithContext(ctx)
		a.routes().ServeHTTP(output, r)
	}

	streamCtx, cancelStream := context.WithCancel(ctx)
	defer cancelStream()
	first := &streamRecorder{ResponseRecorder: httptest.NewRecorder(), firstToken: make(chan struct{})}
	tokenReady := first.firstToken
	firstDone := make(chan struct{})
	go func() {
		defer close(firstDone)
		post(streamCtx, first, base+`,"stream":true,"max_tokens":5}`)
	}()
	select {
	case <-tokenReady:
	case <-ctx.Done():
		t.Fatal("did not receive first streamed token")
	}
	cancelStream()
	<-firstDone

	second := &streamRecorder{ResponseRecorder: httptest.NewRecorder()}
	post(ctx, second, base+`,"temperature":0,"max_tokens":2}`)
	var got response
	if err := json.Unmarshal(second.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if second.Code != 200 || len(got.Choices) != 1 || got.Choices[0].Message.Content != "OK" ||
		got.Usage == nil || got.Usage.Completion != 2 || *got.Choices[0].Finish != "length" {
		t.Fatalf("unexpected non-streaming response after cancellation: %s", second.Body)
	}

	third := &streamRecorder{ResponseRecorder: httptest.NewRecorder()}
	post(ctx, third, base+`,"stream":true,"stream_options":{"include_usage":true},"max_tokens":2}`)
	body := third.Body.String()
	if !strings.Contains(body, `"completion_tokens":2`) ||
		!strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("unexpected SSE response: %s", body)
	}
}

type streamRecorder struct {
	*httptest.ResponseRecorder
	firstToken chan struct{}
}

func (r *streamRecorder) Write(b []byte) (int, error) {
	n, err := r.ResponseRecorder.Write(b)
	if r.firstToken != nil && strings.Contains(string(b), `"content":"A"`) {
		close(r.firstToken)
		r.firstToken = nil
	}
	return n, err
}

func TestEngineChild(t *testing.T) {
	if os.Getenv("POLYSTRATA_FAKE_ENGINE") != "1" {
		return
	}
	if !slices.Equal(os.Args[len(os.Args)-2:], []string{"--native-test-arg", "--serve"}) {
		os.Exit(2)
	}
	fmt.Println("READY 512 stop")
	in := bufio.NewScanner(os.Stdin)
	cancelPending := false
	ignoreStop := false
	for in.Scan() {
		line := in.Text()
		switch {
		case line == "QUIT":
			os.Exit(0)
		case strings.HasPrefix(line, "GEN 7 "):
			cancelPending = true
		case strings.HasPrefix(line, "GEN 9 "):
			ignoreStop = true
		case line == "STOP" && ignoreStop:
			continue
		case strings.HasPrefix(line, "GEN 11 "):
			for i := 1; i <= 6; i++ {
				time.Sleep(50 * time.Millisecond)
				fmt.Printf("PP %d 6 0 0.0\n", i)
			}
			fmt.Println("T 65\nDONE 1 20 0 0 stop")
		case strings.HasPrefix(line, "GEN 5 "):
			cancelPending = true
			fmt.Println("T 65")
		case line == "STOP" && cancelPending:
			// A token already en route must be discarded before the next request.
			fmt.Println("T 88\nDONE 2 20 0 0 cancel")
			cancelPending = false
		case strings.HasPrefix(line, "GEN 3 "):
			fmt.Println("T 258\nT 82\nT 259\nDONE 3 21 0 0 length")
		case strings.HasPrefix(line, "GEN 2 ") && !cancelPending:
			fmt.Println("T 79\nT 75\nDONE 2 20 0 0 length")
		default:
			fmt.Println("ERR unexpected test command")
		}
	}
	os.Exit(0)
}
