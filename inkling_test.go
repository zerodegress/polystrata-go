package main

import (
	"context"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestInklingSplit(t *testing.T) {
	text := "HTTPServer wasn't 123456!"
	var got []string
	for text != "" {
		n := splitPiece(text, inklingPieces)
		got = append(got, text[:n])
		text = text[n:]
	}
	if want := []string{"HTTPServer", " wasn't", " ", "123", "456", "!"}; !slices.Equal(got, want) {
		t.Fatal(got)
	}
}

func TestInklingTemplate(t *testing.T) {
	var out strings.Builder
	add := func(s string) { out.WriteString(s) }
	r := &chatRequest{Effort: "low", Messages: []chatMessage{{Role: "system", Content: "Brief."}, {Role: "user", Content: "Hi"}}}
	if err := inklingPrompt(r, add, add, nil); err != nil {
		t.Fatal(err)
	}
	want := "<|message_system|><|content_text|>Brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
	if out.String() != want {
		t.Fatal(out.String())
	}
}

func TestInklingNativeBlocks(t *testing.T) {
	tok := testTokenizer(t)
	for _, s := range []string{"<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|content_invoke_tool_json|>"} {
		tok.special[s] = len(tok.pieces)
		tok.pieces = append(tok.pieces, "")
		tok.control = append(tok.control, true)
	}
	tok.indexSpecial()
	var content, reason strings.Builder
	sink := &tokenOutput{tok: tok, emit: func(s string, thinking bool) error {
		if thinking {
			reason.WriteString(s)
		} else {
			content.WriteString(s)
		}
		return nil
	}}
	out := inklingOutput{toolOutput: &toolOutput{text: sink, policy: toolPolicy{allowed: map[string]toolSchema{"run": {}}}}}
	for _, part := range []string{"<|message_model|>", "<|content_thinking|>", "why", "<|end_message|>", "<|message_model|>", "<|content_text|>", "yes", "<|end_message|>", "<|message_model|>", "run", "<|content_invoke_tool_json|>", `{"name":"run","args":{"x":"`, "<|end_message|>", `"}}`, "<|end_message|>"} {
		if id, ok := tok.special[part]; ok {
			if _, err := out.accept(id); err != nil {
				t.Fatal(err)
			}
			continue
		}
		for _, b := range []byte(part) {
			if _, err := out.accept(int(b)); err != nil {
				t.Fatal(err)
			}
		}
	}
	finish, err := out.finish("stop")
	if err != nil || finish != "tool_calls" || len(out.calls) != 1 || reason.String() != "why" || content.String() != "yes" {
		t.Fatal(finish, out.calls, reason.String(), content.String(), err)
	}
}

func TestInklingGoldenTokens(t *testing.T) {
	path := os.Getenv("POLYSTRATA_INKLING_GOLDEN")
	if path == "" {
		t.Skip("requires upstream golden vectors and GGUF")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var vectors struct {
		Tokens []struct {
			Name, Text   string
			IDs          []int
			ParseSpecial bool `json:"parse_special"`
		}
	}
	if err = json.Unmarshal(raw, &vectors); err != nil {
		t.Fatal(err)
	}
	m, err := readTokenizerMetadata(os.Getenv("POLYSTRATA_INKLING_GGUF"))
	if err != nil {
		t.Fatal(err)
	}
	tok, err := newTokenizer(m)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, v := range vectors.Tokens {
		if v.ParseSpecial && strings.Contains(v.Text, "<|") {
			continue
		}
		ids, err := tok.encodeText(context.Background(), nil, v.Text, 8192)
		if err != nil || !slices.Equal(ids, v.IDs) {
			t.Errorf("%s: got %v want %v (%v)", v.Name, ids, v.IDs, err)
		}
		count++
	}
	if count == 0 {
		t.Fatal("empty golden vectors")
	}
	t.Logf("checked %d plain-text vectors", count)
}
