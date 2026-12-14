package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func toolTokenizer(t *testing.T) *qwenTokenizer {
	tok := testTokenizer(t)
	for _, tag := range []string{toolOpen, toolClose} {
		tok.special[tag] = len(tok.pieces)
		tok.pieces = append(tok.pieces, "")
		tok.control = append(tok.control, true)
	}
	tok.indexSpecial()
	return tok
}

func TestToolHistoryAndChoice(t *testing.T) {
	tok := toolTokenizer(t)
	var req chatRequest
	if err := json.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"weather"}],"tools":[{"type":"function","function":{"name":"weather"}},{"type":"function","function":{"name":"other"}}],"tool_choice":{"type":"function","function":{"name":"weather"}}}`), &req); err != nil {
		t.Fatal(err)
	}
	if err := req.validate("m"); err != nil {
		t.Fatal(err)
	}
	render := func() string {
		ids, err := tok.requestPrompt(context.Background(), &req, 4096)
		if err != nil {
			t.Fatal(err)
		}
		var b strings.Builder
		for _, id := range ids {
			if tok.control[id] {
				for k, v := range tok.special {
					if id == v {
						b.WriteString(k)
					}
				}
			} else {
				b.WriteString(tok.pieces[id])
			}
		}
		return b.String()
	}
	if s := render(); !strings.Contains(s, `"name":"weather"`) || strings.Contains(s, `"name":"other"`) || !strings.HasSuffix(s, "<tool_call>\n<function=weather>\n") {
		t.Fatal(s)
	}
	req.ToolChoice = json.RawMessage(`"none"`)
	call := func(id string) toolCall {
		return toolCall{ID: id, Type: "function", Function: functionCall{Name: "weather", Arguments: `{"city":"Paris"}`}}
	}
	req.Messages = append(req.Messages, chatMessage{Role: "assistant", ToolCalls: []toolCall{call("a"), call("b")}},
		chatMessage{Role: "tool", ToolCallID: "b", Content: "second"}, chatMessage{Role: "tool", ToolCallID: "a", Content: "first"})
	if err := req.validate("m"); err != nil {
		t.Fatal(err)
	}
	if s := render(); strings.Contains(s, "<tools>") || !strings.Contains(s, "<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>") {
		t.Fatal(s)
	}
	req.Messages[3].ToolCallID = "unknown"
	if err := req.validate("m"); err == nil {
		t.Fatal("accepted unmatched tool result")
	}
}

func TestToolOutput(t *testing.T) {
	tok := toolTokenizer(t)
	var schema toolSchema
	if err := json.Unmarshal([]byte(`{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}`), &schema); err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	newOutput := func() *toolOutput {
		return &toolOutput{text: &tokenOutput{tok: tok, emit: func(s string, _ bool) error { text.WriteString(s); return nil }}, policy: toolPolicy{allowed: map[string]toolSchema{"weather": schema}}}
	}
	feed := func(o *toolOutput, s string) {
		for _, b := range []byte(s) {
			if stop, err := o.accept(int(b)); err != nil || stop {
				t.Fatalf("early stop %t, %v", stop, err)
			}
		}
	}
	o := newOutput()
	const jsonCall = `<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>`
	example := "```xml\n" + jsonCall + "\n```\n"
	feed(o, example+jsonCall)
	if _, err := o.accept(tok.special[toolOpen]); err != nil {
		t.Fatal(err)
	}
	feed(o, "\n<function=weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n")
	if _, err := o.accept(tok.special[toolClose]); err != nil {
		t.Fatal(err)
	}
	if reason, err := o.finish("stop"); err != nil || reason != "tool_calls" || len(o.calls) != 2 || text.String() != example {
		t.Fatalf("%v %s %+v %q", err, reason, o.calls, text.String())
	}
	if o.calls[1].Function.Arguments != `{"city":"123","days":2}` || o.calls[0].ID == o.calls[1].ID {
		t.Fatal(o.calls)
	}
	partial := newOutput()
	feed(partial, jsonCall+"<tool_call>\n<function=weather>")
	if reason, err := partial.finish("length"); err != nil || reason != "length" || len(partial.calls) != 0 {
		t.Fatal(reason, err)
	}
	for _, s := range []string{"<function=other></function>", "<function=weather></function>", `{"name":"other","arguments":{}}`} {
		if _, err := parseCall(s, o.policy.allowed); err == nil {
			t.Fatalf("accepted %q", s)
		}
	}
}

func TestToolParsingBoundaries(t *testing.T) {
	tok := toolTokenizer(t)
	for _, mode := range []string{"inline", "partial", "nested", "think", "quoted"} {
		var out strings.Builder
		o := toolOutput{policy: toolPolicy{allowed: map[string]toolSchema{"read": {}}}, text: &tokenOutput{tok: tok, emit: func(s string, b bool) error { out.WriteString(s); return nil }}}
		feed := func(s string) {
			for _, b := range []byte(s) {
				if _, err := o.accept(int(b)); err != nil {
					t.Fatal(mode, err)
				}
			}
		}
		call := "<tool_call><function=read></function></tool_call>"
		reason := "stop"
		switch mode {
		case "inline":
			feed("Checking now. " + call)
		case "partial":
			feed(call + "\n<tool_ca")
			reason = "length"
		case "nested":
			feed("<tool_call><function=read><parameter=text>show </tool_call> here</parameter></function></tool_call>")
		case "think":
			o.accept(tok.special["<think>"])
			feed(call)
			o.accept(tok.special["</think>"])
		case "quoted":
			feed("Example: `")
			o.accept(tok.special[toolOpen])
			feed("<function=read></function>")
			o.accept(tok.special[toolClose])
			feed("`")
		}
		fin, err := o.finish(reason)
		want := "stop"
		if mode == "inline" || mode == "nested" {
			want = "tool_calls"
		}
		if mode == "partial" {
			want = "length"
		}
		if err != nil || fin != want || (len(o.calls) > 0) != (want == "tool_calls") {
			t.Fatalf("%s finish=%s calls=%d text=%q err=%v", mode, fin, len(o.calls), out.String(), err)
		}
	}
	var schema toolSchema
	json.Unmarshal([]byte(`{"properties":{"count":{"type":"integer"},"id":{"type":["string","null"]}}}`), &schema)
	f, e := parseCall("<function=read><parameter=count>wrong</parameter><parameter=id>123</parameter></function>", map[string]toolSchema{"read": schema})
	if e == nil {
		t.Fatalf("invalid integer accepted: %+v", f)
	}
	f, e = parseCall("<function=read><parameter=id>123</parameter></function>", map[string]toolSchema{"read": schema})
	if e != nil || f.Arguments != `{"id":"123"}` {
		t.Fatal(f, e)
	}
	f, e = parseCall("<function=read><parameter=id>hi\xe9\xb9!</parameter></function>", map[string]toolSchema{"read": schema})
	if e != nil || f.Arguments != "{\"id\":\"hi\ufffd!\"}" {
		t.Fatalf("invalid UTF-8 should be sanitized, got %+v, err=%v", f, e)
	}
}
