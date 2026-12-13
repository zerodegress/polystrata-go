package main

import (
	"container/heap"
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

var errPromptTooLong = errors.New("prompt and generation budget exceed the model context window")

type tokenPair struct{ left, right string }
type qwenTokenizer struct {
	inkling       bool
	plain         map[string]int
	ranks         map[tokenPair]int
	special       map[string]int
	pieces        []string
	control       []bool
	types         []uint32
	eos           int
	maxPieceBytes int
}

func byteAlphabet() map[rune]byte {
	out := make(map[rune]byte, 256)
	offset := rune(256)
	for i := range 256 {
		r := rune(i)
		if !(i >= 33 && i <= 126 || i >= 161 && i <= 172 || i >= 174 && i <= 255) {
			r = offset
			offset++
		}
		out[r] = byte(i)
	}
	return out
}

func newTokenizer(m tokenizerMetadata) (*qwenTokenizer, error) {
	inkling := (m.architecture == "inkling2" || m.architecture == "inkling2_loop") && m.pre == "inkling2"
	if m.model != "gpt2" || !(inkling || m.architecture == "qwen4exp" && m.pre == "qwen4") {
		return nil, fmt.Errorf("unsupported GGUF tokenizer %q/%q/%q", m.architecture, m.model, m.pre)
	}
	if len(m.tokens) == 0 || len(m.types) != len(m.tokens) || len(m.merges) == 0 || !m.hasEOS || int(m.eos) >= len(m.tokens) {
		return nil, errors.New("incomplete GGUF tokenizer metadata")
	}
	t := &qwenTokenizer{inkling: inkling,
		plain: make(map[string]int, len(m.tokens)), ranks: make(map[tokenPair]int, len(m.merges)),
		special: make(map[string]int), pieces: make([]string, len(m.tokens)),
		control: make([]bool, len(m.tokens)), types: m.types, eos: int(m.eos),
	}
	alphabet := byteAlphabet()
	unmap := func(s string) (string, bool) {
		out := make([]byte, 0, len(s))
		for _, r := range s {
			b, ok := alphabet[r]
			if !ok {
				return "", false
			}
			out = append(out, b)
		}
		return string(out), true
	}
	for id, s := range m.tokens {
		if m.types[id] == 3 || m.types[id] == 4 {
			t.special[s], t.control[id] = id, true
			continue
		}
		raw, ok := unmap(s)
		if !ok || raw == "" {
			continue
		}
		t.pieces[id] = raw
		t.plain[raw] = id
		t.maxPieceBytes = max(t.maxPieceBytes, len(raw))
	}
	for i := range 256 {
		if _, ok := t.plain[string([]byte{byte(i)})]; !ok {
			return nil, fmt.Errorf("tokenizer is missing byte %d", i)
		}
	}
	required := []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>"}
	if inkling {
		required = []string{"<|message_user|>", "<|message_system|>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"}
	}
	for _, s := range required {
		if _, ok := t.special[s]; !ok {
			return nil, fmt.Errorf("tokenizer is missing %s", s)
		}
	}
	for rank, line := range m.merges {
		left, right, ok := strings.Cut(line, " ")
		a, aOK := unmap(left)
		b, bOK := unmap(right)
		if !ok || !aOK || !bOK || a == "" || b == "" {
			return nil, fmt.Errorf("invalid merge at rank %d", rank)
		}
		t.ranks[tokenPair{a, b}] = rank
	}
	return t, nil
}

// Qwen4 uses the Qwen35 split rules. Go's RE2 does not have lookahead.
// The final whitespace alternatives are handled below.
var qwenPieces = regexp.MustCompile(`^(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|^[^\r\n\pL\pN]?[\pL\pM]+|^\pN|^ ?[^\pZ\x09-\x0d\x{85}\pL\pM\pN]+[\r\n]*|^[\pZ\x09-\x0d\x{85}]*[\r\n]+`)

var inklingPieces = regexp.MustCompile(`^(?:[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]*[\p{Ll}\p{Lm}\p{Lo}\pM]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]+[\p{Ll}\p{Lm}\p{Lo}\pM]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\pN{1,3}| ?[^\pZ\x09-\x0d\x{85}\pL\pN]+[\r\n/]*|[\pZ\x09-\x0d\x{85}]*[\r\n]+)`)

func splitPiece(s string, pattern *regexp.Regexp) int {
	if m := pattern.FindStringIndex(s); m != nil {
		return m[1]
	}
	last, end := 0, 0
	for i, r := range s {
		if !unicode.IsSpace(r) {
			if last > 0 {
				return last
			}
			break
		}
		last, end = i, i+utf8.RuneLen(r)
	}
	if end == 0 {
		_, end = utf8.DecodeRuneInString(s)
	}
	return end
}

// A symbol's byte offset is its index. Each live symbol has at most one
// candidate (the pair with its right neighbour), updated in place on merge.
type symbol struct {
	prev, next      int
	rank, heapIndex int
}

type mergeHeap struct {
	symbols    []symbol
	candidates []int
}

func (h *mergeHeap) Len() int { return len(h.candidates) }
func (h *mergeHeap) Less(i, j int) bool {
	a, b := h.candidates[i], h.candidates[j]
	x, y := h.symbols[a].rank, h.symbols[b].rank
	return x < y || x == y && a < b
}
func (h *mergeHeap) Swap(i, j int) {
	a, b := h.candidates[i], h.candidates[j]
	h.candidates[i], h.candidates[j] = b, a
	h.symbols[a].heapIndex, h.symbols[b].heapIndex = j, i
}
func (h *mergeHeap) Push(v any) {
	i := v.(int)
	h.symbols[i].heapIndex = len(h.candidates)
	h.candidates = append(h.candidates, i)
}
func (h *mergeHeap) Pop() any {
	last := len(h.candidates) - 1
	i := h.candidates[last]
	h.candidates = h.candidates[:last]
	h.symbols[i].heapIndex = -1
	return i
}

func (t *qwenTokenizer) encodePiece(ctx context.Context, out []int, piece string, limit int) ([]int, error) {
	if id, ok := t.plain[piece]; ok && t.types[id] != 5 {
		return append(out, id), nil
	}
	n := len(piece)
	symbols := make([]symbol, n)
	h := &mergeHeap{symbols: symbols, candidates: make([]int, 0, n)}
	update := func(i int) {
		if i < 0 {
			return
		}
		left := &symbols[i]
		j := left.next
		rank, ok := 0, false
		if j < n {
			rank, ok = t.ranks[tokenPair{piece[i:j], piece[j:symbols[j].next]}]
		}
		if !ok {
			if left.heapIndex >= 0 {
				heap.Remove(h, left.heapIndex)
			}
			return
		}
		left.rank = rank
		if left.heapIndex >= 0 {
			heap.Fix(h, left.heapIndex)
		} else {
			heap.Push(h, i)
		}
	}
	for i := n - 1; i >= 0; i-- {
		if i%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		symbols[i] = symbol{prev: i - 1, next: i + 1, heapIndex: -1}
		update(i)
	}
	for merges := 0; h.Len() > 0; merges++ {
		if merges%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		i := heap.Pop(h).(int)
		j := symbols[i].next
		if symbols[j].heapIndex >= 0 {
			heap.Remove(h, symbols[j].heapIndex)
		}
		next := symbols[j].next
		symbols[i].next = next
		if next < n {
			symbols[next].prev = i
		}
		update(i)
		update(symbols[i].prev)
	}
	for i := 0; i < n; i = symbols[i].next {
		if len(out) >= limit {
			return nil, errPromptTooLong
		}
		if len(out)%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		id, ok := t.plain[piece[i:symbols[i].next]]
		if !ok {
			return nil, errors.New("BPE merge produced an unknown token")
		}
		out = append(out, id)
	}
	return out, nil
}

func (t *qwenTokenizer) encodeText(ctx context.Context, out []int, s string, limit int) ([]int, error) {
	for s != "" {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Reject impossible prompts before allocating the merge heap.
		if len(out) >= limit || (len(s)-1)/t.maxPieceBytes >= limit-len(out) {
			return nil, errPromptTooLong
		}
		pattern := qwenPieces
		if t.inkling {
			pattern = inklingPieces
		}
		n := splitPiece(s, pattern)
		var err error
		out, err = t.encodePiece(ctx, out, s[:n], limit)
		if err != nil {
			return nil, err
		}
		s = s[n:]
	}
	return out, nil
}

func (t *qwenTokenizer) prompt(ctx context.Context, messages []chatMessage, effort string, limit int) ([]int, error) {
	return t.requestPrompt(ctx, &chatRequest{Messages: messages, Effort: effort}, limit)
}
func (t *qwenTokenizer) requestPrompt(ctx context.Context, r *chatRequest, limit int) ([]int, error) {
	effort := r.Effort
	var ids []int
	var encodeErr error
	addText := func(text string) {
		if encodeErr == nil {
			ids, encodeErr = t.encodeText(ctx, ids, text, limit)
		}
	}
	addSpecial := func(token string) {
		if encodeErr != nil {
			return
		}
		if len(ids) >= limit {
			encodeErr = errPromptTooLong
			return
		}
		id, ok := t.special[token]
		if !ok {
			encodeErr = fmt.Errorf("missing tokenizer control %s", token)
			return
		}
		ids = append(ids, id)
	}
	imageRows := func(p contentPart) {
		token := "<|image_pad|>"
		if t.inkling {
			token = "<|unused_200054|>"
		}
		if p.rows <= 0 || p.rows > limit-len(ids) {
			encodeErr = errPromptTooLong
			return
		}
		for range p.rows {
			addSpecial(token)
		}
		r.imagePad = t.special[token]
	}
	if t.inkling {
		if err := inklingPrompt(r, addText, addSpecial, imageRows); err != nil {
			return nil, err
		}
		return ids, encodeErr
	}
	// Content is byte-BPE encoded separately from template control tokens.
	addSpecial("<|im_start|>")
	addText("system\nReasoning effort is set to " + effort + ".")
	r.renderTools(addText, addSpecial)
	addSpecial("<|im_end|>")
	addText("\n")
	for _, m := range r.Messages {
		if encodeErr != nil {
			return nil, encodeErr
		}
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		addSpecial("<|im_start|>")
		if role == "assistant" {
			addText("assistant\n")
			addSpecial("<think>")
			addText(strings.TrimSpace(m.Reasoning))
			addSpecial("</think>")
			addText(strings.TrimSpace(m.Content))
			for _, call := range m.ToolCalls {
				call.Function.render(addText, addSpecial)
			}
		} else {
			if len(m.parts) == 0 {
				addText(role + "\n" + m.Content)
			} else {
				var text strings.Builder
				text.WriteString(role + "\n")
				for _, p := range m.parts {
					if !p.image {
						text.WriteString(p.text)
						continue
					}
					addText(text.String())
					text.Reset()
					addSpecial("<|vision_start|>")
					imageRows(p)
					addSpecial("<|vision_end|>")
				}
				addText(text.String())
			}
			if role == "tool" {
				addText("\n")
			}
		}
		addSpecial("<|im_end|>")
		addText("\n")
	}
	addSpecial("<|im_start|>")
	addText("assistant\n")
	addSpecial("<think>")
	if effort == "off" || r.policy.forced != "" {
		addSpecial("</think>")
	}
	if r.policy.forced != "" {
		addSpecial(toolOpen)
		addText("\n" + r.policy.forced)
	}
	return ids, encodeErr
}
