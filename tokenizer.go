package main

import (
	"container/heap"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

type tokenPair struct{ left, right string }
type qwenTokenizer struct {
	plain   map[string]int
	ranks   map[tokenPair]int
	special map[string]int
	pieces  []string
	control []bool
	types   []uint32
	eos     int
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
	if m.architecture != "qwen4exp" || m.model != "gpt2" || m.pre != "qwen4" {
		return nil, fmt.Errorf("expected Qwen4 GGUF (qwen4exp/gpt2/qwen4), got %q/%q/%q", m.architecture, m.model, m.pre)
	}
	if len(m.tokens) == 0 || len(m.types) != len(m.tokens) || len(m.merges) == 0 || !m.hasEOS || int(m.eos) >= len(m.tokens) {
		return nil, errors.New("incomplete Qwen4 tokenizer metadata")
	}
	t := &qwenTokenizer{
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
	}
	for i := range 256 {
		if _, ok := t.plain[string([]byte{byte(i)})]; !ok {
			return nil, fmt.Errorf("tokenizer is missing byte %d", i)
		}
	}
	for _, s := range []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>"} {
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

func nextPiece(s string) int {
	if m := qwenPieces.FindStringIndex(s); m != nil {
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

type mergeCandidate struct {
	rank, left, right   int
	leftText, rightText string
}

type mergeHeap []mergeCandidate

func (h mergeHeap) Len() int { return len(h) }
func (h mergeHeap) Less(i, j int) bool {
	a, b := h[i], h[j]
	return a.rank < b.rank || a.rank == b.rank && a.left < b.left
}
func (h mergeHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *mergeHeap) Push(v any)   { *h = append(*h, v.(mergeCandidate)) }
func (h *mergeHeap) Pop() any {
	old := *h
	v := old[len(old)-1]
	*h = old[:len(old)-1]
	return v
}

func (t *qwenTokenizer) encodePiece(out []int, piece string) ([]int, error) {
	if id, ok := t.plain[piece]; ok && t.types[id] != 5 { // Qwen4 applies ignore_merges.
		return append(out, id), nil
	}
	type symbol struct {
		start, end, prev, next int
	}
	symbols := make([]symbol, len(piece))
	for i := range symbols {
		symbols[i] = symbol{i, i + 1, i - 1, i + 1}
	}
	symbols[len(symbols)-1].next = -1
	var candidates mergeHeap
	push := func(i, j int) {
		if i < 0 || j < 0 {
			return
		}
		a, b := symbols[i], symbols[j]
		left, right := piece[a.start:a.end], piece[b.start:b.end]
		if rank, ok := t.ranks[tokenPair{left, right}]; ok {
			heap.Push(&candidates, mergeCandidate{rank, i, j, left, right})
		}
	}
	for i := 0; i+1 < len(symbols); i++ {
		push(i, i+1)
	}
	for candidates.Len() > 0 {
		m := heap.Pop(&candidates).(mergeCandidate)
		a, b := &symbols[m.left], &symbols[m.right]
		if a.start < 0 || b.start < 0 || a.next != m.right ||
			piece[a.start:a.end] != m.leftText || piece[b.start:b.end] != m.rightText {
			continue
		}
		a.end, a.next, b.start = b.end, b.next, -1
		if a.next >= 0 {
			symbols[a.next].prev = m.left
		}
		push(a.prev, m.left)
		push(m.left, a.next)
	}
	for i := 0; i >= 0; i = symbols[i].next {
		s := symbols[i]
		id, ok := t.plain[piece[s.start:s.end]]
		if !ok {
			return nil, errors.New("BPE merge produced an unknown token")
		}
		out = append(out, id)
	}
	return out, nil
}

func (t *qwenTokenizer) encodeText(out []int, s string) ([]int, error) {
	for s != "" {
		n := nextPiece(s)
		var err error
		out, err = t.encodePiece(out, s[:n])
		if err != nil {
			return nil, err
		}
		s = s[n:]
	}
	return out, nil
}

func (t *qwenTokenizer) prompt(messages []chatMessage, effort string) ([]int, error) {
	var ids []int
	var encodeErr error
	addText := func(text string) {
		if encodeErr == nil {
			ids, encodeErr = t.encodeText(ids, text)
		}
	}
	addSpecial := func(token string) { ids = append(ids, t.special[token]) }
	// Content is byte-BPE encoded separately from template control tokens.
	addSpecial("<|im_start|>")
	addText("system\nReasoning effort is set to " + effort + ".")
	addSpecial("<|im_end|>")
	addText("\n")
	for _, m := range messages {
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
		} else {
			addText(role + "\n" + m.Content)
		}
		addSpecial("<|im_end|>")
		addText("\n")
	}
	addSpecial("<|im_start|>")
	addText("assistant\n")
	addSpecial("<think>")
	if effort == "off" {
		addSpecial("</think>")
	}
	return ids, encodeErr
}
