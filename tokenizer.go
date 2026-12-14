package main

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

var errPromptTooLong = errors.New("prompt and generation budget exceed the model context window")

// mergeRule is the BPE merge for a (left, right) symbol pair. IDs at or above
// len(pieces) name intermediate strings that are not vocabulary tokens.
type mergeRule struct{ rank, id int32 }

type qwenTokenizer struct {
	inkling       bool
	plain         map[string]int
	ranks         map[uint64]mergeRule // pairKey(left, right); no pointers for the GC to scan
	byteIDs       [256]int32
	special       map[string]int
	pieces        []string
	control       []bool
	types         []uint32
	eos           int
	maxPieceBytes int
	controls      controlIDs
	names         []string // control token text by ID, for decoding
}

// controlIDs caches the control tokens consulted for every generated token.
// A missing token is -1, which never equals a vocabulary ID.
type controlIDs struct {
	think, thinkEnd, imEnd                       int
	contentThinking, contentText, endMessage     int
	messageModel, invokeToolJSON, toolOpen, toolClose int
}

func pairKey(left, right int32) uint64 { return uint64(uint32(left))<<32 | uint64(uint32(right)) }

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
		plain: make(map[string]int, len(m.tokens)), ranks: make(map[uint64]mergeRule, len(m.merges)),
		special: make(map[string]int), pieces: make([]string, len(m.tokens)),
		control: make([]bool, len(m.tokens)), types: m.types, eos: int(m.eos),
	}
	alphabet := byteAlphabet()
	unmap := func(dst []byte, s string) ([]byte, bool) {
		for _, r := range s {
			b, ok := alphabet[r]
			if !ok {
				return dst, false
			}
			dst = append(dst, b)
		}
		return dst, true
	}
	// Decoded pieces share one backing string instead of one allocation each.
	arena := make([]byte, 0, len(m.tokens)*6)
	ends := make([]int32, len(m.tokens))
	for id, s := range m.tokens {
		ends[id] = -1
		if m.types[id] == 3 || m.types[id] == 4 {
			t.special[strings.Clone(s)], t.control[id] = id, true
			continue
		}
		start := len(arena)
		var ok bool
		arena, ok = unmap(arena, s)
		if !ok || len(arena) == start {
			arena = arena[:start]
			continue
		}
		ends[id] = int32(len(arena))
	}
	text := string(arena)
	start := 0
	for id, end := range ends {
		if end < 0 {
			continue
		}
		raw := text[start:end]
		start = int(end)
		t.pieces[id] = raw
		t.plain[raw] = id
		t.maxPieceBytes = max(t.maxPieceBytes, len(raw))
	}
	for i := range 256 {
		id, ok := t.plain[string([]byte{byte(i)})]
		if !ok {
			return nil, fmt.Errorf("tokenizer is missing byte %d", i)
		}
		t.byteIDs[i] = int32(id)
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
	// Merges may name strings that are not tokens. They get IDs past the
	// vocabulary so that every symbol is an integer.
	virtual := map[string]int32{}
	symbolID := func(b []byte) int32 {
		if id, ok := t.plain[string(b)]; ok {
			return int32(id)
		}
		if id, ok := virtual[string(b)]; ok {
			return id
		}
		id := int32(len(t.pieces) + len(virtual))
		virtual[string(b)] = id
		return id
	}
	var scratch []byte
	for rank, line := range m.merges {
		left, right, ok := strings.Cut(line, " ")
		var aOK, bOK bool
		scratch, aOK = unmap(scratch[:0], left)
		split := len(scratch)
		scratch, bOK = unmap(scratch, right)
		if !ok || !aOK || !bOK || split == 0 || split == len(scratch) {
			return nil, fmt.Errorf("invalid merge at rank %d", rank)
		}
		a, b := symbolID(scratch[:split]), symbolID(scratch[split:])
		t.ranks[pairKey(a, b)] = mergeRule{rank: int32(rank), id: symbolID(scratch)}
	}
	t.indexSpecial()
	return t, nil
}

// indexSpecial refreshes the caches derived from the special token table.
func (t *qwenTokenizer) indexSpecial() {
	id := func(name string) int {
		if v, ok := t.special[name]; ok {
			return v
		}
		return -1
	}
	t.controls = controlIDs{
		think: id("<think>"), thinkEnd: id("</think>"), imEnd: id("<|im_end|>"),
		contentThinking: id("<|content_thinking|>"), contentText: id("<|content_text|>"), endMessage: id("<|end_message|>"),
		messageModel: id("<|message_model|>"), invokeToolJSON: id("<|content_invoke_tool_json|>"),
		toolOpen: id(toolOpen), toolClose: id(toolClose),
	}
	t.names = make([]string, len(t.pieces))
	for name, v := range t.special {
		if v >= 0 && v < len(t.names) {
			t.names[v] = name
		}
	}
}

// Qwen4 uses the Qwen35 split rules. Go's RE2 does not have lookahead.
// The final whitespace alternatives are handled below.
var qwenPieces = regexp.MustCompile(`^(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|^[^\r\n\pL\pN]?[\pL\pM]+|^\pN|^ ?[^\pZ\x09-\x0d\x{85}\pL\pM\pN]+[\r\n]*|^[\pZ\x09-\x0d\x{85}]*[\r\n]+`)

var inklingPieces = regexp.MustCompile(`^(?:[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]*[\p{Ll}\p{Lm}\p{Lo}\pM]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]+[\p{Ll}\p{Lm}\p{Lo}\pM]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\pN{1,3}| ?[^\pZ\x09-\x0d\x{85}\pL\pN]+[\r\n/]*|[\pZ\x09-\x0d\x{85}]*[\r\n]+)`)

func splitPiece(s string, pattern *regexp.Regexp) int {
	if m := pattern.FindStringIndex(s); m != nil {
		return m[1]
	}
	return splitSpace(s)
}

// splitSpace emulates the \s+(?!\S) and \s+ alternatives.
func splitSpace(s string) int {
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

// ASCII classes of the Qwen split rules.
const (
	asciiOther = iota
	asciiLetter
	asciiDigit
	asciiSpace   // U+0020, the only ASCII \pZ
	asciiControl // \t, \v and \f
	asciiNewline // \r and \n
)

var asciiClass = func() (c [128]uint8) {
	for i := range c {
		switch {
		case i >= 'a' && i <= 'z' || i >= 'A' && i <= 'Z':
			c[i] = asciiLetter
		case i >= '0' && i <= '9':
			c[i] = asciiDigit
		case i == ' ':
			c[i] = asciiSpace
		case i == '\r' || i == '\n':
			c[i] = asciiNewline
		case i >= 0x09 && i <= 0x0d:
			c[i] = asciiControl
		}
	}
	return
}()

// splitQwen returns the length of the next Qwen piece. It scans ASCII text
// directly and falls back to the regular expression when a non-ASCII byte
// could change the result.
func splitQwen(s string) int {
	if n, ok := splitQwenASCII(s); ok {
		return n
	}
	return splitPiece(s, qwenPieces)
}

func splitQwenASCII(s string) (int, bool) {
	c := s[0]
	if c >= utf8.RuneSelf {
		return 0, false
	}
	class := func(i int) (uint8, bool) {
		if i >= len(s) {
			return asciiOther, false
		}
		if s[i] >= utf8.RuneSelf {
			return 0, false
		}
		return asciiClass[s[i]], true
	}
	// Runs stop at the first byte outside the class. A non-ASCII byte may
	// belong to the class, so the caller must fall back.
	run := func(i int, want uint8) (int, bool) {
		for ; i < len(s); i++ {
			if s[i] >= utf8.RuneSelf {
				return 0, false
			}
			if asciiClass[s[i]] != want {
				break
			}
		}
		return i, true
	}
	lower := func(i int) byte {
		if i < len(s) {
			return s[i] | 0x20
		}
		return 0
	}
	// 's|'t|'re|'ve|'m|'ll|'d
	if c == '\'' {
		switch lower(1) {
		case 's', 't', 'm', 'd':
			return 2, true
		case 'r', 'v':
			if lower(2) == 'e' {
				return 3, true
			}
		case 'l':
			if lower(2) == 'l' {
				return 3, true
			}
		}
	}
	first := asciiClass[c]
	// [^\r\n\pL\pN]?[\pL\pM]+
	if first == asciiLetter {
		return run(1, asciiLetter)
	}
	if first != asciiDigit && first != asciiNewline {
		next, ascii := class(1)
		if len(s) > 1 && !ascii {
			return 0, false
		}
		if next == asciiLetter {
			return run(2, asciiLetter)
		}
	}
	// \pN
	if first == asciiDigit {
		return 1, true
	}
	//  ?[^\pZ\x09-\x0d\x{85}\pL\pM\pN]+[\r\n]*
	at := 0
	if c == ' ' {
		at = 1
	}
	if next, ascii := class(at); next == asciiOther && (ascii || at < len(s) && s[at] < utf8.RuneSelf) {
		end, ok := run(at+1, asciiOther)
		if !ok {
			return 0, false
		}
		for end < len(s) && (s[end] == '\r' || s[end] == '\n') {
			end++
		}
		return end, true
	} else if at < len(s) && !ascii {
		return 0, false
	}
	// [\pZ\x09-\x0d\x{85}]*[\r\n]+
	end := 0
	for ; end < len(s); end++ {
		b := s[end]
		if b >= utf8.RuneSelf {
			return 0, false
		}
		if k := asciiClass[b]; k != asciiSpace && k != asciiControl && k != asciiNewline {
			break
		}
	}
	if end == 0 {
		// An ASCII symbol or control byte with no letter after it was
		// handled above, so this is unreachable for valid input.
		return 0, false
	}
	for i := end - 1; i >= 0; i-- {
		if s[i] == '\r' || s[i] == '\n' {
			return i + 1, true
		}
	}
	// No newline in the run: \s+(?!\S) and \s+.
	if end == len(s) {
		return end, true
	}
	if end > 1 {
		return end - 1, true
	}
	return 1, true
}

// A symbol's byte offset is its index. Each live symbol has at most one
// candidate (the pair with its right neighbour), updated in place on merge.
type symbol struct {
	prev, next      int32
	id              int32
	rank, heapIndex int32
	merged          int32
}

// bpeScratch is the reusable merge workspace of one encoder call.
type bpeScratch struct {
	symbols []symbol
	heap    []int32
}

var bpeScratchPool = sync.Pool{New: func() any { return new(bpeScratch) }}

func (h *bpeScratch) less(a, b int32) bool {
	x, y := h.symbols[a].rank, h.symbols[b].rank
	return x < y || x == y && a < b
}

func (h *bpeScratch) swap(i, j int) {
	a, b := h.heap[i], h.heap[j]
	h.heap[i], h.heap[j] = b, a
	h.symbols[a].heapIndex, h.symbols[b].heapIndex = int32(j), int32(i)
}

func (h *bpeScratch) up(j int) {
	for j > 0 {
		i := (j - 1) / 2
		if !h.less(h.heap[j], h.heap[i]) {
			break
		}
		h.swap(i, j)
		j = i
	}
}

func (h *bpeScratch) down(i int) bool {
	start, n := i, len(h.heap)
	for {
		l := 2*i + 1
		if l >= n {
			break
		}
		j := l
		if r := l + 1; r < n && h.less(h.heap[r], h.heap[l]) {
			j = r
		}
		if !h.less(h.heap[j], h.heap[i]) {
			break
		}
		h.swap(i, j)
		i = j
	}
	return i > start
}

func (h *bpeScratch) push(s int32) {
	h.symbols[s].heapIndex = int32(len(h.heap))
	h.heap = append(h.heap, s)
	h.up(len(h.heap) - 1)
}

func (h *bpeScratch) remove(i int) int32 {
	n := len(h.heap) - 1
	s := h.heap[i]
	if n != i {
		h.swap(i, n)
	}
	h.heap = h.heap[:n]
	h.symbols[s].heapIndex = -1
	if n != i {
		if !h.down(i) {
			h.up(i)
		}
	}
	return s
}

func (h *bpeScratch) fix(i int) {
	if !h.down(i) {
		h.up(i)
	}
}

func (t *qwenTokenizer) encodePiece(ctx context.Context, out []int, piece string, limit int, h *bpeScratch) ([]int, error) {
	if id, ok := t.plain[piece]; ok && t.types[id] != 5 {
		return append(out, id), nil
	}
	n := len(piece)
	if cap(h.symbols) < n {
		h.symbols = make([]symbol, n)
	}
	symbols := h.symbols[:n]
	h.symbols = symbols
	h.heap = h.heap[:0]
	update := func(i int32) {
		if i < 0 {
			return
		}
		left := &symbols[i]
		j := left.next
		var rule mergeRule
		ok := false
		if int(j) < n {
			rule, ok = t.ranks[pairKey(left.id, symbols[j].id)]
		}
		if !ok {
			if left.heapIndex >= 0 {
				h.remove(int(left.heapIndex))
			}
			return
		}
		left.rank, left.merged = rule.rank, rule.id
		if left.heapIndex >= 0 {
			h.fix(int(left.heapIndex))
		} else {
			h.push(i)
		}
	}
	for i := n - 1; i >= 0; i-- {
		if i%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		symbols[i] = symbol{prev: int32(i - 1), next: int32(i + 1), id: t.byteIDs[piece[i]], heapIndex: -1}
		update(int32(i))
	}
	for merges := 0; len(h.heap) > 0; merges++ {
		if merges%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		i := h.remove(0)
		j := symbols[i].next
		if symbols[j].heapIndex >= 0 {
			h.remove(int(symbols[j].heapIndex))
		}
		next := symbols[j].next
		symbols[i].next = next
		symbols[i].id = symbols[i].merged
		if int(next) < n {
			symbols[next].prev = i
		}
		update(i)
		update(symbols[i].prev)
	}
	for i := 0; i < n; i = int(symbols[i].next) {
		if len(out) >= limit {
			return nil, errPromptTooLong
		}
		if len(out)%1024 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		id := int(symbols[i].id)
		if id >= len(t.pieces) {
			return nil, errors.New("BPE merge produced an unknown token")
		}
		out = append(out, id)
	}
	return out, nil
}

func (t *qwenTokenizer) encodeText(ctx context.Context, out []int, s string, limit int) ([]int, error) {
	if s == "" {
		return out, ctx.Err()
	}
	h := bpeScratchPool.Get().(*bpeScratch)
	defer func() {
		// Keep pooled workspaces small; a huge single piece is rare.
		if cap(h.symbols) <= 1<<16 {
			bpeScratchPool.Put(h)
		}
	}()
	for pieces := 0; s != ""; pieces++ {
		if pieces%256 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Reject impossible prompts before allocating the merge heap.
		if len(out) >= limit || (len(s)-1)/t.maxPieceBytes >= limit-len(out) {
			return nil, errPromptTooLong
		}
		var n int
		if t.inkling {
			n = splitPiece(s, inklingPieces)
		} else {
			n = splitQwen(s)
		}
		var err error
		out, err = t.encodePiece(ctx, out, s[:n], limit, h)
		if err != nil {
			return nil, err
		}
		s = s[n:]
	}
	return out, nil
}

// promptCapacity estimates the token count of a request from its text size.
func promptCapacity(r *chatRequest, limit int) int {
	bytes := 256
	for _, m := range r.Messages {
		bytes += len(m.Content) + len(m.Reasoning) + 32
		for _, p := range m.parts {
			bytes += len(p.text)
			if p.image {
				bytes += p.rows * 3
			}
		}
		for _, c := range m.ToolCalls {
			bytes += len(c.Function.Name) + len(c.Function.Arguments) + 64
		}
	}
	for _, tool := range r.Tools {
		bytes += len(tool.Function.Name) + len(tool.Function.Description) + len(tool.Function.Parameters) + 64
	}
	return max(0, min(limit, bytes/3))
}

func (t *qwenTokenizer) prompt(ctx context.Context, messages []chatMessage, effort string, limit int) ([]int, error) {
	return t.requestPrompt(ctx, &chatRequest{Messages: messages, Effort: effort}, limit)
}
func (t *qwenTokenizer) requestPrompt(ctx context.Context, r *chatRequest, limit int) ([]int, error) {
	effort := r.Effort
	ids := make([]int, 0, promptCapacity(r, limit))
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
