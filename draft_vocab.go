package main

import (
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"
	"unicode/utf8"
)

// The source and redistribution notice for this seed are in assets/.
//
//go:embed assets/draft_vocab_en.bin
var englishDraftSeed []byte

// Fingerprint of the Qwen4 tokenizer used to verify the bundled ID list.
const englishSeedTokenizer = "2f1ded2f936759e0a867e28701daa434c776084976be6745cc0d93cc7d207e08"

func tokenizerFingerprint(m tokenizerMetadata) string {
	h := sha256.New()
	writeStrings := func(values []string) {
		hashUint32(h, uint32(len(values)))
		for _, value := range values {
			hashUint32(h, uint32(len(value)))
			_, _ = io.WriteString(h, value)
		}
	}
	writeStrings([]string{m.architecture, m.model, m.pre})
	writeStrings(m.tokens)
	writeStrings(m.merges)
	hashUint32(h, uint32(len(m.types)))
	for _, kind := range m.types {
		hashUint32(h, kind)
	}
	hashUint32(h, m.eos)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func hashUint32(h hash.Hash, value uint32) {
	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], value)
	_, _ = h.Write(raw[:])
}

func cjkDraftRune(r rune) bool {
	// Match terminal/tools/draft_vocab.py --add cjk.
	for _, span := range [...][2]rune{
		{0x3400, 0x4dbf}, {0x4e00, 0x9fff}, {0xf900, 0xfaff}, {0x20000, 0x2fa1f},
		{0x3040, 0x30ff}, {0x31f0, 0x31ff}, {0xff66, 0xff9f},
		{0x1100, 0x11ff}, {0x3130, 0x318f}, {0xac00, 0xd7af},
		{0x3000, 0x303f}, {0xff00, 0xff65}, {0xffa0, 0xffef},
	} {
		if r >= span[0] && r <= span[1] {
			return true
		}
	}
	return false
}

func buildDraftVocabulary(tok *qwenTokenizer, seed []byte) []byte {
	out := append([]byte(nil), seed...)
	seen := make([]bool, len(tok.pieces))
	for i := 0; i < len(seed); i += 4 {
		seen[binary.LittleEndian.Uint32(seed[i:])] = true
	}
	for id, piece := range tok.pieces {
		if seen[id] || !utf8.ValidString(piece) {
			continue
		}
		for _, r := range piece {
			if cjkDraftRune(r) {
				out = binary.LittleEndian.AppendUint32(out, uint32(id))
				break
			}
		}
	}
	return out
}

func cachedDraftVocabulary(root, id string, m tokenizerMetadata, existing ...*qwenTokenizer) (string, error) {
	if id != englishSeedTokenizer {
		// The seed is an ordered list of IDs for a particular tokenizer.
		return "", nil
	}
	dir := filepath.Join(root, "v1", "tokenizers", id)
	path := filepath.Join(dir, "draft-vocab-base-v1.bin")
	if data, err := readSidecar(path, int64(len(m.tokens))*4); err == nil && validDraft(data, len(m.tokens)) {
		return path, nil
	}
	var tok *qwenTokenizer
	if len(existing) > 0 {
		tok = existing[0]
	}
	if tok == nil {
		var err error
		tok, err = newTokenizer(m)
		if err != nil {
			return "", err
		}
	}
	if !validDraft(englishDraftSeed, len(tok.pieces)) {
		return "", fmt.Errorf("invalid embedded English draft seed")
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	if err := writeOptimizationFile(path, buildDraftVocabulary(tok, englishDraftSeed)); err != nil {
		return "", err
	}
	return path, nil
}
