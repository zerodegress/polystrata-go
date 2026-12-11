package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"testing"
)

func TestBaseDraftVocabulary(t *testing.T) {
	model := os.Getenv("POLYSTRATA_TEST_GGUF")
	if model == "" {
		t.Skip("set POLYSTRATA_TEST_GGUF to a Qwen4 GGUF")
	}
	m, err := readTokenizerMetadata(model)
	if err != nil {
		t.Fatal(err)
	}
	id := tokenizerFingerprint(m)
	if id != englishSeedTokenizer {
		t.Skipf("tokenizer %s has no bundled seed", id)
	}
	dir := t.TempDir()
	path, err := cachedDraftVocabulary(dir, id, m)
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const upstream = "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91"
	if hash := fmt.Sprintf("%x", sha256.Sum256(got)); hash != upstream {
		t.Fatalf("generated %d ids, SHA-256 %s", len(got)/4, hash)
	}
	m.tokens[0] += "changed"
	if got, err := cachedDraftVocabulary(dir, tokenizerFingerprint(m), m); got != "" || err != nil {
		t.Fatalf("mismatched tokenizer received an embedded seed: %q, %v", got, err)
	}
}
