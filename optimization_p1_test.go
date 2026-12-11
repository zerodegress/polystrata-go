package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"strings"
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

func TestCompletionMetrics(t *testing.T) {
	m := parseCompletionMetrics(strings.Fields("DONE 8 10 4 20 length 2 4 6 100 120 3 4 1.5 4 1"), 8)
	if m == nil || m.Prompt != 10 || m.Finish != "length" || *m.PrefillRate != 1000 || *m.DecodeRate != 400 ||
		*m.AcceptanceRate != 0.5 || *m.ExpertsFromVRAM != 100 || *m.Experts != 120 || *m.RAMBlobs != 3 ||
		*m.FileBlobs != 4 || *m.FileMB != 1.5 || *m.Offloaded != 1 {
		t.Fatalf("unexpected metrics: %+v", m)
	}
	legacy := parseCompletionMetrics(strings.Fields("DONE 8 10 4 20 stop"), 8)
	if legacy == nil || legacy.DraftsOffered != nil || legacy.PromptRead != nil {
		t.Fatalf("unexpected legacy metrics: %+v", legacy)
	}
	if m := parseCompletionMetrics(strings.Fields("DONE 8 10 NaN 20 stop"), 8); m != nil {
		t.Fatalf("expected invalid timing to be dropped: %+v", m)
	}
}
