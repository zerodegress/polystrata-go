//go:build linux || darwin

package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestManagedOptimization(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "model-00001-of-00002.gguf")
	shard := filepath.Join(dir, "model-00002-of-00002.gguf")
	write := func(path string, data []byte) {
		t.Helper()
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(model, []byte("model"))
	write(shard, []byte("shard 2"))
	write(filepath.Join(dir, profileName), []byte("0 1 42\n"))
	write(filepath.Join(dir, "draft_vocab.bin"), []byte{1, 0, 0, 0})

	// Keep shell descriptors open across simulated wrapper shutdown.
	fake := filepath.Join(dir, "engine")
	write(fake, []byte("#!/bin/sh\necho 'READY 256 stop'\nwhile read -r line; do [ \"$line\" != QUIT ] || exit 0; done\n"))
	if err := os.Chmod(fake, 0700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"STRATA_QWEN4_DRAFT_HEAD2", "STRATA_QWEN4_DRAFT_VOCAB_FILE", "STRATA_POLY_DF2_VOCAB"} {
		t.Setenv(name, "")
	}
	c := config{
		DataDir: filepath.Join(dir, "state"), Tokenizer: model,
		Engine: engineConfig{Executable: fake, Dir: dir, Args: []string{"--model", model, "--draft-head-q4"}},
	}
	m := tokenizerMetadata{architecture: "qwen4exp", blocks: 2, nextn: 1, experts: 2, shards: 2, tokens: []string{"a", "b"}}
	cfg, lease := prepareOptimization(c, m)
	if lease == nil {
		t.Fatal("expected a profile lease")
	}
	defer lease.Close()
	profile := lastEngineValue(cfg.Args, "--expert-profile")
	draft := lastEngineValue(cfg.Args, "--draft-vocab-file")
	for path, want := range map[string][]byte{profile: []byte("0 1 42\n"), draft: {1, 0, 0, 0}} {
		got, err := os.ReadFile(path)
		if err != nil || !bytes.Equal(got, want) || filepath.Dir(path) == dir {
			t.Fatalf("expected a managed copy at %q, got %v (%v)", path, got, err)
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	e, err := startEngine(ctx, cfg)
	lease.Close()
	if err != nil {
		t.Fatal(err)
	}
	defer e.close()
	busy, other := prepareOptimization(c, m)
	if other != nil {
		other.Close()
		t.Fatal("concurrent wrapper acquired the engine's lease")
	}
	if hasEngineOption(busy.Args, "--expert-profile", "--draft-vocab-file") {
		t.Fatal("concurrent wrapper received managed flags")
	}
	e.close()

	write(profile, []byte("0 1 50\n"))
	_, lease = prepareOptimization(c, m)
	if lease == nil {
		t.Fatal("expected lease after engine shutdown")
	}
	lease.Close()
	if got, err := os.ReadFile(profile); err != nil || string(got) != "0 1 50\n" {
		t.Fatalf("learned profile was replaced: %q (%v)", got, err)
	}
	write(shard, []byte("shard B"))
	changed, next := prepareOptimization(c, m)
	if next == nil {
		t.Fatal("expected a lease for new model fingerprint")
	}
	defer next.Close()
	if lastEngineValue(changed.Args, "--expert-profile") == profile {
		t.Fatal("replacement shard did not change fingerprint")
	}
}

func TestManagedOptimizationQwen4Sidecars(t *testing.T) {
	model := os.Getenv("POLYSTRATA_TEST_GGUF")
	if model == "" {
		t.Skip("set POLYSTRATA_TEST_GGUF to the first Qwen4 shard")
	}
	m, err := readTokenizerMetadata(model)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Dir(model)
	for _, name := range []string{profileName, "draft_vocab.bin"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Skip("requires a Qwen4 model with both companion files")
		}
	}
	for _, name := range []string{"STRATA_QWEN4_DRAFT_HEAD2", "STRATA_QWEN4_DRAFT_VOCAB_FILE", "STRATA_POLY_DF2_VOCAB"} {
		t.Setenv(name, "")
	}
	c := config{DataDir: t.TempDir(), Tokenizer: model, Engine: engineConfig{
		Dir: dir, Args: []string{"--model", model, "--window", "2", "--draft-head-q4"},
	}}
	cfg, lease := prepareOptimization(c, m)
	if lease == nil {
		t.Fatalf("expected managed profile (blocks=%d nextn=%d experts=%d)", m.blocks, m.nextn, m.experts)
	}
	defer lease.Close()
	for flag, name := range map[string]string{"--expert-profile": profileName, "--draft-vocab-file": "draft_vocab.bin"} {
		want, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		target := lastEngineValue(cfg.Args, flag)
		got, err := os.ReadFile(target)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s did not import companion %s (%v)", flag, name, err)
		}
	}
}

func TestQualifiedDraftSidecarInSharedDirectory(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "model.gguf")
	for _, name := range []string{"model.gguf", "other.gguf", "draft_vocab.bin", "model.draft-vocab.bin", "model.draft_vocab.bin"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte{1, 0, 0, 0}, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.draft_vocab.bin"), []byte{0, 0, 0, 0}, 0600); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(t.TempDir(), "cached.bin")
	validate := func(data []byte) bool { return validDraft(data, 1) }
	if !seedOptimization(model, target, 4, validate, "draft_vocab.bin", draftName) {
		t.Fatal("failed to import qualified draft companion")
	}
}
