package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	profileName = "expert-profile.txt"
	draftName   = "draft-vocab.bin"
)

func optimizationDataDir(configured string) (string, error) {
	for _, path := range []string{configured, os.Getenv("POLYSTRATA_DATA_DIR")} {
		if path != "" {
			return path, nil
		}
	}
	if path := os.Getenv("LOCALAI_DATA_PATH"); path != "" {
		if path == "-" {
			return "-", nil
		}
		return filepath.Join(path, "polystrata-data"), nil
	}
	state := os.Getenv("XDG_STATE_HOME")
	if !filepath.IsAbs(state) {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		state = filepath.Join(home, ".local", "state")
	}
	return filepath.Join(state, "polystrata-go"), nil
}

func engineValues(args []string, flag string) []string {
	var values []string
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag {
			i++
			values = append(values, args[i])
		}
	}
	return values
}

func lastEngineValue(args []string, flag string) string {
	values := engineValues(args, flag)
	if len(values) == 0 {
		return ""
	}
	return values[len(values)-1]
}

func hasEngineOption(args []string, flags ...string) bool {
	for _, arg := range args {
		for _, flag := range flags {
			if arg == flag {
				return true
			}
		}
	}
	return false
}

func draftDiscoveryAllowed(args []string) bool {
	// This option or its environment equivalent requires a CUDA/HIP engine.
	// A curated MTP vocabulary would fail to load on Metal and SYCL.
	q4 := hasEngineOption(args, "--draft-head-q4") || os.Getenv("STRATA_QWEN4_DRAFT_HEAD_Q4") == "1"
	window, _ := strconv.Atoi(lastEngineValue(args, "--window"))
	return q4 && window != 1 &&
		!hasEngineOption(args, "--no-draft", "--draft-model", "--dflash2",
			"--batch-mtp", "--draft-vocab", "--draft-vocab-file") &&
		os.Getenv("STRATA_QWEN4_DRAFT_VOCAB_FILE") == "" &&
		os.Getenv("STRATA_POLY_DF2_VOCAB") == "" &&
		!strings.HasPrefix(os.Getenv("STRATA_QWEN4_DRAFT_HEAD2"), "1")
}

func modelFiles(cfg engineConfig, model string, count uint32) ([]string, error) {
	files := []string{model}
	explicit := engineValues(cfg.Args, "--shard")
	for _, shard := range explicit {
		files = append(files, resolve(cfg.Dir, shard))
	}
	ple := lastEngineValue(cfg.Args, "--ple-gguf")
	if len(explicit) == 0 && count > 1 {
		suffix := fmt.Sprintf("-00001-of-%05d.gguf", count)
		stem, matched := strings.CutSuffix(model, suffix)
		switch {
		case count > 99999:
			return nil, errors.New("invalid GGUF split count")
		case matched:
			for i := uint32(2); i <= count; i++ {
				shard := fmt.Sprintf("%s-%05d-of-%05d.gguf", stem, i, count)
				if ple != "" && i == count {
					if _, err := os.Stat(shard); errors.Is(err, os.ErrNotExist) {
						break
					}
				}
				files = append(files, shard)
			}
		case count == 2 && ple != "":
			// The engine supports a renamed trunk with an external PLE table.
		default:
			return nil, fmt.Errorf("cannot infer GGUF shards for %s", model)
		}
	}
	// Preserve the roles of optional files in the fingerprint.
	files = append(files, "")
	for _, option := range []string{"--ple-gguf", "--loop-adapter"} {
		value := lastEngineValue(cfg.Args, option)
		if value != "" {
			value = resolve(cfg.Dir, value)
		}
		files = append(files, value)
	}
	return files, nil
}

func modelFingerprint(files []string) (string, error) {
	h := sha256.New()
	// Sample each file independently, including shards supplied with --shard.
	// This is a cache key, not a verification of model contents.
	const sampleSize = 64 << 10
	for _, path := range files {
		if path == "" {
			_ = binary.Write(h, binary.LittleEndian, int64(-1))
			continue
		}
		if err := hashModelSample(h, path, sampleSize); err != nil {
			return "", fmt.Errorf("fingerprint %s: %w", path, err)
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

func hashModelSample(h io.Writer, path string, sampleSize int64) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() || st.Size() == 0 {
		return errors.New("expected a nonempty regular model file")
	}
	_ = binary.Write(h, binary.LittleEndian, st.Size())
	end := max(0, st.Size()-sampleSize)
	for _, start := range []int64{0, end / 2, end} {
		size := min(sampleSize, st.Size()-start)
		if _, err := io.CopyN(h, io.NewSectionReader(f, start, size), size); err != nil {
			return err
		}
	}
	return nil
}

func prepareOptimization(c config, tokenizer tokenizerMetadata, tok ...*qwenTokenizer) (engineConfig, *os.File) {
	cfg := c.Engine
	model := lastEngineValue(cfg.Args, "--model")
	profile := !hasEngineOption(cfg.Args, "--expert-profile")
	draft := draftDiscoveryAllowed(cfg.Args)
	if model == "" || (!profile && !draft && !c.AdaptiveVocab) {
		return cfg, nil
	}
	dir, err := optimizationDataDir(c.DataDir)
	if err != nil {
		log.Printf("optimization state unavailable: %v", err)
		return cfg, nil
	}
	if dir == "-" {
		return cfg, nil
	}
	// State paths are relative to the wrapper, even when the engine uses a
	// different working directory.
	dir, err = filepath.Abs(dir)
	if err != nil {
		log.Printf("optimization state unavailable: %v", err)
		return cfg, nil
	}

	model = resolve(cfg.Dir, model)
	m := tokenizer
	if model != c.Tokenizer {
		m, err = readTokenizerMetadata(model)
		if err != nil {
			log.Printf("optimization metadata unavailable for %s: %v", model, err)
			return cfg, nil
		}
	}
	if m.architecture != "qwen4exp" {
		return cfg, nil
	}
	profile = profile && m.blocks > m.nextn && m.experts > 0
	draft = draft && m.nextn > 0 && len(m.tokens) > 0
	if !profile && !draft && !c.AdaptiveVocab {
		return cfg, nil
	}
	files, err := modelFiles(cfg, model, m.shards)
	if err != nil {
		log.Printf("optimization state unavailable: %v", err)
		return cfg, nil
	}
	id, err := modelFingerprint(files)
	if err != nil {
		log.Printf("optimization state unavailable: %v", err)
		return cfg, nil
	}
	state := filepath.Join(dir, "v1", "models", id)
	if err := os.MkdirAll(state, 0700); err != nil {
		log.Printf("optimization state unavailable: %v", err)
		return cfg, nil
	}
	lease, err := lockProfile(filepath.Join(state, "profile.lock"))
	if err != nil {
		log.Printf("optimization state unavailable at %s: %v", state, err)
		return cfg, nil
	}

	cfg.Args = append([]string(nil), cfg.Args...)
	var tokenizerID string
	if draft || c.AdaptiveVocab {
		tokenizerID = tokenizerFingerprint(m)
	}
	if c.AdaptiveVocab && len(m.tokens) > 0 && len(m.tokens) == len(m.types) {
		path := filepath.Join(state, "token-frequency-v1-"+tokenizerID+".bin")
		cfg.frequency = openTokenFrequency(path, m.types)
	}
	if profile {
		target := filepath.Join(state, profileName)
		validate := func(data []byte) bool { return validProfile(data, m.blocks-m.nextn, m.experts) }
		seedOptimization(model, target, 4<<20, validate, profileName)
		cfg.Args = append(cfg.Args, "--expert-profile", target)
		log.Printf("collecting expert profile at %s", target)
	}
	if draft {
		target := filepath.Join(state, draftName)
		validate := func(data []byte) bool { return validDraft(data, len(m.tokens)) }
		hasSeed := seedOptimization(model, target, int64(len(m.tokens))*4, validate, "draft_vocab.bin", draftName)
		if cfg.frequency != nil && cfg.frequency.total() >= 1000 {
			var base []byte
			if hasSeed {
				base, _ = readSidecar(target, int64(len(m.tokens))*4)
			} else if tokenizerID == englishSeedTokenizer {
				base = englishDraftSeed
			}
			if adaptive := cfg.frequency.buildAdaptiveDraft(base); validDraft(adaptive, len(m.tokens)) {
				if err := writeOptimizationFile(target, adaptive); err != nil {
					log.Printf("write adaptive draft vocabulary: %v", err)
				} else {
					hasSeed = true
				}
			}
		}
		if hasSeed {
			cfg.Args = append(cfg.Args, "--draft-vocab-file", target)
			log.Printf("using draft vocabulary at %s", target)
		} else {
			var built *qwenTokenizer
			if len(tok) > 0 {
				built = tok[0]
			}
			target, err := cachedDraftVocabulary(dir, tokenizerID, m, built)
			if err != nil {
				log.Printf("generate base draft vocabulary: %v", err)
			} else if target != "" {
				cfg.Args = append(cfg.Args, "--draft-vocab-file", target)
				log.Printf("using generated base draft vocabulary at %s", target)
			}
		}
	}
	if !profile && cfg.frequency == nil {
		lease.Close()
		return cfg, nil
	}
	cfg.profileLease = lease
	return cfg, lease
}

// Prefer a model-specific companion file. A directory-level name is only
// unambiguous when the directory contains a single base model.
func sidecarPath(model string, names ...string) string {
	stemPath := strings.TrimSuffix(model, filepath.Ext(model))
	for _, name := range names {
		target := stemPath + "." + name
		if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
			return target
		}
	}
	dir := filepath.Dir(model)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	base := filepath.Base(model)
	stem, splitTail, split := strings.Cut(base, "-00001-of-")
	for _, entry := range entries {
		n := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(n, ".gguf") || n == base ||
			strings.HasPrefix(strings.ToLower(n), "mmproj") || (split && sameSplit(n, stem, splitTail)) {
			continue
		}
		return ""
	}
	for _, name := range names {
		target := filepath.Join(dir, name)
		if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
			return target
		}
	}
	return ""
}

func sameSplit(name, stem, tail string) bool {
	suffix, found := strings.CutPrefix(name, stem+"-")
	if !found {
		return false
	}
	number, rest, found := strings.Cut(suffix, "-of-")
	id, err := strconv.Atoi(number)
	return found && rest == tail && len(number) == 5 && err == nil && id > 1
}

func seedOptimization(model, target string, limit int64, valid func([]byte) bool, names ...string) bool {
	if data, err := readSidecar(target, limit); err == nil {
		return valid(data)
	} else if !errors.Is(err, os.ErrNotExist) {
		log.Printf("cannot read optimization file %s: %v", target, err)
		return false
	}
	source := sidecarPath(model, names...)
	if source == "" {
		return false
	}
	data, err := readSidecar(source, limit)
	if errors.Is(err, os.ErrNotExist) {
		return false
	}
	if err == nil && !valid(data) {
		err = errors.New("incompatible or invalid data")
	}
	if err == nil {
		err = writeOptimizationFile(target, data)
	}
	if err != nil {
		log.Printf("cannot import optimization file %s: %v", source, err)
		return false
	}
	return true
}

func readSidecar(path string, limit int64) ([]byte, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return nil, errors.New("expected a regular sidecar within size limit")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err == nil && int64(len(data)) > limit {
		err = errors.New("sidecar exceeds size limit")
	}
	return data, err
}

func writeOptimizationFile(path string, data []byte) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".import-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

func validDraft(data []byte, vocab int) bool {
	if len(data) == 0 || len(data)%4 != 0 || len(data)/4 > vocab {
		return false
	}
	seen := make([]bool, vocab)
	for i := 0; i < len(data); i += 4 {
		id := binary.LittleEndian.Uint32(data[i:])
		if uint64(id) >= uint64(vocab) || seen[id] {
			return false
		}
		seen[id] = true
	}
	return true
}

func validProfile(data []byte, layers, experts uint32) bool {
	s := bufio.NewScanner(bytes.NewReader(data))
	seen := make(map[[2]uint64]bool)
	for s.Scan() {
		fields := strings.Fields(s.Text())
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 3 {
			return false
		}
		layer, e1 := strconv.ParseUint(fields[0], 10, 32)
		expert, e2 := strconv.ParseUint(fields[1], 10, 32)
		count, e3 := strconv.ParseInt(fields[2], 10, 64)
		key := [2]uint64{layer, expert}
		if e1 != nil || e2 != nil || e3 != nil || layer >= uint64(layers) ||
			expert >= uint64(experts) || count <= 0 || seen[key] {
			return false
		}
		seen[key] = true
	}
	return s.Err() == nil && len(seen) > 0
}
