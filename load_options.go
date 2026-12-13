package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	pb "polystrata-go/internal/backend"
)

var splitName = regexp.MustCompile("(?i)-([0-9]{5})-of-[0-9]{5}\\.gguf$")

func modelFile(path, size string, exclude ...string) (string, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !st.IsDir() {
		if !strings.EqualFold(filepath.Ext(path), ".gguf") {
			return "", errors.New("expected a GGUF file")
		}
		if m := splitName.FindStringSubmatch(path); m != nil && m[1] != "00001" {
			return "", errors.New("select the first GGUF shard")
		}
		return path, nil
	}
	if size != "" && filepath.Base(size) == size && size != "." && size != ".." {
		if sub, err := os.Stat(filepath.Join(path, size)); err == nil && sub.IsDir() {
			path = filepath.Join(path, size)
		}
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return "", err
	}
	var matches []string
	size = strings.ToLower(size)
	matchSize := size != "" && !strings.Contains(strings.ToLower(filepath.Base(path)), size)
	for _, entry := range entries {
		candidate := filepath.Join(path, entry.Name())
		if slices.Contains(exclude, candidate) {
			continue
		}
		name := strings.ToLower(entry.Name())
		if entry.IsDir() || !strings.HasSuffix(name, ".gguf") || strings.Contains(name, "mmproj") || matchSize && !strings.Contains(name, size) {
			continue
		}
		if m := splitName.FindStringSubmatch(name); m != nil && m[1] != "00001" {
			continue
		}
		matches = append(matches, candidate)
	}
	if len(matches) != 1 {
		return "", fmt.Errorf("found %d candidate GGUF models in directory; specify ModelFile", len(matches))
	}
	return matches[0], nil
}

func switchValue(v string) (bool, error) {
	switch strings.ToLower(v) {
	case "", "on", "true", "yes", "1":
		return true, nil
	case "off", "false", "no", "0":
		return false, nil
	}
	return false, fmt.Errorf("invalid boolean %q", v)
}

func modelConfig(c config, o *pb.ModelOptions) (config, error) {
	args := append([]string(nil), c.Engine.Args...)
	set := func(key, value string, takesValue bool, enabled bool) {
		out := args[:0]
		for i := 0; i < len(args); i++ {
			if args[i] == key {
				if takesValue && i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
					i++
				}
				continue
			}
			out = append(out, args[i])
		}
		args = out
		if enabled {
			args = append(args, key)
			if takesValue {
				args = append(args, value)
			}
		}
	}
	if o.ContextSize > 0 {
		set("--max-context", strconv.Itoa(int(o.ContextSize)), true, true)
	}
	if o.Threads > 0 {
		set("--threads", strconv.Itoa(int(o.Threads)), true, true)
	}
	root := resolve(c.Engine.Dir, o.ModelPath)
	file := o.ModelFile
	if file == "" {
		file = o.Model
	}
	size := ""
	var shards []string
	if o.MMProj != "" {
		c.Vision.MMProj = resolve(root, o.MMProj)
	}
	if o.LimitImagePerPrompt > 0 {
		c.Vision.Limit = int(o.LimitImagePerPrompt)
	}
	for _, opt := range o.Options {
		k, v := opt, ""
		if i := strings.IndexAny(opt, ":="); i >= 0 {
			k, v = opt[:i], strings.TrimSpace(opt[i+1:])
		}
		k = strings.ReplaceAll(strings.ToLower(strings.TrimSpace(k)), "_", "-")
		switch k {
		case "data-dir":
			c.DataDir = v
		case "model-dir", "model-path", "gguf-dir":
			file = v
		case "family":
			c.family = strings.ToLower(v)
		case "size", "quant":
			size = v
		case "mmproj":
			c.Vision.MMProj = resolve(root, v)
		case "vision":
			on, err := switchValue(v)
			if err != nil {
				return c, err
			}
			c.Vision.disabled = !on
		case "inkling-small-card", "small-card":
			on, err := switchValue(v)
			if err != nil {
				return c, err
			}
			set("--attn-requant", "q5_k", true, on)
			set("--loop-bf16", "", false, on)
			set("--tail-skip", "4", true, on)
		case "engine-arg":
			flag, val, has := v, "", false
			if i := strings.IndexAny(v, "= \t"); i >= 0 {
				flag, val, has = v[:i], strings.TrimSpace(v[i+1:]), true
			}
			if !strings.HasPrefix(flag, "--") || len(flag) < 3 {
				return c, errors.New("engine_arg expects --flag or --flag=value")
			}
			if flag == "--shard" {
				if !has || val == "" {
					return c, errors.New("--shard needs a path")
				}
				shards = append(shards, val)
			} else {
				set(flag, val, has, true)
			}
		case "basinkv", "ple-direct", "vram-pool", "draft-head-q4", "no-draft":
			on, err := switchValue(v)
			if err != nil {
				return c, err
			}
			if k == "basinkv" {
				set("--kv-sparse", "", false, false)
			}
			if k == "ple-direct" {
				set("--ple-mmap", "", false, !on)
			}
			set("--"+k, "", false, on)
		case "stage-ring":
			on, err := switchValue(v)
			if err != nil {
				return c, err
			}
			v = "0"
			if on {
				v = "1"
			}
			set("--"+k, v, true, true)
		case "context", "context-size", "max-context", "threads", "kv", "ple-gguf", "basinkv-index", "basinkv-kv-quant", "vram-reserve-mib", "ram-experts-mib", "window", "draft-vocab-file", "tail-skip", "defer-rank", "expert-profile", "prompt-batch", "stage-ahead", "stage-mib", "prompt-cache":
			if k == "context" || k == "context-size" {
				k = "max-context"
			}
			if v == "" {
				return c, fmt.Errorf("missing value for %s", k)
			}
			set("--"+k, v, true, true)
		}
	}
	if file == "" {
		return c, errors.New("missing model")
	}
	aux := []string{c.Vision.MMProj}
	for _, key := range []string{"--ple-gguf", "--loop-adapter", "--draft-model"} {
		if value := lastEngineValue(args, key); value != "" {
			aux = append(aux, resolve(c.Engine.Dir, value))
		}
	}
	path, err := modelFile(resolve(root, file), size, aux...)
	if err != nil {
		return c, err
	}
	oldModel := lastEngineValue(c.Engine.Args, "--model")
	if len(shards) > 0 || oldModel != "" && resolve(c.Engine.Dir, oldModel) != path {
		set("--shard", "", true, false)
	}
	for _, shard := range shards {
		args = append(args, "--shard", shard)
	}
	set("--model", path, true, true)
	c.Engine.Args = args
	c.Tokenizer = path
	c.Model = o.Model
	if c.Model == "" {
		c.Model = path
	}
	return c, nil
}
