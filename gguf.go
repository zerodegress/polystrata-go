package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

const maxMetadata = 128 << 20

type ggufReader struct{ *bufio.Reader }

func readNumber[T uint8 | uint32 | uint64](r io.Reader) (n T, err error) {
	err = binary.Read(r, binary.LittleEndian, &n)
	return
}

func (r ggufReader) text(keep bool) (string, error) {
	n, err := readNumber[uint64](r)
	if err != nil {
		return "", err
	}
	if n > 16<<20 {
		return "", errors.New("GGUF metadata string is too large")
	}
	if !keep {
		_, err := r.Discard(int(n))
		return "", err
	}
	b := make([]byte, int(n))
	_, err = io.ReadFull(r, b)
	return string(b), err
}

func (r ggufReader) array() (uint32, int, error) {
	kind, err := readNumber[uint32](r)
	if err != nil {
		return 0, 0, err
	}
	n, err := readNumber[uint64](r)
	if err != nil {
		return 0, 0, err
	}
	if n > 1<<20 || kind == 9 {
		return 0, 0, errors.New("unsupported GGUF metadata array")
	}
	return kind, int(n), nil
}

func (r ggufReader) skip(kind uint32, count int) error {
	switch kind {
	case 8:
		for range count {
			if _, err := r.text(false); err != nil {
				return err
			}
		}
		return nil
	case 9:
		element, n, err := r.array()
		if err != nil {
			return err
		}
		return r.skip(element, n)
	default:
		sizes := [...]int{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}
		if kind >= uint32(len(sizes)) {
			return fmt.Errorf("unknown GGUF type %d", kind)
		}
		_, err := r.Discard(sizes[kind] * count)
		return err
	}
}

type tokenizerMetadata struct {
	architecture, model, pre       string
	tokens, merges                 []string
	types                          []uint32
	eos                            uint32
	hasEOS                         bool
	blocks, nextn, experts, shards uint32
}

func readTokenizerMetadata(path string) (tokenizerMetadata, error) {
	var m tokenizerMetadata
	file, err := os.Open(path)
	if err != nil {
		return m, err
	}
	defer file.Close()
	r := ggufReader{bufio.NewReaderSize(io.LimitReader(file, maxMetadata), 64<<10)}
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return m, err
	}
	version, err := readNumber[uint32](r)
	if err != nil {
		return m, err
	}
	if string(magic[:]) != "GGUF" || version != 3 {
		return m, errors.New("expected a little-endian GGUF v3 file")
	}
	if _, err := readNumber[uint64](r); err != nil {
		return m, err
	}
	n, err := readNumber[uint64](r)
	if err != nil {
		return m, err
	}
	if n > 65536 {
		return m, errors.New("too many GGUF metadata fields")
	}
	for range n {
		key, err := r.text(true)
		if err != nil {
			return m, err
		}
		kind, err := readNumber[uint32](r)
		if err != nil {
			return m, err
		}
		if err := m.read(r, key, kind); err != nil {
			return m, fmt.Errorf("GGUF metadata %s: %w", key, err)
		}
	}
	return m, nil
}

func (m *tokenizerMetadata) read(r ggufReader, key string, kind uint32) error {
	if field := map[string]*string{
		"general.architecture": &m.architecture, "tokenizer.ggml.model": &m.model,
		"tokenizer.ggml.pre": &m.pre,
	}[key]; field != nil {
		if kind != 8 {
			return errors.New("expected a string")
		}
		value, err := r.text(true)
		*field = value
		return err
	}
	switch key {
	case "qwen4exp.block_count", "qwen4exp.nextn_predict_layers", "qwen4exp.expert_count", "split.count":
		var value uint32
		switch kind {
		case 2: // uint16
			var n uint16
			if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
				return err
			}
			value = uint32(n)
		case 4:
			var err error
			value, err = readNumber[uint32](r)
			if err != nil {
				return err
			}
		default:
			// Older or unusual GGUFs can still be served with explicit engine options.
			return r.skip(kind, 1)
		}
		switch key {
		case "qwen4exp.block_count":
			m.blocks = value
		case "qwen4exp.nextn_predict_layers":
			m.nextn = value
		case "qwen4exp.expert_count":
			m.experts = value
		case "split.count":
			m.shards = value
		}
		return nil
	case "tokenizer.ggml.eos_token_id":
		if kind != 4 {
			return errors.New("expected uint32")
		}
		value, err := readNumber[uint32](r)
		m.eos, m.hasEOS = value, err == nil
		return err
	case "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type":
		if kind != 9 {
			return errors.New("expected an array")
		}
		element, n, err := r.array()
		if err != nil {
			return err
		}
		if strings.HasSuffix(key, ".token_type") {
			if element != 4 && element != 5 {
				return errors.New("expected a 32-bit token type")
			}
			m.types = make([]uint32, n)
			return binary.Read(r, binary.LittleEndian, m.types)
		}
		if element != 8 {
			return errors.New("expected a string array")
		}
		out := make([]string, n)
		for i := range out {
			out[i], err = r.text(true)
			if err != nil {
				return err
			}
		}
		if strings.HasSuffix(key, ".tokens") {
			m.tokens = out
		} else {
			m.merges = out
		}
		return nil
	default:
		return r.skip(kind, 1)
	}
}
