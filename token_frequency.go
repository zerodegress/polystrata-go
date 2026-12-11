package main

import (
	"encoding/binary"
	"errors"
	"log"
	"math"
	"os"
	"sync"
	"time"
)

type tokenFrequency struct {
	path   string
	types  []uint32
	mu     sync.Mutex
	counts []uint64
	dirty  bool
}

// The path includes the format version and tokenizer fingerprint. On disk,
// each token ID indexes one little-endian uint64 count.
func openTokenFrequency(path string, types []uint32) *tokenFrequency {
	f := &tokenFrequency{path: path, types: types, counts: make([]uint64, len(types))}
	const width = 8
	data, err := readSidecar(path, int64(len(types))*width)
	switch {
	case err == nil && len(data) == len(types)*width:
		for id := range f.counts {
			f.counts[id] = binary.LittleEndian.Uint64(data[id*width:])
		}
	case errors.Is(err, os.ErrNotExist):
	case err != nil:
		log.Printf("token frequency unavailable at %s: %v", path, err)
		return nil
	default:
		log.Printf("token frequency unavailable at %s: unexpected file size", path)
		return nil
	}
	return f
}

func (f *tokenFrequency) track(pending map[int]uint64, id int) {
	if id >= 0 && id < len(f.types) && f.types[id] != 3 && f.types[id] != 4 {
		pending[id]++
	}
}

func (f *tokenFrequency) commit(pending map[int]uint64) {
	if len(pending) == 0 {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for id, count := range pending {
		f.counts[id] += min(count, math.MaxUint64-f.counts[id])
	}
	f.dirty = true
}

// Run a single disk writer per lease. The returned function flushes pending
// counts and waits for the writer to exit before the state lease is released.
func (f *tokenFrequency) start() func() {
	stop, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		tick := time.NewTicker(30 * time.Second)
		defer tick.Stop()
		for {
			select {
			case <-tick.C:
				f.flush()
			case <-stop:
				f.flush()
				return
			}
		}
	}()
	return func() {
		close(stop)
		<-done
	}
}

func (f *tokenFrequency) flush() {
	f.mu.Lock()
	if !f.dirty {
		f.mu.Unlock()
		return
	}
	data := make([]byte, 8*len(f.counts))
	for id, count := range f.counts {
		binary.LittleEndian.PutUint64(data[id*8:], count)
	}
	f.dirty = false
	f.mu.Unlock()
	if err := writeOptimizationFile(f.path, data); err != nil {
		log.Printf("save token frequency: %v", err)
		f.mu.Lock()
		f.dirty = true
		f.mu.Unlock()
	}
}
