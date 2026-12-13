package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"net/http/httptest"
	"os"
	"path/filepath"
	pb "polystrata-go/internal/backend"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestLoadOptionOverrides(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"net-00001-of-00002.gguf", "net-00002-of-00002.gguf", "mmproj.gguf"} {
		if err := os.WriteFile(filepath.Join(root, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	base := config{Engine: engineConfig{Args: []string{"--threads", "2", "--kv-sparse", "--vram-pool", "--threads", "1", "--stage-ring", "0"}}}
	original := slices.Clone(base.Engine.Args)
	o := &pb.ModelOptions{Model: "chat", ModelFile: ".", ModelPath: root, Threads: 4, ContextSize: 100, Options: []string{"threads=8", "basinkv:false", "vram_pool:off", "ple_direct:true", "ple_gguf:table with space", "engine_arg:--extra=value with space", "stage_ring:on"}}
	c, err := modelConfig(base, o)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "net-00001-of-00002.gguf")
	want := []string{"--max-context", "100", "--threads", "8", "--ple-direct", "--ple-gguf", "table with space", "--extra", "value with space", "--stage-ring", "1", "--model", path}
	if !slices.Equal(c.Engine.Args, want) || !slices.Equal(base.Engine.Args, original) || c.Tokenizer != path {
		t.Fatal(c.Engine.Args, base.Engine.Args)
	}
	o.ModelFile = "net-00002-of-00002.gguf"
	if _, err = modelConfig(base, o); err == nil {
		t.Fatal("accepted later shard")
	}
	o.ModelFile = path
	o.Options = []string{"stage_ring:maybe"}
	if _, err = modelConfig(base, o); err == nil {
		t.Fatal("accepted invalid switch")
	}
}

func TestInlineImageMapping(t *testing.T) {
	text := "/9j/"
	raw, err := imageBytes(text)
	if err != nil || !bytes.Equal(raw, []byte{255, 216, 255}) {
		t.Fatal(raw, err)
	}
	r, err := predictRequest(&pb.PredictOptions{Prompt: "describe", Images: []string{text}}, "m")
	if err != nil || len(r.Messages) != 1 || len(r.Messages[0].parts) != 2 || r.Messages[0].parts[1].source != text {
		t.Fatal(r, err)
	}
	var m chatMessage
	if err = json.Unmarshal([]byte(`{"role":"user","content":[{"type":"image_url","image_url":{"url":"/9j/"}},{"type":"text","text":"after"}]}`), &m); err != nil || !m.parts[0].image || m.parts[1].text != "after" {
		t.Fatal(m, err)
	}
}

func TestLiveImageInput(t *testing.T) {
	path := os.Getenv("POLYSTRATA_VISION_TEST_CONFIG")
	if path == "" {
		t.Skip("requires vision fixture")
	}
	c, err := loadConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	b := backend{base: c}
	defer b.release()
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	if _, err = b.LoadModel(ctx, &pb.ModelOptions{Model: c.Model, ModelFile: c.Tokenizer}); err != nil {
		t.Fatal(err)
	}
	var pic bytes.Buffer
	if err = jpeg.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 64, 64)), nil); err != nil {
		t.Fatal(err)
	}
	src := base64.StdEncoding.EncodeToString(pic.Bytes())
	reply, err := b.Predict(ctx, &pb.PredictOptions{Prompt: "What color is the image?", Images: []string{src}, Tokens: 8})
	if err != nil || reply.PromptTokens < 1 || len(reply.Message) == 0 {
		t.Fatal(reply, err)
	}
	t.Logf("grpc: %q (%d + %d)", reply.Message, reply.PromptTokens, reply.Tokens)
	pic.Reset()
	colored := image.NewRGBA(image.Rect(0, 0, 64, 64))
	draw.Draw(colored, colored.Bounds(), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	if err = jpeg.Encode(&pic, colored, nil); err != nil {
		t.Fatal(err)
	}
	src = base64.StdEncoding.EncodeToString(pic.Bytes())
	body, _ := json.Marshal(map[string]any{"model": c.Model, "max_tokens": 8, "messages": []any{map[string]any{"role": "user", "content": []any{map[string]string{"type": "text", "text": "What color is the image?"}, map[string]any{"type": "image_url", "image_url": map[string]string{"url": "data:image/jpeg;base64," + src}}}}}})
	w := httptest.NewRecorder()
	b.current.api.routes().ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)).WithContext(ctx))
	if w.Code != 200 || !strings.Contains(w.Body.String(), "prompt_tokens") {
		t.Fatal(w.Code, w.Body.String())
	}
	t.Logf("http: %s", w.Body.String())
}

func TestVisionRowsAndParts(t *testing.T) {
	tok := testTokenizer(t)
	for _, mark := range []string{"<|vision_start|>", "<|image_pad|>", "<|vision_end|>"} {
		tok.special[mark] = len(tok.pieces)
		tok.control = append(tok.control, true)
		tok.pieces = append(tok.pieces, "")
	}
	r := chatRequest{Effort: "off", Messages: []chatMessage{{Role: "user", parts: []contentPart{{text: "one <|image_pad|>"}, {image: true, rows: 2}, {text: "two"}, {image: true, rows: 3}}}}}
	ids, err := tok.requestPrompt(context.Background(), &r, 512)
	if err != nil {
		t.Fatal(err)
	}
	pad := tok.special["<|image_pad|>"]
	var runs []int
	for i := 0; i < len(ids); {
		if ids[i] != pad {
			i++
			continue
		}
		j := i + 1
		for j < len(ids) && ids[j] == pad {
			j++
		}
		runs = append(runs, j-i)
		i = j
	}
	if r.imagePad != pad || !slices.Equal(runs, []int{2, 3}) {
		t.Fatal(runs)
	}
	if _, err := tok.requestPrompt(context.Background(), &r, len(ids)-1); err != errPromptTooLong {
		t.Fatal(err)
	}
	var record bytes.Buffer
	if err := binary.Write(&record, binary.LittleEndian, [5]uint32{0x31455653, 2, 2, 1, 1}); err != nil {
		t.Fatal(err)
	}
	record.Write(make([]byte, 8))
	path := filepath.Join(t.TempDir(), "record")
	if err := os.WriteFile(path, record.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	var joined bytes.Buffer
	if err := appendRecord(&joined, path, 2); err != nil || !bytes.Equal(joined.Bytes(), record.Bytes()) {
		t.Fatal(joined.Bytes(), err)
	}
	if err := appendRecord(&joined, path, 3); err == nil {
		t.Fatal("accepted mismatched record")
	}
}

func TestEngineTuningValues(t *testing.T) {
	path := filepath.Join(t.TempDir(), "one.gguf")
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	keys := strings.Fields("basinkv-index basinkv-kv-quant vram-reserve-mib ram-experts-mib window draft-vocab-file tail-skip defer-rank expert-profile prompt-batch stage-ahead stage-mib prompt-cache")
	o := pb.ModelOptions{ModelFile: path}
	for _, key := range keys {
		o.Options = append(o.Options, strings.ReplaceAll(key, "-", "_")+":new")
	}
	for _, key := range []string{"basinkv", "draft-head-q4", "no-draft", "vram-pool"} {
		o.Options = append(o.Options, key+":yes")
	}
	c, err := modelConfig(config{}, &o)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range keys {
		if lastEngineValue(c.Engine.Args, "--"+key) != "new" {
			t.Fatal(key, c.Engine.Args)
		}
	}
	for _, key := range []string{"basinkv", "draft-head-q4", "no-draft", "vram-pool"} {
		if !hasEngineOption(c.Engine.Args, "--"+key) {
			t.Fatal(key, c.Engine.Args)
		}
	}
}
