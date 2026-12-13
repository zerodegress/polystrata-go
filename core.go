package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
	"unicode/utf8"
)

var errEngineExit = errors.New("strata-poly exited")

type loadedModel struct {
	api   *api
	lease *os.File
	flush func()
}

func launch(ctx context.Context, c config, m tokenizerMetadata, tok *qwenTokenizer) (*loadedModel, error) {
	ctx, cancel := context.WithTimeout(ctx, time.Duration(c.StartTimeout)*time.Second)
	defer cancel()
	cfg, lease := prepareOptimization(c, m)
	e, err := startEngine(ctx, cfg)
	if err != nil {
		if lease != nil {
			lease.Close()
		}
		return nil, err
	}
	if c.ProgressTimeout > 0 {
		e.progressTimeout = time.Duration(c.ProgressTimeout) * time.Second
	}
	loaded := &loadedModel{api: &api{
		vision: c.Vision, model: c.Model, engine: e, tok: tok, bodyLimit: c.BodyLimit,
		defaultTokens: c.DefaultTokens, defaultPenalties: c.DefaultPenalties,
		defaultSampling: c.DefaultSampling,
	}, lease: lease}
	if cfg.frequency != nil {
		loaded.flush = cfg.frequency.start()
	}
	return loaded, nil
}

func (m *loadedModel) close() {
	m.api.engine.close()
	if m.flush != nil {
		m.flush()
	}
	if m.lease != nil {
		m.lease.Close()
	}
}

func (a *api) requestLimit() int64 {
	if a.bodyLimit > 0 {
		return a.bodyLimit
	}
	return 8 << 20
}

func (m *chatMessage) UnmarshalJSON(data []byte) error {
	type plain chatMessage
	var raw struct {
		*plain
		Content json.RawMessage `json:"content"`
		Name    string          `json:"name"`
	}
	raw.plain = (*plain)(m)
	d := json.NewDecoder(strings.NewReader(string(data)))
	d.DisallowUnknownFields()
	if err := d.Decode(&raw); err != nil {
		return err
	}
	if len(raw.Content) == 0 || json.Unmarshal(raw.Content, &m.Content) == nil {
		return nil
	}
	var parts []struct {
		Type     string
		Text     *string
		ImageURL *struct{ URL string } `json:"image_url"`
	}
	if json.Unmarshal(raw.Content, &parts) != nil {
		return errors.New("expected text content")
	}
	var b strings.Builder
	for _, part := range parts {
		switch {
		case part.Type == "image_url" && part.ImageURL != nil && part.ImageURL.URL != "":
			if m.Role != "user" && m.Role != "tool" {
				return errors.New("image input requires user or tool role")
			}
			m.parts = append(m.parts, contentPart{image: true, source: part.ImageURL.URL})
		case part.Type == "text" && part.Text != nil:
			b.WriteString(*part.Text)
			m.parts = append(m.parts, contentPart{text: *part.Text})
		default:
			return errors.New("invalid content part")
		}
	}
	m.Content = b.String()
	return nil
}

func (t *qwenTokenizer) decodeIDs(ids []int) (string, error) {
	var b strings.Builder
	special := map[int]string{}
	for name, id := range t.special {
		special[id] = name
	}
	for _, id := range ids {
		if id < 0 || id >= len(t.pieces) {
			return "", errors.New("token ID outside vocabulary")
		}
		if t.control[id] {
			b.WriteString(special[id])
		} else {
			b.WriteString(t.pieces[id])
		}
	}
	if !utf8.ValidString(b.String()) {
		return "", errors.New("token sequence is not complete UTF-8")
	}
	return b.String(), nil
}

func (a *api) tokenize(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Content string `json:"content"`
	}
	if !a.readTokenRequest(w, r, &req) {
		return
	}
	defer func() { <-a.engine.queue }()
	ids, err := a.tok.encodeText(r.Context(), []int{}, req.Content, a.engine.maxContext)
	if err != nil {
		sendError(w, 400, "invalid_request_error", err)
		return
	}
	writeJSON(w, 200, map[string]any{"tokens": ids, "count": len(ids)})
}
func (a *api) detokenize(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Tokens []int `json:"tokens"`
	}
	if !a.readTokenRequest(w, r, &req) {
		return
	}
	defer func() { <-a.engine.queue }()
	text, err := a.tok.decodeIDs(req.Tokens)
	if err != nil {
		sendError(w, 400, "invalid_request_error", err)
		return
	}
	writeJSON(w, 200, map[string]string{"content": text})
}
func (a *api) readTokenRequest(w http.ResponseWriter, r *http.Request, dst any) bool {
	if err := a.engine.admit(); err != nil {
		sendError(w, 429, "engine_error", err)
		return false
	}
	d := json.NewDecoder(http.MaxBytesReader(w, r.Body, a.requestLimit()))
	d.DisallowUnknownFields()
	err := d.Decode(dst)
	if err == nil && d.Decode(new(any)) != io.EOF {
		err = errors.New("expected one JSON object")
	}
	if err != nil {
		<-a.engine.queue
		sendError(w, 400, "invalid_request_error", err)
		return false
	}
	return true
}
