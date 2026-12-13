package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

var errImageInput = errors.New("invalid image input")

type visionConfig struct {
	Executable string   `json:"executable,omitempty"`
	MMProj     string   `json:"mmproj,omitempty"`
	Args       []string `json:"args,omitempty"`
	Limit      int      `json:"limit_images,omitempty"`
	disabled   bool
}

type contentPart struct {
	text, source string
	image        bool
	rows         int
}

func imageBytes(source string) ([]byte, error) {
	source = strings.TrimSpace(source)
	if strings.HasPrefix(source, "data:") {
		header, data, ok := strings.Cut(source, ",")
		if !ok || !strings.HasPrefix(header, "data:image/") || !strings.HasSuffix(header, ";base64") {
			return nil, fmt.Errorf("%w: expected a base64 image data URL", errImageInput)
		}
		source = data
	}
	data, err := base64.StdEncoding.DecodeString(source)
	if err != nil || len(data) == 0 {
		return nil, fmt.Errorf("%w: expected an inline base64 image", errImageInput)
	}
	return data, nil
}

func (a *api) encodeImages(ctx context.Context, r *chatRequest, limit int) (func(), error) {
	var images []*contentPart
	for _, m := range r.Messages {
		for i := range m.parts {
			if m.parts[i].image {
				images = append(images, &m.parts[i])
			}
		}
	}
	if len(images) == 0 {
		return func() {}, nil
	}
	v := a.vision
	if v.disabled || v.MMProj == "" || v.Executable == "" {
		return nil, fmt.Errorf("%w: image input requires an enabled vision encoder and projector", errImageInput)
	}
	if v.Limit > 0 && len(images) > v.Limit {
		return nil, fmt.Errorf("%w: too many images", errImageInput)
	}
	dir, err := os.MkdirTemp("", "polystrata-")
	if err != nil {
		return nil, err
	}
	cleanup := func() { os.RemoveAll(dir) }
	success := false
	defer func() {
		if !success {
			cleanup()
		}
	}()
	var commands strings.Builder
	for i, part := range images {
		data, err := imageBytes(part.source)
		if err != nil {
			return nil, err
		}
		name := fmt.Sprintf("image%d", i)
		if err = os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			return nil, err
		}
		fmt.Fprintf(&commands, "ENC %s record%d\n", name, i)
	}
	commands.WriteString("QUIT\n")
	ctx, cancel := context.WithTimeout(ctx, a.engine.progressTimeout)
	defer cancel()
	args := append([]string{"--mmproj", v.MMProj}, v.Args...)
	cmd := exec.CommandContext(ctx, v.Executable, args...)
	cmd.Dir = dir
	cmd.Stdin = strings.NewReader(commands.String())
	output, err := cmd.Output()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, fmt.Errorf("vision encoder: %w: %.512s", err, output)
	}
	lines := strings.Split(strings.TrimSpace(string(output)), "\n")
	if len(lines) < len(images)+1 || !strings.HasPrefix(lines[0], "READY ") {
		return nil, errors.New("invalid vision encoder response")
	}
	r.pictureFile = filepath.Join(dir, "embeddings")
	if strings.ContainsAny(r.pictureFile, " \t\r\n=") {
		return nil, errors.New("GENI requires a temporary path without whitespace or equals signs")
	}
	out, err := os.Create(r.pictureFile)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	for i, part := range images {
		if strings.HasPrefix(lines[i+1], "ERR ") {
			return nil, fmt.Errorf("%w: %.512s", errImageInput, lines[i+1])
		}
		var rows int
		if _, err := fmt.Sscanf(lines[i+1], "OK %d", &rows); err != nil || rows < 1 {
			return nil, fmt.Errorf("vision encoder: %.512s", lines[i+1])
		}
		if rows > limit {
			return nil, errPromptTooLong
		}
		limit -= rows
		if err = appendRecord(out, filepath.Join(dir, fmt.Sprintf("record%d", i)), rows); err != nil {
			return nil, err
		}
		part.rows = rows
	}
	success = true
	return cleanup, nil
}

func appendRecord(out io.Writer, path string, rows int) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var h [20]byte
	if _, err = io.ReadFull(f, h[:]); err != nil {
		return err
	}
	n := int64(binary.LittleEndian.Uint32(h[4:8]))
	w := int64(binary.LittleEndian.Uint32(h[16:]))
	st, err := f.Stat()
	if err != nil {
		return err
	}
	if !bytes.Equal(h[:4], []byte("SVE1")) || n != int64(rows) || n > 1<<20 || w == 0 || int64(binary.LittleEndian.Uint32(h[8:12]))*int64(binary.LittleEndian.Uint32(h[12:16])) != n || st.Size() != 20+n*w*4 {
		return errors.New("invalid vision embedding record")
	}
	if _, err = out.Write(h[:]); err != nil {
		return err
	}
	_, err = io.Copy(out, f)
	return err
}
