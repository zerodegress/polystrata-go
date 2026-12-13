package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDefaultPenalties(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	load := func(defaults string) (config, error) {
		t.Helper()
		data := `{"model_id":"m","engine":{"executable":"engine","args":["--model","model.gguf"]},"default_penalties":` + defaults + `}`
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		return loadConfig(path)
	}
	for _, bad := range []string{`{"repeat_penalty":0}`, `{"repeat_penalty":-1}`, `{"frequency_penalty":3}`, `{"penalty_last_n":-1}`, `{"typo":0}`} {
		if _, err := load(bad); err == nil {
			t.Errorf("accepted invalid default_penalties %s", bad)
		}
	}
	c, err := load(`{"repeat_penalty":1.1,"frequency_penalty":0.5,"penalty_last_n":8}`)
	if err != nil {
		t.Fatal(err)
	}
	one, zero, off := 1.0, 0.0, 0
	for _, tc := range []struct {
		req  chatRequest
		want string
	}{
		{chatRequest{}, "penalty_repeat=1.1 penalty_freq=0.5 penalty_last_n=8"},
		{chatRequest{RepeatPenalty: &one, FrequencyPenalty: &zero, LastN: &off}, "penalty_repeat=1 penalty_freq=0 penalty_last_n=0"},
		{chatRequest{FrequencyPenalty: &zero}, "penalty_repeat=1.1 penalty_freq=0 penalty_last_n=8"},
	} {
		c.DefaultPenalties.apply(&tc.req)
		if got := tc.req.command([]int{1}, 8); !strings.Contains(got, tc.want+" 1\n") {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

func TestDefaultSampling(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	load := func(defaults string) (config, error) {
		t.Helper()
		data := `{"model_id":"m","engine":{"executable":"engine","args":["--model","model.gguf"]},"default_sampling":` + defaults + `}`
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		return loadConfig(path)
	}
	for _, bad := range []string{
		`{"temperature":3}`,
		`{"top_p":2}`,
		`{"top_k":-1}`,
		`{"min_p":-0.1}`,
		`{"repeat_penalty":0}`,
		`{"presence_penalty":3}`,
		`{"thinking":{"temperature":3}}`,
		`{"thinking":{"thinking":{"temperature":1}}}`,
		`{"typo":1}`,
	} {
		if _, err := load(bad); err == nil {
			t.Errorf("accepted invalid default_sampling %s", bad)
		}
	}
	c, err := load(`{
		"top_k": 20,
		"min_p": 0,
		"thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0},
		"non_thinking": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
	}`)
	if err != nil {
		t.Fatal(err)
	}
	temp02 := 0.2
	for _, tc := range []struct {
		name string
		req  chatRequest
		want []string
	}{
		{
			name: "thinking mode uses thinking profile plus top-level fallback",
			req:  chatRequest{Effort: "high"},
			want: []string{"min_p=0", "temperature=1", "top_p=0.95", "penalty_present=0", "top_k=20"},
		},
		{
			name: "non-thinking mode uses non_thinking profile and auto penalty_last_n",
			req:  chatRequest{Effort: "off"},
			want: []string{"min_p=0", "temperature=0.7", "top_p=0.8", "penalty_present=1.5", "top_k=20", "penalty_last_n=64"},
		},
		{
			name: "explicit request temperature overrides default",
			req:  chatRequest{Effort: "xhigh", Temperature: &temp02},
			want: []string{"temperature=0.2", "top_p=0.95", "top_k=20"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c.DefaultSampling.apply(&tc.req)
			got := tc.req.command([]int{1}, 8)
			for _, w := range tc.want {
				if !strings.Contains(got, w) {
					t.Errorf("got %q, missing %q", got, w)
				}
			}
		})
	}
}
