package main

import (
	"math"
	"strconv"
)

// DONE has a stable six-field prefix. Older engines may omit the counters
// after finish, so keep absence distinct from a reported zero.
type completionMetrics struct {
	Generated       uint64   `json:"generated_tokens"`
	Prompt          uint64   `json:"prompt_tokens"`
	PrefillMS       float64  `json:"prefill_ms"`
	DecodeMS        float64  `json:"decode_ms"`
	Finish          string   `json:"finish"`
	DraftsAccepted  *uint64  `json:"drafts_accepted,omitempty"`
	DraftsOffered   *uint64  `json:"drafts_offered,omitempty"`
	PromptReused    *uint64  `json:"prompt_tokens_reused,omitempty"`
	ExpertsFromVRAM *uint64  `json:"experts_from_vram,omitempty"`
	Experts         *uint64  `json:"experts,omitempty"`
	RAMBlobs        *uint64  `json:"ram_blobs,omitempty"`
	FileBlobs       *uint64  `json:"file_blobs,omitempty"`
	FileMB          *float64 `json:"file_mb,omitempty"`
	PromptRead      *uint64  `json:"prompt_tokens_read,omitempty"`
	Offloaded       *uint64  `json:"offloaded,omitempty"`
	PrefillRate     *float64 `json:"prefill_tokens_per_second,omitempty"`
	DecodeRate      *float64 `json:"decode_tokens_per_second,omitempty"`
	AcceptanceRate  *float64 `json:"draft_acceptance_rate,omitempty"`
}

func parseCompletionMetrics(fields []string, generated int) *completionMetrics {
	prompt, err := strconv.ParseUint(fields[2], 10, 64)
	prefill, prefillOK := parseNonnegativeFloat(fields[3])
	decode, decodeOK := parseNonnegativeFloat(fields[4])
	if err != nil || !prefillOK || !decodeOK {
		return nil
	}
	m := &completionMetrics{
		Generated: uint64(generated), Prompt: prompt, PrefillMS: prefill, DecodeMS: decode, Finish: fields[5],
	}
	counters := [...]**uint64{&m.DraftsAccepted, &m.DraftsOffered, &m.PromptReused,
		&m.ExpertsFromVRAM, &m.Experts, &m.RAMBlobs, &m.FileBlobs, nil, &m.PromptRead, &m.Offloaded}
	for i, target := range counters {
		if 6+i >= len(fields) {
			break
		}
		value := fields[6+i]
		if target == nil {
			if v, ok := parseNonnegativeFloat(value); ok {
				m.FileMB = &v
			}
		} else if v, err := strconv.ParseUint(value, 10, 64); err == nil {
			*target = &v
		}
	}
	if m.PromptRead != nil {
		m.PrefillRate = metricRatio(float64(*m.PromptRead)*1000, prefill)
	} else if m.PromptReused != nil && *m.PromptReused <= prompt {
		m.PrefillRate = metricRatio(float64(prompt-*m.PromptReused)*1000, prefill)
	}
	m.DecodeRate = metricRatio(float64(generated)*1000, decode)
	if m.DraftsAccepted != nil && m.DraftsOffered != nil && *m.DraftsAccepted <= *m.DraftsOffered {
		m.AcceptanceRate = metricRatio(float64(*m.DraftsAccepted), float64(*m.DraftsOffered))
	}
	return m
}

func parseNonnegativeFloat(text string) (float64, bool) {
	v, err := strconv.ParseFloat(text, 64)
	return v, err == nil && v >= 0 && !math.IsInf(v, 0)
}

func metricRatio(numerator, denominator float64) *float64 {
	if denominator == 0 {
		return nil
	}
	rate := numerator / denominator
	if math.IsInf(rate, 0) {
		return nil
	}
	return &rate
}
