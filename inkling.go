package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

func (t *qwenTokenizer) isControl(id int, name string) bool {
	value, ok := t.special[name]
	return ok && value == id
}

func inklingPrompt(r *chatRequest, text, control func(string), picture func(contentPart)) error {
	var specs []map[string]any
	for _, tool := range r.Tools {
		f := tool.Function
		if _, ok := r.policy.allowed[f.Name]; !ok {
			continue
		}
		params := f.Parameters
		if len(params) == 0 {
			params = json.RawMessage("{}")
		}
		specs = append(specs, map[string]any{"type": tool.Type, "name": f.Name, "description": f.Description, "parameters": params})
	}
	if len(specs) > 0 {
		raw, err := json.Marshal(specs)
		if err != nil {
			return err
		}
		control("<|message_system|>")
		text("tool_declare")
		control("<|content_xml|>")
		text(string(raw))
		control("<|end_message|>")
	}
	names := map[string]string{}
	banner := false
	levels := map[string]string{"": "0", "off": "0", "low": "0.2", "high": "0.9", "xhigh": "0.99"}
	for _, m := range r.Messages {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		if !banner && role != "system" {
			control("<|message_system|>")
			control("<|content_text|>")
			text("Thinking effort level: " + levels[r.Effort])
			control("<|end_message|>")
			banner = true
		}
		if role == "assistant" {
			role = "model"
		}
		header := "<|message_" + role + "|>"
		block := func(kind, value string) {
			control(header)
			if role == "tool" {
				text(names[m.ToolCallID])
			}
			control(kind)
			text(value)
			control("<|end_message|>")
		}
		if m.Reasoning != "" {
			block("<|content_thinking|>", m.Reasoning)
		}
		if len(m.parts) == 0 && (m.Content != "" || m.Reasoning == "" && len(m.ToolCalls) == 0) {
			block("<|content_text|>", m.Content)
		}
		for _, part := range m.parts {
			if part.image {
				control(header)
				control("<|content_image|>")
				picture(part)
				control("<|end_message|>")
			} else {
				block("<|content_text|>", part.text)
			}
		}
		for _, call := range m.ToolCalls {
			fn := call.Function
			names[call.ID] = fn.Name
			args, err := arguments(fn.Arguments)
			if err != nil {
				return err
			}
			body, err := json.Marshal(args)
			if err != nil {
				return err
			}
			control("<|message_model|>")
			text(fn.Name)
			control("<|content_invoke_tool_json|>")
			text(inklingPrefix(fn.Name) + string(body) + "}")
			control("<|end_message|>")
		}
		if role == "model" {
			control("<|content_model_end_sampling|>")
		}
	}
	if name := forcedInklingName(r.policy); name != "" {
		control("<|message_model|>")
		text(name)
		control("<|content_invoke_tool_json|>")
		text(inklingPrefix(name))
	} else if r.policy.forced == "" && (r.Effort == "off" || r.Effort == "") {
		control("<|message_model|>")
		control("<|content_text|>")
	}
	return nil
}

func forcedInklingName(policy toolPolicy) string {
	if policy.forced != "" && len(policy.allowed) == 1 {
		for name := range policy.allowed {
			return name
		}
	}
	return ""
}

func inklingPrefix(name string) string {
	return fmt.Sprintf(`{"name":%q,"args":`, name)
}

type inklingOutput struct {
	*toolOutput
	header bool
	name   strings.Builder
}

func (o *inklingOutput) accept(id int) (bool, error) {
	t := o.text.tok
	if id < 0 || id >= len(t.pieces) {
		return o.text.accept(id)
	}
	switch {
	case t.isControl(id, "<|end_message|>") && o.capturing:
		var call struct {
			Name string
			Args json.RawMessage
		}
		if err := json.Unmarshal([]byte(o.body.String()), &call); err != nil {
			if inJSONString(o.body.String()) {
				o.body.WriteString("<|end_message|>")
				return false, nil
			}
			return false, err
		}
		if o.name.Len() > 0 && call.Name != o.name.String() {
			return false, errors.New("Inkling tool header mismatch")
		}
		args, err := arguments(string(call.Args))
		if err != nil {
			return false, err
		}
		fn, err := validateFunction(call.Name, args, o.policy.allowed)
		if err != nil {
			return false, err
		}
		o.calls = append(o.calls, toolCall{ID: fmt.Sprintf("call_%s_%d", o.prefix, len(o.calls)), Type: "function", Function: fn})
		o.body.Reset()
		o.name.Reset()
		o.capturing = false
		return o.policy.single, nil
	case o.capturing:
		if t.control[id] {
			return false, errors.New("unexpected control in Inkling tool call")
		}
		o.body.WriteString(t.pieces[id])
		return false, nil
	case t.isControl(id, "<|message_model|>"):
		o.header = true
		o.name.Reset()
		return o.text.flush(true)
	case t.isControl(id, "<|content_invoke_tool_json|>"):
		o.header = false
		o.capturing = true
		return false, nil
	case o.header && !t.control[id]:
		o.name.WriteString(t.pieces[id])
		if o.name.Len() > 512 {
			return false, errors.New("invalid Inkling message header")
		}
		return false, nil
	default:
		o.header = false
		return o.text.accept(id)
	}
}
func inJSONString(s string) bool {
	quoted, escaped := false, false
	for _, r := range s {
		switch {
		case escaped:
			escaped = false
		case quoted && r == '\\':
			escaped = true
		case r == '"':
			quoted = !quoted
		}
	}
	return quoted
}
