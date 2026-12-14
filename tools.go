package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

const toolOpen = "<tool_call>"
const toolClose = "</tool_call>"

var (
	toolOpenBytes  = []byte(toolOpen)
	toolCloseBytes = []byte(toolClose)
)

type toolDefinition struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Strict      bool            `json:"strict,omitempty"`
	} `json:"function"`
}

type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
}

type functionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolDelta struct {
	Index int `json:"index"`
	toolCall
}

type typeMask uint8

const (
	typeAny typeMask = 1 << iota
	typeString
	typeArray
	typeObject
	typeBoolean
	typeNull
	typeNumber
	typeInteger
)

type toolProperty struct {
	Type json.RawMessage `json:"type"`
	mask typeMask
}

type toolSchema struct {
	Properties map[string]toolProperty `json:"properties"`
	Required   []string                `json:"required"`
}

type toolPolicy struct {
	allowed map[string]toolSchema
	forced  string
	single  bool
}

var validFunction = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

func (r *chatRequest) validateTools() error {
	choice, named := "auto", ""
	if len(r.ToolChoice) > 0 && string(r.ToolChoice) != "null" {
		if json.Unmarshal(r.ToolChoice, &choice) != nil {
			var selected struct {
				Type     string `json:"type"`
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			}
			d := json.NewDecoder(bytes.NewReader(r.ToolChoice))
			d.DisallowUnknownFields()
			if d.Decode(&selected) != nil || selected.Type != "function" || !validFunction.MatchString(selected.Function.Name) {
				return errors.New("invalid named tool_choice")
			}
			named, choice = selected.Function.Name, "required"
		}
	}
	if choice != "required" && choice != "auto" && choice != "none" {
		return errors.New("invalid tool_choice")
	}
	p := toolPolicy{allowed: make(map[string]toolSchema), single: r.ParallelTools != nil && !*r.ParallelTools}
	seen := make(map[string]bool)
	for _, tool := range r.Tools {
		f := tool.Function
		if tool.Type != "function" || !validFunction.MatchString(f.Name) || seen[f.Name] {
			return errors.New("tools must define uniquely named functions")
		}
		seen[f.Name] = true
		if f.Strict {
			return errors.New("strict tool schemas are unsupported")
		}
		var schema toolSchema
		if len(f.Parameters) > 0 && json.Unmarshal(f.Parameters, &schema) != nil {
			return fmt.Errorf("invalid schema for %q", f.Name)
		}
		for k, prop := range schema.Properties {
			prop.mask = parseTypeMask(prop.Type)
			schema.Properties[k] = prop
		}
		if choice != "none" && (named == "" || named == f.Name) {
			p.allowed[f.Name] = schema
		}
	}
	if choice == "required" {
		if len(p.allowed) == 0 {
			return errors.New("tool_choice requires a declared function")
		}
		p.forced = "<function="
		if len(p.allowed) == 1 {
			for name := range p.allowed {
				p.forced += name + ">\n"
			}
		}
	}
	r.policy = p
	return orderToolResults(r.Messages)
}

func arguments(raw string) (map[string]json.RawMessage, error) {
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &args) != nil || args == nil {
		return nil, errors.New("tool arguments must be a JSON object")
	}
	for k := range args {
		if k == "" || strings.ContainsAny(k, "<>\r\n") {
			return nil, errors.New("invalid tool argument name")
		}
	}
	return args, nil
}

// Qwen4 matches results to calls by position, while clients match by ID.
func orderToolResults(messages []chatMessage) error {
	for i := 0; i < len(messages); i++ {
		m := messages[i]
		if m.Role == "tool" || m.ToolCallID != "" {
			return errors.New("unexpected tool result")
		}
		if len(m.ToolCalls) == 0 {
			continue
		}
		if m.Role != "assistant" || len(messages)-i-1 < len(m.ToolCalls) {
			return errors.New("assistant tool calls require matching results")
		}
		results := messages[i+1 : i+1+len(m.ToolCalls)]
		byID := make(map[string]chatMessage, len(results))
		for _, result := range results {
			if result.Role != "tool" || result.ToolCallID == "" || len(result.ToolCalls) > 0 || result.Reasoning != "" {
				return errors.New("expected tool results with tool_call_id")
			}
			byID[result.ToolCallID] = result
		}
		for j, c := range m.ToolCalls {
			result, ok := byID[c.ID]
			if !ok || c.Type != "function" || !validFunction.MatchString(c.Function.Name) {
				return errors.New("invalid tool call or unmatched tool_call_id")
			}
			if _, err := arguments(c.Function.Arguments); err != nil {
				return err
			}
			results[j] = result
			delete(byID, c.ID)
		}
		i += len(results)
	}
	return nil
}

func (r *chatRequest) renderTools(text, special func(string)) {
	if len(r.policy.allowed) == 0 {
		return
	}
	text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, t := range r.Tools {
		if _, ok := r.policy.allowed[t.Function.Name]; ok {
			raw, _ := json.Marshal(t)
			text(string(raw) + "\n")
		}
	}
	text("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
	special(toolOpen)
	text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
	special(toolClose)
	if r.policy.single {
		text("\nCall at most one function.")
	}
}

func (c functionCall) render(text, special func(string)) {
	args, _ := arguments(c.Arguments) // checked during history validation
	special(toolOpen)
	text("\n<function=" + c.Name + ">\n")
	for _, k := range slices.Sorted(maps.Keys(args)) {
		value := string(args[k])
		if strings.HasPrefix(value, "\"") {
			_ = json.Unmarshal(args[k], &value)
		}
		text("<parameter=" + k + ">\n" + value + "\n</parameter>\n")
	}
	text("</function>\n")
	special(toolClose)
}

func parseCall(body string, allowed map[string]toolSchema) (functionCall, error) {
	invalid := errors.New("model returned a malformed tool call")
	body = strings.TrimSpace(strings.ToValidUTF8(body, "\uFFFD"))
	malformed := func(reason string) (functionCall, error) {
		sample := body
		if len(sample) > 400 {
			sample = sample[:200] + "..." + sample[len(sample)-200:]
		}
		log.Printf("tool call rejected (%s): %q", reason, sample)
		return functionCall{}, invalid
	}
	var name string
	var args map[string]json.RawMessage
	if strings.HasPrefix(body, "{") {
		var call struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal([]byte(body), &call); err != nil {
			return malformed("invalid JSON: " + err.Error())
		}
		name = call.Name
		var err error
		args, err = arguments(string(call.Arguments))
		if err != nil {
			return functionCall{}, err
		}
	} else {
		rest, ok := strings.CutPrefix(body, "<function=")
		if !ok {
			return malformed("missing <function= prefix")
		}
		name, rest, ok = strings.Cut(rest, ">")
		if !ok {
			return malformed("missing > after function name")
		}
		rest, ok = strings.CutSuffix(rest, "</function>")
		if !ok {
			return malformed("missing </function> suffix")
		}
		args = make(map[string]json.RawMessage)
		for rest = strings.TrimSpace(rest); rest != ""; rest = strings.TrimSpace(rest) {
			param, ok := strings.CutPrefix(rest, "<parameter=")
			if !ok {
				return malformed("expected <parameter= tag")
			}
			key, value, ok := strings.Cut(param, ">")
			if !ok || key == "" || strings.ContainsAny(key, "<\r\n") || args[key] != nil {
				return malformed("invalid or duplicate parameter name")
			}
			value, rest, ok = cutParameter(value)
			if !ok {
				return malformed("missing </parameter> closing tag")
			}
			value = strings.TrimSuffix(strings.TrimPrefix(value, "\n"), "\n")
			prop := allowed[name].Properties[key]
			mask := prop.mask
			if mask == 0 && len(prop.Type) > 0 {
				mask = parseTypeMask(prop.Type)
			}
			if (len(prop.Type) > 0 && mask&typeString != 0) || !json.Valid([]byte(value)) {
				args[key], _ = json.Marshal(value)
			} else {
				args[key] = json.RawMessage(value)
			}
		}
	}
	return validateFunction(name, args, allowed)
}

func validateFunction(name string, args map[string]json.RawMessage, allowed map[string]toolSchema) (functionCall, error) {
	schema, ok := allowed[name]
	if !ok {
		return functionCall{}, errors.New("model called an unavailable function")
	}
	for _, key := range schema.Required {
		if args[key] == nil {
			return functionCall{}, fmt.Errorf("missing tool argument %q", key)
		}
	}
	for key, v := range args {
		prop := schema.Properties[key]
		if !matchesType(prop.Type, prop.mask, v) {
			return functionCall{}, fmt.Errorf("invalid type for tool argument %q", key)
		}
	}
	raw, err := json.Marshal(args)
	return functionCall{Name: name, Arguments: string(raw)}, err
}

// Native markers and ordinary BPE pieces can both spell a tool call.
// Keep partial tags out of SSE content until their meaning is known.
type toolOutput struct {
	text      *tokenOutput
	policy    toolPolicy
	prefix    string
	calls     []toolCall
	pending   []byte
	capturing bool
	body      strings.Builder
	inline    bool
	line      [3]byte
	lineLen   int
	fence     string
}

func (o *toolOutput) accept(id int) (bool, error) {
	t := o.text.tok
	if len(o.policy.allowed) == 0 || o.text.thinking || id < 0 || id >= len(t.pieces) {
		return o.text.accept(id)
	}
	switch id {
	case t.controls.toolOpen:
		o.pending = append(o.pending, toolOpenBytes...)
	case t.controls.toolClose:
		o.pending = append(o.pending, toolCloseBytes...)
	default:
		if t.control[id] {
			return o.text.accept(id)
		}
		o.pending = append(o.pending, t.pieces[id]...)
	}
	for len(o.pending) > 0 {
		if o.capturing {
			i := bytes.Index(o.pending, toolCloseBytes)
			if i < 0 {
				n := max(0, len(o.pending)-len(toolCloseBytes)+1)
				o.body.Write(o.pending[:n])
				rem := copy(o.pending, o.pending[n:])
				o.pending = o.pending[:rem]
				break
			}
			o.body.Write(o.pending[:i])
			rem := copy(o.pending, o.pending[i+len(toolCloseBytes):])
			o.pending = o.pending[:rem]
			// A closing marker inside a parameter or JSON string is data.
			body := strings.TrimSpace(o.body.String())
			if strings.HasPrefix(body, "<function=") && !strings.HasSuffix(body, "</function>") || strings.HasPrefix(body, "{") && !strings.HasSuffix(body, "}") {
				o.body.WriteString(toolClose)
				continue
			}
			fn, err := parseCall(o.body.String(), o.policy.allowed)
			if err != nil {
				return false, err
			}
			o.calls = append(o.calls, toolCall{ID: fmt.Sprintf("call_%s_%d", o.prefix, len(o.calls)), Type: "function", Function: fn})
			o.body.Reset()
			o.capturing = false
			o.lineLen = 0
			if o.policy.single {
				o.pending = o.pending[:0]
				return true, nil
			}
			continue
		}
		if !o.inline && o.fence == "" {
			if bytes.HasPrefix(o.pending, toolOpenBytes) {
				if stop, err := o.text.flush(true); stop || err != nil {
					return stop, err
				}
				rem := copy(o.pending, o.pending[len(toolOpenBytes):])
				o.pending = o.pending[:rem]
				o.capturing = true
				continue
			}
			if len(o.pending) < len(toolOpenBytes) && bytes.HasPrefix(toolOpenBytes, o.pending) {
				break
			}
			if o.lineLen == 3 {
				if i := bytes.IndexAny(o.pending, "<`\n"); i > 0 {
					o.text.pending = append(o.text.pending, o.pending[:i]...)
					rem := copy(o.pending, o.pending[i:])
					o.pending = o.pending[:rem]
					continue
				}
			}
		}
		b := o.pending[0]
		rem := copy(o.pending, o.pending[1:])
		o.pending = o.pending[:rem]
		if b == '\x60' && o.fence == "" {
			o.inline = !o.inline
		}
		if b == '\n' {
			o.inline = false
			o.lineLen = 0
		} else if o.lineLen < 3 && (o.lineLen > 0 || (b != ' ' && b != '\t')) {
			o.line[o.lineLen] = b
			o.lineLen++
			if o.lineLen == 3 && (o.line == [3]byte{'`', '`', '`'} || o.line == [3]byte{'~', '~', '~'}) {
				line := string(o.line[:])
				if o.fence == line {
					o.fence = ""
				} else if o.fence == "" {
					o.fence = line
				}
			}
		}
		o.text.pending = append(o.text.pending, b)
	}
	return o.text.flush(false)
}

func (o *toolOutput) finish(reason string) (string, error) {
	if reason == "length" && len(o.calls) > 0 && len(o.pending) > 0 {
		o.calls = nil
		o.pending = o.pending[:0]
	}
	if o.capturing {
		if reason != "length" {
			return "", errors.New("model returned an incomplete tool call")
		}
		o.calls = nil
	} else {
		o.text.pending = append(o.text.pending, o.pending...)
	}
	if _, err := o.text.flush(true); err != nil {
		return "", err
	}
	if len(o.calls) > 0 {
		return "tool_calls", nil
	}
	return reason, nil
}

func cutParameter(s string) (string, string, bool) {
	const end = "</parameter>"
	for start := 0; start < len(s); {
		i := strings.Index(s[start:], end)
		if i < 0 {
			break
		}
		i += start
		start = i + len(end)
		rest := strings.TrimSpace(s[start:])
		if rest == "" || strings.HasPrefix(rest, "<parameter=") {
			return s[:i], rest, true
		}
	}
	return "", "", false
}

func parseTypeMask(raw json.RawMessage) typeMask {
	if len(raw) == 0 {
		return typeAny
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return typeBit(one)
	}
	var many []string
	if json.Unmarshal(raw, &many) == nil {
		var m typeMask
		for _, s := range many {
			m |= typeBit(s)
		}
		return m
	}
	return 0
}

func typeBit(s string) typeMask {
	switch s {
	case "string":
		return typeString
	case "array":
		return typeArray
	case "object":
		return typeObject
	case "boolean":
		return typeBoolean
	case "null":
		return typeNull
	case "number":
		return typeNumber
	case "integer":
		return typeInteger
	default:
		return 0
	}
}

func acceptsType(raw json.RawMessage, want string) bool {
	if len(raw) == 0 {
		return true
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return one == want
	}
	var many []string
	return json.Unmarshal(raw, &many) == nil && slices.Contains(many, want)
}

func matchesType(raw json.RawMessage, mask typeMask, value json.RawMessage) bool {
	if mask == 0 {
		if len(raw) == 0 {
			return true
		}
		mask = parseTypeMask(raw)
	}
	if mask&typeAny != 0 {
		return true
	}
	switch value[0] {
	case '"':
		return mask&typeString != 0
	case '[':
		return mask&typeArray != 0
	case '{':
		return mask&typeObject != 0
	case 't', 'f':
		return mask&typeBoolean != 0
	case 'n':
		return mask&typeNull != 0
	default:
		if mask&typeNumber != 0 {
			return true
		}
		_, err := strconv.ParseInt(string(value), 10, 64)
		return err == nil && mask&typeInteger != 0
	}
}
