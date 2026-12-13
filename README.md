# PolyStrata Go server

A local OpenAI-compatible server for text chat with Qwen4-35B-A3B. The Go binary reads the tokenizer metadata from the model's GGUF and runs a resident `strata-poly` process over stdin/stdout. It needs an existing engine binary and model files. There are no Python or setup.py dependencies.

## Run

Use Go 1.23 or later. Copy `config.example.json` to `config.local.json` and set the engine and model paths.

```sh
go build .
./polystrata-go -config config.local.json -check-config
./polystrata-go -config config.local.json
```

The configuration check reads the GGUF tokenizer without launching the engine. For a split GGUF, pass the first shard to `--model`. Keep the remaining shards next to it or specify them with native `--shard` arguments. Additional engine options go straight into the `engine.args` array. The server adds `--serve` if needed. The engine's working directory defaults to the config file's directory and can be overridden with `engine.cwd`. Relative engine arguments keep their usual meaning in that working directory. Set `tokenizer_gguf` to override the tokenizer source if needed.

```sh
curl http://127.0.0.1:8080/v1/models

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-local","messages":[{"role":"user","content":"Say hello."}],"stream":true}'
```

`GET /health` reports the engine's context size after it is ready. Chat completions support text messages, streaming with optional usage, token budgets, stop strings, and Qwen4's `reasoning_effort`. Thinking defaults to `off`. The server binds to loopback. One request generates at a time and up to 16 can wait. On disconnect the server sends `STOP` and waits for the engine's terminal event before reusing the process.

The queue covers tokenization and generation. Full queues return HTTP 429. A prompt and its requested output must fit the engine context. Nonzero `frequency_penalty` and `presence_penalty` use a 64-token history window by default.

`progress_timeout_seconds` defaults to 300 seconds (omitted or zero). Advancing prefill or a generated token resets the timer. On timeout the server sends `STOP` and allows 15 seconds for the engine to finish. A responsive engine can serve the next request. If it stays stuck, the service terminates the engine and attempts up to three restarts after unexpected engine exits. Pending responses receive HTTP 504 on inference timeout or 503 during shutdown. Streams that have already started report errors as SSE events.

## Generation and tokenization

The optional config fields `max_tokens` (default 65536, capped by remaining
context) and `max_request_bytes` (default 8388608) control the default output
budget and input size. An explicit client budget must fit the context.
Text messages accept strings and arrays of text parts. Chat sampling also
accepts `top_k`, `min_p`, `repeat_penalty`, `penalty_last_n` and `logit_bias`
(a JSON object mapping token IDs to values between -100 and 100).

To set server-side default sampling parameters for a model, add an optional
`default_sampling` object to its server config. It accepts `temperature`,
`top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`,
`presence_penalty`, and `penalty_last_n`, plus optional `thinking` and
`non_thinking` sub-objects selected by `reasoning_effort` (`off` vs
`low`/`high`/`xhigh`). Explicit parameters on each request override the
defaults.

To reduce repetition for a particular model, add an optional `default_penalties`
object to its server config. It accepts `repeat_penalty`, `frequency_penalty`
and `penalty_last_n`. For example, `"default_penalties": {"repeat_penalty": 1.18, "penalty_last_n": 4}`
discourages reusing the last four tokens. A short window helps preserve common
words elsewhere in the answer. Each request can override individual values.
Set `penalty_last_n` to 0 in a chat request to disable all repetition penalties
for that request. Without this config object, sampling defaults stay unchanged.

POST `{"content":"hello"}` to `/tokenize` for plain text token IDs and count.
POST `{"tokens":[72,105]}` to `/detokenize` for decoded content. IDs depend on
the tokenizer. Incomplete UTF-8 sequences return an error.

## LocalAI gRPC

Run the backend in a separate process on the same host as LocalAI.

```sh
./polystrata-go -config config.local.json -addr 127.0.0.1:50051
LOCALAI_EXTERNAL_GRPC_BACKENDS=polystrata:127.0.0.1:50051 local-ai run
```

Select `backend: polystrata` in the LocalAI model YAML and enable
`template: {use_tokenizer_template: true}` to pass structured messages.
Use a local GGUF accessible at the path LocalAI supplies. LoadModel replaces
the configured model path, context and thread count when supplied. Other
engine arguments come from the server config, so use compatible shard and
adapter settings. Free unloads the model. One model is resident per worker.
The backend uses Health, Status, LoadModel, Free, Predict, PredictStream,
TokenizeString and Detokenize from the [LocalAI protocol](https://github.com/mudler/LocalAI/blob/master/backend/backend.proto).
Send tool definitions with structured messages. Plain prompts use plain BPE.
Requests requiring grammar constraints, media, logprobs, or an isolated
prompt cache are rejected. Reload with LoadModel after an engine failure.

## Function calling

Send OpenAI function definitions in `tools` on `POST /v1/chat/completions`.
Use `tool_choice` with `auto` (default), `none`, `required`, or
`{"type":"function","function":{"name":"get_weather"}}`.
Required and named choices prefill the start of a call, skipping the separate
reasoning phase for that turn. Set `parallel_tool_calls: false` for a single call.
Strict JSON Schema mode (`strict: true`) is unsupported.

When the finish reason is `tool_calls`, read each function name and parse its
`arguments` JSON string. For streaming, collect `delta.tool_calls` by index.
The server emits each complete call before the finish event. The client validates
and executes the functions. Send the assistant message with its calls back in
`messages`, followed by one text result per ID, for example
`{"role":"tool","tool_call_id":"call_...","content":"17 C"}`.

## Test

```sh
go test -race ./...
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf go test -run TestQwen4GGUF ./...
```

The default tests use a fake engine to exercise HTTP streaming and cancellation. The optional GGUF test checks token IDs and the rendered prompt against the Qwen4 reference vectors. This release serves one Qwen4 text model. Vision and concurrent decoding are outside this release’s scope.

## Optimization data

On Linux and macOS, Qwen4 expert routing counts are collected by the engine and reused the next time the model loads. The server creates a per-model state directory under `v1/models/<fingerprint>/`. The key samples the model and its shards so that model aliases can share state. Sampling is a cache key and does not verify a model download.

Set `"data_dir": "/data/polystrata-data"` to keep the state on a persistent volume. Relative paths in the config resolve against the config file. Relative environment paths resolve against the server’s working directory. With no explicit setting, the server uses `POLYSTRATA_DATA_DIR`, then `$LOCALAI_DATA_PATH/polystrata-data`, then `$XDG_STATE_HOME/polystrata-go` (default `~/.local/state/polystrata-go`). Set `data_dir` to `"-"` to disable automatic state management. For a LocalAI deployment, the same state directory can live on its `/data` volume.

On first use, a compatible `expert-profile.txt` next to the GGUF can seed the counts. With `--draft-head-q4` and compatible MTP options, the server can also import a `draft_vocab.bin`. With several models in one folder, name the companions `<GGUF-stem>.expert-profile.txt` and `<GGUF-stem>.draft_vocab.bin`, using the first shard's stem for a split model. Companion files are assumed to belong to the model they accompany. The checks cover expert coordinates and token ID ranges. Imported files are copied into state, so the model directory can be mounted read-only. Existing `draft-vocab.bin` companions also work.

Explicit engine options take precedence. If the state directory is unavailable or held by another engine, the server starts without managed optimization data. An explicit `--expert-profile` path remains the caller's responsibility and should only have one writer.

### Base vocabulary and runtime statistics

If no companion vocabulary is available and the MTP options allow it, the server
can build one from the GGUF in Go. It uses the embedded English/code seed only
when the tokenizer matches the verified Qwen4 fingerprint. It appends CJK
tokens in ID order and stores the reusable vocabulary under
`v1/tokenizers/<tokenizer-fingerprint>/draft-vocab-base-v1.bin`.
See [the seed notice](assets/README.md) for its source and license.

`GET /stats` reports the most recent engine completion, including prefill and
decode times, MTP acceptance, prompt reuse, and cache counters when the engine
reports them. The latest sample stays in memory and resets on restart.

Set `"adaptive_vocab": true` to collect aggregate token counts for completed
requests. The setting defaults to false. It counts generated non-control
tokens, including generated reasoning, and stores no prompt text or output
sequence. The fixed-size per-model histogram is saved every 30 seconds when
changed and on graceful shutdown. It includes the tokenizer fingerprint so a
different tokenizer starts a fresh histogram. The histogram is input for future
adaptive vocabulary selection.
