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

The queue covers tokenization and generation. Full queues return HTTP 429. A prompt and its requested output must fit the engine context. Nonzero `frequency_penalty` and `presence_penalty` use a 64-token history window.

`progress_timeout_seconds` defaults to 300 seconds (omitted or zero). Advancing prefill or a generated token resets the timer. On timeout the server sends `STOP` and allows 15 seconds for the engine to finish. A responsive engine can serve the next request. If it stays stuck, the service terminates the engine and exits so the supervisor can restart it. Pending responses receive HTTP 504 on inference timeout or 503 during shutdown. Streams that have already started report errors as SSE events.

## Test

```sh
go test -race ./...
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf go test -run TestQwen4GGUF ./...
```

The default tests use a fake engine to exercise HTTP streaming and cancellation. The optional GGUF test checks token IDs and the rendered prompt against the Qwen4 reference vectors. This release serves one Qwen4 text model. Vision, tool calls, concurrent decoding, and LocalAI gRPC are outside this release's scope.
