# HTTP server

`strata-server` exposes the runtime over an OpenAI-compatible API. It is a thin
layer on top of the C++ runtime, not a second inference path — an endpoint the
loaded model has no exact implementation for returns an explicit error rather
than a degraded answer.

See [`cli.md`](cli.md) for shared flags, [`sampling.md`](sampling.md) for
sampler semantics.

```bash
./build/strata-server --model models/glm52 --model-type glm \
  --model-id glm52 --context-size 2048 --devices 0,1,2

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm52","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

It serves `/v1/models`, `/v1/health`, `/v1/chat/completions`, `/v1/completions`, and `/v1/tokenize`, with streaming over SSE. An endpoint the loaded model has no exact implementation for returns an explicit error. Measured serving overhead is about 0.04% of a decode step.

## Tool calling

`/v1/chat/completions` accepts OpenAI `tools` for a model whose chat template
renders them — Flint and Inkling 2 Mini. Other models return
`400 unsupported_parameter`; `/v1/completions` never takes tools. The loaded
model renders function definitions into its native template.

- `tool_choice` `"auto"` (or absent) is the normal path. `"none"` drops the
  declarations from the prompt and disables output call parsing. Existing
  assistant calls and tool results are still rendered as history.
- Inkling 2 also accepts `"required"` and named choices of the form
  `{"type":"function","function":{"name":"get_weather"}}`. The name must match
  a declared tool; only that tool is offered for a named choice. Both modes
  instruct the model to call a tool and return an error if it does not produce
  a completed call. This is prompt-based, not grammar-constrained decoding.
  Flint accepts only `"auto"` and `"none"`.
- `response_format: {"type":"json_object"}` combined with `tools` is rejected;
  the constrained answer and the call markup cannot share one turn.
- `parallel_tool_calls` defaults to true. `false` ends the turn as soon as the
  first call closes — streaming or not — rather than decoding calls it would
  discard.
- Assistant messages may carry `tool_calls` and `reasoning_content` and may
  omit `content`; `tool_call_id` links a `tool` result back to its call. A tool
  result may be an empty string, which is a command with no output.

A non-streaming response puts calls in `message.tool_calls`, each with an
`id`, `"type":"function"`, and a function name and argument string. It sends
`"content":null` if the turn only called functions. A completed Inkling 2 call
sets `finish_reason` to `"tool_calls"`; Flint returns `"length"` if its turn
hit the token budget. An unclosed invocation is not a completed call. The
server returns calls for the client to execute, and does not run tools itself.

Streaming sends an empty role chunk, then for each call a delta naming it —
`{"tool_calls":[{"index":i,"id":"call_…","type":"function","function":{"name":"…","arguments":""}}]}`
— followed by the argument delta(s). Flint can send fragments as it decodes;
Inkling 2 sends the name and one argument delta as soon as a complete native
invocation frame closes, without waiting for the rest of the turn. Clients
concatenate argument deltas for a given call index. Reasoning is carried
separately in `reasoning_content`.

Flint arguments follow the reference parser's typing: a value whose schema type is
`string` (including `["string","null"]` and an `anyOf` that admits a string) is
the text between the tags, exactly as written; every other value, including a
key with no schema, is trimmed and parsed as JSON, and becomes a JSON string if
it does not parse. Call markup for a function the request did not offer is not
a call: it stays in `content` instead of disappearing.

Inkling 2 uses `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`.
The server keeps the `args` bytes as generated. If the arguments do not parse
as a JSON object, it logs a warning and still returns the raw argument string;
clients should validate it before execution. An invocation for an undeclared
name or with an unrecognized envelope remains content.

For DeepSeek V4 on two GPUs, see
[the rank-local TP2 route](#fastest-deepseek-v4-route-rank-local-tp2) above for
the fastest supported topology and what it requires.

## Model router mode

Instead of one model fixed at startup, `strata-server` can run as a router over
a declarative catalog and spawn an isolated single-model child per selection.
The router itself is GPU-free: it never interprets weights and never substitutes
another catalog entry.

```bash
cat > models.ini <<'EOF'
version = 1

[*]
context-size = 8192
max-new = 256

[alpha]
name = Alpha Writer
model = glm52
model-type = glm
load-on-startup = true

[beta]
name = Beta Editor
model = kimi-k3
model-type = kimi-k3
EOF
./build/strata-server --models-preset models.ini --models-max 1 --port 8080
```

Relative `model` paths resolve against the directory containing the catalog.
Entries accept extra launch arguments verbatim plus optional sampler defaults
(`max-new`, `temperature`, `top-p`, `seed`) that apply when a request does not
set its own value.

Behavior:

- Standard OpenAI requests route by the top-level `model` field; an unloaded
  model autoloads on first use (`--no-models-autoload` rejects instead).
- With `--models-max N` (default 1), the least-recently-used idle child is
  evicted to admit a new one. A child serving a request is never evicted;
  a fully busy slot returns `503` with `all model slots are busy`.
- `/v1/models` lists every catalog entry with `status`
  (`unloaded`/`loading`/`loaded`/`failed`) and its sampler defaults.
- `POST /models/load {"model":"ID"}` and `POST /models/unload {"model":"ID"}`
  manage children explicitly; unloading a busy model returns `409`.
- Children are ordinary `strata-server` processes on loopback ports, so a child
  crash surfaces as `failed` status with its exit code, and streamed responses
  pass through byte-for-byte.

Router-mode steady-state RSS currently includes the full monolithic binary
(~158 MiB mapped) even though no CUDA context is created; shrinking this to a
lightweight dispatcher binary is tracked in
[issue #38](https://github.com/ro99/strata/issues/38).

## Multi-GPU front router

`apps/strata_router.py` fronts N independent `strata-server` replicas (one per
GPU) with a single OpenAI-compatible endpoint. It is a pure proxy: request
bodies, methods, query strings, status codes, and response bodies pass through
verbatim, including the top-level `model` field (every replica is started with
the same `--model-id`, so the model id is never used to pick a replica).

- **Affinity.** The conversation key is the value of `X-Strata-Conversation`
  (or `X-Session-Id`) when present, otherwise a hash of the first system
  message's content plus the first user message's content (chat completions),
  or of the prompt prefix (`/v1/completions`). The key is mapped to a replica
  by rendezvous (highest-score) hashing over the full replica set, so a replica
  that dies only moves the keys pinned to it, and a key keeps picking the same
  replica while that replica is healthy — which is when prefix reuse and
  prompt-boundary snapshots pay off.
- **Least-busy fallback.** With no key, or when the affine replica is
  unhealthy, the healthy replica with the fewest in-flight requests is chosen;
  ties are broken by the stable hash order of the replica id. In-flight counts
  include streaming responses until the last byte is written. `/v1/models`
  always uses this path (catalogs are not merged).
- **Health.** A background thread polls `GET /v1/health` on every replica each
  `--health-interval` (default 2 s). A replica becomes unhealthy after 2
  consecutive failures and healthy again after 1 success; a replica whose last
  known state is unknown (no probe has answered yet) is treated as unhealthy
  for selection. `GET /health` and `GET /v1/health` on the router report
  `{"status":"ok"|"degraded","replicas":[...]}`.
- **Proxying and errors.** Any method+path under `/v1/` is forwarded verbatim
  (method, query string, body bytes, and the Content-Type/Authorization/Accept
  and affinity headers); the response status, headers, and body stream back in
  chunks and are flushed as they arrive, so a token reaches the client as it is
  produced. A client disconnect aborts the upstream request and decrements the
  in-flight count. With no healthy replica the router answers
  `503 {"error":{"code":"no_replica_available"}}`; a connection failure is
  retried once on the next healthy replica, then
  `502 {"error":{"code":"replica_unreachable"}}`.

It is standard-library-only so it runs on a bare CUDA container:

```bash
python3 apps/strata_router.py \
  --replicas http://127.0.0.1:8080,http://127.0.0.1:8081,http://127.0.0.1:8082,http://127.0.0.1:8083 \
  --port 8020
```

`--dry-run` prints the resolved configuration and exits 0.
