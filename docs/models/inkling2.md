# Inkling 2 Mini

The `inkling2` runtime accepts the original-layout `Inkling-2-Mini-UD-Q4_K_M.gguf`
(`general.architecture=inkling2`). Pass the GGUF **file** to `--model`. The
mainline `inkling2_loop` export is a different checkpoint layout and is not
accepted. The runtime is text-only and runs on one SM75-or-newer CUDA GPU.

```sh
cmake -S . -B build-inkling2 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_INKLING2_CUDA=ON \
  -DSTRATA_INKLING2_CUDA_ARCHITECTURES=75
cmake --build build-inkling2 --parallel 4 --target strata-chat strata-server

M="$HOME/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf"
./build-inkling2/strata-chat --model "$M" --model-type inkling2 --devices 0 \
  --max-new 80 --reasoning-effort minimal \
  --prompt 'What is the capital of France? Answer in one sentence.'
./build-inkling2/strata-server --model "$M" --model-type inkling2 \
  --model-id inkling2 --devices 0 --host 127.0.0.1 --port 8080
```

The build needs a CUDA toolkit and compatible host compiler. The shared CUDA
backend is not needed. Both programs use the BPE tokenizer from the GGUF and
render the native chat template. The HTTP server exposes the same tokenizer
for `/v1/tokenize` and logprobs. Reasoning effort accepts `none`, `minimal`,
`low`, `medium`, `high`, `xhigh`, or `max`; omitted uses the checkpoint template's
default. Images are not supported by this runtime.

### OpenAI tool calling

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"inkling2", "max_tokens":72, "temperature":0, "reasoning_effort":"none",
    "messages":[{"role":"user","content":"What is the current temperature in Paris? Use get_weather."}],
    "tools":[{"type":"function","function":{"name":"get_weather",
      "description":"Get the current temperature in Celsius in a city.",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice":"auto"
  }'
```

The client can replay the returned assistant message and append a `tool`
message with the returned `tool_call_id` to get a final answer. Set
`"stream":true` for SSE tool deltas; by default, a turn can return multiple
calls. For named and required choices and malformed arguments, see
[server tool calling](../server.md#tool-calling).

## Placement and performance

The output head, attention and loop weights stay in VRAM in their checkpoint
formats. Expert weights (13.76 GiB) and the token embedding table (0.46 GiB)
stay in mapped pinned RAM. The runtime uses free VRAM, minus a configurable
reserve, to cache copies of expert records. There are no NVMe expert reads
after load. Host RAM must be large enough to pin all experts and embeddings.

Expert residency uses decayed route counts keyed by physical block and expert.
A looped block shares its records across all three visits and every visit
contributes to their counts. No expert is evicted during a forward. Promotions
run on a copy stream and only become visible after the copy completes. On
one-token forwards the GPU projects the VRAM residents while CPU workers
compute the misses. In multi-token prefill, the GPU groups routes by expert
and reuses the expert weights across routed tokens; misses read mapped RAM.
Both paths preserve selection, FP32 expert arithmetic and combine order.
There is no expert substitution or reduced-precision activation mode.

### Cross-request prefix reuse

The one sequence a runtime owns survives between requests. A request whose
prompt is an **exact token extension** of what that sequence already consumed
prefills only its suffix; anything else resets first. Since a turn that is
appended to a conversation renders the previous prompt unchanged, a coding
agent's second and later turns are the case this covers, and `usage.cache_n`
in the HTTP response reports how many prompt tokens were reused.

Only extension, never a rewind, is sound here: the sliding-window visits -- two
of every three -- keep a 1024-slot ring, so the runtime cannot be handed a
mid-conversation rewind point at all. One sequence also holds 4 KiB of FP16 K/V
per token per visit over 48 visits, 192 KiB per token of context, so keeping a
second *live* sequence in VRAM (the way GLM-5.3's prefix ring keeps several) is
not affordable next to this model's expert arena. An identical repeat of the same
prompt is recomputed too, because the runtime only holds logits for the position
it just consumed. `strata-server --full-reprefill` (or
`RuntimeConfig::enable_incremental_kv_continuation = false`) restores a fresh
sequence per request; `strata-chat` spells the same switch `--full-reprefill`.

A reused request therefore runs its suffix through whatever chunking that suffix
implies rather than through the chunking of a full prefill, so its logits can
differ from a fresh prefill's in the last bits, exactly as changing
`--prefill-page-tokens` does. Selection, arithmetic and combine order are
untouched.

The reused prefix is everything the sequence consumed, i.e. the previous prompt
*plus* the tokens the model generated for it, and the next prompt has to
reproduce those bytes exactly. Three normalizations break that in practice, all
of them on the client's side of the wire:

- reasoning. The template renders an assistant turn's reasoning only when the
  client sends it back in `reasoning_content` (which this server returns by
  default). A client that replays only `content` loses the thinking block, so
  the re-render is no longer an extension and nothing is reused.
- tool calls. Call arguments re-render with sorted keys and compact separators,
  so a turn whose generated argument JSON was not already canonical stops
  matching.
- text. The prompt is tokenized from bytes, and the byte-level BPE of the
  concatenated pieces is not guaranteed to return the model's own piece
  sequence, so even a faithful echo can differ from what the model emitted.

  So the end of the request's own prompt -- the one boundary a client cannot
  rewrite -- is kept as well: a host snapshot of the sequence state taken right
  after prefill. It holds the consumed rows of the eight full-attention visits
  (32 KiB per token), the 40 sliding rings whole (~320 MiB at a 1024-token prefill
  chunk), and the short-conv and FFN post-conv histories: ~400 MiB at a 2k-token
  prompt, ~2 GiB at 50k. When the next prompt extends that prompt but
  not the tokens generated after it, the snapshot is restored and the client's
  own version of the suffix is prefilled. That is what covers an agent that
  replays `content` only or re-renders its tool calls, and it costs one
  restore plus a suffix prefill instead of the whole prompt. Extension reuse
  still wins when it applies, because it prefills less. One snapshot is kept, and
  `STRATA_INKLING2_SNAPSHOT_GIB` (`0` disables, `2` default) bounds it: a state
  larger than the budget is not snapshotted, and the request then only reuses the
  live sequence by exact extension.

The expert cache survives between requests either way. Context capacity and
prefill scratch are fixed at load. The generic
placement planner does not model these allocations; verbose load output reports
reserved device memory and pinned expert weights.

| Option | Default | Effect |
| --- | ---: | --- |
| `--prefill-page-tokens` | `1024` | Maximum tokens per prefill chunk. Smaller chunks save scratch VRAM but reuse fewer weights. |
| `STRATA_INKLING2_VRAM_HEADROOM_GIB` | `0.5` | Free VRAM to leave outside the expert arena, after fixed allocations. |
| `STRATA_INKLING2_EXPERT_CACHE_GIB` | `-1` | Additional arena cap in GiB. `-1` uses available VRAM up to the reserve; `0` disables the cache. |
| `STRATA_INKLING2_PRELOAD` | `1` | Fill the arena at load, prioritizing weights of the looped core. `0` starts with empty slots. |
| `STRATA_INKLING2_PROMOTE_DECODE` | `8` | Maximum new resident records per one-token forward. `0` disables these promotions. |
| `STRATA_INKLING2_PROMOTE_PREFILL` | `96` | Maximum new resident records per multi-token chunk. `0` disables these promotions. |
| `STRATA_INKLING2_CACHE_DECAY` | `0.99` | Score multiplier per token. Set to `1` to count all uses equally. |
| `STRATA_INKLING2_SNAPSHOT_GIB` | `2` | Host budget for one prompt-boundary snapshot of the live sequence state. `0` disables cross-request reuse by snapshot (exact extension still applies); a prompt whose state exceeds it is prefilled in full. |
| `STRATA_INKLING2_CPU_THREADS` | `8` | CPU expert worker count (`0`–`64`). `0` serves all decode misses on the GPU through mapped RAM. |
| `STRATA_INKLING2_GROUPED_PREFILL` | `1` | `0` uses the slower per-route projection for prefill, for comparison. |

Measured on an RTX 2080 SUPER (8 GiB, SM75) and Ryzen 7 7800X3D;
1,024-token chunks, one sequence, greedy decode, load time excluded. Each
row is a separate run, not a median. Hit percentages count routed uses,
not bytes; decode hits are from the last 64 tokens. VRAM excludes the CUDA
context and other clients.

| Prompt | Prefill tok/s | Decode tok/s | Prefill / decode VRAM hit | VRAM used (expert arena) |
| --- | ---: | ---: | ---: | ---: |
| 1,024 prose | 150.2 | 47.6 (256 tokens) | 48.9% / 90.5% | 6.74 GiB (4.78 GiB) |
| 1,024 code | 151.5 | 45.5 (256) | 47.8% / 88.6% | 6.74 GiB (4.78 GiB) |
| 8,192 prose | 138.3 | 43.0 (128) | 66.9% / 86.0% | 6.74 GiB (4.45 GiB) |
| 32,768 prose | 121.7 | 35.8 (64) | 67.0% / 81.6% | 6.75 GiB (3.71 GiB) |

On the same 1,024-token prose input, the original uncached mapped path ran
at 5.91 prefill and 5.68 decode tok/s (32-token prefill chunks, 64 decode
tokens). CUDA stream events measured 163.4 ms/token in decode expert
projections including PCIe reads, and 6.8 ms/token in attention. In the new
path's last 64 decode tokens, that fell to 7.6 ms/token for projection
(including 2.8 ms waiting for and gathering CPU results) and 5.3 ms/token
for attention. Decode is not CUDA-graph captured. Prefill uses GPU expert
compute only; CPU workers are used for one-token forwards.

## Continuous batching

`strata-server --batch-slots N` (default 1) makes the server hold N independent
sequences in one runtime and advance one request per sequence in a shared decode
step. Before it, Inkling 2 was served inline in the accept loop, so two requests
could not overlap at all.

- Memory. A sequence slot's KV is 192 KiB per token of context, so N slots at the
  default 2,048-token context cost N x 384 MiB of VRAM. Page admission shrinks the
  prefill page first; a context that does not fit with N slots is refused at load.
  Two slots are the realistic envelope on an 8 GiB card.
- Admission. The server detaches a connection thread per request, and the executor
  enqueues it (64 requests, after which submission is refused rather than queued
  forever). One prefill runs at a time, because it owns the stream for its chunks
  anyway. Then every request that has a token to consume advances through one
  `decode_batch` step, so each expert is read once per visit for the whole batch.
  A batched step never uses the CPU expert workers (they serve one-token
  forwards): its misses are read from mapped pinned RAM on the GPU, so the
  expert-cache hit rate matters more for a batch than for a single request.
- Streaming. The generation thread produces a request's text pieces and the
  request's own connection thread replays them, so a socket write never stalls
  the batch. A client that disconnects cancels only its own request.
- Per-slot reuse. Every slot keeps its own ledger of consumed tokens (exact
  extension) and its own prompt-boundary snapshot (a client that replays only
  `content`). `STRATA_INKLING2_SNAPSHOT_GIB` is the budget for all slots together
  and is divided equally between them.
- Bits. A row of a batched step is bit-identical to appending that token to its
  own sequence alone: `RuntimeDevice::forward_batch` runs the same kernels with
  per-row positions, per-sequence FFN post-conv histories and the attention row
  form, and one row of sequence 0 delegates to the original `forward()`.
  `tests/test_inkling2_batch.cpp` compares a batch against separate one-sequence
  runs, and `tests/test_inkling2_batch_host.cpp` checks the scheduler (queueing,
  per-request streaming, cancellation and per-slot reuse) against a fake runtime.
- `--batch-slots 1` keeps the single-sequence executor path every measurement in
  this document was taken on.

What the batch buys is request concurrency, not a faster single request: a
batched step costs more than a one-row step because its expert reads spread over
more routes. Measure it on the target card with the real checkpoint before
claiming a throughput number.

## Regression fixtures

Set `STRATA_INKLING2_GGUF` and `STRATA_INKLING2_ACTIVATIONS` to the checkpoint
and the pinned `rlyeh-ref/activations` tree and run CTest in the CUDA build.
The runtime test checks prefill and 31 additional logits rows under the fixed
reference history, not under an independently diverging greedy trajectory.
The reference CPU build rounds activations before quantized matmuls; SM75
keeps the FP32 activations. The SM75 test uses the following maximum absolute
logit error caps against those CPU goldens:

| Prompt | Prefill measured / cap | Decode measured / cap | Top-1 mismatch (step; CPU margin) |
| --- | ---: | ---: | --- |
| `one-token` | 0.262 / 0.30 | 1.296 / 1.45 | none |
| `short-fact` | 1.286 / 1.40 | 2.037 / 2.25 | 3; 0.00768 |
| `code-prefix` | 0.235 / 0.30 | 3.431 / 3.60 | 14; 0.04040 |

The test also checks residual-stream nodes before/after the loop transitions
and verifies that reset followed by partitioned prefill preserves the sequence.
A separate test compares all 48 residual streams plus the prefill and first
decode logits against the in-tree FP32 CPU reference with matching FP16 KV,
without llama.cpp's activation rounding.
