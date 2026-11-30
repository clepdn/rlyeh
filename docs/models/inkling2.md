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
`STRATA_INKLING2_PREFILL_SPAN` extends that reuse from one chunk to a whole
page; [prefill spans](inkling2-prefill-span.md) has its design, cost model and
validation procedure, and it defaults off pending a measurement on SM75+.
Both paths preserve selection, FP32 expert arithmetic and combine order.
There is no expert substitution or reduced-precision activation mode.

### All-VRAM expert placement

When the card holds the whole record set beside the spine, the reserve and the
workspace, the experts do not need a host copy at all: `STRATA_INKLING2_VRAM_EXPERTS`
(`RuntimeOptions::vram_experts`, default `auto`) streams the 13.76 GiB of expert
records from the mmapped checkpoint into their final VRAM address in bounded
64 MiB chunks at load and keeps no mapped pinned copy. Every expert is then
resident from the first forward, the residency table is filled at load, there is
nothing to promote and the CPU workers are switched off (they read record
addresses through host pointers). The logits are bit-identical either way: the
synthetic device test
`Inkling 2 device: all-VRAM expert placement is bit-identical and pins nothing`
runs the same 24-block model through both layouts and compares the bits.

`auto` decides from the numbers, not from the card's name: free VRAM after
attention's allocation must cover the spine, the workspace, the reserve and
every expert record. On a 22 GB card it turns on; on an 8 GiB card it stays off
and the mapped pinned copy plus the VRAM arena is exactly what earlier builds
did, so nothing changes for a card the record set does not fit. `on` makes the
load fail with the shortfall instead of falling back; `off` forces the pinned
copy even when the records would fit.

The reason this matters for serving is that the pinned copy is host RAM: four
replicas on four GPUs is 55 GiB of pinned memory, which is most of a rented
box's headroom, and it buys nothing once the records fit in VRAM. With `auto`
on a 22 GB card, such a deployment pins only the token embedding table
(0.46 GiB per replica). See [deploy/vast](../../deploy/vast) for the 4x RTX
2080 Ti kit.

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

### KV cartridges for repeated file content

Both reuse paths above need the new prompt to extend something this sequence
already consumed. A coding agent that re-reads the same file at a different
offset needs neither: the eight full-attention visits have no RoPE, so a
file's precomputed K/V can be pasted at any position. `STRATA_INKLING2_CARTRIDGES`
points the runtime at a directory of cartridges built by
`strata-inkling2-cartridge pack`; a request that contains a matching token span
mounts it instead of prefilling it, and the sliding visits, short convs and FFN
history come from the same cartridge when it carries them. The state is
approximate when the cartridge was packed with a different prefix, and [KV
cartridges](inkling2-cartridges.md) has the measurements, the format and the
rules (rows-only cartridges need 1024 live tokens after the mount, which is what
makes the cheap default safe).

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
| `STRATA_INKLING2_CPU_BACKEND` | `auto` | CPU expert projection backend. `auto` picks AVX-512, then AVX2, then the scalar reference; `scalar`, `avx2` or `avx512` forces one (an unsupported choice falls back to the next best available). All three produce bit-identical results. |
| `STRATA_INKLING2_GROUPED_PREFILL` | `1` | `0` uses the slower per-route projection for prefill, for comparison. |
| `STRATA_INKLING2_PREFILL_SPAN` | `0` (`4096` while staging is on) | Visit-major prompt prefill page in tokens: a whole number of `--prefill-page-tokens` chunks runs every visit over the whole page before the next visit, so one host expert read serves the page instead of one chunk. `0` means "choose": with staged uploads on and a context that can hold one (2,048 tokens or more), the runtime takes a 4,096-token page, which is what the measurements in [tensor-core expert GEMM](inkling2-moe-tensor-core.md) used; otherwise the chunked path. Setting a value pins it (a span equal to the chunk is the chunked path), and the logits are identical either way. See [prefill spans](inkling2-prefill-span.md). |
| `STRATA_INKLING2_KV4` | `0` | `1` keeps the eight full-attention visits' KV as four-bit rotated groups instead of FP16. See below. |
| `STRATA_INKLING2_CARTRIDGES` | unset | Directory of `*.cart` KV cartridges to mount instead of prefilling a matching span. Off by default; mounted state is approximate. `STRATA_INKLING2_CARTRIDGE_MIN_TOKENS` (512) is the shortest span worth a mount. See [KV cartridges](inkling2-cartridges.md). |
| `STRATA_INKLING2_PREFILL_SPAN` | `0` | Visit-major prompt prefill page in tokens; `0` keeps the chunked path. See below. |
| `STRATA_INKLING2_SPARSE` | `0` | `1` makes a decode token attend only the most relevant 64-token pages of the eight full-attention visits instead of the whole context. Prefill, the sliding visits and the exact path are unchanged. See [sparse paging](inkling2-sparse.md). |
| `STRATA_INKLING2_SPARSE_TOPK` | `125` | Selected pages per decode row and KV head, the sink page and the two-page recent window included (3 to 256). |

### Sparse paging of the full-attention KV (opt-in)

`STRATA_INKLING2_SPARSE=1` (`RuntimeOptions::sparse`) replaces the attention of
a *decode* token on the eight full-attention visits with attention over the
pages of KV whose low-bit key sketch matches that token's query, plus the sink
page and a two-page recent window. A page is 64 tokens, one attention tile; the
selected pages run through the same split and merge bodies the dense path uses,
so only the keys that are read change. The 40 sliding visits keep their exact
1024-token window, and a chunked prompt prefill stays exact everywhere, which is
why the prompt-boundary snapshots, prefix reuse and the long-context prefill
logits are unchanged by the flag. (A one-token `append` is a decode step, so a
prompt fed one token at a time is paged as well.)

[sparse paging](inkling2-sparse.md) is the design: the sketch format, the
selection rule, the memory and compute it adds, and what it measured against
the dense path. It works with `STRATA_INKLING2_KV4=1` (the compressed rows are
already rotated, so their sketch needs no extra transform) and with the batched
decode rows, and it is refused rather than silently ignored above a 262144-token
context. Default off.
| `STRATA_INKLING2_VRAM_EXPERTS` | `auto` | `auto` puts the whole expert record set in VRAM (and drops the mapped pinned copy) when it fits beside the spine, the workspace and the reserve; `on` requires that and fails the load otherwise; `off` keeps the pinned copy and the VRAM arena. See [all-VRAM expert placement](#all-vram-expert-placement). |
| `STRATA_INKLING2_TC_EXPERTS` | `1` | `1` runs the grouped prefill expert products on SM75 tensor cores (`mma.sync` m16n8k8, FP16 operands, FP32 accumulate). Routing, group bookkeeping and the combine order are unchanged; only the arithmetic inside one expert's two products differs. Worth it only with staged uploads below. See [tensor-core expert GEMM](inkling2-moe-tensor-core.md). |
| `STRATA_INKLING2_STAGING_GIB` | `1.5` | VRAM ring, in GiB, that each prefill visit's non-resident expert records are copied into whole (on a copy stream, underneath the visit's attention) before the projection, so the expert step reads VRAM instead of mapped pinned RAM. Borrowed from the arena for a prompt and handed back for decode, with a page also lending its own buffers' idle rows. `0` disables it. `1.5` is what the measurements used, and is the default on SM75+ cards with an expert arena; bit-identical logits either way. |
| `STRATA_INKLING2_PROFILE` | `0` | `1` records the device's CUDA-event profile (`RuntimeProfile`: attention, MoE, projection, staged copies and their overlap, hit rates). `strata-inkling2-prefill --profile` prints it; no chat or server command prints the struct yet. |

### Compressed full-attention KV (opt-in)

`STRATA_INKLING2_KV4=1` (`RuntimeOptions::kv4`) replaces the KV ring of the
eight full-attention visits with a four-bit cache; every sliding visit stays
exact FP16. Each head's 128-coordinate K and V vector is rotated with a
normalized Walsh-Hadamard transform, then quantized symmetrically to levels
-7..7 with one scale per 32-coordinate group. The transform is orthonormal and
its own inverse, so scores use a rotated query (`dot(qH, kH) == dot(q, k)`) and
the value mix is rotated back once per head before the gate. One stored vector
is 72 bytes (64 of nibbles, four binary16 scales) instead of 256 FP16 bytes,
so a full visit's ring is 3.55x smaller. The flag applies to every sequence the
object holds and to the row-batched decode step, and a prompt-boundary snapshot
carries the compressed rows of the compressed visits (72 bytes per head vector
instead of 256), so `STRATA_INKLING2_SNAPSHOT_GIB` buys about 3.5x more
positions with it enabled.

The format and the interfaces of the host reference live in
`include/strata/models/inkling2/inkling2_kv4.hpp`, its quantize/dequantize and
attention oracle in `src/models/inkling2/inkling2_kv4.cpp`, and the device
storage and packed loads in
`kernels/cuda/detail/inkling2_attn_kv4.inc.cuh`.
`tests/test_inkling2_kv4.cpp` checks the transform, the round-trip bounds and
attention from the compressed cache against FP16 attention on synthetic data;
`tests/cuda/inkling2_kv4_device.cu` (`strata-inkling2-kv4-device`) checks the
device store and the packed read path, and runs on any SM61+ card because it
uses no tensor cores.

Measured on the real checkpoint with the 3k-token long-context gate
(`strata-inkling2-long-context gpu-3k`, RTX 2080 SUPER, 1024-token chunks,
`STRATA_INKLING2_KV4=1` against `0`: logits at the final prompt positions and
16 decode steps):

| Observation | exact FP16 KV | `STRATA_INKLING2_KV4=1` |
| --- | ---: | ---: |
| prefill logit max abs / rel-L2 vs the llama.cpp golden | 0.745 / 0.0075 | 0.896 / 0.0092 |
| decode logit max abs / rel-L2 vs the llama.cpp golden | 3.077 / 0.063 | 3.325 / 0.120 |
| prefill logit max abs / rel-L2 vs the default CUDA path | 0.220 / 0.0020 | 0.693 / 0.0072 |
| greedy top-1 agreement with the golden trajectory | 17/17 | 17/17 |

What the smaller ring buys, measured on an RTX 2080 SUPER (8 GiB) with
`strata-chat --model-type inkling2 --devices 0 --max-new 64 --temperature 0`,
one turn per run, expert arena from free VRAM after the reserve:

| Context / prompt | KV mode | attention + KV | expert arena | prefill tok/s | decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 34,816 / 32,816 tok | exact FP16 | 1.60 GiB (full visits 1.06) | 1.63 GiB, 376 slots | 181.25 | 26.65 |
| 34,816 / 32,816 tok | `STRATA_INKLING2_KV4=1` | 858 MiB (full visits 306) | 2.32 GiB, 537 slots | 172.49 | 28.13 |
| 131,072 / 105,156 tok | exact FP16 | refused at admission: the context does not fit | - | - | - |
| 131,072 / 105,156 tok | `STRATA_INKLING2_KV4=1` | 1.66 GiB (full visits 1.13) | 1.60 GiB, 370 slots | 163.75 | 20.38 |

At 32k the four-bit ring frees ~0.8 GiB of VRAM, the arena grows 42% and
decode is 5.6% faster; prefill is 4.8% slower, because each stored row is now
rotated and quantized. At 128k the exact path does not fit on an 8 GiB card at
all (the eight full-attention rings alone are 4.29 GiB), while the compressed
cache runs with 1.66 GiB of attention and KV. The 128k prompt is the 32k
public-domain Alice text repeated to ~105k tokens.

The long-context gates also pass with the compressed cache enabled
(`STRATA_INKLING2_KV4=1`, `strata-inkling2-long-context`): at 10,273 tokens
greedy top-1 is 17/17 with the 1,024-token replay (16/17 with the 127-token
replay) and the worst prefill logit delta against the llama.cpp golden is
1.00–1.17; at 32,801 tokens top-1 is 17/17 with a worst prefill delta of
1.70–1.74. Both report zero failures.

The gate's own caps still pass with the compressed cache, so its errors stay
inside the envelope the runtime already ships. A multi-token full visit stages
each dequantized row into the tensor-core tile's binary16, which is a further
~5e-4 relative on top of the format's ~12% per-vector error; the decode and
FP32 split paths read the dequantized value in F32.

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
  forever). Prefill runs one slice at a time (`STRATA_INKLING2_PREFILL_SLICE`,
  default min(prefill page, 256) tokens per scheduler iteration, `0` for a whole
  prompt): a long prompt therefore streams in while the requests that already
  decode keep their token per iteration. Then every request that has a token to
  consume advances through one `decode_batch` step, so each expert is read once per
  visit for the whole batch.
- Expert misses in a batched step go to the CPU expert workers, exactly as in a
  one-token forward: the mailbox carries up to `rows x top-k` routes, one input row
  per route, and every route keeps the bits it has when it is the only route
  (tests/test_inkling2_batch.cpp compares a batched hybrid step against the GPU
  projection path bit for bit). Without that, a batched step fell back to reading
  every miss over PCIe from the GPU stream and was 4x slower per row than a
  one-token step.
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

## Long context and the VRAM budget

`--context-size` fixes the exact FP16 KV capacity: the 8 full-attention visits
cost 32 KiB per token (4.0 GiB at 131,072 tokens); the 40 sliding-window
visits use fixed 1,024-token rings. Load reserves memory in this order: KV and
attention scratch, the remaining workspace, the spine weights (1.24 GiB) and
`STRATA_INKLING2_VRAM_HEADROOM_GIB`. The expert arena gets what is left.
If the requested `--prefill-page-tokens` does not fit, only the page is halved
until it does; context and KV precision never change. If even a one-token page
does not fit, load fails and names the sizes. Verbose load output reports the
breakdown. At 131,072 tokens on an 8 GiB card (page 1,024): spine 1.24 GiB,
attention+KV 4.53 GiB, workspace 0.21 GiB, expert arena 0.78 GiB (180 slots),
0.5 GiB free. Most routed experts are therefore computed by the CPU workers.

Hybrid decode CPU workers are memory-bandwidth bound: at 128K with the small
arena (about 210 CPU routes per token, ~1 GB of expert weights) 4, 6, 8 and 12
workers decoded 18.1, 20.8, 21.9 and 21.5 tok/s (synthetic history, see
below), and 16 workers collapsed to 4.4 tok/s because the spinning workers
oversubscribe the 16 hardware threads. Keep the default of 8 (one per physical
core). Reading some misses over PCIe from the GPU instead of on the CPU
(probe only, not shipped) changed decode from 21.9 to 22.1 tok/s, within noise.

Synthetic long-decode check (8 GiB RTX 2080 SUPER, Ryzen 7 7800X3D, one real
1,024-token prefill whose KV is repeated to fill the context; decode of 48
tokens after 16 burn-in; not a real long-prompt measurement): 64K context
decoded at 33.9 tok/s (attention 10.2 ms/token, MoE 12.6 ms/token, 80% arena
hits) and 128K at 21.9 tok/s (attention 15.2 ms/token, MoE 25.1 ms/token, 45%
arena hits, 210 CPU routes/token).

For long prompts, set `STRATA_INKLING2_LONG_GOLDENS` to the pinned
`rlyeh-ref/long` directory as well. The `strata-inkling2-long-gpu-*` CTests
compare default prefill chunks with 127-token chunks, which wrap the SWA
ring at different positions. They compare 17 logits rows (prefill plus 16
teacher-forced decode steps) and sampled attention/FFN residuals at the SWA
and log-scale transitions and near the end of each prompt.

```sh
export STRATA_INKLING2_GGUF="$M"
export STRATA_INKLING2_LONG_GOLDENS="$HOME/code/rlyeh-ref/long"
flock /tmp/rlyeh-gpu.lock ctest --test-dir build-inkling2 -R 'strata-inkling2-long-gpu-' --output-on-failure
```

Both programs need the NVIDIA driver library on the loader path; a build with
`STRATA_ENABLE_CUDA=OFF` links the CUDA runtime statically but still opens
`libcuda.so.1` at run time, and without it `Inkling2Runtime::device_count()`
returns 0 and every CUDA case skips. On NixOS that is
`LD_LIBRARY_PATH=/run/opengl-driver/lib`.

At 3,137 prompt tokens the KV cache is 0.41 GiB, at 10,273 it is 0.63 GiB and
at 32,801 it is 1.31 GiB; at 128k it is 4.31 GiB, because the eight full
visits keep every position. On an 8 GiB card that leaves too little for the
expert arena, so the long-context gates run with
`STRATA_INKLING2_EXPERT_CACHE_GIB=0`. Residency never changes which experts a
token uses; it only changes where their weights are read from.

Measured margins against the CPU goldens (SM75, one sequence, cache disabled,
default 1024-token chunks and 127-token chunks, 17 teacher-forced logits rows):

| Prompt | prefill max abs | decode max abs | residual max rel-L2 | top-1 |
| --- | ---: | ---: | ---: | ---: |
| `alice-3k` | 0.69 | 2.18 | 0.118 | 17/17 |
| `alice-10k` | 0.92 | 1.63 | 0.118 | 17/17 |
| `alice-32k` | 0.93 | 3.65 | 0.118 | 17/17 |

The 0.118 outlier is `ffn_inp-17` at position 1023, and it is the oracle that
is the outlier. The in-tree reference reproduces it in both numeric modes
(0.1180 `LlamaCppCpu`, 0.1184 `Fp32`) against the device's 0.1182, and llama.cpp
disagrees with *itself* by 0.120 at that node when only its ubatch size changes
from 128 to 1 (visit 0 still matches to 1e-6), so the spread belongs to the
oracle's own accumulation, not to this path or to activation rounding.
Partitions of the same prompt are not always bit-identical once the
sliding-window ring wraps: positions 1023, 1024, 8191 and 8192 stay exactly
equal, 3k is bit-identical throughout, and the 10k and 32k runs differ by at
most 1.6e-3 relative (0.041 absolute in the logits, at 10k in the third loop
pass, visits 29/46/47) and 9.1e-5 relative at 32k, with the same argmax
everywhere. That is FP32 accumulation order, not a different set of keys; a
wrong key or a premature eviction is O(0.1).

The in-tree CPU reference runs one token at a time regardless of the prefill
partition and takes substantially longer: measured 1.4 s/token with four
threads and other work on the machine, so the 3k+10k history is about four
hours per numeric mode. That is why both modes are opt-in. To run its two numeric modes on
the same 3k and 10k histories, set `STRATA_INKLING2_LONG_CPU=1` and run:

```sh
STRATA_INKLING2_LONG_CPU=1 nice -n 19 ctest --test-dir build-inkling2 \
  -R 'strata-inkling2-long-(fp32|llamacpp)$' --output-on-failure
```
