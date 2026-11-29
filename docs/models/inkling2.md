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

Each request starts a fresh sequence; the expert cache survives between
requests. Context capacity and prefill scratch are fixed at load. The generic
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
