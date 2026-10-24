# Command-line usage

Every CLI flag, the dry-run planner, samplers, and the HTTP server. Extracted
from the README, which is now a landing page.

For what Strata is and which models it runs, see the [README](../README.md).
For how the code is organised, see
[`current-architecture.md`](current-architecture.md).

## Quick start

You need a C++20 compiler, CMake 3.20+, Make, and CUDA 12.8 (or a compatible
toolchain) for the GPU backend. Gemma 4 image requests additionally use the
installed ImageMagick decoder for bounded PNG, JPEG, and WebP inputs.

```bash
git clone https://github.com/ro99/strata
cd strata
make check
```

Place a checkpoint under `models/` in its original Safetensors form. Strata reads the shards as published — there's no conversion step and no second copy of the weights on disk.

```bash
./build/strata-chat \
  --model models/dsv4f --model-type deepseek \
  --context-size 8192 --max-new 256 --devices 0,1,2 \
  --vram-fraction 0.95 --pin-resident-arena --flash-attention
```

#### Fastest DeepSeek V4 route: rank-local TP2

`--decode-topology rank-local-tp2` gives each of two GPUs rank-local ownership of
the decode chain and joins the layers with collectives instead of routing every
layer through the host. On the reference pair it is the fastest supported path.

It is opt-in and admitted fail-closed, because it needs all of:

- a build with NCCL (the default build has it **off**);
- exactly **two** CUDA devices;
- both devices at compute capability **8.6** — the DeepSeek device-resident
  kernels are validated only there, so a 4090, A100, H100, or 50-series device
  is refused rather than approximated ([#23](https://github.com/ro99/strata/issues/23));
- at least **two NUMA nodes**, one per rank;
- a context of **65,536 tokens or fewer**
  ([#22](https://github.com/ro99/strata/issues/22)).

The first four are checked before the checkpoint is opened, so an unusable
configuration costs a second rather than a model load, and Strata names the
condition that failed. The context bound is the exception: it is not checked at
admission today, so an over-large `--context-size` is accepted, loads, and then
fails at the first affected layer. Either way nothing silently falls back to a
slower or less exact path.

`-DSTRATA_ENABLE_NCCL=ON` locates NCCL itself. It looks in the active Python
environment (`nvidia-nccl-cu12`), `NCCL_HOME`, a tar install under
`/usr/local/nccl*` or `/opt/nccl*`, the distribution packages under `/usr`, and
the CUDA toolkit — printing the header and library it chose, both taken from the
same installation. If you have none of these, install NCCL by
[NVIDIA's guide](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html)
or `pip install nvidia-nccl-cu12`; to point at a specific copy, pass
`-DSTRATA_NCCL_INCLUDE_DIR=` and `-DSTRATA_NCCL_LIBRARY=` together.

```bash
cmake -S . -B build-nccl -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_NCCL=ON
cmake --build build-nccl --target strata-server -j

# Pin the device order: CUDA does not enumerate GPUs the way nvidia-smi does,
# so without this --devices can select different physical cards on the same box.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
./build-nccl/strata-server \
  --model models/dsv4f --model-type deepseek --model-id dsv4 \
  --devices 1,2 --context-size 4096 --vram-fraction 0.95 \
  --decode-topology rank-local-tp2 --port 8080

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

`--decode-topology rank-local-tp2` implies `--device-resident-runtime`, so the
physical KV pages, device-resident mHC, CUDA attention, and NUMA-local routed
experts come with it. Pass `--device-resident-runtime` alone for the same
contract on the centralized topology. Both flags work identically on
`strata-chat` and are rejected by every non-DeepSeek `--model-type`.

##### Prompt processing

The device-resident path processes the prompt a page at a time. A page runs
layer-major with one fused device mHC state per row, and its routed experts
execute **on the GPU**, reading the same transformed shards the host expert
kernels read — the routed experts are 156 GB and exist in host memory in one
layout, so the device reads that layout rather than requiring a second copy.
Decode is unchanged and keeps the experts in the two NUMA-local CPU shards,
which is where a one-row step wants them.

Physical attention is batched across all rows in a page: appends complete first
to satisfy the KV lease contract, then one page request covers every row for a
layer. On SM86, multi-row E4M3 block-128 query and KV projections decode FP8 in
registers and use BF16 tensor-core matrix multiplication without expanding the
persistent weights. Unsupported capabilities and single-row decode retain the
native kernel.

On the reference 2× RTX 3090 pair, three interleaved 677-token/page-8192 pairs
improved median total prefill from **81.24 s / 8.33 tok/s** to
**52.96 s / 12.78 tok/s**, a **1.53×** speedup. Physical-attention dispatches
fell from 29,111 to 86, kernel launches from 553,109 to 1,655, and page reads
from 6.99 GB to 30.56 MB. The query projection's device term fell from 7.21 s
to 0.334 s. The measured total-prefill ranges were 13.53 s for the
main-equivalent arm and 2.63 s for the candidate, so the median improvement and
every paired improvement were outside the observed spread.

Prefill and decode therefore use different expert kernels, as they do in every
CPU-GPU hybrid stack. The prefill kernel is held to the scalar oracle within
one BF16 mantissa step per output rather than to bit equality with the CPU
one; page-major execution itself remains bit-exact, and routes, precision,
top-k, expert count and mHC semantics are unchanged.

Measured on 2× RTX 3090, an 18-token prompt and 31 decode steps including
warm-up:

| topology | ms/token | tok/s |
| --- | --- | --- |
| centralized | 133.080 | 7.51 |
| rank-local-tp2 | 112.494 | 8.89 |

Those are single-turn figures at a 4,096-token bound. Decode cost is a function
of context length, so a long multi-turn session is dominated by re-prefill
rather than by the step measured here.

Each topology is deterministic and exact against its own oracle, but the two are
**not token-identical to each other**: rank-local reduces in a different order,
so greedy decode can select a different token a dozen steps in. Switching
topology changes the text a request returns, not only its speed.

Gemma 4 uses its native W8A16 checkpoint directly and enables CUDA attention:

```bash
./build/strata-chat \
  --model models/gemma4 --model-type gemma4 \
  --context-size 2048 --max-new 256 --devices 0,1,2
```

Laguna S 2.1 runs its NVFP4 experts as shipped; the resident spine is pinned
first and the routed experts fill whatever VRAM is left:

```bash
./build/strata-chat \
  --model models/laguna-s-21 --model-type laguna \
  --context-size 2048 --max-new 256 --devices 0,1,2
```

Startup prints a banner with the checkpoint, the selected devices, the VRAM
budget, the attention path and the active sampler, then load progress and the
elapsed load time. Decoding defaults to greedy (`--temperature 0`) for
reproducible output. Multi-turn chat reuses the cached prefix and only prefills
new tokens.

#### Flint expert offloading

`--model-type flint` reads either the original `RecursiveSI/flint` BF16
Safetensors snapshot or the official `RecursiveSI/flint-nvfp4-gguf` file in
place (`--model` may name the `.gguf`, or a directory holding exactly one
`.gguf` and no `config.json`). The dense spine stays on one GPU; routed experts
use exclusive VRAM and pinned-RAM caches over NVMe demand reads. No converted
checkpoint or full-model RAM allocation is required. Other GGUF quantizations
are rejected; the GGUF tokenizer is rebuilt from its metadata and matches
`tokenizer.json` id for id.

Flint has a private SM75 CUDA target, independent of the shared SM86/SM120
backend. With a CUDA toolkit and compatible host compiler available:

```bash
cmake -S . -B build-flint -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_FLINT_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DSTRATA_FLINT_CUDA_ARCHITECTURES=75
cmake --build build-flint --parallel 2

STRATA_FLINT_SUBSTITUTE=off ./build-flint/strata-chat \
  --model /path/to/flint --model-type flint --devices 0 \
  --context-size 2048 --max-new 128 --prompt 'Hello'
```

On NixOS, expose the NVIDIA driver with
`LD_LIBRARY_PATH=/run/opengl-driver/lib`. The generic shared-backend planner and
load-report VRAM counters do not describe this private CUDA backend; the
`[flint]` spine/tier/ready lines report its actual placement.

Exact routing is the default. To opt into **approximate**, cache-dependent,
decode-only expert substitution, prefix the chat command with
`STRATA_FLINT_SUBSTITUTE=ssd`. `ssd` replaces a cold route only with an expert
already in RAM or VRAM; `vram` requires the replacement to be in VRAM.
`STRATA_FLINT_SUB_PROTECT=4` keeps the strongest four of six routes unchanged;
`STRATA_FLINT_SUB_CANDIDATES=32` searches the best 32 router candidates. Bounds
are 0–6 protected routes and 6–256 candidates. Replacements are unique and
renormalized using their original sigmoid scores. Prompt prefill never substitutes.
This is not Regolith's resident-logit bonus and does not prune or rewrite weights.

`STRATA_FLINT_HOST_CACHE_GIB` sets an explicit positive pinned-RAM budget; absent,
the runtime pins MemAvailable minus a 3 GiB reserve. RAM is sized after VRAM and
the tiers are exclusive (promotion to VRAM frees the RAM copy; VRAM eviction
demotes to RAM), so no more is pinned than the experts the VRAM quota cannot hold.
`STRATA_FLINT_VRAM_HEADROOM_GIB` reserves GPU memory (default 0.5 GiB). Both tiers
are bounded; an undersized machine fails initialization instead of falling back
to host arithmetic (hybrid decode's CPU experts are a deliberate split of the fast
path, not a fallback). Verbose output reports expert requests, VRAM/RAM hits, NVMe
reads/bytes and substitutions. Lower read counts alone do not establish quality.

BF16 checkpoints use BF16 weights; the NVFP4 GGUF is decoded in registers from
its E2M1 values, per-16 UE4M3 scales and per-tensor/per-expert F32 scales. Both
keep BF16 KV with FP32 activations/accumulation on Turing;
exact routing does not promise bitwise equality with SGLang's BF16 execution.
The real-checkpoint two-token GPU smoke matched an independent CPU reference
on all top-10 logits (maximum absolute difference 0.0018). This is a numerical
smoke, not a model-quality benchmark. BF16 expert misses are expensive, and
262k-context operation was not validated
on the 8 GiB card. Flint's shared server surface is text-only; structured tool
calls are not implemented.

One local smoke on an RTX 2080 SUPER (8 GiB), 30 GiB host RAM, context 1024,
4 GiB host expert cache and a 0.5 GiB VRAM reserve used a 3692 MiB spine and
214 GPU expert slots (four resident experts per MoE layer plus 26 streaming
slots). Prompt: `Reply with only: Hello.`, greedy, eight prompt tokens and
48 decoded tokens. Reads and substitutions below include the whole turn:

| Routing | Decode tok/s | NVMe expert reads | Substitutions |
|---|---:|---:|---:|
| Exact (`off`) | 1.56 | 11594 | 0 |
| Approximate (`ssd`, protect 4, candidates 32) | 1.96 | 8829 | 3085 |

These are single runs, not a repeated benchmark or a quality guarantee.
Outputs differed: exact ended with `Hello.`, substitution with `Hello`.
Separate `vram` multi-turn smoke exercised replacement and reused 11, then
23 prompt tokens. The isolated Flint behavior/device suite passed 33/33 with
no skips on this GPU, including sink/window wraparound, cache admission,
recovered allocation failures and invalid-token sequence preservation.

NVFP4 on the same GPU with other desktop clients closed, `STRATA_FLINT_VRAM_HEADROOM_GIB=0.25`
and the automatic RAM budget: a 1494 MiB spine, 3303 VRAM expert slots
(70 resident per MoE layer) and 8742 RAM slots (14.4 GiB) hold all 12,032
experts. One five-prompt greedy session, 255 decoded tokens per turn:

| Turn | Exact tok/s | NVMe reads | `vram` substitution tok/s | NVMe reads |
|---:|---:|---:|---:|---:|
| 1 (cold) | 11.3 | 10154 | 14.2 | 8885 |
| 2 | 17.7 | 1032 | 20.2 | 1557 |
| 3 | 18.8 | 287 | 25.7 | 521 |
| 5 | 18.9 | 65 | 26.9 | 53 |
| 6 | 19.2 | 26 | 27.9 | 12 |

Once warm, the exact path is bound by copying RAM-tier experts to the GPU;
`vram` substitution avoids those copies at the cost of approximate routing.
These are single runs, not a quality benchmark.
A greedy spot check (`1) capital of Australia 2) 17*23 3) chemical symbol for
gold`) gave the same answers from NVFP4 and BF16: Canberra, 391, Au.

Prompt prefill is layer-major in chunks of `STRATA_FLINT_PREFILL_CHUNK` tokens
(default 256, 1–2048; `1` is the token-serial reference). Each chunk is routed
exactly, grouped by expert, and every needed expert runs once over its rows
through one launch per projection (single-row experts keep the FP32 GEMV path,
so their numbers match the serial reference); only the final prompt row
computes logits. 2048-token chunks roughly halve the expert upload traffic per
token at the cost of about 230 expert slots of VRAM (activation and grouped-row
buffers grow with the chunk), which measured 46 s -> 40 s for a 15.8k-token
prompt on this machine. Attention over the chunk is tiled: one block per KV
head and 16 query rows stages K/V in shared memory once for the whole GQA
group and every row of the tile. NVFP4 batched projections use Turing FP16
tensor cores: weights decode to FP16 exactly, activations are rounded to FP16
with a per-row power-of-two scale, and accumulation stays FP32.
`STRATA_FLINT_PREFILL_MATH=fp32` selects the FP32 CUDA-core path; the grouped
expert launch has both an FP16-tensor-core and an FP32-tile variant (both are
NVFP4-only). BF16 weights always use the FP32 path. When the whole expert set fits in the VRAM quota plus RAM, the
runtime preloads it at startup (19 GiB in about 10 s here) so the first prompt
does not read NVMe; `STRATA_FLINT_PRELOAD=0` disables that.

**Hybrid prefill** (`STRATA_FLINT_HYBRID`, default 1). A short chat turn touches
almost every RAM-tier expert once, so PCIe uploads dominate its prefill: before
this change a 42-token prompt spent 0.95 s of its 1.21 s in wave uploads
(11.5 GiB, 6,955 records). The same records read on the CPU run at about
58 GB/s versus 12 GB/s over PCIe. For every layer the runtime now hands the
RAM-tier experts whose route count is small to the CPU (`submit_batch` /
`wait_batch` on the same pool hybrid decode uses) while the GPU enqueues the
resident experts, the uploads and the grouped launches for everyone else, so a
layer costs about max(CPU, GPU) instead of uploads + GPU. The CPU kernel
decodes each 1.77 MB NVFP4 record once and applies it to all of that expert's
rows (AVX-512/AVX2/scalar specializations for 1–8 rows; tests compare each
against the double reference and across thread counts). The CPU rows are placed
first in the layer's grouped row space, so one contiguous H2D hands them to the
same deterministic scatter the GPU rows use, in route-rank order; the CPU's FP32
summation order differs from the GPU's, so long prompts diverge from the
all-GPU path after enough tokens (reported below). SSD-tier misses keep the
existing NVMe-read-and-upload path, and the RAM records a wave could otherwise
recycle are pinned during the layer. The per-expert row cap is measured, not
guessed: chunks of at most 64 rows use 4 rows, larger chunks 8, because at 8
an extremely short chunk becomes CPU-bound (42 tokens: 0.27 s at 4 versus
0.32 s at 8). `STRATA_FLINT_HYBRID_PREFILL_ROWS=K` (0–8, `0` disables) forces
one cap, and `STRATA_FLINT_CPU_THREADS` sizes the pool.

Measured before/after on the reference machine (off vs on, same binary path,
context 4096 unless noted, 128 greedy tokens, single runs):

| Prompt tokens | Prefill before | Prefill after | Decode tok/s before | Decode tok/s after |
|---:|---:|---:|---:|---:|
| 42 (short prose) | 1.21 s / 34.8 tok/s | 0.28–0.33 s / 128–150 tok/s | 83.7 | 85.1–87.3 |
| 290 (prose) | 2.25 s / 128.7 | 1.20–1.21 s / 239–241 | 77.5 | 84.1–84.8 |
| 1,222 (prose) | 5.34 s / 228.7 | 3.71–3.73 s / 327–329 | 71.8 | 91.0 |
| 1,710 (code) | 6.27 s / 272.6 | 4.95–5.00 s / 342–343 | 69.1 | 79.5–82.6 |
| 15,827 (prose, ctx 32768) | 63.08 s / 250.9 | 54.56 s / 290.1 | 59.9 | 68.3–69.1 |

The decode gains come from the VRAM reclaim below, not from the CPU prefill:
with `STRATA_FLINT_HYBRID_PREFILL_ROWS=0` the 1,222-token prefill is 5.34 s and
its greedy ids are identical to the pre-change build (md5 `0667055c`); with the
CPU on, 3.71 s and the first 10 of 128 ids match. The 42-token prompt matched
all 128 ids, the code prompt 98 of 128, and the three-question check still
answers Canberra, 391 and Au (at the default 128 tokens the model spends most
of the budget restating its reasoning, so the visible list is cut after
"1) Canberra"; at 256 tokens it prints all three). Output stays coherent
because only the FP32 summation order changes, not the weights.

**Embedding placement.** `model.embed_tokens.weight` is 615 MB
(150,144 x 2,048 BF16) and decode reads one 4 KiB row per token while prefill
reads m rows, so the table now lives in pinned host memory and the GPU gathers
it zero-copy through `host_device_pointer()` (the captured token graph captures
the mapped address like any VRAM one; `tests/test_flint_device.cpp` checks
embedding/embedding_batched/embedding_token from a pinned table are bit-identical
to a VRAM table). That frees 347 expert slots, and with the prefetch pool below
the arena grew from 3,048 slots (quota 59/layer + 19 streaming + 256 pool) to
3,396 slots (quota 72/layer + 12 streaming) at context 4096; pinned RAM is
14.7 GiB of expert records (8,904 slots) plus 0.6 GiB for the table. At context 32768 the
quota went from 49 to 62 per layer.

**Prefetch pool size.** The fast path's predicted-expert pool is carved out of
the arena and promoted from RAM while the next token runs. It is now sized by
`STRATA_FLINT_PREFETCH_SLOTS` (0–4096): the default is 256 slots when hybrid
decode is off (measured 30.9 versus 28.9 tok/s on the 1,222-token prose decode)
and 0 when it is on, where the CPU already serves the RAM tier. With hybrid on,
a non-zero pool is a loss: 64 slots 74.0 tok/s, 128 78.0, 256 76.2, 0 88.9 on
the same prompt, because every promoted record is another 1.77 MB PCIe copy
(24–27 MiB per token) and the slots come out of the resident quota. Giving them
to residency (0 slots) is strictly better.

Measured on the same machine with the NVFP4 GGUF:

| Prompt tokens | Prefill tok/s, preload off | Prefill tok/s, preload on |
|---:|---:|---:|
| 33 | 6.8 | 24.8 |
| 275 | 35.7 | 97.2 |
| 1388 | 90 | 135.9 |

On a 300-token prompt (preload off) the token-serial, batched FP32 and batched
FP16 paths took 26.0 s, 10.8 s and 9.6 s, chose the same top-1 at all 13 checked
positions and the same greedy continuation; final logits (scale about 33)
differed by at most 0.78 serial vs FP16 and 1.04 FP32 vs FP16, from per-expert
accumulation order and FP16 activation rounding. Batched prefill is therefore
not bit-identical to token-serial prefill.

**Fast decode path.** With the NVFP4 GGUF, preload on and every expert resident
in VRAM or pinned RAM, each decode token is one captured CUDA graph: routing
(exact or substituted) runs on the GPU against a device residency table, expert
FFNs are fused (gate/up, then down plus weighted combine), RAM-tier experts are
computed on the CPU (hybrid decode, below) or, with `STRATA_FLINT_HYBRID=0`,
read in place by the GPU through mapped pinned memory, and predicted experts for
the next token are copied on a second stream into a VRAM prefetch pool carved
out of the expert arena (`STRATA_FLINT_PREFETCH_SLOTS`, default 256, or 0 with
hybrid decode on; see the measured pool sizes above). Anything else (BF16, preload off or skipped, an expert
not resident) runs the host-driven path; the `[flint] fast decode path` line
says which and why. `STRATA_FLINT_FAST=0` forces the host path,
`STRATA_FLINT_FAST_GRAPH=0` runs the same kernels uncaptured, and
`STRATA_FLINT_FAST_CHECK=1` synchronizes after every kernel to name a faulting
call. `STRATA_FLINT_PROFILE=1` prints per-token device time by class of work;
`STRATA_FLINT_DUMP_TOKENS=1` prints the generated ids for path comparisons.

The fast path needs the whole expert set resident, so the pinned budget must
cover what the VRAM quota cannot: 16.25 GiB at context 4096 with a desktop
session holding about 0.85 GiB of VRAM. Its tier log line reports the slot
counts; a smaller budget skips preload and falls back to the host path.
Greedy exact output matched the host path token for token (128 tokens on a
1,222-token prose and a 1,711-token code prompt). `vram` substitution follows
the same rule on both paths, but the fast path keeps the tier LRU fixed during
decode and promotes only into its pool, so it substitutes against a different
VRAM set: 8012 versus 6586 substituted routes over the same 128 prose tokens,
and different output.

**Hybrid decode** (`STRATA_FLINT_HYBRID`, default 1 on the fast path). Read over
PCIe 3.0, the RAM-tier experts (about three quarters of each token's routed
weights) moved at about 12 GB/s and took most of the decode time. The CPU reads
the same pinned records at about 58 GB/s. In each MoE layer the GPU routes,
publishes the normed hidden state and the RAM-tier ranks to a mapped mailbox,
and computes the shared expert and its VRAM-tier ranks. Meanwhile
`STRATA_FLINT_CPU_THREADS` threads (default 8, 1–64) compute the RAM-tier ranks
with AVX-512 (AVX2 or scalar where absent) NVFP4 kernels, and the GPU adds their
sum before the next layer. The handshake stays inside the captured token graph:
a GPU spin kernel waits on the CPU's release flag, about 15 µs per layer. A
missing reply fails the request after 2 s on the GPU or 5 s on the host instead
of hanging. Prefill uses the same pool for its multi-row batch (hybrid prefill,
above), which also covers speculative-verification forwards; BF16 records are
not NVFP4, so BF16 keeps the host path and never uses the CPU. The CPU adds in a
different order than the GPU, so output is close to `STRATA_FLINT_HYBRID=0`
but not bit-identical. Over 128 greedy tokens the prose prompt matched for 108
tokens and the code prompt for all 128 (`vram`: 55 and 128). A three-question
check answered Canberra, 391 and Au. The end-of-request line
`[flint] hybrid decode:` reports RAM ranks per token, CPU time and the time
spent waiting for the GPU.

Same GPU, desktop session running, context 4096, `STRATA_FLINT_HOST_CACHE_GIB=16.25`,
`STRATA_FLINT_VRAM_HEADROOM_GIB=0.25`, preload, prefill chunk 1024 (169 and
199 tok/s prefill), 128 greedy tokens, single runs, before hybrid decode existed
(its "Fast" rows are today's `STRATA_FLINT_HYBRID=0`):

| Decode path | Routing | Prose tok/s | Code tok/s |
|---|---|---:|---:|
| Host (`STRATA_FLINT_FAST=0`) | exact | 18.3 | 17.8 |
| Fast | exact | 26.8 | 24.6 |
| Host | `vram` | 24.6 | 22.7 |
| Fast | `vram` | 35.6 | 32.0 |
| Fast + speculation K=2 | exact | 12.3 | 11.9 |
| Fast + speculation K=4 | exact | 10.2 | 9.6 |
| Fast + speculation K=8 | exact | 7.6 | 6.5 |

Same settings with the desktop session stopped (60 resident experts per MoE
layer), 8 CPU threads, after the decode attention and projection changes below
(host and fast exact output identical with `STRATA_FLINT_HYBRID=0`, 128/128
tokens on both prompts):

| Decode path | Routing | Prose tok/s | Code tok/s |
|---|---|---:|---:|
| Host (`STRATA_FLINT_FAST=0`) | exact | 21.8 | 20.8 |
| Fast, `STRATA_FLINT_HYBRID=0` | exact | 30.2 | 27.7 |
| Fast, hybrid (59 resident/layer + 256-slot pool) | exact | 75.4 | 69.8 |
| Fast, hybrid (72 resident/layer, embedding in pinned host) | exact | 91.1 | 79.5 |

Before those changes the hybrid rows were 57.7/53.1 (exact) and 67.8/62.7
(`vram`), and `STRATA_FLINT_HYBRID=0` exact was 27.8/25.3. Thread scaling on
the prose prompt (exact, before the changes): 4 threads 48.5, 6 55.9, 8 57.7,
12 55.5, 16 42.5 tok/s. With hybrid on, a token spends about 5.5 ms in CPU
expert compute and the rest waiting for GPU-side work (attention, spine, VRAM
experts, handshakes), so the GPU side is the bound.

**Decode attention and projections.** Single-token attention (`attention`,
`attention_position`, `attention_cached_position`) is a split-KV kernel: a
block owns one KV head and a fixed slice of positions, its 8 warps are the 8
query heads sharing that KV head, so each cached K/V row is read from DRAM once
with 16-byte loads; the last block of a KV head folds the slices in fixed order
(deterministic, one launch, graph-capturable; the split count depends only on
capacity and window). It needs a 1.08 MB workspace per decode stream
(`attention_scratch_floats`). Synthetic, 32 q / 4 KV heads × 128: 1,222
positions 79 → 19 µs, 16,000 positions 1431 → 137 µs (23 → 239 GB/s), with
prefill (`attention_batched`) still on the per-head kernel. The NVFP4 decode
GEMVs stage the activation vector once per block in shared memory and stream
weights evict-first (q 232 → 293 GB/s, lm_head 322 → 397 GB/s, q/k/v/o per
layer 58 → 43 µs) without changing accumulation order, and the fast path's
attention block is 4 launches per layer (q/k/v group, fused norm/rope/KV
append, attention, o projection with fused residual). Model, exact, prose:
at 1,222 context the profiled attention slot fell from 7.0 to 4.3 ms per token
(attention kernel alone); at a 15,827-token prompt (context 32768,
`STRATA_FLINT_HOST_CACHE_GIB=17.5`) it fell from 25.9 to 6.1 ms and decode went
from 26.4 tok/s (profiling run) to 63.1 tok/s with both changes. A 36-token
prompt decodes at 77.8 tok/s exact.

`STRATA_FLINT_SPECULATE=K` (0–16, default 0) enables prompt-lookup speculative
decoding: up to K drafted tokens are verified in one batched forward, accepted
greedily or by exact speculative sampling. On this machine it is a net loss:
a verification forward runs the host-driven batched path and touches up to
6(K+1) experts per layer, most of them RAM-tier, so it costs far more than the
tokens it saves (measured with hybrid off). Leave it off. Verification uses the batched prefill kernels,
whose rounding differs from decode's, so a speculative greedy run is not
bit-identical to plain decode: code-prompt runs with K=2 (first different token
at position 98 of 128) and K=4 diverged; K=8 and every prose run matched.

### The interactive session

Once loaded, `strata-chat` prompts with `›`. The prompt is a real line editor:
history on `↑`/`↓`, `←`/`→` and `Home`/`End` to move, and the usual
`Ctrl+A`/`Ctrl+E`/`Ctrl+U`/`Ctrl+K`/`Ctrl+W` edits. It moves over whole
characters, so a prompt containing non-ASCII text edits correctly.

| Command | |
|---|---|
| `/help` | list the commands |
| `/clear` | forget the conversation so far (a `--system` message is kept) |
| `/regen` | generate the last answer again |
| `/stats` | throughput so far this session |
| `/save FILE` | write the transcript to `FILE` as Markdown |
| `/exit` | quit; `Ctrl+D` does the same |

`Ctrl+C` stops a generation in progress and keeps the partial answer, marking
the turn `[interrupted]`; on an empty prompt it quits. A second `Ctrl+C` during
the same generation exits immediately, which is the way out if a model's decode
loop does not honour cancellation.

#### Where the numbers are reported

Throughput is reported twice, and never as a live counter — a running figure
only ever describes the last few tokens.

After each answer, that turn:

```
  prefill 3,565 tok in 5.57 s (640.21 tok/s)   decode 128 tok in 20.29 s (6.31 tok/s)
```

and on exit, the session:

```
  session
    turns     3
    prefill   10,695 tok in 16.71 s   640.02 tok/s average
    decode    312 tok in 49.70 s   6.28 tok/s average
    load      51.32 s
```

Each average is that phase's total tokens over its total seconds, so a
two-token turn does not weigh as much as a two-hundred-token one. Prefill and
decode are never combined: a prompt token and a generated token do not cost the
same thing. When a turn reuses a cached prefix, the prompt tokens that were not
re-prefilled are reported separately rather than counted as prefill work.

#### Streams

**Only generated text goes to stdout.** The banner, load progress, the prompt,
slash-command output, per-turn and session figures, and every error go to
stderr. So this writes exactly the answer, with the chrome still on the
terminal:

```bash
./build/strata-chat --model models/gemma4 --model-type gemma4 \
  --prompt "Name three primary colors." > answer.txt
```

Colour is used only when stderr is a terminal, and is disabled by `--no-color`
or by setting `NO_COLOR`. With stdin redirected, `strata-chat` reads one prompt
per line and prints one answer per line, with no editor and no colour.

### Planning a load before making it (`--dry-run`)

Whether a model is fast usually comes down to one question that is invisible
until the weights are already loaded: does everything fit on the GPUs, or is
some class of weight being streamed on every decode step? `--dry-run` answers it
in about a second, without reading a single weight:

```bash
./build/strata-chat \
  --model models/gemma4 --model-type gemma4 \
  --context-size 8192 --devices 0,1,2 --dry-run
```

```
component               size     tier      cuda:0      cuda:1      cuda:2    per step
-------------------------------------------------------------------------------------
attention           8.39 GiB   device    3.36 GiB    3.49 GiB    1.55 GiB    8.39 GiB
feed-forward       20.59 GiB   device    8.24 GiB    8.58 GiB    3.78 GiB   20.59 GiB
norm                5.06 MiB   device    2.02 MiB    2.11 MiB  950.00 KiB    5.06 MiB
output-head         2.62 GiB   device           -           -    2.62 GiB    2.62 GiB
vision              1.03 GiB   device    1.03 GiB           -           -           -
kv-cache            1.41 GiB   device  576.00 MiB  592.00 MiB  272.00 MiB    1.41 GiB
workspace           2.25 GiB   device  768.00 MiB  768.00 MiB  768.00 MiB           -
-------------------------------------------------------------------------------------
device total       36.29 GiB            13.93 GiB   13.40 GiB    8.96 GiB
admitted budget                         19.81 GiB   19.81 GiB   13.04 GiB

  layer blocks  cuda:0=0..23, cuda:1=24..48, cuda:2=49..59
  hops          2 cross-device activation transfers per decode step
  decode reads  33.02 GiB device, 0 B host-to-device, 0 B nvme  (bytes per step, not a duration)
  max context   200599 tokens at this placement
  verdict       fits: every weight, cache, and workspace is device resident
```

The plan is then cached under `~/.cache/strata/plans` and the next real load
reuses it, so what runs is what the dry run printed. A plan is keyed by
checkpoint contents, GPU set, context size, and device list; change any of them
and it is recomputed automatically. `--replan` forces a fresh one,
`--no-plan-cache` neither reads nor writes one, and `--plan-cache DIR` (or
`$STRATA_PLAN_CACHE`) moves the directory.

Read the table as an instance of `τ = max_r W_r/B_r + Σ_serial`: the `per step`
column is the `W_r` volume each component contributes to one batch-1 decode
step, split by the resource that serves it. It is a byte count, not a duration
— the planner measures no bandwidth and converts nothing to milliseconds.

What each verdict means:

| Verdict | Meaning |
|---|---|
| `fits` | Every weight, cache, and workspace is device resident. Decode reads no PCIe and no NVMe. |
| `fits with a host tier` | Sparse classes are cached in VRAM over a host-resident copy. Decode streams the misses over PCIe. |
| `I/O dependent` | The resident set exceeds VRAM plus host RAM, so steady-state decode reads NVMe. Caching cannot manufacture sparsity in a dense model. |

Placement is prescriptive for Gemma 4: the plan chooses contiguous, byte-balanced
layer blocks sized to each GPU's admitted budget, and the load performs exactly
that assignment. For GLM and DeepSeek the plan is descriptive — it sizes and
admits the placement those runtimes already perform and reports it without
changing it, so a planning defect cannot regress a validated runtime.

`--dry-run` exits `0` when the configuration fits and `1` when it does not, so it
works as a preflight check in a script. `strata-server` takes the same flags.

The DeepSeek command above favors decode throughput: pinning adds about 17
seconds to startup on the development machine, then avoids pageable host-staging
stalls while loading expert weights into VRAM.

Flags worth knowing:

| Flag | Purpose |
|---|---|
| `--devices 0,1,2` | CUDA devices to use |
| `--context-size N` | Context ceiling enforced by the runtime |
| `--max-new N` | Tokens generated per turn (default `256`) |
| `--prompt TEXT` | Answer `TEXT` and exit instead of prompting |
| `--system TEXT` | Prepend a system message to the conversation |
| `--no-color` | Plain output even when stderr is a terminal (`NO_COLOR` does the same) |
| `--vram-fraction F` | Fraction of free VRAM budgeted for weight caching (default `0.85`) |
| `--host-memory 216G` | Host RAM ceiling for the resident weight arena |
| `--pin-resident-arena` | Page-lock DeepSeek's resident weights for faster host-to-device demand loads |
| `--prefill-page-tokens N` | Prompt rows per layer-major prefill page, for models whose runtime pages prefill (DeepSeek, GLM-5.3). Zero keeps the runtime default |
| `--device-prefill` | Build prompt attention state on the device instead of the host, where the runtime offers it. On GLM-5.3 it is worth about 1.38x and is unavailable above `--context-size 2048` |
| `--flash-attention` | Use the exact CUDA attention fast path where it is faster |
| `--no-prepack-mhc` | Disable the default exact AVX2-packed mHC projection path |
| `--dry-run` | Size and place every component against this machine, print the plan, cache it, and exit without reading weights |
| `--replan` | Recompute and overwrite a cached placement plan |
| `--plan-cache DIR` | Directory for cached plans (default `~/.cache/strata/plans`) |
| `--no-plan-cache` | Neither read nor write a cached plan |
| `--temperature F` | Default sampling temperature when a request does not set one (default `1.0`) |
| `--top-p F` | Default nucleus cutoff when a request does not set one (default `1.0`) |
| `--seed N` | Default seed when a request does not set one |
| `--models-preset FILE` | Run as a model router over a catalog instead of loading one model — see [`server.md`](server.md) |
| `--models-max N` | Router: maximum concurrently loaded children (default `1`) |
| `--no-models-autoload` | Router: reject requests for unloaded models instead of autoloading |


## Elsewhere

Three subjects that used to live here have their own documents:

| | |
|---|---|
| [`sampling.md`](sampling.md) | sampler options, their exact semantics, reproducibility, future-entropy lookahead |
| [`server.md`](server.md) | `strata-server` and the OpenAI-compatible API |
