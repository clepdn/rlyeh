# Qwen3.8-Flash-Next (Qwen4-Exp) on one 8 GiB Turing card

`--model-type qwen4exp` runs `nvidia/Qwen3.8-Flash-Next-FP4-Local`
(`Qwen4ExpForConditionalGeneration`, text path) with tiered expert offload:
VRAM, pinned host RAM, and the checkpoint on NVMe. **Every piece of model
arithmetic runs on the GPU**; the host reads bytes, hashes n-gram row
addresses, and schedules from device-computed routing. Sampling is Strata's
shared host sampler over device-computed logits, as for every other model.

Measured on: RTX 2080 SUPER 8 GiB (SM75, PCIe 3.0 x16, 13.07 GB/s pinned H2D),
Ryzen 7 7800X3D, 30 GiB RAM, Crucial P5 2 TB behind LUKS (2.85 GB/s for the
2.6 MB O_DIRECT expert reads this runtime issues).

## Build (NixOS / no system CUDA)

The Qwen4-Exp kernels are their own CUDA target (`strata_qwen4exp_device`,
SM75 and SM86 by default) and do not need the shared CUDA backend, so the rest
of Strata can stay a stub build:

```bash
TC=/path/to/cuda-toolkit          # nvcc + cudart + cccl, host gcc <= 14
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_CUDA_COMPILER=$TC/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/path/to/gcc14/g++ \
  -DCUDAToolkit_ROOT=$TC
cmake --build build --target strata-chat strata-server
export LD_LIBRARY_PATH=/run/opengl-driver/lib   # libcuda on NixOS
```

cudart is linked statically and nvcc's implicit link directories are cleared:
on NixOS nvcc's host compiler can come from a different glibc, and inheriting
its library directories puts that glibc in the executable's RPATH (a crash at
load time).

## Run

```bash
./build/strata-chat --model ../models/Qwen3.8-Flash-Next-FP4-Local \
  --model-type qwen4exp --context-size 8192 --max-new 1024 --reasoning-effort low
```

`--reasoning-effort` is `low`, `medium`, or `xhigh` (the template default).
The prompt ends inside an opened `<think>` block. A turn whose rendered prompt
extends the previously fed tokens reuses the recurrent, KV and n-gram state
(`--full-reprefill` disables that).

Environment knobs (host-specific sizes are not CLI flags):

| Variable | Default | Meaning |
|---|---|---|
| `STRATA_QWEN4EXP_HOST_CACHE_GIB` | MemAvailable at load - 3 GiB | pinned RAM expert tier |
| `STRATA_QWEN4EXP_VRAM_HEADROOM_GIB` | 0.16 | VRAM left free after all allocations |
| `STRATA_QWEN4EXP_STREAM_SLOTS` | 46 | VRAM slots for streaming; the rest hold the frequency-ranked resident set |
| `STRATA_QWEN4EXP_PREFETCH_VRAM_RANKS` | 3 | predicted next-layer experts uploaded speculatively |
| `STRATA_QWEN4EXP_PREFETCH_RAM_RANKS` / `_DEPTH2_RANKS` | 10 / 4 | predicted experts read ahead from NVMe for layer+1 / layer+2 |
| `STRATA_QWEN4EXP_IO_THREADS` | 8 | demand NVMe readers |
| `STRATA_QWEN4EXP_ENGRAMS` | `/mnt/engrams/qwen4exp-ple` if present | packed n-gram table directory (`off` = read rows from the checkpoint) |
| `STRATA_QWEN4EXP_SUBSTITUTE` | off | **approximate** expert substitution in decode: `ssd` or `vram` (see below) |
| `STRATA_QWEN4EXP_SUB_PROTECT` / `_SUB_CANDIDATES` | 4 / 20 | ranks always routed exactly / router candidates for substitutes |
| `STRATA_QWEN4EXP_PROFILE`, `_TIMELINE`, `_TRACE` | off | diagnostics (per-category device time; per-layer timeline to /tmp/q4timeline.txt; routing trace file) |

`--prefill-page-tokens` sets the prompt tokens processed layer-major per pass
(default 2048); every pass streams the experts it touches once per layer.

## Placement

| Tier | Contents |
|---|---|
| VRAM (~5.4 GiB) | MXFP8 attention / Gated-DeltaNet projections, BF16 hyper-connection mixers, routers, MXFP8 shared experts, BF16 `lm_head`; recurrent, conv and KV state; activations |
| VRAM (rest, ~0.8 GiB) | routed-expert slots: a frequency-ranked resident set plus a streaming region |
| RAM (~25 GiB on an idle 30 GiB host) | pinned LRU of raw expert spans (FP4 payload + still-compressed CSF scales); all CSF exception lists (97 MB) |
| NVMe | the checkpoint: experts (60 GiB), PLE n-gram table (28.8 GB, rows read on demand), embedding rows |

Formats are decoded from the bytes on disk, in registers, on the device: NVFP4
experts (E2M1 via a PRMT lookup, E4M3 group-16 scales from the CSF stream), MXFP8
(E4M3 x E8M0 group-32), BF16. Nothing is requantized; activations are FP32.

Decode per layer: route on device, copy routing ids to the host, upload the
missing experts on a high-priority copy stream (CSF expansion runs on its own
stream so copies stay back to back), start the MoE on experts already resident
while uploads land, then speculatively upload layer+1's top-3 predicted
experts (router of layer+1 applied to this layer's MoE input: rank-1..6 accuracy
0.93..0.67) behind the demand uploads. Uploading ranks 4-6 too cost ~3 ms/token
(more link traffic than demand uploads saved); top-2 cost ~1 ms/token. Prefill streams the next layer's experts
from NVMe while the current one computes, and uses tiled kernels.

## Measured

| | |
|---|---|
| Load | ~8 s (5.4 GiB spine; experts are not preloaded) |
| Decode | 112-117 ms/token (~8.7 tok/s) averaged over tokens 31-200 of a cold process, 25 GiB RAM tier (was 130 ms with 18.3 GiB) |
| Prefill, 53-token chat turn, cold RAM tier | 9.7 s |
| Prefill, 20-token follow-up turn in a session | 2.8 s |
| Prefill, 4,034 tokens (sparse QSA active) | 52 s (77.5 tok/s) |

Decode is bound by PCIe bytes: each layer needs ~7 non-resident experts of
2.6 MB; ~28% of expert uses hit the VRAM resident set and ~90% of the rest hit
the RAM tier after warm-up. Prefill is bound by NVMe: a prompt longer than ~100
tokens touches nearly every expert of every layer.

## Packed n-gram table (optional, e.g. on an Optane)

The checkpoint stores each n-gram row's 80-byte payload and 10-byte scales in
separate tensors (two random reads per row, 16 rows per token).
`scripts/pack_qwen4exp_engrams.py <model> <dir>` writes them interleaved
(28,800,138,240 bytes, one read per row) and verifies sampled rows;
`scripts/setup_qwen4exp_engram_optane.sh` (root) formats an Intel Optane M10
for it (lean ext4: the table leaves ~390 MB of the 29.26 GB device) and packs.
At load the runtime checks the manifest, size and 256 sampled rows against the
checkpoint, then reads with 512-byte O_DIRECT. Measured: row fetch 0.70 -> 0.21
ms per decode token and 44.5 -> 12.2 ms for a 62-token prompt; decode ms/token
is unchanged within noise (the fetch was never significant there).

## Expert substitution (approximate, opt-in)

Decode only. The router's top `_SUB_CANDIDATES` are computed; ranks below
`_SUB_PROTECT` always run as routed; a lower-ranked pick that would need a
transfer is replaced by the best-ranked already-resident expert outside the
top 10, weights renormalized over the final 10 (as `norm_topk_prob` does).
`ssd`: replace only picks that would be read from NVMe (substitute may be in
RAM or VRAM). `vram`: replace any pick not in VRAM (substitute must be in VRAM).

Measured vs the exact model on a 400-token greedy continuation (KL of
next-token distributions, argmax agreement), and decode ms/token (tokens
31-200, essay prompt, exact = ~113):

| Mode | ms/token | KL mean | argmax agree | PPL (exact 2.057) |
|---|---|---|---|---|
| ssd, protect 4, cand 20 | 99.5 | 0.006 | 97.3% | 2.062 |
| ssd, protect 0, cand 32 | 97.4 | 0.033 | 94.5% | 2.175 |
| vram, protect 4, cand 20 | 100.4 | 0.024 | 95.5% | 2.108 |
| vram, protect 0, cand 20 | 101.9 | 0.056 | 91.5% | 2.228 |
| vram, protect 2, cand 32 | 99.0 | 0.055 | 92.0% | 2.090 |

`ssd` with the defaults is the best trade: it removes nearly all NVMe reads
(13 -> 2 per token) for a small KL. `vram` is limited because ranks 11-20 are
rarely VRAM-resident. Not tried yet: a combined mode (VRAM substitute first,
else a RAM substitute for a pick that would hit NVMe).

## Correctness evidence

- Unit tests (`tests/test_qwen4exp.cpp`): exact E2M1/E4M3 decode on both GEMM
  paths; CSF expansion against a host decode of real expert bytes; QSA indexer
  selection against a host transcription of the reference across chunk and
  decode boundaries; chat template; Qwen pretokenizer and reference token ids;
  end-to-end next token and batched-vs-stepwise agreement.
- Perplexity on a 140-token encyclopedic passage: 1.74 (top-1 86%); the same
  run with the n-gram PLE contribution removed: 5.14 (54%).
- A needle placed at the start of a 4,034-token prompt is retrieved through the
  sparse attention path.

## Not implemented

Vision tower, MTP speculative head, tool-call parsing. By default the router is
exact top-10 of 512 with renormalized softmax weights, as declared; the only
approximation is the opt-in expert substitution above.
