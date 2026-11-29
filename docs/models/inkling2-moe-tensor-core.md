# Tensor-core expert GEMM for Inkling 2 grouped prefill

Status: **implemented behind `STRATA_INKLING2_TC_EXPERTS`, default off** (the
grouped kernel's `tc_gate_up`/`tc_down` in
kernels/cuda/detail/inkling2_moe_tc.inc.cuh). Validated on the grouped test's
random schedule: 256 NVFP4 VRAM gives rel-L2 4.0e-4 (SiTU) and 4.5e-4 (down)
against the CUDA-core reference, i.e. the FP16-operand error, with routing and
the combine order untouched. **Open:** the test's synthetic *skewed* schedule
(null expert `down` matrices, negative ids, empty groups — shapes the runtime
never produces) still writes a non-finite value in SiTU, so the flag stays off
until that is chased; the CUDA-core path is bit-exact as before either way. Measured motivation in
[prefill spans](inkling2-prefill-span.md#measured-on-sm75-rtx-2080-super): after a
visit-major page removed the expert upload as a bottleneck, prefill is 94%
compute, and 63% of that compute is the MoE expert matmul — 6.11 GFLOP/token of
9.65 — which the grouped kernel (`inkling2_moe_grouped.cu`) runs on CUDA cores at
an implied 2.09 TFLOPS of the card's 11.15 FP32 (0.71 ms/token upload + 4.61
compute at 209 tok/s on an RTX 2080 SUPER).

Target: the same grouped-route bookkeeping, the same selection, the same
combine order, with the expert gate/up and down products on `mma.sync`
m16n8k8 (FP16 operands, FP32 accumulate) as an opt-out option, keeping the
CUDA-core path for pre-SM75 and as the reference.

## The two GEMMs, per routed expert group

For one expert, with `R` = the routes of that expert in the page, `H` = 2304
(kMoeHidden) and `I` = 1152 (kMoeIntermediate):

- gate/up: `[R, H] x [H, 2I] -> [R, 2I]`, then SiTU, then scaled to `situ`.
- down: `[R, I] x [I, H] -> [R, H]`, scaled into `down`.

Workspace shapes are unchanged (`situ[routes, I]`, `down[routes, H]`), so
`moe_combine` and its per-token rank order stay exactly as they are.

## Weight dequantization to FP16 tiles

Both formats decode to the same FP16 tile; only the decoder differs (both
already exist as device helpers in the CUDA-core kernel):

| Format | Blocks | Per-tile work |
| --- | --- | --- |
| NVFP4 (blocks 0..19) | 64 values in 36 B | `nv_load`/`nv_weights` + the 16-entry LUT, per-value `scale` |
| Q5_K gate/up | 256 values in 176 B | `q5_scale_min` + `q5_weight` per value |
| Q8_0 down | 32 values in 34 B | `scale_f32(blk.d) * qs` |

Plan: a CTA stages one expert's `[kTile, nTile]` weight tile into shared memory
as `__half` (16-byte aligned), dequantizing with the *existing* per-value
decoders so the only change is the dtype. `kTile` = 64 (two mma K steps of 8,
enough to hide the dequant), `nTile` = 64 output columns (8 mma N steps).
Weight bytes per CTA-stage: 64x64 halves = 8 KiB, plus the source bytes it reads.

## Warp tiling

`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`: A is 16x8 (row), B is 8x8
(col). One warp owns a 16-route x 16-column output tile per iteration (two mma
N steps), so a 128-thread CTA with 4 warps covers 16 routes x 64 columns, and a
group of `R` routes needs `ceil(R/16)` route tiles — the same structure as S10's
prefill attention (`inkling2_attn_prefill_mma.inc.cuh`), whose warp/quad lane
mapping can be reused verbatim (A: 4 values per lane, B: 2 values per lane,
C: 4 accumulators per lane).

Route count per group is the load-balance problem: `moe_build_groups` gives each
expert its routes in ascending order, and a page's groups are very uneven. Plan:
one CTA per (group, route-tile, column-tile) in a 2-D grid, with the padded tail
routes reading route 0's activation (the CUDA-core kernel already pads this way
and only stores live slots).

## Accuracy

FP16 operands with FP32 accumulate lose the low bits of both the activations and
the dequantized weights. S10 solved the same problem for attention with a
split-FP16 trick (hi + residual, two mma per product, ~22 significant bits) and
its goldens pass inside their published caps. Two options here, in order:

1. **Plain FP16 operands** (one mma per K step). Cheapest; expected logit drift
   comparable to the Q8_0 activation rounding llama.cpp itself does for these
   weights. Must be checked against the golden caps, not assumed.
2. **Split activations only** (weights dequantize exactly to FP16 for Q8_0 and
   Q5_K within 5 bits; NVFP4 values are exact in FP16 after `* scale`): split
   the FP32 activation into hi + residual halves and do two mma per step, as
   S10 does. Cost: 2x the mma work, still far ahead of CUDA cores.

Start with (1) and only fall back to (2) if the golden caps move.

## Open defect: a non-finite SiTU value on the synthetic skewed schedule

State at the end of the first session with this kernel: **not root-caused**, the
flag stays off. What is known, so the next session does not repeat it:

- It appears only in tests/test_inkling2_moe_grouped.cpp's *skewed* fixture at
  256 tokens (one non-finite SiTU value at route 14, col 32; the summary says
  "produced a non-finite value"). The well-formed random fixture at 256 tokens
  passes with rel-L2 4.0e-4 (SiTU) and 4.5e-4 (down) for NVFP4 in VRAM, i.e. the
  mma lane map, the fragment layout and the dequantize-to-FP16 staging are
  right.
- Overflow was ruled out by arithmetic: the fixture's NVFP4 scale bytes are
  `% 65` (scale <= 2*1.875, values <= 12), Q5_K `d`/`dmin` bias to 2^-10/2^-8,
  Q8_0 `d` to 2^-8, and inputs are |x| <= 1.7, so every staged FP16 value is
  small and every dot is O(100). `portable::situ` is finite for finite *and*
  infinite inputs (it only propagates a NaN), so a NaN means a NaN operand
  reached the kernel: the suspicion is a route index or an activation read,
  not the arithmetic.
- Compute-sanitizer is **not** in the CUDA 12.9 toolkit slice this box uses
  (`.../cuda-toolkit/bin` has nvcc/nvlink/ptxas only, and no nixpkgs attribute
  tried provides `compute-sanitizer`), so the next session should either get a
  toolkit with it and run
  `compute-sanitizer --tool memcheck --kernel-name regex:tc_ <strata-tests>`,
  or bisect the fixture: run the skewed shape with one group, then 48, then
  256 vs 1024 tokens, which separates the padding path (count not a multiple of
  64) from the multi-route-tile path (count > 64, so grid.y > 1).
- The diagnostic hook is in place: when a tensor-core comparison finds a
  non-finite value it prints the route, token, rank, expert, the fixture bound
  and the owning group's begin/count, and it names which side was non-finite.

## Gates

1. `tests/test_inkling2_moe_grouped.cpp`: the existing bit-exact comparison
   against the per-route projection becomes an envelope for the tensor-core path
   (the way S10's chunk-invariance test did) and stays bit-exact for the
   CUDA-core path. Routing, group counts, `route_list` and the combine order
   must stay identical, which the same test checks structurally.
2. The runtime goldens (one-token, short-fact, code-prefix) inside their
   published caps, and the S11 long-context gate inside its tolerances.
3. The span bit-identity test stays exact for the CUDA-core path; with the flag
   on it becomes an envelope comparison against the chunked path (same page,
   same routes, different arithmetic).
4. Pre-SM75 (`STRATA_CUDA_ALLOW_PRE_SM75`) keeps compiling and running: the mma
   kernel is guarded by `__CUDA_ARCH__ >= 750` and the dispatcher picks the
   CUDA-core kernel when the device has no tensor cores, exactly like the S10
   attention split.

## Flag and expected gain

`STRATA_INKLING2_TC_EXPERTS` (default on once validated, off while unproven) plus
`RuntimeOptions::tensor_core_experts`, so `0` gives the CUDA-core reference and
the A/B is one environment variable.

If the expert GEMM reaches 4-6 TFLOPS of the 2.09 it gets today, the compute term
falls from 4.61 to ~2.3-3.3 ms/token, i.e. prefill from 209 to ~300-380 tok/s on
this card — 1.4-1.8x on top of the span's 1.11x, and the flag makes it
measurable without touching the rest of the runtime. Measure at 1k/10k/32k
prompts with `--profile`, comparing `projection_ms` (should fall by ~2x) against
`attention_ms` and `total_ms`.
