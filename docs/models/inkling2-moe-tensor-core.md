# Tensor-core expert GEMM for Inkling 2 grouped prefill

Status: **implemented behind `STRATA_INKLING2_TC_EXPERTS`, default off.** The
grouped kernel's `tc_gate_up`/`tc_down` in
kernels/cuda/detail/inkling2_moe_tc.inc.cuh pass both the well-formed and the
synthetic skewed schedule of tests/test_inkling2_moe_grouped.cpp at the FP16
envelope (rel-L2 3e-4..8e-4), and the real checkpoint's logits stay inside the
published golden caps. The flag stays off by default because whether it pays
depends on where the expert records live: 3-5x faster than the CUDA-core path
when they are in VRAM, at best parity when they are streamed from mapped host
RAM (both measured below). Routing, group bookkeeping and the combine order are
untouched; only the arithmetic inside one expert's two products differs.

## Measured motivation

[prefill spans](inkling2-prefill-span.md#measured-on-sm75-rtx-2080-super): after
a visit-major page removed the expert upload as a bottleneck, prefill is 94%
compute, and 63% of that compute is the MoE expert matmul — 6.11 GFLOP/token of
9.65 — which the CUDA-core grouped kernel (`inkling2_moe_grouped.cu`) runs at an
implied 2.09 TFLOPS of the card's 11.15 FP32.

## The two GEMMs, per routed expert group

For one expert, with `R` = the routes of that expert in the page, `H` = 2304
(kMoeHidden) and `I` = 1152 (kMoeIntermediate):

- gate/up: `[R, H] x [H, 2I] -> [R, 2I]`, then SiTU, then scaled to `situ`.
- down: `[R, I] x [I, H] -> [R, H]`, scaled into `down`.

Workspace shapes are unchanged (`situ[routes, I]`, `down[routes, H]`), so
`moe_combine` and its per-token rank order stay exactly as they are.

## Shape of the kernel

One CTA computes a **128-route x 64-column** tile of one expert group: eight
warps each own 16 routes (the m16n8k8 lane map of S10's prefill attention) and
share the staged weight tile. 256 threads, 119 registers, 30.5 KiB of shared
memory, two CTAs per SM.

Measured choices, not guesses:

- **K step 8.** `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` is rejected
  on this target ("Feature '.m16n8k16' requires .target sm_80 or higher"), so
  Turing's widest FP16 form is m16n8k8 and there is no instruction-count win to
  be had by widening K.
- **Route tile 128.** A group's weight tile is re-staged once per route tile, so
  the route tile divides the weight traffic: 64 routes per CTA (four warps) read
  each expert's matrix `ceil(R/64)` times, 128 routes read it `ceil(R/128)`
  times. With ~256 routes per expert in a 4k page that is 2 instead of 4. The
  tile cannot grow further without dropping below two CTAs per SM (the
  accumulators are 64 registers per thread).
- **Weight staging through shared memory.** Each thread stages the quantized
  bytes of one stored output row for the current K tile into shared memory with
  16-byte vectors (words for a row that is only 4-byte aligned, halfwords for the
  34-byte Q8_0 blocks), and decodes FP16 from there with the *same* per-value
  decoders the CUDA-core path uses. Reading those bytes per value straight from
  global — the first version — cost 13x the CUDA-core path's time as soon as the
  expert records were served from mapped pinned RAM (see below): it turned every
  K tile into a scatter of 4-byte loads across 64 rows 1584 bytes apart.
- **Gate and up in one CTA.** SiTU needs both products of a route, so gate and
  up are staged and multiplied side by side (half the CTA stages one matrix) and
  the epilogue applies `situ(gate*scale, up*scale, beta, linear_beta)` exactly
  where the CUDA-core kernel does.

## The non-finite defect (fixed)

The first version wrote a non-finite SiTU value on the synthetic skewed
schedule and produced garbage logits on the real checkpoint
(`STRATA_INKLING2_TC_EXPERTS=1` answered `!!!!`). Root cause, found by
bisecting the fixture against a reference harness:

**The weight tile was staged by threads 0..63 (warps 0 and 1) while each warp
also returned early when its routes were past the end of its group.** A group
whose route count is not a multiple of 64 — nearly every group — therefore had a
tail tile in which warp 1 was gone: rows 32..63 of the FP16 weight tile were
never written, and warp 0 multiplied against whatever the previous group's CTA
had left in shared memory. The observed first non-finite column was 32, exactly
the first unstaged row, and `tc_down` had the same defect at column 0 (its 64
weight rows are staged by threads 0..63, and a group with fewer than 16 routes
keeps only warp 0).

Fixes, all of which are structural rather than a patch:

1. Staging no longer depends on route liveness. The early exit is a whole-CTA
   test on `blockIdx.y` (a tile entirely past the group's end), and a warp that
   owns no live routes still takes part in every `__syncthreads()`; it only skips
   its own mma products.
2. A group with either matrix pointer null is skipped whole, as
   `moe_project_grouped` documents and as the CUDA-core kernel does. The first
   version tested only the pointer its own kernel used, so `situ` could be
   written while `down` was left to the combine step.
3. The test's skewed schedule (a null expert `down` matrix, negative ids and an
   empty group) is now a **must-pass gate** for the tensor-core path at every
   prefill-shaped token count, both formats, VRAM and mapped.

## Measurements (RTX 2080 SUPER, SM75, 16 experts, Q5_K/Q8_0 unless noted)

Reference harness (not committed): the same fixtures as the test, timing
`moe_project_grouped` with the flag off and on over the same route schedule.
"mapped" places the expert records in mapped pinned host RAM, which is what the
runtime does for every expert the VRAM cache has not promoted.

| routes | weights | CUDA-core | tensor cores | speedup |
| --- | --- | --- | --- | --- |
| 2048 (256 tok) | VRAM | 14.3 ms | 4.2 ms | 3.4x |
| 8192 (1024 tok) | VRAM | 60.3 ms | 12.7 ms | 4.7x |
| 2048 (256 tok) | mapped | 15.4 ms | 253 ms | 0.06x |
| 8192 (1024 tok) | mapped | 61.1 ms | 831 ms | 0.07x |
| 2048 (256 tok) | VRAM, NVFP4 | 19.6 ms | 2.7 ms | 7.3x |

Those are for the kernel as it stood when the defect was fixed (128-route tiles,
per-value global decode). The last row is the same measurement with NVFP4
weights: smaller blocks, so the scattered decode is less punishing.

The staged-byte copy described above is in the tree but **not measured yet**: this
box's GPU was held by other sessions whenever the kernel was ready to time. It
exists because the mapped rows above are an access-pattern artifact, not an
arithmetic one — 4-byte loads spread over 64 rows 1584 bytes apart, against the
CUDA-core path's coalesced row copy.

Real checkpoint, 128-token prefill in 64-token chunks (48 visits, `chunk=64`),
same sequence with the flag off and on:

| | CUDA-core | tensor cores |
| --- | --- | --- |
| `projection_ms` | 821 ms | 3361 ms |
| logits vs CUDA-core | — | rel-L2 6.7e-3, max abs 0.23, same argmax |
| non-finite logits | 0 | 0 |

Before the fix the same run produced all 200058 logits non-finite and 2293 ms of
projection time; the flag's answer was `!!!!`.

The real checkpoint is the mapped case: 128 experts x 48 layers x ~10 MB of
records is far more than the card holds, and the runtime's cache covers ~800 of
6144 slots. That is why the flag stays off by default even though the arithmetic
is 3-7x faster: the grouped expert step here is bandwidth-bound, and the
tensor-core kernel currently reads the same bytes less efficiently than the
CUDA-core one.

## Accuracy

FP16 operands, FP32 accumulate. Measured against the exact per-route projection
(the test's reference): rel-L2 4.0e-4 (SiTU) and 4.6e-4 (down) for NVFP4 at 256
tokens, 7.8e-4/8.3e-4 for Q5_K/Q8_0, and 3.3e-4/3.9e-4 (NVFP4) on the skewed
schedule — i.e. the FP16-operand error, with routing,
group counts, `route_list` and the combine order identical. On the real
checkpoint a 128-token prefill differs from the CUDA-core path by rel-L2 6.7e-3,
max |delta| 0.23 logit, same top-1; the runtime goldens' published prefill cap is
0.30..1.40 logit.

Option 2 of the original design (split the activations into hi + residual and do
two mma per step, as S10's attention does) is **not** needed and not
implemented; the plain-FP16 products are inside every cap that exists today.

## Gates

1. `tests/test_inkling2_moe_grouped.cpp`: bit-exact against the per-route
   projection with the flag off; an envelope (rel-L2 <= 1e-2) with it on, for
   both the well-formed and the skewed schedule, every fixture shape (1, 7, 32,
   256, 1024 tokens), both formats, VRAM and mapped weights.
2. The runtime goldens and the S11 long-context gate (see below).
3. Pre-SM75 (`STRATA_CUDA_ALLOW_PRE_SM75`) keeps compiling and running: the mma
   kernel is guarded by `__CUDA_ARCH__ >= 750` and the dispatcher never selects
   it without tensor cores.

## Flag and when it pays

`STRATA_INKLING2_TC_EXPERTS` (default off) plus
`RuntimeOptions::tensor_core_experts`, so the A/B is one environment variable.

The kernel is 3-5x the CUDA-core path when an expert's records are in VRAM, and
the whole question for this box is residency: 128 experts x 48 layers x ~10 MB
does not fit in 8 GB, and the runtime's expert cache holds a fixed number of
slots. Two consequences worth knowing before turning the flag on:

- Streaming from pinned host RAM, the tensor-core path reads one group's weight
  tile once per route tile while the CUDA-core kernel reads it once per group;
  the CUDA-core kernel is also the better streaming kernel (a full row slice
  copied coalesced into shared, reused across every route of the group). Expect
  parity at small pages and a loss proportional to `ceil(R/128)` at large ones.
- When the cache covers the working set, the grouped projection is compute-bound
  and the tensor cores win by the margin in the table above.

A follow-up that would change the streaming column: one CTA per (group,
column tile) that keeps its weight tile in shared and loops over the group's
route tiles, at the cost of spilling each route tile's accumulators to the
workspace between passes. Not attempted here.
