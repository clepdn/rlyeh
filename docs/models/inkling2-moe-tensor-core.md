# Tensor-core expert GEMM for Inkling 2 grouped prefill

Status: **implemented behind `STRATA_INKLING2_TC_EXPERTS`, default off.** The
grouped kernel's `tc_gate_up`/`tc_down` in
kernels/cuda/detail/inkling2_moe_tc.inc.cuh pass both the well-formed and the
synthetic skewed schedule of tests/test_inkling2_moe_grouped.cpp at the FP16
envelope (rel-L2 3e-4..8e-4), and the real checkpoint's logits stay inside the
published golden caps, and the 3k long-context gate passes with the flag on. The
flag stays off by default because whether it pays depends on where the expert
records live: 5-6x faster than the CUDA-core path when they are in VRAM, 0.6-0.8x
when they are streamed from mapped host RAM (both measured below). Routing, group
bookkeeping and the combine order are untouched; only the arithmetic inside one
expert's two products differs.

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
| 2048 (256 tok) | VRAM | 15.9 ms | 3.1 ms | 5.2x |
| 2048 (256 tok) | VRAM, NVFP4 | 19.2 ms | 3.0 ms | 6.3x |
| 2048 (256 tok) | mapped | 15.5 ms | 24.8 ms | 0.62x |
| 8192 (1024 tok) | mapped | 60.9 ms | 75.9 ms | 0.80x |

The two staging revisions are visible here: reading the source per value cost
253 ms at 2048 routes (0.06x), staging one K tile at a time 55 ms (0.28x), and
staging a 256-value block's header once and its 32-byte `qs` window once per two
tiles 24.8 ms (0.62x). The last column is what is left of the streaming deficit
once the reads are coalesced and not repeated: at 1024 tokens each expert's
matrix is read `ceil(574/128) = 5` times, but the bytes mostly hit L2, so the
loss is 1.25x rather than 5x.

Real checkpoint, 128-token prefill in 64-token chunks (48 visits, `chunk=64`),
same sequence with the flag off and on:

| | CUDA-core | tensor cores |
| --- | --- | --- |
| `projection_ms` | 810 ms | 1343 ms |
| logits vs CUDA-core | — | rel-L2 6.7e-3, max abs 0.23, same argmax |
| non-finite logits | 0 | 0 |

Before the fix the same run produced all 200058 logits non-finite and 2293 ms of
projection time; the flag's answer was `!!!!`. The 3k long-context gate
(`strata-inkling2-long-context gpu-3k` with the flag on) passes: prefill max
|delta| 0.807, logits rel-L2 0.0077, decode max |delta| 3.01, worst residual
rel-L2 0.134 against a 0.15 cap, top-1 17/17, 0 failures; chunk invariance
(chunk 127 vs 1024) stays at 0.070.

End to end, a 9,015-token prefill (`strata-chat`, page 1024, 48 visits, 423 VRAM
slots of 6144 and 13.8 GiB of pinned host experts) runs at **209.4 tok/s with the
flag off and 46.1 tok/s with it on**. That is the same speed as the first,
broken kernel (47.6 tok/s) - the fix restored the arithmetic without changing how
the weights are moved. Dividing the expert bytes by the visit time, the CUDA-core
kernel sustains ~12.9 GB/s from pinned RAM (close to this box's PCIe 3.0 x16
limit) and this one ~2.9 GB/s: it stages 80-byte row segments once per K tile,
where the CUDA-core kernel copies whole 1584-byte rows coalesced into shared and
reuses them across every route of the group.

The real checkpoint is the mapped case: 128 experts x 48 layers x ~10 MB of
records is far more than the card holds, and the runtime's cache covers ~800 of
6144 slots. So the grouped expert step is bandwidth-bound, and the tensor-core
kernel still reads the same bytes a little less efficiently than the CUDA-core
kernel, which is why the flag stays off by default: it is 5-6x faster only once
the working set is resident.

## Per-group dispatch by residency (tried, rejected)

Dispatching per group - resident experts to the mma kernels, the rest to the
CUDA-core kernels, in one call behind the same flag - is the obvious next step.
It was implemented, measured and reverted. The flags themselves were correct; the
dispatch lost because of how it launched, and the misreading that came before
this entry is worth recording.

**What the residency audit says.** On `inkling2/integration`, with the model
loaded and the preload on, the first forward of a 1k prompt shows:

    [audit forward] table_resident=614 bookkeeping=614 both=614
                    table_only=0 book_only=0 slots=614 dirty=0 copying=0
    per layer: 0,0,0,0,0,0,128,128,128,128,51,0 / 0,0,0,0,0,0,0,0,51,0,0,0

so the expert table already serves every preloaded record (614 = the slot count)
out of the arena, and the residency bookkeeping agrees with the table record for
record. The preload fills whole layers in order of passes per token, which puts
the looped layers first: layers 0-5 are cold, and an audit that samples them
reads "always zero" - which is what an earlier version of this note wrongly
called a stale publish path. During a copy wave the same audit shows
`table_resident=518 bookkeeping=518 copying=1`, i.e. the 96 victims fall back to
their mapped copies exactly as designed.

What the arena actually serves, measured on the same base with `RuntimeProfile`
(`expert_vram_uses / expert_uses`):

| | 1k prompt | 10.2k prompt |
| --- | --- | --- |
| prefill route hit rate | 28.8% | 72.5% |
| prefill | 188 tok/s | 186 tok/s |
| decode route hit rate | 64.5% | 75.1% |
| decode | 29.3 tok/s | 35.9 tok/s |

So prefill is not leaving the arena idle - the traffic-weighted hit rate is 29%
for a single 1k page and 72% once the cache has seen a few pages - but it is also
not high enough for a mixed dispatch to pay, because the non-resident three
quarters of a 1k page still stream over PCIe.

**Why the dispatch lost.** With the flags right, the launch still cost 38% of
prefill (209.8 tok/s with the flag off against 151.8 with it on, 9,015 tokens):
the launcher sized its route-dimension grid from the caller's loose `max_count`
(= tokens), so a 4,096-token page launched 18 x 32 x 128 and 36 x 32 x 128 -
221k launch-and-exit CTAs per visit, ~1.7 s per forward, most of them for groups
that had no routes in that tile. Sizing the grid from the groups instead (one CTA
per group and column tile, walking the group's route tiles internally) is the
first thing a retry needs; the second is a hit rate above the ~50% where a 5x
arithmetic win on part of the page outruns the streaming penalty on the rest.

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

The kernel is 5-6x the CUDA-core path when an expert's records are in VRAM, and
the whole question for this box is residency: 128 experts x 48 layers x ~10 MB
does not fit in 8 GB, and the runtime's expert cache holds a fixed number of
slots. Measured at the other end, with every record in mapped pinned RAM: 0.62x
at 2048 routes and 0.80x at 8192 (24.8 ms and 75.9 ms against 15.5 and 60.9). The
real checkpoint sits at 1.66x the CUDA-core path's projection time for a 64-token
chunk. Two reasons, in order of size:

- The CUDA-core kernel is the better streaming kernel. One CTA owns four stored
  rows and the group's whole route list, so each byte of an expert is read once
  and with a fully coalesced row copy; this kernel re-reads a group's weight tile
  once per route tile (`ceil(R/128)`) and copies it K tile by K tile, so its
  transactions are 80-byte row segments rather than 1584-byte rows.
- At 64-token chunks that re-read factor is 1, so the remaining 1.66x is the
  decode's instruction cost and the four-CTA-wide shared-memory staging, not
  traffic.

Turning the flag on therefore makes sense when the expert cache covers the
working set — a bigger card, a smaller model, or a shorter residency window —
where the arithmetic advantage is what remains. What would change the streaming
column: one CTA per (group, column tile) that keeps its weight tile in shared
while it walks the group's route tiles, spilling each route tile's accumulators
to the workspace between passes. Not attempted here.
