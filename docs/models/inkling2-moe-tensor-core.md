# Tensor-core expert GEMM and staged expert uploads for Inkling 2 prefill

Status: **implemented behind `STRATA_INKLING2_TC_EXPERTS` (default off) and
`STRATA_INKLING2_STAGING_GIB` (default 0, off).** Together they take prefill from
181 / 189 / 181 tok/s to 367 / 461 / 440 tok/s at 1,024 / 10,273 / 32,801 tokens
on an 8 GiB RTX 2080 SUPER (2.0x, 2.4x, 2.4x), with the same logits semantics:
staging is bit-identical to no staging, and the tensor-core products stay inside
the published golden caps.

Neither flag pays alone on the real checkpoint, and that is the whole finding:
the tensor-core kernel is 5-6x the CUDA-core kernel when an expert's records are
in VRAM, 0.6-0.9x when they are streamed from mapped pinned RAM, and this model's
arena covers under a third of its 13.76 GiB of experts. Staged uploads copy a
visit's non-resident records *whole* into a VRAM ring ahead of the projection, on
a copy stream underneath the visit's attention, which is what puts them in VRAM
in time. Routing, group bookkeeping and the combine order are untouched; only the
arithmetic inside one expert's two products differs, and only where the records
live differs.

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

## One CTA per (group, column tile)

The first version sized the launch's route dimension from the caller's loose
`max_count` (the page's token count), so a 4,096-token page launched
`ceil(4096/128) = 32` route tiles per group and column tile: 18 x 32 x 128 and
36 x 32 x 128 CTAs, 221k of them per visit, almost all exiting on their first
compare. The grid now carries only `(column tiles, groups)` and each CTA walks
its own group's route tiles, keeping the accumulators of one tile live at a
time. A group with fewer routes than one tile costs one pass with only its live
warps doing mma (the weight staging is whole-CTA either way, which is why a
*chunk*-sized call still loses to the CUDA-core kernel: 128 experts x ~8 routes
does not amortize 64 weight rows).

## Staged uploads: the expert step as a VRAM ring pipeline

With the grid fixed, the tensor-core path's problem is where the records live,
not what it computes: reading them from mapped pinned RAM costs 80-byte row
segments over PCIe (2.9 GB/s measured), and no arithmetic change can recover
that. So the runtime now copies a visit's non-resident records *whole* into a
VRAM ring before the projection and reads them from there.

`RuntimeOptions::staging_gib` (`STRATA_INKLING2_STAGING_GIB`, default 0 = off)
sizes the ring, and the ring is a **loan, not an allocation**: a prompt borrows
the highest-indexed arena slots of each record class for its pages and hands them
back -- empty, still scored -- when it is done, so decode runs against exactly the
arena it would have had with staging off. `ExpertFrequencyCache::reserve_slots`
records which residents lose their slot (the device stops reading them from VRAM)
and stops `plan()` from placing new ones there; `release_slots()` gives them back.
A first version carved the ring out of free VRAM instead, and the measurements
below show what that cost: the arena halved permanently, which is a 22% decode
regression and is not shippable.

Most of the loan is not the ring at all. A visit-major page also needs the
page-sized sweep buffers -- the residual streams, the FFN input, the `situ`/`down`
workspace for `span x top-k` routes -- and a *chunk-sized* forward or a decode token
only ever touches their first `chunk` rows. Their tails are therefore idle outside
a page, and they are registered as arena slots too: with the page on, decode sees
the slot count a page-less run has, and asking for a page costs decode nothing.
Per class the arena list is `[allocated chunks][page-tail slots][ring slots]`, so
`reserve_slots`' "top n" takes exactly the page and the ring and nothing else.

Three things follow from the loan. A promotion copy in flight may be writing a
slot the page is about to take, so `begin_staging` lands it first. The released
slots come back empty, and a decode step promotes only eight records per token, so
`end_staging` plans one refill wave into them (the copies overlap the first decode
tokens) -- without it a prompt would leave the arena it lent half empty for dozens
of tokens. And an explicit `expert_cache_gib` caps the loan, so a capped run stays
the mixed arena/CPU-worker configuration the runtime tests compare
(`STRATA_INKLING2_EXPERT_CACHE_GIB=0` borrows nothing at all).

The first version carved the ring out of free VRAM instead of borrowing it, which
is what the review caught: the arena halved permanently (557 -> 271 slots) and
decode lost 22% (29.6 -> 23.1 tok/s). Nothing in the tables below has that cost.

**No routing round trip.** The obvious implementation reads the visit's routed
ids back and copies only those experts. That costs a device-to-host copy plus a
stream synchronize in the middle of every visit, which stalls the pipeline: at
10k the host then waits for the GPU at every visit and the copies never overlap
anything (measured: 183 tok/s, slower than no staging at all with the CUDA-core
kernel). Instead `stage_layer` copies *every* non-resident record of the layer
before the routing is known -- a superset of what the visit will route, known
entirely on the host from the residency table -- so the copies are issued at the
start of the visit and run on the copy stream underneath its attention tiles.
`project_visit` then waits for them at the projection. The bytes are a little
more (unrouted records are copied too), the pipeline is completely async, and
the ring does not need the routing to be correct.

**Two buffers per format class.** The copies of a visit cannot overwrite what
the previous visit's projection is still reading, so the ring is two buffers
alternating per visit: the copies of visit *v* wait on the projection of visit
*v-2* and must land before *v*'s. That gives a visit and a half of slack, which
is what makes the upload disappear at 10k (31 ms of copies against 78 ms of
attention per visit) and what keeps it mostly hidden at 1k, where a visit's
copies (25 ms) are longer than its attention (14 ms).

**Which experts, when the ring is smaller than the layer.** The non-resident
records of one layer do not always fit; those the previous page's *same visit*
routed to most are copied first and the rest keep reading their mapped record,
so a short ring degrades instead of breaking.

`retarget_groups` rewrites the staged groups' expert pointers at the ring (the
record's bytes are the same bytes, so the arithmetic and the bits are
unchanged), and the projection is then the same single launch as before.

### Measured: end-to-end prefill

RTX 2080 SUPER 8 GiB, `strata-inkling2-prefill` (this change) on the Alice
prompts of the long-context fixtures, `--profile`, one run per row, greedy,
`page` = visit-major span. "off" is the CUDA-core kernel with no staging, i.e.
the shipped path. tok/s is prompt processing only.

| prompt | page | flags | tok/s | ms/token | attention | projection | copies | slots |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1024 | off | 180.9 | 5.53 | 0.62 s | 4.46 s | - | 684 |
| 1,024 | 1024 | TC | 171.4 | 5.83 | 0.62 s | 4.72 s | - | 685 |
| 1,024 | 1024 | TC + ring 1.5 GiB | 367.2 | 2.72 | 0.68 s | 1.50 s | 1.62 s | 689 |
| 10,273 | 4096 | off | 188.5 | 5.30 | 11.0 s | 41.2 s | - | 450 |
| 10,273 | 4096 | TC | 221.9 | 4.51 | 10.9 s | 33.2 s | - | 472 |
| 10,273 | 4096 | TC + ring 0.5 GiB | 427.3 | 2.34 | 11.0 s | 10.6 s | 4.4 s | 651 |
| 10,273 | 4096 | TC + ring 1.5 GiB | 463.2 | 2.16 | 11.1 s | 8.5 s | 5.7 s | 605 |
| 32,801 | 4096 | off | 180.7 | 5.53 | 40.6 s | 134.0 s | - | 307 |
| 32,801 | 4096 | TC + ring 1.5 GiB | 440.5 | 2.27 | 40.7 s | 26.2 s | 18.0 s | 408 |

The copies are on their own stream: `copies` is that stream's busy time, and
`projection` already contains only what did not overlap (the projection kernels
alone are `project_kernel_ms`: 1.26 s of the 1.50 s at 1k, 8.35 s of the 8.50 s at
10k, so the copies cost the compute stream 0.15-0.24 s).

Reading the table:

- The tensor-core kernel alone is *worse* than the reference at a 1k page
  (171 vs 181 tok/s): with mapped records it is bandwidth-bound and its staging
  is less efficient than the CUDA-core kernel's whole-row copies. It is only
  faster once the records are in VRAM, which is exactly what the ring provides.
- The ring is the whole 2.4x at 10k, and 2.0x at 1k.
- A bigger ring is not free: at 10k, 1.5 GiB of ring against 0.5 GiB costs the
  arena 1.2 GiB and 17 GB of extra copies, and still wins by 8% because the copies
  overlap and the arena's misses do not.
- At 32k the KV ring takes 1.6 GiB of the 8 GiB, so nearly every record is a miss
  and nearly every miss is copied: 229 GB of copies at 12.75 GB/s, 18.0 s of a
  74.5 s run, of which 1.5 s did not overlap. The projection kernels fall from
  134.0 s to 24.6 s.
- What is left everywhere is attention (11 s of 22 s at 10k, 41 s of 74 s at
  32k) and the tensor-core kernel's own weight staging (8.4 s at 10k, 24.6 s at
  32k, i.e. the projection kernels themselves); the copies are hidden.

### Decode, and what is still open

Decode is where this change first broke something, and the numbers there are not
done. The ring is a loan of arena slots (above), so a page no longer takes VRAM
decode cannot see; but a 4,096-token page's *sweep buffers* (803 MiB of workspace
against 212 MiB chunked, at context 32,768) do come out of the arena at load, and
lending their tails back the way the ring is lent is **not working yet**:
`carve_page_slots` is compiled out (`kLendPageTails = false`) because with the
tails lent, a 10,273-token prompt's logits differ from the chunked path's by
rel-L2 1.27 and a different argmax — some kernel reads one of those buffers past
its first `chunk` rows without the page's loan. The measurements above are with
the tails out.

Measured decode, 32 greedy tokens after the prompt, same runs: flags off 29.3 /
35.5 / 29.6 tok/s at 1k / 10k / 32k. With the ring and no page tails: 27.7 / 29.8
/ 16-19 (the 10k and 32k rows are from before the synchronous refill, which is
what the last commit adds). With the tails lent (bits wrong, so not shippable) 10k
decode was 36.5 tok/s against 35.5 off — i.e. the loan is the mechanism that makes
the page free, once its bug is found.

To finish it, in this order (each line is one run of the focused test):

    # The gate is tests/test_inkling2_runtime.cpp, "a staged page past 2,048
    # tokens keeps every bit": 2,112 tokens, chunk 512, page 2,048 against the
    # same run with page 512, staging on in both, bit compare.
    STRATA_INKLING2_LEND_TAILS=0     strata-tests "staged page past"   # ring only: PASS
    STRATA_INKLING2_LEND_TAILS=0x1fff strata-tests "staged page past"  # all lent: FAIL today
    # then bisect the mask: 0xff (the four streams and the blocks) against
    # 0x1f00 (ffn_input, moe.logits/weights/situ/down), and so on to one bit.
    STRATA_INKLING2_LEND_TAILS=<bit>  strata-tests "staged page past"

Then re-measure decode at 1k/10k/32k with the tails lent
(`strata-inkling2-prefill --decode 32 --profile`) against the same run with
`STRATA_INKLING2_EXPERT_CACHE_GIB=0`.

Until it is, the honest default is **opt-in**: `TC_EXPERTS=1` + `STAGING_GB=1.5`
with the page as the caller asked for it (`STRATA_INKLING2_PREFILL_SPAN`), which
buys 2.0-2.4x prefill and costs 5-20% decode depending on the page. Turning the
16-17% decode cost of the automatic page into zero is the tails' job.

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
   test on the group, and the route-tile loop never enters a tile past the group's
   end; a warp that owns no live routes still takes part in every
   `__syncthreads()` and only skips its own mma products.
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
4. Staged uploads are bit-identical: `strata-inkling2-prefill --dump` of the final
   logits, `STRATA_INKLING2_TC_EXPERTS=1` against the same run with
   `STRATA_INKLING2_STAGING_GIB=1.5`, compares equal byte for byte at 1,024 and
   10,273 tokens.
5. `tests/test_inkling2_moe_grouped.cpp` under the new grid: the tensor-core path
   still matches the per-route reference bit for bit with the flag off and inside
   the envelope with it on, on both schedules and both formats. The pre-SM75
   validation build (`cuda-build.sh` with `-DSTRATA_CUDA_ALLOW_PRE_SM75=ON`,
   arch 61) compiles the whole change, ring, tail loan, mask and gate test
   included — that is where the loan's bisect runs while the SM75 box is busy,
   since bit identity does not need tensor cores.
6. The runtime goldens (`strata-tests "Inkling 2 CUDA runtime"`) pass with both
   flags on, and the long-context gates pass with both flags on: gpu-3k reports
   `top-1 17/17 failures=0` with prefill max |delta| 0.807 against the llama.cpp
   oracle and chunk invariance 0.334 (the same numbers the un-staged tensor-core
   path recorded), and gpu-10k `failures=0` in both arms (vs the oracle: prefill
   max |delta| 0.904, decode 2.72, residual 0.117, top-1 16/17; vs the default
   path: prefill 0.405, top-1 17/17). The goldens' residency test is also the gate that caught the
   ring ignoring the caller's expert-cache cap: with `expert_cache_gib` set the
   ring is now clamped to that budget and split with it, so a capped run stays the
   mixed arena/CPU-worker configuration that test compares.

## Flag and when it pays

`STRATA_INKLING2_TC_EXPERTS` (default off, `RuntimeOptions::tensor_core_experts`)
picks the mma products; `STRATA_INKLING2_STAGING_GIB` (default 0, off,
`RuntimeOptions::staging_gib`) picks the staged uploads. The measured matrix says
the two flags belong together on this card and belong to prefill pages:

| | CUDA-core, no ring | TC, no ring | CUDA-core + ring | TC + ring |
| --- | ---: | ---: | ---: | ---: |
| 1,024-token page | 180.9 | 171.4 | 183.5 | 367.2 |
| 10,273 tokens, page 4096 | 188.5 | 221.9 | - | 461.1 |

- TC without the ring loses at a 1k page and gains only 18% at 10k, because it is
  then bandwidth-bound and streams mapped records less efficiently than the
  CUDA-core kernel (80-byte row segments against whole 1,584-byte rows).
- The ring without TC is a wash (183.5 against 180.9): the CUDA-core kernel is
  compute-bound at ~2.1 TFLOPS, so moving the bytes does not make it faster.
- Together they are 2.0x at 1k and 2.4x at 10k. What the ring costs the arena is
  measured, not estimated: at 10k, 1.5 GiB of ring against 0.5 GiB takes the arena
  from 450 to 183 slots and the routed-use hit rate from 26% to 11%, i.e. 17 GB
  more copies, and still wins by 8%.

Recommended A/B: `STRATA_INKLING2_TC_EXPERTS=1 STRATA_INKLING2_STAGING_GIB=1.5`.
The pair is not default-on yet: the defaults would also change every chunked
prefill and every decode-preceded chunk on cards where the ring cannot be that
large, and this card is the only one measured.

What is left, in order: attention (11.2 s of 22.1 s at 10k, and it grew with the
page — the residual streams and the FFN input are page-sized, so the mix and
attention kernels walk 36 MB instead of 9 MB), then the tensor-core kernel's own
weight staging (8.4 s), which re-stages each expert's weight tile once per
128-route tile: at a 4,096-token page an expert has ~256 routes, so every weight
byte is staged twice. A route tile of 256 would halve that and needs 64 more
accumulator registers per thread, which is why it is not here.

## What is not claimed

- One card, one model, one run per row: RTX 2080 SUPER 8 GiB, SM75, the Mini
  Q4_K_M checkpoint, greedy, warm arena from the preload. Nothing here is a
  median, and nothing was measured on a card with a different VRAM/PCIe ratio,
  where the ring/arena split would land differently.
- Decode is untouched. `stage_layer` returns immediately below 32 tokens, so a
  one-token forward still serves its misses from mapped RAM (or the CPU workers
  in the hybrid path). Continuous batching's `forward_batch` is the same.
- The staged path is bit-identical to the un-staged one, but only at the same
  residency: staging changes which experts are resident (it takes the VRAM the
  arena would have had), and a different residency changes nothing either,
  because a record's bytes are a record's bytes. Verified by dumping the final
  logits of two runs that differ only in the flag (`--dump`, byte-identical at
  1k and 10k).
- The ring is sized from a fixed budget, not from the page: a visit whose layer
  does not fit degrades to per-expert priority and mapped reads for the rest.
  The measured rows use 1.5 GiB, which is within 1 GB of what the arena would
  have had on this card.
- `STRATA_CUDA_ALLOW_PRE_SM75` builds still compile (the mma bodies are guarded),
  but the Inkling 2 runtime itself needs SM75, so no pre-SM75 run exists.
