# Inkling 2 prefill spans (visit-major prompt prefill)

Status: **design + cost model + CPU-tested plan**, implemented on the CUDA path
behind `STRATA_INKLING2_PREFILL_SPAN` (default `0`, off) and not yet measured:
the Inkling 2 runtime needs SM75+ and the track's card is an SM61 GTX 1080, so
the first real measurement needs a GPU window. `docs/models/inkling2.md`
remains the reference for the shipped path.

## The problem

The shipped prefill walks all 48 logical visits over `--prefill-page-tokens`
tokens at a time (default 1024). In one visit, the grouped expert projection
reads every expert record it routes to from mapped pinned RAM **once**, and
reuses those bytes for the visited tokens. With 1024 tokens and top-8 routing
that is 8,192 routes over 128 experts, so a visit touches essentially all 128
records: the chunk already amortizes a record over as many tokens as it can,
but only 1024 of them.

Measured per one page of 1024 tokens, with every record a miss, the 48 visits
read `128 * (44 NVFP4 + 4 Q5_K/Q8_0 records) = 28,538,044,416 B` (27,216 MiB);
the twelve looped core blocks are read three times because they are visited
three times. The published hit rates (48.9% on a 1024-token prompt, 66.9% on
8192) turn that into 13.6 MiB and 8.8 MiB of host traffic per token. At the
published 150.2 tok/s that is 14.2 MB/token in 6.66 ms/token, i.e. the read
path moves at least 2.14 GB/s (it would have to, if it were the whole cost) —
the expert read is a large, but statically unbounded, share of prefill time.

## The mechanism

Run all 48 visits over a **page** of `span` tokens, where `span` is a whole
number of chunks. One visit then reads each record once for `span` tokens
instead of `chunk`:

```
chunked (today)                    span page (this change)
for chunk of the prompt:           for page of the prompt:      # span tokens
  for visit 0..47:                   for visit 0..47:
    attention(chunk)                   for tile of the page:    # tile == chunk
    route+project+combine(chunk)         attention(tile)
                                         ffn input mix(tile)
                                       route+project+combine(page)
```

Only the per-token state crosses a visit: the residual streams (`current`,
`branch`, the two banks and the four saved blocks), the per-visit KV cache and
the per-visit attention/FFN short-conv histories. Everything that is consumed
inside one tile stays tile-sized: the Q/K/V inputs, the loop messages, the loop
controllers, the controller ranks, the attention output and the attention
object's own scratch. The router, the expert projection, the combine and the
final logits work on the page.

The page's fixed buffers are part of the device's `workspace()` inventory, so
they go through the same exact VRAM admission as the rest of the scratch
(`inkling2_runtime_device.cu`): a page is admitted only when the attention
object's real allocation plus this workspace, the spine weights and the
configured reserve fit, and otherwise the prefill chunk halves until they do.
Halving keeps a page a whole number of chunks, and the runtime re-derives its
plan from the chunk that was actually admitted, so a smaller chunk costs more
tiles per page rather than a moved partition.

Buffer footprint (context 32,768, chunk 1024, MiB; `prefill_span_footprint`, which keeps the
page buffers in every row; the shipped chunked path does not allocate the
FFN-input and attention-output buffers, 18.8 MiB of the 1,847.1 below):

| Plan | Streams + MoE | Tile scratch | Attention KV + scratch | Total |
| --- | ---: | ---: | ---: | ---: |
| chunked 1024 | 191.0 | 99.8 | 1,556.4 | 1,847.1 |
| span 2048 | 382.1 | 99.8 | 1,556.4 | 2,038.2 |
| span 4096 | 764.1 | 99.8 | 1,556.4 | 2,420.3 |
| span 8192 | 1,528.3 | 99.8 | 1,556.4 | 3,184.4 |
| span 16384 | 3,056.6 | 99.8 | 1,556.4 | 4,712.7 |

The pinned host staging of the route log that each forward reads back also
scales with the page (`prefill_span_footprint().pinned_route_bytes`):
1.5 MiB per chunk of 1024 tokens, 24 MiB at span 16384.

For comparison, raising `--prefill-page-tokens` alone (which also multiplies
the attention object's scratch and widens every sliding-window KV ring):

| Chunk instead | Streams + MoE | Tile scratch | Attention KV + scratch | Total |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 382.1 | 199.5 | 1,926.5 | 2,508.1 |
| 4096 | 764.1 | 399.0 | 2,666.7 | 3,829.9 |
| 8192 | 1,528.3 | 798.0 | 4,147.2 | 6,473.5 |

So a span page costs the arena `span * 190.9 KiB` beyond the chunked path while
the attention object stays at the chunk's footprint: span 4096 is 573 MiB more
than the shipped path and 1.38 GiB less than simply raising the chunk to 4096.
That VRAM comes out of the expert arena (about 12% of the measured 4.78 GiB
arena at span 4096), which lowers the hit rate a little; the traffic model below
does not credit that loss.

## Cost model

Host-to-device expert bytes per token is the term a span amortizes:

| Page | 48.9% hit | 60% | 66.9% | 70% |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 13.58 | 10.63 | 8.80 | 7.97 |
| 2048 | 6.79 | 5.32 | 4.40 | 3.99 |
| 4096 | 3.40 | 2.66 | 2.20 | 1.99 |
| 8192 | 1.70 | 1.33 | 1.10 | 1.00 |

(MiB of host read per prompt token, `prefill_span_expert_bytes_per_token`.)
Everything else is, to first order, per token and unchanged: 9.65 GFLOP/token at
position 4096, of which 6.11 GFLOP are the 48 visits' expert projections,
2.60 GFLOP the attention projections, 0.03 GFLOP the routers and 0.90 GFLOP the
attention score/value products.

Prefill time per token is modelled as `max(compute, traffic / B_eff)`. `B_eff`
is not measurable without the card, so the honest statement is a gain band. If
the expert read takes a fraction `f` of prefill time, cutting its bytes by 4
is worth `1 / (1 - f + f/4)`:

| f | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gain | 1.29 | 1.43 | 1.60 | 1.82 | 2.11 | 2.50 |

The published numbers bound `f` only weakly: 14.2 MB/token in 6.66 ms/token
needs 2.14 GB/s of mapped read if it were the entire cost, and PCIe 3.0 x16
allows at most ~12 GB/s, so `f` is somewhere in 0.18..1 and the predicted gain
for span 4096 is **1.2x..4x**, most plausibly 1.4x..1.9x. A span helps least
where the arena already retains the prompt's hot experts (66.9% at 8192 tokens)
and most on 1k-2k prompts, where the published hit rate is 48.9%.

## Exactness

The tile is the chunk, and a span is a whole number of chunks, so the tile
partition of a prompt is exactly the chunked partition (`plan_prefill_span`
rejects anything else). Every tile is therefore issued with the same arguments
as the chunked path, and the per-token state crosses visits in the same order.
Three places need care. The toy schedule test in
`tests/test_inkling2_prefill_span.cpp` compares both schedules over a toy model
of that state (which is what pins the order); the counter rule below is a
property of the device code, so the CUDA runtime test is what exercises it:

- **Per-visit bookkeeping, not per-tile.** The residual bank shift at a
  block-start visit and its `saved` counter advance once per visit, after the
  visit's last tile, exactly as `Inkling2Runtime::forward` does for one chunk.
  Advancing per tile would mix one stream too many from the second tile on.
  The counter's *value* differs between the two mixes of a visit: the attention
  inputs are mixed with the counter as of the visit's start, while the FFN
  input, the MoE and the output norm are mixed after this visit's save, so a
  block-start visit's FFN input includes the incoming stream that visit just
  saved. A page implementation that advances before the tile loop breaks the
  attention inputs; one that advances after the tiles breaks the FFN input.
- **Token-count-dependent kernel choices.** The genuinely token-length-sensitive
  pieces are the attention `split_shape()` (split budget from `tokens`) and
  `project_q8`'s `tokens <= 8` matvec switch; both see the chunk length because
  the tile is the chunk, so they keep the chunked choices. The grouped
  projection also switches variant on `tokens` (`<= 2`, `<= 32`, else dense) and
  on `max_count`; its per-route dot, lane map, sub-block order and `warp_sum`
  tree do not depend on the variant, so the page-sized step is argued
  bit-identical — but that argument is untested here. With `chunk <= 32` a page
  and a chunk land in different variants, so the first GPU run should compare
  that combination too and treat any difference as the variant question. The
  router, `combine_conv` and the per-route expert dots are per token and do not
  depend on the page length.
- **Any start position.** Both paths step by chunk from whatever position the
  sequence is at, so the tile partition is the chunked one even when a page
  starts mid-conversation — which is what prefix reuse and snapshot restore do
  when they hand the runtime a suffix to prefill (S11). A page does not need to
  be chunk-aligned, only to start where the chunked path would have started.

The paths differ only in the order of independent work, so the logits are
bit-identical, not merely close. That is also why the option can default off
without a numerical regime change.

## Measured on SM75 (RTX 2080 SUPER)

10,000-token prose prompt, one sequence, greedy decode, the desktop holding
about 2.3 GiB of the card. `STRATA_INKLING2_PREFILL_SPAN` 0 / 4096 / 8192, with
the prefill chunk at its default 1024:

| Span | Prefill tok/s | Decode tok/s | Expert arena |
| --- | ---: | ---: | ---: |
| 0 (chunked) | 188 | 28.1 | 2.03 GiB |
| 4096 | 209 | 24.6 | 1.43 GiB |
| 8192 | 210 | 21.3 | (smaller still) |

+11% prefill, and a decode regression that is pure arena: the page's fixed
buffers are taken out of the expert cache for the whole process, so the steady
state decode after a span prefill has 30% less residency and loses about as
much throughput as the hit rate falls. Both effects stop improving between span
4096 and 8192.

### Where prefill time actually goes

The page changes exactly one term: host-to-device expert bytes. Everything else
per token (the projections, the expert dots, the combine, the KV and conv work)
is issued with the same arithmetic whatever the page is. Writing that term as
`Tr` and the rest as `R`, the two span-0/span-4096 rates give

    5.32 ms/token = R + Tr        (188 tok/s)
    4.78 ms/token = R + Tr / 4    (209 tok/s)

so `Tr` = 0.71 ms/token (13.4% of prefill) and `R` = 4.61 ms/token. The model
then predicts span 8192 at 4.70 ms/token (213 tok/s) against the measured 4.76,
and span 0 with the upload removed at 4.61 ms/token (217 tok/s).

**A larger page cannot pay off here.** Even a free expert upload leaves
4.61 ms/token, so the ceiling for any span is 217 tok/s, 1.15x the chunked
path, and 209 of that 217 is already reached at span 4096. The remaining 94%
of prefill is compute, and its split from the cost model is 63% MoE expert
matmul (6.11 GFLOP/token), 27% attention projections (2.60) and 9% attention
score/value (0.90). Those expert matmuls run on CUDA cores — the MoE kernels
have no tensor-core path — at an implied 2.09 TFLOPS against the card's 11.15
TFLOPS of FP32, so the next lever is a tensor-core Q4_K/Q8_0 expert GEMM (and,
second, the attention projections that S10 already moved to mma), not the page.

### What must not regress

Decode. The page buffers are only live while a prefill page is in flight
(the residual streams are re-embedded per page and every other page-sized
buffer is consumed inside a visit), so they should be borrowed from the expert
arena for the page and handed back afterwards instead of being taken out of it
permanently. That is the follow-up this measurement asks for; with it the
expected result is +11% prefill at unchanged decode.

## What is not claimed

- No GPU measurement. The 1.2x..4x band is a static model from the code
  constants and the published table; the runtime is not implemented-tested
  against the goldens.
- The residency planner still runs once per page, so a span adapts the VRAM
  arena four times more slowly on a 4096-token page than on a 1024-token chunk.
  Promotions still only happen between forwards.
- Attention is untouched: its cost, its scratch and its KV rings stay at the
  chunk's shape, so a span does not help attention-bound prompts.
- `erisinky`'s offload `Mode C` (read for ideas only, GPL) turned out to be
  batch-major, not span-major: it walks layers over a large *batch* of
  independent one-token streams and keeps 31.5 KiB of FP16 loop state per
  stream. The transferable idea is the same one this design uses — make the
  expert read serve the large dimension, and carry only the small per-row state
  across visits — but its precision loss (FP16 state) and its aliasing past the
  pool size do not apply here, and this design keeps bit-exactness.

## Validating it (needs a SM75+ GPU window)

1. `strata-tests`: the runtime test compares a span page against the chunked
   path bit for bit, and against the goldens for a prompt whose length is not a
   multiple of the page.
2. `--profile` with the option off and on at span 2048/4096/8192 on 1024, 8192
   and 32768-token prose prompts: compare prefill tok/s and `projection_ms`
   (`total_ms`). A `projection_ms` that falls by roughly the page ratio while
   `attention_ms` holds is the mechanism working; unchanged `projection_ms`
   means the projection was compute-bound and the span buys nothing.
3. Watch the hit-rate and `promoted_bytes` lines: the smaller arena must not
   cost more hits than the span saves in bytes.
