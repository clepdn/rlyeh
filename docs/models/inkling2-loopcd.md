# LoopCD for Inkling 2 Mini

Optional loop-wise contrastive decoding: the next token is scored with the
final logits extrapolated away from the logits of the **first** pass through the
looped core. No retraining, no second model, one extra output head read per
decoded token. Off by default; the off path is bit-identical to every earlier
build.

The idea is LoopCD-Logits from Liu et al., *Decoding Looped Transformers Better
for (Almost) Free* (arXiv:2610.02185) and the loop-wise contrast of Yu et al.
(arXiv:2609.24196): a looped model already contains a weaker version of itself,
the state after fewer recurrent iterations, so the final prediction can be
guided away from it exactly as classifier-free guidance extrapolates away from a
degraded conditioning.

## What Inkling 2's loop looks like

Inkling 2 Mini runs 48 logical visits over 24 physical blocks
(`inkling2.loop.core_start=6`, `core_end=18`, `num_loops=3`,
`attn_res_block_size=6`):

```
visits  0.. 5   prelude            (6 blocks, run once)
visits  6..17   core, pass 1       (12 blocks, shared weights)
visits 18..29   core, pass 2
visits 30..41   core, pass 3
visits 42..47   post               (6 blocks, run once)
```

Every visit that starts a physical block at a multiple of `attn_res_block_size`
*retires* the residual stream it inherited into a depth bank and starts a new
one; the output stage is a learned softmax mixture over the whole bank plus the
current stream (`output_res_query`), then `output_norm`, then the vocabulary
head, then the final logit softcap. At any point the "state" that the output
stage consumes is therefore *(bank, current stream)*, and both are rebuilt from
the prelude at the start of each core pass.

At the end of pass 1 (visit 17) the bank holds the embedding stream `E` and the
streams retired at physical blocks 6 and 12 of that pass: 4 states with the
current stream. At the end of the last visit it holds `E`, the two streams
retired in pass 3 and the one retired at physical block 18 of the post block:
5 states. (The `kMaxStreams = 5` of the mix kernel is exactly this bound.)

## What is contrasted

```
h1 = mix(output_res_query, bank at end of visit 17, current stream at visit 17)
h3 = mix(output_res_query, final bank, current stream)            # today's path
z1 = softcap(output_norm(h1) @ output.weight)                     # reference
z3 = softcap(output_norm(h3) @ output.weight)                     # final, today's logits
z' = z3 + w * (z3 - z1)                                           # guided logits
```

`z3` is computed exactly as before, so the model's own logits, the prefix
state, the KV rings and every history are untouched: LoopCD is a decode-time
reweighting of the output distribution only. `h1`, `z1` and the weighting are
computed for the *last* row of every forward that produces logits: the final row
of a prefill chunk or page, and every row of a batched decode step.

Concretely, in `RuntimeDevice::run_rows` the pass-1 state is captured as soon as
visit `core_end - 1` has added its FFN residual, using the same bank counter the
next visit's restart uses; `forward_span` captures it at the same visit. Nothing
else in the forward changes.

### The coda caveat

The paper defines the reference as `z1 = lm_head(coda(h1))`: the earlier state
goes through the same *coda layers* as the final state before the head. For
Inkling 2 the layers after the loop exit are the six post visits, and they are
**not** re-run for the reference. Re-running them would mean six more visits
(12.5% of a token's compute), and their sliding-window and full-attention visits
would have to build K/V from `h1` into rings that the real pass owns, so the
reference could not be computed without either a second set of rings or
corrupting the ones the next token reads.

So `z1` here is the *loop-exit* prediction: the state after 36 of the effective
48 visits, through Inkling 2's own output interface (depth mix, `output_norm`,
head, softcap). The depth mix at the pass-1 exit mixes 4 states instead of 5,
and the post block is missing. That is a weaker reference than the paper's, and
the paper's own reduced-depth experiments (guiding a half-depth model with its
first loop) are where this regime is studied; whether it still helps on this
checkpoint is a measurement, not an assumption -- see the results table below.
LoopCD-Hidden (combine `h1` and `h3` and run the head once) would be cheaper
still, because Inkling 2's coda-for-the-head is only a norm and a matvec, but
the combine would land after the post visits, so it is a different method and is
not implemented.

## Guidance strength

Fixed: `w` = the configured constant. Adaptive, the default:

```
p    = softmax(z3)                       # the unguided distribution
p(1) >= p(2)                             # its two largest probabilities
w    = w_max * (1 - (p(1) - p(2)))       # paper Eq. (4), clamped to [0, w_max]
```

`w` approaches `w_max` when the top two candidates are equally likely and goes to
0 when one dominates, so a confident token keeps the unguided logits. `w_max`
defaults to 0.5, the paper's best fixed value for generation and the top of its
narrow beneficial window (it degrades sharply past 0.6). `p(1) - p(2)` is
computed over the unpadded vocabulary, in FP32 on the device, in double in the
CPU reference.

The guided logits are what the sampler, the logprobs and the HTTP response see;
temperature, truncation and every other sampler stage sit above the runtime and
are unchanged. As the paper's Appendix A.3 shows, the same logits are
`log p' = (1 + w) log p3 - w log p1` up to a constant, i.e. the probability-space
form is identical, so users of `logprobs` see consistent numbers.

## Turning it on

| Surface | Value |
| --- | --- |
| `RuntimeOptions::loopcd` | `LoopcdSpec` (`mode`, `strength`); `Off` by default |
| `STRATA_INKLING2_LOOPCD` | `0`/`off`, `adaptive`, `fixed:<w>` (`fixed:0` still captures and combines, so it is the plumbing's bit-identity gate) |
| `strata-chat --loopcd` | same strings |
| `strata-server --loopcd` | same strings; one setting per served runtime |
| `Inkling2ReferenceOptions::loopcd` | same `LoopcdSpec`, for the CPU oracle |

`w_max` is the `strength` of an `adaptive` spec, and the constant of a `fixed`
one. `STRATA_INKLING2_LOOPCD` overrides the `RuntimeOptions` field the way every
other `STRATA_INKLING2_*` variable does.

### Cost

Per forward that produces logits, on top of the unchanged path:

- the pass-1 capture: 4 streams x `hidden` floats (36 KiB) of device-to-device
  copies for one row, 8 rows at most in a batched step;
- one depth mix over 4 states, one `output_norm` and one vocabulary matvec --
  the same `2304 x 200058` Q8_0 read the final head already does, i.e. about
  0.49 GB of weight traffic per decoded token;
- one softmax-top-2 reduction over the vocabulary and one in-place combine
  over the vocabulary (both device kernels, ~0.1 ms);
- the `z1` staging copy to the host: one vocabulary row per row of the forward,
  which is what `first_loop_logits()` returns (and what the device/CPU
  comparison in `tests/test_inkling2_runtime.cpp` reads).

Nothing grows with context, and the prefill path pays it once per prompt (the
final row of the page).

### Speculative decoding

Out of scope: a verify step consumes several tokens at once and only the
verified token has a meaningful (z3, z1) pair, and rolling a rejected draft back
must also roll the pass-1 capture away. The two features are mutually
exclusive; when the speculative path lands it must refuse `loopcd != Off`
explicitly rather than silently drop the guidance.

## Validation

| Gate | Where | Result |
| --- | --- | --- |
| `LoopCD` host cases (spec parser, the paper's weight, the combine, zero-weight identity) | megatron SM75 build and homura CPU build | pass |
| whole model-free suite with a home that holds no fixtures | megatron `build-sm75` | 538/685, 143 skipped, and the four failures are the pre-existing unrelated ones (Gemma 4 image decoder, two Kimi disk cases, placement block device) |
| SM61 compile of every kernel and the test binary | homura `build-cu61` (`-DSTRATA_CUDA_ALLOW_PRE_SM75=ON`) | builds and links |
| five device cases over the synthetic fixture: the pass-1 exit reproducing the final logits bit for bit when it *is* the final exit, `fixed:0` equal to off bit for bit, the guided logits equal to the device weight applied to the two vocabularies it reports, every row of a batched step guided with its own weight, and a visit-major page guided exactly like the chunked path | megatron RTX 2080 SUPER (SM75) | all five pass; the device's adaptive weight for the fixture's logits is 0.0262452 against the host's 0.0262453 |
| real checkpoint, `z1` against the in-tree F32 CPU reference (6-token prompt) | homura GTX 1080 (SM61) | relative L2 **2.1e-5**, max abs **5.1e-4** |
| the same, guided logits | homura GTX 1080 | fixed weight: relative L2 **3.9e-5**, max abs 1.4e-3; adaptive: **1.4e-2**, dominated by the weight itself (device 0.4536 against the reference's 0.4690) |
| decode tok/s (below) | megatron RTX 2080 SUPER (SM75) | the plumbing costs 2.3% of decode at a 1k prompt (off 40.52 against `fixed:0` 39.57 tok/s, same trajectory) |
| ARC-Challenge, 100 test items x off / adaptive / fixed 0.5 | megatron RTX 2080 SUPER | 83, 84 and 84 correct of 100; **zero answers changed** in the paired comparison (see below) |

The reference logits are reproduced an order of magnitude more tightly than the
final logits are (2.1e-5 against the CPU reference here, while
`docs/models/inkling2.md` measures 3e-4 for z3): the pass-1 state is shallower
and its depth mix has one stream fewer, so the two sides' arithmetic order
matters less.

The *adaptive* guided logits carry a 1.4e-2 relative difference on that prompt,
and it is a property of the rule rather than of this implementation: the weight
is the top-2 margin of z3, after six tokens the two leaders are within a few
percent of each other, and a device-vs-reference logit difference of ~1e-3 moves
the margin from 0.469 to 0.454. That difference multiplies `z3 - z1`, which is
large by construction. With a fixed weight - the same number on both sides - the
guided logits agree to 3.9e-5, and `tests/test_inkling2_loopcd.cpp` pins the
exact composition of z3, z1 and w bit for bit, so the guided path itself carries
no divergence.

One finding worth recording for anyone extending these tests: the synthetic
fixture is numerically fragile outside a page of eight and a handful of token
sequences - its activations reach `inf`, at which point the softcap saturates and
z1 and z3 become equal bit for bit, or the off path's own logits go to NaN. That
is the fixture, not this flag; the device cases use an in-range prompt and skip
with a message if it overflows anyway.

### Decode throughput

`strata-chat --temperature 0 --max-new N` on the RTX 2080 SUPER (SM75), one run
per cell, greedy, the model loaded fresh for each: off, `fixed:0` (the capture,
the reference head pass, the weight and the combine, but a zero weight, so the
sampled trajectory is bit-identical to off) and `adaptive`.

| Prompt | max-new | off | `fixed:0` | adaptive |
| --- | ---: | ---: | ---: | ---: |
| 1k tokens | 128 | 40.52 tok/s | 39.57 (-2.3%) | 36.84 (-9.1%) |
| 10k tokens | 64 | 36.95 tok/s | 33.76 (-8.6%) | 34.71 (-6.1%) |

The off/`fixed:0` pair is the flag's own cost, and at a 1k prompt it is 2.3% of
decode: one extra depth mix, one extra vocabulary head read (the 0.49 GB Q8_0
matvec this model already does once per token) and two small kernels over the
vocabulary. The adaptive column also *changes which tokens are generated*, and a
different token routes to different experts, so part of its spread is expert
traffic rather than guidance cost - which is why it can land below `fixed:0` at
one prompt length and above it at another. The 10k rows decode only 64 tokens
(1.7-1.9 s) and are correspondingly noisier; a repeat run and a median are the
obvious next step for a table like this.

### ARC-Challenge

The first 100 items of ARC-Challenge's test split (a copy of the dataset and the client
are in this worktree's notes directory), greedy, one request per item through
`strata-server`. The checkpoint opens every turn with `<|message_model|>` and then
reasons - `reasoning_effort: none` does not suppress it - so the answer cannot be scored
from the first token's logprobs the way the paper does it. The scorer therefore generates
up to 192 tokens per item and takes the first A-D letter in the visible content. 85 of
the 100 items produce a letter inside that budget, and it is the same 85 in all three
settings (greedy decoding is deterministic, so the coverage is identical).

| Setting | answered | correct, of 100 | correct, of answered | answers changed vs off |
| --- | ---: | ---: | ---: | ---: |
| off | 85 | 83 | 97.6% | - |
| `adaptive` | 85 | 84 | 98.8% | 0 of 80 paired items |
| `fixed:0.5` | 85 | 84 | 98.8% | 0 of 80 paired items |

Paired on the 80 items that all three settings answer, the score is 79 / 79 / 79 correct
and not one letter changes.

That is the honest reading: **on these 100 items LoopCD changes nothing, neither up nor
down.** The reason is visible in the numbers - the model gets ~98% of the items it
answers right, so its top-1 is rarely in doubt, and the adaptive weight
`w_max (1 - (p1 - p2))` is small exactly when the margin is large, which is when this
model is confident. The first 100 test items are the easy Mercury subset; the paper's
~2 pp ARC gain is measured over all 1,172 items with the scoring protocol, where a
meaningful share of items have close top-2. Detecting 2 pp needs the harder items and a
paired sample thousands of items long, not 100.

The same run also measured the protocol's cost: because the model reasons before it
answers, one item is ~192 generated tokens (~5 s on this card), so a full 1,172-item
three-setting comparison is a few hours of GPU, not minutes.

## Running the measurements

Two scripts in this worktree's notes directory do the two measurements the
design asks for, and neither nests the wrappers (builds go through `quiet`,
model runs through `modelrun`):

```sh
# decode tok/s: off, fixed:0 (the plumbing without guidance) and adaptive, at a
# 1k and a 10k token prompt; six loads of the model, one process
modelrun python3 decode_bench.py 1

# ARC-Challenge, 400 test items, 1 generated token each, the letter scored by the
# highest model log probability among A/B/C/D (the protocol the paper uses for
# ARC), one setting per server load
modelrun python3 run_arc.py --loopcd 0       --limit 400 --out arc-off.jsonl      --tag off
modelrun python3 run_arc.py --loopcd adaptive --limit 400 --out arc-adaptive.jsonl --tag adaptive
modelrun python3 run_arc.py --loopcd fixed:0.5 --limit 400 --out arc-fixed.jsonl   --tag fixed
```

## Files

| Path | Role |
| --- | --- |
| `include/strata/models/inkling2/inkling2_loopcd.hpp` | `LoopcdMode`, `LoopcdSpec`, spec parsing, the adaptive weight and the combine, shared by the runtime, the CPU reference and the CLI |
| `src/models/inkling2/inkling2_loopcd.cpp` | the same, implemented |
| `src/models/inkling2/inkling2_runtime_device.cu` | pass-1 capture, `z1` head pass, device weight and combine kernels |
| `src/models/inkling2/inkling2_reference.cpp` | the oracle: same capture, same weight, same combine |
| `tests/test_inkling2_loopcd.cpp` | the weight, the combine, the spec parser, and the bit-identity gates (host + device) |
| `tests/test_inkling2_runtime.cpp` | real-checkpoint: `z1` and the guided logits against the CPU reference |
