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
48 visits, through Incling 2's own output interface (depth mix, `output_norm`,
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
- the `z1` staging copy to the host (only when a caller reads
  `first_loop_logits()`).

Nothing grows with context, and the prefill path pays it once per prompt (the
final row of the page).

### Speculative decoding

Out of scope: a verify step consumes several tokens at once and only the
verified token has a meaningful (z3, z1) pair, and rolling a rejected draft back
must also roll the pass-1 capture away. The two features are mutually
exclusive; when the speculative path lands it must refuse `loopcd != Off`
explicitly rather than silently drop the guidance.

## Files

| Path | Role |
| --- | --- |
| `include/strata/models/inkling2/inkling2_loopcd.hpp` | `LoopcdMode`, `LoopcdSpec`, spec parsing, the adaptive weight and the combine, shared by the runtime, the CPU reference and the CLI |
| `src/models/inkling2/inkling2_loopcd.cpp` | the same, implemented |
| `src/models/inkling2/inkling2_runtime_device.cu` | pass-1 capture, `z1` head pass, device weight and combine kernels |
| `src/models/inkling2/inkling2_reference.cpp` | the oracle: same capture, same weight, same combine |
| `tests/test_inkling2_loopcd.cpp` | the weight, the combine, the spec parser, and the bit-identity gates (host + device) |
| `tests/test_inkling2_runtime.cpp` | real-checkpoint: `z1` and the guided logits against the CPU reference |
