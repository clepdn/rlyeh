# Inkling 2 Mini: speculative decoding with the bundled DSpark drafter

`mtp.safetensors` is the checkpoint's own **DSpark block drafter** (a semi
autoregressive block proposer), not a DeepSeek-style chained MTP head and not
plain DFlash. Read as a reference: SGLang `--speculative-algorithm DSPARK`
(`speculative/dspark_components/`, `models/dspark.py`, `models/inkling2_mtp.py`),
vLLM `vllm/models/inkling2/nvidia/dspark.py`, and Unsloth's
`Inkling-2-Mini-GGUF/dspark/README.md`. This document is the design the rlyeh
implementation follows; numbers marked *measured* are on the RTX 2080 SUPER.

```sh
export STRATA_INKLING2_GGUF="$HOME/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf"
export STRATA_INKLING2_MTP="$HOME/models/inkling2/mtp.safetensors"
STRATA_INKLING2_SPEC=1 ./build-sm75/strata-chat --model "$GGUF" ...
```

Speculation is greedy-only: it engages when the request's sampler is greedy
(temperature 0 / top-k 1) and the runtime holds one sequence. Anything else
decodes exactly as before.

## What the drafter is

| Piece | Value |
| --- | --- |
| Layers | 3 dense pre-norm decoder layers, hidden 2304, MLP 9216 (SiLU gate) |
| Attention | 24 q heads / 8 kv heads, head_dim 128 (GQA group 3), rope_theta 1e6, neox RoPE on the full head |
| Local layers | 0 and 2, sliding window 1024 **context** positions before the block |
| Full layer | 1, all context positions |
| Block | 8 slots: slot 0 is the last accepted token, slots 1..7 are mask embeddings |
| Markov head | `rnn_hidden`, rank 256, a gated single-step RNN over the previously proposed token |
| Taps | the target's residual streams entering visits 5, 23 and 41, plus the final normalized hidden (visit "48") |
| Shared | the target's token embedding (after its embedding RMSNorm) and output head |
| Weights | 54 BF16 tensors, 606 MiB |

The drafter is conditioned on the target's own hidden states ("taps") rather
than on the target's KV: every context position gets its own draft K/V row
computed from the tapped features, so the draft never reads the target's
attention cache.

## Exact drafter math

Notation: `H = 2304`, rank `R = 256`, `V = 200058` (unpadded vocabulary),
`vocab_padded = 201024` (`markov_w1`'s row count), `eps = 1e-6`, `softcap = 30`
(the target's `final_logit_softcapping`), taps `T = 4`.

### Taps

`t_0, t_1, t_2` are the target's residual stream *entering* execution visits 5,
23 and 41 (in this runtime: the stream after visit 4, 22 and 40's FFN residual
add), `t_3` is the final normalized hidden after visit 47. All four are BF16 in
the reference (`state.partial.to(lm_head.weight.dtype)`).

### Feature mixing

```
alpha[l] = softmax(fuse_weight[l])            # fuse_weight [4, 4], l = 0..3
mix(x)   = rmsnorm(sum_i alpha[i] * x[i])     # fp32 mix, then RMSNorm(weight, eps)
```
`x` is the 4-tap vector at one position. Layer `l`'s context features use
`alpha[l]` and `layer.dflare_norm.weight`; the Markov head's `f_rnn` uses
`alpha[3]` (`fuse_weight[-1]`) and `markov_head.dflare_norm.weight`.

### Context K/V (one row per consumed position)

For each draft layer `l`:
```
c_l(p)   = mix(taps at position p)                       # alpha[l], layer l dflare_norm
k_ctx(p) = k_norm_ctx(k_proj_ctx(c_l(p)))  -> RoPE(p)    # [8 kv heads, 128]
v_ctx(p) = v_proj_ctx(c_l(p))                            # [8 kv heads, 128]
```
`k_norm_ctx` is a per-head RMSNorm over 128 coordinates, then neox RoPE at the
absolute position (fp32 cos/sin, rounded to BF16). These rows *are* the draft's
KV cache for committed positions: position-addressed, so a rewritten suffix
overwrites and nothing rewinds.

### The block (one forward, 8 rows)

Anchor `b` = the next unconsumed token at position `p` (the target's greedy
choice from the previous step, or the argmax of the prompt's last logits).

```
x[p]     = embed_norm(embed_tokens(b))        # the target's embedding stage output
x[p+i]   = mask_embed                          # i = 1..7, one shared vector
positions: p .. p+7
```
Then three pre-norm layers: `h = rmsnorm_in(r); a = attn(h); r += a;
h = rmsnorm_post(r); r += mlp(h)`, and finally `out = rmsnorm_final(r)`.

Per layer the attention query/key/value come from `qkv_proj` on the layer input,
`q_norm`/`k_norm` are per-head RMSNorms, then neox RoPE at the row's absolute
position; the block's own K/V rows are written to a transient 8-row window. The
key set every row sees is **the same for all 8 rows** (no causal mask inside the
block):

- full layer: the last `min(p, 4096)` context positions and the block's 8 rows;
- local layer: context positions `max(0, p-1024)..p-1` and the block's 8 rows.

The 4096 on the full layer is a *draft window*, not a modelling choice: the
block's scores live in shared memory (16 KiB) and the score pass runs once per
key, so a longer window would need the flash/chunked form. A shorter window can
only cost acceptance -- the target verifies every draft -- and at 10k/32k context
the recent window is where the signal is. The FP32 reference uses the whole
context, so a device comparison has to stay below it (both device tests do).

Score scale is `1/sqrt(128)`; there is no gate, sink or relative bias in the
draft. Block rows and context rows use different projections (`qkv_proj` vs
`kv_proj_ctx`), which is why the same position can hold either kind of row.

### Base logits and the Markov head

`base_i = W_head · out[p+i]` for `i = 1..7` (row 0's output is unused). The 7
x 200058 product is one GEMM over the target's Q8_0 output head.

The Markov head walks the 7 slots in token order, each after the previous
proposed token. With `fold_weight = W_head · hidden_out.weight` and
`fold_bias = W_head · hidden_out.bias` folded once at load (fp64, then BF16):

```
s_0 = 0 ;  prev_0 = b
for i = 1..7:
    u_i   = [s_{i-1}, markov_w1(prev_{i-1})]              # 2R = 512, BF16
    c_i   = rnn_bias + [out[p+i], f_rnn] @ rnn_proj[:, 512:]^T   # fp32
    raw   = c_i + u_i @ rnn_proj[:, :512]^T               # fp32, 3R
    gate  = bf16(sigmoid(bf16(raw[0:R])))
    s_i   = bf16(bf16(gate * s_{i-1}) + bf16(bf16(1-gate) * bf16(tanh(bf16(raw[R:2R])))))
    lat_i = bf16(tanh(raw[2R:3R]))
    bias  = fold_bias + lat_i @ fold_weight^T             # 200058
    logits_i = bf16(softcap * tanh(bf16(base_i + bias) / softcap))
    prev_i = argmax(logits_i[0:V])
```
`f_rnn` is the Markov mix of the taps at the **last committed** position
(`p-1`), not at the anchor. Each BF16 rounding above matches the reference's
torch ops; a CPU reference (`Inkling2MtpReference`) reproduces them exactly and
a device test compares against it.

`prev_i` is what the block proposes for position `p+i`. Drafts are greedy
(argmax); the pieces are exactly the reference's, so a temperature-0 request can
be verified by the target without any probabilistic bookkeeping.

## Verify and accept

Given the sequence at `p` (positions `0..p-1` consumed) and the pending logits
`L(p)`:

1. `b = argmax(L(p))`.
2. Draft `d_0..d_6` from the block at `p` with anchor `b` (drafts for `p+1..p+7`).
3. One target forward of `[b, d_0..d_6]` at positions `p..p+7` gives target
   logits `L(p+1)..L(p+8)` (one row per candidate - the multi-token chunk path,
   which today computes logits only for its last row; see below).
4. Accept the longest prefix `d_0..d_{k-1}` with `d_i == argmax(L(p+i+1))`, then
   the bonus `argmax(L(p+k+1))`. Emit `d_0..d_{k-1}` and the bonus, and leave the
   sequence at `p+k+1` with `L(p+k+1)` as the pending logits.

`k = 0` is possible (the block was useless): one token per verify. The number of
drafts is adaptive and driven by *measured* rates, so speculation cannot lose to
plain decode by more than one exploration step:

- the first `SpeculationPlan::kCalibration` tokens are appended one at a time,
  which measures a plain decode step (`plain_ms`);
- every block records `draft_ms` (drafter), `verify_ms` (target) and `k`, and its
  rate `(1 + k) / (draft_ms + verify_ms)` is compared with `1 / plain_ms`;
- a block below `kBackOff` (0.97x) of the plain rate drops the width by two and
  reaches 0 if it was 3 or less, which switches the loop to plain appends;
- a *full* block (`k == drafts`) above `kGrow` (1.10x) adds one draft, up to 7;
- while the width is 0 every `kProbeTokens` (128) plain appends retry with two
  drafts, so a prompt (or a phase of one) the drafter can help with is not lost
  to an earlier bad stretch.

The only unavoidable waste is the probes: one wasted block per 128 plain
appends, which is a 1% tax on a drafter that never lands. `-fsanitize` free
`tests/test_inkling2_spec_plan.cpp` drives the plan with the measured cost model
(31.5 ms decode, 16.1 + 15.4 n ms verify, 9 ms draft) and asserts that a drafter
which lands nothing stays within 3% of plain decode and one that lands
everything is at least 1.3x faster.

## State rollback

The verify consumes up to 8 positions but keeps `k+1`. Nothing is snapshotted:
every piece of per-sequence state is **position-addressed**, so the rollback is
one counter write and the rejected rows are simply never read again.

| State | Addressing | Rollback |
| --- | --- | --- |
| Attention KV rings (48 visits) | `position % slots` | none: rows past the kept position are never attended and are overwritten by the next forward |
| KV4 ring (opt-in) | same | same |
| Short-conv history (k/v/post, per visit) | `position & 15` | none |
| FFN post-conv history (per visit) | `position & 15` | none |
| Attention position counters | exact | set to `p+k+1` |
| Runtime `slot_position` | exact | set to `p+k+1` |
| Loop controllers, residual bank | forward-local scratch | none |

The short-conv and FFN histories are shift registers today
(`[channel][3]`, shifted per token), which is why the runtime cannot rewind at
all. This work makes them 16-slot rings indexed by the absolute position: `q`
reads the taps of `q-1, q-2, q-3` from slots `(q-i) & 15` (a position `< 0`
reads zero, which is what a fresh sequence has) and writes `q & 15`. The conv
itself is the same four-tap FMA in the same order, so single-token forwards keep
their bits - the existing goldens are the check.

**The ring must be wider than a verify, not just wider than a block's own
reads.** A first cut used 4 slots on the argument that a forward of `k` rows
writes `p..p+k-1` and a row reads at most 3 positions back, so 4 distinct slots
cover any `k`. That is true *inside* one forward and wrong *across* a rewind: the
verify writes up to 8 positions and keeps only a prefix, and a rejected row at
`q` writes the slot of `q-16`, i.e. `q, q-4, q-8, q-12` share it. With 4 slots,
rejecting the rows at `p+1, p+2` (what a width-2 block does whenever it lands
nothing) overwrote the taps of `p-3, p-2`, which the very next forward's
convolution reads. The result was a wrong residual from the first token after the
block on: small enough to leave the argmax alone for tens of tokens and then flip
a near-tie, which is exactly the shape of the gate's 65/96 and 41/96 failures at
contexts and prompts where nothing rewinds (rows past the kept prefix are never
attended, and the sliding KV ring is `window + chunk - 1` wide, so only the conv
rings were exposed). 16 slots cover 8 written rows plus the 3 a convolution reads
back, and a power of two keeps the index a mask.

Rollback also has to work with the prompt-boundary snapshot: a restore puts the
position back and the rings are position-addressed, so the restored state is
self-consistent. The drafter's own context K/V needs no snapshot at all: row `q`
is a pure function of the token prefix at `q`, and a restore only ever goes back
to a position whose prefix the drafter has already seen (that is what the
snapshot holds), so the rows before the restore point are already correct and
everything after it is rewritten as the suffix is prefilled.

Batching (`--batch-slots N`) stays unsupported with speculation on: a verify is
one sequence's multi-token forward, and the batched path is a one-token row per
sequence. The server refuses `--batch-slots > 1` together with speculation.

## Bit-exactness of the verify

The requirement is that a greedy run with speculation emits the same tokens as
one without it. That holds structurally only if the verify's arithmetic for a
row equals a one-token forward's. The runtime is close to that already, and the
places where it is not are listed here with what they cost:

| Stage | Multi-token (verify) | One-token (decode) | Identical? |
| --- | --- | --- | --- |
| Q8_0 projections | `ggml_q8_0_matvec` for up to 8 rows | same matvec | yes (one warp per row, per-lane accumulation) |
| Expert routes | grouped by expert | hybrid CPU workers or per-route | yes (`tests/test_inkling2_moe_grouped.cpp`, `test_inkling2_batch.cpp`) |
| Attention score/softmax | `attention_splits` (fp32) or `prefill_mma` (bf16 tensor cores) | decode split kernels | `attention_splits` yes per row **if** the split shape matches; `prefill_mma` no (bf16 staging) |
| Split shape | `split_shape(position, tokens, full)` | `split_shape(position, 1, full)` | no: the partition depends on `tokens` |
| Short-conv / FFN conv | taps from `history` + chunk rows | taps from `history` | yes |
| Output head | matvec with `m` rows | matvec with 1 row | yes |
| Softcap, norms, mixes | per row | per row | yes |

So there are exactly two gaps: the tensor-core attention tile (bf16 activations,
different accumulation) and the split partition. Both can be closed by forcing
`attention_splits` (no MMA), passing `split_shape(position + tokens - 1, 1, full)`
and never letting a verify straddle a split-shape band boundary (bands are 64
keys wide for sliding visits below 1024 positions and 8192-wide for full visits),
which reduces the draft count at those blocks. That mode is planned as an option
(`STRATA_INKLING2_SPEC_EXACT`), because it costs the KV reuse across the block's
rows: at 1024-token context attention is 5.3 ms/token *measured*, so eight rows
one at a time pay ~8x that, while the tiled path pays little more than one row.

The shipped default therefore uses the tiled verify and is **empirically**
token-identical: the gate in this work compares 256-token greedy runs with and
without the flag on prose and code at 1k and 10k context, and additionally
reports the worst `argmax` disagreement between the verify's logits and
sequential one-token logits, which is the exposure a near-tie would need.

## Device plan

- **Weights.** The 27 attention and MLP projections are quantized to Q8_0 at
  load (the Unsloth drafter ships Q8_0 for exactly that reason: worst relative
  RMSE 0.62%, same accept rate), so both the ≤8-row block projections and the
  wide context projection reuse the existing Q8_0 matvec and tensor-core
  kernels. Norms, `mask_embed` and `fuse_weight` stay F32; `markov_w1`,
  `rnn_proj` and `hidden_out` stay BF16 (the reference's own precision).
  `fold_weight` is BF16 `[256, 200058]` (103 MiB) and the step's bias is a
  bandwidth-bound gemv over it (103 MiB per step, ~0.3 ms).
- **Context rows.** One `mix_rmsnorm` + `project_q8` pass per prefill chunk over
  the tapped rows: 3 layers x 2048 outputs, ~29 GFLOP per 1024-token chunk.
- **VRAM** (measured arena cost, to be confirmed): Q8_0 projections 228 MiB,
  `markov_w1` 103 MiB, fold 103 MiB, misc 8 MiB, context K/V 12 KiB/token with
  the two local layers as 1024-slot rings (12 MiB at 1k, 139 MiB at 32k). It
  comes out of the expert arena.
- **Taps.** The runtime device allocates `[4][rows][hidden]` BF16 and copies the
  four tap nodes into it during the forward (device to device, no sync), with
  the visit hook the residual trace already has. Cost at a 1024-token chunk:
  19 MiB of VRAM and one extra copy per tap.

## Cost model

Per block of `1 + k` accepted tokens:

```
t_block = t_verify(1+N) + t_draft + t_accept
t_verify(n) ~= fixed(48 visits) + attention(n) + expert reads(n)
```
`fixed` is the per-forward launch and residual-stream overhead that a decode
step pays once; the expert reads are shared across the n rows (each expert
record is read once per visit for the whole block) and attention is amortized by
the query tile. The token rate becomes `(k+1) / t_block`; the win needs
`(k+1)/t_block > 1/t_decode`. Measured on the RTX 2080 SUPER (see below), the
multi-token forward costs far less than `n` decode steps, which is what makes
drafts shorter than the block still pay for themselves.

## Validation plan

1. Tensor census: every one of the 54 tensors, its shape and dtype, against the
   reference names (`tests/test_inkling2_mtp.cpp`, model-free).
2. CPU FP32 reference of the drafter, checked against the device on random
   inputs (norms, RoPE, block forward, Markov recurrence, folded head).
3. Real-checkpoint gate: greedy tokens with and without the drafter, prose, code
   and tool-style prompts at 1k and 10k context; identical token ids required.
   `scripts/inkling2-mtp-gate.sh <build dir> [tokens] [prefill ...]` runs it (the
   bench decodes each prompt twice in one process and diffs the ids), and
   `tests/prompts/inkling2-{code,tool}.txt` are the code and tool-style prompts,
   which the bench tokenizes with the checkpoint's own tokenizer.
4. Existing goldens and long-context gates unchanged with the flag off.
5. Acceptance length and decode tok/s with a time breakdown, 1k/10k/32k.

## Implementation state (2026-11-29)

What is in place, on branch `inkling2/mtp`:

| Piece | State | Checking |
| --- | --- | --- |
| Design and math above | done | this document |
| Tensor census + `load_mtp_checkpoint` (54 BF16 tensors, exact set, shapes, payload sizes) | done | `tests/test_inkling2_mtp.cpp` (real `mtp.safetensors`) |
| FP32 CPU reference (`MtpReference`) | done | `tests/test_inkling2_mtp_reference.cpp`, 6 cases; cross-checked against an independent Python implementation (<=3e-7 on fuse_alpha/fold/f_rnn/hidden) |
| Position-addressed conv histories (rollback without a snapshot) | done | attention bit-identity, snapshot restore, batched decode, batched hybrid, grouped MoE suites |
| Verify step (`Inkling2Runtime::verify`, per-row logits, row-exact attention partition) + `rewind` | done, **bit-exact** | `tests/test_inkling2_spec.cpp`: verify rows vs one-token logits differ by exactly 0 at 1200 tokens; the accepted prefix continues on the plain-decode trajectory |
| Hybrid multi-token MoE (CPU workers for misses, grouped residents) | done | measured below |
| Drafter device path (`MtpDevice`, Q8_0 projections, BF16 Markov tensors) | block matches the reference's drafts; context-ring barrier in, waiting for a device run to confirm | `tests/test_inkling2_mtp_device.cpp` |
| Drafter precision budget (Q8_0 weights, BF16 context) | measured: 0.97% / 0.95% of the hidden peak | `tests/test_inkling2_mtp_reference.cpp` |
| Adaptive draft width (measured rates, plain fallback) | done | this document, "Verify and accept" |
| Speculation driver + `--speculative` / `STRATA_INKLING2_SPEC` | written, gated on the drafter | `strata-inkling2-spec-bench spec` |

Measured verify cost (RTX 2080 SUPER, desktop holding 2 GiB so the expert arena
is 3100 MiB / 700 slots, 1024-token alice prefill, one run each):

| Step | ms/step | ms/token | attention/token | moe/token | VRAM hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| one token | 31.5 | 31.5 | 6.0 | 21.5 | 61.8% |
| 2 tokens | 52.8 | 26.7 | 4.3 | 17.9 | 85.0% |
| 4 tokens | 88.6 | 19.7 | 3.3 | 15.8 | 75.8% |
| 8 tokens | 139 | 17.2 | 2.5 | 12.8 | 77.9% |

So a verify costs 1.53x / 2.57x / 4.03x a decode step for 2 / 4 / 8 candidates:
speculation pays only if the drafter lands about 55% of three drafts or 43% of
seven. Before the hybrid path the same 8-token step cost 305 ms (8.6x), because
every non-resident expert record was read over PCIe.

### What works, what does not (this round)

Against the FP32 reference on the real checkpoint with a synthetic Q8_0 head
(`tests/test_inkling2_mtp_device.cpp`):

- `compute_f_rnn` agrees to 4.8e-7 (taps, mix and the Markov dflash weight are
  right);
- the block's seven drafts match the reference exactly (7/7).

The 0.088 hidden-row difference the previous round left open is **not**
precision. Running the same reference twice on the same BF16 taps, once with all
27 projections rounded to Q8_0 exactly as the device does it and once with the
context K/V rounded to BF16 as the device's ring keeps it, moves the post-norm
hidden rows by 0.97% and 0.95% of their peak (`tests/test_inkling2_mtp_reference.cpp`,
case "Q8_0 projections explain the device's hidden error"). The device was 9x
outside that budget, so it was a bug, and it was where the handoff note guessed:

> `ctx_store` applied `rope_rotate` to each context key and then stored it. The
> rotation pairs coordinate `i` with `i + head_dim / 2`, so threads 64..127 store
> a value threads 0..63 write: without a barrier between them the upper half of
> every context key was stored un-rotated. A slightly wrong key set rarely moves
> an argmax, which is why the drafts still agreed.

The barrier is in (`8469e9c`); the device test prints the error per row and also
runs one block at position 0, where the key set is the block's own eight rows and
nothing else, so a context bug and a block bug cannot be confused again.

Two other device-side corrections from this round:

- `block_attention` used to *return* once the key set passed 2048, which is every
  full-layer attention past ~2040 positions: the block's output for those heads
  came from stale scratch. It now takes the last `min(window, 4096)` context keys
  (see "The block" above).
- The device tests handed the drafter a pageable *host* head. That works on the
  RTX 2080 SUPER and fails on Pascal inside the fold, so the tests now upload it
  to device memory the way the runtime always has.

Both of this section's earlier "still open" items are closed: the shipping
vocabulary's load-time abort was the Markov bias row being freed twice, and the
identity gate passes (see "Round 4" below). One thing is still unconfirmed: the
four `Inkling 2 CUDA runtime` goldens failed in two windows with an *empty*
message while the box was loaded by other work, and the ring change cannot move
plain-decode bits (it reads and writes the same positions through a wider ring),
but that has not been re-run on a quiet box.

# Handoff notes

## Round 4 (lead-mtp4): identity passes; the drafter was never the problem

Three conditioning faults and one rollback hole, all of them "the thing the doc
says is true is not what the code does". In order of what they cost:

1. **The conv history rings could not survive a rewind** (the identity gate's
   65/96 at tool-1k and 41/96 at prose-10k). They were 4-slot position rings,
   justified by "a row reads three positions back". True inside one forward, false
   across a rewind: a width-2 block writes `p+1, p+2` and keeps neither, which
   overwrote the taps of `p-2, p-3` that the *next* forward's convolution reads.
   Wrong residual from the first token after the block, flipping a near-tie tens
   of tokens later. Both rings are 16 slots now (see "State rollback"), with a
   device regression case (reject all eight candidates, then require the plain
   trajectory bit for bit) and a host case for the invariant. **After this the gate
   passes**: prose-10k 96/96, code-1k 96/96, code-10k 96/96, prose-32k 64/64, and
   plain-vs-plain controls 96/96 throughout.
2. **The taps were read at the wrong pitch** (why the drafter proposed garbage:
   `drafts 1 11` against the target's `220 92`). Details below.
3. **A block wrote more drafts than it was asked for**: `draft_block` always ran
   the geometry's seven Markov steps and memcpy'd seven ids into the plan's
   `vector(drafts)` — up to 20 bytes past a host allocation, surfacing as
   `free(): invalid size` in the *next* decode of the process. The count is a
   parameter now, which also stops paying for five steps nobody reads (draft_ms
   12.4 -> ~5 ms at width 2).
4. Two conditioning faults around the plan: a plain append (width 0) never wrote
   its context row, and a reused prompt could hand the drafter another request's
   rows (`DrafterLedger` now gates both reuse paths).

## Round 4: the drafter's taps were read at the wrong pitch

The tap buffer is `[5][page][hidden]` on the device, where `page` is the prefill
page the buffer was sized for (`RuntimeDevice::rows` = `max(prefill_span,
chunk)`). Its *slot* pitch is therefore `page * hidden` for every forward, while
`Inkling2Runtime::tap_stride()` returned `last_tap_rows * hidden` — the row count
of the forward that had just run. Those two agree only when the last forward
filled a whole page:

- a one-token append leaves `tap_stride() == hidden`, so tap 1 of the row was
  read a `hidden` past tap 0 — i.e. inside slot 0, at the *embedding* rows of the
  next few tokens, not at the residual taps. `compute_f_rnn` therefore mixed four
  unrelated vectors, and `write_context` projected them into the context ring.
  With 1024-token prefill pages and a 1024-token prompt that is why the first
  block of a turn proposed garbage (`drafts 1 11` against the target's `220 92`)
  even though the device block matches the reference 7/7 with taps it built
  itself: the block's arithmetic was never wrong, its conditioning was.
- a short tail page (`count < page`) had the same fault inside the prefill.

`tap_stride()` is now the buffer's slot pitch (`tap_rows() * hidden`), and
`tap_last_rows()` reports the rows the last forward wrote, so the tap row of the
last committed position is `tap_last_rows() - 1`. The runtime test that checks
the embedding tap ("the embedding tap equals the anchor embedding") asserts both
numbers and reads slot 4 at `4 * tap_stride()`, so the contract is checked, not
just used.

Two more conditioning faults in the same loop:

- the plain-append branch (draft width 0, i.e. every probe's and every
  backed-off step's token) never wrote its context row, so after any run of plain
  appends the drafter's ring had holes and every later block attended to a stale
  suffix. It writes the row now.
- a reused runtime state (the live sequence by exact extension, or a snapshot
  restore) hands the drafter a prefix whose rows an *earlier* request wrote. The
  rows are a function of the taps of a forward that is over, so nothing can
  rebuild a missing one: `DrafterLedger` records the tokens the ring holds, and
  both reuse paths are taken only when it covers the reused prefix. An agent
  client that rewrites its prompt tail now gets a full prefill (correct, slower)
  instead of a block conditioned on another prompt's rows.

### Running the drafter's device tests off megatron

The drafter's tests are model-free (a synthetic Q8_0 head plus `mtp.safetensors`),
so a box without the real model can run them. On homura (GTX 1080, SM61):

```sh
# a linked worktree refuses a push to the branch it has checked out: detach,
# push, and check it out again
git -C <worktree> checkout --detach
git push homura:/home/callie/code/rlyeh inkling2/mtp:inkling2/mtp
ssh homura 'cd <worktree> && git checkout inkling2/mtp'

# SM61 build (the tensor-core prefill path compiles out under sm_61)
ssh homura 'STRATA_EXTRA_CMAKE_FLAGS=-DSTRATA_CUDA_ALLOW_PRE_SM75=ON \
  /home/callie/bin/quiet /home/callie/bin/cuda-build.sh <worktree> strata-tests'

# the device cases (a GPU run, so modelrun, with the driver on the library path)
ssh homura '/home/callie/bin/modelrun bash -c "
  export LD_LIBRARY_PATH=/run/opengl-driver/lib
  export STRATA_INKLING2_MTP=/home/callie/models/inkling2/mtp.safetensors
  ./build-cu61/strata-tests \"the device block matches the FP32 reference\""'
```

A CUDA-enabled ASan tree (the way into a load-time host corruption) is the same
configure line with `-DSTRATA_ENABLE_SANITIZERS=ON`,
`-DCMAKE_BUILD_TYPE=RelWithDebInfo` and
`-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -Xcompiler -fsanitize=address
-Xcompiler -fno-omit-frame-pointer"`, run with `ASAN_OPTIONS=detect_leaks=0`.

Note that both device cases used to hand the drafter a pageable *host* head: that
works on the RTX 2080 SUPER and faults on Pascal, so the tests now upload it.

### Next steps, in order

1. **The shipping vocabulary's `free(): invalid size`.** Build the CUDA-enabled
   ASan tree on a box with a spare GPU (`build-cu61-asan` above) and run
   `strata-tests "the shipping vocabulary initializes"`. The corruption is a
   fixed-size host overwrite whose detection depends on the heap layout: there is
   no vocabulary-sized host write in `MtpDevice::initialize`, and the Q8_0 staging
   is the same at 512 and 200058 rows. The test needs only `mtp.safetensors` and a
   synthetic head, so it runs on the GTX 1080.
2. **The context ring's fix.** Run
   `strata-tests "the device block matches the FP32 reference"` and check that the
   hidden rows land near the measured budget (about 1% of the peak, from 8.8%),
   that both the per-row print and the empty-context block agree, and that the
   drafts still match 7/7. Then the `hidden_error < 3e-2` requirement can stay.
3. **The identity gate.** `scripts/inkling2-mtp-gate.sh <build> 96 1024 10240` on
   a box with the real model, with `STRATA_INKLING2_SPEC=1` and the drafter path
   set; every run prints `identity N/N tokens match`. Add 32k
   (`... 96 1024 10240 32640`) once the shorter lengths pass, and use
   `1100`/`31900` style prefills only if the split-band shrink shows up.
4. **The numbers.** With the same script, `plain tok/s` and `spec tok/s` per
   prompt are the flag-off/flag-on pair, and `accepted/block` is the acceptance;
   the block cost is `(1 + accepted/block) / spec tok/s`. Fill the cost table
   above with 1k/10k/32k and label SM61 numbers as such.

### The gate, after the round-4 fixes (2026-11-30, RTX 2080 SUPER)

`scripts/inkling2-mtp-gate.sh` style runs, 96 greedy tokens (64 at 32k), 1024-token
prefill pages, RTX 2080 SUPER with the desktop holding ~2 GiB. Every run decodes
its prompt plainly, then through the drafter, then plainly again in one process:

| Prompt | context | identity | plain tok/s | spec tok/s | control tok/s | blocks | kept of proposed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| code | 1024 | 96/96 | 32.3 | 42.4 | 39.6 | 1 | 1 of 2 |
| prose | 10240 | 96/96 | 35.7 | 37.2 | 30.3 | 1 | 0 of 2 |
| code | 10240 | 96/96 | 35.6 | 36.1 | 35.0 | 2 | 3 of 4 |
| prose | 32640 | 64/64 | 35.2 | 36.5 | 37.7 | 1 | 0 of 2 |
| tool | 1024 | 96/96 (29 blocks, 62 of 151 drafts kept) | 37.2 | 12.5 | 39.7 | 29 | 62 of 151 |
| prose | 1024 | 96/96 (2 blocks) | 39.0 | 43.9 | 44.3 | 2 | 1 of 4 |
| tool (exact verify) | 1024 | 96/96 (28 blocks) | 38.1 | 37.4 | 41.3 | 28 | 33 of 39 |

(`prose` 1k, `tool` 1k and the exact-mode `tool` 1k aborted in that window -- a
host heap overflow in the draft block, fixed in the same round -- and the re-run
put them at 96/96, 96/96 and 96/96. The tool run is the strongest evidence: the
plan grew to width 6 and ran 29 blocks, kept 62 of 151 drafts, and still emitted
exactly the plain run's 96 tokens.)

The rates above are wall clock on a box shared with four other agents, and that is
visible in them: the same prompt measures 32-39 tok/s plain across runs, and in the
tool run the plan's own plain-append estimate was 179 ms/token during the
speculative pass while the plain pass had measured 27 ms. The load-independent
number is the plan's own pair, both measured inside one pass: block rate
`(1 + kept/block) / (draft + verify)` against plain rate `1 / plain_ms`. On the
tool prompt that was 0.0133 tokens/ms against 0.0056, i.e. **2.4x** at width ~5-6,
which is also the load being kind to blocks (they amortize a forward's fixed cost
over more tokens). The honest summary is: a block pays where the drafter lands
about two thirds of its drafts, and the adaptive plan then keeps it; on prompts
where the drafter lands nothing it stays within the 3% exploration bound of plain
decode.

Every plain-vs-plain control was 256/256 over the same prompts, so the target
reproduces itself and the identity comparison is between two fixed trajectories.
The rates are decode only (the prefill is printed separately) and the residual
spread is the box, which was shared with four other agents throughout: the same
prompt measures 30-36 tok/s plain across runs.

The drafter itself is good where the prompt suits it: on the tool-style prompt its
first blocks proposed `220, 100682` against the target's `220, 100682` (kept 2 of
2), then 7, 18 against 7, 18 (kept 2 of 2), then 26 against 26. Over a pinned
width it lands 92% of its first draft and 78% of two (see the curve below), but
only 33% of the drafts in an eight-row block -- the proposal decays with the slot.
What keeps the win from arriving is the cost side:

### What a block costs and lands, per width

`STRATA_INKLING2_SPEC_WIDTH` pins the width, so one run measures one width. The
tool-style prompt at 1k, 96 greedy tokens, a quiet-ish box (plain 37-38 tok/s),
RTX 2080 SUPER:

| width | rows verified | draft ms | verify ms | kept per block | ms/token | vs plain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | - | - | - | - | 26.3 | 1.00x |
| 1 | 2 | 8.1 | 48.9 | 0.92 of 1 | 29.7 | 1.13x |
| 2 | 3 | 8.7 | 66.3 | 1.57 of 2 | 29.2 | 1.11x |
| 4 | 5 | 9.9 | 94.3 | 2.17 of 4 | 32.9 | 1.25x |
| 7 | 8 | 12.5 | 127.6 | 2.28 of 7 | 42.8 | 1.63x |

Every one of those runs emitted exactly the plain run's tokens.

The shape of it: a verify row costs about **half a decode step** (the grouped
projection shares each expert record between the rows that hit it, and the
attention tile is amortized), and the draft costs a tenth of a step. A block of
`1 + w` rows therefore costs `~1.4 + 0.5 w` steps for `1 + p w` tokens, so it pays
exactly when `p > (0.4 + 0.5 w) / w` -- 0.9 at width 1, 0.7 at width 2, 0.57 at
width 7. The drafter's own decay is the other half of the story: 92% of its first
draft and 78% of two land, but only 33% of the drafts in an eight-row block do, so
the term is never met. At width 1 it would need 117% acceptance (the 2-row verify
alone costs 1.86 steps), which is why even a perfect two-draft block is a wash.

So on this target, this drafter and this GPU, speculation does not pay: the fastest
pinned configuration is 1.11x *slower* than plain decode, and the adaptive plan
holds the result within its 3% exploration bound of plain decode (it spends one or
two blocks learning that, then appends one token at a time). What would flip it:

- a cheaper draft step. `draft_ms` is dominated by the folded Markov bias, a
  [rank][vocab] BF16 gemv of 102 MiB *per draft step*; Q8_0 would halve it, and at
  width 1 the break-even verify cost drops to `2 - draft`, i.e. 1.69 steps, which
  is 10% under the measured 1.86.
- acceptance that does not collapse after the second slot: the first two drafts
  land 92% / 78%, the fifth to seventh about 30%.
- a target whose decode step is more expensive relative to a verify row -- a
  larger model, where the expert reads per visit amortize further, or a batched
  decode step (one sequence's verify shares nothing with another's; this runtime
  refuses speculation with `--batch-slots > 1`).

### Recommendation

Ship it **opt-in and default off** (`STRATA_INKLING2_SPEC=1` / `--speculative`), with the
adaptive plan as it stands:

- on this card it is at best 1.11x slower than plain decode, and the plan holds it within its
  3% exploration bound of plain decode on every prompt measured. Nothing about the flag is
  unsafe: identity is bit-exact in both verify modes, `--batch-slots > 1` is refused, and a
  non-greedy sampler never enters the path;
- what it needs is a cheaper verify row, which is a property of the box, not of the drafter.
  The verify's cost per row is expert reads: each row's tokens route to their own experts and
  the grouped projection only shares a record between rows that hit it. With an arena that
  holds every expert (24 GB card; this checkpoint's experts are ~20 GB and the spine ~1.4 GB)
  a verify row costs its attention tile plus compute, the arena stops evicting between rows,
  and the same 92% first-draft acceptance turns into roughly `(1+0.9)/1.9 ~= 1.0` tokens per
  decode step of verify work, i.e. a win rather than a wash. That is the configuration the
  drafter was built for.

The block cost measured here is also the honest answer to the earlier cost table
in this doc ("Measured verify cost"): 2 rows cost 1.86 decode steps, not 1.53 --
the arena is ~350 MiB smaller once the drafter's 228 MiB of Q8_0 projections,
103 MiB of folded bias and 103 MiB of `markov_w1` are out of it, so a verify row
misses more often than the table's 700-slot run did.

### The gate's first real result (2026-11-30, RTX 2080 SUPER)

`scripts/inkling2-mtp-gate.sh`, 96 greedy tokens per prompt, one process per
prompt (`strata-inkling2-spec-bench spec`, which decodes the prompt plainly and
then through the drafter and diffs the ids):

| Prompt | context | identity | plain | spec (decode) | accepted/block |
| --- | ---: | --- | ---: | ---: | ---: |
| prose | 1024 | 96/96 | 33.7 tok/s | 24.6 tok/s | 0 of 2 |
| code | 1024 | 96/96 | 36.3 tok/s | 30.6 tok/s | 0 of 2 |
| tool-style | 1024 | **65/96** (differs at 65) | 31.7 tok/s | 22.6 tok/s | 0 of 2 |
| prose | 10240 | **41/96** (differs at 41) | 33.5 tok/s | 1.6 tok/s | 0 of 2 |

So two things are wrong, and the gate did its job by finding them:

1. **The drafter proposes nothing usable on the real path.**
   `STRATA_INKLING2_SPEC_DEBUG=1` prints each turn's first blocks. On the
   tool-style prompt at 1k:

   ```
   [spec] block 0 at 1028 width 2 anchor 149862: drafts 1 11 | target 220 92 | kept 0
   ```

   Tokens 1 and 11 against the target's 220 and 92: the proposals are garbage,
   not merely weak, which points at how the runtime conditions the drafter (the
   taps, the anchor embedding, or f_rnn) rather than at the block's arithmetic -
   the device test validates the block against the reference with synthetic taps
   and agrees 7/7. The first cross-check to run: tap slot 4 is the *embedding*
   tap, so for every consumed row `embed_anchor(token at that row)` must equal it
   bit for bit; then the same for the four slots' row/position addressing.
2. **The identity gate fails on two of four prompts.** Both runs are plain
   one-token appends by then (the block accepted nothing and the plan stayed at
   width 0), so a divergence 60 positions later cannot come from the block's own
   output - either the target's bits depend on the run's history (expert
   residency chooses between the GPU and the CPU worker path) or the rewind left
   something behind. The bench now decodes the prompt plainly a second time after
   the speculative pass and prints `control N/N plain-vs-plain tokens match`: if
   that control fails, the identity comparison is between two moving targets and
   the gate needs a fixed-residency run before it can judge speculation at all.

Until 1 and 2 are explained, `--speculative` is not worth enabling: acceptance 0
makes it slower (the block costs about 0.9 s cold), and the identity failure
makes it wrong.

The ASan device cases skipped on megatron ("no Inkling 2 CUDA device"): the ASan
tree's binary resolves the stub drafter, so the 200058 load-time corruption was
confirmed fixed only through the normal build (692 MiB, PASS). Its cause was the
Markov bias row being freed twice - once explicitly, once by the state destructor
- which corrupts the driver's host heap.

### `STRATA_INKLING2_SPEC_EXACT`: the exact verify

The tiled verify is only *empirically* token-identical (it scored 65/96 and 41/96
on two of four gate prompts while the plain-vs-plain control was 96/96, so the
divergence is the verify's, not the target's). `STRATA_INKLING2_SPEC_EXACT=1`
turns the verify into the plain path itself: the candidates are consumed one at a
time with the ordinary append, the accept rule reads the logits each append
leaves behind, and the rewind keeps the first mismatch's logits:

```
pending = L(p); keep = 0
for i = 0..drafts:
    append(candidates[i])              # one plain forward, position p+i
    pending = logits()                 # predicts p+i+1
    write_context(p+i, 1, taps)        # that row's taps for the drafter
    if i < drafts and argmax(pending) == candidates[i+1]: ++keep else break
rewind(p + keep + 1, pending)
```

Every position is computed by exactly the forward a plain decode runs, so the
emitted stream is token-identical by construction; what it costs is one forward
per candidate, so this mode cannot be faster than plain decode. It exists to (a)
hold the accept/rollback machinery to a token-identical stream and (b) measure
what the drafter proposes without the fast verify's noise. The fast mode stays
the default, and the principled fix for it is the per-row partition the doc
already describes (`attention_splits`, `split_shape(position + tokens - 1, 1,
full)`, no band straddling).

# Round 5 (lead-mtp5): the flag-off runtime was broken, and the fold at Q8_0

Two jobs for this round: the branch could not be merged because the four
`Inkling 2 CUDA runtime` goldens -- the flag-off proof that plain decode is
unchanged -- failed, and the drafter's per-step cost had one term the doc had
already named as movable.

## A "reserve failed" test that fired when nothing was reserved

Round 4 read the four goldens' empty failure as VRAM pressure during a load.
It was not. `RuntimeDevice::State::workspace()` walks the runtime's buffer
inventory through one `reserve` call per buffer and returns false when *any* of
them fails, so every term of its `if` chain reads "this reserve failed":

```c++
if (!reserve(ids, rows) || ... ||
    (!speculation || !reserve(taps, rows * kHidden * 5U)) ||   // wrong
    !reserve(ffn_history, ...) || ...) return false;
```

The taps exist only when speculation asked for them, so the intended meaning was
"if speculating, this reserve must succeed" -- `speculation && !reserve(...)`.
Written as `!speculation || ...` the term was **true for every ordinary
(non-speculative) runtime**, i.e. the chain concluded that a reserve had failed
when none had, and `initialize` returned false before allocating anything. No
call set a message, so the failure surfaced as the caller's step name:
`Inkling 2 initialize: allocate the device buffers`.

Consequences, all of which match what was observed:

- **every flag-off runtime failed to initialize, at every chunk** -- the four
  goldens, the spec bench's verify-cost mode, `strata-server` and `strata-chat`
  without `--speculative`. It was never `chunk 32`; that is only the shape the
  goldens use, and the earlier "chunk 1024 works" observation came from
  `spec`-mode bench runs, which set `speculation = true` and so evaluated the
  term correctly;
- every measurement and gate number in rounds 3 and 4 was taken with the flag
  **on**, which is why none of them noticed.

Fixed in the same commit as the messages that named it:

- `workspace()`'s taps term is `speculation && !reserve(...)`;
- `RuntimeDevice::initialize` seeds a stage name into `error` before each stage
  (read the device, admit a prefill page, allocate the device workspace,
  allocate the host staging, reset the fresh device) and a failed allocation
  names its own size, so a silent refusal cannot recur;
- the successful-path `error.clear()` calls in the attention, MoE and runtime
  device translation units are gone, for the reason `ba8a579` gives: the string
  belongs to the caller, and clearing it on success is what turned a silent
  failure into an empty message;
- a **model-free** case, `"Inkling 2 device: every accepted chunk initializes"`,
  walks chunk 1..1024 against contexts 128 and 1024 with no checkpoint (only the
  workspace is sized). It reproduces the bug at `chunk 1`, which is the point:
  the geometry was never the variable, the flag was.

The lesson worth keeping: a chain of "this step failed" tests cannot carry a
skipped step. If a buffer is optional, its term has to be written as
`enabled && !reserve(...)`, and the failure it produces must name itself, because
the caller's step name is indistinguishable from a real refusal there.

## The folded Markov bias at Q8_0

`markov.fold` is `W_head @ hidden_out^T`, one column per vocabulary entry:
`[rank][vocab]`, 102 MiB at BF16 (`vocab` 200058, `rank` 256). It is read once
per *draft step*, i.e. once per proposed token, so it is the one drafter weight
whose size is paid up to seven times per block.

It is stored Q8_0 along the vocabulary now: 32 consecutive token rows share one
binary16 scale, exactly as ggml quantizes a row (`d = amax/127`,
`q = round(x/d)`), 34 B per 32 values instead of 64 B -- **54 MiB instead of
102**. `vocab` is not a multiple of 32 (200058 = 32 * 6251 + 26), so each rank
row is padded to 6252 blocks with zeros, which the quantizer's `amax` ignores.
The bias gemv reads its block's scale -- all 32 lanes of a warp read the same
one, so it broadcasts -- and one int8 per rank instead of a BF16: ~27 MiB per
draft step instead of ~102.

This is a precision choice on a *derived* matrix, not a checkpoint format: the
CPU reference still folds in FP32, and the device's fold is Q8_0 rather than
BF16. `"the device block matches the FP32 reference"` is the check that the
drafts still agree (7/7, its step logits 0.886 relative against a bound of 1.5),
and the identity gate does not depend on the drafter at all: the verify decides
what is emitted.

The drafter's total device memory is now reported as
`RuntimeProfile::drafter_bytes` and printed by the spec bench
(`drafter_vram=`), because it comes out of the expert arena.

## The shipped drafter, measured with the fold at Q8_0

RTX 2080 SUPER, 8 GiB, desktop ~0.8 GiB, so the arena is 2.4-3.7 GiB and the
expert hit rate is what the box allows (round 4's numbers were taken on a
busier box; the plain rate here is 40-43 tok/s at 1k against 37-39 there, so
these are the kinder numbers). 96 greedy tokens per prompt (64 at 32k),
1024-token prefill, only the decode is timed. `STRATA_INKLING2_SPEC_WIDTH` pins
one width per run; the plan is what the flag-on default runs.

The drafter costs **643 MiB of device memory at a 1k context, 679 at 10k and
766 at 32k** (`RuntimeProfile::drafter_bytes`, printed by the bench as
`drafter_vram=`): its own weights (~228 MiB of Q8_0 projections, 103 MiB of
BF16 `markov_w1`, 54 MiB of folded bias), four taps and two context rings per
layer that grow with the context. All of it comes out of the expert arena.

`kept/blk` is the acceptance length, `draft` and `verify` are per block, and
`ratio` is the block rate over the plain rate (both measured inside one
process, plain first, then speculative, then plain again):

| prompt | ctx | width | kept/blk | draft ms | verify ms | block ms/token | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 1k | 0 | - | - | - | 24.4 | 1.00x |
| prose | 1k | 1 | 0.73 | 7.7 | 45.2 | 30.6 | 0.83x |
| prose | 1k | 2 | 0.96 | 8.1 | 60.7 | 35.1 | 0.70x |
| prose | 1k | 4 | 1.18 | 9.8 | 83.3 | 42.6 | 0.57x |
| code | 1k | 0 | - | - | - | 23.2 | 1.00x |
| code | 1k | 1 | 0.88 | 7.6 | 46.6 | 28.8 | 0.82x |
| code | 1k | 2 | 1.34 | 8.3 | 62.3 | 30.1 | 0.78x |
| code | 1k | 4 | 1.53 | 9.6 | 85.6 | 37.7 | 0.62x |
| tool | 1k | 1 | 0.92 | 7.8 | 48.8 | 29.5 | 0.89x |
| tool | 1k | 2 | 1.57 | 8.1 | 66.7 | 29.1 | 0.92x |
| prose | 10k | 0 | - | - | - | 24.0 | 1.00x |
| prose | 10k | 1 | 0.45 | 11.4 | 47.0 | 40.2 | 0.58x |
| prose | 10k | 2 | 0.55 | 12.3 | 63.1 | 48.7 | 0.48x |
| prose | 10k | 4 | 0.55 | 13.5 | 86.1 | 64.3 | 0.37x |
| code | 10k | 0 | - | - | - | 25.0 | 1.00x |
| code | 10k | 1 | 0.83 | 11.1 | 49.3 | 33.1 | 0.74x |
| code | 10k | 2 | 1.38 | 11.8 | 67.0 | 33.2 | 0.74x |
| code | 10k | 4 | 1.71 | 12.9 | 93.3 | 39.2 | 0.64x |
| prose | 32k | 0 | - | - | - | 27.6 | 1.00x |
| prose | 32k | 2 | 0.80 | 11.6 | 71.2 | 46.0 | 0.60x |

Every run's emitted ids matched the plain run's (**identity 96/96, 64/64 at
32k, on 18 runs**) and every plain-vs-plain control was 96/96, so the compare is
between two fixed trajectories. The fold did not move acceptance at all (the
accepted-per-block numbers are round 4's to within the run-to-run spread).

### What the fold bought, and what it could not

`draft_ms` per block fell from 8.1 / 8.7 / 9.9 ms (round 4, widths 1/2/4) to
7.6-7.8 / 8.1-8.3 / 9.6 ms, i.e. **5 to 10% of a block's draft half**, and 48
MiB went back to the arena. That is the whole of it: the fold was never
`draft_ms`'s dominant term. A draft step also reads the target head for its base
logits (~490 MiB of Q8_0 at 200058 rows) and the block's own three layers
(~380 MB); halving 102 MiB of that is a fifth of the traffic, and `draft_ms`
contains the drafter's host bookkeeping too.

The verdict is unchanged and now has a cleaner shape. A verify of `rows` costs
`0.45 + 0.48 * rows` plain decode steps, measured: 1.9 steps for 2 rows, 2.6-2.7
for 3, 3.5-3.9 for 5. A width-w block therefore costs `~0.9 + 0.5w + 0.3-0.6`
steps (the draft half) for `1 + kept` tokens, so width 1 needs `kept > 1.3`
(measured 0.45-0.92), width 2 needs `kept > 1.9` (measured 0.55-1.57) and width 4
needs `kept > 3.2` (measured 0.55-1.71). The drafter lands two thirds of one
draft and about half of two; it never lands the block. On this card the flag
stays opt-in and off, exactly as round 4 recommended.

The one thing that did change hands: the arena. `drafter_vram` is 643-766 MiB of
a 3.7 GiB arena, i.e. the verify's expert hit rate is what an arena 0.7 GiB
smaller than the card's can give. A 24 GiB card (every expert resident) is still
the configuration this drafter was built for.

### The shipped configuration (adaptive plan, no pinned width)

Same box, same prompts, `STRATA_INKLING2_SPEC=1` and no `STRATA_INKLING2_SPEC_WIDTH`
-- the configuration a user gets with `--speculative`:

| prompt | ctx | blocks | kept/blk | plain tok/s | spec tok/s | identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 1k | 2 | 0.50 | 40.8 | 42.7 | 96/96 |
| code | 1k | 2 | 1.00 | 42.6 | 45.6 | 96/96 |
| tool | 1k | 8 | 2.00 | 37.5 | 38.4 | 96/96 |
| code | 10k | 25 | 1.88 | 40.9 | 31.6 | 96/96 |
| prose | 10k | 2 | 0.00 | 42.1 | 41.5 | 96/96 |

Every run is token-identical to plain decode. The first three and prose-10k do
what the plan promises: a couple of blocks, then plain appends. **code-10k does
not**: it ran 25 blocks that each cost ~1.37x the plain cost per token, so that
turn came out at 0.77x plain decode.

That is the plan's baseline, and it was visible in round 4 too (the tool run's
"plain-append estimate was 179 ms/token while the plain pass had measured 27
ms"). `SpeculationPlan::observe_plain` averages **every** plain append into
`plain_ms`, including the append that immediately follows a block -- and that
append is slow, because the block's expert reads churned the arena. So the
baseline a block is judged against is a step the block itself slowed down, and a
block that loses 30% against clean decode can look like a win. On code-10k the
turn was over before the EMA (0.7/0.3, converged to 24.4 ms by the end) and the
two-bad-blocks rule could catch up with it.

The fix is one measurement rule, not a new heuristic: the baseline must be a
plain step that followed a plain step (nothing else disturbed it), and the block
must be judged against that. It is in the next section, with the same five
prompts re-measured: code-10k goes from 25 losing blocks to one, and no prompt is
worse than plain by more than the single block the plan spends learning. The
doc's earlier "within the 3% exploration bound" was true only on runs where the
drafter was landing enough to keep the plan out of the polluted-baseline corner;
it is a property of the plan's baseline now, not of the prompt.

### The adaptive plan's baseline, fixed

The defect above is one measurement rule, and this follow-up fixed it.
`SpeculationPlan::observe_plain` now takes the step's provenance: the baseline is
the fastest plain step that **followed a plain step**. An append that follows a
block is charged the block's churn and is not a baseline, and a mean over the
first appends of a turn is not one either (they are cold, which flatters the
block the same way). Taking the fastest clean step is deliberately conservative:
a block must beat the best a plain step ever was, not its average.

Three smaller changes with it:

- `kCalibration` 4 -> 8 plain appends before the first block. They are plain
  decode, so they cost nothing but give the baseline a warm sample;
- a block worse than `kSevere = 0.85` of the plain rate backs off immediately;
  only a *marginal* one (0.85-0.97) still needs two, because a single marginal
  block is a sample and not a rate. This is what bounds the exploration: a severe
  block pays a draft plus a three-row verify (~74 ms measured) where one decode
  step would have been ~24 ms, so it wastes ~50 ms -- about 2% of a 2.3 s
  96-token turn at 10k -- where two such blocks were 6%;
- the plan's own tests model the append that follows a block (`Timing::disturbed_ms`
  in `test_inkling2_spec_plan.cpp`), so the property is checked without a model:
  dead drafter 1.017x plain, half landing 0.993x, perfect drafter 1.66x faster.

The same five prompts, adaptive, after the change:

| prompt | ctx | blocks | kept/blk | plain tok/s | spec tok/s | identity | control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 1k | 1 | 2.00 | 40.7 | 45.3 | 96/96 | 96/96 |
| code | 1k | 1 | 1.00 | 42.2 | 46.1 | 96/96 | 96/96 |
| tool | 1k | 1 | 1.00 | 37.7 | 41.1 | 96/96 | 96/96 |
| code | 10k | 1 | 2.00 | 40.5 | 41.4 | 96/96 | 96/96 |
| prose | 10k | 1 | 0.00 | 42.5 | 42.5 | 96/96 | 96/96 |

Every turn now runs **one** block and then plain appends. The two rate columns
are not a like-for-like comparison and should not be read as an 11% win on the 1k
prompts: in the bench the speculative pass reuses the prompt, so its decode
window starts warm while the plain pass pays for a cold start. What the numbers
do show is the property that matters: code-10k, which was 25 blocks at 1.37x and
**0.77x** plain decode, is now one block that lands both drafts and then plain
appends, and no prompt is worse than plain by more than the one block the plan
spends learning (prose-10k, which landed nothing, came out at parity).

What this gives up: a block must now beat the *fastest* clean plain step, so a
prompt whose blocks are a marginal 1.05x is abandoned rather than kept. On this
card every pinned width is a loss, so the trade is the right way round; on a card
with every expert resident -- where the same acceptance is a win -- this baseline
rule is the first thing to re-measure, because "fastest clean step" is a stricter
bar than "mean plain step" by however much the step-time distribution is skewed.

### Round 5 gate (RTX 2080 SUPER, flag off)

`strata-tests` model cases and the long gate, one modelrun window:

| case | result |
| --- | --- |
| `every accepted chunk initializes` (chunk 1..1024 x context 128/1024) | PASS |
| the four `Inkling 2 CUDA runtime` goldens | 4/4 PASS |
| `strata-inkling2-long-context gpu-3k` | top-1 17/17, failures=0 |
| `Inkling 2 device:` (batch/hybrid/footprint/chunk matrix) | 5/5 PASS |
| `Inkling 2 runtime:` (real model; taps, verify, rewind) | 5/5 PASS |
| `Inkling2 prefix` continuation | 12/12 PASS |
| `Inkling2 prompt snapshot` | 5/5 PASS |
| `Inkling2 batching` | 4/4 PASS |

Host-only suites (no GPU): `Inkling 2 speculation` 7/7, `Inkling2 MTP reference`
6/6, `Inkling 2 prefill span` 4/4.
