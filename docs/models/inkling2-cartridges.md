# Inkling 2 KV cartridges

A **cartridge** is the precomputed attention state of a span of text, stored on
disk and pasted into a live sequence at an arbitrary position. A coding agent
re-reads the same files at different offsets in a conversation; the exact-prefix
reuse in [inkling2.md](inkling2.md) only helps when the new prompt extends
everything the sequence consumed, and a prompt-boundary snapshot only helps when
the new prompt extends the previous *prompt*. A cartridge helps when a file
appears again, anywhere, in a different conversation, or in a different turn of
the same one:

```
turn 1: [system][user: fix X][tool: src/a.cpp (4120 tok)][assistant ...]
turn 7: [system][user: and Y?][tool: src/b.cpp][tool: src/a.cpp (4120 tok)][user: ...]
                                                 ^^^^^^^^^^^^^^^^^^^ paste, do not prefill
```

Nothing is read, written or harvested unless `STRATA_INKLING2_CARTRIDGES` names a
directory: the feature is opt-in, default off, and a request served without it
takes exactly the path it took before. `STRATA_INKLING2_CARTRIDGES=<directory>` on
`strata-server` / `strata-chat` (a directory that is named also *grows*: the
server cuts the spans it had to prefill into cartridges, bounded by
`STRATA_INKLING2_CARTRIDGE_CACHE_GIB`), `--dir <directory>` on the cartridge
tool.
Mounted state is an approximation of a full prefill, not a substitute for one;
"Exactness and the seam" below says exactly where it stops being exact.

## Why this model allows it

- The eight full-attention visits store their K/V **after** the norm and the
  dynamic taps, and they have **no RoPE**: a stored row is a function of the
  token's hidden state only, not of its position. Rows therefore keep their
  meaning when the span moves from offset 4096 to offset 20480.
- The 40 sliding-window visits keep a 1024-token ring, so a span's sliding
  state is local. Only the last 1024 tokens of a span can ever be read by a
  later token; the ring needed at the mount point is a 1024-row window,
  independent of the span's length.
- Everything else a forward carries across tokens is per visit and bounded:
  a width-4 short conv over `[2*1024 + 2304]` channels in each attention visit,
  and a width-4 post conv over the 2304 FFN channels in each visit. Loop
  messages, residual banks, rank buffers and the MoE workspace are **scratch
  inside one forward** (`Inkling2Runtime::save_sequence` is exactly the set of
  state that survives a call), so a pasted state plus a live continuation is a
  complete starting point.

## What a cartridge stores

`include/strata/models/inkling2/inkling2_cartridge.hpp` owns the layout: plain
little-endian bytes, no compression, 4 KiB-aligned sections, so a cartridge is
inspectable with `od` and a reader is a hundred lines. Every section offset and
length is in the header, and the header records the build chunk only for
provenance -- the layout does not depend on it (see "Mount semantics").

| Section | Size | Notes |
| --- | --- | --- |
| Header | 256 B | magic `STRK`, version, flags (`kv4`, `rings`, `sink_prefix`), geometry (48 visits, 8 full, 40 sliding, 8 kv heads, 128 head size, 1024 window), span token count, token hash, state size, build chunk and sink-prefix length (provenance only), source name |
| Tokens | 4 B x n | The exact token ids of the span. Matching is done on these, never on text. |
| Full rows | 8 x n x 4096 B (FP16) or 8 x n x 8 x 72 B (`kv4`) | Per visit, all K rows then all V rows, oldest first |
| Sliding window | 40 x W x 4096 B, `W = min(n, 1024)` | Per visit, all K rows then all V rows, **oldest to newest**; omitted with `no_rings` |
| Attention short conv | 48 x 52224 B | `[2*1024 + 2304][3]` floats per visit (13056), exactly the device layout |
| FFN post conv | 48 x 27648 B | `[2304][3]` floats per visit (6912) |

The fixed part (window plus the two conv histories) is 163.8 MiB, and a span of
`n` tokens adds 32 KiB/token (9 KiB/token with `STRATA_INKLING2_KV4`):

| Span | rings, FP16 | rings, kv4 | rows only (FP16) |
| ---: | ---: | ---: | ---: |
| 1,024 tok | 196 MiB | 173 MiB | 36 MiB |
| 4,096 tok | 292 MiB | 200 MiB | 132 MiB |
| 32,768 tok | 1.16 GiB | 452 MiB | 1.03 GiB |

Rows-only (`rings` clear) drops the sliding window and the two conv histories: the mount is then
only valid when at least 1024 tokens are prefilled after it (the planner enforces
this), because the sliding rings are rebuilt by that text. Until then those
visits see the prefix's rows, and the width-4 convs keep the prefix's three taps
for the first three appended tokens — a much shorter error than the window's and
one that disappears after three tokens. It is the same
trade as erisinky's "multi-file SWA collapse", except that they can skip the
window for free when another file follows while we must also accept that the
first tokens after the mount see a short/half-built window.

## Mount semantics

`Inkling2Runtime::mount_cartridge(state, length, at)` places a cartridge of
`length` tokens at position `at` of a slot whose live prefix is already consumed
(`position() == at`), and leaves the slot at `at + length` with logits
invalidated. It is the only operation a cartridge adds to the runtime; the rest
of the serving path is unchanged.

- **Full visits.** Cartridge row `j` belongs to position `at + j`, and the ring
  slot for a position `p` is `p % context`, so the rows go to slots
  `at .. at+length-1` with no wrap (the planner guarantees
  `at + length <= context`). That is one host-to-device copy per visit (two
  with `kv4`, K and V).
- **Sliding visits.** The cartridge window is ordered by *age*, oldest first,
  not by slot, because the device ring has `min(context, 1024 + chunk - 1)` slots
  and the chunk is admitted per machine (it may be halved at load for VRAM).
  Window entry `d = 0..W-1` (`W = min(length, 1024)`) is the row of position
  `length - W + d`, and after the mount that row must sit at slot
  `(at + length - W + d) % slots`. In slot order that is one or two contiguous
  runs, so a mount is at most four copies per visit and is **independent of the
  build machine's chunk**. Storing the window age-ordered is what makes a
  cartridge portable between a 1024-token build and a 512-token runtime.
- **Conv histories.** Copied verbatim: a width-4 conv's state is the last three
  taps of each channel, which is position-independent.
- **Positions.** Every visit's device position counter is set to `at + length`,
  the host counters too. The kernel masks reads by distance, so rows the mount
  does not write (positions at+length-1024 .. at-1 in a sliding visit, if the
  prefix is shorter than the window) are never read.
- **Position, and why the mount does not add any.** A full visit scales its
  query by `tau = 1 + 0.1*log(max(1, (p+1)/8192))`
  (`inkling2_attn_prepare.inc.cuh`), a function of the *query's* absolute
  position, and its relative bias is a function of distance only. A mounted
  row stores K/V, never a query, so the queries that read it are the live ones
  and carry exactly the `tau` the reference run would have used: **mounting at a
  far position changes nothing by itself**. What the stored rows do carry is the
  effect of the position and the prefix they were *packed* with, through the
  forward that produced them. That is why `compare --condition` (same prefix,
  same pack position) is nearly exact while a standalone cartridge is not, and
  why the position effect cannot be measured separately from the prefix: the two
  are the same thing seen through the packer.
- **Logits.** A mount consumes state but computes no output, so `logits()` is
  invalid afterwards, exactly as after `restore_sequence`. The planner always
  ends a prompt with a plain (prefilled) segment so the request has logits.

A mount is not free: it is a host-to-device copy of the cartridge's state
(196 MiB for a 1k-token span) plus the disk read. On the RTX 2080 SUPER that is
~25 ms of PCIe plus 0-200 ms of disk, against the 6.8-8.4 s that the same 1024
tokens take to prefill (150 tok/s at 1k, 122 tok/s at 32k in inkling2.md). The
first mount of a file pays the disk read; later ones are page-cache hits.

## Exactness and the seam

Mounting the cartridges that make up *the whole prefix* is bit-exact: the rows,
the window and the conv histories are the ones the same prefill would have
written, so the next token's logits equal a full prefill's bit for bit. That is
the regression test (`tests/test_inkling2_cartridge.cpp`, mount at 0 against
`restore_sequence`, and against a plain prefill on the device).

Any other mount is approximate, for three reasons, in decreasing order of
importance:

1. **Every pasted full row was computed with a different prefix.** A file
   packed alone had a synthetic prefix; in context it has the system prompt and
   the conversation. Attention sinks move, so the hidden state at the file's
   first tokens differs, and those rows differ. This is exactly the divergence
   erisinky measures as "blind stitch" and why they pack behind a 16-token
   canonical sink prefix and strip it (`--sink-prefix` here, default on for the
   tool: the prefix is the chat template's own system frame, tokenized, and its
   rows are dropped by the packer). Their offline sink strip halved blind
   multi-file stitch KL, 0.029 -> 0.015.
2. **The sliding window inherits the same prefix** for the rows nearest the
   span's start, but only the last 1024 rows are ever read, and those are the
   ones packed with the longest in-span context. So this matters less than
   (1); with `no_rings` it disappears after 1024 live tokens.
3. **The seam itself.** A mount writes rows but consumes no token, so the
   following live tokens see a history whose origin is the pack-time prefix
   rather than the real one. erisinky's answer is *no* seam recomputation:
   refreshing 16 tokens at each boundary made their KL worse (0.032 -> 0.046).
   We keep the same default (`seam = 0`) and expose the alternative as
   `--seam S` at pack time, which simply builds the cartridge `S` tokens short:
   the last `S` tokens are prefilled live, which is the only way to make them
   exact. `S >= 1024` also rebuilds the sliding window, which is why
   `no_rings` requires it.

What the approximation costs is measured, not assumed; the acceptance gates in
"Measurement" are the ones this work must meet before the flag is recommended.

## Building

```
strata-inkling2-cartridge pack --model Inkl.gguf --file src/a.cpp --out carts/ \
    [--context 32768] [--chunk 1024] [--kv4] [--rings] [--seam S] [--sink-prefix none]
strata-inkling2-cartridge pack-repo --model Inkl.gguf --repo src --out carts/ [--reads N] [--rings]
strata-inkling2-cartridge inspect carts/<id>.cart
strata-inkling2-cartridge plan --model Inkl.gguf --dir carts --prompt-file prompt.txt
strata-inkling2-cartridge verify --model Inkl.gguf [--tokens N] [--rows-only] [--split K]
strata-inkling2-cartridge compare --model Inkl.gguf --dir carts --prompt-file prompt.txt [--condition]
strata-inkling2-cartridge qa --model Inkl.gguf --dir carts --prompt-file prompt.txt --expect WORD
strata-inkling2-cartridge bench --model Inkl.gguf --dir carts --repo src --context 8192|32768 [--reads N]
```

`pack` loads the runtime, resets it, prefills `[sink prefix + span tokens]` in
chunks, saves the state at `position = prefix + n`, and writes the cartridge
with a content key, `id = hex(fnv1a64(token ids))`, and the file name
`<id>.cart`; the header keeps the source path for humans. Two cartridges with
the same token ids are interchangeable by construction, so the key is over
tokens, not text:
that is what makes a re-indented or line-numbered rendering of the same file a
*hit* when the newlines differ inside the tokenizer's merges and a *miss* when
they do not, with no silent substitution either way.

The packer's `--sink-prefix` is not decoration: with `none`, token 0 of the
span becomes a spurious attention sink in the middle of the prompt. The default
`auto` renders the chat template's system frame (the same bytes every request
starts with) and stores its token count in the header only for provenance.

## Serving

`src/models/inkling2/inkling2_cartridge.cpp` holds the host side: the file
format, the index and the planner, with no CUDA in them so
`tests/test_inkling2_cartridge.cpp` runs on any build.

1. **Index.** At initialize the executor loads every `*.cart` in the directory:
   header and token array only (16-40 KiB per cartridge). A cartridge whose
   geometry does not match the runtime (`kv4` disagreement, more tokens than
   the context) is ignored with a warning; its state is never read.
2. **Match.** The planner walks the prompt's token ids and, at each position,
   tries the cartridges whose first four tokens hash to the same bucket,
   verifying the full span, longest first. It takes the **leftmost-longest**
   match of at least `--cartridge-min-tokens` (default 512) tokens that the
   context and the rebuild rule allow, and repeats; a longest match that cannot
   be used does not hide a shorter usable one. Matches are on tokens, so the
   harness's framing (line numbers, fences, JSON escaping) is either present in
   the cartridge or not — never half-matched. The tokenizer encodes the text
   after a control token as its own byte segment, so a file packed behind the
   tool frame's `<|content_text|>` tokenizes exactly as it does inside a
   request: the frame is what makes a byte-identical match possible at all.
3. **Plan.** The result is a list of `Plain[a,b)` and `Mount(i at at)` segments.
   A mount needs `position() == at`; a plain run is one `append`. Two cartridges
   may abut (one mount ends exactly where the next begins) and the same
   cartridge may be mounted twice in one prompt. The plan is only applied when
   the *last* segment is plain and non-empty, so the request has logits at its
   final position; otherwise the last mount is demoted to plain.
4. **Interaction with reuse.** The live-sequence prefix (exact extension) and
   the prompt-boundary snapshot are tried first, exactly as today, because both
   are exact. Cartridges are planned only over the part of the prompt that is
   still to be prefilled: `plan(prompt, from = reused)`. A snapshot restore
   therefore composes with cartridges; a full reset starts from 0.
5. **Batching.** `--batch-slots > 1` does not mount cartridges yet: the
   scheduler's per-slot ledger and per-slot snapshots would need per-slot
   cartridge reads inside the generation thread. A batch slot falls back to
   plain prefill, and the request reports no cartridge tokens.
6. **Harvesting.** A request that prefills a span a cartridge should have
   covered builds one itself, because the state is already on the device: when
   the plan leaves a user or tool body of at least
   `STRATA_INKLING2_CARTRIDGE_HARVEST_MIN_TOKENS` (1024) tokens to be prefilled,
   the plain run is split at the body's end, `save_cartridge` copies that span
   out, and the file joins the live index — a later request that repeats the
   body mounts it, with no restart. One device-to-host copy (32 KiB/token, plus
   the 163.8 MiB fixed part when `STRATA_INKLING2_CARTRIDGE_RINGS=1`) is the
   whole cost; nothing is recomputed. The directory is bounded by
   `STRATA_INKLING2_CARTRIDGE_CACHE_GIB` (4 by default whenever the directory is
   named; `0` keeps it read-only) and evicts the least recently *mounted* file,
   by mtime, so the order survives a restart. A harvest that cannot be written
   is never an error for the request that produced it.
7. **Reporting.** `GenerationMetrics::cartridge_tokens` is the mounted count and
   `prefill_tokens` excludes it, so the HTTP `usage.cache_n` keeps its meaning
   (exact reuse) while a request that mounted a span reports less prefill. The
   executor logs `[inkling2] cartridges: N prompt tokens mounted, M prefilled`
   for each such request, and `plan` prints what a prompt would mount without
   loading the checkpoint's weights.

## Prior art and what does not transfer

The design is adapted from erisinky / `inkling-ikv` (GPL-3.0, read-only here;
no code or comments are copied):

| Their finding | Transfers? |
| --- | --- |
| Zero-RoPE full layers let a file's K/V mount at any offset; 40/48 SWA layers restrict only the trailing 1024 tokens | Yes, and it is the whole basis of this file |
| Offline BOS-sink strip halves blind stitch KL (0.029 -> 0.015) | Yes, `--sink-prefix` |
| Seam recomputation (16 tokens) hurt: KL 0.032 -> 0.046 | Yes, `seam = 0` default; our `--seam` is a truncation, not a refresh |
| Multi-file stitching mounts SWA for only the last file | Partly: `no_rings` + `>= 1024` following tokens |
| Blind stitch quality: 14/15 on a 34.4K real-codebase multi-hop set at 29.7x TTFT; 0% diff paste 95/96 argmax, mean KL 0.0081; mid-file `sed` slice KL 0.020, 16/16 argmax | These are the thresholds we adopt for our own gates |
| 4-bit / 3-bit rotated KV codecs, 64-token pages, 4 KiB alignment, `F_NOCACHE`, page sketches, sparse paging, line->page slicing, background idle packing, cross-file KV dedup | Not in this cut. rlyeh already has an opt-in 4-bit KV (`STRATA_INKLING2_KV4`) which the cartridge format carries as-is; slicing and sparse paging are later work |
| Content hashing over the exact bytes in the request, framing versioned in the key | Yes: the key is over tokens, which subsumes framing |

## Measurement

`strata-inkling2-cartridge` is the harness; each command is one model load, run
through `tools/modelrun flock /tmp/rlyeh-gpu.lock`. Everything below is on the
RTX 2080 SUPER (SM75), 1024-token chunks.

1. **Machinery (`verify`).** Prefill `T` deterministic tokens, save a cartridge
   at the same position, reset, mount at 0, and compare the *whole sequence
   state* byte for byte plus the next token's logits. No prefix divergence and
   no partition difference is involved, so any difference is a mount bug. The
   same command with `--split K` prefills the same tokens as two appends and no
   cartridge at all: that row is the partition's own noise floor, the thing a
   mounted run cannot avoid when the tokens after the mount fall on different
   pages.
2. **Blind stitch (`compare`).** `[prefix][span][suffix]` computed twice: as a
   full prefill, and as `prefill prefix` + `mount span` + `prefill suffix`.
   Reports max-abs, relative L2, top-1 agreement and mean KL over the top 64
   logits, over the prompt position and 16 teacher-forced decode steps.
   `--condition` adds a cartridge cut from the prompt's own prefix and mounted
   where it was cut, and prints how many bytes of the state at the boundary
   differ from the prefill it was cut from. That row is the mount alone.
3. **Time to first token (`bench`).** An agent-shaped conversation over real
   files from `src/`: system frame, tool results, a question, flag off against
   flag on. `pack-repo` builds the cartridges for exactly the files `bench`
   reads, in one model load.
4. **Factual recall (`qa`).** Greedy answers to a question whose answer is a
   constant in the mounted file, from the full prefill and from the mounted
   prompt, plus the token agreement between the two.

The reference envelope is erisinky's: mean KL 0.015 for blind multi-file
stitching, 0.0081 for a 0%-diff paste with 95/96 argmax. A broken key or a wrong
ring row is O(1), so the gates separate sharply.

### Measured

Pending rows are marked. "Prefill row" is the last prompt position's logits;
the rest are 16 teacher-forced decode steps on the same inputs.

| Case | Mount | Prefill | `max abs` | rel-L2 | mean-KL(top64) | top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verify`, mount at the position the cartridge was cut from (900 tokens) | same position | - | 0 | 0 | 0 | same |
| mid-prompt, 8778-token prompt, 3336 tokens after the mount | 2433 tok at 3009 | 51.3 s -> 38.3 s (1.3x) | 9.18 | 0.29 | 0.096 (prefill row 0.032) | 16/17 |
| the same prompt, cartridge cut from the prompt's own prefix | 2433 tok at 3009 | 51.3 s -> 38.3 s | 1.83 | 0.038 | 0.0032 (prefill row 0.0008) | 16/17 |
| re-read then ask, 5493-token prompt, 51 tokens after the mount | 2433 tok at 3009 | 32.4 s -> 19.0 s (1.7x) | 15.8 | 0.52 | 0.259 (prefill row 0.0373) | 16/17 |
| the same prompt, cartridge cut from the prompt's own prefix | 2433 tok at 3009 | 32.4 s -> 19.0 s | 2.68 | 0.061 | 0.0109 (prefill row 0.000112) | 17/17 |
| `qa` on that prompt: "72 bytes, one scale per 4 groups" | 2433 tok | - | - | - | - | both answer `72 bytes, 4 groups` |
| agent re-read over `src/` (8948-token prompt, 5 cartridges, rows only) | 5033 tok at 2565 | 52.5 s -> 24.1 s (2.2x) | 6.19 | 0.14 | 0.021 (prefill row 0.017) | 17/17 |
| 32k re-read, 31229-token prompt, 17866-token span, question after | 17866 tok at 13342 | 188.5 s -> 81.9 s (2.3x) | 11.9 | 0.26 | 0.723 (prefill row 0.129) | 15/17 |
| the same, packed with `--seam 1024` (16842-token cartridge) | 16842 tok at 13342 | 189.5 s -> 87.7 s (2.2x) | 10.3 | 0.24 | 0.622 (prefill row 0.0519) | 15/17 |
| the same prompt, cartridge cut from the prompt's own prefix | 17866 tok at 13342 | 188.5 s -> 81.9 s | 0.713 | 0.0118 | 0.000162 (prefill row 5.2e-8) | 17/17 |

`verify` is the machinery gate: a cartridge mounted at the position it was cut
from produces the *bit-identical* next token, which is the only state that
matters — a byte-wise comparison of the whole state buffer also reports the
ring slots no query can read, and the device never clears those, so they hold
whatever the previous run left there. The two mid-prompt and two re-read rows
are the same measurement with and without the prefix, and they say the mount
contributes partition noise (KL 1e-4 at the prompt position, 17/17 top-1) while
the prefix contributes the rest. Note that the re-read row's *decode* steps are
worse than its prefill row even though only 51 tokens separate the mount from
the question: sixteen teacher-forced steps of a slightly different state
accumulate, and one of the seventeen positions flips its argmax.

The last row is the shape the feature is for: five files read into one prompt,
of which only the first has 1024 tokens after it, so the multi-file collapse
applies exactly as designed — 5033 of 8948 prompt tokens came from disk
(157 MiB) in 24.1 s instead of 52.5 s of forward, and every teacher-forced
position kept its argmax.

The 32k pair is the same experiment at the size the feature is worth most, and
it says what the cost table hides: the approximation grows with the **span**,
not with the prompt. All 17,866 rows were packed behind a 21-token frame, so
every one of them, and with them the last 1024 rows the question actually
reads, was computed against a prefix the prompt does not have. Measured at the
prompt position that is KL 0.129 against 0.037 for a 2,433-token span, with
top-1 15/17 instead of 16/17 — while the mount's own share of the error stays
where it was on the small spans (KL 5e-8 at the prompt position when the same
rows are cut from the prompt's own prefix, 17/17). Time to first token scales
with the prompt instead, which is why this run is 2.3x.

The seam row is that experiment: `--seam 1024` stores 16,842 rows instead of
17,866 and prefills the last 1024 live, which costs 6 s of the 82 and cuts the
prompt-position KL by 60% (0.129 -> 0.052) and the worst decode step by 14%
(0.723 -> 0.622). It does **not** make a 17.8k-token span trustworthy: the two
argmax flips stay, because the rows behind the seam — the state the answer is
built on — are still the ones packed against a 21-token prefix. So `pack`
defaults the seam to 1024 for spans above 8192 tokens (`--seam 0` disables it,
and the harvest path applies the same rule), the gain is free enough to take,
and the real advice for very large spans is to cut them into file- or
function-sized cartridges instead.

The harness above is the offline path. The served path was checked end to end
against the real checkpoint: a server started with
`STRATA_INKLING2_CARTRIDGES=/tmp/cart-http/carts` and a 2 GiB budget answered a
request whose tool body is 2433 tokens (2493 prompt tokens, 17.0 s) and logged
`harvested 1 spans, 1 in the directory (76.03 MiB of 2.00 GiB)`; the next request
repeated that body with 2500 tokens after it (5787 prompt tokens, 22.8 s) and
logged `2433 prompt tokens mounted, 3354 prefilled`, ending with two files,
178.9 MiB, in the directory. So the server builds its own cache, the index is
live, and the mount happens without a restart.

`qa` is the check that is not a logit metric: both paths answer the question —
`72 bytes, 4 groups` — while their greedy continuations agree for only 6 of 48
tokens after that, which is what an approximation with KL 1e-4 at the decision
point looks like once the model starts paraphrasing.

The two mid-prompt rows split the error into its two causes. A cartridge cut
from the prompt's own prefix leaves the mount machinery as the only difference:
KL 0.0008 at the prompt position, 1.83 absolute in the long tail (200k logits),
which is what recomputing the 3336 tokens after the mount in shifted pages
costs. The standalone row adds prefix conditioning on top: KL 0.032 at the
prompt position and 0.096 across the decode steps. That is 20x the reference
work's 0.015, and the difference is the shape of the prompt: they mount the
re-read file at the end of the conversation, while this row leaves 3336 tokens
of context to be prefilled over a span whose rows came from a different prefix.
The fifth row is the same file placed immediately before the question, which is
what a coding agent's re-read actually looks like.

### What the prefix costs, in the model's own terms

There is one approximation, not two: the span's rows were computed after a
21-token frame at the packer's position instead of the real prefix at the mount
position. Both halves — the prefix and the absolute position — enter only
through the forward that produced those rows (`tau` and the pack-time context),
never through the mount, because a query is always the live one. So the size of
the effect is set by three knobs, none of which is the mount offset:

- which prefix the packer uses (`--sink-prefix`; the tool frame by default,
  whose `<|content_text|>` also makes the file's tokenization match a request's),
- how much context follows the mount, since the error is carried forward by
  every token prefilled after it (the mid-prompt row above has 3336 of them and
  the re-read row has 51),
- `--seam S`, which builds the cartridge `S` tokens short so the last `S` are
  prefilled live and cannot be wrong.

`verify` isolates the machinery (no prefix, no partition), and
`compare --condition` isolates the mount (same prefix, same position): it leaves
only the noise of recomputing the tokens after the mount in different pages.

## Limits

- Mounted state is approximate; a request that must be exact must not use the
  directory (`STRATA_INKLING2_CARTRIDGES=""`), and the planner refuses to mount
  spans under `--cartridge-min-tokens`.
- Cartridges are disk-hungry (196 MiB for a 1k-token span in FP16 state mode);
  a repo-sized set belongs in `no_rings` mode or with `kv4`. The server's own
  directory defaults to a 4 GiB budget and evicts by mtime, so this bounds
  itself; `STRATA_INKLING2_CARTRIDGE_CACHE_GIB=0` makes it read-only.
- A harvested span is exact for the request that built it and drifts like any
  other cartridge when a *different* prompt repeats it; `STRATA_INKLING2_CARTRIDGE_SEAM`
  (1024) cuts the last tokens off long harvested spans for the same reason the
  packer does.
- No partial spans yet: a `sed` range, a truncated file, or a file whose
  rendering differs from the cartridge is a miss, not a splice. The format
  reserves a per-1024-row anchor table for it (each row's token offset is
  already implicit in the layout), and the device mount already works at any
  `at`, so slicing is a host-side planner change rather than a format change.
- One mount is one 196 MiB H2D copy; many small mounts in one prompt are worse
  than prefilling. The planner charges each mount the copy and prefers longer
  spans (it never mounts a span it could not also take as plain, of course;
  `min_tokens` is the knob).
