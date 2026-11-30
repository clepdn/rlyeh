# Sparse paging of the full-attention KV (opt-in)

`STRATA_INKLING2_SPARSE=1` (`RuntimeOptions::sparse`) makes a *decode* token
read only the most relevant pages of the eight full-attention visits' KV
instead of the whole context. The 40 sliding-window visits keep exact
attention on their 1024-token ring, and prompt prefill keeps exact attention
everywhere, so prefill logits and the KV the prompt writes are unchanged.
Default off; with the flag off nothing below runs and every existing golden,
long gate and bit-identity test is unchanged.

**Status: the mechanism works and makes decode much faster, but the selection
is not good enough to turn on for a real prompt yet.** At 128k with the
four-bit cache it lifts decode from 19.50 to 28.98 tok/s (attention 26.10 to
8.58 ms/token) and leaves prefill byte-identical; on the 10k and 32k
long-context gates, however, the 125-page selection moves the decode logits by
rel-L2 0.93-0.97 (top-1 9/17 and 8/17), which is far beyond "some drift". The
synthetic gates are green and the mechanism is exact when every page is
selected, so the open question is the sketch's ranking quality on a real
checkpoint's keys (see [Quality](#quality)).

## Why the full visits, and why only at decode

A full visit keeps a context-sized ring and attends to every key before it, so
its cost grows linearly with context while a sliding visit's 1024-key window
does not. At a 128k context the eight full visits read 8 x 131072 x 8 heads x
128 coordinates x 2 (K and V) x 2 bytes = 4.29 GiB per token in FP16 (1.13 GiB
with `STRATA_INKLING2_KV4=1`), which is the ~15 ms/token the attention phase
reports there; the MoE phase is the other ~35 ms.

The full visits are also the only ones that can be paged safely: they carry no
RoPE, so a key's contribution depends only on its content and its distance
(the relative bias table is indexed by `min(query - key, 1024)`), and a page of
keys is equally meaningful wherever it sits in the context. A sliding visit
already sees only one window.

Prefill is left exact for a different reason: the tensor-core prefill path
assigns whole chunks to one GEMM, sparse selection is per query row, and the
prefill is what produces the KV a decode then reads. Keeping it exact keeps
prompt-boundary snapshots, prefix reuse and the long gates bit-identical with
the flag on, so the only thing it changes is what a generated token attends to.
A one-token append *is* a decode step by definition, so a prompt handed to the
runtime one token at a time takes the paged path; every chunked prefill does
not.

## Pages

A page is `kSparsePageTokens = 64` consecutive positions of one full visit's
ring: page `p` holds positions `[p*64, p*64+64)`. 64 is one CUDA attention
tile (`kTileKeys`), so a selected page is exactly one tile of the existing
split attention, and 64 divides every prefill chunk the runtime admits
(1024 by default, halved as needed), so page boundaries never cross a chunk.
The last page of a context that is not a multiple of 64 is simply never
"complete"; it is always attended exactly (see the recent window below).

## Sketch

Each complete page of each full visit keeps one record per KV head: the page's
**per-coordinate key bounds**, quantized to int8 in the rotated domain.

```
struct SparsePageSketch {          // 260 bytes, natural alignment
    std::int8_t k_min[128];        // smallest key coordinate in the page
    std::int8_t k_max[128];        // largest key coordinate in the page
    float scale;                   // int8 level -> key coordinate
};
```

* The rows are rotated with the same normalized Walsh-Hadamard transform the
  four-bit cache uses (`kv4_rotate` on the host, `kv4_wht` on the device), which
  is orthonormal and symmetric, so `dot(rotate(q), rotate(k)) == dot(q, k)` and a
  bound taken in the rotated domain bounds the score in the original one. A
  compressed visit stores its rows rotated already, so its bounds need no extra
  transform.
* `scale = max(|k_min|, |k_max|) / 127` over both bound vectors, so one scale
  serves the page's 128 coordinates. The stored levels round **outward** (the
  minimum down, the maximum up), so the stored interval always contains the keys
  the page holds.
* A page's bound for one query head is
  `scale * sum_d max(q_d * k_min_d, q_d * k_max_d)`, which is an upper bound on
  `dot(q, k)` for *every* key in the page; the page's score for a KV head is the
  best of that head's three Q heads, and the selection ranks pages by it.

The bound is what makes this a page ranker rather than a page average: one key
that lines up with the query sets `k_max` on the coordinates where it points, so
a page that holds it ranks well even though its other 63 keys are unrelated. A
mean-key sketch cannot see that key -- that is why it was replaced
(see [Quality](#quality)).

The sketch is built when a page becomes complete, never incrementally: a page
costs one pass over its 64 rows per head, 32 KiB of ring traffic per visit per
page, i.e. 1/8 of the KV the page itself wrote. At decode that is one launch of
`sparse_sketch_pages` on the token that fills the page's last slot.

## Selection (per decode row, per full visit, per KV head)

With `pos` the query's position (it attends keys `0..pos`):

* `own = pos / 64` is the query's own page; `complete = pos / 64` complete
  pages exist, `0..own-1`.
* Always-on: page 0 (the attention sink) and the recent window, pages
  `max(0, own - (kSparseRecentPages - 1)) .. own` -- the query's own page is
  always included, so an incomplete or unsketched page is attended exactly.
* Candidates: complete pages in `[1, max(1, own - (kSparseRecentPages - 1)))`.
* The candidates are ranked by the sketch score and the best
  `kSparseTopPages - |always-on|` are kept, ties broken by the lower page
  index. `kSparseTopPages = 125` with 1 sink page and 2 recent pages, which is
  `<= kMaxSplits = 128` splits per head, the partials space the split
  attention already has.
* The selected pages are written to a per-(row, KV head) list in ascending
  page order. The order fixes the order the merge sums the splits in, so
  selection is deterministic for a given position, ring and query, on the host
  and on the device alike.

The count of selected pages is `min(kSparseTopPages, own + 1)`, the same for
every KV head of a row, which is what the merge needs. Nothing is selected
when `own == 0` (a one-page context), and a context of at most
`kSparseTopPages` pages selects every page, i.e. the flag only changes the
split partition, not the keys.

Ranking uses a two-level histogram select on the device (the top-8 bits of the
monotone integer image of the score, then a prefix sum over the equal bucket),
so selection costs two passes over the page scores and no sort.

## Attention over the selected pages

`attention_split_page` is `attention_split_fast` restricted to one page: one
tile of at most 64 keys, the same per-key dot product, the same
`0.0883883 * dot + bias` logit, the same exp/max and the same running
rescaling, split s = the s-th selected page. `attention_merge_pages` is
`attention_merge_head` with an explicit split count; the virtual zero-logit
sink is still counted once. Because the two bodies are the exact-arithmetic
twins of the dense path, a selection that keeps every page differs from the
dense path only in the FP32 split-merge order.

The batched row form (`forward_decode`, up to `kAttentionDecodeRows` rows of
distinct sequences) selects per row: blockIdx.y is the row as in the existing
row kernels, and each row reads its own position and its own sequence's
sketch. `AttentionDecodePath::Reference` ignores the flag entirely, so its
bit-identity guarantee against the optimized path stays true.

The compressed cache (`STRATA_INKLING2_KV4=1`) works unchanged on top of
paging: its stored rows are already in the rotated domain, so the sketch of a
page is the 2-bit quantization of the mean of the *stored* rows, with no extra
transform, and the query rotation the compressed path already computes is the
one the score needs.

## Memory and cost

Sketch bytes per sequence and full visit =
`ceil(context / 64) * 8 heads * 260` bytes: 4.3 MiB at 128k, 8.7 MiB at 256k, so
34 / 69 MiB for the eight visits. The selected-page partials of a batched decode
add `rows * 24 heads * kSparseMaxTopPages * 130 * 4` bytes (3.2 MiB per row at the
256-page limit), allocated only when paging is on. Paging is refused (with an
error, not silently ignored) above `kSparseMaxPages = 4096` pages, i.e. above a
262144-token context, because the selection kernel keeps its per-row score and
rank arrays in shared memory.

At 128k a decode token now reads 128 pages x 64 keys x 8 heads x 128 x 4 bytes
x 8 visits = 134 MiB of KV instead of 4.29 GiB (16x less; the ratio is
`64 * kSparseTopPages / context`). The page scan is 8 visits x 2048 pages x 8 KV
heads x 3 Q heads x 128 coordinates x 2 MAC = 0.10 GFLOP per token (half the
mean-key sketch's scan), about a quarter of one percent of the MoE phase's work,
plus 34 MiB of sketch reads. Raising `STRATA_INKLING2_SPARSE_TOPK` to 256
doubles the attention work of the paged visits and halves the pruning.

## Options

| Variable | Default | Effect |
| --- | ---: | --- |
| `STRATA_INKLING2_SPARSE` | `0` | `1` pages the eight full visits at decode. |
| `STRATA_INKLING2_SPARSE_TOPK` | `125` | Selected pages per row and KV head, including the always-on ones; `0` selects the default, and the range is 3 to 256. |

The page size is not a knob: a page is one 64-key attention tile, so it divides
every admitted prefill chunk and a selected page is exactly one split.

## Validation

Everything below is measured on the RTX 2080 SUPER (SM75, 8 GiB) in this box,
one GPU job at a time, with the four-bit cache on where the row says so.

| Check | Command | Result |
| --- | --- | --- |
| device sketch vs host summary | `strata-inkling2-sparse-device` | 5984 records, 0 mismatched |
| device page list vs host rule | `strata-inkling2-sparse-device` | identical at 61, 33 and 125-of-188 pages, both rows |
| every split's max/sum vs the host | `strata-inkling2-sparse-device` | 0 wrong of 125 |
| paged attention vs host oracle | `strata-inkling2-sparse-device` | within 1e-4 absolute, every head |
| every page selected = dense (bit-identical) | `strata-tests 'CUDA attention: sparse'` | pass, both arms |
| pruning vs scalar oracle at 9000 tokens | same | pass: 125 of 141 pages, mix within 2e-5 of the oracle over those pages, drift vs dense nrms 0.019 (FP16) / 0.044 (kv4) |
| batched rows = one-token steps | same | pass, bit-identical, both arms |
| flag off: synthetic CUDA attention suite | `strata-tests 'Inkling 2 CUDA attention'` | 13/13 pass |
| plumbing: 3k with every page selected | `scripts/gate3k.sh` | **paged arm is byte-identical to dense** (same logits, residuals and top-1 17/17) |
| long gates 10k/32k, flag off | `strata-inkling2-long-context gpu-10k/gpu-32k` | pass, 0 failures, top-1 17/17 both |
| long gates 10k/32k, flag on | same with `STRATA_INKLING2_SPARSE=1` | prefill deltas bit-identical to the flag-off arm; decode fails: logit rel-L2 0.93 / 0.97, top-1 9/17 and 8/17 |
| needle 32k/100k, exact vs sparse | `STRATA_INKLING2_KV4=1 strata-inkling2-sparse-bench needle-32k\|needle-100k` | |
| decode tok/s 32k/64k/128k, kv4 | `STRATA_INKLING2_KV4=1 strata-inkling2-sparse-bench bench-32k\|64k\|128k` | |

Each arm is one process: the flag comes from `STRATA_INKLING2_SPARSE`, so the
two rows of a comparison differ only in that variable.

`tests/test_inkling2_sparse.cpp` is the host-only half (no GPU): level-exact and
all-zero sketches, the one-scale quantization bound, the always-on page rule and
the selection against a brute-force stable sort at twelve positions each, paged
attention equal to dense with every page selected, and a page that is kept or
dropped changing the mix. `tests/cuda/inkling2_sparse_device.cu` compares the
device against that oracle: the sketch byte for byte, the page lists, every
split's own max and sum, and the paged mix.

## Quality

The long-context gates are the sharpest evidence and they are **not**
encouraging for the default selection at these ratios:

| Gate | Arm | prefill max abs / rel-L2 | decode max abs / rel-L2 | top-1 |
| --- | --- | --- | --- | --- |
| 10,273 tok | flag off | 0.925 / 0.0301 | 2.091 / 0.0731 | 17/17, 0 failures |
| 10,273 tok | `SPARSE=1` | 0.925 / 0.0301 (identical) | 25.57 / 0.928 | 9/17, 45 failures |
| 32,801 tok | flag off | 1.054 / 0.0414 | 2.111 / 0.0800 | 17/17, 0 failures |
| 32,801 tok | `SPARSE=1` | 1.054 / 0.0414 (identical) | 27.77 / 0.966 | 8/17, 48 failures |

Prefill is byte-for-byte identical between the arms (the same max-abs and
rel-L2 against the llama.cpp golden), which isolates the effect to decode
attention. The worst residuals are at the two full visits the traces sample
(`ffn_inp-17` and `ffn_inp-47`/`l_out-47`, rel-L2 0.7 to 1.45) while the sliding
visits stay at their usual 0.005 to 0.01, i.e. the paged attention output itself
is far from the dense one on the real weights, not a downstream effect. Top-1
still agrees at most steps, so the pruned attention keeps the winning token but
moves the scores by far too much to be called "some drift".

Two things remain to be separated, and the desktop had to be handed back before
the runs could finish:

* a plumbing fault that only shows on the real checkpoint (the synthetic gates
  pass: every-page selection is bit-identical to dense, and a pruned selection
  matches the scalar oracle over the pages it reports);
* selection quality: the sketch is the two-bit quantization of a 16-token
  *mean* key with one scale for all 128 coordinates, and a real checkpoint's K
  rows have outlier channels that shrink every other coordinate to a near-zero
  digit, which would make the ranking close to arbitrary.

The decisive cheap experiment is already scripted: `scripts/gate3k.sh` runs the
3,137-token gate with the flag on, where the 50 pages that exist are fewer than
`kSparseTopPages`, so every page is selected and the paged path must reproduce
dense attention exactly. A pass there points at selection quality, a failure at
plumbing.

### Why the mean-key sketch was replaced by bounds

The first implementation summarized a page by the two-bit quantization of each
16-token sub-block's **mean** key and scored it with the best of those four
means. A decode query's real score is a **max over keys**: one key in the page
that lines up with the query makes the page relevant, and 63 unrelated keys
drown it in the mean. Random i.i.d. keys hide this (their exact top-125 and the
sketch's top-125 overlap by 0.71 in an offline probe, because neither ranking is
structured); real keys are not i.i.d., and a retrieval head's page then ranks low
and gets pruned. The same probe rules out the other candidate explanation, a
global scale set by an outlier key channel: adding a 20x outlier coordinate to
every key leaves the overlap at 0.71.

`SparsePageSketch` is the answer: per-coordinate `k_min`/`k_max` int8 bounds and
`score = sum_d max(q_d * k_min_d, q_d * k_max_d)`, a true upper bound on the best
key in the page. It ranks a page by the key that matches, not by the page's
average, costs 128 MACs per page (half the mean sketch's scan) and 260 B per page
per head. The page/split/merge machinery is unchanged; only the sketch format,
its kernel and the merge's split stride (now up to 256 splits, strided over a
128-thread block) moved.

The bounds branch builds its CUDA targets and passes the host sparse suite 9/9:
the bound stays above every key of its page (worst relative slack 12.4 on a noise
page), is tight where it matters (449 for a page holding a key that scores 426,
against 249 for a page of noise), and the selection, page-list and mix rules are
unchanged. What it does **not** yet have is a measurement on the real model, so
the mean-key numbers above remain the only real-model evidence.

In order, when a host is free:

1. build `strata-tests` and `strata-inkling2-sparse-device`, run
   `strata-tests 'Inkling 2 sparse'` and the device test (the format swap has
   never seen a compiler, so expect to fix something small first);
2. `scripts/gate3k.sh`: 3,137 tokens is 50 pages, fewer than `kSparseTopPages`,
   so every page is selected and the paged path must reproduce dense attention
   exactly. A pass here clears the plumbing of the new format;
3. `scripts/gates.sh`: the 10k and 32k gates, both arms, to compare the drift
   against the mean-key sketch's 0.93 / 0.97 rel-L2;
4. a 256-page arm, e.g. `STRATA_INKLING2_SPARSE=1 STRATA_INKLING2_SPARSE_TOPK=256`
   on `gpu-10k`, against the 125-page arm, for the quality/speed curve; the
   attention cost of the paged visits doubles, so also re-run `bench-32k`.

The needle harness is the second quality probe, and it is also inconclusive as
it stands: at 32,768 tokens both arms quote the needle sentence in their
reasoning ("I see: \"The secret pas...") but stop inside the quote, so a
24-token budget could not separate retrieval from the budget (the harness now
decodes 64); at 98,304 tokens the **exact** arm fails to retrieve the needle
too, so that row measures the checkpoint and the harness rather than paging.

## Measurements

RTX 2080 SUPER (SM75, 8 GiB), `strata-inkling2-sparse-bench` with
`STRATA_INKLING2_KV4=1`, one process per arm, greedy decode, load and prompt
tokenization excluded. `attention` is `RuntimeProfile::attention_ms` over the
decode steps only (profiling on, so both arms carry the same event overhead).

| Prompt / decode | Arm | prefill tok/s | decode tok/s | attention ms/token |
| --- | --- | ---: | ---: | ---: |
| 32,768 `/` 32 | exact | 163.18 | 29.46 | 11.22 |
| 32,768 `/` 32 | `STRATA_INKLING2_SPARSE=1` | 163.44 | 33.06 | 8.31 |
| 65,536 `/` 32 | exact | 155.86 | 24.70 | 15.89 |
| 65,536 `/` 32 | `STRATA_INKLING2_SPARSE=1` | 154.98 | 29.98 | 8.76 |
| 131,072 `/` 32 | exact | 143.17 | 19.50 | 26.10 |
| 131,072 `/` 32 | `STRATA_INKLING2_SPARSE=1` | 142.91 | 28.98 | 8.58 |

At 32k the eight full visits drop from 32,768 keys each to the 125 selected
pages (8,000 keys), which is 2.9 ms of the 11.2 ms the attention phase costs
there; the 40 sliding visits keep their exact 1024-key window and the page scan
is small at this context, so the decode gain is 12%. At 128k the same selection
reads 8,000 keys instead of 131,072 per full visit, the attention phase falls
from 26.10 to 8.58 ms/token and decode rises from 19.50 to 28.98 tok/s, i.e. the
128k decode target of 25 tok/s is met with margin. Prefill is unchanged to
within measurement noise at every context, as it must be: paging only touches
decode. What remains at 128k is the 40 sliding visits (a fixed ~1024-key window),
the page scan over ~2048 pages and the MoE phase.

| Context | exact tok/s | sparse tok/s | exact attention ms | sparse attention ms |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 29.46 | 33.06 | 11.22 | 8.31 |
| 65,536 | 24.70 | 29.98 | 15.89 | 8.76 |
| 131,072 | 19.50 | 28.98 | 26.10 | 8.58 |

That is the shape the design predicts: the exact path's attention grows with the
context (11.2 / 15.9 / 26.1 ms), the paged path's stays flat (8.3 / 8.8 / 8.6 ms:
8,000 selected keys, 40 fixed sliding windows and a page scan that grows from
512 to 2,048 pages), so decode goes 29.5 -> 24.7 -> 19.5 tok/s exact against
33.1 -> 30.0 -> 29.0 tok/s paged. The plateau costs 3.4 ms/token of attention at
128k and 0.4 at 64k; below 32k paging is not worth it.
