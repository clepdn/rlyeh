# Tiered routed-expert cache

`strata_engine` owns a model-neutral residency policy for routed-expert
weights: a partitioned VRAM cache over an exclusive pinned-RAM tier over NVMe
reads. Flint is its first consumer. This page describes the interface a model
runtime uses. The final section covers a second policy for runtimes that can
serve misses in place rather than uploading on demand.

Headers (all in `include/strata/engine/`, implemented in `src/engine/`):

| Header | Owns |
|---|---|
| `expert_record.hpp` | expert identity (`ExpertKeySpace`), per-layer geometry (`ExpertLayerSpec`), record byte layout (`ExpertRecordLayout`), stored sizes of the weight formats (`expert_weight_bytes`) |
| `expert_tiers.hpp` | the policy: `ExpertSlotLru`, `LayerResidentQuota`, `ExpertVramPartition`, `ExpertTierCache`, layout planning, prefill waves, statistics |
| `expert_frequency.hpp` | frequency-scored VRAM residency with bounded asynchronous promotions over immutable backing records |
| `expert_substitution.hpp` | the opt-in approximate routing mode and its rank-replacement rule |

The code is in `strata_engine`, not `src/models/common/`, because it is
residency and placement policy with no model, device or file-format
knowledge, which is what CONTRIBUTING assigns to the engine; `check_layers.py`
keeps model identifiers out of it. It owns only bookkeeping: which key lives in
which slot. The runtime owns the VRAM arena and pinned slots, the streams, the
NVMe reads and every copy a placement names. It is not thread-safe; one
runtime thread drives it.

## Identity, shape and format

- An expert is `(physical layer, expert id)`. `ExpertKeySpace` packs it as
  `layer * stride + expert`, with the stride equal to the widest layer's expert
  count, so layers may have different expert counts. A layer that runs several
  times per token with shared weights keeps one identity: the cache stores
  weights, not executions.
- `ExpertLayerSpec` per physical layer: `experts` (0 for a layer without routed
  experts), `selected` (top-k of one pass), `record_class`, and
  `passes_per_token` (1 unless the layer is part of a looped block).
- A *record* is the contiguous byte image of one expert as it sits in a RAM
  slot and a VRAM slot; the tiers move whole records. `ExpertRecordLayout`
  lists its parts — role (`Gate`, `Up`, fused `GateUp`, `Down`, `Scale`),
  `ExpertWeightFormat`, rows, columns, offset and size — and `validate()`
  checks that a record has either separate gate/up or one fused gate_up, and a
  down projection. Layers whose records share a layout form a record class;
  each class has its own arena and slot indices, so per-layer quantization
  formats with different record sizes do not share slots.
- Per-expert scalars that a kernel takes by value (Flint's per-projection
  global scales, a GGUF `ffn_*_exps.scale` entry) stay in the model's tables,
  indexed by the same `(layer, expert)`. Only scale *tensors* that a kernel
  reads from memory belong in the record, as a `Scale` part.
- `expert_weight_bytes(format, rows, columns)` gives the stored size of BF16,
  F16, F32, NVFP4 (36 bytes per 64), MXFP4, Q8_0, Q4_K, Q5_K and Q6_K
  projections (columns are the contracted dimension) and returns 0 when the
  columns are not whole blocks. Nothing below four bits is representable.

## Policy

`ExpertTierCache::configure(layers, classes, policy)` takes the layer specs, one
`ExpertTierClassConfig` per record class (VRAM slots, RAM slots, optional
explicit layout) and an `ExpertTierPolicy`.

Each class's VRAM arena is split into a resident quota per routed layer and
one streaming LRU shared by the class's layers. `plan_expert_tier_layout`
reserves `max(selected)` streaming slots and splits the rest in proportion to
each layer's weight — `passes_per_token` by default, so a layer read three
times per token gets three shares — capped at the layer's expert count. A
quota's LRU only sees its own layer, so stable experts survive across tokens.
Ranks below `admit_ranks` (default: the quota) may claim a quota slot; lower
ranks stream. A quota eviction demotes its victim to RAM with a D2H copy;
promotion to a quota releases the RAM copy once the upload is enqueued
(`uploaded()`), so quota ∩ RAM = ∅ and the two capacities add up. Streaming
slots are transient and may mirror their RAM copy.

One decode pass:

1. `place_selected(layer, selected, placement, pass)` begins the pass, then
   classifies the rank-ordered experts and reserves every slot:
   `placement.entries[i]` names the VRAM slot, a RAM slot, whether it was a
   VRAM hit, whether it must be read from NVMe (`ssd`) and whether it is a
   quota promotion; `placement.demotions` lists D2H copies to make first.
2. The runtime demotes, reads (synchronizing first if a reused RAM slot is
   still the source of an enqueued upload) and uploads, in that order on its
   compute stream.
3. `uploaded(layer, expert, ram_slot)` for each promotion.

A prefill layer touches its experts with `touch()` (hits are protected),
computes the hits, calls `begin_pass()`, and then places misses in waves:
`plan_expert_waves(misses, layout.resident_admissions(layer), stream_slots,
experts)` sizes them so that only the first wave may claim quota slots and no
wave exceeds what one placement can map. Each wave is `place(layer, experts,
first_rank, placement, extra_protected)` followed by its copies, its
computation and `begin_pass()` before the next wave. `extra_protected` keeps
RAM records that something else (for example a CPU expert worker) is reading
off the eviction path.

`preload_layer()` maps a whole layer for a startup preload (quota first, then
RAM); the caller checks capacity first. `tier()`, `slot_of()`,
`ram_slot_of()`, `quota_resident()` and `ram_resident()` are side-effect-free
queries, for example to build a device residency table. `stats()` counts quota
and stream hits, RAM hits, NVMe reads, admissions, demotions and retention
overrides.

### In-flight protection and looped layers

Everything a pass touched is in flight until the next `begin_pass()`: quota
slots carry a protect flag and streaming slots a pass stamp, so a placement
never hands out a slot that the same pass or prefill wave still needs.

The runtime marks token boundaries with `begin_token()` (a prefill chunk is one
boundary) and passes the pass index to `begin_pass(layer, pass)`. Under
`ExpertLoopRetention::WithinToken` (the default), an expert that a looped layer
used earlier in the current token is *retained* while that layer still has
passes left: quota and stream victims are chosen among non-retained entries
first. Retention never fails a placement; when only retained entries are left
the least recently used one is evicted and counted in
`ExpertTierStats::retention_overrides`. Within one layer's quota this matches
LRU order (the current token's entries are always the most recent); it changes
the streaming LRU, where it evicts entries of layers that have finished their
passes before entries of layers still in the loop. `ExpertLoopRetention::Off`
gives plain LRU. The RAM tier is plain LRU.

### Exactness

Routing is exact unless a model opts into substitution. `place()` either maps
every requested expert or returns false, and the runtime must then fail the
forward (Flint throws); the policy never drops, merges or replaces a route.
Substitution (`ExpertSubstitutionMode::Ssd` or `Vram`) is decided by the model
before placement from `tier()` as it was before the pass placed anything:
`substitute_resident_ranks()` keeps the first `protect_ranks` routes and
replaces a colder lower rank with the best-ranked eligible candidate outside
the selected set; the model then recomputes the route weights with its own
rule. Prompt prefill never substitutes.

### Tuning hooks

- Explicit layouts: pass an `ExpertTierLayout` in `ExpertTierClassConfig` to
  set each layer's quota and `admit_ranks`; `validate_expert_tier_layout`
  rejects layouts that do not cover the arena, give a quota to a layer outside
  the class, exceed a layer's expert count or leave fewer streaming slots than
  one pass selects.
- Planner weights: `plan_expert_tier_layout(slots, layers, class, weights)`.
- `ExpertTierPolicy::loop_retention`.
- Victim selection lives in `LayerResidentQuota::pick` and the
  `ExpertSlotLru::acquire` filter (`SlotVerdict::{Evictable, Retained,
  Pinned}`); a frequency- or prediction-based policy extends those.
- How many VRAM and RAM slots each class gets is the runtime's decision.

## Flint

`flint_expert_layers()` describes Flint as 49 layers, the first two without
routed experts, then 47 layers of 256 experts selecting six, one record class
and one pass per token. `flint_expert_record_layout()` validates the
checkpoint and returns the record: gate, up and down back to back, all BF16
or all NVFP4 (1,769,472 bytes for the NVFP4 GGUF). The runtime plans the
layout once, sizes pinned RAM to what the quotas cannot hold, and uses the
cache for host-path decode, prefill waves (with the CPU-computed experts as
`extra_protected`) and preload. The captured fast decode path keeps its own
device residency table and prefetch pool, built from the cache's queries.

Moving Flint onto the engine changed no placement: a randomized trace
comparison of the previous Flint-only implementation and the engine cache on
Flint's geometry (222,862 placements including prefill waves with pinned keys,
preload and resets) found no difference, and on the NVFP4 GGUF the tier
layout, every expert counter and the greedy output text are identical.
The speed comparison of the two builds under the same settings is pending a
quiet-CPU window (Flint's hybrid decode uses eight CPU threads, so runs that
overlap other builds are not comparable).

## Inkling 2 Mini

Mapping for the `inkling2` GGUF (`Inkling-2-Mini-UD-Q4_K_M`), from its
metadata and tensor table:

| Layers | Spec | Record class and parts | Record bytes |
|---|---|---|---|
| 0–5, 18–19 | 128 experts, top-8, 1 pass | class 0: NVFP4 `GateUp` [2304 × 2304] + NVFP4 `Down` [2304 × 1152] | 2,985,984 + 1,492,992 = 4,478,976 |
| 6–17 | 128 experts, top-8, **3 passes** | class 0 | 4,478,976 |
| 20–23 | 128 experts, top-8, 1 pass | class 1: Q5_K `GateUp` [2304 × 2304] + Q8_0 `Down` [2304 × 1152] | 3,649,536 + 2,820,096 = 6,469,632 |

The NVFP4 layers' `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` (F32, one
per expert) stay in the model's tables. The key space stride is 128. The
runtime splits the VRAM budget between the two classes in proportion to the
bytes each class would read in one uncached token.

Inkling 2 uses the engine's `ExpertFrequencyCache` instead of the synchronous
`ExpertTierCache`. The homes of all expert records are immutable, mapped
pinned host allocations. A miss can be computed in place, so uploading every
miss would consume PCIe bandwidth unnecessarily. Preload gives priority to
looped layers. After each whole decode step or prefill chunk, the runtime
feeds the GPU's actual route IDs into decayed scores. A use on each pass of a
looped block counts separately toward the same expert's score. The policy
fills empty slots, then replaces a resident only if the candidate's score
beats the victim by a margin. A per-forward budget limits background copies.
The runtime removes the victim from the GPU table before overwriting its slot,
and publishes the new resident only when the copy event has completed. It
never needs to evict a record between passes of one forward.
