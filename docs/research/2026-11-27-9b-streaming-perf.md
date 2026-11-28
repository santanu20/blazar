# 9B streaming performance: measurement, attribution, and the demand-first routing plan

Date: 2026-11-27
Scope: chat streaming on an 8 GiB discrete card (RTX 4070 Laptop, 8188 MiB), two 9B Q4_K_M
models, `llama.cpp` lanes. Direct engine vs Blazar gateway vs Blazar adaptive profile.

Method: `scripts/bench_matrix.py`, providers `direct blazar blazar-matched`, concurrency
1/2/4, perf-only skips. Artifacts: `bench-artifacts/20261127-9b-streaming/` (one
directory per model; `cells.jsonl` is append-only, last row per key wins, and every Blazar
cell records the child's `child_argv`).

## 1. Measurement

Decode tokens/s at concurrency 1 unless stated. "sys" = summed decode rate.

| Lane | qwen3.5-9b | sensenova-loop-9b |
|---|---|---|
| direct engine, `-np 1` | 41.0 | 22.8 |
| Blazar, slots pinned to the stream count (matched) | 40.0 | 22.6 |
| Blazar adaptive profile (default) | **23.7** | **3.1** |
| ollama reference | 26.7 | not installed |

Gateway overhead against direct, single stream: decode 2.4% (qwen), 0.9% (sensenova);
TTFT +2 ms / -1 ms. Greedy parity 20/20 exact on every lane for both models.

Concurrency sweep, summed decode:

| Streams | qwen direct | qwen matched | qwen adaptive | sensenova direct | sensenova matched | sensenova adaptive |
|---|---|---|---|---|---|---|
| 1 | 122 | 126.5 | 73 | 22.8 | 21.6 | 3.2 |
| 2 | 228 | 225.8 | 139 | 45 | 39.6 | 5.1 |
| 4 | 418.8 | 391.4 | 242.5 | 192 | 180 | 29.8 |

ITL p99 at 4 streams: qwen direct 55.5 ms, matched 73.8 ms, adaptive 122 ms.

### Environment disclosures

- 966 MiB of VRAM was held by an unrelated process for the whole campaign (free 6843 MiB).
  Same for every lane, so the comparison holds; absolute numbers are not an empty-card figure.
- `validate.py`'s host floor (model x 1.25 + 1024 MiB = 7731 MiB) exceeded this machine's
  available RAM. `BLAZAR_VALIDATE_MEM_FLOOR_MIB` was set to 6800 then 5300 for the run;
  recorded in each model directory's `mem-floor-receipt.txt`.
- Another session ran `cargo check` on the same machine during the campaign (host RAM dips).
- sensenova: the ollama reference lanes are not applicable (model not installed there); the
  gateway greedy-parity cell was not re-run after the Phase 0 rebuild (it was CPU-bound on the
  adaptive shape at 1275% CPU, GPU 1%); its first-pass receipt (20/20 exact) stands.

## 2. Attribution

The adaptive child's argv (qwen; sensenova is the same shape):

```
--ctx-size 65536 --cache-type-k q4_0 --cache-type-v q4_0 -np 4
--spec-type ngram-simple --cache-ram 6388 --kv-unified --load-mode mlock
```

The matched child:

```
--ctx-size 16384 -np 1 --cache-ram 4102 --no-kv-unified --load-mode mlock
```

- At 4 streams both lanes run `-np 4` with n-gram speculation; the only deltas are unified
  KV + 65536 ctx + cache-ram. Result 75.7 vs 120.4 t/s: the layout costs 37%.
- At 1 stream the three idle slots cost the rest (23.9 vs 41.0).
- n-gram speculation is on both lanes and is not the differentiator.
- sensenova: GPU peak 6940 MiB against ~7222 MiB free, prefill 240 t/s vs 817, ITL 322 ms.
  The engine spilled part of the 64k unified KV pool to host memory. Matched, seconds
  later on the same card: 22.6 t/s.

### Why the adaptive profile builds that shape

| # | Rule | Location | Effect |
|---|---|---|---|
| 1 | `--kv-unified` is on by default when the engine supports it | `crates/blazar-core/src/profile.rs` section 12b | on |
| 2 | unified pool => `kv_pool_relocatable` | `profile.rs` `kv_pool_relocatable` | disables rule 3's VRAM term |
| 3 | `auto_slots_capacity` treats host relocation as free capacity | `profile.rs` `auto_slots_capacity` | VRAM term unbounded; slots = min(cap 8, train, host RAM) |
| 4 | auto slots multiply ctx | `profile.rs` `resolve_slots` | total ctx = slots x per-slot = 4 x 16384 |
| 5 | KV grade demotes to fit the chosen shape | `profile.rs` section 6 | q4_0 instead of q8_0 |
| 6 | overflow pool kept with an info log | `profile.rs` section 2b | relocation accepted as benign |
| 7 | adaptive slots growth is inert when spawn already emitted `-np 4` | `crates/blazar-runtime/src/supervisor.rs` `adaptive_slots_tick` | only grows, never shrinks the spawn |
| 8 | planner budget vs engine budget | `profile.rs` `capacity_bytes` | free VRAM when known, total otherwise; no co-tenant margin |

Both receipts cited in favour of relocation (rule 3) are small-model measurements. At 9B on
a shared 8 GiB card, relocation collapses decode.

### Phase 0 receipt

Commit `ec68c535` makes section 2b shrink a relocating pool to the resident shape when
demand exceeds the planner's budget. Re-running the four sensenova adaptive cells on that
build: 3.09 -> 3.37 t/s, 3.24 -> 3.22, 5.14 -> 5.28, 8.96 -> 8.13. Noise; argv unchanged.
The planner's demand was within its budget, so the new branch was never entered. The live
cause is rule 8: the engine spilled at a size the planner considered safe. Phase 0 is correct
for the demand > card case and does not fix sensenova on its own.

## 3. Verdict

- The gateway relay is not the bottleneck: 2.4% / 0.9% decode cost, TTFT within 2 ms.
- The adaptive profile is: 40% (qwen) to 86% (sensenova) slower than the gateway's own
  pinned shape, at every concurrency.
- The cause is spawn-time slot pre-sizing plus unified-KV ctx multiplication, not orchestration.

## 4. Plan

Approved direction: spawn at the per-stream optimum and grow on measured demand. Each phase
ships as its own commit with a before/after run of the adaptive cells on both models.

### Phase 1: demand-first slots (default)

`slots = 0` becomes "spawn at one slot, grow on sustained queueing".

- `Config::slots_policy: SlotsPolicy { Demand (default), Capacity }`, serde lowercase,
  `#[serde(default)]` so existing config files keep parsing. Beside `adaptive_slots`.
- `resolve_slots`: after the explicit-slots return and before the capacity probe, when the
  policy is `Demand`, return `ResolvedSlots { slots: 1, total_ctx: base_ctx,
  per_slot_ctx: base_ctx, autofit: None }` with an info line naming the `capacity` opt-out.
  `-np` is emitted unconditionally, so the child carries `-np 1`.
- `adaptive_slots` (already default on) owns growth: an adopted count becomes an explicit
  slots pin that re-spends the same total ctx (constant KV, fit-safe), which is the shape
  the matched concurrency cells measured.
- `Capacity` keeps today's behaviour byte for byte, including the relocation term.
- Surfaces: `config.rs` enum + field + default + tests; `profile.rs` gate + tests;
  `knob_registry.rs` if it mirrors Config; `docs/7.SETUP.md` config row; explain card
  `slots.slots_policy` + policy-aware note.

Tests: default -> `-np 1`, `--ctx-size` = base ctx; `Capacity` -> today's shape byte for
byte; explicit `slots = N` and deterministic unchanged; TOML `slots_policy = "capacity"`;
growth from a demand spawn. Existing tests that assume auto -> `np >= 2` under the default
config set `slots_policy: SlotsPolicy::Capacity` explicitly.

Expected: adaptive argv `-np 1` + ctx 16384; sensenova about 22 t/s, qwen about 40 t/s at
one stream. At 4 streams growth needs sustained load; if the cell window is shorter than the
adoption streak the cell still runs at one slot, and the report says so. The adaptive lane
(one slot + unified KV) against matched (one slot + split KV) also isolates the cost of
unified KV at one slot, which feeds Phase 2.

Deferred from Phase 1 unless the bench shows the demand shape still relocating: an explicit
co-tenant/compute safety margin on the planner's VRAM budget and a log line of the budget used.

### Phase 1 receipt

Commit `35f74aa1`. The adaptive cells were re-run on that build against the rows saved in
`cells.before-phase1.jsonl` (same box, same warm co-tenant, same memory-floor disclosure).
Adaptive argv before: `--ctx-size 65536 -np 4 --kv-unified` with q4_0 KV. After:
`--ctx-size 16384 -np 1 --kv-unified` with q4_0 (qwen) / q8_0 (sensenova) KV; `ngram-simple`
on both.

| Cell | Before | After | Matched reference |
|---|---|---|---|
| qwen single-stream decode (t/s) | 23.7 | 40.2 | 40.0 (direct 41.0) |
| qwen ITL p99 (ms) | 80.8 | 47.7 | 47.5 |
| qwen TTFT p50 (ms) | 95 | 89 | 77 |
| qwen RSS peak (MiB) | 2583 | 2077 | |
| qwen C1 system (t/s) | 23.9 | 40.6 | 41.0 |
| qwen C2 system (t/s), TTFT p99 | 43.8, 367 ms | 40.4, 3132 ms | 71.2 |
| qwen C4 system (t/s), TTFT p99 | 75.7, 469 ms | 34.2, 23383 ms | 120.4, 74 ms |
| sensenova single-stream decode (t/s) | 3.37 | 22.58 | 22.6 (direct 22.8) |
| sensenova ITL p50 / p99 (ms) | 290 / 571 | 43 / 46.6 | |
| sensenova TTFT p50 (ms) | 525 | 199 | 198 |
| sensenova prefill cold (t/s) | 286 | 803 | 817 |
| sensenova RSS peak (MiB) | 5775 | 2807 | |
| sensenova C1 system (t/s) | 3.2 | 21.9 | 21.6 |
| sensenova C2 system (t/s), TTFT p99 | 5.3, 3746 ms | 22.1, 5936 ms | 39.6 |
| sensenova C4 system (t/s), TTFT p99 | 7.8, 7529 ms | 27.9, 27681 ms | 53.1 |

- Single stream and one concurrent stream now match direct and matched on both models. The
  demand shape no longer relocates KV at one slot, so the Phase 1 margin deferral stands.
- Unified KV at one slot costs nothing measurable: adaptive (unified) 40.2 / 22.6 t/s against
  matched (split) 40.0 / 22.6 t/s.
- The first burst pays a warm-up. Growth needs two saturated 10 s ticks, then the reshape
  drains live streams and reloads. Live trace on the daemon with four concurrent streams:
  spawn `-np 1` (ctx 16384) -> +14 s adopted to 4 slots (fast path) -> admissions parked ->
  pre-warm refused (two residents of a 9B model do not fit an 8 GiB card) -> drain-reshape ->
  +28.5 s child up at `-np 4` (4096 per slot) -> 300 s quiet -> decayed back to `-np 1`.
  First-round TTFTs were 0.10 / 4.90 / 9.68 / 28.49 s: three streams served one at a time,
  the fourth parked for the reshape.
- Inside a window shorter than that warm-up the cells read as sequential serving: C2 and C4
  aggregate is below the capacity shape (qwen C4 34 against 76) and the TTFT tail is far worse
  (p99 23-28 s), because the capacity shape started at four slots. Once growth lands the shape
  equals the matched one. `slots_policy = "capacity"` or a per-model `slots = N` pin restores
  the start-at-N shape for known bursty deployments.
- The qwen grade is still q4_0: the KV ladder charges the lazy-held projector. That is the
  first Phase 2 item.

### Phase 2: the KV ladder charges only the projector that rides

The plan was to shrink ctx before demoting the KV grade. Reading the rule order settled
that no new rule is needed there: the KV pool fit (§2b) already walks an unpinned ctx down
with f16 KV math to an 85% target before the ladder (90% budget) can demote it, so the
ladder only demotes a pinned ctx or one that reached the floor. The live evidence pointed
somewhere else: the ladder added the projector file to the resident bytes whether or not
the spawn would load it, so a model with a lazy-held projector paid for it.

Commit `b061ec33`. `kv_quant_ladder` derives the projector bytes from the same
riding-projector rule the spawn gate uses (an explicit `-mm` / `--mmproj` token, a forced
vision spawn, or an attach policy on an engine that carries the flag), and the planner
logs the VRAM budget it judged against whenever co-tenants hold part of the card.

Live receipt, qwen3.5-9b at ctx 16384 on an 8 GiB card with 1479 MiB held by co-tenants:

- Before: `KV q4_0 engaged but weights+KV still exceed 90% VRAM`. The resident estimate was
  weights + an 879 MiB projector the spawn holds back.
- After: no grade flags in the child argv (f16 KV), demand 5878 MiB against a 6709 MiB free
  budget, `spawn settle measured 6067 MiB against predicted 5878 MiB`, and one new planner
  line: `profile: vram budget 6709 MiB free of 8188 MiB - co-tenants hold 1479 MiB`.

Adaptive cells re-run on that build against `cells.before-phase2.jsonl`:

| Cell | Before (q4_0 KV) | After (f16 KV) |
|---|---|---|
| qwen single-stream decode (t/s) | 40.24 | 40.48 |
| qwen ITL p50 / p99 (ms) | 23.67 / 47.66 | 23.51 / 47.22 |
| qwen TTFT p50 (ms) | 89.2 | 79.3 |
| qwen GPU peak single / C4 (MiB) | 6802 / 6835 | 7041 / 7201 |
| qwen C1 / C2 / C4 system (t/s) | 40.64 / 40.43 / 34.16 | 40.81 / 40.22 / 34.36 |
| sensenova single-stream decode (t/s), q8_0 | 22.58 | 22.60 |
| sensenova C1 / C2 / C4 system (t/s) | 21.88 / 22.07 / 27.9 | 21.66 / 21.92 / 27.0 |

- A pure quality gain: one grade step of KV on a model that had the room all along, with
  no measurable throughput or latency cost. sensenova-loop-9b has no projector and is
  unchanged.
- The child now holds 90.4% of the free share it was planned against. The ladder's 10%
  margin is the only headroom if a co-tenant grows after the plan, and the predictor
  under-counts about 190 MiB of non-KV buffers. A post-spawn check of measured against
  planned bytes, with a reshape on a persistent miss, is the open item.

### Phase 3: the reshape lands at quiesce

The plan was measured shape receipts. The live receipt after Phase 1 pointed at a smaller
defect first: a burst on a demand-first spawn waited 28.5 s for its fourth stream, and 8 of
those seconds were the gap between the last live stream ending and the next reaper tick
picking up the queued reshape.

Commit `7e27755a`. The stream that makes a lane idle nudges the reaper, which now drains
the reshape queue between ticks instead of waiting for the next one. The busy arm of the
drain had two defects of its own: every busy tick re-dated the parking episode, so the
designed 90 s parking bound could never trip outside a test, and a cut-over was re-parked
on the next busy tick. The first busy observation now dates the episode and a cut-over
stays cut over, so the bound is reachable again: a stream longer than 90 s now reopens
admissions into the old shape, as the bound was designed to do. The offline plan states
the demand-first slot policy instead of a VRAM split.

Live receipt, qwen3.5-9b, four concurrent 200-token streams against a warm single-slot
lane:

| | Before | After |
|---|---|---|
| Adoption to respawn | 10.2 s | 4.2 s |
| Parked fourth stream TTFT | 28.49 s | 14.32 s |
| Round wall | 33.2 s | 19.0 s |

- The adapted shape (`--ctx-size 16384 -np 4 --kv-unified`, f16 KV) then served four
  distinct concurrent streams at about 0.35 s TTFT each, over three rounds.
- Four identical concurrent prompts are served one stream at a time, about 4.8 s apart,
  on that same shape. Not investigated here; recorded below.

### Deferred from this plan

- Measured shape receipts: `(model, engine, hardware class)` to a measured argmax over
  slots, KV grade, speculation and ctx under a quality-weighted objective, filled by
  `blazar tune`, consumed by the router with a safe fallback. The plumbing exists
  (`TuningOverrides`, `Tuner::slots_search`), the search and the router consumption do not.
- Burst memory: the remaining first-burst warm-up is two saturated ticks (about 14 s) plus
  the reload (about 4.5 s). A one-tick streak inside a recent-burst window would halve the
  first term and needs a flap guard.
- Post-spawn verification and a co-tenant margin: the predictor under-counts about 190 MiB
  of non-KV buffers and a model with a lazy projector now plans against 90% of the free
  share. A check of measured against planned bytes, with a reshape on a persistent miss,
  is the open item.
- `blazar fit` for models that are in the store but not in the catalog.
- Identical concurrent prompts serialize on the adapted lane.

## 5. Reproduction

```
uv run python scripts/bench_matrix.py --model qwen3.5-9b --engines b12816-cuda \
  --providers direct blazar blazar-matched --conc-sweep 1,2,4 --skip-ppl --skip-tools \
  --skip-quality --skip-media --skip-features --skip-ctxcurve --skip-reshape --skip-idle \
  --skip-variants --blazar-bin ./target/release/blazar \
  --artifacts-dir bench-artifacts/20261127-9b-streaming/qwen35-9b \
  --md bench-artifacts/20261127-9b-streaming/qwen35-9b/report.md
```

For the sensenova fork lane pass the exact fork tag with `--all-engine-versions`; the tag
alone does not override the latest-per-kind default. To re-run only the adaptive cells,
remove their last rows from `cells.jsonl` first (successful rows are skipped on resume).

## 6. Revisit conditions

- A Phase 1 bench that still shows relocation at one slot => the margin and budget log
  move into scope.
- A 4-stream cell where growth did not engage inside the window => shorten the fast-path
  streak or seed slots from a receipt (Phase 3). Observed in the Phase 1 bench: growth lands
  at about 28 s, the cells are 9-53 s long.
- Small-model burst throughput regressions under `Demand` => a per-size default or a
  Phase 3 receipt, not a return to pre-sizing.
- A co-tenant-free card or a 16 GiB+ card: re-measure before generalising any number here.
