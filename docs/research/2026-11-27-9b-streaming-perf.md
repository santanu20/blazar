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

## 7. Adaptive slots follow-up (2026-11-28)

The routing work above left adaptive slots (LC4) growing only under heavy queueing,
capped by a fixed constant, and forgetting their shape at every eviction. This section
records the on/off measurement, the fixes, and a manual quality pass.

### 7.1 Adaptive on vs off

Phase 3 binary, `--conc-rounds 8`, 8 GiB RTX 4070 Laptop with the usual 1-1.5 GiB
co-tenant. `on` = default adaptive slots; `off` = `adaptive_slots = false`; `fixed` =
slots pinned to the stream count (split KV); `direct` = bare engine. System tok/s with
TTFT p99 in parentheses.

| model | streams | on | off | fixed | direct |
|---|---|---|---|---|---|
| qwen3.5-9b | 1 | 41.0 (36 ms) | 41.2 (39 ms) | 42.3 | 40.3 |
| qwen3.5-9b | 2 | 40.5 (3.16 s) | 40.7 (3.07 s) | 71.8 (90 ms) | 73.7 |
| qwen3.5-9b | 4 | 74.7 (13.0 s) | 40.6 (9.2 s) | 126.4 (184 ms) | 131.3 |
| sensenova-loop-9b | 1 | 22.0 | 22.3 | 21.9 | 22.0 |
| sensenova-loop-9b | 2 | 23.0 (9.9 s) | 22.1 (5.8 s) | 39.0 (247 ms) | 39.2 |
| sensenova-loop-9b | 4 | 43.4 (19.8 s) | 19.9 (22.0 s) | 54.5 (563 ms) | 59.1 |

Verdict: keep it on by default. One stream is free (identical to off and to direct),
four sustained streams reach 1.8-2.2x off and equal the fixed shape per round once
grown, and the price is one transition round. Two-stream demand never triggered fast
growth: the fast path demanded two queued requests per slot, which at two streams means
the 60 s standard window. Artifacts: `bench-artifacts/20261128-adaptive-ab/`.

### 7.2 What landed

| commit | change |
|---|---|
| `7f7e42a5` | Growth is hardware-aware: the fast path fires when in-flight + queued demand reaches twice the slots; growth is capped at `ctx / 4096` (the planner's autofit floor) instead of a fixed 16; a VRAM headroom guard reads the live census before adding slots; the spawn-settle line warns when the card take exceeds the planner's estimate by more than the ladder's 10 % reserve. |
| `7169acb0` | Burst memory: an adopted shape is parked when its child is evicted and re-seeds a spawn inside the 300 s quiet window (clamped to the ctx floor). An adoption no longer outlives the child that earned it. |
| `c4348bcb` | Measured shape receipts: `blazar tune <model> --slots N` races N real streams (it drove one client regardless of N), keeps the smaller shape inside the 5 % noise band, derives its candidates from the ctx floor, and writes a receipt keyed on (model, engine, hardware fingerprint, stream count) instead of pinning the global `slots`. Adaptive growth jumps straight to a receipt raced on this hardware; `blazar explain` shows it. The tune probe pre-flight budgets the child from the model header (KV at the ctx + spawn overhead) instead of a flat 1536 MiB. `blazar fit` sizes a pulled store model without a catalog entry and prints its header once. |
| `f9b2e078` | Buffered non-stream generations are waited out instead of failing at the header ceiling (7.5). |
| `5867cce7` | Bench matrix gained a `blazar-fixed` lane (adaptive slots off) for this A/B. |

### 7.3 Before / after the growth fixes

Same harness, per-round system tok/s at two streams, adaptive lane only.

| model | before | after | fixed lane | TTFT p50 before -> after |
|---|---|---|---|---|
| qwen3.5-9b | 39-42, never grew | 40, 40, 41, 23 (reshape round), 70, 70, 71, 70 | 71.8 | 1484 -> 61 ms |
| sensenova-loop-9b | 22, 22, 22, 22, 22, 16, 35, 40 | 22, 15 (reshape round), 38, 40, 38, 38, 37, 35 | 39.0 | 259 -> 219 ms |

Cell aggregates moved 40.5 -> 45.7 (qwen) and 23.0 -> 29.8 (sensenova); a cell is eight
rounds, so the warm-up round still weighs on it. One and four streams are unchanged
(41.0 -> 41.2, 74.7 -> 74.4; 22.0 -> 21.9, 43.4 -> 43.6). TTFT p99 at two streams rose
3.2 -> 7.1 s (qwen) because the reshape round now parks one request that previously was
served in turn.

### 7.4 Live growth receipts (qwen3.5-9b, ctx 16384, 8 GiB card)

- Two streams on a cold one-slot lane: `adaptive slots adopted from=1 to=2
  fast_path=true`; later rounds serve both streams at 0.14-0.23 s TTFT.
- Four streams: `adopted from=2 to=4` through the standard six-tick window (the 300 s
  fast cooldown was active), growth stops at 4 = 16384 / 4096, later rounds serve all
  four at 0.20-0.34 s TTFT (round wall 7.9 -> 4.4 s).
- Burst memory: unload + re-spawn inside 300 s logs `adaptive slots: starting at the
  shape the last burst earned`, the child comes up at four slots and decays back to one
  after the usual quiet window.
- Receipts: `blazar tune qwen3.5-9b --slots 2` -> `-np 1` 41.6, `-np 2` 74.7 aggregate
  tok/s, `receipt saved: 2 streams -> 2 slots (+80% over the runner-up) on
  gpu=CUDA0|vram_mib=7807|cpu=x86_64`; `blazar explain` shows `receipt 2 streams -> 2
  slots: 75 tok/s aggregate (raced on this hardware)`.

### 7.5 Buffered generations and the header ceiling

`child_header_timeout_secs` (120 s) bounded the wait for the child's response headers.
A buffered (non-stream) generation emits headers only at completion, so every non-stream
request longer than 120 s was failed with a 504 teaching error while the slot probe
showed the child generating. The ceiling is now a liveness check: each time it elapses
the gateway asks the child; generating slots keep the same request waiting, idle or
unknown slots mean a wedged child and are evicted as before. Live: an essay prompt with
thinking on, `max_tokens` 9000 -> HTTP 200, 8841 tokens, 214.5 s, with the daemon line
`child silent for 120s but its slots are generating - buffered long generation kept
waiting`. Pinned by `e2e__child_header_timeout_busy_child_is_waited_out`.

### 7.6 Manual quality pass

qwen3.5-9b through the gateway on an 8 GiB card; every answer below was read.

| check | mode | result |
|---|---|---|
| Needle in a haystack: three planted facts in a 10,514-token log dump, five concurrent prompts, cold one-slot lane | thinking on | all three exact: `copper-otter-42`, `Thursday 03:40 to 04:15`, `dried mango` |
| Ordering puzzle (Dan > Alice > Bob > Carol) | thinking on | `Answer: Alice` |
| Train 23:47 + 3 h 58 min | thinking off | `Answer: 03:45`, 265 tokens |
| Sum of the primes below 50 | thinking off | `Answer: 328`, 293 tokens |
| LRU cache class | thinking off | correct OrderedDict LRU (recency refreshed on get/put, `popitem(last=False)` eviction, -1 on a miss), 157 tokens |
| LRU cache class | thinking on | correct, 3676 tokens |
| Train / primes | thinking on | runs to the token cap (4000 tokens, no answer) in most tries; 2102 tokens in one |

The overthinking in the last row is the model, not the serving path: the same prompts
on ollama with the same model and its recommended sampling (temperature 0.6, top_p
0.95, top_k 20) took 2348 tokens for the train prompt and ran out at 2500 for the
primes, and greedy loops on both stacks. Greedy parity between the gateway and the
bare engine is 20/20 exact. Guidance: for simple tasks switch thinking off with
`chat_template_kwargs.enable_thinking=false` (the Ollama-style `think:false` and
`reasoning_effort` did not switch it off in these probes).

### 7.7 Retraction, residual costs, disclosures

- Retracted: "four identical concurrent prompts serialize". It was a cold-lane
  artifact (the first round pays the single-slot warm-up); at a steady four-slot lane
  identical prompts run in parallel like distinct ones, TTFT about 0.1 s each.
- Residual costs, by design: the first burst on a cold lane waits two saturated 10 s
  ticks plus one reshape (one parked request, 7-14 s); burst memory removes it for
  repeat bursts inside 300 s. Fixed slots = streams remains the fastest shape for a
  known steady load (`slots = N`).
- The two-tick evidence window stays: making growth admission-time would turn LC4's
  tick-counting into a time-based streak.
- Batched greedy output is not bit-identical to solo output (3 of 4 prompts differed
  by near-tie word choices at four streams); this is engine batch numerics.
- Disclosures: these follow-ups were planned with compact step-6/7 reasoning rather
  than the deep-planning tool; the final full-workspace run on this tree was blocked by
  an unrelated in-progress edit in the shared working tree (gateway package 1051/1051,
  the preceding full run 3372/3373 with the new test's parsing fix landing after).

## 8. Parallel PUCT and corroboration (adaptive branch, 2026-11-28)

Recorded on `feat/adaptive-inference-v2` after merging main (`92760ca5`); commit `c643efd5`.

### 8.1 What the branch already had

The search stage (`adaptive/search.rs`) runs a budgeted PUCT tree
(`reasoning_search.rs`) over partial reasoning states. PUCT selection, an uncertainty
bonus, duplicate suppression, token-aware branching and a trusted-check ladder
(requested schema, configured verifier) were in place. Two gaps limited quality and
speed:

- the loop was sequential and never consumed `Budget::max_parallel`, although that
  budget is already derived from live slot headroom, the learned gate and the caller's
  header;
- without an external process-reward model every node value is neutralized by design
  (`sanitize_estimate`), so the Q term was inert and the search could not stop before
  a verifier, if one existed at all.

### 8.2 What changed

- `SearchTree::select_leaves(k)` claims up to k distinct open leaves per round and
  books a pending visit along each path; a pending visit counts as a zero-valued visit
  (pessimistic virtual loss), so the next claim is steered elsewhere. k = 1 is
  call-for-call identical to the old `select_leaf`.
- The stage issues one expansion round per leaf concurrently (`join_all`), sized by
  `min(max_parallel, calls left)`, then expands every leaf.
- Corroboration: two terminal nodes with the same normalized answer (whitespace, case,
  wrapping quotes and code fences folded) under different parents back a reward of 1
  up their paths once each. The search stops when the best answer is corroborated
  (`stop=corroborated_answer`), a weaker signal than a verifier's `verified_answer`,
  which still outranks it.
- Receipt `x-blazar-adaptive-search` gained `parallel=<widest round>` and
  `corroborated=<n>`.

### 8.3 Verification

- Suite on the branch: 3400/3400 (baseline 3394 + 6 pins; no pre-existing test
  changed outcome), clippy and fmt clean.
- Design note from the debug rounds: behind an all-empty ladder the controller's
  `SEARCH_RESERVE = 2` leaves the search exactly two calls (root expansion + one
  leaf), so a parallel round engages only on routes that reach the search with three
  or more calls. Concurrency is pinned at tree level; the e2e pin covers the
  corroboration early stop.

### 8.4 Live receipts (branch binary, isolated home and port, qwen3.5-9b, temperature 0)

| request | route | wall | result |
|---|---|---|---|
| thinking on, `max_tokens` 600, train 23:47 + 3 h 58 min | `direct>repair>parallel>think`, 6 calls | 129.4 s | correct derivation returned; the ladder repairs the empty-answer failure |
| thinking off, `max_tokens` 400, same prompt | `direct`, 1 call | 11.2 s | `Answer: 03:47` - wrong (03:45); accepted at the first attempt |
| thinking off, pens word problem | `direct`, 1 call | 2.1 s | `Answer: 58` - correct |

The search stage was not reached in any live run: the prompt that failed the contract
was repaired earlier in the ladder, and the wrong answer passed it.

### 8.5 Open finding

Deep mode settles on a confident wrong first attempt for free-form reasoning prompts:
there is no trusted check for plain math, and the consensus burst and the search only
engage after a contract failure, not after a plausible-but-wrong answer. Next steps,
in order of expected value:

1. Spend the parallel budget on consensus for reasoning-like prompts even when the
   first attempt passes the contract; a corroborated majority wins, disagreement
   escalates to the search (which now stops early on corroboration).
2. An in-tree outcome-calibrated confidence model so `SearchPolicy::Auto` can engage
   without an external PRM or verifier.
3. Recursion beyond depth one stays out: the branch's decompose stage follows the
   depth-1 reproduction (arXiv 2603.02615), which found deeper recursion degrades
   quality while inflating cost. RLM source: arXiv 2512.24601.

## 9. Quality matrix on the adaptive branch (2026-11-28)

After the second merge of `main` (`e9187714`) the branch's deep ladder and the tree search
were measured with a deterministic battery on qwen3.5-9b (thinking off, temperature 0,
ctx 16384, isolated daemon): 19 exact-answer math and logic prompts, 2 JSON tasks checked
by executing test code, 4 code tasks checked by executing them, and 3 fact lookups in a
20,464-token log dump that does not fit the context.

| lane | accuracy | exact | json | code | lookups beyond ctx | wall | tokens |
|---|---|---|---|---|---|---|---|
| plain (`X-Blazar-Adaptive: off`) | 25/28 | 19/19 | 2/2 | 4/4 | 0/3 (400 PROMPT_TOO_LONG) | 98 s | 4,007 |
| deep, `reasoning_search = "off"` | 26/28 | 19/19 | 2/2 | 4/4 | 1/3 | 277 s | 9,853 |
| deep, search on (final binary) | 26/28 | 19/19 | 2/2 | 4/4 | 1/3 | 239 s | 8,119 |

### 9.1 What landed for this pass

| commit | change |
|---|---|
| `c643efd5` | Parallel PUCT: `select_leaves(k)` claims up to k distinct leaves per round with pending visits (a pessimistic virtual loss), sized by `Budget::max_parallel`; corroboration reward (two independent branches reaching the same normalized answer) with an early `corroborated_answer` stop; receipt gains `parallel=` and `corroborated=`. |
| `32171f60` | Referee: in `deep` mode a passing answer still owes the consensus vote when the turn reads as reasoning-like and no trusted check can vouch for it; a split vote hands the passing answer to the search. |
| `a1d4754d` | The referee skips answers without a consensus key (fenced code, long write-ups): a vote with nothing to agree on can only split. |

### 9.2 Findings

- **Solvable tasks:** deep mode returns the same answers as plain (25/25 short tasks,
  first attempt). The referee adds one confirming sample per reasoning-like prompt.
- **Beyond the context:** plain refuses with 400; deep routes to the RLM-style agent
  decompose (four chunks, context tools) and answers 1/3. A confident wrong decompose
  answer is still accepted: long prompts are not classified reasoning-like, so no vote
  runs, and one lookup ran out of calls.
- **Search without a scorer does not raise quality.** The free-form train prompt reached
  the search live after a split vote (search receipt present, seven calls, 51 s) and came
  back wrong: `value_source=uncalibrated_fallback`, so PUCT ran as a prior-driven walk.
- **Regression found and fixed by the matrix:** a correct code answer was voted, split
  (no consensus key), handed to the search and replaced by failing code (3/4 before
  `a1d4754d`, 4/4 after).

### 9.3 Verdict and next steps

Adaptive slot routing (section 7) passes on quality and speed. The branch's deep mode is
safe on tasks the model already solves and is the only lane that serves prompts beyond
the context, at roughly 2.4-2.8x the wall time. The search stage is reachable and
budgeted, but cannot claim a quality gain until it has a value signal. In order:

1. An in-tree value model calibrated against real outcomes (verifier passes and
   cross-branch agreement), so `SearchPolicy::Auto` engages with something to rank by.
2. A vote for decompose answers, and better lookup recall in the agent lane.
3. Until then `reasoning_search` should stay `"off"` without a configured verifier or
   process reward model.

## 10. Agreement values, grep-style context search, measured-gain gating (adaptive branch, 2026-11-28)

Follow-up to section 9. Three commits, one concern each:

| commit | change |
|---|---|
| `efcffa75` | `blazar__context_search` quotes the matching lines under each chunk hit (`L<n>: <line>`, at most six a chunk, 200 characters a line) instead of a 120-character head. The orchestrator reads the evidence itself instead of a whole 5k-token chunk: the tool shape the RLM paper uses, a search over a context that stays external. |
| `2fc46c47` | `SearchTree::refresh_values()` values terminal answers on cross-branch agreement: a Beta(1,1) posterior over the distinct-parent members of each normalized answer, marked calibrated; internal nodes take the visit-weighted mean of their children. PUCT's value term ranks by agreement once two independent terminal answers exist, and the receipt reports `agreement_values=`. |
| `3ade9246` | `reasoning_search = "auto"` (the default) no longer searches on the in-tree model alone. Without an external scorer it runs only once the pair's own learned record shows a gain (at least 30 samples, gain at least 0.1). |

Verification: 3410/3410 in a detached worktree at `3ade9246` (baseline 3407 plus three
pins), clippy and fmt clean.

Not measured: the section 9 lanes were not re-run after these commits. The daemon under
test refused every spawn with the designed `507 INSUFFICIENT_MEMORY` (MemAvailable
1.3-2.5 GiB against the 3195 MiB floor) because another model was loaded and busy on the
same card and host at the time. Re-run the three lanes (plain, deep with search off,
deep with search on) on a free box before quoting lookup recall or search quality for
these commits. Three lookup tasks are an indicative sample either way.

Still open:
- Decompose answers are not voted: a decompose spends four to six of the seven calls.
- PUCT's value is agreement-only; a trained process reward model remains the way to
  rank partial states.
- Deep mode costs about 2.5x the wall clock and tokens for no accuracy gain on tasks the
  model already solves, so it stays opt-in.

## 11. Contested answers, keyed derivations, grounded decomposition (adaptive branch, 2026-11-28)

- A passing answer that the referee vote could not vouch for used to go straight to the tree search. The vote now marks it contested and the ladder asks once with reasoning first; the reasoning answer is accepted only when it names the vote's plurality.
- The answer key skips bare punctuation lines, so a derivation that ends in display math still keys, and it never keys a fenced code block. Every sample is logged at debug level.
- Map-reduce extracted the first chunks the budget could pay for (4 of about 40 on a 20k-token prompt), so a needle past that prefix was never read and the reduce answered from notes that lacked it. Chunks are now chosen by how they speak to the question, each word weighted by how few chunks hold it.
- The reduce and the agent's replies carry an `Answer:` and an `Evidence:` line copied from the notes or the tool results. The quote is checked deterministically (letters and digits, case and punctuation ignored); a quote that is not in the material asks once more inside the same budget. An answer that never quotes is still returned and the stage log marks `grounded=false`. The caller receives the `Answer:` text only.

Live results, one run per cell, 9B model on one 8 GB GPU, 28-task runner (19 exact, 4 code, 2 JSON, 3 needle lookups in a 20k-token log). The needle tasks refuse on the plain lane with `PROMPT_TOO_LONG`, so 25 is its ceiling.

| Lane | baseline | contested re-ask (b9610880) | grounded decomposition (f5bb2a8c) |
|---|---|---|---|
| Plain, adaptive off | 25/28, 96.3 s, 4,007 tok | 25/28, 97.2 s, 4,007 tok | not re-run |
| Deep, search off | 27/28, 210.3 s, 7,394 tok | 27/28, 238.5 s, 8,365 tok | not run (lane aborted, daemon not serving) |
| Deep, search on | 27/28, 215.6 s, 7,611 tok | 27/28, 229.0 s, 7,872 tok | 27/28, 360.2 s, 7,694 tok |

- Receipts are identical between the baseline and b9610880 on every task, so the 6-13 % wall and token differences of that column are single-run variance.
- The 360 s of the last cell was measured while another process shared the GPU. It is not attributable to the change.
- The one deep-lane failure is the same needle lookup in every run. Before grounding it answered with two unrelated log timestamps; with grounding it answers that no maintenance window is present. The false answer is gone, the retrieval still misses: map-reduce had four extract slots out of about forty chunks and did not pick the needle's chunk.
- Headroom probe, 12 lookups in one 500-line dump plus 6 free-form reasoning prompts: plain 6/18, deep 16/18; lookups plain 0/12, deep 10/12; reasoning 6/6 on both. The plain lane cannot take the dump at all, so lookups are what deep mode adds.
- A free-form clock-arithmetic prompt is answered correctly on the first attempt and never voted (`calls=1 stop=first_pass`). Open: the reason is not pinned yet; the suspected cause is that the derivation takes no answer key.
