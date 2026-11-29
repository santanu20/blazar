# Reasoning-wave live battery: hand-inspected 9B quality gate

Not the standard bench harness: a hand-inspected battery run against a
hybrid-thinking 9B to validate the reasoning-amplification wave commits
(`74d315b5` class-steered repair re-asks + think-budget governor +
rescue-deadline re-anchor, and `ad9ab00d` the flip-rate referee - the
referee needs 10 recorded votes before it can arm, so a cold battery
rides the direct route). Every row was read by a human, not scored by
a checker string.

Run files: `battery.json` (baseline, pre-fix binary), then
`battery_reanchor.json` / `battery_reanchor2.json` / `battery_reanchor3.json`
(iterations around the fix; see the timeline below), plus `serve.log`
(the full gateway log, including the wedge evidence). 30 rows total.

- **Timestamp (UTC)**: 2026-11-28 evening through 2026-11-29 ~02:42Z.
- **Blazar**: worktree `feat/adaptive-inference-v2`; the pre-fix run
  predates `74d315b5`, the money run (`battery_reanchor3.json`) is the
  `74d315b5` release build. Version 0.34.3.
- **Engine lane**: llama.cpp, `local` tag, build 12823 (upstream commit
  `3ab385146`), CUDA device RTX 4070 Laptop.
- **Model**: `qwen3.5-9b` (Qwen3.5-9B hybrid-thinking GGUF Q4_K_M,
  5.6 GiB, sha256
  `cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13`),
  hardlink-imported from the resident store. Hybrid-thinking is the
  point: it burns reasoning tokens by default, which is what starves
  answer budgets.
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, driver
  595.99.02), otherwise idle. OS: Linux 7.0.0-43-generic.
- **Serving instance**: an isolated second gateway on `127.0.0.1:11598`
  (resident daemon on 11435 untouched), isolated `XDG_DATA_HOME` store,
  no keys, `[adaptive]` unset (lane default = auto local).
- **Request shape** (every row): `POST /v1/chat/completions`,
  non-streaming, `max_tokens: 4096`, `temperature: 0.2`; `off` rows
  carry `X-Blazar-Adaptive: off`, `auto` rows carry no header (the
  default). Case set (name / truth):
  `stat_median` 19, `ratio_chain` 8, `constraint` 72,
  `percent_change` 270 (250 x 1.2 x 0.9), `table_margin`
  "pens, 55.6", `calendar` "April 14, 2025". Cases were hand-written
  one-off prompts; the JSONs record case name, mode, content,
  reasoning_chars, finish, receipt, wall ms.
- **Reproduce**: same isolation recipe as the
  `20261128-adaptive-fu-qwen3-4b` campaign (engine local + import +
  serve on 11598), then issue the six case pairs by hand or a small
  client loop with the shape above.

## Timeline of the four runs

1. `battery.json` - pre-fix binary, clean engine, 6 cases x off/auto.
2. `battery_reanchor.json` - transitional run taken while an orphaned
   engine (left over from a killed gateway) was still releasing GPU
   memory: 5 rows are the engine's own
   `decode() failed: failed to allocate compute pp buffers` 500s. Kept
   as evidence of the orphan-engine failure mode, not of adaptive
   behavior. Its `calendar` row answered shallow ("April 11, 2025",
   wrong, zero reasoning chars, finish=stop) - the exact
   shallow-wrong class the OLD bare "produce a complete answer" repair
   nudge used to produce.
3. `battery_reanchor2.json` - starved first attempts that alone
   exceeded the 120 s wall: honest 502
   `stop=deadline selection=first_attempt` at exactly the deadline
   (the deadline still bounds the first attempt from request start -
   by design, so a hanging upstream 504s rather than hangs forever).
4. `battery_reanchor3.json` - the money run, `74d315b5` build: the
   re-anchored ladder ran the FULL rescue on `table_margin`
   (208 s total: ~110 s starved first attempt + ~100 s rescue ladder,
   ending 502 `stop=no_trusted_check` with the honest contract detail
   "11680 reasoning chars, zero answer content - finish=length at 4096
   completion tokens"). The `calendar` row of this run is the wedge
   request (see below).

## Findings

- **Standard reasoning cases: parity.** `stat_median` 19, `ratio_chain`
  8, `constraint` 72, `percent_change` 270 - correct in BOTH modes,
  direct route, calls=1, latency within noise (11-25 s per case either
  mode). Arming adaptive cost nothing measurable on requests the model
  already answers.
- **The starvation class is real and now visible.** Off mode starves
  SILENTLY: HTTP 200, empty content, `finish=length`, ~10.8 K
  reasoning chars, 97 s - the caller cannot tell. Auto mode reports an
  honest 502 with the exact contract detail (reasoning chars, finish,
  token budget). A typed failure that names the defect is strictly
  better UX than an empty 200.
- **The starvation repair fires with the raised cap and keeps
  thinking.** `serve.log` shows the repair round carrying
  4096 (caller) + 2048 (governor allowance) = 6144 completion tokens
  and 18 020 reasoning chars - the mechanism does exactly what commit
  `74d315b5` designed: re-derive WITH thinking rather than strip it.
- **Model ceiling, honestly reported: this 9B cannot conclude the
  calendar/table_margin class within an honest rescue budget.** Its
  hybrid thinking needs more than 4 096 tokens to conclude those
  tasks (any cap it is given, it burns), and at ~40 tok/s a real
  rescue exceeds the 120 s wall. The ladder escalates honestly and
  returns the typed 502 with detail - never a fabricated 200. Cracking
  this class is the decompose scaffold's job (wave item 3, deferred:
  concurrent work in `decompose.rs`).
- **7-hour daemon wedge (rare bug, filed, not yet root-caused).** One
  request (`calendar`, `battery_reanchor3.json`): client wall
  26 086 s (~7.2 h) for a response the server logged as a 218 s span
  (502 `stop=deadline`); the daemon logged NOTHING between heartbeats
  19:29:59Z and 02:42:08Z (`inflight=1` the whole gap), then released
  spontaneously. The engine stayed alive and resident throughout. It
  did NOT recur on a same-shape repro request (prompt 504 at 120 s,
  heartbeats alive through it), and the pre-fix binary dropped a
  round mid-flight earlier WITHOUT wedging - so the stall is an
  engine-interaction class (suspects: a dropped round mid-generation
  against llama-server's kv-unified queue state, or a lock/permit held
  across the drop), not the re-anchor itself. Deterministic stub
  tests of the drop path pass clean. Evidence: `serve.log` in this
  directory (the heartbeat gap and the late flush are both visible).

## Gate verdict

PASS for the wave's purpose: the steering/governor/re-anchor mechanism
is live and honest (4 standard cases at parity, starvation class
repaired-with-thinking and reported with typed detail, no fabricated
answers), at the documented model ceiling for the hardest two cases.
The wedge is a separate, filed reliability investigation.

Raw run files are banked alongside this README; nothing here was
cherry-picked (the orphan-500 run and the wedge row are included).
