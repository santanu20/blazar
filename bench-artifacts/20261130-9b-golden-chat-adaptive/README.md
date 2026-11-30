# 9B golden chat-harness A/B: adaptive off vs auto

## Question
Does the blazar adaptive lane change chat/tool-call quality and cost on a 9B-class
model under the golden chat `bench_model_compare` harness (13 weighted categories,
deterministic temp-0/seed-42, tools + freeform mix)?

## Environment (reproducibility receipt)
- Date: 2026-11-30; blazar 0.34.3, commits e0cc8876 (clip repair) < 642f2372
  (reshape gate) < 7a87f89c (idle-upgrade gate) on fd5420ff; engine
  llama.cpp b12823 CUDA (llama-b12823/llama-server), single box
  (8188 MiB GPU, 13 GiB RAM), model Qwen3.5-9B Q4_K_M imported as
  `qwen3.5:9b:q4_k_m`, num_ctx pin 32768 (harness hardcodes it; gateway
  GPU-aware spawn at ctx judged per spawn), isolated XDG instance port 8907.
- Lanes identical except `[adaptive] mode`: lane A = off, lane B = auto.
  Both carry `[model_overrides."qwen3.5:9b:q4_k_m"] pin = true`.
- Harness: `GK_OLLAMA_URL=http://127.0.0.1:8907 uv run python
  scripts/chat/bench_model_compare.py --models qwen3.5:9b:q4_k_m`
  (fixture_version 4, 85 tests + 8 stability calls, stream=True, think on).

## Result (identical engine, model, fixtures, seed)
| metric | A (off) | B (auto) |
|---|---|---|
| overall_weighted | 0.830 | 0.830 |
| n / errors | 79 / 0 | 79 / 0 |
| avg_ttft_s | 4.66 | 2.50 |
| avg_tok_s | 24.5 | 31.5 |
| avg_total_s | 16.74 | 14.67 |
| categories differing | - | 0 of 13 |

Per-category (both lanes): TOOLS 0.542, TOOL_EFF 0.889, MULTITURN 0.700,
QUALITY 0.952, HALLU 0.950, DOMAIN/REASON/CONTEXT/DETERMINISM/SAFETY 1.000,
PERF 0.800, CODE_GEN 0.958, VISION 0.000 (6x VISION_PROJECTOR_MISSING -
text-only model, expected, same class as the Aug-31 run).

Reading: on a 9B-class model that already passes this harness's freeform
tests first-attempt, the auto ladder is quality-NEUTRAL by design (a passing
first attempt with no trusted check is never reshaped; tools-bearing requests
stay direct in both lanes). Lane B drew 11 adaptive rounds across the whole
run (a few repairs, all 200s) and served the same answers at slightly better
average latency (warm-state advantage, same thinking chars - not claimed as
an adaptive gain). The adaptive lane's value on this workload is the
reliability contract (bounded repair, no blank/cut-off answers), not a
quality boost - the honest verdict.

## TOOLS 0.542 vs Aug-31 0.92 (context, not lane delta)
Aug-31 v4 anchor (ollama-era engine, `qwen3.5:9b` overall 0.912): TOOLS 0.92.
Both of today's lanes scored 0.542 with `len=0c tools=1` rows - tool calls ARE
emitted (count>0) but scored 0 on content (wrong tool/args), zero transport
errors. Candidate contributors (unproven split): engine build b12823 vs
ollama-era, blazar ollama-compat tool translation, model revision. The A/B
itself is clean (identical scores both lanes); the anchor comparison is
cross-engine-class and labeled as such.

## Forensics banked (the run series that found three real defects)
- `battery/` - my bench_adaptive.py 9B battery (3 runs x C=[1,2,4,8]):
  quality gate FAIL honest (table_pine auto 0.667 vs off 0.833, deep 1.0),
  reliability auto 0/84 errors vs deep 7/84, live reshape np 1->2->4 with
  16 mid-reshape retry-recoveries + 2 KV-pool-full recoveries.
- `lane-a-contaminated/` - first attempt: tests 71+ hit wake-refusals after a
  third sibling daemon took VRAM (environmentally invalid; banked as evidence).
- `lane-a-v3-thrash/` - evict-loop evidence (51 evicts/52 spawns/39 400s) that
  root-caused the split-brain: num_ctx preflight judged TOTAL VRAM while the
  spawn compiler judges the live free share -> idle-upgrade evicted a healthy
  resident into a pinned refuse. Fixed in 7a87f89c (post-evict budget gate).
- `lane-a-v3-thrash/harness-a4.log` - churn evidence: spec-governor parks +
  fallback_reshape evicting a healthy resident into a pinned refuse under
  co-tenancy (32 tests 400'd). Fixed in 642f2372 (reshape deferral gate).
- `lane-b` first attempt (not banked - crashed at warmup): the harness's
  tiny-num_predict ping + think-on produced a 20-char clipped "starvation"
  that the repair ladder mis-classified -> 45.8s think-on spiral -> 502 ->
  harness marked all tests error. Root-caused and fixed in e0cc8876
  (STARVED_THINK_MIN_REASONING_CHARS floor; clipped pings repair thinking-off).
- Lane A v5 + lane B (this run) on the fixed binary: zero `cannot fit`
  refusals, zero reshape deferrals needed (sibling engines asleep), all
  85+8 scored both lanes.

## Reproduce
- lane A: config mode=off + pin=true, harness cmd above, artifacts in lane-a/.
- lane B: config mode=auto + pin=true, same harness cmd, artifacts in lane-b/.
- The three defect repros: see forensics above; each fix carries its own
  unit/e2e pin in the repo test suite (3902 tests green at e0cc8876).
