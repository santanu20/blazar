# Adaptive metrics + quality battery baseline (2026-11-29)

First banked baseline of the adaptive observability surface (`blazar_adaptive_*`
metrics, commit b053a6d5) and the off/auto/deep quality battery re-run at that
commit, on the isolated qwen3-0.6b instance.

## Reproducibility receipt

- **timestamp_utc**: 2026-11-29T16:01:15Z (battery); metrics-after 2026-11-29T18:01Z
- **blazar_commit**: b053a6d5 (on feat/adaptive-inference-v2; includes df5beb55 lint pass)
- **engine**: llama.cpp llama-server b12823 (CUDA), one resident slot
- **model**: qwen3-0.6b:q4_0 (imported GGUF hardlink)
- **gateway_config**: `port = 8907`, `[adaptive] mode = "auto"`, `reasoning_search = "on"`, defaults otherwise
- **battery**: `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:8907 --model qwen3-0.6b:q4_0 --runs 3 --output <this dir>/battery`
- **harness**: bench_adaptive.py v4, seed 20261126, warmup 1, concurrency ladder [1, 2, 4, 8], 7 cases x 3 modes
- **hardware/software**: single workstation, Linux; isolated XDG instance (sibling app untouched)

## Metrics surface (the thing this baseline pins)

`metrics-before.txt` (after 1 warmup request) and `metrics-after.txt` (after the
full battery: 182 adaptive requests) bracket the counters:

| counter | before | after |
|---|---|---|
| blazar_adaptive_requests_total | 1 | 182 |
| blazar_adaptive_first_pass_total | 1 | 128 |
| blazar_adaptive_repairs_total | 0 | 36 |
| blazar_adaptive_repair_gained_total | 0 | 15 |
| blazar_adaptive_samples_total | 0 | 34 |
| blazar_adaptive_extra_calls_total | 0 | 84 |
| blazar_adaptive_stats_available | 1 | 1 |

Per-pair labeled lines (`blazar_adaptive_pair_requests{model,family}`) report
arithmetic 104, consensus 25, plain 27, schema 26 — the four learned families,
scrapeable alongside the existing gateway gauges.

## Battery verdicts (full tables in battery/report.md)

- **Paired quality gate: PASS** — no mode shows a significant net loss vs off.
- **Non-answer invariant: PASS** — off delivered 2 non-answers (freeform_sky);
  auto and deep delivered 0. The repair ladder eliminated them.
- **Measured wins**: table_pine accuracy off 0.818 -> auto/deep 1.000 (2-0
  paired wins; repair fixed table-extraction misses). Off-mode non-answers
  eliminated outright.
- **Measured cost**: extra calls per adaptive request (2-4 on failing cases),
  deep-mode tail latency at C>=4 (search + consensus rounds on a 0.6b).

## Findings (honest, including the defect)

1. **unit_seconds_to_minutes regresses under auto/deep** (off 0.833 vs auto
   0.500 / deep 0.545, paired p=0.109 — under the paired gate, but a real
   point-estimate drop). Root cause, confirmed from raw rows: the task
   "What is 60 * 60 seconds in minutes?" is a unit-conversion ask (answer 60),
   but the deterministic arithmetic check armed on it, computed 60 * 60 = 3600,
   failed the correct "60", and burned 2-4 rounds steering the model toward
   3600 (receipts: `checks=contract,arithmetic`, `route=direct>repair>parallel`,
   `stop=no_candidate_passed`). The arming boundary in
   `crates/blazar-gateway/src/adaptive/arithmetic.rs` treats any ask verb as
   arming and never inspects the words after the expression; a
   unit-qualified expression with a second unit in the ask is a conversion,
   not a bare compute. **Fixed in the same wave**: the arming boundary now
   abstains on unit-conversion shapes (`UNIT_WORDS` in arithmetic.rs; bare
   unit-qualified counts like "compute 5 * 5 apples" keep arming). The
   after-fix probe receipt is `unit-case-after-fix.headers`: the same
   prompt rides `route=direct route_reason=no_trusted_check checks=contract
   calls=1 stop=first_pass` — the correct first attempt passes untouched,
   and three repeated answers all state 60 minutes.
2. **deep mode on a 0.6b at C>=4 shows 9 transport/gateway errors vs off's 1**
   (0.107 vs 0.012). Deep is the big-model lane by design (see the two-lane
   guidance in docs/9.USAGE.md); on a 0.6b it spends rounds the deadline then
   reclaims. Banked as the honest reliability number for this configuration,
   not as a production recommendation.
3. arith_89x3 deep 0.917 vs off 1.000: 1-5 paired, p=0.5 — consensus
   corroboration can outvote a single right first attempt on a small model;
   known semantics (selection is corroboration, not verification), noise at
   this sample size.

## Files

- `metrics-before.txt`, `metrics-after.txt` — /metrics scrapes bracketing the battery
- `battery/adaptive-report.json`, `battery/rows.jsonl`, `battery/summary.csv`,
  `battery/report.md` — full battery output (every raw row preserved)
