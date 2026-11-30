# Adaptive inference A/B run

## Reproducibility receipt

- **run_key**: 79abcab40deb8392
- **timestamp_utc**: 2026-11-29T09:04:30.975283+00:00
- **harness_version**: 6
- **blazar_version**: 0.34.3
- **base_url**: http://127.0.0.1:11597
- **model**: qwen3-4b
- **request_mode**: stream
- **runs**: 20
- **warmup**: 2
- **seed**: 20261126
- **concurrency_ladder**: [1]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **release_gate_thresholds**: {'p50_latency_ratio': 1.03, 'p95_latency_ratio': 1.05, 'throughput_ratio': 0.97}
- **python**: 3.12.3
- **output_dir**: bench-artifacts/20261129-adaptive-economics-release-stream

## Concurrency 1 (wall 77.0 s)

Every mode together at this level: 5.452 req/s, 76.2 completion tok/s over 420 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 14.7/15.3/17.2 | 52.5/53.8/53.9/55.9 | n/a |
| auto | arith_37x3 | 1.000 | 14.7/15.1/16.7 | 52.5/53.3/53.9/54.0 | n/a |
| auto | arith_89x3 | 1.000 | 14.9/15.4/16.2 | 53.6/54.1/54.2/55.3 | n/a |
| auto | freeform_sky | n/a | 15.2/15.8/17.5 | 402.9/404.4/404.4/427.4 | n/a |
| auto | schema_city | 1.000 | 92.7/94.0/94.2 | 92.9/93.9/94.2/94.4 | 1.00 |
| auto | table_pine | 1.000 | 15.1/15.8/17.3 | 130.3/131.6/132.1/132.2 | n/a |
| auto | unit_seconds_to_minutes | 1.000 | 15.0/15.7/19.6 | 426.8/429.4/430.2/430.4 | n/a |
| deep | arith_12x12 | 1.000 | 53.1/105.5/106.2 | 53.3/105.4/105.6/106.3 | 1.25 |
| deep | arith_37x3 | 1.000 | 52.7/106.1/106.4 | 52.8/105.6/106.3/106.6 | 1.25 |
| deep | arith_89x3 | 1.000 | 53.9/107.0/108.1 | 54.0/106.4/107.1/108.3 | 1.25 |
| deep | freeform_sky | n/a | 15.3/431.9/681.8 | 402.2/431.7/432.0/682.1 | 1.00 |
| deep | schema_city | 1.000 | 92.5/93.5/99.1 | 92.7/93.5/93.6/99.2 | 1.00 |
| deep | table_pine | 1.000 | 131.3/261.2/262.0 | 131.4/259.7/261.3/262.2 | 1.25 |
| deep | unit_seconds_to_minutes | 1.000 | 426.7/855.1/855.1 | 426.8/854.4/855.2/855.3 | 1.25 |
| off | arith_12x12 | 1.000 | 14.7/15.2/15.2 | 52.3/53.7/53.8/54.0 | n/a |
| off | arith_37x3 | 1.000 | 14.6/15.0/15.2 | 52.3/52.8/52.9/53.2 | n/a |
| off | arith_89x3 | 1.000 | 14.9/15.7/18.3 | 53.5/54.0/57.1/334.1 | n/a |
| off | freeform_sky | n/a | 15.0/16.4/20.9 | 401.7/409.8/426.7/429.7 | n/a |
| off | schema_city | 1.000 | 15.2/15.6/15.7 | 92.2/93.0/93.1/93.2 | n/a |
| off | table_pine | 1.000 | 15.0/15.4/15.5 | 130.2/131.5/131.5/132.1 | n/a |
| off | unit_seconds_to_minutes | 1.000 | 15.1/15.3/16.8 | 426.8/429.1/429.7/429.8 | n/a |

## Latency and throughput by level (every task of a mode pooled)

Normal = answered without escalation (no receipt, or a receipt with one round). Throughput index = concurrency / mean normal latency (Little's law under the level's shared load): compare modes within one level only. Decode rate = completion tokens per second after the first token (streamed rows that reported usage).

| level | mode | normal | latency p50/p90/p95/p99 ms | TTFT p50/p95 ms | decode tok/s (rows) | throughput index |
|---|---|---|---|---|---|---|
| 1 | auto | 140 | 92.9/426.1/428.4/430.2 | 15.1/93.0 | 90.3 (140) | 5.77 |
| 1 | deep | 115 | 105.5/426.8/431.7/855.2 | 92.5/429.1 | 364.7 (140) | 5.47 |
| 1 | off | 140 | 92.2/426.5/427.6/429.7 | 15.0/15.6 | 83.1 (140) | 5.71 |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_37x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_89x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| unit_seconds_to_minutes | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
PASS

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
PASS

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
PASS

## Normal-request release gates (against off)

Normal-request latency p50 may regress by at most 3%, p95 by at most 5%, and the throughput index by at most 3%. A ratio inside its limit is `pass` only when a paired bootstrap over the shared (case, run) blocks puts its whole 95% interval inside the limit too; `unproven` means inside the limit but not shown (enlarge the run); `fail` fails the run.

| scope | mode | normal n (mode/off) | p50 latency ratio [95% CI] | p95 latency ratio | throughput ratio | verdict |
|---|---|---|---|---|---|---|
| c1 | auto | 140/140 | 1.002 [1.001, 1.004] pass | 1.021 [1.015, 1.032] pass | 1.011 [0.996, 1.037] pass | pass |
| c1 | deep | 115/115 | 1.004 [1.002, 1.006] pass | 1.030 [1.019, 1.065] unproven | 0.997 [0.957, 1.038] unproven | unproven |
| all levels | auto | 140/140 | 1.002 [1.001, 1.004] pass | 1.021 [1.015, 1.032] pass | 1.011 [0.996, 1.036] pass | pass |
| all levels | deep | 115/115 | 1.004 [1.002, 1.006] pass | 1.030 [1.019, 1.065] unproven | 0.997 [0.958, 1.037] unproven | unproven |

PASS (no ratio beyond its limit)

Inside the limit but not proven by this run's sample size:
- c1 deep p95_latency: inside the limit, interval too wide
- c1 deep throughput: inside the limit, interval too wide
- all levels deep p95_latency: inside the limit, interval too wide
- all levels deep throughput: inside the limit, interval too wide

## Compute economics (pooled over the ladder)

Cost per accepted answer = everything the mode spent (failed and unverifiable requests included) divided by the answers the deterministic checkers accepted. Engine time counts only the rows whose engine reported timings.

| mode | accepted / judged | calls | calls per accepted | vs off | completion tok per accepted | engine ms per accepted (rows) | escalated | extra calls | extra calls per rescue |
|---|---|---|---|---|---|---|---|---|---|
| off | 120 / 120 | 140 | 1.17 | 1.000 | 15.5 | n/a (0) | 0 | 0 | n/a |
| auto | 120 / 120 | 140 | 1.17 | 1.000 | 15.5 | 15.0 (20) | 0 | 0 | n/a |
| deep | 120 / 120 | 165 | 1.38 | 1.178 | 17.8 | 178.4 (125) | 25 | 25 | 1.00 |

## Recovery-eligible pairs (where off failed)

Eligible pairs: 0. Recovery claim: none: off never failed a checker or delivered a non-answer, so this run cannot demonstrate recovery value.

| mode | wins | losses | unanswered | exact sign-test p | supported | extra calls per win |
|---|---|---|---|---|---|---|
| auto | 0 | 0 | 0 | 1.0000 | False | n/a |
| deep | 0 | 0 | 0 | 1.0000 | False | n/a |

## Admission verdicts, stage ledger and acceptance cross-check

Buffered requests only (a passing stream carries no ledger). The cross-check compares the lane's own `accepted=` with the independent checker.

**off** - admission verdicts: none; engine time n/a ms mean over 0 rows; accepted cross-check on 0 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

**auto** - admission verdicts: green 20; engine time 89.8 ms mean over 20 rows; accepted cross-check on 20 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 20 | 90.9 | 30.0 | 7.0 |

**deep** - admission verdicts: green 125; engine time 171.3 ms mean over 125 rows; accepted cross-check on 120 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 125 | 146.3 | 27.8 | 11.2 |
| parallel | 25 | 142.1 | 27.8 | 11.0 |

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | pin mismatches | verdict |
|---|---|---|---|---|---|
| off | 140 | 0 | 0.0 | 0 | baseline |
| auto | 140 | 0 | 0.0 | 0 | ok |
| deep | 140 | 0 | 0.0 | 0 | ok |

## Server-side accounting (GET /api/adaptive/stats, lane lifetime counters)

The lanes are not keyed by mode, so the delta covers auto and deep together; a pair missing from the before-snapshot reports its whole lifetime. Cross-check: the run delta of `calls` should match the receipts' call total of the adaptive rows.

| pair | since | calls | accepted | prompt tok | completion tok | engine ms | lifetime calls per accepted |
|---|---|---|---|---|---|---|---|
| qwen3-4b|consensus | run | 145 | 120 | 3855 | 2001 | 19614 | 1.27 |
| qwen3-4b|plain | run | 120 | 120 | 3160 | 1722 | 0 | 1.00 |
| qwen3-4b|schema | run | 40 | 40 | 1200 | 280 | 3589 | 1.00 |

## Charts

- `charts/adaptive-latency-vs-concurrency.svg`
- `charts/adaptive-ttft-vs-concurrency.svg`
- `charts/adaptive-calls-per-accepted.svg`

