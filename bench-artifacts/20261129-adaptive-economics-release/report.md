# Adaptive inference A/B run

## Reproducibility receipt

- **run_key**: fac0e6ac5300eead
- **timestamp_utc**: 2026-11-29T09:03:05.956310+00:00
- **harness_version**: 6
- **blazar_version**: 0.34.3
- **base_url**: http://127.0.0.1:11597
- **model**: qwen3-4b
- **request_mode**: buffered
- **runs**: 20
- **warmup**: 2
- **seed**: 20261126
- **concurrency_ladder**: [1, 2]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **release_gate_thresholds**: {'p50_latency_ratio': 1.03, 'p95_latency_ratio': 1.05, 'throughput_ratio': 0.97}
- **python**: 3.12.3
- **output_dir**: bench-artifacts/20261129-adaptive-economics-release

## Concurrency 1 (wall 76.7 s)

Every mode together at this level: 5.477 req/s, 77.2 completion tok/s over 420 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | None/None/None | 53.4/54.0/54.2/55.7 | 1.00 |
| auto | arith_37x3 | 1.000 | None/None/None | 52.7/53.7/54.0/54.1 | 1.00 |
| auto | arith_89x3 | 1.000 | None/None/None | 53.7/54.0/54.2/54.3 | 1.00 |
| auto | freeform_sky | n/a | None/None/None | 394.6/398.2/400.0/417.3 | 1.00 |
| auto | schema_city | 1.000 | None/None/None | 92.7/93.2/93.6/94.1 | 1.00 |
| auto | table_pine | 1.000 | None/None/None | 128.5/130.8/131.9/136.0 | 1.00 |
| auto | unit_seconds_to_minutes | 1.000 | None/None/None | 425.0/426.5/426.6/429.5 | 1.00 |
| deep | arith_12x12 | 1.000 | None/None/None | 53.5/104.5/105.1/105.4 | 1.25 |
| deep | arith_37x3 | 1.000 | None/None/None | 53.3/105.1/105.2/106.3 | 1.25 |
| deep | arith_89x3 | 1.000 | None/None/None | 106.0/106.9/107.0/107.1 | 2.00 |
| deep | freeform_sky | n/a | None/None/None | 394.6/399.7/399.7/406.3 | 1.00 |
| deep | schema_city | 1.000 | None/None/None | 92.7/93.5/93.5/98.7 | 1.00 |
| deep | table_pine | 1.000 | None/None/None | 128.4/255.8/257.1/260.8 | 1.25 |
| deep | unit_seconds_to_minutes | 1.000 | None/None/None | 425.6/846.8/847.5/850.0 | 1.25 |
| off | arith_12x12 | 1.000 | None/None/None | 53.4/53.8/54.1/54.1 | n/a |
| off | arith_37x3 | 1.000 | None/None/None | 52.6/53.7/53.7/53.8 | n/a |
| off | arith_89x3 | 1.000 | None/None/None | 53.3/54.1/54.5/57.9 | n/a |
| off | freeform_sky | n/a | None/None/None | 394.3/397.5/417.5/665.4 | n/a |
| off | schema_city | 1.000 | None/None/None | 92.6/93.2/93.3/93.4 | n/a |
| off | table_pine | 1.000 | None/None/None | 128.1/129.9/130.2/130.6 | n/a |
| off | unit_seconds_to_minutes | 1.000 | None/None/None | 425.0/427.8/427.9/428.1 | n/a |

## Concurrency 2 (wall 42.1 s)

Every mode together at this level: 9.976 req/s, 139.4 completion tok/s over 420 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | None/None/None | 59.7/60.6/60.8/66.3 | 1.00 |
| auto | arith_37x3 | 1.000 | None/None/None | 59.4/60.4/60.6/60.8 | 1.00 |
| auto | arith_89x3 | 1.000 | None/None/None | 59.4/60.6/60.8/60.9 | 1.00 |
| auto | freeform_sky | n/a | None/None/None | 433.8/439.3/440.8/449.8 | 1.00 |
| auto | schema_city | 1.000 | None/None/None | 110.1/110.7/110.8/121.5 | 1.00 |
| auto | table_pine | 1.000 | None/None/None | 149.6/152.5/152.6/161.5 | 1.00 |
| auto | unit_seconds_to_minutes | 1.000 | None/None/None | 458.0/461.9/462.3/465.2 | 1.00 |
| deep | arith_12x12 | 1.000 | None/None/None | 60.1/118.8/119.4/120.1 | 1.35 |
| deep | arith_37x3 | 1.000 | None/None/None | 59.3/117.8/118.5/120.0 | 1.20 |
| deep | arith_89x3 | 1.000 | None/None/None | 60.0/118.3/118.8/118.8 | 1.30 |
| deep | freeform_sky | n/a | None/None/None | 433.0/436.1/437.3/445.2 | 1.00 |
| deep | schema_city | 1.000 | None/None/None | 110.0/110.6/110.7/115.4 | 1.00 |
| deep | table_pine | 1.000 | None/None/None | 149.9/299.8/299.8/304.1 | 1.25 |
| deep | unit_seconds_to_minutes | 1.000 | None/None/None | 461.8/916.3/923.8/926.6 | 1.25 |
| off | arith_12x12 | 1.000 | None/None/None | 59.6/61.0/61.1/66.1 | n/a |
| off | arith_37x3 | 1.000 | None/None/None | 59.4/60.5/60.5/65.7 | n/a |
| off | arith_89x3 | 1.000 | None/None/None | 59.5/60.8/61.4/64.6 | n/a |
| off | freeform_sky | n/a | None/None/None | 433.4/436.6/437.4/447.3 | n/a |
| off | schema_city | 1.000 | None/None/None | 110.2/111.0/111.4/116.6 | n/a |
| off | table_pine | 1.000 | None/None/None | 149.6/152.8/153.1/155.0 | n/a |
| off | unit_seconds_to_minutes | 1.000 | None/None/None | 458.1/462.9/463.8/466.1 | n/a |

## Latency and throughput by level (every task of a mode pooled)

Normal = answered without escalation (no receipt, or a receipt with one round). Throughput index = concurrency / mean normal latency (Little's law under the level's shared load): compare modes within one level only. Decode rate = completion tokens per second after the first token (streamed rows that reported usage).

| level | mode | normal | latency p50/p90/p95/p99 ms | TTFT p50/p95 ms | decode tok/s (rows) | throughput index |
|---|---|---|---|---|---|---|
| 1 | auto | 140 | 92.7/419.7/425.8/426.6 | n/a/n/a | n/a | 5.82 |
| 1 | deep | 100 | 106.2/424.5/426.6/847.5 | n/a/n/a | n/a | 5.09 |
| 1 | off | 140 | 92.6/421.1/426.4/428.1 | n/a/n/a | n/a | 5.77 |
| 2 | auto | 140 | 110.1/455.1/459.4/462.3 | n/a/n/a | n/a | 10.52 |
| 2 | deep | 113 | 118.0/457.9/462.2/923.8 | n/a/n/a | n/a | 10.03 |
| 2 | off | 140 | 110.2/451.6/461.4/463.8 | n/a/n/a | n/a | 10.52 |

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
| c1 | auto | 140/140 | 1.002 [1.000, 1.002] pass | 1.017 [1.013, 1.030] pass | 1.010 [0.997, 1.034] pass | pass |
| c1 | deep | 100/100 | 1.001 [0.999, 1.002] pass | 1.021 [1.013, 1.025] pass | 1.013 [0.997, 1.041] pass | pass |
| c2 | auto | 140/140 | 1.000 [0.998, 1.001] pass | 1.018 [1.015, 1.032] pass | 1.000 [0.997, 1.002] pass | pass |
| c2 | deep | 113/113 | 1.000 [0.998, 1.001] pass | 1.015 [1.009, 1.020] pass | 1.001 [0.998, 1.004] pass | pass |
| all levels | auto | 280/280 | 1.001 [1.000, 1.002] pass | 1.018 [1.015, 1.024] pass | 1.004 [0.998, 1.017] pass | pass |
| all levels | deep | 213/213 | 1.000 [0.999, 1.001] pass | 1.015 [1.014, 1.021] pass | 1.006 [0.999, 1.021] pass | pass |

PASS (no ratio beyond its limit)

## Compute economics (pooled over the ladder)

Cost per accepted answer = everything the mode spent (failed and unverifiable requests included) divided by the answers the deterministic checkers accepted. Engine time counts only the rows whose engine reported timings.

| mode | accepted / judged | calls | calls per accepted | vs off | completion tok per accepted | engine ms per accepted (rows) | escalated | extra calls | extra calls per rescue |
|---|---|---|---|---|---|---|---|---|---|
| off | 240 / 240 | 280 | 1.17 | 1.000 | 15.5 | n/a (0) | 0 | 0 | n/a |
| auto | 240 / 240 | 280 | 1.17 | 1.000 | 15.5 | 202.6 (280) | 0 | 0 | n/a |
| deep | 240 / 240 | 347 | 1.45 | 1.239 | 18.1 | 236.0 (280) | 67 | 67 | 1.00 |

## Recovery-eligible pairs (where off failed)

Eligible pairs: 0. Recovery claim: none: off never failed a checker or delivered a non-answer, so this run cannot demonstrate recovery value.

| mode | wins | losses | unanswered | exact sign-test p | supported | extra calls per win |
|---|---|---|---|---|---|---|
| auto | 0 | 0 | 0 | 1.0000 | False | n/a |
| deep | 0 | 0 | 0 | 1.0000 | False | n/a |

## Admission verdicts, stage ledger and acceptance cross-check

Buffered requests only (a passing stream carries no ledger). The cross-check compares the lane's own `accepted=` with the independent checker.

**off** - admission verdicts: none; engine time n/a ms mean over 0 rows; accepted cross-check on 0 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

**auto** - admission verdicts: green 280; engine time 173.7 ms mean over 280 rows; accepted cross-check on 240 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 280 | 179.0 | 26.9 | 13.3 |

**deep** - admission verdicts: green 280; engine time 202.3 ms mean over 280 rows; accepted cross-check on 240 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 280 | 178.9 | 26.9 | 13.3 |
| parallel | 67 | 123.9 | 26.6 | 9.2 |

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | pin mismatches | verdict |
|---|---|---|---|---|---|
| off | 280 | 0 | 0.0 | 0 | baseline |
| auto | 280 | 0 | 0.0 | 0 | ok |
| deep | 280 | 0 | 0.0 | 0 | ok |

## Server-side accounting (GET /api/adaptive/stats, lane lifetime counters)

The lanes are not keyed by mode, so the delta covers auto and deep together; a pair missing from the before-snapshot reports its whole lifetime. Cross-check: the run delta of `calls` should match the receipts' call total of the adaptive rows.

| pair | since | calls | accepted | prompt tok | completion tok | engine ms | lifetime calls per accepted |
|---|---|---|---|---|---|---|---|
| qwen3-4b|consensus | run | 307 | 240 | 8103 | 4060 | 52937 | 1.31 |
| qwen3-4b|plain | run | 240 | 240 | 6320 | 3445 | 44921 | 1.00 |
| qwen3-4b|schema | run | 80 | 80 | 2400 | 560 | 7418 | 1.00 |

## Charts

- `charts/adaptive-latency-vs-concurrency.svg`
- `charts/adaptive-calls-per-accepted.svg`

