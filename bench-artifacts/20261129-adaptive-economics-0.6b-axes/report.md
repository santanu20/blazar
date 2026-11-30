# Adaptive inference A/B run

## Reproducibility receipt

- **run_key**: 171135d686645377
- **timestamp_utc**: 2026-11-30T03:27:42.845942+00:00
- **harness_version**: 6
- **blazar_version**: 0.34.3
- **base_url**: http://127.0.0.1:11597
- **model**: qwen3-0.6b
- **request_mode**: buffered
- **runs**: 20
- **warmup**: 2
- **seed**: 20261126
- **concurrency_ladder**: [1]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **release_gate_thresholds**: {'p50_latency_ratio': 1.03, 'p95_latency_ratio': 1.05, 'throughput_ratio': 0.97}
- **python**: 3.12.3
- **output_dir**: /tmp/opencode/pr17-c0/axes-campaign

## Concurrency 1 (wall 1798.1 s)

Every mode together at this level: 0.234 req/s, 499.9 completion tok/s over 420 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | None/None/None | 1218.7/3104.8/3880.2/16365.8 | 1.05 |
| auto | arith_37x3 | 1.000 | None/None/None | 888.9/14613.5/105863.3/110016.4 | 1.15 |
| auto | arith_89x3 | 1.000 | None/None/None | 965.7/1276.5/1383.3/1500.1 | 1.00 |
| auto | freeform_sky | n/a | None/None/None | 728.3/2218.8/12082.7/12509.4 | 1.10 |
| auto | schema_city | 1.000 | None/None/None | 498.3/11474.6/12665.2/13485.8 | 1.40 |
| auto | table_pine | 1.000 | None/None/None | 2358.0/11096.8/13057.8/14276.4 | 1.21 |
| auto | unit_seconds_to_minutes | 0.400 | None/None/None | 826.6/2143.9/2157.3/2344.0 | 1.00 |
| deep | arith_12x12 | 1.000 | None/None/None | 2596.3/14059.4/14282.9/14957.4 | 3.00 |
| deep | arith_37x3 | 0.950 | None/None/None | 2109.1/13075.8/14635.6/15409.9 | 3.75 |
| deep | arith_89x3 | 1.000 | None/None/None | 1986.6/7003.3/7379.2/8534.3 | 3.50 |
| deep | freeform_sky | n/a | None/None/None | 719.9/7900.9/9413.6/12951.5 | 1.65 |
| deep | schema_city | 1.000 | None/None/None | 421.2/1728.6/3349.2/13063.8 | 1.15 |
| deep | table_pine | 1.000 | None/None/None | 12283.1/17904.0/18371.5/20280.1 | 4.50 |
| deep | unit_seconds_to_minutes | 0.450 | None/None/None | 4120.0/10179.5/11753.2/12679.7 | 4.50 |
| off | arith_12x12 | 0.800 | None/None/None | 1159.2/11511.9/109246.7/110448.6 | n/a |
| off | arith_37x3 | 0.900 | None/None/None | 943.8/3023.6/13929.0/106446.0 | n/a |
| off | arith_89x3 | 1.000 | None/None/None | 1016.3/1303.0/1415.4/1583.2 | n/a |
| off | freeform_sky | n/a | None/None/None | 740.8/1244.0/1276.5/1469.6 | n/a |
| off | schema_city | 1.000 | None/None/None | 514.8/910.9/916.4/940.3 | n/a |
| off | table_pine | 0.850 | None/None/None | 1561.9/9207.2/10058.0/15538.0 | n/a |
| off | unit_seconds_to_minutes | 0.500 | None/None/None | 1037.3/2255.9/2285.7/3363.7 | n/a |

## Latency and throughput by level (every task of a mode pooled)

Normal = answered without escalation (no receipt, or a receipt with one round). Throughput index = concurrency / mean normal latency (Little's law under the level's shared load): compare modes within one level only. Decode rate = completion tokens per second after the first token (streamed rows that reported usage).

| level | mode | normal | latency p50/p90/p95/p99 ms | TTFT p50/p95 ms | decode tok/s (rows) | throughput index |
|---|---|---|---|---|---|---|
| 1 | auto | 124 | 966.4/4455.1/12665.2/105863.3 | n/a/n/a | n/a | 0.86 |
| 1 | deep | 34 | 2393.7/13586.8/14957.4/18371.5 | n/a/n/a | n/a | 1.74 |
| 1 | off | 140 | 983.2/2467.2/9207.2/109246.7 | n/a/n/a | n/a | 0.26 |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 0.800 | 1.000 | 1.000 | 4-0, p=1.000 | 4-0, p=1.000 | 3/0/0 |
| arith_37x3 | 0.900 | 1.000 | 0.950 | 2-0, p=1.000 | 1-0, p=1.000 | 2/0/0 |
| arith_89x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 0.850 | 1.000 | 1.000 | 3-0, p=1.000 | 3-0, p=1.000 | 3/0/0 |
| unit_seconds_to_minutes | 0.500 | 0.400 | 0.450 | 4-6, p=0.377 | 5-6, p=0.500 | 0/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
PASS

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
FAIL:
- unit_seconds_to_minutes: auto pooled accuracy 0.4 below off 0.5
- unit_seconds_to_minutes: deep pooled accuracy 0.45 below off 0.5

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
PASS

## Normal-request release gates (against off)

Normal-request latency p50 may regress by at most 3%, p95 by at most 5%, and the throughput index by at most 3%. A ratio inside its limit is `pass` only when a paired bootstrap over the shared (case, run) blocks puts its whole 95% interval inside the limit too; `unproven` means inside the limit but not shown (enlarge the run); `fail` fails the run.

| scope | mode | normal n (mode/off) | p50 latency ratio [95% CI] | p95 latency ratio | throughput ratio | verdict |
|---|---|---|---|---|---|---|
| c1 | auto | 124/124 | 0.957 [0.876, 1.020] pass | 2.743 [1.781, 3.699] fail | 3.563 [1.322, 6.173] pass | fail |
| c1 | deep | 34/34 | 0.815 [0.709, 0.905] pass | 1.385 [1.058, 1.728] fail | 1.224 [1.084, 1.351] pass | fail |
| all levels | auto | 124/124 | 0.957 [0.876, 1.020] pass | 2.743 [1.781, 3.699] fail | 3.563 [1.390, 6.523] pass | fail |
| all levels | deep | 34/34 | 0.815 [0.725, 0.905] pass | 1.385 [1.058, 1.728] fail | 1.224 [1.087, 1.363] pass | fail |

FAIL:
- c1 auto p95_latency ratio 2.7426 beyond the limit 1.05
- c1 deep p95_latency ratio 1.3852 beyond the limit 1.05
- all levels auto p95_latency ratio 2.7426 beyond the limit 1.05
- all levels deep p95_latency ratio 1.3852 beyond the limit 1.05

## Compute economics (pooled over the ladder)

Cost per accepted answer = everything the mode spent (failed and unverifiable requests included) divided by the answers the deterministic checkers accepted. Engine time counts only the rows whose engine reported timings.

| mode | accepted / judged | calls | calls per accepted | vs off | completion tok per accepted | engine ms per accepted (rows) | escalated | extra calls | extra calls per rescue |
|---|---|---|---|---|---|---|---|---|---|
| off | 101 / 120 | 140 | 1.39 | 1.000 | 1846.1 | n/a (0) | 0 | 0 | n/a |
| auto | 107 / 119 | 157 | 1.47 | 1.058 | 2663.4 | 4694.1 (139) | 15 | 18 | 1.39 |
| deep | 108 / 120 | 441 | 4.08 | 2.946 | 3957.0 | 6622.9 (140) | 106 | 301 | 3.31 |

## Recovery-eligible pairs (where off failed)

Eligible pairs: 19. Recovery claim: measured on the eligible pairs.

| mode | wins | losses | unanswered | exact sign-test p | supported | extra calls per win |
|---|---|---|---|---|---|---|
| auto | 13 | 6 | 0 | 0.0835 | False | 0.00 |
| deep | 13 | 6 | 0 | 0.0835 | False | 3.77 |

## Admission verdicts, stage ledger and acceptance cross-check

Buffered requests only (a passing stream carries no ledger). The cross-check compares the lane's own `accepted=` with the independent checker.

**off** - admission verdicts: none; engine time n/a ms mean over 0 rows; accepted cross-check on 0 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

**auto** - admission verdicts: amber:host_degraded 48, green 91; engine time 3613.5 ms mean over 139 rows; accepted cross-check on 119 rows: 11 accepted by the lane but failed by the checker, 10 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 139 | 3561.9 | 26.8 | 2018.3 |
| parallel | 1 | 1008.0 | 90.0 | 608.0 |
| repair | 15 | 1441.7 | 127.3 | 255.9 |

**deep** - admission verdicts: amber:host_degraded 47, green 93; engine time 5109.1 ms mean over 140 rows; accepted cross-check on 120 rows: 11 accepted by the lane but failed by the checker, 9 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 140 | 1985.0 | 26.9 | 1665.5 |
| parallel | 94 | 4626.6 | 87.0 | 2033.1 |
| repair | 12 | 1307.4 | 131.2 | 256.2 |

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | pin mismatches | verdict |
|---|---|---|---|---|---|
| off | 140 | 0 | 0.0 | 0 | baseline |
| auto | 140 | 1 | 0.007 | 0 | more errors than off |
| deep | 140 | 0 | 0.0 | 0 | ok |

## Server-side accounting (GET /api/adaptive/stats, lane lifetime counters)

The lanes are not keyed by mode, so the delta covers auto and deep together; a pair missing from the before-snapshot reports its whole lifetime. Cross-check: the run delta of `calls` should match the receipts' call total of the adaptive rows.

| pair | since | calls | accepted | prompt tok | completion tok | engine ms | lifetime calls per accepted |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b|chat | run | 22 | 19 | 622 | 38518 | 36553 | 1.14 |
| qwen3-0.6b|consensus | run | 418 | 108 | 12530 | 405625 | 690906 | 3.89 |
| qwen3-0.6b|reasoning | run | 109 | 88 | 3991 | 193198 | 420140 | 1.24 |
| qwen3-0.6b|schema | run | 51 | 40 | 2271 | 92518 | 82042 | 1.25 |

## Charts

- `charts/adaptive-latency-vs-concurrency.svg`
- `charts/adaptive-calls-per-accepted.svg`

