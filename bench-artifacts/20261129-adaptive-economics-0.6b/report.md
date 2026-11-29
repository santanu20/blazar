# Adaptive inference A/B run

## Reproducibility receipt

- **run_key**: 171135d686645377
- **timestamp_utc**: 2026-11-29T09:56:41.746320+00:00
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
- **output_dir**: bench-artifacts/20261129-adaptive-economics-0.6b

## Concurrency 1 (wall 1805.7 s)

Every mode together at this level: 0.233 req/s, 593.4 completion tok/s over 420 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | None/None/None | 987.3/3751.5/3943.2/4084.5 | 1.00 |
| auto | arith_37x3 | 1.000 | None/None/None | 1038.0/1988.5/2255.4/16654.4 | 1.05 |
| auto | arith_89x3 | 1.000 | None/None/None | 1036.5/1527.3/2007.3/15957.1 | 1.05 |
| auto | freeform_sky | n/a | None/None/None | 753.7/1510.9/10751.9/10822.0 | 1.10 |
| auto | schema_city | 1.000 | None/None/None | 474.1/679.0/720.7/108584.0 | 1.05 |
| auto | table_pine | 1.000 | None/None/None | 1883.4/4302.7/11912.9/16408.2 | 1.10 |
| auto | unit_seconds_to_minutes | 0.350 | None/None/None | 943.8/2144.3/9525.4/10224.7 | 1.10 |
| deep | arith_12x12 | 1.000 | None/None/None | 1043.4/2431.0/2688.7/107917.6 | 1.15 |
| deep | arith_37x3 | 1.000 | None/None/None | 1501.6/3144.5/23754.9/115209.5 | 2.00 |
| deep | arith_89x3 | 1.000 | None/None/None | 3223.3/7878.3/17050.0/17751.8 | 3.50 |
| deep | freeform_sky | n/a | None/None/None | 774.0/1385.6/1533.5/12067.7 | 1.05 |
| deep | schema_city | 1.000 | None/None/None | 512.5/1247.8/14881.7/110983.1 | 1.10 |
| deep | table_pine | 1.000 | None/None/None | 12790.5/49651.9/49946.6/50312.2 | 4.50 |
| deep | unit_seconds_to_minutes | 0.550 | None/None/None | 6844.7/11384.0/19960.0/27148.4 | 5.00 |
| off | arith_12x12 | 1.000 | None/None/None | 935.3/2112.7/2488.2/3473.0 | n/a |
| off | arith_37x3 | 1.000 | None/None/None | 883.3/1428.0/1440.5/2503.6 | n/a |
| off | arith_89x3 | 0.950 | None/None/None | 1053.6/1569.3/3088.3/14469.5 | n/a |
| off | freeform_sky | n/a | None/None/None | 724.4/1708.2/8989.2/9714.4 | n/a |
| off | schema_city | 1.000 | None/None/None | 544.0/989.2/1010.2/1150.0 | n/a |
| off | table_pine | 0.900 | None/None/None | 1762.2/3872.3/10442.4/11364.1 | n/a |
| off | unit_seconds_to_minutes | 0.400 | None/None/None | 1084.4/3097.1/3985.7/108050.1 | n/a |

## Latency and throughput by level (every task of a mode pooled)

Normal = answered without escalation (no receipt, or a receipt with one round). Throughput index = concurrency / mean normal latency (Little's law under the level's shared load): compare modes within one level only. Decode rate = completion tokens per second after the first token (streamed rows that reported usage).

| level | mode | normal | latency p50/p90/p95/p99 ms | TTFT p50/p95 ms | decode tok/s (rows) | throughput index |
|---|---|---|---|---|---|---|
| 1 | auto | 131 | 1019.2/2574.1/10224.7/16654.4 | n/a/n/a | n/a | 0.85 |
| 1 | deep | 64 | 1904.7/17751.8/32140.2/110983.1 | n/a/n/a | n/a | 1.11 |
| 1 | off | 140 | 958.4/2512.9/3872.3/14469.5 | n/a/n/a | n/a | 0.44 |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_37x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_89x3 | 0.950 | 1.000 | 1.000 | 1-0, p=1.000 | 1-0, p=1.000 | 1/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 2/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 0.900 | 1.000 | 1.000 | 2-0, p=1.000 | 2-0, p=1.000 | 2/0/0 |
| unit_seconds_to_minutes | 0.400 | 0.350 | 0.550 | 4-5, p=0.500 | 7-4, p=0.887 | 1/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
PASS

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
FAIL:
- unit_seconds_to_minutes: auto pooled accuracy 0.35 below off 0.4

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
PASS

## Normal-request release gates (against off)

Normal-request latency p50 may regress by at most 3%, p95 by at most 5%, and the throughput index by at most 3%. A ratio inside its limit is `pass` only when a paired bootstrap over the shared (case, run) blocks puts its whole 95% interval inside the limit too; `unproven` means inside the limit but not shown (enlarge the run); `fail` fails the run.

| scope | mode | normal n (mode/off) | p50 latency ratio [95% CI] | p95 latency ratio | throughput ratio | verdict |
|---|---|---|---|---|---|---|
| c1 | auto | 131/131 | 0.959 [0.859, 1.049] unproven | 2.380 [1.812, 3.571] fail | 2.007 [1.118, 3.448] pass | fail |
| c1 | deep | 64/64 | 0.970 [0.846, 1.148] unproven | 1.665 [1.500, 3.436] fail | 1.314 [0.971, 1.808] pass | fail |
| all levels | auto | 131/131 | 0.959 [0.870, 1.049] unproven | 2.380 [1.786, 3.571] fail | 2.007 [1.060, 3.530] pass | fail |
| all levels | deep | 64/64 | 0.970 [0.837, 1.181] unproven | 1.665 [1.454, 2.457] fail | 1.314 [0.991, 1.762] pass | fail |

FAIL:
- c1 auto p95_latency ratio 2.3795 beyond the limit 1.05
- c1 deep p95_latency ratio 1.6647 beyond the limit 1.05
- all levels auto p95_latency ratio 2.3795 beyond the limit 1.05
- all levels deep p95_latency ratio 1.6647 beyond the limit 1.05

Inside the limit but not proven by this run's sample size:
- c1 auto p50_latency: inside the limit, interval too wide
- c1 deep p50_latency: inside the limit, interval too wide
- all levels auto p50_latency: inside the limit, interval too wide
- all levels deep p50_latency: inside the limit, interval too wide

## Compute economics (pooled over the ladder)

Cost per accepted answer = everything the mode spent (failed and unverifiable requests included) divided by the answers the deterministic checkers accepted. Engine time counts only the rows whose engine reported timings.

| mode | accepted / judged | calls | calls per accepted | vs off | completion tok per accepted | engine ms per accepted (rows) | escalated | extra calls | extra calls per rescue |
|---|---|---|---|---|---|---|---|---|---|
| off | 105 / 120 | 140 | 1.33 | 1.000 | 1461.8 | n/a (0) | 0 | 0 | n/a |
| auto | 107 / 120 | 149 | 1.39 | 1.045 | 1890.8 | 3248.4 (140) | 9 | 9 | 1.80 |
| deep | 111 / 120 | 366 | 3.30 | 2.473 | 6446.8 | 9795.4 (140) | 76 | 226 | 3.42 |

## Recovery-eligible pairs (where off failed)

Eligible pairs: 17. Recovery claim: measured on the eligible pairs.

| mode | wins | losses | unanswered | exact sign-test p | supported | extra calls per win |
|---|---|---|---|---|---|---|
| auto | 9 | 8 | 0 | 0.5000 | False | 0.11 |
| deep | 12 | 5 | 0 | 0.0717 | False | 5.00 |

## Admission verdicts, stage ledger and acceptance cross-check

Buffered requests only (a passing stream carries no ledger). The cross-check compares the lane's own `accepted=` with the independent checker.

**off** - admission verdicts: none; engine time n/a ms mean over 0 rows; accepted cross-check on 0 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

**auto** - admission verdicts: amber:host_degraded 60, green 52, red:host_pressure 28; engine time 2482.7 ms mean over 140 rows; accepted cross-check on 120 rows: 13 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 140 | 2501.7 | 26.9 | 1429.6 |
| repair | 9 | 1564.6 | 128.6 | 241.6 |

**deep** - admission verdicts: amber:host_degraded 60, green 52, red:host_pressure 28; engine time 7766.3 ms mean over 140 rows; accepted cross-check on 120 rows: 9 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 140 | 3360.9 | 26.9 | 1668.3 |
| parallel | 66 | 9418.5 | 99.0 | 7014.8 |
| repair | 11 | 2620.0 | 131.4 | 1732.7 |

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
| qwen3-0.6b|consensus | run | 344 | 120 | 10899 | 679077 | 954271 | 2.86 |
| qwen3-0.6b|plain | run | 128 | 120 | 4198 | 182342 | 230684 | 1.06 |
| qwen3-0.6b|schema | run | 43 | 40 | 1557 | 56496 | 249906 | 1.07 |

## Charts

- `charts/adaptive-latency-vs-concurrency.svg`
- `charts/adaptive-calls-per-accepted.svg`

