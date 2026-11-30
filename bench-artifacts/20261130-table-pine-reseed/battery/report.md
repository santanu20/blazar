# Adaptive inference A/B run

## Reproducibility receipt

- **run_key**: 29b91773f126ce23
- **timestamp_utc**: 2026-11-30T10:03:20.136100+00:00
- **harness_version**: 6
- **blazar_version**: 0.34.3
- **base_url**: http://127.0.0.1:8907
- **model**: qwen3-0.6b:q4_0
- **request_mode**: stream
- **runs**: 3
- **warmup**: 1
- **seed**: 20261127
- **concurrency_ladder**: [1, 2, 4, 8]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **release_gate_thresholds**: {'p50_latency_ratio': 1.03, 'p95_latency_ratio': 1.05, 'throughput_ratio': 0.97}
- **python**: 3.12.3
- **output_dir**: bench-artifacts/20261130-table-pine-reseed/battery

## Concurrency 1 (wall 136.2 s)

Every mode together at this level: 0.463 req/s, 534.3 completion tok/s over 63 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 1046.1/14272.4/14272.4 | 1046.3/14272.5/14272.5/14272.5 | 1.33 |
| auto | arith_37x3 | 1.000 | 1080.9/1207.1/1207.1 | 1081.1/1207.2/1207.2/1207.2 | 1.00 |
| auto | arith_89x3 | 1.000 | 926.5/1449.3/1449.3 | 926.6/1449.5/1449.5/1449.5 | 1.00 |
| auto | freeform_sky | n/a | 15.6/16.9/16.9 | 728.8/14362.5/14362.5/14362.5 | 2.00 |
| auto | schema_city | 1.000 | 727.7/770.9/770.9 | 727.8/771.0/771.0/771.0 | 1.00 |
| auto | table_pine | 1.000 | 21.5/30.9/30.9 | 1249.2/1363.8/1363.8/1363.8 | n/a |
| auto | unit_seconds_to_minutes | 1.000 | 26.9/38.7/38.7 | 1610.4/2020.9/2020.9/2020.9 | n/a |
| deep | arith_12x12 | 1.000 | 1133.0/1330.8/1330.8 | 1133.2/1330.9/1330.9/1330.9 | 1.00 |
| deep | arith_37x3 | 1.000 | 823.0/4153.5/4153.5 | 823.2/4153.7/4153.7/4153.7 | 1.33 |
| deep | arith_89x3 | 1.000 | 959.9/1015.4/1015.4 | 960.1/1015.6/1015.6/1015.6 | 1.00 |
| deep | freeform_sky | n/a | 849.1/1122.1/1122.1 | 849.3/1122.2/1122.2/1122.2 | 1.00 |
| deep | schema_city | 1.000 | 590.4/1212.5/1212.5 | 590.5/1212.6/1212.6/1212.6 | 1.00 |
| deep | table_pine | 1.000 | 3576.8/16874.3/16874.3 | 3576.9/16874.4/16874.4/16874.4 | 3.67 |
| deep | unit_seconds_to_minutes | 0.667 | 8831.4/12423.0/12423.0 | 8831.6/12423.2/12423.2/12423.2 | 5.33 |
| off | arith_12x12 | 1.000 | 23.0/24.7/24.7 | 827.2/927.6/927.6/927.6 | n/a |
| off | arith_37x3 | 1.000 | 21.8/32.4/32.4 | 1518.3/1745.9/1745.9/1745.9 | n/a |
| off | arith_89x3 | 1.000 | 20.8/25.5/25.5 | 1100.5/1290.1/1290.1/1290.1 | n/a |
| off | freeform_sky | n/a | 10.8/73.3/73.3 | 659.8/774.7/774.7/774.7 | n/a |
| off | schema_city | 1.000 | 22.1/35.2/35.2 | 555.0/669.1/669.1/669.1 | n/a |
| off | table_pine | 1.000 | 25.7/25.9/25.9 | 1335.7/3354.2/3354.2/3354.2 | n/a |
| off | unit_seconds_to_minutes | 0.333 | 36.6/115.8/115.8 | 642.8/3512.5/3512.5/3512.5 | n/a |

## Concurrency 2 (wall 199.4 s)

Every mode together at this level: 0.316 req/s, 210.3 completion tok/s over 63 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 1391.2/2289.5/2289.5 | 1391.3/2289.6/2289.6/2289.6 | 1.00 |
| auto | arith_37x3 | 1.000 | 8091.2/9945.3/9945.3 | 8091.4/9945.4/9945.4/9945.4 | 1.33 |
| auto | arith_89x3 | 1.000 | 2413.2/3287.3/3287.3 | 2413.3/3287.5/3287.5/3287.5 | 1.00 |
| auto | freeform_sky | n/a | 27.2/36.7/36.7 | 798.2/900.7/900.7/900.7 | n/a |
| auto | schema_city | 1.000 | 747.4/815.1/815.1 | 747.5/815.3/815.3/815.3 | 1.00 |
| auto | table_pine | 1.000 | 47.5/91.2/91.2 | 5516.8/6805.0/6805.0/6805.0 | n/a |
| auto | unit_seconds_to_minutes | 0.333 | 21.5/29.7/29.7 | 1404.6/2100.5/2100.5/2100.5 | n/a |
| deep | arith_12x12 | 1.000 | 1490.3/1718.2/1718.2 | 1490.4/1718.3/1718.3/1718.3 | 1.00 |
| deep | arith_37x3 | 1.000 | 1957.7/2677.6/2677.6 | 1957.8/2677.7/2677.7/2677.7 | 1.00 |
| deep | arith_89x3 | 1.000 | 2022.0/3527.3/3527.3 | 2022.1/3527.4/3527.4/3527.4 | 1.00 |
| deep | freeform_sky | n/a | 635.7/1180.9/1180.9 | 635.9/1181.1/1181.1/1181.1 | 1.00 |
| deep | schema_city | 1.000 | 469.2/772.6/772.6 | 469.4/772.8/772.8/772.8 | 1.00 |
| deep | table_pine | 1.000 | 33698.0/38306.0/38306.0 | 33698.1/38306.1/38306.1/38306.1 | 5.33 |
| deep | unit_seconds_to_minutes | 0.667 | 9382.9/15293.9/15293.9 | 9383.1/15294.0/15294.0/15294.0 | 5.33 |
| off | arith_12x12 | 1.000 | 29.1/39.8/39.8 | 1619.5/8704.2/8704.2/8704.2 | n/a |
| off | arith_37x3 | 0.667 | 1678.2/2494.1/2494.1 | 2273.7/135725.9/135725.9/135725.9 | n/a |
| off | arith_89x3 | 1.000 | 1023.1/1034.2/1034.2 | 2018.7/2345.7/2345.7/2345.7 | n/a |
| off | freeform_sky | n/a | 19.4/23.7/23.7 | 654.1/1726.3/1726.3/1726.3 | n/a |
| off | schema_city | 1.000 | 16.8/19.0/19.0 | 555.9/656.5/656.5/656.5 | n/a |
| off | table_pine | 0.333 | 22.5/46.0/46.0 | 8434.8/12754.2/12754.2/12754.2 | n/a |
| off | unit_seconds_to_minutes | 0.667 | 20.4/42.9/42.9 | 1420.6/1876.0/1876.0/1876.0 | n/a |

## Concurrency 4 (wall 87.3 s)

Every mode together at this level: 0.721 req/s, 525.5 completion tok/s over 63 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 7289.9/9118.1/9118.1 | 7290.1/9118.3/9118.3/9118.3 | 1.00 |
| auto | arith_37x3 | 1.000 | 1959.2/3356.7/3356.7 | 1959.3/3356.8/3356.8/3356.8 | 1.00 |
| auto | arith_89x3 | 1.000 | 1531.9/13091.2/13091.2 | 1532.0/13091.4/13091.4/13091.4 | 1.00 |
| auto | freeform_sky | n/a | 22.0/53.6/53.6 | 1164.7/3177.8/3177.8/3177.8 | n/a |
| auto | schema_city | 1.000 | 3400.9/11872.8/11872.8 | 3401.1/11873.0/11873.0/11873.0 | 1.33 |
| auto | table_pine | 1.000 | 3670.0/4602.1/4602.1 | 5880.8/8358.1/8358.1/8358.1 | n/a |
| auto | unit_seconds_to_minutes | 0.667 | 47.9/10646.0/10646.0 | 3589.7/13615.0/13615.0/13615.0 | n/a |
| deep | arith_12x12 | 1.000 | 3924.8/8747.4/8747.4 | 3924.9/8747.5/8747.5/8747.5 | 1.00 |
| deep | arith_37x3 | 1.000 | 2271.0/4830.0/4830.0 | 2271.2/4830.1/4830.1/4830.1 | 1.33 |
| deep | arith_89x3 | 1.000 | 4036.4/7505.3/7505.3 | 4036.5/7505.5/7505.5/7505.5 | 1.00 |
| deep | freeform_sky | n/a | 2080.9/2255.7/2255.7 | 2081.1/2255.9/2255.9/2255.9 | 1.00 |
| deep | schema_city | 1.000 | 1710.2/2148.7/2148.7 | 1710.4/2148.9/2148.9/2148.9 | 1.00 |
| deep | table_pine | 1.000 | 4402.3/8728.4/8728.4 | 4402.4/8728.6/8728.6/8728.6 | 1.00 |
| deep | unit_seconds_to_minutes | 0.000 | 13546.8/14410.1/14410.1 | 13547.0/14410.3/14410.3/14410.3 | 3.00 |
| off | arith_12x12 | 1.000 | 3239.5/7334.2/7334.2 | 8278.9/12786.0/12786.0/12786.0 | n/a |
| off | arith_37x3 | 0.667 | 1468.6/2047.3/2047.3 | 3498.0/18554.3/18554.3/18554.3 | n/a |
| off | arith_89x3 | 1.000 | 3901.0/10411.0/10411.0 | 8178.5/11226.4/11226.4/11226.4 | n/a |
| off | freeform_sky | n/a | 26.6/32.0/32.0 | 1211.9/1428.9/1428.9/1428.9 | n/a |
| off | schema_city | 1.000 | 1946.6/12779.7/12779.7 | 2547.7/13264.5/13264.5/13264.5 | n/a |
| off | table_pine | 1.000 | 2786.5/5581.0/5581.0 | 6721.6/7613.4/7613.4/7613.4 | n/a |
| off | unit_seconds_to_minutes | 0.333 | 25.9/4746.1/4746.1 | 3393.5/5856.9/5856.9/5856.9 | n/a |

## Concurrency 8 (wall 188.8 s)

Every mode together at this level: 0.334 req/s, 210.8 completion tok/s over 63 requests.

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p90/p95/p99 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 11708.5/13349.7/13349.7 | 11708.7/13349.8/13349.8/13349.8 | 1.00 |
| auto | arith_37x3 | 1.000 | 3251.5/5039.3/5039.3 | 3251.6/5039.4/5039.4/5039.4 | 1.00 |
| auto | arith_89x3 | 1.000 | 2663.4/3528.9/3528.9 | 2663.5/3529.1/3529.1/3529.1 | 1.00 |
| auto | freeform_sky | n/a | 1993.7/2255.8/2255.8 | 3125.9/3336.3/3336.3/3336.3 | n/a |
| auto | schema_city | 1.000 | 6812.9/7550.0/7550.0 | 6813.2/7550.1/7550.1/7550.1 | 1.00 |
| auto | table_pine | 1.000 | 6203.3/13786.0/13786.0 | 7557.6/59831.5/59831.5/59831.5 | 2.00 |
| auto | unit_seconds_to_minutes | 0.667 | 23309.6/31430.6/31430.6 | 29910.4/33783.3/33783.3/33783.3 | n/a |
| deep | arith_12x12 | 1.000 | 13024.2/17102.3/17102.3 | 13024.4/17102.4/17102.4/17102.4 | 1.00 |
| deep | arith_37x3 | 1.000 | 4726.9/7599.2/7599.2 | 4727.2/7599.4/7599.4/7599.4 | 1.00 |
| deep | arith_89x3 | 1.000 | 2724.1/4580.3/4580.3 | 2724.2/4580.4/4580.4/4580.4 | 1.00 |
| deep | freeform_sky | n/a | 3042.9/3090.3/3090.3 | 3043.1/3090.4/3090.4/3090.4 | 1.00 |
| deep | schema_city | 1.000 | 8066.9/24432.1/24432.1 | 8067.1/24432.2/24432.2/24432.2 | 1.33 |
| deep | table_pine | 1.000 | 8991.2/16334.8/16334.8 | 8991.3/16335.0/16335.0/16335.0 | 1.00 |
| deep | unit_seconds_to_minutes | 0.000 | 13454.6/31553.4/31553.4 | 13454.8/31553.6/31553.6/31553.6 | 1.00 |
| off | arith_12x12 | 0.667 | 6022.2/8595.9/8595.9 | 14096.2/17987.6/17987.6/17987.6 | n/a |
| off | arith_37x3 | 1.000 | 1449.2/1535.4/1535.4 | 3425.2/11055.5/11055.5/11055.5 | n/a |
| off | arith_89x3 | 1.000 | 20.5/1418.0/1418.0 | 1298.4/2649.8/2649.8/2649.8 | n/a |
| off | freeform_sky | n/a | 1635.8/1768.7/1768.7 | 2706.8/3094.9/3094.9/3094.9 | n/a |
| off | schema_city | 1.000 | 5351.6/5569.5/5569.5 | 6441.6/6784.4/6784.4/6784.4 | n/a |
| off | table_pine | 0.667 | 8207.5/13056.0/13056.0 | 16450.5/51858.1/51858.1/51858.1 | n/a |
| off | unit_seconds_to_minutes | 0.333 | 5739.4/29740.9/29740.9 | 32668.4/110645.8/110645.8/110645.8 | n/a |

## Latency and throughput by level (every task of a mode pooled)

Normal = answered without escalation (no receipt, or a receipt with one round). Throughput index = concurrency / mean normal latency (Little's law under the level's shared load): compare modes within one level only. Decode rate = completion tokens per second after the first token (streamed rows that reported usage).

| level | mode | normal | latency p50/p90/p95/p99 ms | TTFT p50/p95 ms | decode tok/s (rows) | throughput index |
|---|---|---|---|---|---|---|
| 1 | auto | 19 | 995.8/2020.9/14272.5/14362.5 | 505.9/1449.3 | 1662.9 (21) | 0.94 |
| 1 | deep | 14 | 1015.6/8831.6/12423.2/16874.4 | 1015.4/12423.0 | 7673225.8 (21) | 1.10 |
| 1 | off | 21 | 774.7/1745.9/3354.2/3512.5 | 22.1/73.3 | 376.4 (21) | 0.87 |
| 2 | auto | 19 | 2100.5/6805.0/8091.4/9945.4 | 492.6/8091.2 | 477.0 (20) | 0.77 |
| 2 | deep | 15 | 1718.3/15294.0/33698.1/38306.1 | 1718.2/33698.0 | 7890689.7 (21) | 1.39 |
| 2 | off | 21 | 1726.3/8704.2/12754.2/135725.9 | 23.7/1678.2 | 248.1 (18) | 0.22 |
| 4 | auto | 19 | 3356.8/11873.0/13091.4/13615.0 | 1959.2/11872.8 | 1149.9 (20) | 0.86 |
| 4 | deep | 19 | 2271.2/8747.5/13547.0/14410.3 | 2271.0/13546.8 | 3828787.9 (21) | 0.99 |
| 4 | off | 21 | 3157.8/12786.0/13264.5/18554.3 | 1562.4/10411.0 | 200.5 (20) | 0.70 |
| 8 | auto | 19 | 5039.4/29910.4/33783.3/59831.5 | 4041.7/23309.6 | 102.0 (20) | 1.00 |
| 8 | deep | 19 | 4727.2/17102.4/24432.2/31553.6 | 4726.9/24432.1 | 2638571.4 (20) | 0.98 |
| 8 | off | 21 | 6441.6/32668.4/51858.1/110645.8 | 1635.8/13056.0 | 161.3 (18) | 0.54 |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 0.917 | 1.000 | 1.000 | 0-0, p=1.000 | 1-0, p=1.000 | 1/0/0 |
| arith_37x3 | 0.833 | 1.000 | 1.000 | 2-0, p=1.000 | 2-0, p=1.000 | 2/0/0 |
| arith_89x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 0.750 | 1.000 | 1.000 | 3-0, p=1.000 | 2-0, p=1.000 | 3/0/0 |
| unit_seconds_to_minutes | 0.417 | 0.667 | 0.333 | 4-1, p=0.969 | 2-3, p=0.500 | 2/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
PASS

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
FAIL:
- unit_seconds_to_minutes: deep pooled accuracy 0.333 below off 0.417

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
PASS

## Normal-request release gates (against off)

Normal-request latency p50 may regress by at most 3%, p95 by at most 5%, and the throughput index by at most 3%. A ratio inside its limit is `pass` only when a paired bootstrap over the shared (case, run) blocks puts its whole 95% interval inside the limit too; `unproven` means inside the limit but not shown (enlarge the run); `fail` fails the run.

| scope | mode | normal n (mode/off) | p50 latency ratio [95% CI] | p95 latency ratio | throughput ratio | verdict |
|---|---|---|---|---|---|---|
| c1 | auto | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c1 | deep | 14/14 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c2 | auto | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c2 | deep | 15/15 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c4 | auto | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c4 | deep | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c8 | auto | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| c8 | deep | 19/19 | n/a (unproven) | n/a (unproven) | n/a (unproven) | unproven |
| all levels | auto | 76/76 | 1.042 [0.937, 1.155] fail | 2.227 [1.782, 3.971] fail | 1.920 [0.882, 3.270] unproven | fail |
| all levels | deep | 67/67 | 1.000 [0.867, 1.177] unproven | 2.203 [1.742, 2.869] fail | 2.047 [0.995, 3.844] pass | fail |

FAIL:
- all levels auto p50_latency ratio 1.0422 beyond the limit 1.03
- all levels auto p95_latency ratio 2.2271 beyond the limit 1.05
- all levels deep p95_latency ratio 2.2026 beyond the limit 1.05

Inside the limit but not proven by this run's sample size:
- c1 auto p50_latency: fewer than 20 normal samples on a side
- c1 auto p95_latency: fewer than 20 normal samples on a side
- c1 auto throughput: fewer than 20 normal samples on a side
- c1 deep p50_latency: fewer than 20 normal samples on a side
- c1 deep p95_latency: fewer than 20 normal samples on a side
- c1 deep throughput: fewer than 20 normal samples on a side
- c2 auto p50_latency: fewer than 20 normal samples on a side
- c2 auto p95_latency: fewer than 20 normal samples on a side
- c2 auto throughput: fewer than 20 normal samples on a side
- c2 deep p50_latency: fewer than 20 normal samples on a side
- c2 deep p95_latency: fewer than 20 normal samples on a side
- c2 deep throughput: fewer than 20 normal samples on a side
- c4 auto p50_latency: fewer than 20 normal samples on a side
- c4 auto p95_latency: fewer than 20 normal samples on a side
- c4 auto throughput: fewer than 20 normal samples on a side
- c4 deep p50_latency: fewer than 20 normal samples on a side
- c4 deep p95_latency: fewer than 20 normal samples on a side
- c4 deep throughput: fewer than 20 normal samples on a side
- c8 auto p50_latency: fewer than 20 normal samples on a side
- c8 auto p95_latency: fewer than 20 normal samples on a side
- c8 auto throughput: fewer than 20 normal samples on a side
- c8 deep p50_latency: fewer than 20 normal samples on a side
- c8 deep p95_latency: fewer than 20 normal samples on a side
- c8 deep throughput: fewer than 20 normal samples on a side
- all levels auto throughput: inside the limit, interval too wide
- all levels deep p50_latency: inside the limit, interval too wide

## Compute economics (pooled over the ladder)

Cost per accepted answer = everything the mode spent (failed and unverifiable requests included) divided by the answers the deterministic checkers accepted. Engine time counts only the rows whose engine reported timings.

| mode | accepted / judged | calls | calls per accepted | vs off | completion tok per accepted | engine ms per accepted (rows) | escalated | extra calls | extra calls per rescue |
|---|---|---|---|---|---|---|---|---|---|
| off | 59 / 72 | 84 | 1.42 | 1.000 | 833.0 | n/a (0) | 0 | 0 | n/a |
| auto | 65 / 69 | 86 | 1.32 | 0.929 | 1273.0 | 1404.3 (47) | 5 | 5 | 1.25 |
| deep | 63 / 71 | 139 | 2.21 | 1.549 | 1087.9 | 4531.5 (83) | 16 | 56 | 4.31 |

## Recovery-eligible pairs (where off failed)

Eligible pairs: 13. Recovery claim: measured on the eligible pairs.

| mode | wins | losses | unanswered | exact sign-test p | supported | extra calls per win |
|---|---|---|---|---|---|---|
| auto | 9 | 3 | 1 | 0.0730 | False | 0.00 |
| deep | 7 | 5 | 1 | 0.3872 | False | 3.57 |

## Admission verdicts, stage ledger and acceptance cross-check

Buffered requests only (a passing stream carries no ledger). The cross-check compares the lane's own `accepted=` with the independent checker.

**off** - admission verdicts: none; engine time n/a ms mean over 0 rows; accepted cross-check on 0 rows: 0 accepted by the lane but failed by the checker, 0 rejected by the lane but passed by the checker.

**auto** - admission verdicts: amber:headroom 6, amber:ttft 17, red:queue 22; engine time 1942.1 ms mean over 47 rows; accepted cross-check on 46 rows: 0 accepted by the lane but failed by the checker, 1 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 45 | 1944.7 | 25.1 | 1074.0 |
| repair | 5 | 1430.4 | 124.0 | 514.6 |

**deep** - admission verdicts: amber:headroom 10, amber:ttft 38, red:queue 35; engine time 3439.6 ms mean over 83 rows; accepted cross-check on 71 rows: 7 accepted by the lane but failed by the checker, 7 rejected by the lane but passed by the checker.

| stage | rows | wall ms mean | prompt tok mean | completion tok mean |
|---|---|---|---|---|
| first | 83 | 1885.5 | 26.7 | 430.2 |
| parallel | 13 | 10500.2 | 126.8 | 2396.1 |
| repair | 3 | 4225.3 | 126.0 | 561.3 |

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | pin mismatches | verdict |
|---|---|---|---|---|---|
| off | 84 | 0 | 0.0 | 0 | baseline |
| auto | 84 | 3 | 0.036 | 0 | more errors than off |
| deep | 84 | 1 | 0.012 | 0 | more errors than off |

## Server-side accounting (GET /api/adaptive/stats, lane lifetime counters)

The lanes are not keyed by mode, so the delta covers auto and deep together; a pair missing from the before-snapshot reports its whole lifetime. Cross-check: the run delta of `calls` should match the receipts' call total of the adaptive rows.

| pair | since | calls | accepted | prompt tok | completion tok | engine ms | lifetime calls per accepted |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b:q4_0|arithmetic | run | 76 | 68 | 2115 | 47210 | 136433 | 1.14 |
| qwen3-0.6b:q4_0|chat | run | 13 | 12 | 351 | 19247 | 154 | 1.08 |
| qwen3-0.6b:q4_0|consensus | run | 89 | 28 | 2664 | 48988 | 191046 | 3.19 |
| qwen3-0.6b:q4_0|reasoning | run | 25 | 24 | 913 | 12674 | 159 | 1.04 |
| qwen3-0.6b:q4_0|schema | run | 26 | 23 | 964 | 23165 | 48972 | 1.12 |

## Charts

- `charts/adaptive-latency-vs-concurrency.svg`
- `charts/adaptive-ttft-vs-concurrency.svg`
- `charts/adaptive-calls-per-accepted.svg`

