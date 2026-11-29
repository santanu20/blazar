# Adaptive inference A/B run

## Reproducibility receipt

- **timestamp_utc**: 2026-11-29T16:01:15.794985+00:00
- **harness_version**: 4
- **blazar_version**: unknown
- **base_url**: http://127.0.0.1:8907
- **model**: qwen3-0.6b:q4_0
- **runs**: 3
- **warmup**: 1
- **seed**: 20261126
- **concurrency_ladder**: [1, 2, 4, 8]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **python**: 3.12.3

## Concurrency 1 (wall 376.6s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 956.9/109970.7/109970.7 | 957.0/109970.8 | 1.33 |
| auto | arith_37x3 | 1.000 | 1052.3/12455.0/12455.0 | 1053.3/12455.2 | 1.33 |
| auto | arith_89x3 | 1.000 | 1177.1/1241.0/1241.0 | 1177.3/1241.2 | 1.00 |
| auto | freeform_sky | n/a | 30.5/47.7/47.7 | 1241.6/13675.3 | 2.00 |
| auto | schema_city | 1.000 | 462.6/112971.9/112971.9 | 462.7/112972.1 | 1.33 |
| auto | table_pine | 1.000 | 42.9/46.7/46.7 | 1562.3/2178.1 | n/a |
| auto | unit_seconds_to_minutes | 0.333 | 3242.7/7383.9/7383.9 | 3242.8/7384.3 | 2.67 |
| deep | arith_12x12 | 1.000 | 1000.5/11887.5/11887.5 | 1000.7/11887.6 | 1.33 |
| deep | arith_37x3 | 1.000 | 784.1/4237.2/4237.2 | 784.2/4237.4 | 1.00 |
| deep | arith_89x3 | 1.000 | 817.7/1308.7/1308.7 | 817.8/1308.9 | 1.00 |
| deep | freeform_sky | n/a | 724.8/10973.6/10973.6 | 724.9/10973.8 | 1.33 |
| deep | schema_city | 1.000 | 485.3/659.1/659.1 | 485.4/659.3 | 1.00 |
| deep | table_pine | 1.000 | 3972.5/5153.0/5153.0 | 3972.9/5153.1 | 2.00 |
| deep | unit_seconds_to_minutes | 0.333 | 4754.9/5515.4/5515.4 | 4755.0/5515.5 | 4.00 |
| off | arith_12x12 | 1.000 | 21.4/26.4/26.4 | 1071.1/1452.4 | n/a |
| off | arith_37x3 | 1.000 | 21.2/31.8/31.8 | 1022.1/1101.5 | n/a |
| off | arith_89x3 | 1.000 | 22.3/36.7/36.7 | 950.9/986.7 | n/a |
| off | freeform_sky | n/a | 15.1/22.0/22.0 | 788.0/1522.0 | n/a |
| off | schema_city | 1.000 | 14.4/25.8/25.8 | 493.0/598.7 | n/a |
| off | table_pine | 1.000 | 28.2/43.1/43.1 | 1713.6/2202.0 | n/a |
| off | unit_seconds_to_minutes | 0.667 | 23.5/42.5/42.5 | 2581.2/14635.8 | n/a |

## Concurrency 2 (wall 128.7s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 2064.1/4180.2/4180.2 | 2064.3/4180.4 | 1.00 |
| auto | arith_37x3 | 1.000 | 1649.0/2096.3/2096.3 | 1649.2/2096.4 | 1.00 |
| auto | arith_89x3 | 1.000 | 1843.0/2078.0/2078.0 | 1843.1/2078.2 | 1.00 |
| auto | freeform_sky | n/a | 24.3/37.8/37.8 | 861.0/947.6 | n/a |
| auto | schema_city | 1.000 | 541.1/602.8/602.8 | 541.3/602.9 | 1.00 |
| auto | table_pine | 1.000 | 37.6/44.7/44.7 | 6945.4/12080.0 | 2.00 |
| auto | unit_seconds_to_minutes | 0.667 | 6391.1/7886.9/7886.9 | 6391.2/7887.2 | 3.00 |
| deep | arith_12x12 | 1.000 | 1514.1/13838.7/13838.7 | 1514.2/13838.9 | 1.00 |
| deep | arith_37x3 | 1.000 | 2022.9/2068.9/2068.9 | 2023.1/2069.1 | 1.00 |
| deep | arith_89x3 | 1.000 | 1868.4/1902.7/1902.7 | 1868.6/1902.8 | 1.00 |
| deep | freeform_sky | n/a | 823.4/1171.7/1171.7 | 823.5/1171.9 | 1.00 |
| deep | schema_city | 1.000 | 452.2/686.5/686.5 | 452.4/686.7 | 1.00 |
| deep | table_pine | 1.000 | 12707.4/37572.9/37572.9 | 12707.5/37573.1 | 4.00 |
| deep | unit_seconds_to_minutes | 0.333 | 6798.3/11350.7/11350.7 | 6798.5/11350.9 | 4.00 |
| off | arith_12x12 | 1.000 | 954.2/3231.8/3231.8 | 4582.5/7837.5 | n/a |
| off | arith_37x3 | 1.000 | 1208.2/1359.8/1359.8 | 2065.3/2403.9 | n/a |
| off | arith_89x3 | 1.000 | 753.7/973.8/973.8 | 1694.9/1879.2 | n/a |
| off | freeform_sky | n/a | 20.4/41.7/41.7 | 758.2/1104.7 | n/a |
| off | schema_city | 1.000 | 20.9/38.5/38.5 | 971.4/1063.4 | n/a |
| off | table_pine | 0.667 | 36.3/95.9/95.9 | 2612.1/13689.8 | n/a |
| off | unit_seconds_to_minutes | 1.000 | 46.8/56.6/56.6 | 2516.4/4601.9 | n/a |

## Concurrency 4 (wall 289.7s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 7308.1/9728.9/9728.9 | 7308.3/9729.1 | 1.00 |
| auto | arith_37x3 | 1.000 | 4113.3/4411.5/4411.5 | 4113.4/4411.7 | 1.00 |
| auto | arith_89x3 | 1.000 | 2013.3/2494.6/2494.6 | 2013.5/2494.8 | 1.00 |
| auto | freeform_sky | n/a | 40.6/49.6/49.6 | 3520.8/4035.3 | n/a |
| auto | schema_city | 1.000 | 1441.3/1585.2/1585.2 | 1441.5/1585.3 | 1.00 |
| auto | table_pine | 1.000 | 51531.2/135298.0/135298.0 | 56013.3/231322.0 | 2.00 |
| auto | unit_seconds_to_minutes | 0.333 | 6576.5/15829.1/15829.1 | 6576.9/15829.2 | 2.67 |
| deep | arith_12x12 | 1.000 | 10671.1/10671.1/10671.1 | 10671.3/10671.3 | 1.00 |
| deep | arith_37x3 | 1.000 | 2403.7/2938.8/2938.8 | 2403.9/2939.0 | 1.00 |
| deep | arith_89x3 | 1.000 | 2380.4/2600.0/2600.0 | 2380.6/2600.2 | 1.00 |
| deep | freeform_sky | n/a | 3860.4/4132.2/4132.2 | 3860.6/4132.3 | 1.00 |
| deep | schema_city | 1.000 | 1845.4/2306.9/2306.9 | 1845.5/2307.1 | 1.00 |
| deep | table_pine | 1.000 | 106493.2/106493.2/106493.2 | 106493.3/106493.3 | 6.00 |
| deep | unit_seconds_to_minutes | 0.667 | 21868.1/27268.5/27268.5 | 21868.3/27268.6 | 3.67 |
| off | arith_12x12 | 1.000 | 2783.1/4917.6/4917.6 | 7203.7/7635.0 | n/a |
| off | arith_37x3 | 1.000 | 1407.1/1408.8/1408.8 | 2181.4/2901.3 | n/a |
| off | arith_89x3 | 1.000 | 1261.6/1626.0/1626.0 | 2529.8/2896.0 | n/a |
| off | freeform_sky | n/a | 38.1/40.4/40.4 | 4534.9/18580.2 | n/a |
| off | schema_city | 1.000 | 28.3/28.8/28.8 | 1108.3/1268.7 | n/a |
| off | table_pine | 1.000 | 16.9/15648.0/15648.0 | 3556.9/19118.4 | n/a |
| off | unit_seconds_to_minutes | 1.000 | 34.4/50.7/50.7 | 5783.1/6437.8 | n/a |

## Concurrency 8 (wall 148.5s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 5317.0/6672.8/6672.8 | 5317.1/6673.0 | 1.00 |
| auto | arith_37x3 | 1.000 | 4725.1/5289.5/5289.5 | 4725.3/5289.6 | 1.00 |
| auto | arith_89x3 | 1.000 | 2422.5/5182.5/5182.5 | 2422.7/5182.7 | 1.00 |
| auto | freeform_sky | n/a | 5086.2/5221.7/5221.7 | 6581.9/7467.8 | n/a |
| auto | schema_city | 1.000 | 7581.6/18068.4/18068.4 | 7581.9/18068.6 | 1.00 |
| auto | table_pine | 1.000 | 10368.8/23263.7/23263.7 | 13361.6/27366.9 | n/a |
| auto | unit_seconds_to_minutes | 0.667 | 28972.1/73611.9/73611.9 | 28972.3/73612.1 | 2.00 |
| deep | arith_12x12 | 1.000 | 3281.1/4595.7/4595.7 | 3281.4/4595.8 | 1.00 |
| deep | arith_37x3 | 1.000 | 3842.3/3895.7/3895.7 | 3842.5/3895.9 | 1.00 |
| deep | arith_89x3 | 0.667 | 2273.2/8271.1/8271.1 | 2273.3/8271.4 | 1.00 |
| deep | freeform_sky | n/a | 9073.4/9171.2/9171.2 | 9073.6/9171.3 | 1.00 |
| deep | schema_city | 1.000 | 10331.0/23663.9/23663.9 | 10331.1/23664.1 | 1.00 |
| deep | table_pine | 1.000 | 24843.2/36424.2/36424.2 | 24850.9/36424.3 | 3.33 |
| deep | unit_seconds_to_minutes | 1.000 | 29826.2/34211.7/34211.7 | 29826.4/34211.8 | 3.00 |
| off | arith_12x12 | 1.000 | 1714.9/2022.8/2022.8 | 3643.4/3757.1 | n/a |
| off | arith_37x3 | 1.000 | 2345.6/2814.0/2814.0 | 4348.3/5222.4 | n/a |
| off | arith_89x3 | 1.000 | 1343.6/1796.0/1796.0 | 2573.4/4445.9 | n/a |
| off | freeform_sky | n/a | 3556.0/5607.3/5607.3 | 5192.4/6945.8 | n/a |
| off | schema_city | 1.000 | 4185.0/20675.2/20675.2 | 5694.5/22489.0 | n/a |
| off | table_pine | 0.667 | 5026.0/11638.8/11638.8 | 16279.6/70313.8 | n/a |
| off | unit_seconds_to_minutes | 0.667 | 2987.8/28195.2/28195.2 | 5040.0/31678.6 | n/a |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_37x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_89x3 | 1.000 | 1.000 | 0.917 | 0-0, p=1.000 | 0-1, p=0.500 | 0/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 2/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 0.818 | 1.000 | 1.000 | 2-0, p=1.000 | 2-0, p=1.000 | 2/0/0 |
| unit_seconds_to_minutes | 0.833 | 0.500 | 0.545 | 1-5, p=0.109 | 2-5, p=0.227 | 1/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
PASS

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
FAIL:
- unit_seconds_to_minutes: auto pooled accuracy 0.5 below off 0.833
- arith_89x3: deep pooled accuracy 0.917 below off 1.0
- unit_seconds_to_minutes: deep pooled accuracy 0.545 below off 0.833

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
PASS

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | verdict |
|---|---|---|---|---|
| off | 84 | 1 | 0.012 | baseline |
| auto | 84 | 1 | 0.012 | ok |
| deep | 84 | 9 | 0.107 | more errors than off |

