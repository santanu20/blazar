# Adaptive inference A/B run

## Reproducibility receipt

- **timestamp_utc**: 2026-11-29T19:39:41.599210+00:00
- **harness_version**: 4
- **blazar_version**: unknown
- **base_url**: http://127.0.0.1:8907
- **model**: qwen3.5:9b
- **runs**: 3
- **warmup**: 1
- **seed**: 20261126
- **concurrency_ladder**: [1, 2, 4, 8]
- **cases**: ['arith_89x3', 'arith_37x3', 'arith_12x12', 'table_pine', 'schema_city', 'unit_seconds_to_minutes', 'freeform_sky']
- **modes**: ['off', 'auto', 'deep']
- **python**: 3.12.3

## Concurrency 1 (wall 1299.6s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 5024.4/5028.4/5028.4 | 5024.6/5028.6 | 1.00 |
| auto | arith_37x3 | 1.000 | 4323.1/4508.0/4508.0 | 4323.3/4508.1 | 1.00 |
| auto | arith_89x3 | 1.000 | 5165.9/5266.0/5266.0 | 5166.1/5266.1 | 1.00 |
| auto | freeform_sky | n/a | 109.0/113.5/113.5 | 20276.6/29825.9 | n/a |
| auto | schema_city | 1.000 | 11030.8/23276.5/23276.5 | 11030.9/23276.7 | 1.00 |
| auto | table_pine | 1.000 | 108.3/515.6/515.6 | 14660.9/95353.2 | 2.00 |
| auto | unit_seconds_to_minutes | 1.000 | 86.9/202.2/202.2 | 12799.4/18161.7 | n/a |
| deep | arith_12x12 | 1.000 | 5007.4/5045.3/5045.3 | 5007.6/5045.4 | 1.00 |
| deep | arith_37x3 | 1.000 | 4469.1/5254.3/5254.3 | 4469.3/5254.5 | 1.00 |
| deep | arith_89x3 | 1.000 | 5158.5/5263.8/5263.8 | 5158.7/5264.0 | 1.00 |
| deep | freeform_sky | n/a | 31517.6/37278.0/37278.0 | 31518.3/37278.8 | 1.00 |
| deep | schema_city | 1.000 | 17817.2/18050.4/18050.4 | 17817.7/18050.6 | 1.00 |
| deep | table_pine | 1.000 | 33842.7/138326.6/138326.6 | 33842.8/138326.8 | 3.50 |
| deep | unit_seconds_to_minutes | 1.000 | 27732.1/47307.3/47307.3 | 27732.7/47308.1 | 2.00 |
| off | arith_12x12 | 1.000 | 104.7/129.2/129.2 | 4846.6/5010.8 | n/a |
| off | arith_37x3 | 1.000 | 86.0/86.7/86.7 | 4426.5/5687.9 | n/a |
| off | arith_89x3 | 1.000 | 66.8/122.9/122.9 | 5306.5/5817.0 | n/a |
| off | freeform_sky | n/a | 102.9/234.5/234.5 | 55533.4/73390.7 | n/a |
| off | schema_city | 1.000 | 101.1/115.1/115.1 | 12061.4/14016.4 | n/a |
| off | table_pine | 0.667 | 553.9/611.1/611.1 | 31524.1/72881.1 | n/a |
| off | unit_seconds_to_minutes | 1.000 | 88.8/112.0/112.0 | 13503.9/15625.6 | n/a |

## Concurrency 2 (wall 957.5s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 4811.3/4932.0/4932.0 | 4811.5/4932.2 | 1.00 |
| auto | arith_37x3 | 1.000 | 4988.0/5049.7/5049.7 | 4988.1/5049.8 | 1.00 |
| auto | arith_89x3 | 1.000 | 5906.9/17329.9/17329.9 | 5907.0/17330.1 | 1.00 |
| auto | freeform_sky | n/a | 147.9/148.7/148.7 | 58729.7/69953.2 | n/a |
| auto | schema_city | 1.000 | 15179.7/16447.2/16447.2 | 15180.1/16447.8 | 1.00 |
| auto | table_pine | 0.667 | 201.8/24921.3/24921.3 | 27816.8/429031.7 | 2.00 |
| auto | unit_seconds_to_minutes | 1.000 | 137.0/16312.2/16312.2 | 28068.8/28196.7 | n/a |
| deep | arith_12x12 | 1.000 | 5394.9/5487.1/5487.1 | 5395.0/5487.2 | 1.00 |
| deep | arith_37x3 | 1.000 | 4969.0/5598.3/5598.3 | 4969.2/5598.4 | 1.00 |
| deep | arith_89x3 | 1.000 | 5744.8/10712.8/10712.8 | 5745.0/10713.0 | 1.00 |
| deep | freeform_sky | n/a | 14833.2/53960.2/53960.2 | 14833.4/53960.6 | 1.00 |
| deep | schema_city | 1.000 | 22553.4/24910.8/24910.8 | 22553.9/24911.2 | 1.00 |
| deep | table_pine | 1.000 | 34612.6/34612.6/34612.6 | 34612.8/34612.8 | 2.00 |
| deep | unit_seconds_to_minutes | 1.000 | 24419.6/82588.0/82588.0 | 24419.8/82588.3 | 3.67 |
| off | arith_12x12 | 1.000 | 125.1/166.0/166.0 | 5426.3/5645.5 | n/a |
| off | arith_37x3 | 1.000 | 131.9/178.9/178.9 | 5016.5/5031.2 | n/a |
| off | arith_89x3 | 1.000 | 5420.7/11188.7/11188.7 | 10683.4/16734.0 | n/a |
| off | freeform_sky | n/a | 187.1/195.1/195.1 | 27377.8/36236.1 | n/a |
| off | schema_city | 1.000 | 139.8/143.8/143.8 | 18385.0/21518.8 | n/a |
| off | table_pine | 1.000 | 143.3/157.5/157.5 | 10239.8/20677.0 | n/a |
| off | unit_seconds_to_minutes | 1.000 | 153.9/7674.3/7674.3 | 17710.1/19495.0 | n/a |

## Concurrency 4 (wall 493.2s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 6597.9/6865.0/6865.0 | 6598.1/6865.1 | 1.00 |
| auto | arith_37x3 | 1.000 | 6202.9/6385.9/6385.9 | 6203.1/6386.0 | 1.00 |
| auto | arith_89x3 | 1.000 | 6743.3/11989.5/11989.5 | 6743.5/11989.7 | 1.00 |
| auto | freeform_sky | n/a | 225.7/1829.3/1829.3 | 30580.1/54798.2 | n/a |
| auto | schema_city | 1.000 | 30011.9/37596.3/37596.3 | 30012.3/37596.5 | 1.00 |
| auto | table_pine | 0.667 | 265.5/110261.3/110261.3 | 120031.8/297343.2 | 2.00 |
| auto | unit_seconds_to_minutes | 1.000 | 201.5/228.2/228.2 | 19128.8/19375.0 | n/a |
| deep | arith_12x12 | 1.000 | 4397.5/6468.3/6468.3 | 4397.7/6468.4 | 1.00 |
| deep | arith_37x3 | 1.000 | 5945.6/6992.9/6992.9 | 5945.7/6993.0 | 1.00 |
| deep | arith_89x3 | 1.000 | 6525.1/23408.3/23408.3 | 6525.2/23408.5 | 1.00 |
| deep | freeform_sky | n/a | 48474.5/48970.0/48970.0 | 48475.9/48970.6 | 1.00 |
| deep | schema_city | 1.000 | 16674.3/21880.4/21880.4 | 16674.5/21888.4 | 1.00 |
| deep | table_pine | 1.000 | 23084.2/28023.1/28023.1 | 23084.3/28023.3 | 2.00 |
| deep | unit_seconds_to_minutes | 1.000 | 23323.6/58160.2/58160.2 | 23323.8/58160.5 | 2.00 |
| off | arith_12x12 | 1.000 | 143.9/177.8/177.8 | 6296.6/6489.0 | n/a |
| off | arith_37x3 | 1.000 | 162.2/178.9/178.9 | 6275.8/6572.8 | n/a |
| off | arith_89x3 | 1.000 | 12093.6/18134.3/18134.3 | 17965.3/24824.8 | n/a |
| off | freeform_sky | n/a | 187.0/274.7/274.7 | 42726.2/51955.4 | n/a |
| off | schema_city | 1.000 | 193.3/240.9/240.9 | 24791.3/36659.5 | n/a |
| off | table_pine | 0.667 | 306.1/101599.1/101599.1 | 112523.5/166518.7 | n/a |
| off | unit_seconds_to_minutes | 0.667 | 154.6/228.9/228.9 | 9940.3/44140.0 | n/a |

## Concurrency 8 (wall 374.9s)

| mode | case | accuracy | TTFT p50/p95/p99 ms | latency p50/p95 ms | calls |
|---|---|---|---|---|---|
| auto | arith_12x12 | 1.000 | 11263.3/11396.4/11396.4 | 11263.5/11396.5 | 1.00 |
| auto | arith_37x3 | 1.000 | 11728.5/11844.1/11844.1 | 11728.7/11844.3 | 1.00 |
| auto | arith_89x3 | 1.000 | 23881.1/29305.3/29305.3 | 23881.3/29305.5 | 1.00 |
| auto | freeform_sky | n/a | 27479.8/39552.1/39552.1 | 62597.9/65172.2 | 2.00 |
| auto | schema_city | 1.000 | 71944.7/84829.1/84829.1 | 71944.9/84829.5 | 1.00 |
| auto | table_pine | 0.333 | 28658.8/40963.4/40963.4 | 243875.9/259728.3 | 2.00 |
| auto | unit_seconds_to_minutes | 1.000 | 36713.5/38936.9/38936.9 | 48429.1/54837.0 | n/a |
| deep | arith_12x12 | 1.000 | 11809.0/11956.9/11956.9 | 11809.2/11957.1 | 1.00 |
| deep | arith_37x3 | 1.000 | 11024.5/11025.7/11025.7 | 11024.7/11025.8 | 1.00 |
| deep | arith_89x3 | 1.000 | 29276.1/29608.8/29608.8 | 29276.3/29609.0 | 1.00 |
| deep | freeform_sky | n/a | 25982.0/29360.1/29360.1 | 51965.2/89710.7 | n/a |
| deep | schema_city | 1.000 | 65563.4/86140.5/86140.5 | 65563.7/86140.8 | 1.00 |
| deep | table_pine | 1.000 | 55825.3/104016.0/104016.0 | 55825.5/104016.3 | 2.00 |
| deep | unit_seconds_to_minutes | 1.000 | 32338.8/37505.8/37505.8 | 46570.1/49412.3 | n/a |
| off | arith_12x12 | 1.000 | 6313.1/6314.8/6314.8 | 10575.4/10926.1 | n/a |
| off | arith_37x3 | 1.000 | 6003.9/6529.6/6529.6 | 11383.9/12489.6 | n/a |
| off | arith_89x3 | 1.000 | 11789.9/23985.8/23985.8 | 16674.9/30107.3 | n/a |
| off | freeform_sky | n/a | 30939.9/36506.2/36506.2 | 55293.1/67092.1 | n/a |
| off | schema_city | 1.000 | 43469.6/63518.4/63518.4 | 69091.9/86274.1 | n/a |
| off | table_pine | 1.000 | 11567.9/29861.0/29861.0 | 29529.4/40390.7 | n/a |
| off | unit_seconds_to_minutes | 0.667 | 31019.1/34534.6/34534.6 | 49535.5/57167.7 | n/a |

## Pooled quality (every concurrency level)

| case | off acc | auto acc | deep acc | auto pairs (W-L, p) | deep pairs (W-L, p) | non-answers off/auto/deep |
|---|---|---|---|---|---|---|
| arith_12x12 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_37x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| arith_89x3 | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| freeform_sky | n/a | n/a | n/a | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| schema_city | 1.000 | 1.000 | 1.000 | 0-0, p=1.000 | 0-0, p=1.000 | 0/0/0 |
| table_pine | 0.833 | 0.667 | 1.000 | 2-4, p=0.344 | 2-0, p=1.000 | 2/4/0 |
| unit_seconds_to_minutes | 0.833 | 1.000 | 1.000 | 2-0, p=1.000 | 1-0, p=1.000 | 2/0/0 |

## Quality gate

Paired verdict (gate): a mode fails only on a significant net loss.
FAIL:
- table_pine: auto delivered 4 non-answers, off 2

Point-estimate verdict (informational, the strict pre-v4 reading): pooled per-case accuracy never below off.
FAIL:
- table_pine: auto pooled accuracy 0.667 below off 0.833

Non-answer invariant (gate): no adaptive mode delivers more non-answers than off.
FAIL

## Reliability (transport and gateway errors, not answer quality)

| mode | requests | errors | error rate | verdict |
|---|---|---|---|---|
| off | 84 | 0 | 0.0 | baseline |
| auto | 84 | 0 | 0.0 | ok |
| deep | 84 | 7 | 0.083 | more errors than off |

