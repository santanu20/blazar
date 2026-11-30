# table_pine re-seed — 2026-11-30

Question: the 20261129-adaptive-metrics-baseline battery scored table_pine auto 0.667 vs off
0.833 (4 vs 2 non-answers, paired p=0.34, not significant). Noise or regression?

## Run

- Battery: `scripts/bench_adaptive.py` seed **20261127** (second seed; original 20261126),
  runs 3, C=[1,2,4,8], 252 rows, model qwen3-0.6b:q4_0, engine llama.cpp b12823,
  blazar 0.34.3 (commit abb7c927), isolated instance port 8907, adaptive mode via
  per-request headers as in the original battery.
- Command: `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:8907
  --model qwen3-0.6b:q4_0 --runs 3 --seed 20261127 --output <this dir>/battery`

## Result (ok/12 per case; both seeds' table_pine shown)

| case | off | auto | deep |
|---|---|---|---|
| table_pine (seed 20261127) | 9/12 (0.750) | **12/12 (1.000)** | 11/12 (0.917) |
| table_pine (seed 20261126, banked baseline) | 0.833 | 0.667 | 1.000 |
| unit_seconds_to_minutes | 5/12 | 8/12 | 4/12 |
| arith_12x12 | 11/12 | 10/12 | 12/12 |
| arith_37x3 | 10/12 | 12/12 | 12/12 |
| arith_89x3 | 12/12 | 11/12 | 12/12 |
| schema_city | 12/12 | 12/12 | 12/12 |

- Totals: off 59/84 (0.702) / auto 65/84 (0.774) / deep 63/84 (0.750).
- Non-answers: off 8, auto 0, deep 0 (blank-elimination invariant holds).
- freeform_sky unjudged by design (0/12 all modes, same as baseline).

## Verdict

**Noise.** table_pine reverses direction on the second seed (auto 1.000 vs off 0.750);
combined across seeds auto is neutral-to-positive on the case, and the paired p=0.34
(non-significant) reading of the original battery was correct. No regression to fix.

## Honest error ledger (4/252)

- 3x auto (C=2/4/8, arith cases): engine-side 500 `speculative batch index N is not
  inside the calls` — an llama.cpp b12823 ngram-speculation failure under concurrent
  batches, surfaced by the gateway as a lane 500. Engine-class; not gateway logic.
  Candidate upstream report (not filed this wave).
- 1x deep (C=8, table_pine): engine shared-KV-pool exhaustion at 16k shared ctx —
  the same saturation class the 9B battery banked; bounded by the deadline.
