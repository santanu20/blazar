# Environment and reproducibility receipt

Weak-model recovery campaign re-run: the identical economics harness, model,
engine and seed as `20261129-adaptive-economics-0.6b`, pointed at the same
0.6B pair after the fourteen adaptive quality axes landed on
`fix/adaptive-per-stage-gain`. This run measures what the axes changed; the
baseline directory measures what came before. Judge with
`python3 scripts/bench_adaptive.py --from-rows
bench-artifacts/20261129-adaptive-economics-0.6b-axes --output <dir>`.

- **Timestamp (UTC)**: 2026-11-30 03:27 (clean attempt; a first attempt the
  same evening was aborted before any usable reading - two qwen engines plus
  the residents shared the 8 GB card and every request timed out at the
  120 s gateway deadline, so our processes were stopped and the card waited
  quiet before this re-run)
- **Blazar**: commit `21f280d5` (0.34.3), release build, all fourteen
  adaptive quality axes in (see `axes-report.md`)
- **Engine lane**: llama.cpp build 12823 CUDA (`local` tag), sha256
  `e5671b029e36135b8a1e7ee8a1816e283ad12d42719fa5bef4f1665aec9b86ee`
- **Model**: `qwen3-0.6b` Qwen3-0.6B Q4_0 (409 MiB, lane context 16384,
  blazar digest `da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4`),
  a hardlink of the resident store copy
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU 8188 MiB, driver 595.99.02,
  kernel 7.0.0-43-generic
- **Serving instance**: isolated gateway 127.0.0.1:11597, slots 4, own XDG
  roots; the host was under memory pressure again during the run (admission
  answered `amber:host_degraded` on 48 auto requests, `green` on 91 - milder
  than the baseline's 28 red / 60 amber, but present)
- **Reproduce**: `python3 scripts/bench_adaptive.py --base-url
  http://127.0.0.1:11597 --model qwen3-0.6b --runs 20 --warmup 2
  --concurrency 1 --no-stream --output <dir>`

## Results

7 cases x 20 runs x 3 modes, concurrency 1, buffered requests, seed 20261126 -
identical to the baseline.

| mode | accepted | accuracy | calls | calls/accepted | completion tok | p50 ms | p95 ms |
|------|----------|----------|-------|----------------|----------------|--------|--------|
| off  | 101/140  | 0.842    | 140   | 1.386          | 186,455        | 983    | 9,207  |
| auto | 107/140  | 0.899    | 157   | 1.467          | 284,985        | 966    | 12,665 |
| deep | 108/140  | 0.900    | 441   | 4.083          | 427,353        | 2,394  | 14,957 |

Against the baseline (off 105/140 0.875, auto 107/140 0.892, deep 111/140
0.925 with 366 calls and 715,595 completion tokens):

- **Paired recovery is the headline**: on the 19 eligible pairs auto now
  wins 13 / loses 6 (p = 0.083) where the baseline won 9 / lost 8
  (p = 0.50); deep holds 13W/6L and spends 3.77 extra calls per win where
  the baseline spent 5.0. The verdict layer (steps check, schema prefill,
  per-family records) converts baseline losses into wins inside the same
  run at 1.467 calls per accepted answer (baseline 1.393, +5 percent).
- **deep's runaway tail is gone**: p95 14,957 ms (baseline 41,696 on the
  README's table basis), completion tokens down 40 percent (715,595 to
  427,353) at flat accuracy of accepted (0.925 to 0.900, 111 to 108
  accepted). The steps check stops looping reasoning from winning rounds,
  and the Wilson cuts retire stages that never pay on this pair - the
  tokens the weak model used to burn rambling are simply not spent.
- **off drifted** (105 to 101 accepted, p95 3,872 to 9,207 ms): the off
  lane is the byte-identical legacy path pinned by the gateway suite, so
  this is the GPU's run-to-run nondeterminism (batch composition and
  clocks under different memory pressure), not a code effect; the paired
  win/loss columns are the comparison that cancels it.
- **Release gates**: still FAIL the normal-request p95 ratio (auto 2.74x,
  deep 1.39x - baseline 2.38x / 1.66x). The tail is the weak model's own
  rambling (arith_37x3 alone ran a 105 s p99 in auto); the deep ratio
  improved by a fifth, the auto ratio moved with this run's harsher off
  baseline. Quality gate PASS: no mode lost a pair it used to pass.
- **Reliability**: one 502 in auto (0.7 percent, a single request on the
  escalated lane) where the baseline ran clean; deep and off clean.
- **Server ledger** (`/api/adaptive/stats` delta over the run): the
  axis-13 family split is visible in production - `chat` 19 accepted /
  1.158 calls per accepted, `reasoning` 88 / 1.239, `schema` 40 / 1.275
  with 8 repair runs, `consensus` 108 accepted / 3.879 with the vote
  (57 samples) and the parallel burst (94 runs, 10 paid, 405,625
  completion tokens) concentrated where deep mode spends. No `context`
  pair: this 7-case workload holds inside
  the lane's window, unlike the baseline daemon which also carried manual
  decompose probes in its lifetime ledger.

Per-case tables, admission crosschecks and the economics breakdown are in
`report.md` (generated) and `adaptive-report.json` (raw). The fourteen axes
this run measures are summarised in `axes-report.md`.
