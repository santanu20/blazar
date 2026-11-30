# Environment and reproducibility receipt

Weak-model recovery campaign: the same economics harness pointed at a model
that fails often, so the recovery lanes have eligible pairs to rescue. Judge
with `python3 scripts/bench_adaptive.py --from-rows
bench-artifacts/20261129-adaptive-economics-0.6b --output <dir>`.

- **Timestamp (UTC)**: 2026-11-29 09:24 - 09:53
- **Blazar**: commit `ba9e2578` (0.34.3), release build
- **Engine lane**: llama.cpp build 12823 CUDA (`local` tag), sha256
  `e5671b029e36135b8a1e7ee8a1816e283ad12d42719fa5bef4f1665aec9b86ee`
- **Model**: `qwen3-0.6b` Qwen3-0.6B Q4_0 (409 MiB, lane context 16384),
  sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`
  is the 4B; the 0.6B is a hardlink of the resident store copy
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU 8188 MiB, driver 595.99.02,
  kernel 7.0.0-43-generic
- **Serving instance**: isolated gateway 127.0.0.1:11597, slots 4, own XDG
  roots; the host was under real memory pressure during the run (admission
  answered `red:host_pressure` on 28 auto requests, `amber:host_degraded` on
  60 - the readings are part of the measurement)
- **Reproduce**: `python3 scripts/bench_adaptive.py --base-url
  http://127.0.0.1:11597 --model qwen3-0.6b --runs 20 --warmup 2
  --concurrency 1 --no-stream --output <dir>`

## Results

7 cases x 20 runs x 3 modes, concurrency 1, buffered requests.

| mode | accepted | accuracy | calls | calls/accepted | completion tok | p50 ms | p95 ms |
|------|----------|----------|-------|----------------|----------------|--------|--------|
| off  | 105/140  | 0.875    | 140   | 1.333          | 153,489        | 963    | 3,986  |
| auto | 107/140  | 0.892    | 149   | 1.393          | 202,320        | 1,037  | 10,752 |
| deep | 111/140  | 0.925    | 366   | 3.297          | 715,595        | 1,965  | 41,696 |

- Baseline fails 17/140 (12.1%): the workload is recovery-eligible.
- Recovery on the eligible pairs: auto 9 wins / 8 losses (p = 0.50, not
  supported at 20 runs); deep 12 wins / 5 losses (p = 0.072, not supported at
  20 runs; ~50 runs would resolve either way). Quality gate PASS: no mode
  lost a pair it used to pass.
- Release gates: auto and deep FAIL the normal-request p95 gate (2.38x and
  1.66x). The p95 damage is the weak model's own rambling tail (schema_city
  ran 108 s in `off` too); the adaptive retries ride that tail.
- Server ledger (daemon lifetime): consensus pair first_pass 0.439 (the 0.6B
  fails 56% of first attempts on the checker cases), repair 23 runs with
  0.957 gain share, parallel vote 74 runs with 0.188 gain share (474k
  completion tokens, 649 s wall - the expensive stage), decompose answered a
  96,224-token prompt the lane cannot hold (400 PROMPT_TOO_LONG in `off`,
  200 with the correct needle in `auto`, 1.67 s, 2 calls).

Run this campaign next to
`bench-artifacts/20261129-adaptive-economics-release/` (the strong-model
campaign where baseline never fails) to see both ends of the adaptive lane:
the strong pair keeps escalation at zero cost, the weak pair spends it where
rescues happen.
