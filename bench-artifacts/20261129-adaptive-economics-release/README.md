# Environment and reproducibility receipt

Run covered by `report.md` / `adaptive-report.json` / `rows.jsonl` /
`summary.csv` (harness `scripts/bench_adaptive.py` v6, buffered mode:
840 requests = 7 cases x 20 runs x 3 modes x concurrency ladder 1/2, plus
2 warm-up rounds, seed 20261126, mode order seeded and interleaved per
(case, run)). Buffered means every request ran the full adaptive ladder:
the learned gate, the spend-time admission and the stage ledger. It is the
companion of `20261129-adaptive-economics-release-stream` (the same cases
in the streaming wire format).

- **Timestamp (UTC)**: 2026-11-29T09:00:55Z to 09:03:05Z (harness receipt
  09:03:05Z; 76.7 s wall at concurrency 1, 42.1 s at concurrency 2).
- **Blazar**: worktree `fix/adaptive-per-stage-gain` at commit `9879af62`
  (0.34.3), release build of `cargo build --release -p blazar --bin
  blazar`. The tree carries the adaptive economics waves: per-stage gain
  shares with an exact-average window and a 1-in-4 probe (W1), the stage
  ledger (`stages=`, `engine_ms=`, `accepted=`) and the pair cost totals
  (W2), live admission with the burst claim (`admission=`) (W3), the
  harness itself (W4), and the best-of-n seat claim.
- **Engine lane**: llama.cpp, `local` tag registered against the installed
  `b12823-cuda` binary (build 12823, CUDA, engine sha256
  `e5671b029e36135b8a1e7ee8a1816e283ad12d42719fa5bef4f1665aec9b86ee`).
- **Model**: `qwen3-4b` (Qwen3-4B-Instruct-2507 GGUF Q4_K_M, ~2.3 GiB,
  sha256
  `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`),
  hardlink-imported from the resident store - zero extra disk, same bytes.
  The non-thinking instruct variant: no reasoning-token burn.
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, driver
  595.99.02), otherwise idle during the run. OS: Linux 7.0.0-43-generic.
- **Serving instance**: an isolated gateway on `127.0.0.1:11597` (the
  resident daemons on 11435 and 11446 kept serving, untouched), isolated
  `XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_CACHE_HOME`, `slots = 4`,
  open loopback (no API keys on the gateway). The harness drove `off` /
  `auto` / `deep` per request via the `X-Blazar-Adaptive` header, `off`
  included.
- **Reproduce** (from the worktree, against the isolated roots; set the
  isolated port in its config BEFORE any CLI call - a CLI call restarts
  whatever daemon answers on the configured port):
  - `cargo build --release -p blazar --bin blazar`
  - `blazar engine local ~/.local/share/blazar/engines/b12823-cuda/llama-b12823/llama-server`
  - `blazar import ~/.local/share/blazar/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --name qwen3-4b --quant Q4_K_M`
  - `blazar serve` with config `port = 11597`, `host = "127.0.0.1"`,
    `slots = 4`
  - `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11597 --model qwen3-4b --runs 20 --warmup 2 --concurrency 1,2 --no-stream --output bench-artifacts/20261129-adaptive-economics-release`

## What the run measured

The workload is seven cases a 4B model answers correctly on the first
attempt: three arithmetic, one table lookup, one JSON-schema answer, one
unit conversion, one freeform sentence. Every checker accepted every
answer in every mode (accuracy 1.0, 240 judged requests per mode, paired
wins 0 / losses 0). The quality gate passes and the recovery report
states honestly: `off` never failed a checker or delivered a non-answer,
so this run cannot demonstrate recovery value. It measures the cost side.

### Compute economics (server ledger, `/api/adaptive/stats` delta over the run)

| Pair (`model\|task_family`) | Requests | Calls | Accepted | Prompt tokens | Completion tokens | Engine ms | Parallel runs |
|---|---|---|---|---|---|---|---|
| `qwen3-4b\|consensus` (deep votes here) | 240 | 307 | 240 | 8103 | 4060 | 52937 | 67 |
| `qwen3-4b\|plain` (auto arithmetic/table/unit) | 240 | 240 | 240 | 6320 | 3445 | 44921 | 0 |
| `qwen3-4b\|schema` (JSON schema answer) | 80 | 80 | 80 | 2400 | 560 | 7418 | 0 |

| Mode | Calls | Escalated requests | Calls per accepted | Completion tokens per accepted |
|---|---|---|---|---|
| off | 280 | 0 | 1.167 | 15.52 |
| auto | 280 | 0 | 1.167 | 15.52 |
| deep | 347 | 67 | 1.446 (1.24x off) | 18.08 |

`auto` cost exactly what `off` cost: it never left the first attempt on a
request that passed. `deep` spent 67 extra calls on the 67 requests whose
referee vote still ran, bought no quality (every first attempt already
passed), and the ledger shows it: `parallel_gain 0.0` over 67 vote runs.

### The learned gate on a strong pair (W1, live)

The deep receipts tell the cut in order: 31 requests ran the vote while
the pair was unjudged (`gain=n/a`), 29 after the pair was judged and
still voting (`gain=no`), then 220 with the vote cut (`gain=yes`, route
`direct`). The 1-in-4 probe kept 67 votes alive after the cut, so the
pair keeps measuring a stage it stopped paying for.

### Release gates (paired blocks, bootstrap 400 resamples, 95% interval)

Thresholds: p50 latency ratio <= 1.03, p95 <= 1.05, throughput ratio >=
0.97 against `off` on the same (case, run, concurrency) blocks.

| Level | Mode | p50 | p95 | Throughput |
|---|---|---|---|---|
| c1 | auto | 1.0019 [1.0000, 1.0025] pass | 1.0172 [1.0133, 1.0305] pass | 1.0095 [0.9972, 1.0338] pass |
| c1 | deep | 1.0011 [0.9987, 1.0022] pass | 1.0210 [1.0127, 1.0250] pass | 1.0128 [0.9970, 1.0413] pass |
| c2 | auto | 1.0000 [0.9983, 1.0009] pass | 1.0185 [1.0151, 1.0324] pass | 0.9998 [0.9972, 1.0024] pass |
| c2 | deep | 0.9998 [0.9983, 1.0007] pass | 1.0151 [1.0090, 1.0197] pass | 1.0009 [0.9984, 1.0038] pass |

Gates: ok, 0 failures, 0 unproven. The normal requests (the ones every
mode answers on the first attempt) pay about +0.2% at the median and
+1.5-2% at p95 under an adaptive mode.

### Latency and throughput by level

| Level | Mode | p50 ms | p95 ms | p99 ms | Normal req/s |
|---|---|---|---|---|---|
| c1 | off | 92.6 | 426.4 | 428.1 | 5.77 |
| c1 | auto | 92.7 | 425.8 | 426.6 | 5.82 |
| c1 | deep | 106.2 | 426.6 | 847.5 | 5.09 |
| c2 | off | 110.2 | 461.4 | 463.8 | 10.52 |
| c2 | auto | 110.1 | 459.4 | 462.3 | 10.52 |
| c2 | deep | 118.0 | 462.2 | 923.8 | 10.03 |

Level aggregate: 5.48 req/s at c1 (77.2 completion tok/s), 9.98 req/s at
c2 (139.4 completion tok/s). Errors: 0 in every cell.

### Admission and the stage ledger

Every adaptive request read `admission=green` (280 auto + 280 deep): four
slots, at most two requests in flight, no queue, a healthy host. The
ledger charged `first` a mean 179 ms of wall time over 26.9 prompt / 13.3
completion tokens; the deep `parallel` stage 67 runs at a mean 124 ms
(26.6 / 9.2 tokens). The acceptance cross-check found no request the lane
accepted and a checker failed (0) and none the lane rejected and a
checker passed (0) over 240 judged rows.

## Caveats

- One model, one engine lane, one GPU, one workload set that this model
  answers perfectly. The numbers do not generalise to other hardware,
  models or workloads; they are a reproducible baseline for this pair.
- No direct-engine comparison in this harness: the baseline is the same
  gateway with `X-Blazar-Adaptive: off`, so the gate ratios isolate the
  adaptive layers, not Blazar versus llama-server.
- Checker acceptance is the correctness proxy (exact answers, schema
  validity). No independent quality grader exists for the freeform case.
- `engine_ms` is the engine's own `timings` report summed over the
  rounds that reported one; a streamed round reports none.
