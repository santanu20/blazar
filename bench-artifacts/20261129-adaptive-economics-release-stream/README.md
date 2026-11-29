# Environment and reproducibility receipt

Run covered by `report.md` / `adaptive-report.json` / `rows.jsonl` /
`summary.csv` (harness `scripts/bench_adaptive.py` v6, streaming wire
format: 420 requests = 7 cases x 20 runs x 3 modes at concurrency 1, plus
2 warm-up rounds, seed 20261126, mode order seeded and interleaved per
(case, run)). Every request asked for a token stream with usage frames.
It is the companion of `20261129-adaptive-economics-release` (the same
cases buffered). It ran second, on the same daemon, so the learned gate
started with the pair already judged by the buffered run.

- **Timestamp (UTC)**: 2026-11-29T09:03:06Z to 09:04:30Z (harness receipt
  09:04:30Z; 77.0 s wall).
- **Blazar**: worktree `fix/adaptive-per-stage-gain` at commit `9879af62`
  (0.34.3), release build. The tree carries the adaptive economics waves
  (per-stage gain shares, the stage ledger, live admission with the burst
  claim) and the fix that reads the usage frame a streamed attempt sends
  behind its finish reason.
- **Engine lane**: llama.cpp, `local` tag registered against the installed
  `b12823-cuda` binary (build 12823, CUDA, engine sha256
  `e5671b029e36135b8a1e7ee8a1816e283ad12d42719fa5bef4f1665aec9b86ee`).
- **Model**: `qwen3-4b` (Qwen3-4B-Instruct-2507 GGUF Q4_K_M, ~2.3 GiB,
  sha256
  `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`),
  hardlink-imported from the resident store - zero extra disk, same bytes.
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, driver
  595.99.02), otherwise idle during the run. OS: Linux 7.0.0-43-generic.
- **Serving instance**: an isolated gateway on `127.0.0.1:11597` (the
  resident daemons on 11435 and 11446 kept serving, untouched), isolated
  `XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_CACHE_HOME`, `slots = 4`.
  The harness drove `off` / `auto` / `deep` per request via the
  `X-Blazar-Adaptive` header, `off` included.
- **Reproduce** (from the worktree, against the isolated roots; see the
  buffered receipt for the engine, model and serve steps):
  - `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11597 --model qwen3-4b --runs 20 --warmup 2 --concurrency 1 --output bench-artifacts/20261129-adaptive-economics-release-stream`

## What the run measured

Same seven cases, same perfect checker record (accuracy 1.0, 120 judged
requests per mode, paired wins 0 / losses 0); the recovery report again
states that `off` never failed, so this run measures the cost side and
the streaming behaviour.

### Compute economics (server ledger, `/api/adaptive/stats` delta over the run)

| Pair (`model\|task_family`) | Requests | Calls | Accepted | Prompt tokens | Completion tokens | Engine ms | Parallel runs |
|---|---|---|---|---|---|---|---|
| `qwen3-4b\|consensus` | 120 | 145 | 120 | 3855 | 2001 | 19614 | 25 |
| `qwen3-4b\|plain` | 120 | 120 | 120 | 3160 | 1722 | 0 | 0 |
| `qwen3-4b\|schema` | 40 | 40 | 40 | 1200 | 280 | 3589 | 0 |

| Mode | Calls | Escalated requests | Calls per accepted | Completion tokens per accepted |
|---|---|---|---|---|
| off | 140 | 0 | 1.167 | 15.53 |
| auto | 140 | 0 | 1.167 | 15.52 |
| deep | 165 | 25 | 1.375 (1.18x off) | 17.84 |

Two ledger facts belong to the streaming format. The `plain` pair shows
tokens with `engine_ms 0`: a streamed round reports its usage in a frame
behind the finish reason and no `timings` object, so tokens are counted
and engine time is not. `deep` escalated only 25 of its 100 plain
requests - the pair was already judged and cut by the buffered run, and
the 1-in-4 probe is what kept 25 votes alive (deep receipts: 105 with the
vote cut, 20 judged, 15 stream-tail recoveries without a controller
receipt).

### Time to first token: the trusted-check stream

| `schema_city` (JSON schema answer) | TTFT p50 ms | Latency p50 ms | Frames |
|---|---|---|---|
| off | 15.2 | 92.2 | token stream |
| auto | 92.7 | 92.9 | one synthesized stream |
| deep | 92.5 | 92.7 | one synthesized stream |

A JSON-schema answer needs the whole answer before the schema can be
checked, so an adaptive lane answers it buffered and delivers the result
as a synthesized stream: time-to-first-token equals the answer's latency
while `off` streams tokens from 15 ms. Total latency is unchanged (+0.5%).
This is the documented trade-off of the trusted check; `stream: false`
or `X-Blazar-Adaptive: off` are the escapes when tokens matter more.

### Release gates (paired blocks, bootstrap 400 resamples, 95% interval)

| Level | Mode | p50 | p95 | Throughput |
|---|---|---|---|---|
| c1 | auto | 1.0025 [1.0007, 1.0042] pass | 1.0212 [1.0154, 1.0317] pass | 1.0107 [0.9964, 1.0369] pass |
| c1 | deep | 1.0039 [1.0019, 1.0056] pass | 1.0303 [1.0187, 1.0652] unproven | 0.9969 [0.9572, 1.0384] unproven |

Gates: ok, 0 failures, 2 unproven. `deep` leaves fewer normal blocks to
pair (its votes escalate some), so its p95 and throughput intervals stay
wide; a verdict needs more runs (`--runs 40`), not a re-run of this one.

### Latency and throughput (c1)

| Mode | p50 ms | p95 ms | p99 ms | TTFT p50 ms | Normal req/s |
|---|---|---|---|---|---|
| off | 92.2 | 427.6 | 429.7 | 15.0 | 5.71 |
| auto | 92.9 | 428.4 | 430.2 | 15.1 | 5.77 |
| deep | 105.5 | 431.7 | 855.2 | 92.5 | 5.47 |

Level aggregate 5.45 req/s (76.2 completion tok/s); errors 0. The deep
TTFT median sits at the answer latency because every deep schema answer
and every deep vote is delivered buffered-then-synthesized.

## Caveats

- Same model, engine, GPU and workload set as the buffered receipt; the
  numbers do not generalise.
- The learned gate's state carried over from the buffered run on the same
  daemon: deep escalations here (25) are the probe cadence, not the cost
  of an unjudged pair (67 in the buffered run).
- Checker acceptance is the correctness proxy.
- No direct-engine comparison in this harness.
