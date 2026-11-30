---
layout: doc
title: Benchmarks
description: Measured engine and gateway performance - direct-engine parity, concurrency scaling, tail latency, and lifecycle - with receipts.
doc_kind: Documentation
---
## How we benchmark

Every number on this page comes from a scripted, reproducible campaign against
real engine binaries on real hardware - direct engine versus the same engine
behind the Blazar gateway, identical model, quantization, context, sampling,
and cache state. The full receipt tables, failed cells, and caveats live in
[BENCHMARK.md](https://github.com/santanu20/blazar/blob/main/BENCHMARK.md);
this page shows the campaign charts and headline results.

**Test bed (campaign 2026-09-29):** Intel Core i7-14650HX (24 threads) |
NVIDIA GeForce RTX 4070 Laptop, 8 GiB, driver 580.173.02 | 16 GiB RAM |
Linux Mint 22.3, kernel 7.0.0-31-generic | model Qwen3.5-9B-Q4_K_M.gguf.
Gateway measured at blazar 0.13.0; ratios travel better than absolutes.

## Headline results

<div class="stat-grid" markdown="1">

- **~2%** gateway overhead - 40.6 t/s through the gateway vs 41.5 t/s direct (Qwen3.5-9B at blazar 0.13.0; re-measured 2026-11-22 on qwen2.5-0.5b-instruct: 331.9 t/s vs 338.0 t/s direct, -1.8%, see BENCHMARK.md)
- **104.8 t/s** aggregate at C=4 (40.0 -> 65.9 -> 104.8 across the sweep)
- **554 ms** TTFT p99 at C=4 under sustained bursts
- **117 ms** tool-call TTFT p50 vs 284 ms (ollama) - 2.4x
- **3.63 s** idle-wake to first token (Qwen3.5-9B; the 0.5B lane wakes in 27 ms vs 1753 ms for ollama, BENCHMARK.md 2026-11-22)
- **49.1 -> 63.0 t/s** adaptive reshape under sustained load, zero failed requests

</div>

## Flagship GGUF campaign - Qwen3.5-9B-Q4_K_M

### Single-stream decode throughput

<img src="/blazar/assets/bench/flagship/speed-single-stream.svg" alt="Single-stream decode throughput: gateway vs direct engine" class="bench-chart">

### Gateway overhead

<img src="/blazar/assets/bench/flagship/gateway-overhead.svg" alt="Gateway overhead versus direct engine" class="bench-chart">

### Concurrency scaling

<img src="/blazar/assets/bench/flagship/concurrency-throughput.svg" alt="Concurrency scaling: aggregate throughput vs parallel streams" class="bench-chart">

### Concurrency tail latency

<img src="/blazar/assets/bench/flagship/concurrency-ttft.svg" alt="TTFT tail latency vs concurrency" class="bench-chart">

### Resource cost vs concurrency

<img src="/blazar/assets/bench/flagship/concurrency-vram.svg" alt="VRAM and memory cost vs concurrency" class="bench-chart">

### Long-context degradation

<img src="/blazar/assets/bench/flagship/ctx-curve.svg" alt="Throughput degradation across context lengths" class="bench-chart">

### VRAM vs context

<img src="/blazar/assets/bench/flagship/vram-vs-context.svg" alt="VRAM footprint across context lengths" class="bench-chart">

### Cold start and idle wake

<img src="/blazar/assets/bench/flagship/lifecycle-cold-idle.svg" alt="Cold start and idle wake latency" class="bench-chart">

## SGLang safetensors campaign

The same harness against the SGLang lane on quantized safetensors - a
different engine, the same gateway behavior.

<img src="/blazar/assets/bench/sglang/speed-single-stream.svg" alt="SGLang campaign: single-stream throughput" class="bench-chart">

<img src="/blazar/assets/bench/sglang/concurrency-throughput.svg" alt="SGLang campaign: concurrency scaling" class="bench-chart">

<img src="/blazar/assets/bench/sglang/concurrency-ttft.svg" alt="SGLang campaign: TTFT tail latency" class="bench-chart">

<img src="/blazar/assets/bench/sglang/concurrency-vram.svg" alt="SGLang campaign: resource cost vs concurrency" class="bench-chart">

<img src="/blazar/assets/bench/sglang/ctx-curve.svg" alt="SGLang campaign: long-context degradation" class="bench-chart">

<img src="/blazar/assets/bench/sglang/vram-vs-context.svg" alt="SGLang campaign: VRAM vs context" class="bench-chart">

<img src="/blazar/assets/bench/sglang/lifecycle-cold-idle.svg" alt="SGLang campaign: cold start and idle wake" class="bench-chart">

## Reproduce

The harness ships in the repo, and every campaign is
indexed under `bench-artifacts/INDEX.md`. Only the receipts that the
registries, docs and README cite are tracked there; the other
per-campaign reports, the raw cells (JSONL), per-campaign charts, and
media payloads live on the
[bench-archive release](https://github.com/santanu20/blazar/releases/tag/bench-archive-2026-10).
`python3 scripts/bench_archive.py --apply` updates that set after a
campaign and writes the archive tarball.
The full methodology, checker-verified quality
suites, and every caveat are documented in
[BENCHMARK.md](https://github.com/santanu20/blazar/blob/main/BENCHMARK.md#reproduce).


## Media lanes campaign

The first measured envelope for every non-text lane - `scripts/bench_media.py`
(stdlib-only: warmup before timing, concurrency ladders, VRAM watermark
sampling, append-only JSONL receipts + per-lane CSV, direct-engine baselines
wired from each store row's own component set). Nine batteries banked with
every failed run kept in the receipts alongside its environment block.

Invocation shape - global flags come BEFORE the battery subcommand:

```sh
python3 scripts/bench_media.py --gateway http://127.0.0.1:11435 --out bench-artifacts/<dir>/ speech --lane-speech kokoro --direct
```

`--gateway` defaults to the harness port 11599, not a production daemon -
point it at the daemon you intend to measure. `--direct` runs the
direct-engine arm alongside the gateway arm in the same run (true A/B).

| Lane | Receipt | Baseline |
|---|---|---|
| bert text embeddings via gateway | 80.7 req/s at C=1, 126.4 at C=8 | bare llama-server flatlines near 71 - gateway overhead within noise |
| candle CLIP (in-process, CPU) | 0.556 req/s | honest serialized ceiling, no queueing theater |
| child multimodal embeddings (qwen3vl, content-array) | 6.68 req/s | direct child |
| piper speech | 12.0x realtime | - |
| engine speech (pocket-tts) | 38.7x realtime | 9.8x for a CPU-pinned direct baseline (placement-policy asymmetry, documented) |
| kokoro speech | 1.668 req/s at C=4, rtf 1.74 | direct shim 1.58 req/s - gateway overhead within the +/-5% noise band at every rung |
| qwen-image-2.1 | 46.0 s mean, seed-deterministic (byte-identical PNGs across 15 gateway reps) | 39.7 s direct (+16% - the conservative offload profile on an 8 GiB card, not proxy overhead) |
| wan2.1 t2v | ~35 s per 1 s clip | - |

Full report: [bench-artifacts/20261103-media-lanes/REPORT.md](https://github.com/santanu20/blazar/blob/main/bench-artifacts/20261103-media-lanes/REPORT.md).

KV-cache quality receipts:

- FP8 (`f8_e4m3`) vs f16 KV on qwen2.5-0.5b: perplexity parity at 2048 ctx, +0.141 at 16384 (~2x err bars) - pin-only, the fit ladder never auto-selects it. [bench-artifacts/20261111-fp8-kv-quality/](https://github.com/santanu20/blazar/blob/main/bench-artifacts/20261111-fp8-kv-quality/README.md)
- TTFT: `chunked_prefill_size 2048` = -24.7% uncached-prefill TTFT on a 10K-token prompt (35.1s -> 26.4s), zero quality loss (scheduling knob); warm radix-cache hits ~0.04s regardless; includes an arXiv-verified survey of modern TTFT algorithms. [bench-artifacts/20261112-ttft-chunked-prefill/](https://github.com/santanu20/blazar/blob/main/bench-artifacts/20261112-ttft-chunked-prefill/README.md)
- PD disaggregation overhead on a single GPU: direct lane vs `disagg_pair` + sgl-router = +27-44% steady-state e2e (router hop + mooncake transfer; ~2.5x cold from the 3-process spawn) - PD here is the topology/wiring tier, not a single-box perf win. [bench-artifacts/20261112-pd-overhead/](https://github.com/santanu20/blazar/blob/main/bench-artifacts/20261112-pd-overhead/README.md)

## Adaptive inference A/B harness

Blazar's adaptive inference router is a per-request ladder over trusted checks
(`[adaptive]` mode, header `X-Blazar-Adaptive`, see the API spec). The harness
measures what the ladder actually buys:

- **Auto:** one targeted repair when a trusted check fails with actionable
  detail, then headroom-gated parallel resampling. Without a trusted check the
  first attempt is returned unchanged unless it is an objective non-answer
  (empty, cut off by the token limit, or reasoning that never answered), which
  gets exactly one bounded repair round — in buffered and streaming requests
  alike (a streaming first attempt streams untouched until the terminal frame,
  then a failed tail is repaired; a passing tail is released byte-identical to
  the legacy stream, and the receipt for a recovered tail rides as an SSE
  comment after `data: [DONE]`).
- **Deep:** adds parallel consensus — a rescue that fires only while the
  answer is failing, never a referee over a passing first answer — a think
  re-ask on thinking-capable local models, and the tree-search stage under
  `adaptive.reasoning_search` (the default `auto` policy joins it only with a
  value signal: a calibrated `[reasoning_prm]` pin, a trusted verifier, or a
  requested JSON Schema).
- **Decompose:** prompts that overflow the context window are chunked and
  answered map-reduce style (or agent style) instead of being refused.

Run the fixed task set against the same model in each mode:

    python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11435 --model MODEL \
        --runs 8 --warmup 1 --seed 20261126 --output /tmp/adaptive

Every request of a run uses one wire format. The default streams, and a
passing stream is released untouched, so a streamed run measures the tail
recovery and never the buffered ladder. `--no-stream` sends buffered
requests instead: those run the whole ladder (repair, sampling, thinking,
search) under the live admission verdict and carry the per-stage cost
ledger, so admission, the ledger and compute economics are measured in that
format. TTFT is not observable there. The two formats are different
measurements and never share a run key.

    python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11435 --model MODEL \
        --runs 8 --warmup 1 --seed 20261126 --no-stream --output /tmp/adaptive-buffered

`--timeout-secs` raises the per-request timeout (default 150 s; deep
consensus can run long) and `--no-charts` skips the SVG charts.

The harness compares `off`, `auto` and `deep` under a concurrency ladder
(1/2/4/8 in-flight requests). Task families:

- three exact arithmetic expressions (deterministic checker),
- a keyed numeric table lookup (deterministic checker),
- a strict JSON-Schema extraction (schema-validity checker),
- an adversarial unit-conversion question whose checker rejects the bare
  product and accepts the converted answer — this guards against the removed
  prompt-derived oracle class of bugs,
- an unverifiable free-form task scored by cross-mode agreement only.

Mode order is seeded and interleaved within each case/run. Every mode pins
`X-Blazar-Adaptive` explicitly: a receipt whose own mode differs from the pin
is counted as a pin mismatch in the reliability table and fails the run.
Reports contain, per mode and concurrency level: runs, errors, accuracy on
the checker tasks, TTFT p50/p90/p95/p99 (streamed runs only), end-to-end
latency mean and p50/p90/p95/p99, the normal-request share with its own
p50/p95 and throughput index, pooled decode tokens per second after the
first token (with the number of rows that could report one), mean calls,
provider-reported prompt and completion tokens, the compute economics
below, and the `x-blazar-adaptive-result` receipt of every request. Each
level also states what the whole ladder sustained with all modes
interleaved: requests, wall seconds, requests per second and completion
tokens per second. Every run emits a reproducibility receipt (timestamp,
Blazar version, model id, base URL, seed, run counts, wire format, release
gate thresholds) plus JSON, JSONL, CSV and Markdown outputs under
`output_dir`; charts go to `output_dir/charts/adaptive-*.svg`. Failed runs
are preserved, never cherry-picked.

**Normal-request release gates:** the requests a mode answered without
escalating (no receipt, or a receipt with one round) are its normal traffic,
and that traffic must not get slower because the ladder exists. Against
`off`, on the blocks BOTH modes answered normally, for every concurrency
level and again for all levels pooled, three ratios are judged: normal p50
latency (limit 1.03), normal p95 latency (limit 1.05) and the throughput
index (limit 0.97). A block is one (case, run, level) triple. The latency
quantiles are read per pair - the quantile of the per-block ratios - never
as the ratio of two pooled quantiles: a task mix with short and long tasks
is bimodal, and two medians landing on opposite sides of the gap would read
as a large regression where every pair is unchanged. The throughput index
is the ratio of the two means over the same paired blocks, read the other
way round. The `normal n` column is the paired count on each side. A ratio
beyond its limit is `fail` and fails the run. A ratio inside its limit is
`pass` only when a paired bootstrap over the blocks puts its whole 95%
interval inside the limit as well; otherwise it is `unproven`, which is
listed and does not fail the run: a small run cannot show that nothing
regressed, only that something did. Fewer than 20 normal samples on either
side leaves a gate unproven too. Raise `--runs` until no gate is unproven
before quoting a release verdict.

**Compute economics:** cost per accepted answer is everything a mode spent
divided by the answers the deterministic checkers accepted, failures
included: model calls, prompt tokens, completion tokens and engine
milliseconds (the last only where the engine reports timings; the row count
sits beside it). The report also lists the extra calls each successful
recovery cost and the calls-per-accepted ratio against `off`. When the
server exposes `GET /api/adaptive/stats`, the run records the per-pair
counter deltas across the measurement window, so the gateway's own totals
(calls, accepted answers, tokens, engine time) can be set against what the
harness observed from the outside.

**Recovery-eligible pairs:** quality is judged on every pair, but recovery
value can only be shown where `off` actually failed. The recovery section
isolates the (case, run) pairs where `off` failed its checker or delivered
a non-answer and reports, per adaptive mode, how many of those it won, how
many it lost, the extra calls per win, and whether the wins are supported by
an exact sign test (p < 0.05). When `off` never failed the section says so:
such a run cannot demonstrate recovery value and must not be quoted as if
it did.

**Admission and the stage ledger:** buffered receipts carry `admission=`
(the most restrictive verdict that shaped the request: `green`, or
`amber`/`red` with the reading that caused it), `stages=` (wall
milliseconds and prompt/completion tokens per stage) and `accepted=`. The
report counts the verdicts per mode, averages what each stage spent, and
cross-checks the lane's own `accepted` flag against the checkers: answers
the lane stood behind that the checker failed, and answers the lane rejected
that the checker passed. Both counts describe how far the trusted checks can
be leaned on; they are information, not a gate.

**Re-judging and reusing a run:** a run key (harness version, model, Blazar
version, case list, runs, warmup, seed, ladder and wire format) identifies
one measurement and is written into the receipt. `--reuse-from DIR`
re-judges the finished run under `DIR/*/adaptive-report.json` that carries
the same key instead of sending a request, so a harness fix costs no GPU
time; `--from-rows DIR` re-judges one run whatever its key. Both restate
the verdicts under the current harness and record where the rows came from.
`python3 scripts/bench_adaptive_selftest.py` exercises every verdict branch
against synthetic rows without a server; CI runs it, and so must any change
to the harness.

**Quality gate:** two pooled invariants, judged over every concurrency level
as matched pairs (same task, run, and level). A mode fails only on a
*significant* net loss (exact one-sided sign test on the pairs the modes
disagree on, p < 0.05) or when it delivers more non-answers than `off`.
Per-level point estimates are reported for information, never gated: a
sampling run on a non-deterministic engine moves a 7-8 sample level by one
ramble. Transport and gateway errors are accounted apart as reliability.
`--from-rows DIR` re-judges an earlier run's `rows.jsonl` under the current
gate, so an old verdict can be restated without spending the GPU again.
`deep` must justify its extra calls with a measurable accuracy or agreement
gain; a latency win with flat quality is not a quality claim. Use
`--decompose-tasks` to add oversized-prompt cases once a model with a pinned
context is configured.

**Interpretation:** the task set is a diagnostic smoke test, not a held-out
reasoning leaderboard. It validates the checkers, the router receipts, cost
accounting and the concurrency behaviour; it cannot establish general
reasoning ability. Quality claims require frozen model revisions, held-out
domain suites with independent checkers, matched token/latency budgets,
per-domain ablations and confidence intervals. The design record
(`docs/research/2026-11-26-adaptive-inference-v2.md`) documents the evidence
base and citations for each stage of the ladder.

**Release-build measurement (2026-11-29):** the buffered run
`bench-artifacts/20261129-adaptive-economics-release/README.md` and its
streaming companion `bench-artifacts/20261129-adaptive-economics-release-stream/README.md`
(qwen3-4b on llama.cpp, 20 runs, levels 1 and 2, release build of commit
`9879af62`) are the first campaign judged on paired release gates and
recorded against the server ledger.
**Weak-model recovery measurement (2026-11-29):** `bench-artifacts/20261129-adaptive-economics-0.6b/README.md`
points the same harness at `qwen3-0.6b`, a model whose baseline fails 12% of
the checker cases. `auto` bought 2 extra accepted answers for 4.5% more calls
and a p95 tail it failed the gate on (the weak model's own rambling);
`deep` bought 6 accepted answers (accuracy 0.875 to 0.925) for 2.5x the
calls, and the recovery was 12 wins against 5 losses on the eligible pairs -
not significant at 20 runs, resolvable at ~50. The pair ledger priced the
stages: repair paid off on 22 of 23 runs, the vote rescued 18.8% of its 74
runs, and decompose answered a 96k-token prompt the lane must otherwise
refuse (400 PROMPT_TOO_LONG in `off`).

**Weak-model re-run after the fourteen quality axes (2026-11-30):**
`bench-artifacts/20261129-adaptive-economics-0.6b-axes/README.md` repeats the
identical campaign (same seed, cases, engine, model) on commit `21f280d5`,
the branch tip carrying the fourteen adaptive quality axes
(`axes-report.md` in the same directory summarises one commit per axis).
Paired recovery moved from 9 wins / 8 losses to 13 / 6 (p = 0.083) at 5%
more calls per accepted answer, and `deep` spent 40% fewer completion
tokens at half the p95 tail with accepted accuracy inside run noise - the
step-wise reasoning check stops looping chains from winning rounds, and the
Wilson cut bar retires stages that never pay on this pair. The off lane
drifted 105 to 101 accepted answers on its byte-identical legacy path,
which is the GPU's run-to-run nondeterminism and the reason the paired
columns are the comparison that cancels it.
 Every gate passed on the buffered
requests (p50 +0.2%, p95 +1.5-2%, throughput within 1% of `off`; 0
unproven); the streaming run left two deep cells unproven with no
failure. `auto` cost exactly what `off` cost on a workload the model
answers on the first attempt (1.167 calls per accepted answer in both);
`deep` spent 1.24x the calls for zero quality change, and its own ledger
shows why (`parallel_gain 0.0`): the referee vote was cut after the
pair's first 30 fruitless runs and kept alive only by the 1-in-4 probe.
The receipts also record the streaming trade-off of a trusted check
(JSON-schema answers are delivered buffered-then-synthesized, so
time-to-first-token equals answer latency while `off` streams from
15 ms).

**Process-reward status:** the tree-search stage consumes a
`ProcessRewardModel` HTTP adapter (`[reasoning_prm]`: `url`, optional
`api_key_env`, optional `calibration_id`, `timeout_ms` 100–5,000; protocol
`blazar-process-reward-v1`). Scores count as calibrated only when the returned
ID matches the configured pin; everything else is neutralized before it can
affect selection. No PRM endpoint is enabled by default, and adapter support
is not evidence that a calibrated evaluator exists. Validate calibration and
out-of-distribution behaviour on generated search states before trusting PRM
scores.

Do not describe Blazar as state-of-the-art until broad, reproducible held-out
benchmarks demonstrate a statistically defensible improvement over appropriate
baselines at comparable compute.
