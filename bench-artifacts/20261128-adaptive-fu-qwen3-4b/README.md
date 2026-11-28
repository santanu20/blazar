# Environment and reproducibility receipt

Run covered by `report.md` / `adaptive-report.json` / `rows.jsonl` /
`summary.csv` (harness `scripts/bench_adaptive.py` v4: 672 requests =
7 cases x 8 runs x 3 modes x concurrency ladder 1/2/4/8, seed 20261126,
mode order seeded and interleaved per (case, run)).

- **Timestamp (UTC)**: 2026-11-28T17:35:57Z (harness receipt); ~11 min wall.
- **Blazar**: worktree `feat/adaptive-inference-v2` at commit `54b8df8c`
  (0.34.3) - the adaptive follow-up wave is IN this tree: LoRA variant
  stamps ride every adaptive round (the `model+adapter` spelling reaches
  the proxy's variant stamps), an armed direct-only stream whose first
  response is a child 5xx re-enters the buffered ladder and re-renders
  the stream, and the harness below pins `off` explicitly. Release
  build: `target/release/blazar`.
- **Engine lane**: llama.cpp, `local` tag registered against the installed
  `b12823-cuda` binary (build 12823, CUDA, engine sha256
  `e5671b029e36135b8a1e7ee8a1816e283ad12d42719fa5bef4f1665aec9b86ee`).
- **Model**: `qwen3-4b` (Qwen3-4B-Instruct-2507 GGUF Q4_K_M, ~2.3 GiB,
  sha256
  `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`),
  hardlink-imported from the resident store - zero extra disk, same bytes.
  The non-thinking instruct variant: no reasoning-token burn, so the
  0.6B campaign's KV-pool pressure does not occur here.
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, driver
  595.99.02), otherwise idle during the run. OS: Linux 7.0.0-43-generic.
- **Serving instance**: an isolated second gateway on `127.0.0.1:11598`
  (the resident daemon on 11435 kept serving, untouched), isolated
  `XDG_DATA_HOME` store, open loopback (no API keys). The config carried
  the `[adaptive]` switch UNSET (lane default: auto local / off remote);
  the harness drove `off` / `auto` / `deep` per request via the
  `X-Blazar-Adaptive` header, `off` included (commit 54b8df8c pins the
  header for the off mode - the earlier default-flip campaign's off rows
  ran unpinned and therefore AUTO under the flip; this campaign
  re-establishes the true legacy baseline).
- **Reproduce** (from the worktree, against an isolated data root):
  - `blazar engine local ~/.local/share/blazar/engines/b12823-cuda/llama-b12823/llama-server`
  - `blazar import ~/.local/share/blazar/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --name qwen3-4b --quant Q4_K_M`
  - `blazar serve` with config `port = 11598`, `host = "127.0.0.1"`, no
    keys, `[adaptive]` unset
  - `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11598 --model qwen3-4b --runs 8 --warmup 1 --seed 20261126 --output <this dir>`
- **Gate verdict**: PASS on all three counts - paired one-sided sign
  test (no significant quality loss for `auto` or `deep` against `off`),
  point-estimate (pooled per-case accuracy never below off), and the
  non-answer invariant (0/0/0). Every verifiable row passed in every
  mode (192/192 per mode; `freeform_sky` is `checker: none` -
  unverifiable by design, excluded from accuracy). Reliability:
  0 errors / 224 requests in all three modes - the 0.6B campaign's
  engine 500s (KV-pool exhaustion and a spec-decode upstream crash under
  load) did not reproduce on this model.
- **Auto's cost profile on a mid-size model**: first-pass latency
  preserved within the arming overhead (C=1 TTFT p50 94 ms vs off
  74 ms; identical total p50 229 ms), calls 1.00 per request, receipts
  only where a trusted check arms (`schema_city`: schema + contract,
  route=direct, selection=first_pass, zero extra calls). The ladder had
  nothing to rescue: the model answers every verifiable case on the
  first attempt, so `auto` rides the direct route and adds no calls -
  the null result that a no-regression default is supposed to show.

Raw run files (`report.md`, `rows.jsonl`, `summary.csv`,
`adaptive-report.json`, `serve.log`, `bench.log`) live beside this README
in the run directory - kept local by the repo's bench-artifacts
convention (only `bench-artifacts/INDEX.md` and this README are tracked);
`report.md` carries the full per-concurrency tables and the pooled
quality-gate detail.

## Manual off-vs-auto A/B (same instance, hand-inspected)

Follow-up spot-check on the same isolated instance: 12 prompt pairs
(off header vs default auto, `temperature: 0`) hand-inspected, plus an
order-balanced interleaved timing set (6 reps, alternating first-mover).

- **Quality**: identical answers in both modes on every pair. The 4B
  instruct answers all standard cases correctly first-attempt, and on
  hard cases it is wrong the same way a bare engine is - e.g.
  `847 * 396`: off answered 336412, auto 335312 (truth 335412) - a
  confident wrong number has no trusted check to catch it, so auto
  honestly rides direct (`calls=1 stop=first_pass`). Auto's ladder
  rescues detectable failures (non-answers, schema/contract breaks);
  silent wrongness is not detectable without a verifier. On this model
  none occur naturally - the null quality delta is the model's ceiling,
  not a harness artifact.
- **Perf**: pooled p50 443 ms (off) vs 437 ms (auto) - parity within
  noise once request order is balanced (identical prompts give the
  second request a KV prefix-cache advantage; run interleaved to
  compare fairly).
- The detectable-failure rescue is visible on the thinking 0.6B (same
  gateway): a tight-token request returns empty content with
  `finish_reason=length` under `off`, while the auto default repairs it
  in one round (`route=direct>repair calls=2 stop=repaired`) - see the
  20261128-adaptive-default-flip campaign.

