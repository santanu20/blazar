# Environment and reproducibility receipt

Run covered by `report.md` / `adaptive-report.json` / `rows.jsonl` /
`summary.csv` (harness `scripts/bench_adaptive.py` v4: 672 requests =
7 cases x 8 runs x 3 modes x concurrency ladder 1/2/4/8, seed 20261126,
mode order seeded and interleaved per (case, run)).

- **Timestamp (UTC)**: 2026-11-28T16:39:34Z (harness receipt); ~34 min wall.
- **Blazar**: worktree `feat/adaptive-inference-v2` at commit
  `0905c394ff213065a38647d5f5fd691b1af37f9c` (0.34.3) with the uncommitted
  working-tree state under test: the adaptive default flip - local chat
  lanes default to `auto`, remote lanes to `off`, with lane-structural
  demotion (stream/best_of on Anthropic, recipe/PD lanes, ollama best_of,
  pool-routed remote members, caller tools / n>1, LoRA variant spellings).
  Debug build: `target/debug/blazar`.
- **Engine lane**: llama.cpp, `local` tag registered against the installed
  `b12823-cuda` binary (build 12823, CUDA, engine sha256
  `c6c3e6d604df5518f16054e17c1a6a7e164317a7e47c1209a16e6e68b42cb032`).
- **Model**: `qwen3-0.6b` (GGUF Q4_0, 428,970,080 bytes, sha256
  `da2572f16c06133561ce56accaa822216f2391ef4d37fba427801cd6736417d4`),
  hardlink-imported from the resident store - zero extra disk, same bytes.
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, driver
  595.99.02), ~1 GiB otherwise occupied during the run.
  OS: Linux 7.0.0-43-generic.
- **Serving instance**: an isolated second gateway on `127.0.0.1:11598`
  (the resident daemon on 11435 kept serving, untouched), isolated
  `XDG_DATA_HOME` store, open loopback (no API keys). The config carried
  the `[adaptive]` switch UNSET, so the new lane default (auto local /
  off remote) is exactly what ran; the harness drove `off` / `auto` /
  `deep` per request via the `X-Blazar-Adaptive` header.
- **Reproduce** (from the worktree, against an isolated data root):
  - `blazar engine local ~/.local/share/blazar/engines/b12823-cuda/llama-b12823/llama-server`
  - `blazar import ~/.local/share/blazar/models/Qwen3-0.6B-Q4_0.gguf --name qwen3-0.6b --quant Q4_0`
  - `blazar serve` with config `port = 11598`, `host = "127.0.0.1"`, no
    keys, `[adaptive]` unset
  - `python3 scripts/bench_adaptive.py --base-url http://127.0.0.1:11598 --model qwen3-0.6b --runs 8 --warmup 1 --seed 20261126 --output <this dir>`
- **Gate verdict**: PASS - the paired one-sided sign test finds no
  significant quality loss for `auto` or `deep` against `off` (every
  case p >= 0.387), and no adaptive mode delivered more non-answers than
  `off` (0/0/0). Reliability, reported separately from the gate: `auto`
  0 errors / 224 requests (off: 2/224); `deep` 16/224, dominated by its
  120 s adaptive deadline at high concurrency - `deep` stays opt-in, the
  flip arms `auto`.
- **Auto's cost profile**: first-pass latency preserved (C=1 TTFT p50
  25-60 ms vs off 21-60 ms), calls ~1.0-1.5 per request, and the
  pre-bench smoke checks showed the default rescuing a
  `reasoning_no_answer` first attempt that the `off` lane returned broken
  (empty content, `finish_reason=length`).

Raw run files (`report.md`, `rows.jsonl`, `summary.csv`,
`adaptive-report.json`, `serve.log`, `bench.log`) live beside this README
in the run directory - kept local by the repo's bench-artifacts
convention (only `bench-artifacts/INDEX.md` and this README are tracked);
`report.md` carries the full per-concurrency tables and the pooled
quality-gate detail.
