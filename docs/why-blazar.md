---
layout: doc
title: "Why Blazar"
description: "The receipt-backed case for switching a local-inference setup to Blazar - what it fixes, what it costs, and where it is honestly slower."
doc_kind: "Documentation"
---
## The one-line pitch

Blazar is one Rust binary that runs **eleven upstream engines**
(llama.cpp, mistral.rs, SGLang, vLLM, MLX, stable-diffusion.cpp,
whisper.cpp, the ggml speech engine, Piper, Kokoro, LiteRT-LM) behind
**four API dialects** — OpenAI, Ollama, Anthropic, and Gemini — with
resource-aware scheduling, adaptive inference, durable jobs and
federation. The engines stay unmodified upstream builds, so their
kernels are never your migration risk.

## Drop-in, not rip-and-replace

Point your existing Ollama clients at the same port Blazar serves the
Ollama wire protocol on:

```sh
OLLAMA_HOST=http://127.0.0.1:11435 your-ollama-client
```

OpenAI clients use `http://127.0.0.1:11435/v1`; Anthropic SDKs use the
same host for `/v1/messages`; Gemini clients hit
`/v1beta/models/{model}:generateContent`. One server, every client
family, no client rewrites.

## The ollama pain ledger, closed

These are open, top-reacted issues in the ollama tracker (reaction
counts as of 2026-12-03) next to the Blazar surface that already
addresses each one. Every mitigation below ships in the current
release; the measured claims link to
[BENCHMARK.md](https://github.com/santanu20/blazar/blob/main/BENCHMARK.md).

| ollama open issue | What users ask for | Blazar today |
|---|---|---|
| [#3368](https://github.com/ollama/ollama/issues/3368) (387 reactions) | Reranking | `/v1/rerank` + `/v1/reranking` (Jina alias) + `/api/rerank` |
| [#3185](https://github.com/ollama/ollama/issues/3185) (300) | License notices in artifacts | `blazar pull` captures them; `blazar show` prints them |
| [#5245](https://github.com/ollama/ollama/issues/5245) (222) | Multi-file GGUF import | Shard sets pulled, stored and deleted as one unit |
| [#7865](https://github.com/ollama/ollama/issues/7865) (222) | MCP tool support | Server-mediated MCP for OpenAI, Ollama **and** Anthropic clients |
| [#228](https://github.com/ollama/ollama/issues/228) (194) | Stop cluttering the home dir | XDG layout (`~/.local/share/blazar`), loud fallbacks |
| [#3144](https://github.com/ollama/ollama/issues/3144) (144) | A `/metrics` endpoint | `/metrics` (Prometheus) + OTLP + audit log + PII scrubbing |
| [#162](https://github.com/ollama/ollama/issues/162) (126) | Disable autostart | Installs only when you run the installer; uninstall is complete |
| [#786](https://github.com/ollama/ollama/issues/786) (124) | Image generation | stable-diffusion.cpp lane (Qwen-Image / FLUX class) + ESRGAN upscale |
| [#2006](https://github.com/ollama/ollama/issues/2006) (104) | Rate-limit downloads | `download_speed_limit_mb` config + env, enforced by a shared token bucket |
| [#1005](https://github.com/ollama/ollama/issues/1005) (87) | Context-window management | Pre-admission token math; loud 400s naming both numbers; `num_ctx` honored exactly |
| [#5800](https://github.com/ollama/ollama/issues/5800) (70) | Speculative decoding | MTP, EAGLE, draft-pair, n-gram auto-fallback, closed-loop governors |
| [#4643](https://github.com/ollama/ollama/issues/4643) (69) | Distributed inference | Federation: remotes, model pools, dynamic GPU workers with fleet tokens |
| [#1168](https://github.com/ollama/ollama/issues/1168) (65) | Whisper support | whisper.cpp lane: streaming, word timestamps, VAD, plus a faster Parakeet ASR lane |

Also long-standing complaints with closed equivalents: silent 4096-token
truncation (pre-admission refusal instead), `keep_alive` surprise unloads
(honored to the second), 503 queue overflow (admission control with fit
math), `OLLAMA_NUM_PARALLEL` not doing anything (demand-grown adaptive
slots), engine-churn regressions (pinned engines, digest-verified, boot-
smoke gated, one-command rollback).

## What the gateway costs, and what it pays back

Every number below is from a scripted, reproducible campaign — direct
engine vs the same engine behind Blazar, identical model, quant,
context, sampling and cache state. Full tables including the failed
cells: [BENCHMARK.md](https://github.com/santanu20/blazar/blob/main/BENCHMARK.md).

| Claim | Receipt |
|---|---|
| Overhead is ~free | 40.6 t/s through the gateway vs 41.5 t/s direct (Qwen3.5-9B); re-measured 2026-11-22 on qwen2.5:0.5b: 331.9 vs 338.0 (**-1.8%**) |
| Determinism survives the gateway | greedy parity **20/20** exact vs the same child replayed with captured argv — ollama scores **15/20** run-to-run against itself at temp 0 |
| Tool-call latency | TTFT p50 **14 ms vs ollama's 284 ms** (20.5x) |
| Idle wake | **27 ms** vs ollama's 1753 ms full reload |
| Under sustained load | adaptive reshape 49.1 → 63.0 t/s, zero failed requests |
| Honest losses, published | ITL p99 is 1.4x looser than ollama on the measured lane; cold TTFT is 5% slower. We publish both — see BENCHMARK.md |

## Things only Blazar does

- **Adaptive inference on by default** — one targeted repair, headroom-gated
  resampling, think re-ask, prompt decomposition; every answer carries an
  `x-blazar-adaptive-result` receipt, and `/api/adaptive/stats` shows the
  per-model gains. Nothing here silently rewrites your output.
- **KV as a managed asset** — persistent KV, a session bank, engine
  interchange, checkpoints: prefill work you already paid for survives
  eviction and daemon restarts.
- **Honest refusals with math** — a request that does not fit gets a typed
  507 naming the weights/KV/activation split, not a queue stall or a swap
  death. The `/api/fit` read model shows the plan before you commit.
- **One CLI for the whole lifecycle** — `pull` (license notices included),
  `search` (per-quant SIZE and PARAMS), `import --scan` (adopts existing
  Ollama/HF/LM Studio caches via SHA-256 hardlinks), `quantize`, `doctor`,
  `explain`, `engine use`.
- **Zero-container, zero-registry** — native binaries for Linux
  (x64/aarch64/armv7, glibc and musl), macOS (Intel + Apple Silicon) and
  Windows (x64 + ARM64); models pull straight from HF and engines from
  upstream releases. No vendor registry outage can block your installs.

## Where Blazar is behind (read this before switching)

Receipt honesty cuts both ways:

- **Ecosystem**: ollama has ~189k stars and years of tutorials; Blazar is
  young. If you want the biggest community, use ollama.
- **Apple Silicon MLX receipts**: the MLX lane is live-certified on
  CUDA Linux (see BENCHMARK.md); the published on-metal receipt for
  Apple hardware is still being captured. On a Mac today, ollama's
  default path is the safer choice until our Apple receipt lands.
- **NPU devices**: the OpenVINO lane is real and receipted on the CPU
  device (gateway ≈ free, greedy parity 20/20 — see BENCHMARK.md), but
  Intel-GPU and NPU device receipts need Intel hardware, and the GPU
  plugin is Intel-only (it cannot run on an NVIDIA box). Snapdragon/AMD
  NPU classes are served through federation, not locally.
- **Single-box scope**: no Kubernetes control plane, no multi-node
  disaggregation. If you need >1-box serving, use vLLM or SGLang — we
  speak their engines but the federation is LAN-scale.

If those tradeoffs fit, the [60-second quickstart](https://github.com/santanu20/blazar#60-second-quickstart)
is one curl away.
