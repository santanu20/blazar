---
layout: doc
title: "Competitive Landscape: Multi-Axis Comparison"
description: "Research note: Blazar vs the local-inference field across 16 axes, with moats, gaps, and recommendations."
doc_kind: "Research note"
---

# Multi-Axial Competitive Landscape — Blazar vs the Field (2026-12-03)

**Method:** live data only — GitHub API repo/issue snapshots (2026-12-03), release
notes of every competitor, Nov-2026 comparison articles (LinuxAndUbuntu LM Studio
vs Ollama showdown, singularitymoments market framing, promptquorum 59-tool
comparison), our own verified feature surface (README.md, BENCHMARK.md,
crates/blazar-core/src/engine_kind.rs:17), plus the two prior in-repo audits this
builds on (2026-09-26 frontier scan, 2026-10-02 competitor pain-point audit —
every mitigation row there is file:line-verified). No training-memory claims.

---

## 1. Executive summary

**Verdict: technically ahead of every local-first competitor on capability
breadth and verifiable honesty; decisively behind on ecosystem and on two
hardware lanes (MLX receipts, NPU/OpenVINO). The architecture bet — one
gateway, many engines — was validated by the market this quarter: ollama
v0.40.0 now ships three runtimes, TGI died, and SGLang is absorbing diffusion
media. The race is now distribution, not architecture.**

- **Moat count: 15** evidence-backed capabilities no local competitor ships
  today (section 5).
- **Gap count: 9**, of which 1 is existential (ecosystem: 1★ vs 188,967★) and
  2 are urgent hardware lanes (MLX live receipt, NPU/OpenVINO) (section 6).
- ollama's top-reacted open issues are a near-exact map of shipped Blazar
  features — 13 of their top 24 issues are things we already fixed with
  receipts (section 5, table A).

---

## 2. The field (2026-12-03 snapshot)

| Project | Stars | Lang | License | Open issues | Velocity | State |
|---|---|---|---|---|---|---|
| **ollama** | 188,967 | Go | MIT | 4,919 | ~daily releases (v0.40.20-rc1 Nov 28) | 3 runtimes (llama.cpp, native Go engine + TurboQuant/RotorQuant, MLX default-on-Apple); `ollama launch claude/codex` agent-CLI launches |
| **llama.cpp** | 137,102 | C++ | MIT | — | daily (b12948) | OpenVINO backend maturing; still the kernel floor everyone rides |
| **vLLM** | 98,100 | Python | Apache-2.0 | 11,750 | v0.34.0 (Nov 16) | Extensible KV default, cache-aware admission (opt-in), block 64, TRITON_ATTN ROCm |
| **LiteLLM** | 64,397 | Python | MIT | — | — | Proxy/gateway, cloud-provider-first |
| **LocalAI** | 50,667 | Go | Apache-2.0 | 102 | — | Self-hosted multi-modal API, docker-centric |
| **Jan** | 46,357 | Rust+TS | Apache-2.0 | — | pushed Nov 23 | GUI-first desktop app w/ headless server |
| **SGLang** | 39,340 | Python | Apache-2.0 | 7,805 | v0.5.23, 1007 PRs / 257 contributors | RadixAttention agentic KV; now diffusion media too (FLUX.3, SANA-Video, Wan-Animate-2) |
| **LM Studio** | n/a (closed) | — | proprietary | — | llmster 0.4.x headless daemon + lms CLI | OpenAI + Anthropic APIs, MLX + GGUF, port 1234; closed source |
| **TGI** | — | Python | Apache-2.0 | archived | **read-only since Mar 2026** | HF recommends vLLM/SGLang — consolidation signal |
| **Blazar** | **1** | Rust | MIT/Apache-2.0 | 1 | v0.35.0 (Dec 3, 2026) | 11 engine lanes, 4 API dialects, this report |

Market framing (Nov 2026 consensus): ollama = developer ergonomics/desktop
single-user; vLLM = enterprise throughput; SGLang = agentic workloads;
runtimes/managers (ollama, LM Studio, Jan) vs engines vs gateways are now
distinct categories. **Blazar is the only product sitting across all three
categories at once** — engine manager (11 lanes), runtime UX (pull/serve/
doctor), and gateway (4 dialects, routing, admission, federation).

---

## 3. Architecture & positioning axis

| | Blazar | ollama | LM Studio | LocalAI | vLLM/SGLang | LiteLLM |
|---|---|---|---|---|---|---|
| Shape | Multi-engine gateway + supervisor + model store, one Rust binary | Monolith, in-process runtimes (3 now) | Closed monolith, GUI+headless | Multi-backend RPC server | Single-engine datacenter server | Cloud proxy, no engines |
| Engine swap | First-class: versioned side-by-side, digest-verified, capability-probed, rollback, boot-smoke gates | Engine churn ships in weekly releases; regressions land open (#12504 prompt-eval slower, #19927 multi-model freeze, #17823 think:false empty on MLX) | 2 runtimes, closed | Many backends, container-first | N/A | N/A |
| Multi-process admission | charges-what-loads: one `device_charge(&SpawnLoad)` derivation for every lane | In-process queue; 503/overflow class documented | Per-model slots | Coarse | Own scheduler (excellent, own scale) | Pass-through |

**Reading:** ollama's v0.40 multi-engine pivot validates the Blazar bet — but
they run engines in-process behind one release train, which is exactly where
their current regressions come from. Blazar's supervised child processes with
pinned versions + boot-smoke + rollback is architecturally immune to that
failure class (receipt: 2026-11-22 audit, qwen3-8b-awq 2.6→46.4-47.0 t/s,
18x, with greedy parity 20/20).

---

## 4. Capability matrix by axis

Legend: ✅ shipped + receipt · ⚠️ partial/roadmap · ❌ absent. Competitor cells
cite their open issues where relevant.

| # | Axis | Blazar | ollama | LM Studio | llama.cpp direct | vLLM / SGLang |
|---|---|---|---|---|---|---|
| 1 | **Engine lanes** | ✅ 11 (llama.cpp, mistral.rs, SGLang, vLLM, MLX⚠, sdcpp, whisper.cpp, speech.cpp, Piper, Kokoro, LiteRT-LM) | 3 (llama.cpp, Go engine, MLX default on Mac) | 2 (GGUF + MLX) | 1 | 1 each |
| 2 | **API dialects** | ✅ 4: OpenAI (chat/Responses/embeddings/rerank/batches/files/audio/images/videos), Ollama (drop-in, OLLAMA_HOST=:11435), Anthropic (Messages+Batch), Gemini | OpenAI + own | OpenAI + Anthropic | OpenAI-ish | OpenAI (+ Anthropic-shape in vLLM) |
| 3 | **Reranking** | ✅ /v1/rerank + Jina alias + /api/rerank | ❌ #3368 (387 reactions, their #1 issue; also #11328 on new engine) | ❌ | ✅ (llama-server) | ⚠️ vLLM has some support |
| 4 | **Embeddings** | ✅ + late-chunking, CLIP/SigLIP image | ⚠️ #10989 (83), #5304 multimodal (77) | ⚠️ | ✅ | ✅ |
| 5 | **MCP tools** | ✅ server-mediated for OpenAI/Ollama/Anthropic clients; in-session realtime MCP | ❌ #7865 (222 reactions) | ✅ | ⚠️ llama-server flags (we wire them) | ❌ |
| 6 | **/metrics + telemetry** | ✅ /metrics + OTLP + audit JSONL + PII scrub | ❌ #3144 (144) | ⚠️ | ⚠️ | ✅ |
| 7 | **Speculative decoding** | ✅ MTP, EAGLE, draft-pair, n-gram auto-fallback, closed-loop governors (park on acceptance collapse) | ⚠️ #5800 (70); Inkling/DFlash drafts on new engine only | ❌ | ✅ (deepest: draft KV types, lookup caches) | ✅ SGLang EAGLE-3/JIT |
| 8 | **Admission/scheduling intelligence** | ✅ VRAM/KV fit math, typed 507 refusal w/ math, demand-grown slots (1.8-2.2x receipts), reshape at quiesce (parked TTFT 28.5→14.3s) | ❌ 503/queue class, OLLAMA_NUM_PARALLEL ineffective (docs FAQ) | ⚠️ slotting, no admission math | ⚠️ manual -np/ctx division | ✅ excellent (PagedAttention/RadixAttention, cache-aware admission in v0.34) |
| 9 | **KV economics** | ✅ persistent KV, session bank, KV interchange proof, vllm kv_offload, ctx checkpoints | ⚠️ prompt cache, lost across restarts | ⚠️ | ✅ (unified/split KV, cache-ram) | ✅ vLLM extensible-KV default; SGLang radix |
| 10 | **Adaptive inference** | ✅ default-on: gated repair/resampling/think-re-ask/decomposition + per-answer receipt + /api/adaptive/stats | ❌ | ❌ | ❌ | ❌ (research-side only) |
| 11 | **Media: STT/TTS** | ✅ whisper streaming (Silero VAD, word ts, DTW), Parakeet (≈0.6% p50 gateway overhead receipt), Piper+Kokoro TTS, realtime voice w/ barge-in+denoise | ❌ #1168 (65) | ❌ | ⚠ whisper.cpp exists | ❌ |
| 12 | **Media: image/video** | ✅ sdcpp (qwen-image/FLUX class), ESRGAN upscale, video gen + mp4/h264 transcode | ❌ #786 (124) | ⚠️ image only | ✅ sdcpp upstream | ⚠️ SGLang now ships diffusion (FLUX.3, SANA-Video) — datacenter scale |
| 13 | **Federation/distributed** | ✅ [[remotes]], model pools (ordered/least_wait/warm_first/adaptive, cache-affinity), dynamic GPU worker join (fleet tokens, one-use invites) | ❌ #4643 (69) | ❌ | ⚠️ RPC server (unauth, we document it) | ⚠️ k8s-level, different scale |
| 14 | **Model ops** | ✅ search (per-quant SIZE), pull w/ license notices, import --scan (Ollama/HF/LM Studio, SHA-256 hardlinks), shard sets, quantize, tune, snapshot, KV inventory | ⚠️ #5245 multi-file GGUF (222), #3185 license notices (300), #228 home clutter (194) | ⚠️ | ⚠️ | ❌ |
| 15 | **Security** | ✅ loopback default, scoped keys (model scope + budgets), TLS, CORS, owner-only config | ⚠️ open 11434 recurring; #12532 | ⚠️ local key | ⚠️ none by default | ⚠️ vLLM --api-key covers /v1 paths only |
| 16 | **Cross-platform** | ✅ Linux x64/aarch64/armv7, macOS Intel+AS, Windows x64+ARM64; CI 11/11 on 3 OSes; no docker | ✅ | ✅ | ✅ | ✅ Linux-first |

---

## 5. Moats — what nobody else ships (evidence-backed)

### Table A — ollama's pain ledger is our feature list

13 of ollama's top-24 reacted open issues are capabilities Blazar already
shipped with receipts (mitigation file:line evidence in the 2026-10-02
pain-points audit, all rows verified):

| ollama open issue (reactions) | Blazar shipped equivalent |
|---|---|
| #3368 reranking (387) | /v1/rerank + /api/rerank, doc-shape normalization |
| #3185 license notices (300) | pull captures + `blazar show` prints them |
| #5245 multi-file GGUF (222) | shard sets pulled/stored/deleted atomically |
| #7865 MCP (222) | server-mediated MCP for all 3 client dialects |
| #228 home clutter (194) | XDG layout, loud fallbacks |
| #3144 /metrics (144) | /metrics + OTLP + audit + PII scrub |
| #162 autostart (126) | explicit install only |
| #786 image gen (124) | sdcpp + ESRGAN lanes |
| #2006 download rate limit (104) | download_speed_limit_mb + token bucket, live receipt 0.945 MB/s @ 1 MB/s cap |
| #1005 ctx mgmt (87) | preflight ctx discipline, num_ctx honored exactly |
| #5800 spec decoding (70) | full spec family w/ closed-loop governors |
| #4643 distributed (69) | federation + dynamic worker join |
| #1168 Whisper (65) | whisper.cpp lane + streaming + VAD/DTW |

### Table B — structural moats (hard to copy even with ollama's resources)

1. **Multi-engine heterogeneity under one admission plane.** 11 lanes incl.
   two datacenter engines (vLLM, SGLang) and four media engines, all charged
   by one `device_charge(&SpawnLoad)` derivation. ollama's 3 runtimes are
   in-process and regress together (their current #12504/#19927 class).
2. **4 simultaneous API dialects** incl. drop-in Ollama replacement
   (OLLAMA_HOST port-level) — the only migration-cost-zero path off ollama.
   LM Studio has 2, ollama effectively 1, vLLM/SGLang 1.
3. **Receipt-honesty engineering as product surface.** Greedy parity 20/20
   (ollama scores 15/20 against itself run-to-run), gateway/direct ratios
   0.94–1.20x across C=1..16 with zero failed requests, flag-attribution
   table, failed-cells honesty, reproduce commands. No competitor publishes
   parity receipts at all.
4. **Adaptive inference default-on** with trusted-check gates and per-answer
   `x-blazar-adaptive-result` receipts + `/api/adaptive/stats` gains ledger.
   Nothing gateway-level exists elsewhere (research-side only).
5. **Demand-grown slots + reshape-at-quiesce** — sustained 1.8-2.2x under
   4-stream pressure, parked-stream TTFT 28.5→14.3s, all receipted.
6. **KV interchange across engines** (persistent KV, session bank, vllm
   kv_offload, ctx checkpoints) — the only local product treating KV as a
   tiered asset (Mooncake-pattern analog, single-node).
7. **Federation with security posture** — fleet tokens, one-use invites,
   per-worker creds, cache-affinity pool strategies.
8. **Engine lifecycle governance** — pinned versions, digest verify,
   capability probes, boot-smoke, regression gates, rollback: structurally
   immune to the engine-churn regression class ollama is shipping right now.
9. **First-party SDKs** (Python + zero-dep TS) over 4 dialects incl. realtime
   voice and Anthropic batches.
10. **Zero-container, zero-registry-deployment** — pulls go to HF + upstream
    engine binaries directly (no single-vendor registry outage in the path;
    ollama.com outages are a documented complaint class).

### What Blazar adds over direct engine (the honest-overhead answer)

- Overhead: −5.7% to +20.4% aggregate throughput variance across the
  concurrency ladder, i.e. ~free at C≥2; STT ≈0.6% p50; relay cost 2.4%/0.9%.
- Benefit: 1.8-2.2x sustained via adaptive slots, 18x regression-catch
  (qwen3-8b-awq), parked-TTFT halving, zero-config spec engagement, one API
  for 11 engines, durable jobs/sessions, admission math instead of 503s.

---

## 6. Gaps — ranked, honest

| # | Gap | Severity | Evidence | Counter-move |
|---|---|---|---|---|
| 1 | **Ecosystem/community**: 1★, 0 forks, no third-party coverage vs ollama 188,967★ (4,919 issues = usage), SGLang 257 contributors, vLLM 98,100★. Even inference-gateway (Go cloud proxy) has 212★. | **existential** | gh api 2026-12-03 | Distribution campaign built on the one asset nobody can copy: receipts. HN/Reddit launch with parity tables, awesome-lists, Homebrew core, YouTube walkthroughs, benchmark-page SEO (site already exists) |
| 2 | **MLX lane has no live receipt** while ollama v0.40.0 made MLX the DEFAULT runtime on Apple Silicon + shipped Inkling 2 Mini (26B/5.4B-active, Apple-only, 79.2% SWE-Bench) + LM Studio ships MLX. Mac = huge local-inference segment; on that platform we're the slower option today. | high | ollama v0.40.0 notes; our lane marked experimental (README) | MLX live-receipt wave on Apple hardware; mlx-lane-spec.md exists (F8) |
| 3 | **NPU/OpenVINO: CPU-device lane shipped + receipted (2026-12-03); Intel-GPU/NPU hardware receipts pending.** ollama has FOUR top-20 issues on NPUs (Ryzen #5186 169r, Intel #3004 111r, Snapdragon #5360 81r, OpenVINO #2169 95r). Blazar now wires the upstream prebuilt OpenVINO engine opt-in (ADR `docs/research/2026-11-25-npu-decision.md`): CPU-device live receipt b12950 (gateway ≈ free, greedy 20/20), GPU-device root-caused as Intel-only, NPU = upstream teaching abort, quantized-KV upstream limit guarded. Intel-GPU/NPU on-metal receipts gated on Intel hardware; Snapdragon/AMD NPU classes = [[remotes]] federation per the ADR. | medium (was high) | GH snapshots; llama.cpp releases; bench-artifacts/2026-12-03-w3-openvino-cpu-receipt | Intel-hardware receipt run when available |
| 4 | **Agent-CLI ergonomics: ALREADY SHIPPED, validated 2026-12-03.** `blazar launch` (existing feature the original scan missed) exceeds ollama's `launch claude/codex`: 6 presets (claude with full Claude-Code provider pinning, codex, opencode, cline, aider, dsh) + generic env-wired exec for any CLI, `--warm` model pre-warm, `--key` (scoped config keys), `--dry-run` (redacted env receipt), `--restore`, preset self-test. Live-validated: presets self-test 6/6, dry-run receipts, real exec + exit-code propagation, warm+exec E2E. | closed (was medium) | live validation 2026-12-03 | None |
| 5 | **Frontier-scan leftovers**: E3 best-of-N (validated 2026-12-03: fan engaged + honest headroom degradation receipt), C2-δ cross-restart KV (validated: bank restored across daemon restart, cached_tokens 23 control), A3 cascade (validated: escalate-to-warm-sibling 20ms hand-off + cold-guard + stats receipt) — all SHIPPED; scan notes were stale. Remaining per the 2026-12-04 re-audit: NONE as gaps — D1 chunked-prefill shaping is SHIPPED as the supervisor ubatch governor (hysteresis streaks 2/10, OOM-capped tiers [1024, 2048], 60s telemetry windows, governed spawn read-side; 5 unit pins green); A2 joint routing+KV awareness is substantially shipped (model_pools strategies incl. cache_affinity/warm_first/least_wait/adaptive); D2 slot banking is shipped (demand-grown adaptive slots, 1.8-2.2x receipts) + cpu-moe offload posture in the profile compiler. Residual honest deltas: a formal joint routing+KV ACTION cost model (A2's full form) and a sustained-load live soak receipt for the ubatch governor ladder — both polish, not gaps. | low (was medium) | W5 live receipts + W7 re-audit | N/A — wave closed |
| 6 | **Local hardware receipts blocked**: speech.cpp Haru-4B needs >8 GiB to boot locally; Wan 2.2 S2V needs ≥40 GiB — both shipped upstream-lane-wise but un-receipted on dev box. | medium | MEMORY next-wave notes | Remote worker receipt via federation lane, or staged hardware access |
| 7 | **Public quality evals**: we prove greedy parity + adaptive gains, but publish no instruction-following/reasoning eval suite; vLLM/SGLang ecosystems carry model-quality leaderboards. | medium-lab | — | Reuse determinism infra for an evals lane (MT-bench-class, local judges) |
| 8 | **Cloud-provider routing**: LiteLLM/ollama-cloud cover multi-cloud. N/A-by-design (local-first), but remote-lane exists ([[remotes]]) — document as positioning choice, not absence. | low | — | — |
| 9 | **Windows GPU driver UX**: advise-only doctor vs LM Studio's bundled runtimes; ollama Windows GPU pain is their issue class, not ours, but first-run smoothness on Windows is table stakes for the segment. | low | doctor surface | First-party driver flow already announce-then-act; extend |

---

## 7. Threats & watch items

1. **ollama multi-engine convergence** — validates us, but with 188k stars they
   will own the "multi-engine local server" phrase if their Go engine + MLX
   stabilize. Their current regression wave (#12504/#19927/#17823) is our
   window; it will not stay open forever.
2. **SGLang absorbing diffusion media** (FLUX.3, HunyuanImage, SANA-Video,
   Wan-Animate-2, FastH3 Omni) at datacenter scale — overlaps our media-lane
   story for anyone with a big GPU; our angle stays single-box/consumer VRAM.
3. **vLLM v0.34 adopting our scheduling ideas** (extensible KV default,
   cache-aware admission) — server-side intelligence is commoditizing; the
   local multi-engine + adaptive + receipt layer remains ours.
4. **LM Studio llmster headless** — closed-source competitor converging on
   our exact shape (headless daemon, 2 API dialects, MLX+GGUF, slotting).
   Open + 4 dialects + 11 engines is the wedge.
5. **TGI death → consolidation**: remaining mindshare pools into
   vLLM/SGLang (server) and ollama (local). A third "local" brand slot is
   open precisely because ollama's issue ledger is unaddressed — that slot
   is ours to take or lose.

---

## 8. Recommendations (priority order)

1. **Ecosystem offensive (gap #1, this quarter).** Publish the parity
   receipts externally — HN "Show HN", r/LocalLLaMA, awesome-local-LLM.
   The 13-issues-fixed table (§5A) IS the launch post. Homebrew core tap
   + content pipeline. Nothing else moves the existential needle.
2. **MLX live receipt (gap #2).** Highest competitive urgency: the default
   Mac path is currently ollama's fastest story. Ship receipts on Apple
   Silicon hardware.
3. **OpenVINO/NPU lane (gap #3).** llama.cpp backend now serves it; wire the
   lane, win the four open ollama issue audiences (Ryzen/Intel/Snapdragon).
4. **`blazar launch <agent>` (gap #4)** — XS-effort parity with ollama's
   agent-CLI launches, rides our MCP depth.
5. **Close frontier-scan leftovers** E3 best-of-N → C2-δ cross-restart KV →
   A3 cascade (per ROI table; internal perf compounding).
6. **Quality evals lane (gap #7)** — turns receipt-honesty brand from
   performance-only into quality+performance.

---

## 9. Source receipts

- GitHub API (2026-12-03): star/issue/version snapshots for ollama
  (188,967★ / 4,919 / v0.40.20-rc1), llama.cpp (137,102★ / b12948), vLLM
  (98,100★ / v0.34.0), LiteLLM (64,397★), LocalAI (50,667★ / 102 open), Jan
  (46,357★), SGLang (39,340★ / v0.5.23), inference-gateway (212★), Blazar
  (1★ / v0.35.0, released 2026-12-03).
- ollama release notes v0.40.x (MLX default, Inkling 2 Mini, TurboQuant/
  RotorQuant #15051, `ollama launch claude/codex`); top-reacted open issues
  snapshot 2026-12-03.
- vLLM v0.34.0 release notes (extensible KV, block 64, cache-aware admission
  #54625, TRITON_ATTN, FP8-KV drafts); SGLang v0.5.23 notes (1007 PRs/257
  contributors, diffusion family, DeepSeek-V4.1 2.3x H200).
- TGI repo archived state (read-only Mar 2026, last v3.3.7).
- Articles (Nov 2026): linuxandubuntu.com LM-Studio-CLI-vs-Ollama; bigiron.cc
  llmster guide; singularitymoments.com market framing; promptquorum.com
  59-tool comparison + enterprise piece.
- In-repo (this project): README.md, BENCHMARK.md,
  crates/blazar-core/src/engine_kind.rs:17, MEMORY.md wave receipts,
  docs/research/2026-09-26-inference-frontier-scan.md (27 arXiv IDs verified),
  docs/research/2026-10-02-competitor-pain-points-audit.md (file:line
  mitigation evidence for every claim in §5A).
