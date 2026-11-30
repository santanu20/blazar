# 20261130-tools-split — is the reference harness TOOLS regression a gateway defect?

## Question

The 9B the reference harness chat-harness A/B (`20261130-9b-golden-chat-adaptive`) scored TOOLS 0.542
on both the adaptive-off and adaptive-auto lanes, against 0.92 in the Aug-31
ollama-era baseline. Failing rows show well-formed tool calls (valid names, clean
JSON args) with wrong *selections* — the model calls `read_data` where the golden
answer wants `compute_geochem`. This run splits engine/model quality from gateway
translation.

## Method

Replay the identical TOOLS + TOOL_EFF fixtures (21 tests, `model_bench_fixtures.json`
v4, production system prompt, both tool sets, temp 0 / seed 42 / presence 0 /
repeat 1.0 / num_ctx 32768) through BOTH gateway chat surfaces of one isolated
blazar instance (port 8907, adaptive off, model `qwen3.5:9b:q4_k_m`, engine build
b12823):

- ollama-compat `/api/chat` — the tool shape the reference harness harness uses (translated)
- OpenAI `/v1/chat/completions` — the engine-native tool shape (no translation)

If the ollama-compat translation mangled tools on the way in, the two lanes would
diverge. Driver: `/tmp/tools-control/driver.py` (scratch; replayed both
lanes per test, single-turn, non-stream, `num_predict`/`max_tokens` 8192 think /
768 plain — same cap both lanes, a deviation from the harness's uncapped shape
that cannot favor either lane).

## Result (run3-clean)

| lane | tool-name match (turn 1) | errors |
|---|---|---|
| ollama-compat `/api/chat` | 3/21 | 0 |
| OpenAI `/v1/chat/completions` | 3/21 | 0 |

**Agreement: 20/21 tests take the identical tool-call decision on both surfaces**
(same names, same order, well-formed args). One divergence: TE9_no_code_injection
(ollama lane calls `read_data`, OpenAI lane answers in text) — a borderline
content decision at temp 0 across two request encodings, not a translation
corruption. Both lanes agree on every pass/fail verdict.

run2-contaminated.log records the first attempt: early rows hit HTTP 400
(pinned num_ctx 32768 spawn refused while a co-tenant held GPU) and one HTTP 500
(engine compute-buffer alloc failure); the 9B child spawned once contention
cleared and later rows served. Kept as evidence of the cold-start co-tenancy
behavior, excluded from the verdict.

## Verdict

**The gateway translation is faithful. The TOOLS 0.542 vs Aug-31 0.92 delta is
model/engine-era selection quality** (engine build b12823 vs ollama-era, and/or
model revision) — the same wrong-selection signature as the reference harness's Sep-13 degraded
run. Not a blazar defect; no blazar fix indicated. A dedicated engine-era sweep
(different builds/quantizations of the same model against the same fixtures)
belongs to the engine lane, not the gateway.

## Reproducibility receipt

- Date: 2026-11-30; blazar commit e0cc8876 (binary 0.34.3); engine b12823-cuda
- Model: `qwen3.5:9b:q4_k_m` (Q4_K_M, hardlinked into the isolated instance)
- Instance: XDG `/tmp/pr17bench{,-data}`, port 8907, adaptive off,
  `model_overrides."qwen3.5:9b:q4_k_m".pin = true`
- Driver: `cd ~/Projects/reference-chat-harness && uv run python -u /tmp/tools-control/driver.py`
- Hardware: 13 GiB host RAM, RTX 8188 MiB GPU, sibling daemons on 11435/11597 idle
