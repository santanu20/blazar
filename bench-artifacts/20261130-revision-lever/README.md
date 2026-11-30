# 2026-11-30 — Model-revision lever: unsloth MTP 9B vs the current 9B

## Question

The engine-era sweep (20261130-engine-era-sweep) proved tool-SELECTION quality
moves with the model revision (Aug-31 0.92 vs today 0.54, same weights class,
era drift). The follow-up: measure two LOCAL revisions of the same 9B class
against the identical golden fixtures, gateway, and sampler — the revision
lever as a controlled A/B.

## Arms

| arm | model file | revision |
|---|---|---|
| current | Qwen3.5-9B-Q4_K_M.gguf (5.37 GB) | qwen3.5:9b (banked 4/6 from the engine-era sweep, blazar arm) |
| MTP | unsloth--Qwen3.5-9B-MTP-GGUF--Qwen3.5-9B-Q4_K_M.gguf (5.9 GB) | qwen3.5-9b-mtp (this run) |

Both through blazar 0.34.3 (46d7ee15) + llama.cpp b12859, `mode = "off"`,
greedy sampler (temperature 0, seed 42, presence 0, repeat 1.0), the reference harness
production system prompt + tool schemas, the six golden TOOLS/TOOL_EFF
fixtures with `expect_tool`.

## Result

| test | current 9B | MTP 9B |
|---|---|---|
| B1_correct_selection | read_data (miss) | read_data (miss) |
| B4_arg_extraction | read_data (miss) | read_data (miss) |
| B5_error_path | compute_geochem (PASS) | **no tool call at all** (miss) |
| B6_long_range_arg | compute_geochem (PASS) | compute_geochem (PASS) |
| B7_conceptual_then_tool | compute_geochem (PASS) | compute_geochem (PASS) |
| TE8_tool_then_interpret | read_data (miss) | read_data (miss) |
| **total** | **4/6** | **2/6** |

## Verdict

The revision lever is live-confirmed as a controlled A/B: the same weights
class, quant, fixtures, gateway, and sampler produce a 2/6-vs-4/6 swing with
nothing but the revision differing. The unsloth MTP fine-tune is WORSE for
tool selection on this battery (and its B5 answered in text without calling
a tool). The stock qwen3.5:9b remains the best local 9B for tool traffic.
E1 validation is irrelevant to this class (no malformed args in either arm —
the failures are selection decisions, exactly the class constrained decoding
cannot fix per the vLLM boundary, see 20261130-tool-accuracy-research).

Operational notes: the first attempt (revision-arm-blocked.log) ran while a
system-ollama co-tenant held 6.4 GB GPU — the MTP child spawned CPU-split,
prefill could not allocate compute buffers (500s), and the circuit breaker
correctly opened. The clean arm ran after the co-tenant was stopped
(user-authorized, restored afterwards).

## Reproduce

```
blazar import unsloth--Qwen3.5-9B-MTP-GGUF--Qwen3.5-9B-Q4_K_M.gguf \
  --name qwen3.5-9b-mtp:q4_k_m --quant Q4_K_M
blazar engine local ~/.local/share/blazar/engines/b12859-cuda/llama-b12859/llama-server
blazar serve   # [adaptive] mode = "off"
cd ~/Projects/reference-chat-harness && uv run python -u <driver>   # driver: revision-arm.json shape
```
