# 2026-11-30 — golden chat quality batteries through blazar (9B)

## Question

Run the reference chat-quality harness scripts against blazar serving
qwen3.5:9b:q4_k_m — validate answer/conversation quality end-to-end through
the gateway (the quality leg of the benchmarking contract, distinct from the
tool-selection batteries already banked).

## Setup

blazar 0.34.3 (46d7ee15), llama.cpp b12859, isolated instance port 8907,
`[adaptive] mode = "off"` (pure model+gateway quality, no lanes), child
pinned ctx 32768 after the stress chain below. reference harness entry:
`GEOKIT_LLM_HOST=http://127.0.0.1:8907 GEOKIT_LLM_MODEL=qwen3.5:9b:q4_k_m
uv run python -u scripts/chat/<script>`.

## Results

| battery | result |
|---|---|
| `chat_quality_harness.py` (12 paths: T1 multi-turn memory + followup live, T2 geochem/norms parity 32/32, T3 ctx budget, T4 condensation, T5 tool-loop recovery) | **12/12 PASS** |
| `live_chat_simulation.py` (7 gap-scored scenarios × real ChatWorker: geochem_workflow, condensation_chain, token_budget_stress, domain_switch, semantic_validation, baseline_no_tools, condensation_stress) | **7/7 PASS at `--ctx 32768`** |

## condensation_stress default-ctx failure chain (root-caused, blazar correct)

At the harness default `--ctx 16384` the scenario FAILS — recovered evidence
via a logging proxy (prompt-too-long-chain.json):

1. The 7-step multi-tool scenario grows to ~19k tokens; blazar refuses with
   **`PROMPT_TOO_LONG` 400, token-exact** ("prompt 18890 tokens (exact)
   exceeds the 16384-token context … context shift is off, so the engine
   would reject it (nothing is truncated silently). Shorten the prompt,
   raise ctx (config/[model_overrides] ctx or X-Blazar-Num-Ctx), or set
   prompt_preflight = false"). Fast (15-24 ms), honest, three actionable
   remedies — the refusal is by design and the error content is the product.
2. the harness recovery path (`_tool_loop.py` `_trim_tool_history
   keep_rounds=6`) trims 18890 → 17682 — still over; second refusal.
3. the harness then surfaces only `Worker error: cannot access local variable
   'exc' where it is not associated with a value` — **harness bug**
   (the harness gui/docks/chat_tools/_tool_loop.py:2316-2322): the inner
   `except Exception as exc:` rebinds `exc` and Python deletes the name at
   the inner block's exit, so the fall-through `getattr(exc, …)` raises
   UnboundLocalError and masks the real error. Not fixed here (the harness is
   another work stream; blazar-side behavior fully correct).
4. With `--ctx 32768` the scenario passes end-to-end: the failure was the
   undersized client-side ctx default, not model or gateway quality.

## Operational note

The `[model_overrides.<model>] ctx = 32768` override takes effect on a clean
child spawn ("profile: slots demand-first -np 1 (ctx 32768)"); a restart
racing a dying engine child (VRAM still held) or a warm-child adoption keeps
the previous 16384 shape — re-serve after the card drains to apply it.

## Reproduce

```
blazar import Qwen3.5-9B-Q4_K_M.gguf --name qwen3.5:9b:q4_k_m --quant Q4_K_M
blazar engine local ~/.local/share/blazar/engines/b12859-cuda/llama-b12859/llama-server
# config: [model_overrides."qwen3.5:9b:q4_k_m"] pin = true, ctx = 32768
blazar serve
cd ~/Projects/reference-chat-harness
GEOKIT_LLM_HOST=http://127.0.0.1:8907 GEOKIT_LLM_MODEL=qwen3.5:9b:q4_k_m \
  uv run python -u scripts/chat/chat_quality_harness.py
GEOKIT_LLM_HOST=http://127.0.0.1:8907 GEOKIT_LLM_MODEL=qwen3.5:9b:q4_k_m \
  uv run python -u scripts/chat/live_chat_simulation.py --ctx 32768
```
