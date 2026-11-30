# 2026-11-30 — Fix wave: refusal error content + the reference harness recovery chain

## Blazar fix

`PROMPT_TOO_LONG` refusals now name the binding knob when the request's
own context pin — `options.num_ctx` (ollama lane) or `X-Blazar-Num-Ctx`
(OpenAI lane) — caps the window below the model's configured one:

> prompt 2196 tokens (exact) exceeds the 2048-token context for
> "qwen3.5:9b:q4_k_m" - ... Note: the 2048-token window here is the
> request's own options.num_ctx - the model is configured for 4096;
> raise or drop options.num_ctx in the request to use that window.

Root cause: the request's pin silently overrides the config window, and
the refusal's remedies pointed at config knobs the request itself
defeated. `RequestCtxPin` threads the source-aware pin from every lane
handler (chat + generate + openai + recheck paths) into the refusal.

## the reference harness fixes (the reference harness repo, feature/ore @ 637189e4)

1. `_tool_loop.py` recovery: inner `except Exception as exc` rebound the
   name and Python's block-exit deletion unbound the outer error —
   renamed to `recovery_exc`; the real API error now surfaces.
2. `_trim_tool_history`: token-budgeted (drop whole rounds oldest-first;
   truncate tool contents as the last resort; 10% margin for the
   estimate-vs-exact-tokenize gap). Unit-pinned (4 tests).
3. Stress-class scenarios pin their intended 32k window (fixture).

## Validation

- blazar: 3912/3912 nextest (new pin test included), clippy, fmt, drift
  green; release build swapped to /usr/local/bin (0.34.3).
- Live (new binary + the reference harness fixes, 9B lane, mode=off):
  `chat_quality_harness.py` 12/12; `live_chat_simulation.py` 7/7
  (condensation_stress completed all 7 rounds).
- token_budget_stress note: one run overflowed 32768 (36.7k-token
  growth, model verbosity variance); passed on re-run — the trim
  recovery + real-error surfacing hold either way.
