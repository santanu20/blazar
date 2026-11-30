# E2 selection-consensus measurement — VERDICT: NO-BUILD

Date: 2026-11-30. Model qwen3.5:9b:q4_k_m (engine b12823, blazar 0.34.3 @ a449c120),
isolated instance port 8907, mode=auto, pinned num_ctx 32768, tools fixtures from the
the reference harness chat harness (TOOLS + TOOL_EFF with golden expect_tool, 6 tests), 5 samples each
at temp 0.7 (no seed, num_predict 768), ollama /api/chat lane.

## The numbers

| strategy | hit |
|---|---|
| greedy (temp 0, banked tools-split rows) | 3/6 |
| any-sample oracle (best of 5, unjudgeable online) | 4/6 |
| majority-vote (plurality of 5) | 2/6 |

## Verdict

Majority-vote is WORSE than a single greedy call. The wrong-tool class (read_data where
compute_geochem wanted) is a systematic model preference, not sampling noise: at temp 0.7
the plurality amplifies the same wrong pick (B1: 3x read_data vs 2x compute_geochem).
The oracle ceiling (4/6) exceeds greedy by one fixture — a judge that could pick the right
sample online does not exist (that is the problem), and a PRM scores answers, not tool
selection. E2 (opt-in selection consensus) and E3 (PRM-ranked candidate calls) are
NO-BUILD on this evidence; revisit with a model whose failures are noise-shaped, not
preference-shaped.

## B5 anomaly (diagnosed, by-design)

B5 samples returned 200/502 via `selection=map_reduce`: the fixture (17k production
prompt + transcript + tool schemas) trips the overflow gate, and a prompt that overflows
the context window is decomposed instead of refused — decompose draws before the
escalation ladder the tool-bearing limit governs, and a decomposed request answers in
text (tool_rounds=0). One sample completed (ms=42277), one died at the deadline honestly
(ms=120891). Not an E1 arming defect; recorded as the documented overflow escape.

## Reproduce

`cd ~/Projects/reference-chat-harness && uv run python -u bench-artifacts/20261130-tool-args-e1/e2-blocked/e2_sampler.py`
(sampler writes e2_samples.json to /tmp/tools-control/; box needs ~6 GiB free
RAM + the 9B resident at pinned ctx).
