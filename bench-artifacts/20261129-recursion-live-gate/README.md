# Recursive decomposition - live gate (qwen3.5-9b)

Live validation of the verified decomposition stage (`selection=map_reduce_recursive`)
on real hardware, after its e2e stub suite (4 tests) went green.

- **Blazar**: worktree branch `feat/adaptive-inference-v2`, release build of the
  recursion commit (recurse.rs composition; see git log for the exact hash).
- **Engine**: llama.cpp b12823-cuda (`~/.local/share/blazar/engines/b12823-cuda/llama-b12823/llama-server`),
  CUDA, RTX 4070 Laptop 8188 MiB.
- **Model**: qwen3.5-9b (hybrid-thinking, Q4_K_M GGUF, hardlink import).
- **Instance**: isolated daemon (own XDG config/data dirs, port 11598);
  `model_overrides."qwen3.5-9b".ctx = 2048` forces `input_does_not_fit`, so the
  decompose stage leads. `decompose_mode = "map_reduce"`, `max_extra_calls = 7`
  (8-call ceiling) so the recursion fits after the first pass.
- **Case**: synthetic regional-operations ledger (numbers-dense, `material.txt`),
  computed question (highest revenue growth Q1 -> last quarter, in percent).

## Results

| Run | Thinking | Status | Receipt | Reading |
|---|---|---|---|---|
| 1 | on (model default) | 502 | `stage=decompose selection=map_reduce calls=8 chunk_count=2 grounded=false` | **Recursion fired live**: 2 extracts + reduce + retry (4 calls) + one analysis per half (2 calls each) = 8. Every round starved its 512-token cap on reasoning (`reasoning_no_answer`, honest 502) - the hybrid-thinking model class, not the stage. |
| 2 | off (`chat_template_kwargs.enable_thinking=false`) | 200 | `calls=3 chunk_count=2 grounded=true` | Grounded fast path: the reduce quoted evidence, returned verbatim, zero extra calls. Param fidelity proven: the caller's thinking-off rode into every sub-call. Content `unknown` - thinking-off extract notes were too thin to compute growth (model ceiling). |

## Verdict

The stage's mechanics are live-proven end to end: the call ledger shows the halves
ran inside the budget, the grounded fast path short-circuits, caller parameters
survive into sub-calls, and failures stay honest (502 with contract detail, never
a fabricated 200). Answer quality on this model is bounded by the model itself:
thinking-on starves the 512-token round cap, thinking-off yields thin extracts.
The agent decompose mode additionally surfaced an oversized-input passthrough
(engine 400 `exceed_context_size_error` after 2 tool rounds) on this same
material - tracked as a follow-up in the agent lane.

Reproduce: launch an isolated instance with the config above and POST
`material.txt` + the question from this README to `/v1/chat/completions`
(non-stream, `max_tokens 1024`, `temperature 0.2`), once with and once without
`chat_template_kwargs: {"enable_thinking": false}`.

Raw evidence: `recursion_gate.json`, `recursion_gate_nothink.json`,
`serve-stage-lines.log` (stage-completion log lines), `material.txt`.
