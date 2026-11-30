# Tool-call accuracy deep research — 2026-11-30

Mandate: "plan and research deep and improve tool call accuracy and live
validate. check again validate ad raise issue if absolutely necessary."

## Verdict

Every gateway-side lever for tool-call accuracy is now **measured, shipped,
or closed by engine architecture**. The remaining accuracy gap
(TOOLS 0.542 vs the Aug-31 0.92 era) is model-class; no blazar defect
exists in the tool-call path.

| research arm | result |
|---|---|
| SOTA survey (vLLM tool calling docs, llama.cpp server docs) | vLLM's own boundary: constrained decoding guarantees "a validly-parsable function call - not a high-quality one" — validity, not selection. vLLM implements decode-time structural-tag grammars server-side; llama.cpp has only generic grammar flags. |
| Decode-time strict floor (vLLM-style) on llamacpp | **Architecturally closed**: llama-server b12859 returns 400 "Cannot use response_format or json_schema with tools." (probe B); no CLI tool-call grammar exists either (`llama-server --help`: only generic --grammar/--json-schema; `--tools` = built-in agent tools, unrelated). Blazar E1's post-hoc validation + one bounded repair is the SOTA-equivalent guarantee for this engine class, at µs cost, engine-independent. |
| Gateway transparency (direct-engine arm) | **6/6 identical tool-call selections** — the same golden the reference harness fixtures replayed DIRECT to llama-server :33399 vs through blazar (mode=off) produce the same calls on every fixture (B1/B4/TE8 call read_data on BOTH arms; B5/B6/B7 call compute_geochem on both). No parsing, channel, or rendering loss. The wrong-selection class reproduces identically on the raw engine. |
| MULTITURN 0.700 forensics | MT1 = tool-loop exhaustion (4 tool rounds, zero final content, `len=0c tools=4`); MT5 = partial chain. MT2/MT3/MT4 pass with real interpretations → the tool-call + tool-result plumbing works end-to-end. Model-class. |
| Selection consensus / PRM (E2/E3, prior wave) | Measured negative-ROI: majority-vote 2/6 < greedy 3/6; oracle ceiling 4/6. |
| Speculation-crash re-validation | The b12823 "speculative batch index N is not inside the calls" engine 500s do NOT reproduce on b12859: direct 8-request concurrent burst = 8/8 HTTP 200; through-blazar 24-request burst = 19×200 + 5×503 (blazar's own honest `all_slots_busy` admission backpressure on a single-slot child). Zero signature occurrences in bodies or the daemon log. **Fixed upstream; no issue filing necessary.** |

## How to improve tool-call accuracy (the evidence-backed answer)

1. **Model revision** is the ceiling: era drift moved the same weights
   0.92 → 0.54 across engine generations (the three-arm sweep). A newer
   model revision or a tool-fine-tuned variant is the real lever.
2. **Prompt/tool-schema rendering** flips borderline fixtures (B1/B4/B5
   are ~50/50 asks) — the client's tools array phrasing matters.
3. **E1 (shipped, a449c120)** floors malformed arguments: schema-checked
   before the client can act, one bounded repair quoting the violation.
4. **tool_choice pinning** (shipped) steers selection when the caller
   knows the tool.
5. Decode-time constraint is closed on llamacpp (engine API refusal);
   vLLM-class servers implement it server-side — for those lanes the
   request already carries what the server needs.

## Reproduce

- Instance: XDG-isolated blazar (port 8907, mode=off, 9B
  qwen3.5:9b:q4_k_m pinned 32768), engine b12859-cuda child with
  `--jinja` + ngram speculation.
- Probe A/B: `curl` to the engine child /v1/chat/completions with a
  tools array, with and without `response_format` json_schema
  (probe receipts: `direct-burst-0.json` shows the clean shape; probe B
  returns the 400 refusal).
- Direct arm: `direct_arm.py` output in `direct-arm.log` /
  `direct-arm.json` (6 golden the reference harness TOOLS/TOOL_EFF fixtures, both arms,
  same sampler: temp 0, max_tokens 768, thinking off, tool_choice auto).
- Crash re-validation: `crash-revalidation.json` (burst statuses + the
  zero-signature search).

Commits under test: 253f9707 tree (E1 a449c120 + tags fix 1035342c).
Blazar 0.34.3, engine build b12859, model Qwen3.5-9B-Q4_K_M.gguf.
