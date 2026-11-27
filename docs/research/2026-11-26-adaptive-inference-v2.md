# Adaptive inference v2 — a trusted-check router for every chat request

Date: 2026-11-26
Status: implemented on `feat/adaptive-inference-v2` (design record for the
rework of the original budgeted-PUCT draft)

## What changed and why

The original draft put a prompt-derived arithmetic/table oracle and an
uncalibrated tree search between the user and the model. Proofs at the time
showed both could rewrite a correct answer into a wrong one: asked "What is
60 * 60 seconds in minutes?", the oracle injected 3600 as ground truth and the
repair loop returned it with `judge=math_exact`. The rework keeps the goal —
spend more of the machine on hard requests — and replaces the trust model.

Three principles drive the v2 design:

1. **No untrusted signal may replace an answer.** The first attempt is the
   baseline. A candidate replaces it only when it passes a trusted check (the
   caller's requested JSON Schema, or a configured verifier endpoint) or wins
   a strict majority among independent samples. Prompt text is never parsed as
   ground truth. Self-correction without external feedback is not relied on:
   intrinsic self-correction degrades reasoning accuracy (arXiv 2310.01798,
   2406.01297, 2412.15296), while models correct well when the feedback
   carries the error location (arXiv 2311.08516) — so repair prompts quote the
   schema violation detail, never a guess at the right answer.
2. **Escalate only on evidence, under a budget.** One targeted repair, then
   headroom-gated parallel resampling, then a think re-ask, then
   decomposition for prompts that do not fit the context window. Every model
   call counts against `[adaptive]` ceilings, every await sits under a
   deadline, and the receipt reports what ran, what it cost and why
   (`route`, `route_reason`, `budget_source`, `stop`).
3. **Reuse over repetition.** One controller and one transport abstraction
   serve the OpenAI, Anthropic and Ollama lanes, local engines and
   OpenAI-compatible remotes; the concurrent burst is shared with Best-of-N;
   budgets read live headroom (`slot_headroom`, queue depth, TTFT EWMA, host
   pressure) the way Best-of-N already did.

## Stage-by-stage evidence

- **Self-consistency / parallel resampling (deep, or after a failed repair):**
  majority voting over sampled reasoning is a robust, training-free quality
  lever (arXiv 2203.11171), but plain sampling plateaus without a verifier
  (arXiv 2407.21787) — which is exactly why v2 labels a consensus answer
  `consensus`, never `verified`, and why the first sample stays the baseline
  unless a trusted check passes. One exception: an objective non-answer (the
  contract check failed — empty, cut off by the token limit, or reasoning that
  never reached an answer) is not a baseline worth protecting, so one bounded
  repair round runs even without a trusted check. Worst case the retry is
  empty too and the outcome matches the legacy path; best case the request
  gets its answer back. A rambling thinking model burned whole token budgets
  this way in the first live campaign — every gate failure was an empty
  `auto` answer that a single repair round would have settled. Two campaign
  findings hardened this rule:
  - *Streaming requests need the same recovery.* A streaming first attempt
    that would take the direct-only path streamed its ramble to the caller
    and never entered the controller at all. The streaming tail now streams
    untouched until the terminal frame, holds it, judges the assembled
     answer with the same objective contract check, and repairs a failed
     tail in place (the repaired answer follows the forwarded chunks, the
     `finish_reason` is corrected, and the receipt for a recovered tail
     rides as an SSE comment after `data: [DONE]` because the response
     headers were already committed; a passing tail is released
     byte-identical to the legacy stream, no comment). TTFT is unchanged —
     the caller sees the first chunk as fast as the legacy path delivered
     it.
   - *A vote is a rescue, not a referee.* The no-check consensus vote fired
     unconditionally in `deep` and could replace a contract-passing first
     answer with a wrong plurality — majority voting amplifies a model's
     systematic error, not just its noise (arXiv 2310.01798 shows the
     self-correction analog: feedback from the same model reinforces its
     own bias). The vote now fires only while the answer is failing; a
     passing first answer is final at one call.
    - *A non-answer retry re-asks with the reasoning mode off.* When the
      failure is an objective non-answer, the repair round switches the
      model's thinking off: the ramble that ate the first budget must not eat
      the second too. The switch is a chat-template variable, and templates
      name it differently (`enable_thinking` for Qwen 3, `thinking` elsewhere),
      so the gateway states the variables the model's own template reads,
      resolved from the model file under the existing template-verdict cache.
      A caller who already stated a toggle is never overridden, a template
      with no switch gets a plain re-ask, and a remote retry is a plain
      re-ask (`chat_template_kwargs` is not an OpenAI field).
    - *Only a stream that never answered is repaired.* Tokens the caller has
      already received are rendered on their side; a stream that showed part
      of an answer and then hit the cap is released byte-identical, unrepaired.
- **Budget discipline:** sample count can be cut with early stopping at equal
  accuracy (arXiv 2401.10480); vote accuracy is not monotonic in the number of
  calls (arXiv 2403.02419); compute-optimal strategy choice depends on request
  difficulty (arXiv 2408.03314) and per-prompt allocation can halve compute at
  no quality loss (arXiv 2410.04707). v2 encodes this as headroom-gated burst
  sizes plus a learned per-(model, family) gain gate that skips extra compute
  where the measured rescue rate is near zero — Repair for a trusted check is
  never skipped.
- **Think re-ask (thinking-capable local models):** a second attempt with
  `chat_template_kwargs.enable_thinking = true` and a raised token cap, used
  after a contract failure (empty or truncated answer). This is request-level
  test-time compute on models that were built for it, instead of simulating
  deliberation with an uncalibrated search.
- **Decomposition (RLM-style, bounded):** prompts that overflow the context
  window are chunked and answered map-reduce style, or via a bounded
  orchestrator loop over four deterministic gateway tools
  (`blazar__context_probe/search/read/llm_query`). Recursive decomposition of
  oversized inputs is a published pattern (arXiv 2512.24601) with a caution:
  depth 1 helps complex inputs while deeper recursion and simple retrieval
  tasks degrade quality and inflate latency in reproductions (arXiv
  2603.02615) — hence depth 1, an 8-round cap, one reserved final call, and
  no arbitrary code execution ever.
- **Experimental search (PUCT over partial reasoning states):** kept, fixed
  and gated off by default. Visit accounting was double-counting values (the
  quality signal saturated), the branch limit saturated at large token
  budgets, ties were inconsistent, and the stop reason was stale. Prompted
  value models fail where the LLM lacks the knowledge to self-evaluate (arXiv
  2309.17179) and PRMs are frequently poorly calibrated (arXiv 2605.06785) —
  so search now runs only with a calibrated PRM pin or a trusted verifier, and
  aborts to the ladder when no calibrated signal ever arrives.
- **Confidence signals (not yet trusted decision-makers):** self-certainty
  (arXiv 2502.18581), verbalized confidence (arXiv 2305.14975) and
  latency-aware scaling (arXiv 2505.19634) are documented as future
  tie-breakers; load-adaptive best-of-N exists in simulation only (arXiv
  2611.07453), so v2's headroom-driven burst sizing is measured locally, not
  assumed.

## Non-goals held over from the draft

No learned difficulty predictor, no latent recurrence, no sandboxed code
execution, and no claim that estimated search-state tokens equal provider
usage. Latent-recurrence engines remain a separate runtime/model project.

## Verification posture

The branch runs the full workspace suite (fmt clean, clippy `-D warnings`
clean, 3,292 tests at the time of writing, including 5 staged end-to-end
scenarios and a live three-battery validation on a local hybrid-thinking
model: first-attempt identity, a think ladder that repaired a truncated JSON
answer to `{"speed_kmh": 80}`, and an 80k-character prompt that was decomposed
and answered instead of refused). The harness
(`scripts/bench_adaptive.py`) enforces the quality gate: `auto` must not
score below `off` on checker tasks. See `docs/benchmarks.md` for the current
campaign contract and receipts.
