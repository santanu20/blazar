# Deterministic arithmetic check — live gate (2026-11-29)

Proves the `arithmetic` trusted check end-to-end on a real gateway serving a
real model: a computable ask whose first answer is wrong is caught, repaired
with the computed value quoted, and returns the correct number with the check
named in the receipt.

## Environment

- Blazar: worktree build of `feat/adaptive-inference-v2` (deterministic-check
  wave), isolated instance on 127.0.0.1:11598, config `[adaptive]`
  `max_extra_calls = 12`, `deadline_secs = 600` (defaults otherwise — the
  check is on by default, no opt-in).
- Generator: qwen3-0.6b (Q4_0) on llama.cpp b12823-cuda, thinking disabled by
  the caller, temperature 0.9, max_tokens 512. The 9B generator could not be
  loaded for this run: a sibling session's engine held the host RAM the
  loader reserves (507 INSUFFICIENT_MEMORY), so the smallest local model
  carried the gate. The check is model-independent by construction.
- Judge/PRM: not involved — the check is deterministic.

## Results (live-gate-06b.json)

| Case | Truth | First answer | Outcome | Receipt (x-blazar-adaptive-result) |
|---|---|---|---|---|
| 12 + 30 | 42 | "The final number is 12 + 30 = 42." | pass, first attempt | `route_reason=trusted_check checks=contract,arithmetic calls=1 stop=first_pass` |
| 734 * 12 | 8808 | verbose LaTeX ending \boxed{8808} | pass, first attempt | `checks=contract,arithmetic calls=1 stop=first_pass` |
| 847 * 396 | 335412 | wrong at temp 0.9 | **caught, repaired, correct** | `route=direct>repair checks=contract,arithmetic calls=2 stage=repair selection=repair stop=repaired elapsed_ms=321` |

The hard-multiplication row is the complete rescue loop: the 0.6B answered
wrong at temperature 0.9, the deterministic check failed the answer (the
expectation 335412 is computed from the task text), the repair round quoted
"the computed value of 335412 (847*396 = 335412)" in its steering prompt, and
the repaired answer `**335412**` passed. Two model calls, 321 ms.

## Stub-pinned coverage (tests/adaptive.rs)

- `e2e__wrong_arithmetic_answer_is_repaired_with_the_computed_value`: the
  repair request must quote both the wrong number and the computed value.
- 11 unit tests in `adaptive/arithmetic.rs`: arming table (word problems and
  percentages never arm, multi-expression tasks abstain, magnitude cap,
  unicode operators, comma groups), comparison tolerance, unjudgeable
  answers.
- 4 majority() semantics tests in `adaptive/recurse.rs` pin that recursive
  selection is corroboration, never verification.

## Reproduce

Isolated instance recipe (see docs/7.SETUP.md), then POST
`/v1/chat/completions` with `messages: [{"role":"user","content":"Compute
847 * 396. Reply with only the final number."}]`, temperature 0.9,
`chat_template_kwargs.enable_thinking = false`, and read the
`x-blazar-adaptive-result` header.

Raw receipts: live-gate-06b.json (0.6B generator; live-gate.json holds the
9B-blocked 507 refusal as evidence).
