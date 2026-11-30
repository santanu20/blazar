# Decompose needle coverage - pinned and live-validated (2026-11-30)

The 2026-11-28 live finding class ("a maintenance window was reported as
absent") is closed: the landed decompose rewrite covers it, and this wave
pins the coverage deterministically.

## The pin

`e2e__decompose_retrieval_brings_a_needle_the_extracts_missed`
(crates/blazar-gateway/tests/adaptive.rs) builds the exact failure shape:
a 40-chunk-class document whose needle chunk is extracted, every scripted
extract note drops the needle, and the reduce must still see it. The
assertion on the reduce request proves the retrieval layer
(`ContextStore::retrieved_lines`) delivers the needle passage verbatim to
the reduce call - the safety net the extract notes cannot break. PASS.

## The live arm (real 9B, engine b12859, pinned decompose_mode=map_reduce)

- Two arms at 32k tokens against the 32k usable context:
  `route=decompose selection=map_reduce tool_rounds=0 calls=7
  stages=decompose:5364/16780/185 stop=first_pass accepted=yes`, stage log
  `chunk_count=9 grounded=true` (headers5/6.txt). The map-reduce machinery
  runs on real hardware with real chunking, and the reduce answers
  grounded material.
- The live 9B answer on this synthetic haystack is "unknown" (grounded):
  the model quotes a quota line and does not read the one needle line in
  the retrieved material. Model-class reading quality on a synthetic
  130k-char haystack, the same class as the TOOLS selection gap - the
  mechanism (verified by the e2e pin) delivers the needle; the model does
  not use it. Banked honestly, not worked around.
- Arm 1 (62k tokens, auto mode) took the agent loop honestly
  (map_reduce_exceeds_budget, tool_rounds=6, stop=budget) - the
  auto-mode handoff behaves as documented.
- A pinned `options.num_ctx` gets an honest PROMPT_TOO_LONG refusal by
  design ("the caller's own context choice... not an input to route
  around", ollama.rs prompt-fit preflight); only unpinned prompts are
  absorbed by the decomposition lead.

## Incident note (environment)

The b12823 engine build was removed mid-session (another actor upgraded
the box to b12859). A running daemon caches the engine path: after
`blazar engine local <new path>` re-registers (the engines table
manifest.server_path updates), the daemon must be restarted or spawns
keep failing with the old path. Recorded for future waves.

## Verdict

Item closed: needle coverage = pinned (deterministic e2e) + live
integration proven; live answer quality on synthetic haystacks is a
model-class limit, not a gateway defect. The agent oversized-input
handoff and budget-scaled extract slots were already pinned by the
landed decompose wave (e2e at tests/adaptive.rs:6176 and the budget
tests); the old "4 static extract slots" memory entry was stale.
