# E2 selection-consensus measurement — BLOCKED by co-tenant hardware pressure

Verdict: measure-first gate NOT decidable on this box today. The E2/E3 build
decision (first-call selection consensus / PRM-ranked candidates) stays gated
on the experiment below, which could not run against the 9B:

- run2 (e2-run2.log, replaced): all samples HTTP 400 MODEL_UNSUPPORTED_ENGINE —
  pinned num_ctx 32768 cold spawn refused while system-ollama engines held
  ~7 GiB of the 8 GiB GPU.
- run3 (this receipt): all samples HTTP 507 INSUFFICIENT_MEMORY —
  MemAvailable 3067 MiB < the ~5.4 GiB the 9B needs to load; the system-ollama
  engines (another actor's session) vacated and returned within minutes twice.

Revisit when: the box holds >= 6 GiB free host RAM and >= 7.5 GiB free VRAM
for ~15 minutes. Then: `cd ~/Projects/reference-chat-harness && uv run python -u
bench-artifacts/20261130-tool-args-e1/e2-blocked/e2_sampler.py` (reads the
banked tools-split rows.json for greedy comparison; 6 golden tests x 5 samples
at temp 0.7; the sampler records non-200 bodies instead of failing silently).

Decision rule (agreed before the block): majority-vote materially beating the
greedy single-shot on the wrong-selection class (B1/B4/TE8) -> build E2 as an
opt-in, budget-gated stage; model confidently wrong or text-preferring at
temp 0.7 -> NO-BUILD verdict.
