# E1 tool-args validation — live receipts (2026-11-30)

Commit: a449c120 "Validate tool-call arguments before the client can act on them"
Binary: blazar 0.34.3 (a449c120), engine llama.cpp b12823-cuda, model qwen3.5:9b:q4_k_m (Q4_K_M, hardlinked from the main store).
Instance: XDG-isolated daemon on 127.0.0.1:8907, [adaptive] mode = "auto", [model_overrides] pin = true.
Harness: `BLAZAR_BASE=http://127.0.0.1:8907 python3 scripts/toolcall_eval.py qwen3.5:9b:q4_k_m` (13 checks, T1-T12 + L1).

## Results
- Battery: **12/13 PASS** (battery/ subdir: results.json, report.md). T1-T6, T8-T12 + L1 pass.
- **T9 nested-schema args PASS** (E1's check lane): args {origin:{city:Tokyo,country:Japan}, passengers:3, class:economy} — valid on the first round.
- **T10 malformed-args history PASS**: the reactive repair lane stamped repaired=1 dropped=0.
- T7 strict json_schema FAIL (502): pre-existing model-class limit — no tools in that request, E1 never arms; the schema trusted-check ladder ran honestly (violation -> think re-ask -> 3 repair rounds -> still violating -> honest 502 at budget 256). Not an E1 regression; rounds logged in the daemon log.
- L1 latency: with_tools 580ms vs no_tools 434ms (+147ms = prompt-token cost of carrying 3 tool schemas; same transport path).

## Perf floor (the constraint: no severe perf loss)
valid-call-receipt.headers: `mode=auto route=direct route_reason=trusted_check,tool_bearing_limited budget_source=headroom admission=amber:ttft checks=contract,toolargs,steps calls=1 parallel=0 stage=direct selection=first_attempt stop=tool_handoff elapsed_ms=3900` —
**a valid tool call costs ONE round (calls=1) + one CPU-only microsecond schema check (toolargs)**; the repair round exists only for malformed emissions (e2e-pinned deterministically; the 9B emits clean args on these fixtures, so no live repair fired — coverage note, not a gap).

## Reproduce
Same boot recipe as 20261130-9b-golden-chat-adaptive (XDG dirs, config port=8907 + mode=auto + pin, import hardlink, engine local b12823, setsid serve), then the harness command above.
