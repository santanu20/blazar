# Live proof: the search stage scores candidates through the PRM

**Date:** 2026-11-29 · **Surface:** `/v1/chat/completions` deep mode, `[adaptive] reasoning_search = "on"`, manifest-bound PRM (`sha256-23df31011936`), task-specific answer verifier · **Model:** qwen3-0.6b:q4_0 (isolated instance, port 8907) · **Judge:** the sibling daemon's public API, thinking on

## What this run closes

The `prm_calls` receipt field was e2e-proven only (the 0.6b repairs
arithmetic in one round, so the ladder never drew the tree search under a
plain live workload). This run draws the search stage **live** and proves
the whole chain: gateway ladder → tree search → manifest-bound PRM service
→ thinking judge → calibrated score back into the search receipt.

## The vehicle

A word-problem multiplication the 0.6b cannot do (583471 x 2916 = 1701401436)
behind a strict task verifier (`blazar-answer-verifier-v1`) whose feedback
never leaks the product, so every repair keeps failing and the deep ladder
walks `direct > repair > parallel > search`. Thinking off + 2048 completion
tokens keeps rounds sub-second once the engine is warm (default-on thinking
otherwise burns the whole 16k completion budget and every round reads
`reasoning_no_answer`).

## Receipts

| Run | Search receipt | Service side |
|---|---|---|
| response2.headers | `route=direct>repair>parallel>search checks=contract,verifier calls=4 stages=direct:1264,repair:364,parallel:1353,search:5891`, search: `prm_calls=3 prm_evaluated_nodes=0 prm_calibrated_nodes=0 stop=search_aborted` | 3 judge calls exceeded the gateway's 5s per-evaluation cap; the pre-fix service logged one traceback per timed-out caller (prm-service-before-fix.log) |
| response3.headers | `route=direct>repair>parallel>search stages=direct:576,repair:273,parallel:521,search:3359`, search: `prm_calls=1 prm_evaluated_nodes=1 prm_calibrated_nodes=1 stop=no_expandable_state` | the call returned calibrated within the cap (prm-service-after-fix.log: clean, no tracebacks) |

`prm_calls` counts evaluation attempts; `prm_calibrated_nodes` counts
replies that carried the manifest id within `reasoning_prm.timeout_ms`
(hard-capped at 5000 ms). A thinking 0.6b judge sometimes recomputes in
under 5s and sometimes does not - both behaviors are visible above, and
both are honest: a timed-out score abstains, it never invents a value.

## Fix that fell out of the run

`scripts/prm_service.py` logged a raw `BrokenPipeError` traceback whenever
the gateway's bounded timeout closed the connection before the judge
replied. The reply write now catches the hangup and logs one
`client_gone` line; the self-test gained a deterministic
caller-vanishes-mid-score case (26 expectations, all green). The
before/after service logs are banked side by side.

## Environment

Isolated instance (XDG override, port 8907), engine llama.cpp b12823 CUDA,
config snapshot in `config.toml` (max_extra_calls 12, deadline 300s,
reasoning_search on, PRM + verifier loopback). The PRM service booted
manifest-bound from the banked 20261129-prm-manifest manifest; the judge
load rode the shared sibling daemon's public endpoint (client-only).
Also visible in daemon-rounds.log: the host-memory guard refused a second
0.6b resident for the parallel burst and fell back to drain-reshape -
the hardware-adaptive admission working as designed on a loaded box.
