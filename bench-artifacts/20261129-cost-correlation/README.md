# Adaptive incremental-cost receipts + round correlation

**Date:** 2026-11-29 · **Surface:** `x-blazar-adaptive-result` (`stages=`), `x-blazar-adaptive-search` (`prm_calls=`), daemon log (`adaptive_round` lines) · **Engine:** llama.cpp b12823 (CUDA) serving `qwen3-0.6b:q4_0` on the isolated instance 127.0.0.1:11598 · **Judge:** manifest-bound PRM service on 8907 (id `sha256-23df31011936`)

## What this run proves

1. **Per-stage wall time renders on every multi-stage receipt, and the
   spans bill to the stage that spent them.** The first cut of the marks
   landed at the route-push sites - which run *after* a stage's round
   completes - and live validation caught it: the receipt read
   `stages=direct:1190,repair:1` for a repair round that took a real
   model call. The marks now close the prior stage the moment the ladder
   commits a round to the next one (repair/think/parallel/search), and
   the live rerun shows sane accounting:

   ```
   x-blazar-adaptive-result: mode=auto route=direct>repair route_reason=trusted_check
     budget_source=headroom checks=contract,arithmetic calls=2 parallel=0 stage=repair
     selection=repair gain=n/a stop=repaired elapsed_ms=647 stages=direct:583,repair:64
   ```

   A first-pass receipt renders no `stages=` at all - byte-identical to
   before the field existed (also observed live, `calls=1` receipts).

2. **Every internal round is now correlatable in the daemon log.**
   `adaptive_round run=ar-0 engine=qwen3-0.6b:q4_0 status=200 elapsed_ms=525`
   then `elapsed_ms=64` - the two rounds of the repaired run above, one
   line per model call (local and remote transports), with the run id,
   child engine, status and wall time. This is the seam the long-stall
   autopsy lacked: internal adaptive rounds bypass the HTTP request log,
   so nothing tied a child call to the run that issued it.

3. **Client-disconnect recovery is pinned.** e2e
   `e2e__a_midstream_client_disconnect_is_recorded_and_does_not_wedge_the_gateway`
   (raw-socket client drops mid-delivery): the run terminates
   server-side, the pair stats record it, and the next request is served
   unchanged. The raw client runs under `spawn_blocking` - a
   current-thread test runtime cannot serve the request a blocked caller
   waits on.

4. **`prm_calls=` counts the PRM estimate calls** (HTTP judge rounds,
   failed transports included) next to the node statistics in the search
   receipt; pinned by the stub-PRM search e2e. The live 0.6b never drew
   the search (every wrong first attempt repairs in one round, so the
   ladder settles before search) - the field's live firing is covered by
   the e2e, and this receipt records that honestly.

5. **The manifest id is pin-able.** Live boot found the first derived id
   format (`sha256:...`) rejected by the gateway's calibration_id
   charset; the derivation now emits `sha256-<hex>` and the pin
   `[reasoning_prm] calibration_id = "sha256-23df31011936"` was accepted
   by the live gateway.

## Files

- `live-stages-repair.headers` - the auto-mode repaired receipt with `stages=`
- `live-deep-repair.headers` - the deep-mode variant
- `live-adaptive-rounds.log` - the daemon log's `adaptive_round` lines

## Reproduction

Boot the isolated instance (engine registered with `blazar engine local`,
model imported, `[adaptive] max_extra_calls=12 deadline_secs=600`,
`[reasoning_prm]` pinned to the manifest-bound service), then:

```
curl -s http://127.0.0.1:11598/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b:q4_0","temperature":1.4,
        "chat_template_kwargs":{"enable_thinking":false},
        "messages":[{"role":"user","content":"Compute 7749 * 83. Reply with just the number."}]}' \
  -D - -o /dev/null     # x-blazar-adaptive-result carries stages= once repaired
grep adaptive_round <daemon.log>
```

Environment: worktree `feat/adaptive-inference-v2` @ `da11987e` plus the
stage-clock amendment (uncommitted at run time), release build 0.34.3.
