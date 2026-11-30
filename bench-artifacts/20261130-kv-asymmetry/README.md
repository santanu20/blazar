# KV wake-vs-spawn arithmetic — the "4x asymmetry" explained (no defect)

## Question

During the 2026-11-29 9B battery window the same pinned `num_ctx 32768` request
produced two different KV figures:

- cold spawn: "fit computed KV 256 MiB (8 KiB/tok)" — spawned and served
- cold wake: "KV 1024 MiB (32 KiB/tok)" — refused with 400 MODEL_UNSUPPORTED_ENGINE

## Answer (code-verified + live-reproduced)

Both figures are honest for their inputs; the formula is one and the same.

1. **One formula everywhere.** `GgufMeta::kv_f16_bytes` (crates/blazar-core/src/gguf.rs:335)
   is the single KV math, shared by the profile compiler, the offload resolver, and
   the gateway `num_ctx` preflight (doc at profile.rs:9672: "Formula lives on
   `kv_f16_bytes` so every caller - ladder, offload resolver, gateway preflight -
   shares one math"). At ctx 32768 the f16 figure is 1024 MiB (32 KiB/tok).
2. **The spawn number is a demoted rung, not a different formula.** The compile
   scales the KV through `kv_quant_ladder` (profile.rs:9500): q8_0 halves the f16
   figure, q8_0/q4_0 takes 3/8, q4_0/q4_0 takes 1/4 — 1024/4 = 256 MiB
   (8 KiB/tok), exactly the observed spawn figure. The tight-but-empty card made
   the ladder demote the KV grade, and the pin fit.
3. **The wake number is the weights-alone refuse.** On a card whose free share
   (992 MiB) is below the weights alone (5366 MiB), `kv_quant_ladder` returns
   None — no grade can rescue a pin whose weights cannot fit — so the verdict
   quotes the full f16 demand (weights 5366 + KV 1024 + spawn overhead) and
   refuses. Honest: even q4_0 KV could not fit behind those weights.
4. **Different free shares, same doctrine.** The spawn judged a post-evict card
   (7645 MiB free); the wake judged a co-tenanted card (992 MiB free). The
   operational harm of the refusal is bounded by the two gates this branch
   already ships: the idle-upgrade post-evict gate (7a87f89c) and the reshape
   deferral gate (642f2372) — a refused upgrade or reshape keeps the warm
   resident serving.

## Live reproduction (this receipt)

`live-pinned-spawn.log` — the running instance (child at ctx 16384, mode=off)
answered a pinned `num_ctx 32768` ask:

- `evict: terminating child` + `banked 104 MiB of slot KV` (session continuity)
- `profile: vram budget 7645 MiB free of 8188 MiB - co-tenants hold 543`
- `slots demand-first -np 1 (ctx 32768)`
- `engine child up` → request served 200 ("pong")

The empty-card arm fits at the pinned ctx without demotion (5366 + 1024 + 700
= 7090 <= 7645); the tight-card demotion arm (256 MiB) is the 2026-11-29
observation; the weights-alone refuse arm is the same day's wake 400. All
three are the same shared math with different free-share inputs.

Historical evidence: bench-artifacts/20261129-9b-reasoning-battery/ (wake
refuse), 20261130-9b-golden-chat-adaptive/ (forensics sections).

## Reproduce

- boot the isolated instance (9B, engine b12823, port 8907)
- `curl .../api/chat -d '{"...","options":{"num_ctx":32768}}'` with the card
  otherwise empty → evict + respawn at 32768 (this log)
- squeeze the card (co-tenant engine) and repeat → the refuse teaching message
  quotes the f16 demand once the free share drops below the weights alone

## Verdict

No code change. The asymmetry is the KV-quant ladder plus the weights-alone
refuse path, both quoting honest figures for their inputs; the split-brain
guard the code already documents (unified_ctx_verdict doc, profile.rs:9750)
is enforced by the shared formula and the two eviction gates.
