# Suspend-aware heartbeat + bounded slot-save churn — live receipts

Root-cause closure wave for the 2026-11-29 "7.2h daemon wedge": the
incident was host S3 suspend (kernel journal: suspend entry 19:30:11Z,
12 s after the last pre-gap heartbeat; wake 02:41:09Z, 59 s before the
next one), not a daemon defect — the full deduction lives in the
amended `../20261129-9b-reasoning-battery/README.md`. This wave shipped
what the incident exposed:

1. **Suspend-aware heartbeat** (`W1`): the reaper's heartbeat arm
   samples a wall/mono clock pair; divergence over the 2 s threshold
   emits one INFO `host_suspended approx_ms=` per occurrence (a
   separate line - the steady heartbeat stays byte-identical) and
   feeds `blazar_host_suspend_ms_total` /
   `blazar_host_suspend_events_total` on `/metrics`. A
   frozen-with-host daemon is now self-diagnosing.
2. **Bounded slot-save churn** (`W2`): the suspend-damaged 9B slot
   churned `1 slot save(s) failed` every ~10 s forever; a failed sweep
   now counts a per-instance streak, escalates to ERROR once at the
   6-sweep threshold, surrenders the dialing (the reap gate skips a
   surrendered instance) until `mark_bank_dirty` (new traffic) re-arms
   it; success clears the whole epoch. Gauges:
   `blazar_bank_save_failures_total` (lifetime) and
   `blazar_bank_save_stuck` (gauge).

## Live validation (isolated instance, real llama-server child)

- Instance: second gateway on `127.0.0.1:8907`, isolated XDG dirs,
  engine build 12823 (CUDA), model `qwen3-0.6b:q4_0` (Q4_0, 409 MiB),
  config `port = 8907` only (all defaults otherwise).
- `healthz` = ok; one chat completion served (`finish_reason: stop`,
  "pong").
- Heartbeats: 3 observed at the 60 s gate cadence
  (`daemon heartbeat resident=1 inflight=0` — byte-identical shape),
  **zero `host_suspended` lines** (no false positives in steady state
  — the live risk this detector carries).
- `/metrics`: all four new gauges present, well-formed Prometheus,
  zero-valued on a healthy boot (see `metrics-gauges.txt`).
- Real idle bank sweep ran against the live child
  (`14:22:30Z banked 30.411182403564453 MiB of slot KV`, model
  `qwen3-0.6b:q4_0`) — the W2 success path leaves streak=0 and emits
  no churn (see `heartbeat-and-bank.log`).
- The detector's gap math is unit-pinned (`unit__suspend_gap__matrix`
  incl. the 2026-11-29 incident shape scaled down; backward steps and
  sub-threshold drift report zero); the churn lifecycle is
  wiremock-pinned end-to-end
  (`unit__reaper_bank_churn__failed_sweeps_surrender_then_new_traffic_re_arms`:
  6 failed sweeps dial exactly 6 times, surrender freezes the streak,
  re-arm clears, a succeeding sweep closes the epoch; plus the
  clean-fleet gauge test).
- Suspend itself was not triggered live (that would freeze the
  operator session with it); the real incident's journal evidence +
  the unit matrix + the zero-false-positive steady run cover the
  behavior.

## Gates

`cargo nextest run --workspace --no-fail-fast` = 3785/3785 (4 new);
clippy `--workspace --all-targets --all-features --keep-going` clean;
`cargo fmt --all` clean; `scripts/check_config_doc_drift.py` green.

## Reproduce

Same isolation recipe as the 9B battery: `blazar import
<Qwen3-0.6B-Q4_0.gguf> --name qwen3-0.6b:q4_0 --quant Q4_0`,
`blazar engine local <llama-server>`, `port = 8907` in
`config.toml` (NOT `blazar.toml` — the daemon reads
`config/blazar/config.toml`), `serve`, then read `/metrics` and the
log's heartbeat lines.
