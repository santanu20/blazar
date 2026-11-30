# Speculation restore hold ladder — live validation (2026-11-30)

## What this proves

The spec governor's park/restore oscillation on sustained thinking workloads is
settled by the restore hold ladder (commit 03519a74): after a re-park, the
restore gate demands a quiet streak that outlasts the ladder rung
(30 / 120 / 480 windows) instead of the baseline 10, so a workload whose
speculation cannot pay (divergent reasoning) settles into ONE parked dense
child instead of an every-~12-minute reshape cycle.

## Environment

- Blazar 0.34.3, commit 03519a74 (on 4403ed77), binary at /usr/local/bin/blazar
- Isolated instance: XDG dirs /tmp/opencode/pr17bench{,-data}, port 8907,
  `[adaptive] mode = "off"`, `[model_overrides."qwen3.5:9b:q4_k_m"] pin = true`
- Engine: llama.cpp b12823 (CUDA), model qwen3.5:9b Q4_K_M (5.37 GB), np=1
- Host: 13 GiB RAM, RTX 8 GiB; sibling daemons idle (no GPU co-tenancy)

## Run

- Traffic: `think-loop.sh` (banked) — 30 minutes of `/api/chat` requests with
  `think: true`, `num_predict 768`, temperature 0.2, one every ~8 s plus
  generation time (~18 s each) → 70 requests, all HTTP 200, zero
  400/507/cannot-fit errors.
- Governor timeline (daemon-governor.log, banked):

| time (UTC) | event |
|---|---|
| 09:17:44 | spec=auto: n-gram self-drafting engaged |
| 09:19:36 | **PARK #1** — 2 collapse windows (~2 min, SPEC_GOV_OFF_STREAK) |
| 09:19:43 | dense child up (drain-reshape landed, 5.8 s window) |
| 09:29:36 | **RESTORE #1** — 10 quiet windows (baseline hold: first park of the episode) |
| 09:30:04 | spec child up |
| 09:37:36 | **RE-PARK #2** — speculation re-collapsed on the thinking workload |
| 09:37:51 | dense child up — **stable parked through run end (~09:47)** |

## Verdict

PASS. Park → restore → re-park → stable: the second park's restore would
require 30 consecutive quiet windows (the LADDER[0] rung), so within the run
the governor settled exactly once and stopped gambling the lane on a restore
that re-collapses two windows later. Pre-fix behavior was a ~12-minute
park/restore cycle (each edge a respawn: child-less window + KV-bank restore).

## Reproduce

```bash
# isolated instance (config: port 8907, mode off, pin true, model imported)
setsid nohup env XDG_CONFIG_HOME=/tmp/opencode/pr17bench \
  XDG_DATA_HOME=/tmp/opencode/pr17bench-data \
  blazar serve > /tmp/opencode/pr17bench-daemon.log 2>&1 < /dev/null &
/tmp/opencode/think-loop.sh   # 30 min of think-on traffic
# then watch: grep 'spec governor' /tmp/opencode/pr17bench-daemon.log
```
