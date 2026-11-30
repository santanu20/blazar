# PRM calibration manifest binding

**Date:** 2026-11-29 · **Surface:** scripts/prm_service.py, scripts/prm_calibrate.py · **Engine:** llama.cpp lane via the sibling daemon's public API (127.0.0.1:11435, client-only) · **Judge:** `qwen3-0.6b:q4_0`, thinking on, max 4096 tokens

## What this run proves

The calibration id a PRM service echoes is now **earned, not asserted**: it is
the SHA-256 of the manifest a passing battery writes, so the id binds the
judge identity, the battery hash, the rubric version, and the measured
separation stats. The service refuses to boot when a given `--calibration-id`
disagrees with the manifest, and refuses a manifest whose battery did not
pass.

| Check | Result |
|---|---|
| Deterministic contract suite (`--self-test`, in-process fake judge) | 25/25 expectations hold, exit 0 |
| Live battery (32 judge calls, thinking on) | separated: pairs 14/16, sign-test p=0.002, margin 0.531, abstains 0/32 |
| Derived id | `sha256-23df31011936` |
| Manifest-bound boot `/readyz` | `{"ready": true, "reasons": []}` |
| Scored request echoes | `{"score": 1.0, "uncertainty": 0.0, "calibration_id": "sha256-23df31011936"}` |
| Mismatched `--calibration-id` | refuses to boot (exit 2, `calibration_id_mismatch` logged) |
| Failed-battery manifest | refuses to boot (exit 2, `manifest_rejected`) |
| Hardening | 413 oversized (1 MiB cap, body drained), 400 non-JSON/protocol/unknown-field, 422 missing/wrong-typed fields, 503 saturated (bounded permits), 401 without bearer when `--serve-api-key-env` set, judge reply missing confidence → abstain (logged, not defaulted) |

The no-think judge scores flat 1.0/1.0 on this battery (same finding as the
20261129-prm-deployment run): a 0.6b judge must think to recompute. Both
receipts are banked; only the thinking judge earns the manifest.

## Files

- `calibration-manifest.json` — the manifest the id derives from (judge identity from the live service `/meta`, battery hash, rubric v2, stats)
- `calibration-receipt.json` — the 32-row battery receipt (verdict `separated`)

## Reproduction

```
# provisional boot (id unverified, logged as such), thinking judge:
python3 scripts/prm_service.py --port 8907 \
  --judge-base-url http://127.0.0.1:11435/v1 --judge-model qwen3-0.6b:q4_0 \
  --calibration-id provisional-calibration-pass \
  --timeout 12 --judge-max-tokens 4096 --no-judge-no-think
python3 scripts/prm_calibrate.py --service-url http://127.0.0.1:8907
# a passing battery writes prm-calibration-manifest.json and prints the derived id;
# restart with it, pin the printed id in [reasoning_prm] calibration_id:
python3 scripts/prm_service.py --port 8907 \
  --manifest prm-calibration-manifest.json \
  --judge-base-url http://127.0.0.1:11435/v1 --judge-model qwen3-0.6b:q4_0 \
  --timeout 12 --judge-max-tokens 4096 --no-judge-no-think
python3 scripts/prm_service.py --self-test   # 25/25 contract expectations
```

Environment: worktree `feat/adaptive-inference-v2` @ `7decdc0b` (service
changes uncommitted at run time), python 3.12 stdlib only. Judge load was 32
short completions against the shared sibling daemon's public OpenAI endpoint;
no shared state was mutated.
