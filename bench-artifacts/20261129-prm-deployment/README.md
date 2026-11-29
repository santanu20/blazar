# Adaptive max-potential: judge-service PRM calibration

Date: 2026-11-29 · Tree: `feat/adaptive-inference-v2` (post-recursion work; see INDEX row for the commit)

## What this campaign proves

1. **A judge-service PRM separates.** `scripts/prm_service.py` (stdlib-only
   HTTP adapter, `blazar-process-reward-v1`) backing a `qwen3-0.6b` judge
   with thinking enabled and the recompute-then-score rubric passed the
   calibration battery: **13/16 paired wins, sign-test p = 0.011, mean margin
   0.438 (good 1.000 vs bad 0.562), 0 abstains**. Receipt:
   `calibration-receipt-final.json`. With the rubric that does not force
   recomputation the same judge scores flat 1.0/1.0 (`calibration-receipt.json`,
   verdict `not_separated`) - the rubric, not the model size, is what makes a
   small judge usable.
2. **The gate refuses what it should.** Earlier receipts are kept as
   evidence: the no-think judge (`not_separated`), a 0.8b judge that
   abstains on hard verifications under GPU contention
   (`calibration-receipt-08b.json`, `too_many_abstains`), and a noisy
   mid-iteration run. The gate's paired sign-test + margin + abstain ceiling
   rejected every judge that had not earned a pin.
3. **Deep-mode search arms with the pin but the 9B generator settles
   earlier.** With `[reasoning_prm]` pinned to the separated judge, deep-mode
   requests walked `direct>parallel>think` and settled at consensus/repair -
   the search stage never fired (`deep-search-proof*.json`): a competent
   generator does not fall through to the tree, by design. The calibrated
   search path itself is pinned by the gateway e2e suite (stub PRM:
   `e2e__auto_search_ranks_a_plain_request_with_a_calibrated_prm`).

## Environment

Gateway release build (this worktree), engine `b12823-cuda` llama.cpp,
generator `qwen3.5-9b` Q4_K_M, judge `qwen3-0.6b` Q4_0 (both hardlink-imported
into an isolated XDG instance on 127.0.0.1:11598; sibling daemon untouched).
PRM service on 127.0.0.1:8907, `--no-judge-no-think --judge-max-tokens 4096`,
calibration id `qwen3-0.6b-judge-20261129`, instance `[reasoning_prm]
timeout_ms = 5000`.

## Reproduce

```sh
python3 scripts/prm_service.py --host 127.0.0.1 --port 8907 \
  --judge-base-url http://127.0.0.1:11598/v1 --judge-model qwen3-0.6b \
  --calibration-id qwen3-0.6b-judge-20261129 \
  --timeout 12 --judge-max-tokens 4096 --no-judge-no-think
python3 scripts/prm_calibrate.py --service-url http://127.0.0.1:8907 \
  --output calibration-receipt-final.json
```

The same generator must not judge itself; the judge model must differ from
the searched model. Raw service/battery logs stayed in the isolated
instance's scratch directory (not banked); the receipts above are the
campaign's durable evidence.

Tree ceilings note: the search tree now scales with the call budget (up to
128 nodes, 8 levels) and the recursion arbitration round carries 2048 tokens
- covered by unit/e2e tests in the code commits of this wave.
