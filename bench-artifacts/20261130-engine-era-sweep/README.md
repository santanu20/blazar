# Engine-era tool-selection sweep — closes the TOOLS gap question

**Question**: is the reference harness TOOLS 0.542 (b12823 through Blazar) vs Aug-31 0.92
(ollama-era server) gap an engine-build defect Blazar should fix (engine swap,
routing, constrained emission) — or era-context?

**Method**: identical greedy driver (temp 0, num_ctx 32768, num_predict 768,
the reference harness production prompt + tool schemas, 6 golden TOOLS/TOOL_EFF fixtures with
`expect_tool`), three arms, 2026-11-30, one box, one window:

| arm | server | model file | golden-tool hits |
|---|---|---|---|
| O-own | system ollama (current) | ollama's own `qwen3.5:9b` (6.6 GB quant) | **3/6** |
| O-same | system ollama (current) | Blazar's `Qwen3.5-9B-Q4_K_M.gguf` (imported via `ollama create`) | **4/6** |
| B | Blazar 0.34.3 (E1, a449c120) + llama.cpp b12823 | Blazar's `Qwen3.5-9B-Q4_K_M.gguf` | **4/6** |

Banked reference: the pre-E1 tools-split run (seed 42) scored 3/6 through
Blazar on the same fixtures; the fixture-level diffs across arms are the
borderline asks (B1/B4/B5) flipping with rendering/seed state — the model is
near 50/50 on those, so single-fixture deltas are noise, not signal.

## Verdict

- **The Aug-31 0.92 does not reproduce on TODAY's stack — on either server.**
  Ollama's own current server with its own model scores 3/6 on the golden
  subset, the same class as Blazar. The gap is era-context (model revision
  drift and/or server evolution since Aug-31), not a Blazar defect and not a
  b12823 regression. Nothing to fix engine-side; no routing or engine-swap
  build is justified by evidence.
- **Blazar + b12823 + E1 is at parity with (here: equal to) the ollama
  server's own tool-selection quality on identical weights** (4/6 both).
- The wrong-selection class that remains (TE8-type read_data-preferring asks)
  is model-preference, not transport: names valid, args clean, stable across
  servers. E1's argument validation stays the universal floor; the
  selection-quality ceiling belongs to the model and prompt rendering.
- **Capability probe (live, `llama-server --help`, b12823)**: the engine build
  ships `--grammar` (GBNF), `--json-schema`, and `--json-schema-file`
  constraint machinery — engine-native constrained emission is FEASIBLE for a
  future lane if the malformed-args class ever becomes material on
  small-model deployments (today the 9B emits clean args and E1 catches the
  class at microsecond cost).

## Reproduce

```
# arm O-own / O-same (system ollama; O-same needs the one-time import)
ollama create blazar-sweep-9b -f Modelfile   # FROM <blazar 9B gguf path>
cd <the reference harness> && uv run python -u sweep_driver.py http://127.0.0.1:11434 qwen3.5:9b arm-o-own.json
cd <the reference harness> && uv run python -u sweep_driver.py http://127.0.0.1:11434 blazar-sweep-9b arm-o-same.json
# arm B (Blazar isolated instance, XDG env, port 8907, model qwen3.5:9b:q4_k_m)
cd <the reference harness> && uv run python -u sweep_driver.py http://127.0.0.1:8907 qwen3.5:9b:q4_k_m arm-blazar.json
```

Driver + Modelfile banked alongside the arm receipts. Raw per-fixture rows in
the three `arm-*.json` files (called names, hit flags, latencies, errors).
