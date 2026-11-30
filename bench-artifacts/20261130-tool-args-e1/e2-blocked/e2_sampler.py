"""E2 measure-first: does sampling+majority-vote fix the wrong-tool-selection class?

Replays the reference harness TOOLS/TOOL_EFF fixtures that carry a golden tool (expect_tool)
through the blazar gateway at temp 0.7, N samples each, and tallies the tool
selection per sample. The question: does the plurality of samples pick the
golden tool where the single greedy (temp 0) pick was wrong?

No gateway code changes: tools requests arm the validation-only ladder (E1),
sampling stages stay off, so each sample is a plain driver request.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

REFERENCE_HARNESS = Path("~/Projects/reference-chat-harness")
BASE = "http://127.0.0.1:8907"
MODEL = "qwen3.5:9b:q4_k_m"
N_SAMPLES = 5
TEMP = 0.7
OUT = Path("/tmp/tools-control/e2_samples.json")


def load_harness():
    spec = importlib.util.spec_from_file_location(
        "bmc", REFERENCE_HARNESS / "scripts/chat/bench_model_compare.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bmc"] = mod
    spec.loader.exec_module(mod)
    return mod


def called_names(msg: dict) -> list[str]:
    names = []
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        if fn.get("name"):
            names.append(fn["name"])
    return names


def main() -> None:
    bmc = load_harness()
    sys_prompt = bmc._build_production_prompt()
    from the reference harness.gui.docks.chat_tools._definitions import build_tool_schemas

    tools_map = {
        "geochem": build_tool_schemas(query="compute geochem Mg#"),
        "norms": build_tool_schemas(query="compute norms CIPW Niggli"),
    }
    fixture = json.load(
        open(REFERENCE_HARNESS / "tests/golden/chat_prompts/model_bench_fixtures.json")
    )
    tests = [
        (cat, t)
        for cat in ("TOOLS", "TOOL_EFF")
        for t in fixture["categories"][cat]["tests"]
        if (t.get("checks") or {}).get("expect_tool")
    ]
    greedy = {
        r["test_id"]: r["ollama"]["called"]
        for r in json.load(
            open(
                "~/Projects/blazar-pr17-adaptive/bench-artifacts/20261130-tools-split/rows.json"
            )
        )
    }

    rows = []
    with httpx.Client(timeout=300.0) as client:
        for cat, t in tests:
            tools = tools_map.get(t.get("tools"))
            want = (t["checks"] or {}).get("expect_tool")
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t["prompt"]},
            ]
            samples = []
            t0 = time.monotonic()
            for i in range(N_SAMPLES):
                payload = {
                    "model": MODEL,
                    "messages": messages,
                    "stream": False,
                    "tools": tools,
                    "options": {
                        "temperature": TEMP,
                        "num_ctx": 32768,
                        "presence_penalty": 0,
                        "repeat_penalty": 1.0,
                        "num_predict": 768,
                    },
                }
                try:
                    resp = client.post(f"{BASE}/api/chat", json=payload)
                    if resp.status_code != 200:
                        samples.append([f"HTTP{resp.status_code}:{resp.text[:160]}"])
                        continue
                    body = resp.json()
                    names = called_names(body.get("message") or {})
                    samples.append(names)
                except Exception as exc:  # noqa: BLE001 - record the failure honestly
                    samples.append([f"ERROR:{exc}"])
            secs = time.monotonic() - t0

            tally = Counter(n for s in samples for n in s)
            plurality, votes = (tally.most_common(1) or [(None, 0)])[0]
            hit_any = sum(1 for s in samples if want in s)
            greedy_hit = want in (greedy.get(t["id"]) or [])
            rows.append(
                {
                    "cat": cat,
                    "test_id": t["id"],
                    "want": want,
                    "greedy_called": greedy.get(t["id"]),
                    "greedy_hit": greedy_hit,
                    "samples": samples,
                    "tally": dict(tally),
                    "plurality": plurality,
                    "plurality_votes": votes,
                    "want_hits_of_n": hit_any,
                    "majority_hit": plurality == want,
                    "secs_total": round(secs, 1),
                }
            )
            print(
                f"{t['id']}: want={want} greedy={greedy.get(t['id'])} "
                f"hits={hit_any}/{N_SAMPLES} plurality={plurality}({votes}) "
                f"majority_hit={plurality == want}",
                flush=True,
            )

    OUT.write_text(json.dumps(rows, indent=1))
    greedy_total = sum(1 for r in rows if r["greedy_hit"])
    any_total = sum(1 for r in rows if r["want_hits_of_n"] > 0)
    maj_total = sum(1 for r in rows if r["majority_hit"])
    print(f"\n== tests with golden tool: {len(rows)}")
    print(f"greedy(temp0) hit:  {greedy_total}/{len(rows)}")
    print(f"any-sample hit:     {any_total}/{len(rows)}")
    print(f"majority hit:       {maj_total}/{len(rows)}")
    print(f"rows written: {OUT}")


if __name__ == "__main__":
    main()
