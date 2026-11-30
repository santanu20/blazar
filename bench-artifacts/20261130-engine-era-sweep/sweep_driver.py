"""Engine-era tool-selection sweep: same 6 golden the reference harness fixtures, greedy temp 0.

Isolates the variable behind the TOOLS gap (b12823-through-blazar 0.542-class
vs Aug-31 ollama-era 0.92): arms run the identical driver payload against
different server+model pairs, the only differences being the ones under test.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import httpx

REFERENCE_HARNESS = Path("~/Projects/reference-chat-harness")
BASE = sys.argv[1]
MODEL = sys.argv[2]
OUT = Path(sys.argv[3])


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

    rows = []
    with httpx.Client(timeout=300.0) as client:
        for cat, t in tests:
            tools = tools_map.get(t.get("tools"))
            want = (t["checks"] or {}).get("expect_tool")
            payload = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": t["prompt"]},
                ],
                "stream": False,
                "tools": tools,
                "options": {
                    "temperature": 0,
                    "num_ctx": 32768,
                    "presence_penalty": 0,
                    "repeat_penalty": 1.0,
                    "num_predict": 768,
                },
            }
            t0 = time.monotonic()
            try:
                resp = client.post(f"{BASE}/api/chat", json=payload)
                if resp.status_code != 200:
                    rows.append(
                        {"test_id": t["id"], "want": want,
                         "called": None, "hit": False,
                         "error": f"HTTP{resp.status_code}:{resp.text[:200]}"}
                    )
                    print(f"{t['id']}: HTTP{resp.status_code}", flush=True)
                    continue
                names = called_names(resp.json().get("message") or {})
            except Exception as exc:  # noqa: BLE001 - record failures honestly
                rows.append(
                    {"test_id": t["id"], "want": want, "called": None,
                     "hit": False, "error": f"ERROR:{exc}"}
                )
                print(f"{t['id']}: ERROR {exc}", flush=True)
                continue
            secs = time.monotonic() - t0
            rows.append(
                {"test_id": t["id"], "want": want, "called": names,
                 "hit": want in names, "secs": round(secs, 1)}
            )
            print(
                f"{t['id']}: want={want} called={names} hit={want in names} "
                f"({secs:.1f}s)",
                flush=True,
            )

    OUT.write_text(json.dumps(rows, indent=1))
    hits = sum(1 for r in rows if r["hit"])
    print(f"\n== {MODEL} @ {BASE}: {hits}/{len(rows)} golden-tool hits")
    print(f"rows written: {OUT}")


if __name__ == "__main__":
    main()
