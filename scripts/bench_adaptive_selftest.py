#!/usr/bin/env python3
"""Fixture test for scripts/bench_adaptive.py - no server, no GPU.

Synthetic rows and receipts exercise every verdict branch the harness can
emit: receipt parsing, the normal/escalated split, the summary quantiles,
the cost-per-accepted arithmetic, the three release-gate verdicts, the
recovery-eligible pairs, the admission and stage summaries, the written
artifacts, chart determinism, and both re-judge paths (`--from-rows`,
`--reuse-from`). Run it after changing the harness:

    python3 scripts/bench_adaptive_selftest.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_adaptive as harness
import bench_charts

failures: list[str] = []

FULL_RECEIPT = (
    "mode=deep route=direct>repair "
    "route_reason=no_trusted_check,repair_after_contract_failure,deep_consensus,"
    "learned_no_gain budget_source=learned admission=amber:ttft checks=contract "
    "calls=2 parallel=0 stage=repair selection=first_attempt "
    "stages=first:83/5/20,repair:12/80/30 engine_ms=97 accepted=yes gain=yes "
    "stop=no_trusted_check elapsed_ms=95"
)


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"ok   {name}")
    else:
        failures.append(name)
        print(f"FAIL {name} {detail}")


def receipt(
    mode: str,
    *,
    route: str = "direct",
    calls: int = 1,
    stop: str = "first_pass",
    admission: str | None = None,
    accepted: bool | None = None,
    stages: str | None = None,
    engine_ms: int | None = None,
) -> str:
    parts = [
        f"mode={mode}",
        f"route={route}",
        "route_reason=no_trusted_check",
        "budget_source=static",
        "checks=contract",
        f"calls={calls}",
        "parallel=0",
        "stage=direct",
        "selection=first_attempt",
    ]
    if admission is not None:
        parts.insert(4, f"admission={admission}")
    if stages is not None:
        parts.append(f"stages={stages}")
    if engine_ms is not None:
        parts.append(f"engine_ms={engine_ms}")
    parts += ["gain=n/a", f"stop={stop}", "elapsed_ms=10"]
    if accepted is not None:
        parts.append(f"accepted={'yes' if accepted else 'no'}")
    return " ".join(parts)


def row(
    mode: str,
    case: str,
    run: int,
    level: int,
    total_ms: float,
    *,
    ok: bool | None = True,
    calls: int | None = None,
    text: str | None = None,
    content: str = "answer",
    error: str | None = None,
    completion_tokens: int | None = None,
    ttft_ms: float | None = None,
    request_mode: str = "stream",
) -> dict:
    fields = harness.parse_receipt(text)
    return {
        "case": case,
        "mode": mode,
        "run": run,
        "concurrency": level,
        "request_mode": request_mode,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "status": None if error else 200,
        "calls": fields["calls"] if fields else calls,
        "prompt_tokens": 20,
        "completion_tokens": completion_tokens,
        "receipt": text,
        "receipt_fields": fields,
        "accepted": fields["accepted"] if fields else None,
        "admission": fields.get("admission") if fields else None,
        "engine_ms": fields["engine_ms"] if fields else None,
        "ok": ok,
        "content": content,
        "error": error,
    }


def blocks(level: int, count: int, mode: str, total_ms: float) -> list[dict]:
    """`count` normal rows of one mode, two cases alternating."""
    return [
        row(mode, "a" if run % 2 else "b", run, level, total_ms) for run in range(count)
    ]


def test_receipt_parsing() -> None:
    fields = harness.parse_receipt(FULL_RECEIPT)
    check(
        "receipt: mode and route",
        fields["mode"] == "deep" and fields["route"] == ["direct", "repair"],
    )
    check(
        "receipt: calls and engine time",
        fields["calls"] == 2 and fields["engine_ms"] == 97,
    )
    check("receipt: elapsed", fields["elapsed_ms"] == 95)
    check(
        "receipt: admission band and reading",
        fields["admission_band"] == "amber" and fields["admission_reading"] == "ttft",
    )
    check("receipt: accepted", fields["accepted"] is True)
    check(
        "receipt: stage ledger",
        fields["stages"]
        == [
            {
                "name": "first",
                "wall_ms": 83,
                "prompt_tokens": 5,
                "completion_tokens": 20,
            },
            {
                "name": "repair",
                "wall_ms": 12,
                "prompt_tokens": 80,
                "completion_tokens": 30,
            },
        ],
        str(fields["stages"]),
    )
    bare = harness.parse_receipt(receipt("auto", admission="n/a", stages="first:9"))
    check(
        "receipt: n/a verdict and a stage without tokens",
        bare["admission_band"] is None
        and bare["stages"]
        == [
            {
                "name": "first",
                "wall_ms": 9,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        ],
    )
    check(
        "receipt: absent",
        harness.parse_receipt("") is None and harness.parse_receipt(None) is None,
    )
    check(
        "receipt: accepted absent",
        harness.parse_receipt(receipt("auto"))["accepted"] is None,
    )


def test_classification() -> None:
    check(
        "classify: no receipt is normal",
        harness.classify_row(row("auto", "a", 0, 1, 10.0)) == "normal",
    )
    check(
        "classify: one-round receipt is normal",
        harness.classify_row(row("auto", "a", 0, 1, 10.0, text=receipt("auto")))
        == "normal",
    )
    check(
        "classify: repair escalates",
        harness.classify_row(
            row(
                "auto",
                "a",
                0,
                1,
                10.0,
                text=receipt("auto", route="direct>repair", calls=2),
            )
        )
        == "escalated",
    )
    check(
        "classify: a longer route escalates even at one counted call",
        harness.classify_row(
            row(
                "auto",
                "a",
                0,
                1,
                10.0,
                text=receipt("auto", route="direct>parallel", calls=1),
            )
        )
        == "escalated",
    )
    check(
        "classify: error wins",
        harness.classify_row(
            row("auto", "a", 0, 1, 10.0, text=receipt("auto", calls=5), error="x")
        )
        == "error",
    )
    pinned = row("off", "a", 0, 1, 10.0, text=receipt("auto"))
    check(
        "pin: a receipt of another mode is a mismatch",
        not harness.mode_pin_honoured(pinned),
    )
    check(
        "pin: no receipt honours the pin",
        harness.mode_pin_honoured(row("off", "a", 0, 1, 10.0)),
    )
    check(
        "calls: a row without a receipt cost one round",
        harness.effective_calls(row("off", "a", 0, 1, 10.0)) == 1,
    )


def test_quantiles_and_rates() -> None:
    values = [float(v) for v in range(10, 101, 10)]
    check(
        "percentile: nearest rank",
        (
            harness.percentile(values, 0.5),
            harness.percentile(values, 0.9),
            harness.percentile(values, 0.95),
            harness.percentile(values, 0.99),
        )
        == (50.0, 90.0, 100.0, 100.0),
    )
    check("percentile: single value", harness.percentile([7.0], 0.95) == 7.0)
    streamed = row("auto", "a", 0, 1, 1200.0, ttft_ms=200.0, completion_tokens=50)
    check(
        "decode rate: tokens after the first token",
        harness.decode_rate([streamed]) == (1, 50.0),
    )
    flushed = row("auto", "a", 1, 1, 1200.0, ttft_ms=1199.0, completion_tokens=50)
    rows_reported, pooled = harness.decode_rate([streamed, flushed])
    check(
        "decode rate: pooled over the rows, so one flush cannot dominate",
        rows_reported == 2 and abs(pooled - 99.9) < 0.01,
        str(pooled),
    )
    check(
        "decode rate: buffered rows have none",
        harness.decode_rate([row("auto", "a", 0, 1, 1200.0, completion_tokens=50)])
        == (0, None),
    )
    check(
        "request body: wire format",
        harness.request_body("m", {"prompt": "p", "checker": "none"}, False).get(
            "stream_options"
        )
        is None
        and harness.request_body("m", {"prompt": "p", "checker": "none"}, False)[
            "stream"
        ]
        is False
        and harness.request_body("m", {"prompt": "p", "checker": "none"}, True)[
            "stream_options"
        ]
        == {"include_usage": True},
    )


def test_economics() -> None:
    rows = [
        row("auto", "a", 0, 1, 10.0, ok=True),
        row(
            "auto",
            "a",
            1,
            1,
            10.0,
            ok=True,
            text=receipt("auto", route="direct>repair", calls=3),
        ),
        row(
            "auto",
            "a",
            2,
            1,
            10.0,
            ok=False,
            text=receipt("auto", route="direct>repair", calls=2),
        ),
        row("auto", "f", 0, 1, 10.0, ok=None, content="", completion_tokens=4),
        row("auto", "a", 3, 1, 10.0, error="transport: reset"),
    ]
    entry = harness.economics_of(rows)
    check(
        "economics: accepted over judged",
        (entry["answered"], entry["judged"], entry["accepted"], entry["accuracy"])
        == (4, 3, 2, 0.667),
        str(entry),
    )
    check(
        "economics: calls per accepted answer counts everything spent",
        (
            entry["calls_total"],
            entry["calls_per_accepted"],
            entry["completion_tokens_per_accepted"],
        )
        == (7, 3.5, 2.0),
        str(entry),
    )
    check(
        "economics: recovery cost",
        (
            entry["escalated"],
            entry["rescued"],
            entry["extra_calls"],
            entry["extra_calls_per_rescue"],
        )
        == (2, 1, 3, 3.0),
        str(entry),
    )
    check(
        "economics: no engine time reported",
        entry["engine_ms_total"] is None and entry["engine_ms_per_accepted"] is None,
    )
    timed = harness.economics_of(
        [
            row("auto", "a", 0, 1, 10.0, text=receipt("auto", engine_ms=40)),
            row("auto", "a", 1, 1, 10.0),
        ]
    )
    check(
        "economics: engine time over the rows that reported it",
        (
            timed["engine_ms_total"],
            timed["engine_ms_rows"],
            timed["engine_ms_per_accepted"],
        )
        == (40, 1, 20.0),
        str(timed),
    )
    empty = harness.economics_of([])
    check(
        "economics: empty set",
        empty["accepted"] == 0 and empty["calls_per_accepted"] is None,
    )


def test_summary() -> None:
    rows = blocks(2, 4, "auto", 0.0)
    for index, total in enumerate((100.0, 200.0, 300.0, 400.0)):
        rows[index]["total_ms"] = total
    rows.append(row("auto", "a", 9, 2, 900.0, error="HTTP 500: boom"))
    summary = harness.summarise(rows)
    check(
        "summary: quantiles over answered rows",
        (
            summary["runs"],
            summary["errors"],
            summary["latency_p50_ms"],
            summary["latency_p90_ms"],
            summary["latency_p95_ms"],
            summary["latency_p99_ms"],
            summary["latency_mean_ms"],
        )
        == (5, 1, 200.0, 400.0, 400.0, 400.0, 250.0),
        str(summary),
    )
    check(
        "summary: normal traffic and its throughput index",
        (
            summary["normal"],
            summary["normal_latency_p50_ms"],
            summary["normal_latency_mean_ms"],
            summary["normal_throughput_req_per_s"],
        )
        == (4, 200.0, 250.0, 8.0),
        str(summary),
    )
    check(
        "summary: empty bucket keeps every key",
        set(harness.CSV_COLUMNS) <= set(harness.summarise([])),
    )


def test_release_verdicts() -> None:
    inside = harness.gate_metric(1.01, 1.03, "above", [1.0, 1.0, 1.02])
    check(
        "gate: inside the limit with the interval inside is pass",
        inside["verdict"] == "pass" and inside["ci95"] == [1.0, 1.02],
    )
    wide = harness.gate_metric(1.01, 1.03, "above", [0.9, 1.1])
    check(
        "gate: inside the limit with a wide interval is unproven",
        wide["verdict"] == "unproven",
    )
    beyond = harness.gate_metric(1.04, 1.03, "above", [1.03, 1.05])
    check("gate: beyond the limit is fail", beyond["verdict"] == "fail")
    check(
        "gate: no ratio is unproven",
        harness.gate_metric(None, 1.03, "above", None)["verdict"] == "unproven",
    )
    check(
        "gate: throughput reads the other way",
        harness.gate_metric(0.98, 0.97, "below", [0.975, 1.0])["verdict"] == "pass"
        and harness.gate_metric(0.96, 0.97, "below", [0.9, 1.0])["verdict"] == "fail",
    )
    disjoint = harness.block_ratio_bounds(
        {("a", 0): [1.0]}, {("b", 0): [1.0]}, statistics.fmean, 10, random.Random(1)
    )
    shared = harness.block_ratio_bounds(
        {("a", 0): [1.0, 2.0]},
        {("a", 0): [1.0]},
        statistics.fmean,
        25,
        random.Random(1),
    )
    check(
        "bootstrap: no shared block is None, otherwise one ratio per resample",
        disjoint is None and shared is not None and len(shared) == 25,
        f"{disjoint} {shared}",
    )

    level = (
        blocks(1, 30, "off", 100.0)
        + blocks(1, 30, "auto", 101.0)
        + blocks(1, 30, "deep", 110.0)
    )
    gates = harness.release_gates(level, 7)
    auto = gates["levels"]["1"]["auto"]
    check(
        "release: a one percent p50 regression passes and is proven",
        auto["verdict"] == "pass"
        and auto["p50_latency"]["ratio"] == 1.01
        and auto["throughput"]["ratio"] == 0.9901
        and auto["throughput"]["verdict"] == "pass",
        str(auto),
    )
    check(
        "release: a ten percent regression fails every metric",
        gates["levels"]["1"]["deep"]["verdict"] == "fail"
        and not gates["ok"]
        and len(gates["failures"]) == 6,
        str(gates["failures"]),
    )
    check(
        "release: pooled scope covers the ladder",
        gates["pooled"]["all"]["deep"]["verdict"] == "fail"
        and set(gates["pooled"]) == {"all"}
        and "throughput_ratio_geometric_mean" in gates["pooled"]["all"]["deep"],
    )
    small = harness.release_gates(
        blocks(1, 5, "off", 100.0) + blocks(1, 5, "auto", 100.0), 7
    )
    tiny = small["levels"]["1"]["auto"]
    check(
        "release: too few samples is unproven, never a pass",
        tiny["verdict"] == "unproven"
        and "fewer than" in tiny["reason"]
        and small["ok"]
        and "deep" not in small["levels"]["1"]
        and len(small["unproven"]) == 6,
        str(small),
    )


def test_release_gate_is_paired() -> None:
    """A mode that escalates the slow half of its blocks would look twice
    as fast unpaired; the gate must read only the blocks both modes
    answered normally, and every estimate must sit inside its interval."""

    def rows_for(mode: str, normal_ms: float) -> list[dict]:
        out: list[dict] = []
        for run in range(40):
            case = "a" if run % 2 else "b"
            block_ms = 300.0 if run < 20 else 100.0
            if mode == "deep" and run < 20:
                out.append(
                    row(
                        mode,
                        case,
                        run,
                        1,
                        block_ms,
                        text=receipt(mode, route="direct>repair", calls=2),
                    )
                )
            else:
                out.append(row(mode, case, run, 1, block_ms + normal_ms, calls=1))
        return out

    # Every deep row that stays normal runs 2 ms slower than off's.
    gates = harness.release_gates(rows_for("off", 0.0) + rows_for("deep", 2.0), 7)
    deep = gates["levels"]["1"]["deep"]
    check(
        "paired gate: only the blocks both modes answered normally count",
        deep["normal_samples"] == [20, 20],
        str(deep["normal_samples"]),
    )
    check(
        "paired gate: the estimate is the paired one, not the unpaired 0.51",
        deep["p50_latency"]["ratio"] == 1.02,
        str(deep["p50_latency"]),
    )
    check(
        "paired gate: every estimate sits inside its own interval",
        all(
            metric["ci95"] is not None
            and metric["ci95"][0] - 1e-9 <= metric["ratio"] <= metric["ci95"][1] + 1e-9
            for metric in (deep["p50_latency"], deep["p95_latency"], deep["throughput"])
        ),
        str(deep),
    )
    check(
        "paired gate: a two percent paired regression passes",
        deep["verdict"] == "pass",
        str(deep),
    )
    same = harness.release_gates(rows_for("off", 0.0) + rows_for("auto", 0.0), 7)[
        "levels"
    ]["1"]["auto"]
    check(
        "paired gate: a mode normal on every block keeps all forty pairs",
        same["normal_samples"] == [40, 40] and same["p50_latency"]["ratio"] == 1.0,
        str(same),
    )

    # A bimodal task mix: two pairs changing sides moves the ratio of two
    # pooled medians across the gap between short and long tasks (8x),
    # while the per-pair quantile stays on the pairs (1.01).
    def mix(mode: str) -> list[dict]:
        out: list[dict] = []
        for run in range(20):
            short = run < (11 if mode == "off" else 9)
            base = 50.0 if short else 400.0
            out.append(
                row(
                    mode,
                    "mix",
                    run,
                    1,
                    base * (1.01 if mode == "deep" else 1.0),
                    calls=1,
                )
            )
        return out

    mix_off, mix_deep = mix("off"), mix("deep")
    pooled = _safe_ratio_of_medians(mix_off, mix_deep)
    mixed = harness.release_gates(mix_off + mix_deep, 7)["levels"]["1"]["deep"]
    check(
        "paired gate: a bimodal task mix reads the per-pair quantile",
        pooled > 8
        and mixed["p50_latency"]["ratio"] == 1.01
        and mixed["p50_latency"]["verdict"] == "pass",
        f"pooled medians {pooled:.2f} vs {mixed['p50_latency']}",
    )


def _safe_ratio_of_medians(off_rows: list[dict], mode_rows: list[dict]) -> float:
    """The naive statistic the gate must not use: ratio of the two pooled
    medians."""
    off = sorted(float(row["total_ms"]) for row in off_rows)
    mode = sorted(float(row["total_ms"]) for row in mode_rows)
    return harness.nearest_rank(mode, 0.5) / harness.nearest_rank(off, 0.5)


def test_recovery() -> None:
    clean = (
        blocks(1, 6, "off", 100.0)
        + blocks(1, 6, "auto", 100.0)
        + blocks(1, 6, "deep", 100.0)
    )
    none = harness.recovery_report(clean)
    check(
        "recovery: a run where off never fails claims nothing",
        none["eligible_pairs"] == 0
        and none["claim"].startswith("none")
        and not none["modes"]["auto"]["supported"],
    )
    eligible = []
    for run in range(8):
        eligible.append(row("off", "a", run, 1, 100.0, ok=False, content="wrong"))
        eligible.append(
            row(
                "auto",
                "a",
                run,
                1,
                200.0,
                ok=True,
                text=receipt("auto", route="direct>repair", calls=2),
            )
        )
        eligible.append(
            row(
                "deep",
                "a",
                run,
                1,
                300.0,
                ok=run < 5,
                text=receipt("deep", route="direct>repair", calls=3),
            )
        )
    report = harness.recovery_report(eligible)
    auto, deep = report["modes"]["auto"], report["modes"]["deep"]
    check(
        "recovery: eight rescues in a row are statistically supported",
        report["eligible_pairs"] == 8
        and auto["wins"] == 8
        and auto["p_value"] == 0.0039
        and auto["supported"]
        and auto["extra_calls_per_win"] == 1.0,
        str(auto),
    )
    check(
        "recovery: five of eight is not",
        deep["wins"] == 5
        and deep["losses"] == 3
        and deep["p_value"] == 0.3633
        and not deep["supported"],
        str(deep),
    )
    ramble = [
        row("off", "f", 0, 1, 10.0, ok=None, content=""),
        row("auto", "f", 0, 1, 10.0, ok=None, content="sky"),
    ]
    check(
        "recovery: a non-answer from off is eligible too",
        harness.recovery_report(ramble)["modes"]["auto"]["wins"] == 1,
    )


def test_admission_summary() -> None:
    rows = [
        row(
            "auto",
            "a",
            0,
            1,
            10.0,
            text=receipt("auto", admission="green", stages="first:9/10/5", engine_ms=9),
            request_mode="buffered",
        ),
        row(
            "auto",
            "a",
            1,
            1,
            10.0,
            ok=False,
            text=receipt(
                "auto",
                admission="amber:host_degraded",
                route="direct>repair",
                calls=2,
                stages="first:9,repair:4/8/2",
                engine_ms=13,
                accepted=True,
            ),
            request_mode="buffered",
        ),
        row("auto", "a", 2, 1, 10.0, text=receipt("auto", admission="n/a")),
        row(
            "deep",
            "a",
            0,
            1,
            10.0,
            text=receipt("deep", admission="red:queue", accepted=False),
        ),
    ]
    summary = harness.admission_summary(rows)
    auto = summary["auto"]
    check(
        "admission: verdicts are counted by band and reading",
        auto["admission_verdicts"] == {"amber:host_degraded": 1, "green": 1}
        and summary["deep"]["admission_verdicts"] == {"red:queue": 1},
        str(auto["admission_verdicts"]),
    )
    check(
        "admission: stage ledger",
        auto["stages"]["first"]
        == {
            "rows": 2,
            "wall_ms_mean": 9.0,
            "prompt_tokens_mean": 10.0,
            "completion_tokens_mean": 5.0,
        }
        and auto["stages"]["repair"]["rows"] == 1,
        str(auto["stages"]),
    )
    check(
        "admission: engine time mean",
        (auto["engine_ms_mean"], auto["engine_ms_rows"]) == (11.0, 2),
    )
    check(
        "admission: the lane accepted what the checker failed",
        auto["accepted_crosscheck"]
        == {
            "rows": 1,
            "lane_accepted_checker_failed": 1,
            "lane_rejected_checker_passed": 0,
        },
        str(auto["accepted_crosscheck"]),
    )
    check(
        "admission: off without receipts is empty",
        summary["off"]["admission_verdicts"] == {} and summary["off"]["stages"] == {},
    )


def test_stats_delta() -> None:
    before = [
        {
            "model": "m",
            "task_family": "schema",
            "requests": 10,
            "calls": 12,
            "accepted": 9,
            "first_pass": 0.9,
        }
    ]
    after = [
        {
            "model": "m",
            "task_family": "schema",
            "requests": 16,
            "calls": 25,
            "accepted": 12,
            "first_pass": 0.5,
        },
        {
            "model": "m",
            "task_family": "plain",
            "requests": 3,
            "calls": 3,
            "accepted": 3,
        },
    ]
    delta = harness.stats_delta(before, after)
    check(
        "stats: the run's delta",
        delta["m|schema"]["since"] == "run"
        and delta["m|schema"]["counters"]
        == {"requests": 6, "calls": 13, "accepted": 3},
        str(delta),
    )
    check(
        "stats: lifetime cost per accepted answer",
        delta["m|schema"]["lifetime_cost_per_accepted_answer"]["calls"] == 2.08,
    )
    check(
        "stats: a new pair reports its lifetime",
        delta["m|plain"]["since"] == "daemon_start"
        and delta["m|plain"]["counters"]["calls"] == 3,
    )
    check(
        "stats: no snapshot is None",
        harness.stats_delta(None, None) is None
        and harness.stats_delta(before, None) is None,
    )


def test_server_version() -> None:
    """The receipt must name the daemon's own build, not the ollama API
    level it emulates; the reader is pointed at a real local responder."""
    import socketserver
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    pages: dict[str, bytes] = {}

    class Responder(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = pages.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if body is not None:
                self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    class Server(ThreadingHTTPServer):
        # HTTPServer.server_bind resolves the bind host by reverse DNS
        # before listening; where that lookup stalls (slow resolvers,
        # VPN DNS, some macOS hosts) the port sits bound-but-not-listening
        # and the probing below hangs. Bind without the lookup.
        def server_bind(self) -> None:
            socketserver.TCPServer.server_bind(self)
            self.server_name = "127.0.0.1"
            self.server_port = self.server_address[1]

    server = Server(("127.0.0.1", 0), Responder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        pages.clear()
        pages["/api/version"] = (
            b'{"name":"blazar","version":"0.34.4","blazar_version":"0.34.3"}'
        )
        check(
            "server version: the daemon's build, not the emulated API level",
            harness.server_version(base) == "0.34.3",
        )
        pages.clear()
        pages["/health"] = b'{"status":"ok","version":"0.1.0"}'
        check(
            "server version: an older daemon answering on /health",
            harness.server_version(base) == "0.1.0",
        )
        pages.clear()
        check(
            "server version: unknown when nothing names it",
            harness.server_version(base) == "unknown",
        )
    finally:
        server.shutdown()
        server.server_close()


def synthetic_run() -> tuple[list[dict], dict, dict[int, float]]:
    rows: list[dict] = []
    for level in (1, 2):
        rows += blocks(level, 30, "off", 100.0 * level)
        rows += blocks(level, 30, "auto", 101.0 * level)
        for run in range(30):
            rows.append(
                row(
                    "deep",
                    "a" if run % 2 else "b",
                    run,
                    level,
                    110.0 * level,
                    text=receipt(
                        "deep",
                        admission="green",
                        stages="first:90/20/9",
                        engine_ms=90,
                        accepted=True,
                    ),
                    request_mode="buffered",
                    ttft_ms=None,
                    completion_tokens=9,
                )
            )
    receipt_fields = {
        "run_key": "abc123",
        "harness_version": harness.HARNESS_VERSION,
        "blazar_version": "0.0.0-selftest",
        "model": "selftest-model",
        "request_mode": "mixed",
        "runs": 15,
        "warmup": 1,
        "seed": 7,
        "concurrency_ladder": [1, 2],
        "cases": ["a", "b"],
        "modes": list(harness.MODES),
        "release_gate_thresholds": dict(harness.RELEASE_LIMITS),
    }
    return rows, receipt_fields, {1: 30.0, 2: 20.0}


def test_outputs_and_charts(root: Path) -> None:
    rows, receipt_fields, walls = synthetic_run()
    out_dir = root / "run"
    receipt_fields["output_dir"] = str(out_dir)
    report = harness.judge(rows, receipt_fields, walls, 7)
    check(
        "report: every judgement is present",
        {
            "quality_gate",
            "release_gates",
            "economics",
            "recovery",
            "admission",
            "reliability",
            "level_totals",
            "level_throughput",
            "summaries",
            "charts",
        }
        <= set(report),
        str(sorted(report)),
    )
    check(
        "report: the deep regression fails the release gates",
        not report["release_gates"]["ok"] and report["quality_gate"]["ok"],
    )
    check(
        "report: level throughput",
        report["level_throughput"]["1"]
        == {
            "requests": 90,
            "wall_secs": 30.0,
            "req_per_s": 3.0,
            "completion_tok_per_s": 9.0,
        },
        str(report["level_throughput"]["1"]),
    )
    harness.write_outputs(out_dir, report, rows)
    for name in ("adaptive-report.json", "rows.jsonl", "summary.csv", "report.md"):
        check(f"outputs: {name} written", (out_dir / name).is_file())
    written = json.loads((out_dir / "adaptive-report.json").read_text())
    check(
        "outputs: JSON round-trips the report",
        written["release_gates"]["ok"] is False
        and written["receipt"]["run_key"] == "abc123",
    )
    header = (out_dir / "summary.csv").read_text().splitlines()[0]
    check(
        "outputs: CSV carries the new columns",
        {
            "latency_p99_ms",
            "normal_throughput_req_per_s",
            "calls_per_accepted",
            "escalated",
        }
        <= set(header.split(",")),
    )
    markdown = (out_dir / "report.md").read_text()
    for section in (
        "## Normal-request release gates (against off)",
        "## Compute economics (pooled over the ladder)",
        "## Recovery-eligible pairs (where off failed)",
        "## Admission verdicts, stage ledger and acceptance cross-check",
        "## Latency and throughput by level",
    ):
        check(f"markdown: {section}", section in markdown)
    check(
        "markdown: the recovery claim is honest",
        "cannot demonstrate recovery value" in markdown,
    )
    check(
        "markdown: the failed release gate is spelled out",
        "FAIL:" in markdown and "beyond the limit" in markdown,
    )
    check(
        "charts: written",
        {"adaptive-latency-vs-concurrency.svg", "adaptive-calls-per-accepted.svg"}
        <= set(report["charts"])
        and (out_dir / "charts" / "adaptive-latency-vs-concurrency.svg").is_file(),
        str(report["charts"]),
    )
    again = harness.judge(json.loads(json.dumps(rows)), receipt_fields, walls, 7)
    latency_chart = out_dir / "charts" / "adaptive-latency-vs-concurrency.svg"
    bench_charts.render_adaptive_charts(report, out_dir)
    first = latency_chart.read_text()
    bench_charts.render_adaptive_charts(again, out_dir)
    check(
        "charts: deterministic",
        again["charts"] == report["charts"] and first == latency_chart.read_text(),
    )
    no_ttft = dict(
        report,
        level_totals={
            key: {**value, "ttft_p95_ms": None}
            for key, value in report["level_totals"].items()
        },
    )
    check(
        "charts: a buffered run has no TTFT chart and drops a stale one",
        "adaptive-ttft-vs-concurrency.svg"
        not in bench_charts.render_adaptive_charts(no_ttft, out_dir)
        and not (out_dir / "charts" / "adaptive-ttft-vs-concurrency.svg").exists(),
    )
    (out_dir / "charts" / "adaptive-ttft-vs-concurrency.svg").write_text("<svg/>")
    written = bench_charts.render_adaptive_charts(no_ttft, out_dir)
    stale = out_dir / "charts" / "adaptive-ttft-vs-concurrency.svg"
    check(
        "charts: a stale TTFT chart is removed on the next render",
        not stale.exists() and "adaptive-ttft-vs-concurrency.svg" not in written,
        str(written),
    )


def test_rejudge_paths(root: Path) -> None:
    rows, receipt_fields, walls = synthetic_run()
    source = root / "finished"
    receipt_fields["output_dir"] = str(source)
    report = harness.judge(rows, receipt_fields, walls, 7)
    harness.write_outputs(source, report, rows)
    rejudged = root / "rejudged"
    code = harness.main(["--from-rows", str(source), "--output", str(rejudged)])
    again = json.loads((rejudged / "adaptive-report.json").read_text())
    check(
        "from-rows: re-judges without a server and keeps the verdict",
        code == 1
        and again["receipt"]["rejudged_from"] == str(source)
        and again["receipt"]["rejudged_harness_version"] == harness.HARNESS_VERSION
        and not again["release_gates"]["ok"],
    )
    check(
        "from-rows: no charts flag",
        harness.main(
            ["--from-rows", str(source), "--output", str(root / "plain"), "--no-charts"]
        )
        == 1
        and json.loads((root / "plain" / "adaptive-report.json").read_text())["charts"]
        == [],
    )

    old_rows = [
        {
            key: value
            for key, value in row.items()
            if key not in ("concurrency", "receipt_fields", "request_mode")
        }
        for row in rows
    ]
    legacy = root / "legacy"
    legacy.mkdir()
    (legacy / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old_rows))
    (legacy / "adaptive-report.json").write_text(
        json.dumps(
            {
                "receipt": {**receipt_fields, "request_mode": "stream"},
                "wall_secs_by_concurrency": {"1": 30.0, "2": 20.0},
            }
        )
    )
    loaded = harness.load_rows(legacy, {**receipt_fields, "request_mode": "stream"})
    check(
        "from-rows: rows that predate the stored fields are restored",
        len(loaded) == 180
        and [entry["concurrency"] for entry in loaded] == [1] * 90 + [2] * 90
        and loaded[0]["request_mode"] == "stream"
        and loaded[0]["receipt_fields"] is None
        and loaded[60]["receipt_fields"]["engine_ms"] == 90,
        str(loaded[60]),
    )
    check(
        "from-rows: restored rows classify",
        harness.classify_row(loaded[60]) == "normal"
        and harness.classify_row(
            row(
                "deep",
                "a",
                0,
                1,
                10.0,
                text=receipt("deep", route="direct>repair", calls=2),
            )
        )
        == "escalated"
        and len(harness.summarise_by_level(loaded)) == 12,
    )

    key = harness.run_key({"a": 1, "b": [1, 2]})
    check(
        "run key: stable and sensitive",
        key == harness.run_key({"b": [1, 2], "a": 1})
        and key != harness.run_key({"a": 1, "b": [1, 3]})
        and len(key) == 16,
    )
    artefacts = root / "artefacts"
    (artefacts / "2026-01-01-run").mkdir(parents=True)
    (artefacts / "2026-01-01-run" / "adaptive-report.json").write_text(
        json.dumps({"receipt": {"run_key": key}})
    )
    (artefacts / "broken").mkdir()
    (artefacts / "broken" / "adaptive-report.json").write_text("{not json")
    found = harness.find_reusable(artefacts, key)
    check(
        "reuse: a finished run with the same key is found",
        found is not None and found.name == "2026-01-01-run",
        str(found),
    )
    check(
        "reuse: another key finds nothing",
        harness.find_reusable(artefacts, "0" * 16) is None,
    )


def test_integrity_and_reliability() -> None:
    rows = blocks(1, 6, "off", 100.0) + blocks(1, 6, "auto", 100.0)
    for index in range(3):
        rows[6 + index]["receipt"] = receipt("deep")
        rows[6 + index]["receipt_fields"] = harness.parse_receipt(receipt("deep"))
    reliability = harness.reliability_summary(rows)
    check(
        "reliability: pin mismatches are counted and named",
        reliability["auto"]["pin_mismatches"] == 3
        and reliability["auto"]["verdict"] == "mode pin not honoured"
        and reliability["off"]["verdict"] == "baseline",
        str(reliability["auto"]),
    )
    clean = harness.reliability_summary(
        blocks(1, 6, "off", 1.0) + blocks(1, 6, "auto", 1.0)
    )
    check(
        "reliability: an equal error count is ok",
        clean["auto"]["verdict"] == "ok" and clean["auto"]["pin_mismatches"] == 0,
    )


def main() -> int:
    test_receipt_parsing()
    test_classification()
    test_quantiles_and_rates()
    test_economics()
    test_summary()
    test_release_verdicts()
    test_release_gate_is_paired()
    test_recovery()
    test_admission_summary()
    test_stats_delta()
    test_server_version()
    test_integrity_and_reliability()
    with tempfile.TemporaryDirectory(prefix="blazar-adaptive-selftest-") as tmp:
        root = Path(tmp)
        test_outputs_and_charts(root)
        test_rejudge_paths(root)
    print()
    print(
        "bench_adaptive selftest: PASS"
        if not failures
        else f"bench_adaptive selftest: {len(failures)} FAIL"
    )
    for name in failures:
        print(f"  - {name}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
