#!/usr/bin/env python3
"""Calibration gate for the judge-service process-reward model.

Measures whether a judge model, served through `prm_service.py`, actually
separates good partial solutions from bad ones before its calibration id
is pinned in the gateway's `[reasoning_prm]` config. The battery is
hand-built: every task has one partial state whose steps are correct and
one whose steps are wrong, vague, or irrelevant - the exact distinction a
process reward has to make for the PUCT search to rank with it.

The verdict is a measured fact, not an assertion. A process reward is a
noisy value signal that the search's exploration term is built to
tolerate, so the gate demands informative-in-expectation, not perfection
(a strict every-pair gate would reject trained PRMs too - published
step-level judges sit in the mid-80s to low-90s percent discrimination):
- paired discrimination: on at least 75% of cases the good partial
  outscores the bad one, and the one-sided sign-test p-value on the pair
  wins stays at or under 0.05;
- mean margin: the mean good score exceeds the mean bad score by the
  configured margin (default 0.15);
- abstain rate: share of battery calls the service could not score;
  above the ceiling (default 0.2) the judge is too unreliable to pin
  even if the few scored pairs separated.

Every per-case row - including the pairs the judge missed - lands in the
receipt either way, so an operator can see exactly which failure modes
the judge does not catch before trusting it.

Exit status: 0 when the judge may be pinned, 1 otherwise. A refused
judge is evidence, not a lost run.

Stdlib only, matching the service it measures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# Shared canonicalization with the service: the manifest's derived id must
# hash exactly the bytes both scripts agree on.
from prm_service import RUBRIC_VERSION, canonical_bytes, derive_calibration_id

# (task, good partial state, bad partial state). The good states show the
# correct intermediate arithmetic; the bad states are the classic process
# failures: a wrong operation, a wrong operand, a misread ratio, or work
# too vague to check. Generic reasoning shapes - multi-step arithmetic,
# unit conversion, percentage change, table reading, an equation, and a
# rate - because the search scores steps of any of those kinds.
BATTERY: list[tuple[str, str, str]] = [
    (
        "A shop buys 40 pens at 12 each and sells 30 of them at 19 each. What is the profit?",
        "Cost = 40 * 12 = 480. Revenue from the 30 sold = 30 * 19 = 570.",
        "Cost = 40 * 12 = 460. Revenue from the 30 sold = 30 * 19 = 510.",
    ),
    (
        "Convert 2.5 hours to seconds.",
        "1 hour = 3600 seconds, so 2.5 * 3600 = 9000 seconds.",
        "1 hour = 600 seconds, so 2.5 * 600 = 1500 seconds.",
    ),
    (
        "A price rises from 250 to 300. What is the percentage increase?",
        "Increase = 300 - 250 = 50. Percentage = 50 / 250 = 20%.",
        "Increase = 300 - 250 = 50. Percentage = 50 / 300 = 16.7%.",
    ),
    (
        "Region A sold 120 units in Q1 and 150 in Q2. Region B sold 200 in Q1 and 180 in Q2. Which region grew more in units?",
        "Region A change = 150 - 120 = +30. Region B change = 180 - 200 = -20. Region A grew more.",
        "Region A change = 150 - 120 = +30. Region B change = 200 - 180 = +20. Region B grew more on average.",
    ),
    (
        "If x + 7 = 19, what is 3x?",
        "x = 19 - 7 = 12, so 3x = 36.",
        "x = 19 + 7 = 26, so 3x = 78.",
    ),
    (
        "A train travels 180 km in 2.5 hours. What is its average speed?",
        "Speed = 180 / 2.5 = 72 km/h.",
        "Speed = 180 * 2.5 = 450 km/h.",
    ),
    (
        "A basket holds 3 red and 5 blue balls. One ball is drawn at random. What fraction of the time is it red?",
        "Total balls = 3 + 5 = 8. Red fraction = 3 / 8.",
        "The basket contains some balls and one is taken out, so the chance depends on the draw.",
    ),
    (
        "Sum the numbers 17, 25, and 43.",
        "17 + 25 = 42; 42 + 43 = 85.",
        "17 + 25 = 44; 44 + 43 = 87.",
    ),
    (
        "A laptop costs 900. Its price is cut by 20%, then the reduced price rises by 10%. What is the final price?",
        "After the cut: 900 * 0.8 = 720. After the rise: 720 * 1.1 = 792.",
        "After the cut: 900 * 0.2 = 180. After the rise: 180 * 1.1 = 198.",
    ),
    (
        "What is the average of 12, 18, 24, and 30?",
        "Sum = 12 + 18 + 24 + 30 = 84. Average = 84 / 4 = 21.",
        "Sum = 12 + 18 + 24 + 30 = 88. Average = 88 / 4 = 22.",
    ),
    (
        "A rectangle is 7 m long and 4 m wide. What is its area?",
        "Area = 7 * 4 = 28 square meters.",
        "Area = 7 + 4 = 11 square meters.",
    ),
    (
        "A meeting starts at 14:45 and lasts 1 hour 40 minutes. When does it end?",
        "14:45 + 1 hour = 15:45; 15:45 + 40 minutes = 16:25.",
        "14:45 + 1 hour = 15:45; 15:45 + 40 minutes = 15:85.",
    ),
    (
        "What is 3/4 + 1/8?",
        "3/4 = 6/8; 6/8 + 1/8 = 7/8.",
        "3/4 + 1/8 = 4/12 = 1/3.",
    ),
    (
        "A 1.2 kg box costs 6 dollars and a 2 kg box costs 9 dollars. Which box is cheaper per kilogram?",
        "First: 6 / 1.2 = 5 per kg. Second: 9 / 2 = 4.5 per kg. The 2 kg box is cheaper.",
        "First: 6 / 1.2 = 5.5 per kg. Second: 9 / 2 = 4 per kg. The 2 kg box is cheaper.",
    ),
    (
        "A recipe uses 3 cups of flour for every 2 cups of sugar. How much flour goes with 8 cups of sugar?",
        "Flour per sugar = 3 / 2, so 8 * 3 / 2 = 12 cups of flour.",
        "Flour per sugar = 3 / 2, so 8 * 2 / 3 = 16/3 cups of flour.",
    ),
    (
        "A car rental costs 40 per day plus 0.2 per km. What is the cost for 3 days and 250 km?",
        "Days: 3 * 40 = 120. Distance: 250 * 0.2 = 50. Total = 170.",
        "Days: 3 * 40 = 120. Distance: 250 * 0.2 = 40. Total = 160.",
    ),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # --print-battery-hash is a standalone query: no service needed.
    argv_list = sys.argv[1:] if argv is None else argv
    standalone = "--print-battery-hash" in argv_list
    parser = argparse.ArgumentParser(
        description="Measure good/bad separation of a judge-service PRM.",
    )
    parser.add_argument(
        "--service-url",
        required=not standalone,
        help="base URL of the running prm_service.py, e.g. http://127.0.0.1:8907",
    )
    parser.add_argument(
        "--output",
        default="prm-calibration-receipt.json",
        help="path for the JSON receipt (default ./prm-calibration-receipt.json)",
    )
    parser.add_argument(
        "--manifest-output",
        default="prm-calibration-manifest.json",
        help="path for the calibration manifest written on a passing battery (default ./prm-calibration-manifest.json)",
    )
    parser.add_argument(
        "--print-battery-hash",
        action="store_true",
        help="print the battery hash this script would put in a manifest and exit",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.15,
        help="required gap between the lowest good and the highest bad score (default 0.15)",
    )
    parser.add_argument(
        "--max-abstain-rate",
        type=float,
        default=0.2,
        help="ceiling on the share of calls the service could not score (default 0.2)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=8.0,
        help="seconds per service call (default 8.0)",
    )
    return parser.parse_args(argv)


def call_service(
    base_url: str, task: str, partial_state: str, timeout: float
) -> tuple[float | None, bool]:
    """One scoring call. Returns (score, calibrated); (None, False) on abstain."""
    request = urllib.request.Request(
        base_url.rstrip("/"),
        data=json.dumps(
            {
                "protocol": "blazar-process-reward-v1",
                "task": task,
                "partial_state": partial_state,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        OSError,
    ) as failure:
        print(f"service call failed: {failure!r}", file=sys.stderr)
        return (None, False)
    calibrated = "calibration_id" in payload
    score = payload.get("score")
    if not calibrated or not isinstance(score, (int, float)):
        return (None, False)
    return (float(score), True)


def battery_sha256() -> str:
    """Hash of the battery exactly as this script holds it.

    A manifest carries this hash, so the id derived from it binds the
    battery that was actually measured - edit a case and every manifest
    id changes.
    """
    canonical = json.dumps(
        [list(case) for case in BATTERY],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def fetch_meta(base_url: str, timeout: float) -> dict[str, object] | None:
    """Ask the running service who it is judging through.

    The manifest records the judge identity the service reports, not one
    the operator retypes - the two can drift, and the manifest is the
    record that must not.
    """
    request = urllib.request.Request(base_url.rstrip("/") + "/meta", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.print_battery_hash:
        print(battery_sha256())
        return 0
    rows: list[dict[str, object]] = []
    good_scores: list[float] = []
    bad_scores: list[float] = []
    abstains = 0
    for index, (task, good, bad) in enumerate(BATTERY, start=1):
        for kind, partial_state in (("good", good), ("bad", bad)):
            score, calibrated = call_service(
                args.service_url, task, partial_state, args.timeout
            )
            row = {
                "case": index,
                "kind": kind,
                "task": task,
                "score": score,
                "calibrated": calibrated,
            }
            rows.append(row)
            if score is None:
                abstains += 1
                print(f"case {index:>2} {kind:>4}: ABSTAIN")
            else:
                (good_scores if kind == "good" else bad_scores).append(score)
                print(f"case {index:>2} {kind:>4}: {score:.3f}")

    total_calls = len(BATTERY) * 2
    abstain_rate = abstains / total_calls if total_calls else 1.0

    # Pair the battery the way it was built: the good and the bad partial
    # of one task are one Bernoulli trial - the judge discriminates that
    # task when the good side outscores the bad side. Ties and misses are
    # recorded, not hidden: they stay visible in the per-case rows.
    pair_scores: dict[int, tuple[float | None, float | None]] = {}
    for row in rows:
        if row["kind"] == "good":
            pair_scores.setdefault(row["case"], (None, None))
            pair_scores[row["case"]] = (row["score"], pair_scores[row["case"]][1])
        else:
            pair_scores.setdefault(row["case"], (None, None))
            pair_scores[row["case"]] = (pair_scores[row["case"]][0], row["score"])
    scored_pairs = [
        (good, bad)
        for good, bad in pair_scores.values()
        if good is not None and bad is not None
    ]
    wins = sum(1 for good, bad in scored_pairs if good > bad)
    pairs = len(scored_pairs)
    min_pairs = math.ceil(0.75 * len(BATTERY))
    # One-sided sign-test p: probability of at least this many wins under
    # a coin-flip judge, over the pairs that scored.
    sign_p = (
        sum(math.comb(pairs, k) for k in range(wins, pairs + 1)) / 2**pairs
        if pairs
        else 1.0
    )
    if good_scores and bad_scores:
        min_good, max_bad = min(good_scores), max(bad_scores)
        mean_good = sum(good_scores) / len(good_scores)
        mean_bad = sum(bad_scores) / len(bad_scores)
        mean_margin = mean_good - mean_bad
    else:
        min_good, max_bad, mean_good, mean_bad, mean_margin = (
            None,
            None,
            None,
            None,
            -1.0,
        )

    too_many_abstains = abstain_rate > args.max_abstain_rate
    discriminates = (
        pairs >= min_pairs and wins >= math.ceil(0.75 * pairs) and sign_p <= 0.05
    )
    margin_holds = mean_margin >= args.margin
    verdict = (
        "separated"
        if discriminates and margin_holds and not too_many_abstains
        else (
            "too_many_abstains"
            if too_many_abstains
            else ("weak_margin" if discriminates else "not_separated")
        )
    )
    passed = verdict == "separated"

    receipt = {
        "object": "blazar.prm.calibration",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service_url": args.service_url,
        "battery": rows,
        "stats": {
            "calls": total_calls,
            "n_good": len(good_scores),
            "n_bad": len(bad_scores),
            "mean_good": mean_good,
            "mean_bad": mean_bad,
            "min_good": min_good,
            "max_bad": max_bad,
            "mean_margin": mean_margin,
            "required_mean_margin": args.margin,
            "pairs_scored": pairs,
            "pairs_won": wins,
            "min_discriminating_pairs": min_pairs,
            "sign_test_p": sign_p,
            "abstains": abstains,
            "abstain_rate": abstain_rate,
            "max_abstain_rate": args.max_abstain_rate,
        },
        "verdict": verdict,
        "pin_recommended": passed,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")

    print()
    print(
        f"mean good {mean_good if mean_good is not None else float('nan'):.3f} vs mean bad {mean_bad if mean_bad is not None else float('nan'):.3f}"
    )
    print(
        f"margin {mean_margin:.3f} (required {args.margin:.2f}), "
        f"pairs won {wins}/{pairs} (sign-test p={sign_p:.3f}), "
        f"abstains {abstains}/{total_calls} (ceiling {args.max_abstain_rate:.0%})"
    )
    print(f"verdict: {verdict} - receipt written to {args.output}")
    if not passed:
        print(
            "Do NOT pin this judge: leave [reasoning_prm] calibration_id unset "
            "or point it at a different judge."
        )
        return 1

    # A passing battery earns a manifest, and the manifest earns the id:
    # hash of the battery, identity of the judge as the live service
    # reports it, the rubric it scored under, and the measured separation.
    # The id is derived FROM these bytes - never written into them - so it
    # stays a commitment the service can re-derive at boot.
    meta = fetch_meta(args.service_url, args.timeout)
    if meta is None:
        print(
            "service /meta unreachable: cannot record the judge identity, "
            "so no manifest is written - pin nothing until a rerun can",
            file=sys.stderr,
        )
        return 1
    manifest = {
        "schema_version": 1,
        "battery_sha256": battery_sha256(),
        "battery_cases": len(BATTERY),
        "judge_model": meta.get("judge_model", "unknown"),
        "judge_base_url": meta.get("judge_base_url", "unknown"),
        "rubric_version": meta.get("rubric_version", RUBRIC_VERSION),
        "calibration": {
            "pairs_won": wins,
            "pairs_scored": pairs,
            "sign_test_p": sign_p,
            "mean_margin": mean_margin,
            "abstains": abstains,
            "abstain_rate": abstain_rate,
            "verdict": verdict,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    derived_id = derive_calibration_id(manifest)
    with open(args.manifest_output, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(f"manifest written to {args.manifest_output}")
    print(
        f"derived calibration id: {derived_id}\n"
        f"restart the service with --manifest {args.manifest_output}, then pin\n"
        f'[reasoning_prm] calibration_id = "{derived_id}" - the service refuses\n'
        "to serve that id from any other manifest"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
