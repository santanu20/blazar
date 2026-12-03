#!/usr/bin/env python3
"""Judge-service process-reward model for the adaptive reasoning search.

Speaks the gateway's `blazar-process-reward-v1` protocol: a POST body of
{protocol, task, partial_state} is answered with
{score, uncertainty, calibration_id}. The score comes from a judge model
reached over any OpenAI-compatible chat endpoint under a strict rubric
prompt; every failure abstains (score 0.5, uncertainty 1.0, and NO
calibration_id), which the gateway treats as an uncalibrated estimate that
never influences search decisions.

Deployment rules the design encodes:
- The judge model must differ from the generator the search expands. The
  gateway's process-reward contract rejects self-judging: a model scoring
  its own drafts is a confidence signal, not a verifier.
- The calibration id is EARNED, not asserted. A calibrated service boots
  with `--manifest <path>` pointing at the manifest `prm_calibrate.py`
  wrote after a passing battery run; the id it echoes is the SHA-256 of
  that manifest's canonical bytes, so the id binds the judge identity, the
  battery it passed, the rubric version, and the measured separation
  stats. A free-form `--calibration-id` may still boot the service for the
  calibration pass itself (the battery needs a live service), but it is
  logged as unverified - pin such an id only for that first measurement,
  never in the gateway. When both flags are given they must agree or the
  service refuses to start.
- Pin the derived id in the gateway's `[reasoning_prm] calibration_id`;
  the gateway's pin check is what turns these scores into calibrated
  search values.
- Pin the id only after `prm_calibrate.py` shows the judge separates good
  from bad partial steps. An unpinnable judge is an honest refusal, not a
  degraded score source.

Service hardening the protocol rides on:
- strict request validation (wrong shape is a 400/422, never a silent
  guess), a 1 MiB body cap (413), bounded concurrency with a 503 when
  saturated, `/healthz` and `/readyz` (ready only with a verified manifest
  and a judge that answered the boot probe), and an optional bearer token
  for scoring clients;
- `--self-test` boots the whole stack against an in-process fake judge and
  asserts every status path, so the contract is testable without a model.

Stdlib only: the service runs wherever the gateway runs, with no Python
package dependencies to install or vendor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = "blazar-process-reward-v1"


class LookuplessServer(ThreadingHTTPServer):
    # HTTPServer.server_bind resolves the bind host by reverse DNS
    # before listening; where that lookup stalls (slow resolvers, VPN
    # DNS, some macOS hosts) the port sits bound-but-not-listening and
    # every judge call hangs. Nothing here reads server_name, so bind
    # without the lookup.
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = self.server_address[1]


# Bumped whenever RUBRIC below changes in a way that re-calibration should
# be demanded for: the manifest carries it, so a new rubric produces a new
# calibration id and old pins stop matching.
RUBRIC_VERSION = 2

# Caps mirrored from the gateway adapter (HttpProcessRewardModel): a task
# or state larger than the adapter would send is truncated here too, so
# the judge prompt stays bounded regardless of what arrives.
MAX_TASK_CHARS = 8_192
MAX_STATE_CHARS = 16_384

# Request-side caps the service enforces on its own body.
MAX_BODY_BYTES = 1_048_576

RUBRIC = """You are a process-reward judge. Recompute every arithmetic claim in the partial solution yourself, then score it against the task.

Task: {task}

Partial solution:
{state}

Check each step: recompute the operations and compare them with what is written. Score 1.0 when every checked step is correct and moves toward the answer. Score 0.5 when the work is vague, neutral, or off-track. Score 0.0 when any recomputed step disagrees with the written one, or the work is irrelevant or empty.
Return ONLY a JSON object: {{"score": <number 0..1>, "confidence": <number 0..1>}}"""

# Manifest keys a calibration manifest must carry; types after the pipe.
MANIFEST_SCHEMA: dict[str, str] = {
    "schema_version": "int",
    "battery_sha256": "str",
    "battery_cases": "int",
    "judge_model": "str",
    "judge_base_url": "str",
    "rubric_version": "int",
    "calibration": "dict",
    "generated_at": "str",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # --self-test boots its own fake judge and service: it must not demand
    # the serving flags.
    argv_list = sys.argv[1:] if argv is None else argv
    standalone = "--self-test" in argv_list
    parser = argparse.ArgumentParser(
        description="Serve blazar-process-reward-v1 scores from a judge model.",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="listen host (default 127.0.0.1)"
    )
    parser.add_argument(
        "--port",
        type=int,
        required=not standalone,
        help="listen port",
    )
    parser.add_argument(
        "--judge-base-url",
        required=not standalone,
        help="base URL of the OpenAI-compatible judge endpoint, e.g. http://127.0.0.1:11598/v1",
    )
    parser.add_argument(
        "--judge-model",
        required=not standalone,
        help="judge model name as the endpoint knows it; must differ from the generator",
    )
    parser.add_argument(
        "--calibration-id",
        default="",
        help="id echoed on scored responses; only honest as the provisional id of a calibration pass - a pinned service boots with --manifest instead",
    )
    parser.add_argument(
        "--manifest",
        default="",
        help="path to the calibration manifest prm_calibrate.py wrote; the echoed id becomes its derived hash (must agree with --calibration-id when both are given)",
    )
    parser.add_argument(
        "--api-key-env",
        default="",
        help="optional environment variable holding a bearer token for the judge endpoint",
    )
    parser.add_argument(
        "--serve-api-key-env",
        default="",
        help="optional environment variable holding a bearer token scoring clients must present",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=8,
        help="concurrent scoring requests allowed before answering 503 (default 8)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="seconds to wait for one judge round (default 5.0)",
    )
    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=2048,
        help="output cap for one judge round (default 2048; reasoning models spend it before the verdict)",
    )
    parser.add_argument(
        "--judge-no-think",
        dest="judge_no_think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="send enable_thinking=false to the judge (default; llama.cpp chat-template kwarg, harmless to OpenAI endpoints that ignore unknown fields is NOT guaranteed - disable with --no-judge-no-think if the endpoint rejects it)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="send one smoke request to the judge endpoint and exit, instead of serving",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="boot against an in-process fake judge, assert every status path, and exit",
    )
    return parser.parse_args(argv)


def log(event: str, **fields: object) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{stamp}] {event} {detail}", file=sys.stderr, flush=True)


def canonical_bytes(document: dict[str, object]) -> bytes:
    """One stable serialization: sorted keys, no spaces, UTF-8.

    The calibration id is the hash of exactly these bytes, so both the
    service and the calibrator must agree on them.
    """
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def derive_calibration_id(manifest: dict[str, object]) -> str:
    # Dash, not colon: the gateway's calibration_id pin accepts ASCII
    # letters, digits, underscore, dash and dot - the id format is part
    # of the pin contract, so it must stay pin-able.
    return "sha256-" + hashlib.sha256(canonical_bytes(manifest)).hexdigest()[:12]


def load_manifest(path: str) -> dict[str, object]:
    """Read a calibration manifest and validate its schema.

    Raises ValueError with a human reason when the file is missing, not
    JSON, or does not carry the fields a manifest must carry.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except OSError as failure:
        raise ValueError(f"manifest unreadable: {failure}") from failure
    except json.JSONDecodeError as failure:
        raise ValueError(f"manifest is not JSON: {failure}") from failure
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    for key, kind in MANIFEST_SCHEMA.items():
        if key not in manifest:
            raise ValueError(f"manifest missing key: {key}")
        if kind == "int" and not isinstance(manifest[key], int):
            raise ValueError(f"manifest key {key} must be an integer")
        if kind == "str" and not isinstance(manifest[key], str):
            raise ValueError(f"manifest key {key} must be a string")
        if kind == "dict" and not isinstance(manifest[key], dict):
            raise ValueError(f"manifest key {key} must be an object")
    calibration = manifest["calibration"]
    if calibration.get("verdict") != "separated":
        raise ValueError(
            f"manifest calibration verdict is {calibration.get('verdict')!r}; only a passing battery earns an id"
        )
    return manifest


class JudgeClient:
    """One judge round: rubric prompt in, parsed score out, abstain on anything else."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.endpoint = args.judge_base_url.rstrip("/") + "/chat/completions"
        self.model = args.judge_model
        self.timeout = args.timeout
        self.max_tokens = args.judge_max_tokens
        self.no_think = args.judge_no_think
        self.token = ""
        if args.api_key_env:
            self.token = os.environ.get(args.api_key_env, "")

    def score(self, task: str, partial_state: str) -> tuple[float, float, str]:
        """Return (score, uncertainty, calibration_id); the id is empty on abstain."""
        prompt = RUBRIC.format(
            task=task[:MAX_TASK_CHARS],
            state=partial_state[:MAX_STATE_CHARS],
        )
        body: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            OSError,
        ) as failure:
            log("judge_round_failed", reason=repr(failure))
            return (0.5, 1.0, "")
        content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        score, confidence = extract_score(str(content))
        if score is None:
            log("judge_output_unparseable", content_head=str(content)[:120])
            return (0.5, 1.0, "")
        return (score, 1.0 - confidence, "calibrated")


def extract_score(content: str) -> tuple[float | None, float]:
    """Pull {score, confidence} out of the judge reply.

    Tolerates code fences and prose around the object: the first balanced
    {...} block is the candidate. A verdict without a confidence is not a
    verdict: the judge was asked for both, and a missing confidence is
    rejected rather than defaulted to 0.5 - an unconfident judge must
    abstain where the caller can see it, not pass a mid guess through.
    Returns (None, 0) when nothing parses or confidence is missing.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").lstrip("json").strip()
    start = text.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    score = parsed.get("score")
                    confidence = parsed.get("confidence")
                    if (
                        isinstance(score, (int, float))
                        and isinstance(confidence, (int, float))
                        and not isinstance(score, bool)
                        and not isinstance(confidence, bool)
                    ):
                        clamp = lambda value: max(0.0, min(1.0, float(value)))  # noqa: E731
                        return (clamp(score), clamp(confidence))
                    if isinstance(score, (int, float)) and not isinstance(score, bool):
                        log(
                            "judge_confidence_missing",
                            content_head=content[:120],
                        )
                    break
        start = text.find("{", start + 1)
    return (None, 0.0)


class ServiceState:
    """Everything the handlers share, set once at boot.

    manifest_verified marks a service whose calibration id was derived
    from a passing manifest rather than asserted by the operator - the
    difference /readyz reports and the boot log states.
    """

    def __init__(
        self,
        judge: JudgeClient,
        calibration_id: str,
        manifest_verified: bool,
        judge_ready: bool,
        serve_token: str,
        permits: threading.BoundedSemaphore,
    ) -> None:
        self.judge = judge
        self.calibration_id = calibration_id
        self.manifest_verified = manifest_verified
        self.judge_ready = judge_ready
        self.serve_token = serve_token
        self.permits = permits
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")


class RewardHandler(BaseHTTPRequestHandler):
    state: ServiceState

    # -- request plumbing ---------------------------------------------------

    def do_POST(self) -> None:
        if self.state.serve_token and self.headers.get("Authorization") != (
            f"Bearer {self.state.serve_token}"
        ):
            self.reply(401, {"error": "missing or wrong bearer token"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.reply(400, {"error": "Content-Length is not a number"})
            return
        if length > MAX_BODY_BYTES:
            # Drain (bounded) before answering: a rejection the client
            # cannot finish sending turns into a reset on its side instead
            # of a readable 413. Past the drain bound the connection is
            # not worth keeping - close it.
            drained = 0
            while drained < min(length, MAX_BODY_BYTES * 8):
                chunk = self.rfile.read(min(65_536, length - drained))
                if not chunk:
                    break
                drained += len(chunk)
            self.close_connection = drained < length
            self.reply(413, {"error": f"body over {MAX_BODY_BYTES} bytes"})
            return
        try:
            raw = self.rfile.read(length) if length else b""
            request = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            self.reply(400, {"error": "request body is not JSON"})
            return
        if not isinstance(request, dict):
            self.reply(400, {"error": "request body must be a JSON object"})
            return
        if request.get("protocol") != PROTOCOL:
            self.reply(400, {"error": f"expected protocol {PROTOCOL}"})
            return
        unknown = sorted(set(request) - {"protocol", "task", "partial_state"})
        if unknown:
            self.reply(400, {"error": f"unknown fields: {', '.join(unknown)}"})
            return
        if "task" not in request or "partial_state" not in request:
            self.reply(422, {"error": "task and partial_state are required"})
            return
        if not isinstance(request["task"], str) or not isinstance(
            request["partial_state"], str
        ):
            self.reply(422, {"error": "task and partial_state must be strings"})
            return

        if not self.state.permits.acquire(blocking=False):
            self.reply(
                503,
                {"error": "saturated: too many concurrent scoring requests"},
            )
            return
        try:
            self.score(request["task"], request["partial_state"])
        finally:
            self.state.permits.release()

    def do_GET(self) -> None:
        path = self.path.rstrip("/")
        if path == "/healthz":
            self.reply(200, {"status": "ok", "started_at": self.state.started_at})
        elif path == "/readyz":
            reasons: list[str] = []
            if not self.state.manifest_verified:
                reasons.append("calibration id not derived from a manifest")
            if not self.state.judge_ready:
                reasons.append("judge did not answer the boot probe")
            self.reply(
                200,
                {
                    "ready": not reasons,
                    "reasons": reasons,
                    "calibration_id": self.state.calibration_id,
                },
            )
        elif path == "/meta":
            self.reply(
                200,
                {
                    "protocol": PROTOCOL,
                    "judge_model": self.state.judge.model,
                    "judge_base_url": self.state.judge.endpoint,
                    "rubric_version": RUBRIC_VERSION,
                    "calibration_id": self.state.calibration_id,
                    "manifest_verified": self.state.manifest_verified,
                },
            )
        else:
            self.reply(404, {"error": f"no route {self.path}"})

    # -- scoring ------------------------------------------------------------

    def score(self, task: str, partial_state: str) -> None:
        began = time.monotonic()
        score, uncertainty, marker = self.state.judge.score(task, partial_state)
        calibrated = marker == "calibrated"
        log(
            "reward",
            verdict="scored" if calibrated else "abstain",
            score=f"{score:.3f}",
            elapsed_ms=int((time.monotonic() - began) * 1000),
            task_head=task[:48],
        )
        self.reply(
            200,
            {
                "score": score,
                "uncertainty": uncertainty,
                **({"calibration_id": self.state.calibration_id} if calibrated else {}),
            },
        )

    def reply(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            # The caller hung up while the judge recomputed - the gateway
            # bounds every evaluation (reasoning_prm.timeout_ms caps at 5s)
            # and drops the connection instead of waiting. A thread-local
            # write error must not read as a service failure.
            log(
                "client_gone",
                status=status,
                note="caller closed before the reply landed (bounded timeout)",
            )

    def log_message(self, format: str, *args: object) -> None:
        # Quiet the default access log; `log()` above carries the events.
        return


def boot_state(args: argparse.Namespace) -> tuple[ServiceState, ThreadingHTTPServer]:
    """Resolve the calibration id, probe the judge, and bind the server.

    Exits with status 2 on a manifest that does not earn its id: a wrong
    --calibration-id/--manifest combination or a manifest whose battery
    did not pass. Refusing to serve beats serving scores nobody should
    pin.
    """
    calibration_id = args.calibration_id
    manifest_verified = False
    if args.manifest:
        try:
            manifest = load_manifest(args.manifest)
        except ValueError as failure:
            log("manifest_rejected", path=args.manifest, reason=str(failure))
            raise SystemExit(2) from failure
        derived = derive_calibration_id(manifest)
        if args.calibration_id and args.calibration_id != derived:
            log(
                "calibration_id_mismatch",
                given=args.calibration_id,
                derived=derived,
                hint="pin the derived id, or drop --calibration-id and let the manifest decide",
            )
            raise SystemExit(2)
        calibration_id = derived
        manifest_verified = True
        log(
            "manifest_bound",
            path=args.manifest,
            calibration_id=derived,
            battery_sha256=str(manifest.get("battery_sha256"))[:16],
            rubric_version=manifest.get("rubric_version"),
        )
    elif args.calibration_id:
        log(
            "calibration_id_unverified",
            calibration_id=args.calibration_id,
            hint="provisional boot for the calibration pass - restart with --manifest before pinning",
        )
    else:
        log(
            "startup_refused",
            reason="no calibration id: pass --manifest (calibrated) or --calibration-id (provisional)",
        )
        raise SystemExit(2)

    judge = JudgeClient(args)
    # Boot probe: the judge answers one cheap round or readyz stays false.
    probe_score, _probe_uncertainty, probe_marker = judge.score(
        "Sum the numbers 17, 25, and 43.",
        "17 + 25 = 42; 42 + 43 = 85.",
    )
    judge_ready = probe_marker == "calibrated"
    if not judge_ready:
        log("boot_probe_abstained", probe_score=probe_score)

    if args.serve_api_key_env:
        serve_token = os.environ.get(args.serve_api_key_env, "")
        if not serve_token:
            log(
                "startup_refused",
                reason=f"{args.serve_api_key_env} is empty; refusing to enforce an empty token",
            )
            raise SystemExit(2)
    else:
        serve_token = ""

    state = ServiceState(
        judge=judge,
        calibration_id=calibration_id,
        manifest_verified=manifest_verified,
        judge_ready=judge_ready,
        serve_token=serve_token,
        permits=threading.BoundedSemaphore(args.max_concurrency),
    )
    server = LookuplessServer((args.host, args.port), RewardHandler)
    RewardHandler.state = state
    return state, server


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    judge = JudgeClient(args)
    if args.probe:
        score, uncertainty, marker = judge.score(
            "Sum the numbers 17, 25, and 43.",
            "17 + 25 = 42; 42 + 43 = 85.",
        )
        print(
            json.dumps(
                {
                    "probe": "scored" if marker else "abstain",
                    "score": score,
                    "uncertainty": uncertainty,
                    "judge_model": args.judge_model,
                }
            )
        )
        return 0 if marker == "calibrated" else 1

    _state, server = boot_state(args)
    log(
        "serving",
        host=args.host,
        port=server.server_address[1],
        judge_model=args.judge_model,
        calibration_id=_state.calibration_id,
        manifest_verified=_state.manifest_verified,
        max_concurrency=args.max_concurrency,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


# -- self-test ---------------------------------------------------------------


class FakeJudgeHandler(BaseHTTPRequestHandler):
    """Scripted OpenAI-compatible endpoint: one reply queue, drainable to fail.

    Replies are popped per request; an empty queue answers 500 so the
    judge-failure path is exercised too.
    """

    replies: list[str]
    delay_seconds: float = 0.0

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if not self.replies:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        content = self.replies.pop(0)
        payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode(
            "utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def http_request(
    url: str,
    body: bytes | None,
    method: str = "POST",
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, object] | None]:
    """Fire one request and return (status, parsed-JSON-or-None)."""
    request = urllib.request.Request(
        url, data=body, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return (
                response.status,
                json.loads(raw.decode("utf-8")) if raw else None,
            )
    except urllib.error.HTTPError as failure:
        raw = failure.read()
        return (
            failure.code,
            json.loads(raw.decode("utf-8")) if raw else None,
        )


def self_test() -> int:
    """Deterministic contract test: fake judge, real service, status asserts.

    Covers: manifest binding (derive + agree + mismatch refuse + failed
    battery refuse), strict validation (oversized, non-JSON, non-object,
    wrong protocol, unknown field, missing field, wrong type), the auth
    gate, saturation 503, judge-side abstains (unparseable reply, missing
    confidence, judge down), and the /healthz /readyz /meta routes.
    Exit 0 when every expectation holds.
    """
    from tempfile import TemporaryDirectory

    failures: list[str] = []

    def expect(label: str, got: object, want: object) -> None:
        if got != want:
            failures.append(f"{label}: got {got!r}, want {want!r}")
            print(f"FAIL {label}: got {got!r}, want {want!r}")
        else:
            print(f"ok   {label}")

    manifest = {
        "schema_version": 1,
        "battery_sha256": "a" * 64,
        "battery_cases": 16,
        "judge_model": "fake-judge",
        "judge_base_url": "http://127.0.0.1:9/v1",
        "rubric_version": RUBRIC_VERSION,
        "calibration": {
            "pairs_won": 13,
            "pairs_scored": 16,
            "verdict": "separated",
        },
        "generated_at": "2026-01-01T00:00:00+00:00",
    }

    # -- manifest binding, before any server boots -------------------------
    expect(
        "id is derived from manifest bytes",
        derive_calibration_id(manifest),
        derive_calibration_id(json.loads(json.dumps(manifest))),
    )
    tampered = dict(manifest, judge_model="other-judge")
    expect(
        "tampered manifest yields a different id",
        derive_calibration_id(tampered) != derive_calibration_id(manifest),
        True,
    )

    with TemporaryDirectory() as workdir:
        manifest_path = os.path.join(workdir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        failed_path = os.path.join(workdir, "failed-manifest.json")
        with open(failed_path, "w", encoding="utf-8") as handle:
            json.dump(
                dict(
                    manifest,
                    calibration={"pairs_won": 0, "verdict": "not_separated"},
                ),
                handle,
            )

        def service_args(port: int, **overrides: object) -> list[str]:
            base = [
                "--port",
                str(port),
                "--judge-base-url",
                str(overrides.pop("judge_url")),
                "--judge-model",
                "fake-judge",
                "--timeout",
                "2",
            ]
            for flag, value in overrides.items():
                base.extend([f"--{flag.replace('_', '-')}", str(value)])
            return base

        # Fake judge on an ephemeral port, one scripted reply per case.
        fake = LookuplessServer(("127.0.0.1", 0), FakeJudgeHandler)
        FakeJudgeHandler.replies = [
            '{"score": 1.0, "confidence": 0.9}',  # boot probe
            '{"score": 1.0, "confidence": 0.9}',  # valid scoring request
            "the judge rambles and returns no JSON",  # unparseable -> abstain
            '{"score": 0.5}',  # missing confidence -> abstain
        ]
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        judge_url = f"http://127.0.0.1:{fake.server_address[1]}/v1"

        # Mismatched id + manifest: must refuse to start.
        mismatched = parse_args(
            service_args(
                0,
                judge_url=judge_url,
                manifest=manifest_path,
                calibration_id="sha256-deadbeefdead",
            )
        )
        try:
            boot_state(mismatched)
            expect("mismatched calibration id refuses to boot", "served", "exit 2")
        except SystemExit as exit_status:
            expect(
                "mismatched calibration id refuses to boot",
                exit_status.code,
                2,
            )

        # Failed battery manifest: must refuse to start.
        failed_args = parse_args(
            service_args(0, judge_url=judge_url, manifest=failed_path)
        )
        try:
            boot_state(failed_args)
            expect("failed battery manifest refuses to boot", "served", "exit 2")
        except SystemExit as exit_status:
            expect("failed battery manifest refuses to boot", exit_status.code, 2)

        # Calibrated boot: manifest decides the id.
        args = parse_args(service_args(0, judge_url=judge_url, manifest=manifest_path))
        state, server = boot_state(args)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        expect(
            "manifest id is the derived id",
            state.calibration_id,
            derive_calibration_id(manifest),
        )
        status, body = http_request(base + "/readyz", None, method="GET")
        expect(
            "readyz reports ready with a bound manifest and live judge",
            (status, body and body.get("ready")),
            (200, True),
        )

        def score_request(
            document: object, headers: dict[str, str] | None = None
        ) -> tuple[int, dict[str, object] | None]:
            payload = (
                document
                if isinstance(document, bytes)
                else json.dumps(document).encode("utf-8")
            )
            return http_request(
                base,
                payload,
                headers={"Content-Type": "application/json", **(headers or {})},
            )

        valid = {
            "protocol": PROTOCOL,
            "task": "Sum 1 and 2.",
            "partial_state": "1 + 2 = 3.",
        }
        status, body = score_request(valid)
        expect(
            "valid request scores with the manifest id",
            (status, body and body.get("calibration_id")),
            (200, state.calibration_id),
        )

        status, body = score_request(b"not json")
        expect(
            "non-JSON body is 400",
            (status, body and body.get("error")),
            (400, "request body is not JSON"),
        )

        status, body = score_request([1, 2, 3])
        expect("non-object body is 400", status, 400)

        status, body = score_request(
            {"protocol": "other-protocol", "task": "t", "partial_state": "s"}
        )
        expect("wrong protocol is 400", status, 400)

        status, body = score_request(
            {"protocol": PROTOCOL, "task": "t", "partial_state": "s", "extra": 1}
        )
        expect(
            "unknown field is 400",
            (status, body and "unknown fields" in str(body)),
            (400, True),
        )

        status, body = score_request({"protocol": PROTOCOL, "task": "t"})
        expect("missing partial_state is 422", status, 422)

        status, body = score_request(
            {"protocol": PROTOCOL, "task": 5, "partial_state": "s"}
        )
        expect("wrong-typed task is 422", status, 422)

        status, _body = http_request(
            base,
            b"x" * (MAX_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )
        expect("oversized body is 413", status, 413)

        # Judge-side failures abstain with no calibration id.
        status, body = score_request(valid)
        expect(
            "unparseable judge reply abstains",
            (status, body and "calibration_id" in body),
            (200, False),
        )
        status, body = score_request(valid)
        expect(
            "judge reply without confidence abstains",
            (status, body and "calibration_id" in body),
            (200, False),
        )
        status, body = score_request(valid)  # fake judge queue is empty -> 500
        expect(
            "judge down abstains",
            (status, body and "calibration_id" in body),
            (200, False),
        )

        # A caller that hangs up before the reply lands (the gateway's
        # bounded evaluation timeout) must not take the scoring thread
        # down with it: the next request still scores.
        FakeJudgeHandler.replies = [
            '{"score": 1.0, "confidence": 0.9}',  # delayed -> caller is gone
            '{"score": 1.0, "confidence": 0.9}',  # liveness follow-up
        ]
        FakeJudgeHandler.delay_seconds = 0.5
        import socket

        gone = socket.create_connection(("127.0.0.1", port), timeout=5)
        payload = json.dumps(valid).encode("utf-8")
        gone.sendall(
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
            + payload
        )
        gone.close()
        time.sleep(0.8)  # the delayed judge reply now writes to a dead socket
        FakeJudgeHandler.delay_seconds = 0.0
        status, body = score_request(valid)
        expect(
            "service survives a caller that vanished mid-score",
            (status, body and body.get("calibration_id")),
            (200, state.calibration_id),
        )

        status, body = http_request(base + "/healthz", None, method="GET")
        expect(
            "healthz answers 200 ok", (status, body and body.get("status")), (200, "ok")
        )

        status, body = http_request(base + "/meta", None, method="GET")
        expect(
            "meta reports manifest verified",
            (status, body and body.get("manifest_verified")),
            (200, True),
        )

        server.shutdown()
        server.server_close()

        # Saturation: one permit, a slow fake judge, two concurrent calls.
        FakeJudgeHandler.replies = [
            '{"score": 1.0, "confidence": 0.9}',
            '{"score": 1.0, "confidence": 0.9}',
            '{"score": 1.0, "confidence": 0.9}',
        ]
        FakeJudgeHandler.delay_seconds = 0.4
        args = parse_args(
            service_args(
                0, judge_url=judge_url, manifest=manifest_path, max_concurrency=1
            )
        )
        _state, server = boot_state(args)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        results: list[tuple[int, dict[str, object] | None]] = []
        threads = [
            threading.Thread(
                target=lambda: results.append(
                    score_request(
                        {
                            "protocol": PROTOCOL,
                            "task": "slow",
                            "partial_state": "slow state",
                        }
                    )
                )
            )
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        statuses = sorted(status for status, _ in results)
        expect(
            "one permit serves one request and 503s the other",
            statuses,
            [200, 503],
        )
        FakeJudgeHandler.delay_seconds = 0.0
        server.shutdown()
        server.server_close()

        # Client auth: wrong token is 401, right token scores.
        os.environ["PRM_SELF_TEST_TOKEN"] = "secret-token"
        FakeJudgeHandler.replies = [
            '{"score": 1.0, "confidence": 0.9}',
            '{"score": 1.0, "confidence": 0.9}',
        ]
        args = parse_args(
            service_args(
                0,
                judge_url=judge_url,
                manifest=manifest_path,
                serve_api_key_env="PRM_SELF_TEST_TOKEN",
            )
        )
        _state, server = boot_state(args)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        status, _body = score_request(valid)
        expect("missing bearer token is 401", status, 401)
        status, body = score_request(
            valid, headers={"Authorization": "Bearer secret-token"}
        )
        expect(
            "right bearer token scores",
            (status, body and body.get("calibration_id")),
            (200, state.calibration_id),
        )
        server.shutdown()
        server.server_close()
        os.environ.pop("PRM_SELF_TEST_TOKEN", None)

        fake.shutdown()
        fake.server_close()

    if failures:
        print(f"\nself-test: {len(failures)} failure(s)")
        return 1
    print("\nself-test: all expectations hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
