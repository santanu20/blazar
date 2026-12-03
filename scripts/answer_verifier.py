#!/usr/bin/env python3
"""A reference answer-verifier service for the gateway's trusted-check seam.

Speaks verdict protocol `blazar-answer-verifier-v1`, the contract the
gateway's `[reasoning_verifier]` configuration expects:

    POST {url}
    { "protocol": "blazar-answer-verifier-v1", "task": "...", "answer": "..." }
    200 { "verdict": "pass" }
    200 { "verdict": "fail", "feedback": "..." }        # feedback <= 512 chars

The gateway truncates the task to 8,192 characters and the answer to
16,384 before sending, and truncates the feedback to 512 before it can
enter a repair prompt. A transport error or a non-200 status reads as
"unavailable" on the gateway side (the check abstains), so this service
answers every well-formed request with a 200 verdict and reserves 4xx
for requests that violate the protocol.

The check this service implements is deliberately simple: the operator
knows the expected answer (a battery, a benchmark, a regression suite)
and wants the gateway to hold generations against it. The interesting
design point is the failure feedback: by default it NEVER names the
expected answer. Repair prompts quote verifier feedback verbatim, so a
feedback that leaks the expected text lets the repair round echo it and
"converge" - contaminating any quality measurement. Operators who want
exactly that steering behaviour (testing repair quality against a known
target) pass --reveal-on-fail.

Wiring:

    [reasoning_verifier]
    url = "http://127.0.0.1:8900/verify"
    timeout_ms = 2000

Run:

    python3 scripts/answer_verifier.py --port 8900 --expected "1701401436"

Stdlib only; no dependencies beyond Python 3.10.
"""

from __future__ import annotations

import argparse
import json
import os
import socketserver
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = "blazar-answer-verifier-v1"
MAX_BODY_BYTES = 1_048_576
MAX_FEEDBACK_CHARS = 512
NO_LEAK_FAIL_FEEDBACK = "the expected answer was not present in the reply"
EXACT_NO_LEAK_FAIL_FEEDBACK = "the reply did not match the expected answer exactly"


def log(event: str, **fields: object) -> None:
    print(f"[verifier] {event} " + " ".join(f"{k}={v}" for k, v in fields.items()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reference blazar-answer-verifier-v1 service",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address")
    parser.add_argument(
        "--port", type=int, required=True, help="bind port (0 = ephemeral)"
    )
    parser.add_argument(
        "--expected",
        help="the expected answer text the verdict holds replies against",
    )
    parser.add_argument(
        "--mode",
        choices=("contains", "exact"),
        default="contains",
        help="contains: expected text appears in the reply; exact: the reply IS the expected text",
    )
    parser.add_argument(
        "--case-sensitive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="match case-sensitively (default folds case)",
    )
    parser.add_argument(
        "--reveal-on-fail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="name the expected answer in failure feedback (steering mode: repair can echo it; never for quality benches)",
    )
    parser.add_argument(
        "--api-key-env",
        help="environment variable holding a bearer token the caller must present",
    )
    parser.add_argument(
        "--self-test",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="run the deterministic self-test suite and exit",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        # The self-test boots its own instances with their own expectations.
        return args
    if not args.expected:
        parser.error(
            "--expected is required (the verifier must know what it holds answers against)"
        )
    return args


def matches(expected: str, answer: str, mode: str, case_sensitive: bool) -> bool:
    """One verdict's arithmetic: substring or equality, case folded by default."""
    if case_sensitive:
        return expected in answer if mode == "contains" else answer.strip() == expected
    folded_expected = expected.casefold()
    folded_answer = answer.casefold()
    if mode == "contains":
        return folded_expected in folded_answer
    return folded_answer.strip() == folded_expected


def fail_feedback(expected: str, mode: str, reveal: bool) -> str:
    """Compose the failure feedback, bounded to what the gateway will quote."""
    base = NO_LEAK_FAIL_FEEDBACK if mode == "contains" else EXACT_NO_LEAK_FAIL_FEEDBACK
    if not reveal:
        return base
    text = f"{base}: expected {expected!r}"
    return text[:MAX_FEEDBACK_CHARS]


class ServiceState:
    """Everything the handlers share, set once at boot."""

    def __init__(
        self,
        expected: str,
        mode: str,
        case_sensitive: bool,
        reveal: bool,
        serve_token: str,
    ) -> None:
        self.expected = expected
        self.mode = mode
        self.case_sensitive = case_sensitive
        self.reveal = reveal
        self.serve_token = serve_token
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")


class VerifierHandler(BaseHTTPRequestHandler):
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
        unknown = sorted(set(request) - {"protocol", "task", "answer"})
        if unknown:
            self.reply(400, {"error": f"unknown fields: {', '.join(unknown)}"})
            return
        if "task" not in request or "answer" not in request:
            self.reply(422, {"error": "task and answer are required"})
            return
        if not isinstance(request["task"], str) or not isinstance(
            request["answer"], str
        ):
            self.reply(422, {"error": "task and answer must be strings"})
            return

        # The task and the answer both left the gateway to get here; log
        # their shapes, never their text.
        state = self.state
        passed = matches(
            state.expected, request["answer"], state.mode, state.case_sensitive
        )
        log(
            "verdict",
            result="pass" if passed else "fail",
            mode=state.mode,
            answer_chars=len(request["answer"]),
            task_chars=len(request["task"]),
        )
        if passed:
            self.reply(200, {"verdict": "pass"})
        else:
            self.reply(
                200,
                {
                    "verdict": "fail",
                    "feedback": fail_feedback(state.expected, state.mode, state.reveal),
                },
            )

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self.reply(200, {"status": "ok", "protocol": PROTOCOL})
        elif self.path == "/readyz":
            self.reply(200, {"ready": True, "mode": self.state.mode})
        else:
            self.reply(404, {"error": "unknown path"})

    def reply(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            # The caller hung up before the reply landed; a thread-local
            # write error must not read as a service failure.
            log(
                "client_gone",
                status=status,
                note="caller closed before the reply landed",
            )

    def log_message(self, format: str, *args: object) -> None:
        # Quiet the default access log; `log()` above carries the events.
        return


def boot_server(
    host: str,
    port: int,
    expected: str,
    mode: str,
    case_sensitive: bool,
    reveal: bool,
    serve_token: str,
) -> ThreadingHTTPServer:
    """Bind the verifier on the given port; the caller serves or shuts it down."""

    class Server(ThreadingHTTPServer):
        # HTTPServer.server_bind resolves the bind host by reverse DNS
        # before listening; where that lookup stalls (slow resolvers,
        # VPN DNS, some macOS hosts) the port sits bound-but-not-listening
        # and probes hang. Nothing here reads server_name, so bind
        # without the lookup.
        def server_bind(self) -> None:
            socketserver.TCPServer.server_bind(self)
            self.server_name = host
            self.server_port = self.server_address[1]

    VerifierHandler.state = ServiceState(
        expected, mode, case_sensitive, reveal, serve_token
    )
    return Server((host, port), VerifierHandler)


def post_verdict(
    url: str, payload: dict[str, object], token: str | None = None
) -> tuple[int, dict[str, object]]:
    """One verifier call over real HTTP; returns (status, parsed body or {})."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as failure:
        try:
            return failure.code, json.loads(failure.read().decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return failure.code, {}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    serve_token = ""
    if args.api_key_env:
        serve_token = os.environ.get(args.api_key_env, "")
        if not serve_token:
            log("startup_refused", reason=f"{args.api_key_env} is empty or unset")
            return 2
    server = boot_server(
        args.host,
        args.port,
        args.expected,
        args.mode,
        args.case_sensitive,
        args.reveal_on_fail,
        serve_token,
    )
    log(
        "serving",
        host=args.host,
        port=server.server_address[1],
        mode=args.mode,
        case_sensitive=args.case_sensitive,
        reveal_on_fail=args.reveal_on_fail,
        auth="bearer" if serve_token else "none",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


# -- self-test ---------------------------------------------------------------


class Tally:
    """Assertion counter so the suite reports what actually ran."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, condition: bool) -> None:
        if condition:
            self.passed += 1
        else:
            self.failed.append(name)
            print(f"[self-test] FAILED: {name}")


def self_test() -> int:
    tally = Tally()

    # Boot 1: contains mode, case-folded, no-leak feedback, no auth.
    server = boot_server("127.0.0.1", 0, "1701401436", "contains", False, False, "")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/verify"

    status, body = post_verdict(
        url,
        {"protocol": PROTOCOL, "task": "compute", "answer": "the total is 1701401436"},
    )
    tally.check("contains_pass_is_200", status == 200 and body.get("verdict") == "pass")

    status, body = post_verdict(
        url, {"protocol": PROTOCOL, "task": "compute", "answer": "the total is 8675309"}
    )
    feedback = str(body.get("feedback", ""))
    tally.check("wrong_answer_fails", status == 200 and body.get("verdict") == "fail")
    tally.check("fail_feedback_present", feedback != "")
    tally.check("fail_feedback_does_not_leak_the_answer", "1701401436" not in feedback)

    status, body = post_verdict(
        url,
        {"protocol": PROTOCOL, "task": "compute", "answer": "THE TOTAL IS 1701401436"},
    )
    tally.check(
        "case_folded_contains_passes", status == 200 and body.get("verdict") == "pass"
    )

    status, _ = post_verdict(
        url, {"protocol": "wrong-protocol", "task": "t", "answer": "a"}
    )
    tally.check("wrong_protocol_400", status == 400)
    status, _ = post_verdict(
        url, {"protocol": PROTOCOL, "task": "t", "answer": "a", "extra": 1}
    )
    tally.check("unknown_field_400", status == 400)
    status, _ = post_verdict(url, {"protocol": PROTOCOL, "task": "t"})
    tally.check("missing_answer_422", status == 422)
    status, _ = post_verdict(url, {"protocol": PROTOCOL, "task": "t", "answer": 7})
    tally.check("non_string_answer_422", status == 422)
    status, _ = post_verdict(
        url,
        {"protocol": PROTOCOL, "task": "t", "answer": "x" * (MAX_BODY_BYTES + 1024)},
    )
    tally.check("oversized_body_413", status == 413)

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_address[1]}/healthz", timeout=10
        ) as response:
            tally.check("healthz_200", response.status == 200)
    except urllib.error.HTTPError:
        tally.check("healthz_200", False)
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.server_address[1]}/readyz", timeout=10
        ) as response:
            ready = json.loads(response.read().decode("utf-8"))
            tally.check("readyz_ready", ready.get("ready") is True)
    except urllib.error.HTTPError:
        tally.check("readyz_ready", False)

    server.shutdown()
    server.server_close()
    thread.join(timeout=5)

    # Boot 2: exact mode, case-sensitive, reveal-on-fail, bearer auth.
    os.environ["BLAZAR_VERIFIER_TEST_TOKEN"] = "secret-token"
    server = boot_server("127.0.0.1", 0, "42", "exact", True, True, "secret-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/verify"

    status, body = post_verdict(
        url,
        {"protocol": PROTOCOL, "task": "t", "answer": "the answer is 42"},
        token="secret-token",
    )
    tally.check(
        "prose_fails_exact_mode", status == 200 and body.get("verdict") == "fail"
    )
    status, body = post_verdict(
        url, {"protocol": PROTOCOL, "task": "t", "answer": "41"}, token="secret-token"
    )
    feedback = str(body.get("feedback", ""))
    tally.check(
        "exact_fail_feedback_reveals_when_asked", status == 200 and "42" in feedback
    )

    status, _ = post_verdict(url, {"protocol": PROTOCOL, "task": "t", "answer": "42"})
    tally.check("exact_pass_needs_bearer", status == 401)
    status, body = post_verdict(
        url, {"protocol": PROTOCOL, "task": "t", "answer": "42"}, token="secret-token"
    )
    tally.check(
        "exact_pass_with_bearer", status == 200 and body.get("verdict") == "pass"
    )
    status, _ = post_verdict(
        url, {"protocol": PROTOCOL, "task": "t", "answer": " 42 "}, token="secret-token"
    )
    tally.check("exact_mode_trims_whitespace", status == 200)

    server.shutdown()
    server.server_close()
    thread.join(timeout=5)

    print(f"[self-test] {tally.passed} passed, {len(tally.failed)} failed")
    return 0 if not tally.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
