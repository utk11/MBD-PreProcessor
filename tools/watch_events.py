#!/usr/bin/env python3
"""CLI watcher that blocks until user/system activity settles in MBD-PreProcessor.

Useful for CLI agents that cannot hold a long-running MCP tool call.
Prints one JSON object to stdout and exits 0 on events or timeout, or exits 2
if the application control socket stays unreachable for more than 10 seconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control_client import call_application, wait_for_events


class AppUnreachableError(RuntimeError):
    """Raised when the GUI control socket remains unreachable past the retry window."""


def _call_with_retry(command, arguments=None, socket_name="mbd-preprocessor", retry_s=10.0):
    deadline = time.monotonic() + retry_s
    last_err = None
    while True:
        try:
            return call_application(command, arguments, socket_name=socket_name)
        except RuntimeError as exc:
            last_err = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AppUnreachableError(str(last_err)) from exc
            time.sleep(min(0.5, remaining))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Wait for user activity events from a running MBD-PreProcessor instance."
    )
    parser.add_argument("--since", type=int, default=None, help="Starting event sequence (default: current latest_seq)")
    parser.add_argument("--kinds", type=str, default=None, help="Comma-separated event kinds to match")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Maximum seconds to wait (default: 1800)")
    parser.add_argument("--settle", type=float, default=1.5, help="Quiet settle window in seconds (default: 1.5)")
    parser.add_argument("--socket", type=str, default="mbd-preprocessor", help="Control socket name")
    parser.add_argument(
        "--include-agent",
        action="store_true",
        help="Include events with source='agent' (ignored by default)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from PySide6.QtCore import QCoreApplication

    _app = QCoreApplication.instance() or QCoreApplication([])

    kinds = None
    if args.kinds:
        parsed = [k.strip() for k in args.kinds.split(",") if k.strip()]
        if parsed:
            kinds = parsed

    try:
        if args.since is None:
            probe = _call_with_retry("get_events", {"since": 0, "limit": 0}, socket_name=args.socket)
            since = int(probe.get("latest_seq", 0))
        else:
            since = int(args.since)

        def _fetch(since=0, kinds=None, limit=200):
            payload = {"since": since, "limit": limit}
            if kinds is not None:
                payload["kinds"] = kinds
            return _call_with_retry("get_events", payload, socket_name=args.socket)

        result = wait_for_events(
            _fetch,
            since=since,
            kinds=kinds,
            timeout_s=args.timeout,
            settle_s=args.settle,
            poll_interval_s=0.25,
            include_agent=args.include_agent,
        )
    except AppUnreachableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if result.get("timed_out"):
        output = {"events": [], "latest_seq": result["latest_seq"], "timed_out": True}
    else:
        output = {"events": result["events"], "latest_seq": result["latest_seq"]}
    print(json.dumps(output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
