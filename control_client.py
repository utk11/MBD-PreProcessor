"""Blocking local IPC client and shared event-polling helper used by MCP/CLI tools."""

import json
import time


IMMEDIATE_EVENT_KINDS = ("pick_completed", "pick_cancelled")
IMMEDIATE_EVENT_PREFIXES = ("proposal_",)


def is_immediate_event(event):
    """Return True if this event kind should wake a waiter immediately without settling."""
    kind = str(event.get("kind", ""))
    return kind in IMMEDIATE_EVENT_KINDS or any(kind.startswith(prefix) for prefix in IMMEDIATE_EVENT_PREFIXES)


def wait_for_events(
    fetch_events,
    since=0,
    kinds=None,
    timeout_s=60.0,
    settle_s=1.5,
    poll_interval_s=0.25,
    include_agent=False,
    clock=None,
    sleep=None,
):
    """Poll ``fetch_events(since=..., kinds=..., limit=...)`` until matching events settle or timeout.

    Shared by ``mcp_server.py`` (``wait_for_events`` tool) and ``tools/watch_events.py``.
    Pure Python (no Qt dependency) so it can be unit-tested with a fake ``fetch_events``.
    """
    now_fn = time.monotonic if clock is None else clock
    sleep_fn = time.sleep if sleep is None else sleep

    cursor = int(since)
    latest_seq = cursor
    timeout = max(0.0, float(timeout_s))
    settle = max(0.0, float(settle_s))
    poll_interval = max(0.01, float(poll_interval_s))
    kind_list = [str(k) for k in kinds] if kinds is not None else None

    start = now_fn()
    deadline = start + timeout
    collected = []
    last_event_time = None

    while True:
        resp = fetch_events(since=cursor, kinds=kind_list, limit=200)
        now = now_fn()
        raw_events = list(resp.get("events", []))
        resp_latest = int(resp.get("latest_seq", latest_seq))
        if resp_latest > latest_seq:
            latest_seq = resp_latest
        if raw_events:
            max_ev_seq = max(int(ev["seq"]) for ev in raw_events)
            if max_ev_seq > cursor:
                cursor = max_ev_seq
            if max_ev_seq > latest_seq:
                latest_seq = max_ev_seq
        elif latest_seq > cursor:
            cursor = latest_seq

        if include_agent:
            batch = raw_events
        else:
            batch = [ev for ev in raw_events if ev.get("source") != "agent"]

        if batch:
            collected.extend(batch)
            last_event_time = now
            if any(is_immediate_event(ev) for ev in batch):
                return {"events": collected, "latest_seq": latest_seq, "timed_out": False}

        if collected and last_event_time is not None and (now - last_event_time) >= settle:
            return {"events": collected, "latest_seq": latest_seq, "timed_out": False}

        if now >= deadline:
            if collected:
                return {"events": collected, "latest_seq": latest_seq, "timed_out": False}
            return {"events": [], "latest_seq": latest_seq, "timed_out": True}

        wait_s = min(poll_interval, max(0.0, deadline - now))
        if collected and last_event_time is not None:
            wait_s = min(wait_s, max(0.0, (last_event_time + settle) - now))
        if wait_s > 0.0:
            sleep_fn(wait_s)


def call_application(command, arguments=None, socket_name="mbd-preprocessor", timeout_ms=10000):
    from PySide6.QtNetwork import QLocalSocket

    socket = QLocalSocket()
    try:
        socket.connectToServer(socket_name)
        if not socket.waitForConnected(1000):
            raise RuntimeError("Application control is unavailable. Start main.py --enable-mcp and check the socket name.")
        payload = json.dumps({"command": command, "arguments": arguments or {}}, allow_nan=False).encode() + b"\n"
        socket.write(payload)
        if socket.bytesToWrite() and not socket.waitForBytesWritten(1000):
            raise RuntimeError("Could not send the control request.")
        response = bytearray()
        deadline = time.monotonic() + timeout_ms / 1000.0
        while b"\n" not in response:
            response.extend(bytes(socket.readAll()))
            if b"\n" in response:
                break
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0 or not socket.waitForReadyRead(remaining):
                response.extend(bytes(socket.readAll()))
                if b"\n" not in response:
                    raise RuntimeError("No reply from the app. A mutation may still be running; inspect state before retrying.")
            if len(response) > 8 * 1024 * 1024:
                raise RuntimeError("Application reply exceeds 8 MiB.")
        result = json.loads(bytes(response).split(b"\n", 1)[0])
        if not result.get("ok"):
            raise ValueError(result.get("error", "Application command failed."))
        return result["result"]
    finally:
        socket.abort()
