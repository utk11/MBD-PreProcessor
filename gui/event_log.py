"""Pure-Python bounded event log for user/agent/system activity."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import math
from typing import Any, Iterable, Optional


def _json_safe(value: Any) -> Any:
    """Convert nested values (including numpy scalars/arrays) into JSON-safe Python types."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    # Handle numpy arrays / scalars without importing numpy at module level
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_safe(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        return _json_safe(item())
    return str(value)


class EventLog:
    """Bounded ring buffer of monotonically sequenced activity events (pure Python, no Qt)."""

    def __init__(self, max_events: int = 2000):
        if int(max_events) < 1:
            raise ValueError("max_events must be >= 1.")
        self._max_events = int(max_events)
        self._events: deque[dict] = deque(maxlen=self._max_events)
        self._seq: int = 0

    @property
    def latest_seq(self) -> int:
        return self._seq

    @property
    def max_events(self) -> int:
        return self._max_events

    def emit(self, kind: str, data: Optional[dict] = None, source: str = "system") -> dict:
        """Append a new event with the next monotonic sequence number."""
        src = str(source or "system")
        if src not in ("user", "agent", "system"):
            src = "system"
        self._seq += 1
        event = {
            "seq": self._seq,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "kind": str(kind),
            "source": src,
            "data": _json_safe(data if isinstance(data, dict) else ({} if data is None else {"value": data})),
        }
        self._events.append(event)
        return event

    def since(
        self,
        seq: int = 0,
        kinds: Optional[Iterable[str]] = None,
        limit: int = 200,
    ) -> tuple[list[dict], int]:
        """Return matching events and the sequence to resume from.

        A full page stops at its last event. A zero limit probes the log head.
        """
        since_seq = int(seq)
        max_items = max(0, int(limit))
        kind_set = set(str(k) for k in kinds) if kinds is not None else None
        matched: list[dict] = []
        if max_items > 0:
            for ev in self._events:
                if ev["seq"] <= since_seq:
                    continue
                if kind_set is not None and ev["kind"] not in kind_set:
                    continue
                matched.append(ev)
                if len(matched) >= max_items:
                    return matched, ev["seq"]
        return matched, self._seq

    def clear(self) -> None:
        """Clear buffered events without resetting the monotonic sequence counter."""
        self._events.clear()
