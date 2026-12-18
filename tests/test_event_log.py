"""Pure-Python unit tests for EventLog and shared wait_for_events settle logic (no Qt)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control_client import wait_for_events
from gui.event_log import EventLog


class EventLogTests(unittest.TestCase):
    def test_monotonic_seq_and_ring_buffer_overflow(self):
        log = EventLog(max_events=5)
        self.assertEqual(log.latest_seq, 0)

        for i in range(8):
            ev = log.emit("selection_changed", {"i": i}, source="user")
            self.assertEqual(ev["seq"], i + 1)
            self.assertEqual(ev["kind"], "selection_changed")
            self.assertEqual(ev["source"], "user")
            self.assertIn("time_utc", ev)

        self.assertEqual(log.latest_seq, 8)
        events, latest = log.since(0)
        self.assertEqual(latest, 8)
        self.assertEqual([e["seq"] for e in events], [4, 5, 6, 7, 8])

        events_after_6, latest2 = log.since(6)
        self.assertEqual(latest2, 8)
        self.assertEqual([e["seq"] for e in events_after_6], [7, 8])

    def test_clear_preserves_monotonic_seq(self):
        log = EventLog(max_events=10)
        log.emit("model_loaded", {"body_count": 2}, source="user")
        log.emit("body_selected", {"body_id": 1}, source="user")
        self.assertEqual(log.latest_seq, 2)

        log.clear()
        self.assertEqual(log.latest_seq, 2)
        events, latest = log.since(0)
        self.assertEqual(events, [])
        self.assertEqual(latest, 2)

        ev3 = log.emit("body_selected", {"body_id": 2}, source="user")
        self.assertEqual(ev3["seq"], 3)
        self.assertEqual(log.latest_seq, 3)

    def test_kinds_filter_and_limit(self):
        log = EventLog(max_events=50)
        log.emit("selection_changed", {"count": 1}, source="user")
        log.emit("frame_created", {"name": "F1"}, source="agent")
        log.emit("selection_changed", {"count": 2}, source="user")
        log.emit("joint_created", {"name": "J1"}, source="user")
        log.emit("selection_changed", {"count": 3}, source="user")

        only_sel, latest = log.since(0, kinds=["selection_changed"])
        self.assertEqual(latest, 5)
        self.assertEqual([e["seq"] for e in only_sel], [1, 3, 5])

        limited, latest2 = log.since(0, kinds=["selection_changed"], limit=2)
        self.assertEqual(latest2, 3)
        remaining, cursor = log.since(latest2, kinds=["selection_changed"], limit=2)
        self.assertEqual([e["seq"] for e in remaining], [5])
        self.assertEqual(cursor, 5)
        self.assertEqual([e["seq"] for e in limited], [1, 3])

        zero_limit, latest3 = log.since(0, limit=0)
        self.assertEqual(zero_limit, [])
        self.assertEqual(latest3, 5)


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += max(0.0, float(dt))


class WaitForEventsTests(unittest.TestCase):
    def _make_fetcher(self, clock: FakeClock, schedule: list[tuple[float, str, str, dict]]):
        """Schedule is [(arrival_time_s, kind, source, data), ...]."""
        log = EventLog()
        emitted = [False] * len(schedule)

        def fetch(since=0, kinds=None, limit=200):
            for idx, (t_arr, kind, source, data) in enumerate(schedule):
                if not emitted[idx] and clock.now >= t_arr:
                    log.emit(kind, data, source=source)
                    emitted[idx] = True
            events, latest = log.since(since, kinds=kinds, limit=limit)
            return {"events": events, "latest_seq": latest}

        return fetch

    def test_full_page_never_skips_the_next_event(self):
        for kind, settle, timeout in (("pick_completed", 5, 10),
                                      ("selection_changed", 0, 10),
                                      ("selection_changed", 5, 0)):
            with self.subTest(kind=kind, settle=settle, timeout=timeout):
                clock = FakeClock()
                fetch = self._make_fetcher(clock, [(0, kind, "user", {})] * 201)
                first = wait_for_events(fetch, settle_s=settle, timeout_s=timeout,
                                        clock=clock, sleep=clock.sleep)
                self.assertEqual(len(first["events"]), 200)
                self.assertEqual(first["latest_seq"], 200)
                next_page = fetch(since=first["latest_seq"])
                self.assertEqual([ev["seq"] for ev in next_page["events"]], [201])

    def test_agent_only_page_cannot_skip_user_event_on_timeout(self):
        def fetch(**kwargs):
            # Older bridges always returned the head of the log.
            return {"events": [{"seq": i, "source": "agent"} for i in range(1, 201)],
                    "latest_seq": 201}

        result = wait_for_events(fetch, timeout_s=0)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["latest_seq"], 200)

    def test_burst_batching_waits_for_settle(self):
        clock = FakeClock(0.0)
        fetch = self._make_fetcher(
            clock,
            [
                (0.2, "selection_changed", "user", {"count": 1}),
                (0.7, "selection_changed", "user", {"count": 2}),
                (1.1, "selection_changed", "user", {"count": 3}),
            ],
        )
        res = wait_for_events(
            fetch,
            since=0,
            timeout_s=10.0,
            settle_s=1.5,
            poll_interval_s=0.25,
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertFalse(res["timed_out"])
        self.assertEqual(len(res["events"]), 3)
        self.assertEqual([e["data"]["count"] for e in res["events"]], [1, 2, 3])
        self.assertEqual(res["latest_seq"], 3)
        # Should settle ~1.5s after the 3rd event (which arrived at ~1.25s poll)
        self.assertGreaterEqual(clock.now, 2.5)
        self.assertLess(clock.now, 4.0)

    def test_immediate_return_for_pick_completed_and_proposals(self):
        for kind in ("pick_completed", "pick_cancelled", "proposal_accepted", "proposal_rejected"):
            with self.subTest(kind=kind):
                clock = FakeClock(0.0)
                fetch = self._make_fetcher(
                    clock,
                    [
                        (0.25, kind, "user", {"id": "x"}),
                    ],
                )
                res = wait_for_events(
                    fetch,
                    since=0,
                    timeout_s=10.0,
                    settle_s=5.0,
                    poll_interval_s=0.25,
                    clock=clock,
                    sleep=clock.sleep,
                )
                self.assertFalse(res["timed_out"])
                self.assertEqual(len(res["events"]), 1)
                self.assertEqual(res["events"][0]["kind"], kind)
                # Must return immediately without waiting settle_s (5.0s)
                self.assertLess(clock.now, 1.0)

    def test_timeout_returns_empty_and_timed_out_true(self):
        clock = FakeClock(0.0)
        fetch = self._make_fetcher(clock, [])
        res = wait_for_events(
            fetch,
            since=0,
            timeout_s=2.0,
            settle_s=1.5,
            poll_interval_s=0.25,
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertTrue(res["timed_out"])
        self.assertEqual(res["events"], [])
        self.assertEqual(res["latest_seq"], 0)
        self.assertGreaterEqual(clock.now, 2.0)

    def test_agent_source_filtering(self):
        clock = FakeClock(0.0)
        fetch = self._make_fetcher(
            clock,
            [
                (0.2, "frame_created", "agent", {"name": "AgentFrame"}),
                (0.6, "joint_created", "agent", {"name": "AgentJoint"}),
            ],
        )
        # Default include_agent=False ignores agent events and times out
        res_filtered = wait_for_events(
            fetch,
            since=0,
            timeout_s=1.5,
            settle_s=0.5,
            poll_interval_s=0.25,
            include_agent=False,
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertTrue(res_filtered["timed_out"])
        self.assertEqual(res_filtered["events"], [])
        self.assertEqual(res_filtered["latest_seq"], 2)

        # With include_agent=True, agent events are returned
        clock2 = FakeClock(0.0)
        fetch2 = self._make_fetcher(
            clock2,
            [
                (0.2, "frame_created", "agent", {"name": "AgentFrame"}),
            ],
        )
        res_included = wait_for_events(
            fetch2,
            since=0,
            timeout_s=5.0,
            settle_s=0.5,
            poll_interval_s=0.25,
            include_agent=True,
            clock=clock2,
            sleep=clock2.sleep,
        )
        self.assertFalse(res_included["timed_out"])
        self.assertEqual(len(res_included["events"]), 1)
        self.assertEqual(res_included["events"][0]["source"], "agent")


if __name__ == "__main__":
    unittest.main()
