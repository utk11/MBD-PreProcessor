"""Offscreen integration tests for the user-activity event stream."""

from __future__ import annotations

import os
import tempfile as _tempfile

# Keep the app's QSettings out of the user's real config.
os.environ["XDG_CONFIG_HOME"] = _tempfile.mkdtemp(prefix="mbd-test-config-")

from pathlib import Path
import sys
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as _main_mod  # noqa: F401
from main import MainWindow

from PySide6.QtCore import QCoreApplication, QSettings, Qt
from PySide6.QtWidgets import QApplication

from gui.control_bridge import ApplicationControlBridge
from tests.test_mcp_control import spin_until


class EventsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, self._tmpdir.name)
        QSettings("MBD-PreProcessor", "MBD-PreProcessor").clear()

        self.window = MainWindow()
        self.window.resize(1280, 800)
        self.window.show()
        QCoreApplication.processEvents()

        self.socket_name = "mbd-events-test-" + uuid.uuid4().hex
        self.bridge = ApplicationControlBridge(self.window, self.socket_name)

        # Load the Fourbar STEP assembly
        step_path = str(ROOT / "Fourbar_linkage-Assembly.step")
        op = self.bridge.dispatch("load_step", {"path": step_path})
        op_id = op["operation_id"]
        ok = spin_until(
            lambda: self.bridge.dispatch("get_operation", {"operation_id": op_id})["status"] != "running",
            timeout_ms=30000,
        )
        self.assertTrue(ok, "Timed out loading Fourbar_linkage-Assembly.step")
        final_op = self.bridge.dispatch("get_operation", {"operation_id": op_id})
        self.assertEqual(final_op["status"], "completed", final_op)
        self.assertGreaterEqual(len(self.window.bodies), 2)

    def tearDown(self):
        self.bridge.close()
        w = self.window
        w.dynamics_player.stop()
        w.dynamics_player.release()
        w.close()
        self.assertTrue(spin_until(lambda: w.controller.scheduler.is_stopped, 30000))
        w.deleteLater()
        QCoreApplication.processEvents()
        self._tmpdir.cleanup()

    def _first_two_bodies(self):
        return self.window.bodies[0].id, self.window.bodies[1].id

    def test_full_event_stream_workflow(self):
        # 1. model_loaded emitted during setUp STEP load, and latest_event_seq exposed in get_state
        state = self.bridge.dispatch("get_state", {})
        self.assertIn("latest_event_seq", state)
        self.assertGreaterEqual(state["latest_event_seq"], 1)

        loaded_res = self.bridge.dispatch("get_events", {"since": 0, "kinds": ["model_loaded"]})
        self.assertEqual(len(loaded_res["events"]), 1)
        loaded_ev = loaded_res["events"][0]
        self.assertIn("Fourbar_linkage-Assembly.step", loaded_ev["data"]["path"])
        self.assertEqual(loaded_ev["data"]["body_count"], len(self.window.bodies))
        self.assertEqual(loaded_ev["data"]["joint_count"], 0)

        seq = loaded_res["latest_seq"]
        b1, b2 = self._first_two_bodies()

        # 2. User face picks (plain + Shift append) -> selection_changed with geometry
        self.window.on_face_clicked_in_viewer(b1, 0, False)
        self.window.on_face_clicked_in_viewer(b2, 0, bool(Qt.ShiftModifier))

        sel_res = self.bridge.dispatch("get_events", {"since": seq, "kinds": ["selection_changed"]})
        self.assertEqual(len(sel_res["events"]), 2)
        ev_first, ev_second = sel_res["events"]
        self.assertEqual(ev_first["source"], "user")
        self.assertEqual(ev_first["data"]["count"], 1)
        self.assertEqual(ev_second["data"]["count"], 2)
        self.assertEqual(len(ev_second["data"]["items"]), 2)
        geom0 = ev_second["data"]["items"][0]["geometry"]
        self.assertIn("surface_type", geom0)
        self.assertIn("center_meters", geom0)
        self.assertIn("normal", geom0)
        seq = sel_res["latest_seq"]

        # Programmatic clear_user_selection via bridge must NOT emit selection_changed
        self.bridge.dispatch("clear_user_selection", {})
        after_agent_clear = self.bridge.dispatch("get_events", {"since": seq, "kinds": ["selection_changed"]})
        self.assertEqual(after_agent_clear["events"], [])

        # 3. request_pick + simulated pick -> pick_completed
        pick_op = self.bridge.dispatch(
            "request_pick",
            {"prompt": "Pick a mating face", "kind": "face", "count": 1},
        )
        self.window.on_face_clicked_in_viewer(b1, 1, False)
        pick_res = self.bridge.dispatch("get_events", {"since": seq, "kinds": ["pick_completed"]})
        self.assertEqual(len(pick_res["events"]), 1)
        pick_ev = pick_res["events"][0]
        self.assertEqual(pick_ev["source"], "user")
        self.assertEqual(pick_ev["data"]["operation_id"], pick_op["operation_id"])
        self.assertEqual(pick_ev["data"]["prompt"], "Pick a mating face")
        self.assertEqual(len(pick_ev["data"]["items"]), 1)
        seq = pick_res["latest_seq"]

        # 4. propose_joint + accept -> proposal_accepted + joint_created + frame_created (agent-proposed)
        #    + solve_finished + non-prewarm entry in solve_log
        self.bridge.dispatch("clear_solve_log", {})
        prop = self.bridge.dispatch(
            "propose_joint",
            {
                "name": "EventTestHinge",
                "joint_type": "REVOLUTE",
                "body1_id": b1,
                "body2_id": b2,
                "frame1": {"kind": "face", "body_id": b1, "index": 0},
                "frame2": {"kind": "face", "body_id": b2, "index": 0},
                "rationale": "Test event stream on proposal accept",
            },
        )
        self.window.accept_proposal(prop["id"])

        # Wait for the assembly solve triggered by accept_proposal to settle
        settled = spin_until(
            lambda: (
                self.window.controller.scheduler.queue.active is None
                and self.window.controller.scheduler.queue.pending is None
                and bool(self.bridge.dispatch("get_events", {"since": seq, "kinds": ["solve_finished"]})["events"])
            ),
            timeout_ms=30000,
        )
        self.assertTrue(settled, "Timed out waiting for solve_finished after accept_proposal")

        ev_res = self.bridge.dispatch("get_events", {"since": seq})
        events = ev_res["events"]
        kinds = [e["kind"] for e in events]
        self.assertIn("proposal_accepted", kinds)
        self.assertIn("joint_created", kinds)
        self.assertIn("frame_created", kinds)
        self.assertIn("solve_finished", kinds)

        prop_ev = next(e for e in events if e["kind"] == "proposal_accepted")
        self.assertEqual(prop_ev["source"], "user")
        self.assertEqual(prop_ev["data"]["id"], prop["id"])
        self.assertEqual(prop_ev["data"]["joint_name"], "EventTestHinge")

        joint_ev = next(e for e in events if e["kind"] == "joint_created")
        self.assertEqual(joint_ev["source"], "user")
        self.assertEqual(joint_ev["data"]["name"], "EventTestHinge")
        self.assertEqual(joint_ev["data"]["created_by"], "agent-proposed")

        frame_evs = [e for e in events if e["kind"] == "frame_created"]
        self.assertGreaterEqual(len(frame_evs), 2)
        for fev in frame_evs:
            self.assertEqual(fev["source"], "user")
            self.assertEqual(fev["data"]["created_by"], "agent-proposed")

        solve_ev = next(e for e in events if e["kind"] == "solve_finished")
        self.assertEqual(solve_ev["data"]["kind"], "assembly")
        self.assertIn("converged", solve_ev["data"])
        self.assertIn("max_residual", solve_ev["data"])

        # Solve log must contain a non-prewarm entry (assembly)
        solve_log = self.bridge.dispatch("get_solve_log", {})
        non_prewarm = [e for e in solve_log["entries"] if e.get("kind") != "prewarm"]
        self.assertGreater(len(non_prewarm), 0, solve_log["entries"])
        self.assertTrue(any(e.get("kind") == "assembly" for e in non_prewarm), non_prewarm)

        seq = ev_res["latest_seq"]

        # 5. Agent-created frame via bridge has source "agent"
        self.bridge.dispatch(
            "create_frame_from_face",
            {"body_id": b1, "face_index": 0, "name": "AgentBridgeFrame"},
        )
        agent_evs = self.bridge.dispatch("get_events", {"since": seq, "kinds": ["frame_created"]})
        self.assertEqual(len(agent_evs["events"]), 1)
        self.assertEqual(agent_evs["events"][0]["source"], "agent")
        self.assertEqual(agent_evs["events"][0]["data"]["name"], "AgentBridgeFrame")
        self.assertEqual(agent_evs["events"][0]["data"]["created_by"], "agent")

        # 6. get_events works even while the solver is busy
        queue = self.window.controller.scheduler.queue
        prev_active = queue.active
        queue.active = object()
        try:
            with self.assertRaisesRegex(ValueError, "busy"):
                self.bridge.dispatch("select_body", {"body_id": b1})
            busy_events = self.bridge.dispatch("get_events", {"since": 0, "limit": 5})
            self.assertGreater(busy_events["latest_seq"], 0)
            self.assertGreater(len(busy_events["events"]), 0)
        finally:
            queue.active = prev_active


if __name__ == "__main__":
    unittest.main()
