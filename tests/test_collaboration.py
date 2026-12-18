"""Offscreen integration tests for user <-> agent collaboration features."""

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


class CollaborationTests(unittest.TestCase):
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

        self.socket_name = "mbd-collab-test-" + uuid.uuid4().hex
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

    def test_multi_select_descriptors_and_frame_from_selection(self):
        b1, b2 = self._first_two_bodies()
        # Plain click selects face 0 on body 1
        self.window.on_face_clicked_in_viewer(b1, 0, False)
        # Shift+click appends face 1 on body 1 and face 0 on body 2
        self.window.on_face_clicked_in_viewer(b1, 1, bool(Qt.ShiftModifier))
        self.window.on_face_clicked_in_viewer(b2, 0, bool(Qt.ShiftModifier))

        sel = self.bridge.dispatch("get_user_selection", {})
        self.assertEqual(len(sel["items"]), 3)
        self.assertEqual([it["order"] for it in sel["items"]], [0, 1, 2])
        self.assertEqual(sel["items"][0]["body_id"], b1)
        self.assertEqual(sel["items"][0]["index"], 0)
        self.assertIn("surface_type", sel["items"][0]["geometry"])
        self.assertIn("area_m2", sel["items"][0]["geometry"])
        self.assertIn("center_meters", sel["items"][0]["geometry"])
        self.assertIn("normal", sel["items"][0]["geometry"])

        # Shift+click on an already selected item toggles it off
        self.window.on_face_clicked_in_viewer(b1, 1, bool(Qt.ShiftModifier))
        sel2 = self.bridge.dispatch("get_user_selection", {})
        self.assertEqual(len(sel2["items"]), 2)
        self.assertEqual([(it["body_id"], it["index"]) for it in sel2["items"]], [(b1, 0), (b2, 0)])

        # Create frame from most recent selection (item=-1 -> b2, face 0)
        created = self.bridge.dispatch("create_frame_from_selection", {"item": -1, "name": "PickedFrame"})
        self.assertEqual(created["name"], "PickedFrame")
        self.assertEqual(created["body_id"], b2)
        self.assertEqual(created["created_by"], "agent")
        self.assertIn("PickedFrame", self.window.created_frames)

        # Clear selection
        cleared = self.bridge.dispatch("clear_user_selection", {})
        self.assertEqual(cleared["cleared"], 2)
        self.assertEqual(self.bridge.dispatch("get_user_selection", {})["items"], [])

    def test_highlight_does_not_alter_user_selection(self):
        b1, b2 = self._first_two_bodies()
        self.window.on_face_clicked_in_viewer(b1, 0, False)
        before = self.bridge.dispatch("get_user_selection", {})

        res = self.bridge.dispatch(
            "highlight",
            {
                "items": [{"kind": "face", "body_id": b2, "index": 0}],
                "color": "orange",
                "label": "Candidate bore",
            },
        )
        self.assertEqual(res["highlighted"], 1)
        self.assertEqual(self.window.agent_highlight_renderer.count, 1)
        # User selection must be untouched
        self.assertEqual(self.bridge.dispatch("get_user_selection", {}), before)

        cleared = self.bridge.dispatch("clear_highlights", {})
        self.assertEqual(cleared["cleared"], 1)
        self.assertEqual(self.window.agent_highlight_renderer.count, 0)
        self.assertEqual(self.bridge.dispatch("get_user_selection", {}), before)

    def test_request_pick_complete_and_cancel(self):
        b1, b2 = self._first_two_bodies()
        # Complete path (count=2)
        op = self.bridge.dispatch(
            "request_pick",
            {"prompt": "Pick two mating faces", "kind": "face", "count": 2},
        )
        self.assertEqual(op["status"], "running")
        self.assertTrue(self.window.pick_banner.isVisible())

        self.window.on_face_clicked_in_viewer(b1, 0, False)
        still = self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})
        self.assertEqual(still["status"], "running")

        self.window.on_face_clicked_in_viewer(b2, 0, False)
        done = self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})
        self.assertEqual(done["status"], "completed")
        self.assertEqual(len(done["result"]["items"]), 2)
        self.assertFalse(self.window.pick_banner.isVisible())

        # Cancel path
        op2 = self.bridge.dispatch(
            "request_pick",
            {"prompt": "Pick a face or cancel", "kind": "face", "count": 1},
        )
        self.assertEqual(op2["status"], "running")
        self.assertTrue(self.window.pick_banner.isVisible())

        self.window.pick_banner_cancel_btn.click()
        QCoreApplication.processEvents()
        cancelled = self.bridge.dispatch("get_operation", {"operation_id": op2["operation_id"]})
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertFalse(self.window.pick_banner.isVisible())

    def test_propose_joint_accept_reject_and_provenance_save_load(self):
        b1, b2 = self._first_two_bodies()

        # Propose joint 1 -> accept
        p1 = self.bridge.dispatch(
            "propose_joint",
            {
                "name": "ProposedHinge",
                "joint_type": "REVOLUTE",
                "body1_id": b1,
                "body2_id": b2,
                "frame1": {"kind": "face", "body_id": b1, "index": 0},
                "frame2": {"kind": "face", "body_id": b2, "index": 0},
                "rationale": "Coaxial bores between body 1 and body 2",
            },
        )
        self.assertEqual(p1["status"], "pending")
        self.assertTrue(self.window.property_panel.proposals_group.isVisible())

        # Propose joint 2 -> reject
        p2 = self.bridge.dispatch(
            "propose_joint",
            {
                "name": "RejectedJoint",
                "joint_type": "FIXED",
                "body1_id": b1,
                "body2_id": b2,
                "frame1": {"kind": "face", "body_id": b1, "index": 1},
                "frame2": {"kind": "face", "body_id": b2, "index": 1},
                "rationale": "Test rejection",
            },
        )
        self.assertEqual(p2["status"], "pending")

        # Accept p1
        accepted = self.window.accept_proposal(p1["id"])
        self.assertEqual(accepted["status"], "accepted")
        self.assertEqual(accepted["joint_name"], "ProposedHinge")
        self.assertIn("ProposedHinge", self.window.joints)
        self.assertEqual(self.window.joints["ProposedHinge"].created_by, "agent-proposed")
        # Wait for the topology-change background solve to settle before further bridge mutations
        self.assertTrue(
            spin_until(lambda: self.window.controller.scheduler.queue.active is None, 30000),
            "Timed out waiting for background topology solve",
        )

        # Reject p2
        rejected = self.window.reject_proposal(p2["id"])
        self.assertEqual(rejected["status"], "rejected")
        self.assertNotIn("RejectedJoint", self.window.joints)
        self.assertFalse(self.window.property_panel.proposals_group.isVisible())

        # list_proposals reflects statuses
        listed = self.bridge.dispatch("list_proposals", {})["proposals"]
        by_id = {p["id"]: p for p in listed}
        self.assertEqual(by_id[p1["id"]]["status"], "accepted")
        self.assertEqual(by_id[p1["id"]]["joint_name"], "ProposedHinge")
        self.assertEqual(by_id[p2["id"]]["status"], "rejected")

        # Also create a direct agent frame to test "agent" provenance
        self.bridge.dispatch("create_frame_from_face", {"body_id": b1, "face_index": 0, "name": "DirectAgentFrame"})

        # Verify get_state exposes created_by
        state = self.bridge.dispatch("get_state", {})
        joints_by_name = {j["name"]: j for j in state["joints"]}
        frames_by_name = {f["name"]: f for f in state["frames"]}
        self.assertEqual(joints_by_name["ProposedHinge"]["created_by"], "agent-proposed")
        self.assertEqual(frames_by_name["DirectAgentFrame"]["created_by"], "agent")

        # Save project and reload -> provenance survives, transient proposals cleared
        proj_path = str(Path(self._tmpdir.name) / "collab_test.mbdp")
        self.bridge.dispatch("save_project", {"path": proj_path, "overwrite": True})

        load_op = self.bridge.dispatch("load_project", {"path": proj_path})
        ok = spin_until(
            lambda: self.bridge.dispatch("get_operation", {"operation_id": load_op["operation_id"]})["status"] != "running",
            timeout_ms=30000,
        )
        self.assertTrue(ok, "Timed out reloading project")
        self.assertEqual(
            self.bridge.dispatch("get_operation", {"operation_id": load_op["operation_id"]})["status"],
            "completed",
        )

        # Transient proposals must be cleared on load_project
        self.assertEqual(self.bridge.dispatch("list_proposals", {})["proposals"], [])

        # Provenance must survive save/load
        reloaded_state = self.bridge.dispatch("get_state", {})
        r_joints = {j["name"]: j for j in reloaded_state["joints"]}
        r_frames = {f["name"]: f for f in reloaded_state["frames"]}
        self.assertEqual(r_joints["ProposedHinge"]["created_by"], "agent-proposed")
        self.assertEqual(r_frames["DirectAgentFrame"]["created_by"], "agent")

    def test_suggest_joints_and_propose_suggestions(self):
        res = self.bridge.dispatch("suggest_joints", {"min_confidence": 0.3})
        suggs = res["suggestions"]
        self.assertGreater(len(suggs), 0)
        rev = [s for s in suggs if s["joint_type"] == "REVOLUTE"]
        self.assertGreater(len(rev), 0)

        # Turn first suggestion into a proposal
        proposed = self.bridge.dispatch("propose_suggestions", {"ids": [rev[0]["id"]]})
        self.assertEqual(len(proposed["proposals"]), 1)
        prop = proposed["proposals"][0]
        self.assertEqual(prop["status"], "pending")
        self.assertEqual(prop["joint_type"], "REVOLUTE")

        # Withdraw it
        withdrawn = self.bridge.dispatch("withdraw_proposal", {"proposal_id": prop["id"]})
        self.assertEqual(withdrawn["status"], "withdrawn")


if __name__ == "__main__":
    unittest.main()
