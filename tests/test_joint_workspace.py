"""Offscreen Qt integration tests for the three-view modeless joint workspace."""

from __future__ import annotations

import os
import tempfile as _tempfile

# Keep QSettings isolated from the user's real config.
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

from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication

from gui.body_tree_widget import BodyTreeWidget
from gui.control_bridge import ApplicationControlBridge
from tests.test_mcp_control import spin_until


class JointWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, self._tmpdir.name)
        QSettings("MBD-PreProcessor", "MBD-PreProcessor").clear()

        self.window = MainWindow()
        self.window.resize(1400, 850)
        self.window.show()
        QCoreApplication.processEvents()

        self.socket_name = "mbd-joint-ws-test-" + uuid.uuid4().hex
        self.bridge = ApplicationControlBridge(self.window, self.socket_name)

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

    def _select_body_in_combo(self, combo, body_id: int):
        idx = combo.findData(int(body_id))
        self.assertGreaterEqual(idx, 0, f"Body {body_id} not found in combo")
        combo.setCurrentIndex(idx)
        QCoreApplication.processEvents()

    def test_open_workspace_shows_two_body_views_with_expected_bodies(self):
        w = self.window
        ws = w.joint_workspace
        # Body views are created lazily only when workspace opens.
        self.assertFalse(ws.is_active)
        self.assertIsNone(ws.body1_view)
        self.assertIsNone(ws.body2_view)

        w.create_joint()
        QCoreApplication.processEvents()

        self.assertTrue(ws.is_active)
        self.assertIsNotNone(ws.dialog)
        self.assertIsNotNone(ws.body1_view)
        self.assertIsNotNone(ws.body2_view)
        self.assertTrue(ws.right_splitter.isVisible())
        self.assertTrue(ws.body1_view.isVisible())
        self.assertTrue(ws.body2_view.isVisible())
        self.assertTrue(ws.dock.isVisible())
        self.assertTrue(w.viewer_3d.isVisible())

        # Body dragging must be disabled in both body views.
        self.assertFalse(ws.body1_view.viewer.dragging_enabled)
        self.assertFalse(ws.body2_view.viewer.dragging_enabled)

        # Both slots start empty until the user picks bodies.
        self.assertIsNone(ws.dialog.body1_combo.currentData())
        self.assertIsNone(ws.dialog.body2_combo.currentData())
        self.assertIsNone(ws.body1_view.current_body_id)
        self.assertIsNone(ws.body2_view.current_body_id)
        self.assertIn("click a body", ws.body1_view.title_label.text())
        self.assertFalse(ws.dialog.create_button.isEnabled())

        # Ground can still be chosen from the drop-down.
        first_body = w.bodies[0]
        self._select_body_in_combo(ws.dialog.body1_combo, -1)
        self._select_body_in_combo(ws.dialog.body2_combo, first_body.id)
        self.assertEqual(ws.body1_view.current_body_id, -1)
        self.assertIsNone(ws.body1_view.body_ais)
        self.assertIn("Ground — uses the world frame", ws.body1_view.title_label.text())
        self.assertIn(w.world_frame.name, ws.body1_view.frame_renderer.frame_shapes)

        self.assertEqual(ws.body2_view.current_body_id, first_body.id)
        self.assertIsNotNone(ws.body2_view.body_ais)
        self.assertEqual(ws.body2_view.title_label.text(), f"Body 2: {first_body.name}")
        if first_body.local_frame is not None:
            self.assertIn(first_body.local_frame.name, ws.body2_view.frame_renderer.frame_shapes)

        # Opening again focuses the existing workspace rather than creating a second one.
        existing_dialog = ws.dialog
        w.create_joint()
        QCoreApplication.processEvents()
        self.assertIs(ws.dialog, existing_dialog)

    def test_changing_body1_combo_swaps_shown_body(self):
        w = self.window
        ws = w.joint_workspace
        w.create_joint()
        QCoreApplication.processEvents()

        b0, b1 = w.bodies[0], w.bodies[1]
        self._select_body_in_combo(ws.dialog.body2_combo, b0.id)
        self._select_body_in_combo(ws.dialog.body1_combo, b1.id)

        self.assertEqual(ws.body1_view.current_body_id, b1.id)
        self.assertEqual(ws.body1_view.title_label.text(), f"Body 1: {b1.name}")
        self.assertIsNotNone(ws.body1_view.body_ais)
        # Must reference the exact same RigidBody instance so sub-shape indices match.
        self.assertIs(ws.body1_view.viewer.bodies_dict.get(b1.id), b1)
        # Body 2 view remains unaffected.
        self.assertEqual(ws.body2_view.current_body_id, b0.id)

        # Switching back to Ground clears the body AIS and shows the Ground label.
        self._select_body_in_combo(ws.dialog.body1_combo, -1)
        self.assertEqual(ws.body1_view.current_body_id, -1)
        self.assertIsNone(ws.body1_view.body_ais)
        self.assertIn("Ground — uses the world frame", ws.body1_view.title_label.text())

    def test_face_click_in_body_view_matches_main_viewer_and_highlights_both(self):
        w = self.window
        ws = w.joint_workspace
        w.create_joint()
        QCoreApplication.processEvents()

        b0, b1 = w.bodies[0], w.bodies[1]
        self._select_body_in_combo(ws.dialog.body1_combo, b0.id)
        self._select_body_in_combo(ws.dialog.body2_combo, b1.id)

        # Switching selection mode in Properties panel propagates to all viewers.
        w.property_panel.mode_dropdown.setCurrentText("Face")
        QCoreApplication.processEvents()
        self.assertEqual(w.viewer_3d.selection_mode, "Face")
        self.assertEqual(ws.body1_view.viewer.selection_mode, "Face")
        self.assertEqual(ws.body2_view.viewer.selection_mode, "Face")

        # Verify body1_view's body mapping shares identical face topology & indexing with viewer_3d.
        main_body = w.viewer_3d.bodies_dict[b0.id]
        view1_body = ws.body1_view.viewer.bodies_dict[b0.id]
        self.assertIs(main_body, view1_body)

        exp_main = TopExp_Explorer(main_body.shape, TopAbs_FACE)
        exp_v1 = TopExp_Explorer(view1_body.shape, TopAbs_FACE)
        face_count = 0
        while exp_main.More() and exp_v1.More():
            f_main = topods.Face(exp_main.Current())
            f_v1 = topods.Face(exp_v1.Current())
            self.assertTrue(f_main.IsEqual(f_v1))
            face_count += 1
            exp_main.Next()
            exp_v1.Next()
        self.assertGreater(face_count, 0)

        # Route a face click from Body 1 view and verify identical selection + dual highlights.
        seq_before = w.event_log.latest_seq
        ws.body1_view.viewer.on_face_clicked(b0.id, 0, False)
        QCoreApplication.processEvents()

        self.assertEqual(w.user_selection, [{"kind": "face", "body_id": b0.id, "index": 0}])
        self.assertEqual(w.last_face_selection, (b0.id, 0))
        self.assertEqual([bid for bid, _ in w.face_renderer.highlighted_items], [b0.id])
        self.assertEqual([bid for bid, _ in ws.body1_view.face_renderer.highlighted_items], [b0.id])
        self.assertEqual(ws.body2_view.face_renderer.highlighted_items, [])

        # Shift-click a face in Body 2 view appends without discarding Body 1's selection.
        ws.body2_view.viewer.on_face_clicked(b1.id, 0, True)
        QCoreApplication.processEvents()

        self.assertEqual(
            w.user_selection,
            [
                {"kind": "face", "body_id": b0.id, "index": 0},
                {"kind": "face", "body_id": b1.id, "index": 0},
            ],
        )
        self.assertEqual([bid for bid, _ in w.face_renderer.highlighted_items], [b0.id, b1.id])
        self.assertEqual([bid for bid, _ in ws.body1_view.face_renderer.highlighted_items], [b0.id])
        self.assertEqual([bid for bid, _ in ws.body2_view.face_renderer.highlighted_items], [b1.id])

        events = w.event_log.since(seq_before, kinds=["selection_changed"])
        self.assertEqual(len(events), 2)

        # Same click routed through main viewer produces the identical selection tuple.
        w.viewer_3d.on_face_clicked(b0.id, 0, False)
        QCoreApplication.processEvents()
        self.assertEqual(w.user_selection, [{"kind": "face", "body_id": b0.id, "index": 0}])
        self.assertEqual(w.last_face_selection, (b0.id, 0))

        # Perform a real OCC sub-shape pick in Body 1 view (scan a small grid around center
        # in case the link center is a through-hole) and verify it records a valid (b0.id, idx).
        w.clear_user_selection(emit_event=False)
        v1 = ws.body1_view.viewer
        v1._display.FitAll()
        QCoreApplication.processEvents()
        vw, vh = max(v1.width(), 100), max(v1.height(), 100)
        picked = False
        for fx in (0.5, 0.35, 0.65, 0.25, 0.75, 0.45, 0.55):
            for fy in (0.5, 0.4, 0.6, 0.3, 0.7):
                v1._select_at_position(int(vw * fx), int(vh * fy), append=False)
                if w.user_selection:
                    picked = True
                    break
            if picked:
                break
        self.assertTrue(picked, "Expected real OCC face pick in Body 1 view to hit Body 0")
        entry = w.user_selection[-1]
        self.assertEqual(entry["kind"], "face")
        self.assertEqual(entry["body_id"], b0.id)
        self.assertGreaterEqual(entry["index"], 0)
        self.assertLess(entry["index"], len(w.face_properties_map[b0.id]))

    def test_create_frame_from_selection_and_live_refresh(self):
        w = self.window
        ws = w.joint_workspace
        w.create_joint()
        QCoreApplication.processEvents()

        b0, b1 = w.bodies[0], w.bodies[1]
        self._select_body_in_combo(ws.dialog.body1_combo, b0.id)
        self._select_body_in_combo(ws.dialog.body2_combo, b1.id)
        w.property_panel.mode_dropdown.setCurrentText("Face")
        QCoreApplication.processEvents()

        # Clicking with no selection shows inline panel message (not a modal box).
        frames_before = len(w.created_frames)
        ws.dialog.create_frame1_button.click()
        QCoreApplication.processEvents()
        self.assertEqual(len(w.created_frames), frames_before)
        self.assertTrue(ws.dialog.frame1_feedback_label.isVisible())
        self.assertIn(b0.name, ws.dialog.frame1_feedback_label.text())

        # Selecting on Body 2 and clicking Body 1's button still prompts for Body 1.
        ws.body2_view.viewer.on_face_clicked(b1.id, 0, False)
        QCoreApplication.processEvents()
        ws.dialog.create_frame1_button.click()
        QCoreApplication.processEvents()
        self.assertEqual(len(w.created_frames), frames_before)
        self.assertTrue(ws.dialog.frame1_feedback_label.isVisible())

        # Clicking Body 2's button creates a frame on Body 2 and selects it in Frame 2 combo.
        ws.dialog.create_frame2_button.click()
        QCoreApplication.processEvents()
        self.assertEqual(len(w.created_frames), frames_before + 1)
        opt2 = ws.dialog.frame2_combo.currentData()
        self.assertIsNotNone(opt2)
        self.assertEqual(opt2.owner_body_id, b1.id)
        self.assertTrue(opt2.name.startswith(f"Frame_B{b1.id}_F0"))
        self.assertIn(opt2.name, ws.body2_view.frame_renderer.frame_shapes)
        self.assertFalse(ws.dialog.frame2_feedback_label.isVisible())

        # Selecting on Body 1 and clicking Body 1's button creates & selects frame on Body 1.
        ws.body1_view.viewer.on_face_clicked(b0.id, 0, False)
        QCoreApplication.processEvents()
        ws.dialog.create_frame1_button.click()
        QCoreApplication.processEvents()
        opt1 = ws.dialog.frame1_combo.currentData()
        self.assertIsNotNone(opt1)
        self.assertEqual(opt1.owner_body_id, b0.id)
        self.assertTrue(opt1.name.startswith(f"Frame_B{b0.id}_F0"))
        self.assertIn(opt1.name, ws.body1_view.frame_renderer.frame_shapes)
        self.assertFalse(ws.dialog.frame1_feedback_label.isVisible())

        # Deleting a frame while the dialog is open refreshes the combo.
        deleted_name = opt1.name
        w.on_frame_deleted(deleted_name)
        QCoreApplication.processEvents()
        remaining_names = [
            ws.dialog.frame1_combo.itemData(i).name
            for i in range(ws.dialog.frame1_combo.count())
        ]
        self.assertNotIn(deleted_name, remaining_names)

    def test_workspace_opens_with_empty_frames_and_creates_joint(self):
        w = self.window
        ws = w.joint_workspace
        b0, b1 = w.bodies[0], w.bodies[1]
        # Remove local_frame from b0 to verify the old "Joint Frames Needed" gate is gone.
        saved_local = b0.local_frame
        b0.local_frame = None
        try:
            w.create_joint()
            QCoreApplication.processEvents()
            self.assertTrue(ws.is_active)

            self._select_body_in_combo(ws.dialog.body1_combo, b0.id)
            self._select_body_in_combo(ws.dialog.body2_combo, b1.id)
            self.assertEqual(ws.dialog.frame1_combo.count(), 0)
            self.assertFalse(ws.dialog.create_button.isEnabled())
            self.assertFalse(ws.dialog.assemble_button.isEnabled())

            # Pick a face on b0 and create a frame inside the workflow.
            w.property_panel.mode_dropdown.setCurrentText("Face")
            ws.body1_view.viewer.on_face_clicked(b0.id, 0, False)
            ws.dialog.create_frame1_button.click()
            QCoreApplication.processEvents()

            self.assertEqual(ws.dialog.frame1_combo.count(), 1)
            self.assertTrue(ws.dialog.create_button.isEnabled())

            ws.dialog.name_input.setText("Workspace_Test_Joint")
            ws.dialog.create_button.click()
            QCoreApplication.processEvents()

            self.assertIn("Workspace_Test_Joint", w.joints)
            self.assertFalse(ws.is_active)
            self.assertFalse(ws.right_splitter.isVisible())
            self.assertFalse(ws.dock.isVisible())
            self.assertNotIn(w.joint_renderer.PREVIEW_KEY, w.joint_renderer.joint_objects)
        finally:
            b0.local_frame = saved_local

    def test_close_restores_single_view_clears_preview_and_reuses_widgets(self):
        w = self.window
        ws = w.joint_workspace
        w.create_joint()
        QCoreApplication.processEvents()

        view1_ref = ws.body1_view
        view2_ref = ws.body2_view
        self._select_body_in_combo(ws.dialog.body1_combo, -1)
        self._select_body_in_combo(ws.dialog.body2_combo, w.bodies[0].id)
        # With Ground + Body 0 both having frames, preview should be drawn.
        self.assertIn(w.joint_renderer.PREVIEW_KEY, w.joint_renderer.joint_objects)

        # Capture window with all 3 views visible.
        cap = self.bridge.dispatch("capture_window", {})
        cap_path = Path(cap["path"])
        try:
            self.assertTrue(cap_path.exists())
            self.assertGreater(cap_path.stat().st_size, 0)
        finally:
            cap_path.unlink(missing_ok=True)

        # Cancel tears down the workspace and clears the joint preview.
        ws.dialog.cancel_button.click()
        QCoreApplication.processEvents()

        self.assertFalse(ws.is_active)
        self.assertFalse(ws.right_splitter.isVisible())
        self.assertFalse(ws.dock.isVisible())
        self.assertTrue(w.viewer_3d.isVisible())
        self.assertNotIn(w.joint_renderer.PREVIEW_KEY, w.joint_renderer.joint_objects)

        # Re-opening reuses the lazily created body view widgets.
        w.create_joint()
        QCoreApplication.processEvents()
        self.assertIs(ws.body1_view, view1_ref)
        self.assertIs(ws.body2_view, view2_ref)
        ws.close()
        QCoreApplication.processEvents()

    def test_assembly_clicks_fill_slots_and_clear_empties_them(self):
        w = self.window
        ws = w.joint_workspace
        w.create_joint()
        QCoreApplication.processEvents()
        d = ws.dialog
        b0, b1, b2 = w.bodies[0], w.bodies[1], w.bodies[2]
        main_viewer = w.viewer_3d

        def slots():
            return d.body1_combo.currentData(), d.body2_combo.currentData()

        # First click in the assembly view fills Body 1, the next fills Body 2.
        main_viewer.on_body_clicked(b2.id)
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (b2.id, None))
        self.assertEqual(ws.body1_view.current_body_id, b2.id)
        # A face pick on another body in the assembly view also fills the next slot.
        main_viewer.on_face_clicked(b0.id, 0, False)
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (b2.id, b0.id))
        self.assertEqual(ws.body2_view.current_body_id, b0.id)
        # Both full: further clicks change nothing until a slot is cleared.
        main_viewer.on_body_clicked(b1.id)
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (b2.id, b0.id))
        # Clicks inside a body view never reassign slots.
        d.clear_side(2)
        ws.body1_view.viewer.on_body_clicked(b1.id)
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (b2.id, None))
        # Per-slot Clear, then the next assembly click refills that slot.
        d.clear1_button.click()
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (None, None))
        self.assertIsNone(ws.body1_view.current_body_id)
        main_viewer.on_body_clicked(b1.id)
        main_viewer.on_body_clicked(b0.id)
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (b1.id, b0.id))
        d.clear_both_button.click()
        QCoreApplication.processEvents()
        self.assertEqual(slots(), (None, None))
        self.assertIn("click a body", ws.body2_view.title_label.text())
        # Closing restores the assembly view's own handlers.
        ws.close()
        QCoreApplication.processEvents()
        self.assertEqual(main_viewer.on_body_clicked, w.on_body_clicked_in_viewer)
        self.assertEqual(main_viewer.on_face_clicked, w.on_face_clicked_in_viewer)

    def test_isolation_api_is_gone(self):
        w = self.window
        for attr in ("on_isolate_body", "on_exit_isolation", "isolation_active", "isolated_body_id"):
            self.assertFalse(hasattr(w, attr), f"MainWindow should not have {attr}")
        for attr in (
            "isolate_body_requested",
            "exit_isolation_requested",
            "_request_isolate_body",
            "_request_exit_isolation",
        ):
            self.assertFalse(hasattr(BodyTreeWidget, attr), f"BodyTreeWidget should not have {attr}")
            self.assertFalse(hasattr(w.body_tree, attr), f"body_tree should not have {attr}")


if __name__ == "__main__":
    unittest.main()
