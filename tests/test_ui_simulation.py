"""Offscreen GUI tests for layout, simulation controls, and force element UI."""

from __future__ import annotations
import os

# Keep the app's QSettings (native format, ~/.config) out of the user's real config.
import tempfile as _tempfile
os.environ["XDG_CONFIG_HOME"] = _tempfile.mkdtemp(prefix="mbd-test-config-")

import math
from pathlib import Path
import sys
import tempfile
import unittest
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as _main_mod  # noqa: F401
from main import MainWindow

from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication

from core.data_structures import Frame, Joint, JointType
from core.force_elements import Bushing, SpringDamper, TorsionalSpringDamper
from core.kinematics import capture_joint_markers
from gui.control_bridge import ApplicationControlBridge
from gui.force_element_dialogs import (
    BushingDialog,
    SpringDamperDialog,
    TorsionalSpringDialog,
)
from tests.kinematics_fixtures import (
    GROUND_POSE,
    Ry,
    joint_world_frame,
    make_body,
    make_state,
    pose_of,
)
from tests.test_dynamics import set_box_mass_props
from tests.test_mcp_control import spin_until


def _install_pendulum_into_window(window: MainWindow, *, tilt_deg: float = 20.0, volume_zero: bool = False):
    """Populate a MainWindow with a single rigid pendulum body, joint, and frames."""
    d = 0.5
    body = make_body(1, origin=[0.0, 0.0, -d], name="PendulumLink")
    if volume_zero:
        body.volume = 0.0
        body.inertia_tensor = np.eye(3)
    else:
        set_box_mass_props(body, 0.06, 0.08, 1.0, density=None)

    state = make_state([body])
    joint = Joint("hinge", JointType.REVOLUTE, -1, 1, joint_world_frame([0.0, 0.0, 0.0]), axis="+Y")
    capture_joint_markers(joint, GROUND_POSE, pose_of(state, 1))

    if tilt_deg != 0.0:
        R0 = Ry(tilt_deg)
        p0 = R0 @ np.array([0.0, 0.0, -d])
        state.set_body_pose(1, p0, R0)

    window.document.replace_bodies([body])
    window.document.state = state
    window.document.add_joint(joint)
    window.document.add_frame(Frame(origin=[0.0, 0.0, 0.0], name="F_pivot"), -1, "world")
    window.document.add_frame(Frame(origin=[0.0, 0.0, -d], name="F_tip"), 1, "world")
    window.body_tree.update_bodies(window.bodies)
    window.body_tree.update_frames(window.created_frames.values())
    window.body_tree.update_joints_list(window.joints.values())
    window.body_tree.update_force_elements_list(window.document.force_elements.values())
    return body, joint, state


class UISimulationAndLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, self._tmpdir.name)
        QSettings("MBD-PreProcessor", "MBD-PreProcessor").clear()
        self.window = MainWindow()
        self.window.resize(1600, 900)
        self.window.show()
        QCoreApplication.processEvents()
        # Resizes and the first-show splitter layout are applied asynchronously.
        # The window may be clamped to the screen (1440 px offscreen).
        target = min(1600, self.window.screen().availableGeometry().width())
        spin_until(lambda: sum(self.window.main_splitter.sizes()) >= 0.9 * target, 5000)

    def tearDown(self):
        w = self.window
        w.dynamics_player.stop()
        w.dynamics_player.release()
        w.close()
        self.assertTrue(spin_until(lambda: w.controller.scheduler.is_stopped, 10000))
        w.deleteLater()
        QCoreApplication.processEvents()
        self._tmpdir.cleanup()

    def test_splitter_initial_sizes_and_panel_toggles(self):
        sizes = self.window.main_splitter.sizes()
        self.assertEqual(len(sizes), 3)
        total = sum(sizes)
        self.assertGreaterEqual(total, 0.9 * min(1600, self.window.screen().availableGeometry().width()))
        # Viewer >= 60% of the width; left panel <= 260 px
        self.assertGreaterEqual(sizes[1] / total, 0.60, f"Viewer share too small: {sizes}")
        self.assertLessEqual(sizes[0], 260, f"Left panel too wide: {sizes}")

        # View menu toggles hide and show panels
        self.assertTrue(self.window.show_model_tree_action.isChecked())
        self.assertTrue(self.window.show_properties_action.isChecked())
        self.window.show_model_tree_action.setChecked(False)
        QCoreApplication.processEvents()
        self.assertFalse(self.window.body_tree.isVisible())
        self.window.show_model_tree_action.setChecked(True)
        QCoreApplication.processEvents()
        self.assertTrue(self.window.body_tree.isVisible())

        self.window.show_properties_action.setChecked(False)
        QCoreApplication.processEvents()
        self.assertFalse(self.window.property_panel.isVisible())
        self.window.show_properties_action.setChecked(True)
        QCoreApplication.processEvents()
        self.assertTrue(self.window.property_panel.isVisible())

    def test_simulation_toolbar_play_pause_reset_edit_lock_and_settings(self):
        w = self.window
        # Toolbar and actions exist and are visible by default
        self.assertTrue(w.simulation_toolbar.isVisible())
        self.assertTrue(w.sim_play_pause_action.isVisible())
        self.assertTrue(w.sim_step_action.isVisible())
        self.assertTrue(w.sim_reset_action.isVisible())
        self.assertFalse(w.julia_console_dock.isVisible())
        self.assertFalse(w.sim_settings_dock.isVisible())

        body, _joint, state = _install_pendulum_into_window(w, tilt_deg=25.0)
        p_init = state.get_body_pose(1).origin.copy()
        R_init = state.get_body_pose(1).rotation_matrix.copy()

        # Play via action
        w.sim_play_pause_action.trigger()
        self.assertTrue(w.dynamics_player.running)

        # Editing actions & body dragging disabled during play
        self.assertFalse(w.create_joint_action.isEnabled())
        self.assertFalse(w.add_spring_damper_action.isEnabled())
        self.assertFalse(w.load_project_action.isEnabled())
        self.assertFalse(w.viewer_3d.dragging_enabled)
        self.assertFalse(w.body_tree._editing_enabled)

        # Let frames advance
        self.assertTrue(spin_until(lambda: len(w.dynamics_player.history) >= 3, 15000))
        p_moved = state.get_body_pose(1).origin.copy()
        self.assertGreater(np.linalg.norm(p_moved - p_init), 1e-4)
        self.assertGreater(w.dynamics_player.t, 0.0)

        # Pause leaves bodies at moved pose and re-enables editing
        w.sim_play_pause_action.trigger()
        self.assertFalse(w.dynamics_player.running)
        self.assertTrue(w.dynamics_player.paused)
        self.assertTrue(w.create_joint_action.isEnabled())
        self.assertTrue(w.viewer_3d.dragging_enabled)
        np.testing.assert_allclose(state.get_body_pose(1).origin, p_moved, atol=1e-12)

        # Changing settings while paused restarts session with new settings on Step/Play
        w.sim_settings_dock.dt_spin.setValue(1.0)  # 1.0 ms
        w.sim_settings_dock.set_gravity(0.0, 0.0, 0.0)
        w.sim_settings_dock.density_spin.setValue(5000.0)
        self.assertTrue(w.dynamics_player._session_dirty)
        w.sim_step_action.trigger()
        QCoreApplication.processEvents()
        self.assertAlmostEqual(w.dynamics_player.config["dt"], 1e-3, places=9)
        self.assertEqual(w.dynamics_player.config["gravity"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(w.dynamics_player.config["default_density"], 5000.0)

        # Reset restores initial poses from the last start
        w.sim_reset_action.trigger()
        QCoreApplication.processEvents()
        np.testing.assert_allclose(state.get_body_pose(1).origin, p_init, atol=1e-12)
        np.testing.assert_allclose(state.get_body_pose(1).rotation_matrix, R_init, atol=1e-12)
        self.assertAlmostEqual(w.dynamics_player.t, 0.0)

    def test_zero_volume_body_reports_error_non_blocking(self):
        w = self.window
        _install_pendulum_into_window(w, tilt_deg=10.0, volume_zero=True)
        w.play_simulation()
        QCoreApplication.processEvents()
        self.assertFalse(w.dynamics_player.running)
        self.assertIn("PendulumLink", w._last_dynamics_error)
        self.assertIsNotNone(w._dynamics_error_box)
        self.assertFalse(w._dynamics_error_box.isModal())
        w._dynamics_error_box.close()

    def test_force_element_dialogs_match_bridge_and_tree_edit_delete(self):
        w = self.window
        _install_pendulum_into_window(w, tilt_deg=0.0)

        sock = "mbd-ui-test-" + uuid.uuid4().hex
        bridge = ApplicationControlBridge(w, sock)
        try:
            # Verify control bridge shares MainWindow's DynamicsPlayer
            self.assertIs(bridge.dynamics, w.dynamics_player)

            all_bodies, frames_by_body = w._collect_element_dialog_inputs()

            # 1) SpringDamper: dialog vs bridge
            sd_dlg = SpringDamperDialog(
                all_bodies,
                frames_by_body,
                existing_names=w.document.force_elements.keys(),
                length_provider=w._measure_frame_distance,
                parent=w,
            )
            sd_dlg.name_input.setText("sd_ui")
            sd_dlg._select_combo_by_data(sd_dlg.body1_combo, -1)
            sd_dlg._select_combo_by_data(sd_dlg.body2_combo, 1)
            sd_dlg._select_frame_combo_by_name(sd_dlg.frame1_combo, "F_pivot")
            sd_dlg._select_frame_combo_by_name(sd_dlg.frame2_combo, "F_tip")
            sd_dlg.stiffness_spin.setValue(250.0)
            sd_dlg.damping_spin.setValue(3.5)
            sd_dlg.use_current_length_check.setChecked(True)
            sd_dlg.preload_spin.setValue(-1.25)
            sd_dlg.accept()
            self.assertEqual(sd_dlg.result(), sd_dlg.DialogCode.Accepted)
            el_ui = w._apply_spring_damper_data(sd_dlg.get_data())

            bridge.dispatch("create_spring_damper", {
                "name": "sd_bridge",
                "body1_id": -1,
                "body2_id": 1,
                "frame1_name": "F_pivot",
                "frame2_name": "F_tip",
                "stiffness": 250.0,
                "damping": 3.5,
                "preload": -1.25,
            })
            el_br = w.document.force_elements["sd_bridge"]
            self.assertIsInstance(el_ui, SpringDamper)
            self.assertEqual((el_ui.body1_id, el_ui.body2_id), (el_br.body1_id, el_br.body2_id))
            self.assertAlmostEqual(el_ui.stiffness, el_br.stiffness)
            self.assertAlmostEqual(el_ui.damping, el_br.damping)
            self.assertAlmostEqual(el_ui.free_length, el_br.free_length, places=9)
            self.assertAlmostEqual(el_ui.preload, el_br.preload)
            np.testing.assert_allclose(el_ui.marker1.origin, el_br.marker1.origin)
            np.testing.assert_allclose(el_ui.marker2.origin, el_br.marker2.origin)

            # 2) TorsionalSpring: dialog (deg) vs bridge (rad)
            rs_dlg = TorsionalSpringDialog(
                all_bodies,
                frames_by_body,
                existing_names=w.document.force_elements.keys(),
                parent=w,
            )
            rs_dlg.name_input.setText("rs_ui")
            rs_dlg._select_combo_by_data(rs_dlg.body1_combo, -1)
            rs_dlg._select_combo_by_data(rs_dlg.body2_combo, 1)
            rs_dlg._select_frame_combo_by_name(rs_dlg.frame_combo, "F_pivot")
            rs_dlg.axis_combo.setCurrentText("+Y")
            rs_dlg.stiffness_spin.setValue(18.0)
            rs_dlg.damping_spin.setValue(0.75)
            rs_dlg.free_angle_spin.setValue(30.0)  # 30 deg -> pi/6 rad
            rs_dlg.preload_spin.setValue(0.4)
            rs_dlg.accept()
            self.assertEqual(rs_dlg.result(), rs_dlg.DialogCode.Accepted)
            rs_ui = w._apply_torsional_spring_data(rs_dlg.get_data())

            bridge.dispatch("create_torsional_spring", {
                "name": "rs_bridge",
                "body1_id": -1,
                "body2_id": 1,
                "frame_name": "F_pivot",
                "axis": "+Y",
                "stiffness": 18.0,
                "damping": 0.75,
                "free_angle": math.radians(30.0),
                "preload": 0.4,
            })
            rs_br = w.document.force_elements["rs_bridge"]
            self.assertIsInstance(rs_ui, TorsionalSpringDamper)
            self.assertEqual(rs_ui.axis, rs_br.axis)
            self.assertAlmostEqual(rs_ui.stiffness, rs_br.stiffness)
            self.assertAlmostEqual(rs_ui.damping, rs_br.damping)
            self.assertAlmostEqual(rs_ui.free_angle, rs_br.free_angle, places=9)
            self.assertAlmostEqual(rs_ui.preload, rs_br.preload)
            np.testing.assert_allclose(rs_ui.marker1.origin, rs_br.marker1.origin)
            np.testing.assert_allclose(rs_ui.marker2.origin, rs_br.marker2.origin)

            # 3) Bushing: dialog vs bridge
            bu_dlg = BushingDialog(
                all_bodies,
                frames_by_body,
                existing_names=w.document.force_elements.keys(),
                parent=w,
            )
            bu_dlg.name_input.setText("bu_ui")
            bu_dlg._select_combo_by_data(bu_dlg.body1_combo, -1)
            bu_dlg._select_combo_by_data(bu_dlg.body2_combo, 1)
            bu_dlg._select_frame_combo_by_name(bu_dlg.frame_combo, "F_tip")
            bu_dlg.kt_group.set_values((1e4, 2e4, 3e4))
            bu_dlg.ct_group.set_values((10.0, 10.0, 10.0))
            bu_dlg.kr_group.set_values((50.0, 60.0, 70.0))
            bu_dlg.cr_group.set_values((0.5, 0.5, 0.5))
            bu_dlg.accept()
            self.assertEqual(bu_dlg.result(), bu_dlg.DialogCode.Accepted)
            bu_ui = w._apply_bushing_data(bu_dlg.get_data())

            bridge.dispatch("create_bushing", {
                "name": "bu_bridge",
                "body1_id": -1,
                "body2_id": 1,
                "frame_name": "F_tip",
                "translational_stiffness": [1e4, 2e4, 3e4],
                "translational_damping": [10.0, 10.0, 10.0],
                "rotational_stiffness": [50.0, 60.0, 70.0],
                "rotational_damping": [0.5, 0.5, 0.5],
            })
            bu_br = w.document.force_elements["bu_bridge"]
            self.assertIsInstance(bu_ui, Bushing)
            np.testing.assert_allclose(bu_ui.translational_stiffness, bu_br.translational_stiffness)
            np.testing.assert_allclose(bu_ui.translational_damping, bu_br.translational_damping)
            np.testing.assert_allclose(bu_ui.rotational_stiffness, bu_br.rotational_stiffness)
            np.testing.assert_allclose(bu_ui.rotational_damping, bu_br.rotational_damping)
            np.testing.assert_allclose(bu_ui.marker1.origin, bu_br.marker1.origin)
            np.testing.assert_allclose(bu_ui.marker2.origin, bu_br.marker2.origin)

            # Tree lists all 6 elements under "Springs & Dampers"
            self.assertEqual(w.body_tree.force_elements_group.childCount(), 6)

            # Selecting in tree updates property panel
            w.body_tree.select_force_element("sd_ui")
            self.assertTrue(w.property_panel.force_element_group.isVisible())
            self.assertEqual(w.property_panel.fe_name_label.text(), "sd_ui")

            # Edit via prefilled dialog replaces the element
            edit_dlg = SpringDamperDialog(
                all_bodies,
                frames_by_body,
                existing_names=w.document.force_elements.keys(),
                existing=w.document.force_elements["sd_ui"],
                length_provider=w._measure_frame_distance,
                parent=w,
            )
            self.assertAlmostEqual(edit_dlg.stiffness_spin.value(), 250.0)
            edit_dlg.stiffness_spin.setValue(400.0)
            edit_dlg.accept()
            self.assertEqual(edit_dlg.result(), edit_dlg.DialogCode.Accepted)
            w._apply_spring_damper_data(edit_dlg.get_data(), replace_name="sd_ui")
            self.assertAlmostEqual(w.document.force_elements["sd_ui"].stiffness, 400.0)

            # Delete from tree signal removes from document, tree, and renderer
            w.body_tree.delete_force_element_requested.emit("sd_ui")
            self.assertNotIn("sd_ui", w.document.force_elements)
            self.assertNotIn("sd_ui", w.force_element_renderer.element_objects)
            self.assertEqual(w.body_tree.force_elements_group.childCount(), 5)

            # Deleting frame cleans up dependent elements
            w.on_frame_deleted("F_tip")
            self.assertNotIn("sd_bridge", w.document.force_elements)
            self.assertNotIn("bu_ui", w.document.force_elements)
            self.assertNotIn("bu_bridge", w.document.force_elements)
            # Elements using F_pivot remain
            self.assertIn("rs_ui", w.document.force_elements)
            self.assertIn("rs_bridge", w.document.force_elements)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
