"""Tests for the Julia console eval protocol op, client helper, and GUI dock."""

from __future__ import annotations
import os

# Keep the app's QSettings (native format, ~/.config) out of the user's real config.
import tempfile as _tempfile
os.environ["XDG_CONFIG_HOME"] = _tempfile.mkdtemp(prefix="mbd-test-config-")

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure Qt plugins are configured before importing PySide6
import main as _main_mod  # noqa: F401

from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication

from core.data_structures import Joint, JointType
from core.dynamics import DynamicsSession
from core.kinematics import KinematicSolver, capture_joint_markers
from core.kinematics.backends.julia_client import get_shared_julia_client
from gui.julia_console import JuliaConsoleDock
from tests.kinematics_fixtures import (
    GROUND_POSE,
    Ry,
    build_pendulum,
    joint_world_frame,
    make_body,
    make_state,
    pose_of,
)
from tests.test_dynamics import set_box_mass_props
from tests.test_mcp_control import spin_until


class JuliaConsoleProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = get_shared_julia_client()
        cls.client.ensure_started()

    def test_eval_returns_result_and_captured_prints(self):
        res = self.client.eval('println("hello stdout"); println(stderr, "hello stderr"); 6 * 7')
        self.assertIsNone(res["error"])
        self.assertIn("hello stdout", res["output"])
        self.assertIn("hello stderr", res["output"])
        self.assertEqual(res["result"].strip(), "42")

        res_nothing = self.client.eval('println("only print"); nothing')
        self.assertIsNone(res_nothing["error"])
        self.assertIn("only print", res_nothing["output"])
        self.assertEqual(res_nothing["result"], "")

    def test_definitions_persist_across_calls(self):
        r1 = self.client.eval("global _console_test_x = 123; _console_test_fn(a) = a + _console_test_x")
        self.assertIsNone(r1["error"])
        r2 = self.client.eval("_console_test_fn(7)")
        self.assertIsNone(r2["error"])
        self.assertEqual(r2["result"].strip(), "130")

    def test_error_does_not_kill_worker_and_solver_still_works(self):
        err_res = self.client.eval('println("before boom"); error("intentional test boom")')
        self.assertIsNotNone(err_res["error"])
        self.assertIn("intentional test boom", err_res["error"])
        self.assertIn("before boom", err_res["output"])
        self.assertEqual(err_res["result"], "")

        # Syntax error also handled cleanly
        syn_res = self.client.eval("function broken(")
        self.assertIsNotNone(syn_res["error"])

        # Kinematic solve still works afterwards
        bodies, joints, state = build_pendulum(True)
        solver = KinematicSolver(bodies, joints, state, linear_solver="sparse")
        try:
            krep = solver.solve_assembly(max_iters=40, tol=1e-9)
            self.assertTrue(krep.finite)
            self.assertTrue(krep.converged)
            self.assertLess(krep.max_residual, 1e-8)
        finally:
            solver.release()

        # Dynamics dyn_step still works afterwards
        body = make_body(1, origin=[0.0, 0.0, -0.5], name="TestPend")
        set_box_mass_props(body, 0.05, 0.05, 1.0, density=7850.0)
        dstate = make_state([body])
        joint = Joint("hinge", JointType.REVOLUTE, -1, 1, joint_world_frame([0.0, 0.0, 0.0]), axis="+Y")
        capture_joint_markers(joint, GROUND_POSE, pose_of(dstate, 1))
        R0 = Ry(10.0)
        dstate.set_body_pose(1, R0 @ np.array([0.0, 0.0, -0.5]), R0)

        dyn = DynamicsSession([body], [joint], dstate, gravity=(0.0, 0.0, -9.81))
        try:
            dyn.initialize()
            drep = dyn.step(1e-3, nsteps=5)
            self.assertTrue(drep.finite)
            self.assertFalse(drep.failed)
            self.assertEqual(drep.steps, 5)
            self.assertGreater(drep.t, 0.0)
        finally:
            dyn.release()

    def test_large_output_does_not_corrupt_protocol(self):
        # Print > 256 KB (well over OS 64 KB pipe buffer)
        res = self.client.eval('for i in 1:6000; println("line_", i, "_0123456789abcdef0123456789abcdef"); end; 999')
        self.assertIsNone(res["error"])
        self.assertEqual(res["result"].strip(), "999")
        self.assertGreater(len(res["output"]), 200_000)
        self.assertIn("line_1_", res["output"])
        self.assertIn("line_6000_", res["output"])

        # Follow-up RPC succeeds cleanly
        ping = self.client.call({"cmd": "ping"})
        self.assertTrue(ping.get("pong"))

    def test_live_sessions_and_engine_modules_reachable(self):
        bodies, joints, state = build_pendulum(False)
        solver = KinematicSolver(bodies, joints, state, linear_solver="sparse")
        try:
            solver.solve_assembly(max_iters=10, tol=1e-9)
            sid = solver._session_id
            res = self.client.eval(
                f'(haskey(sessions, "{sid}"), isdefined(Main, :dyn_sessions), '
                'isdefined(Main, :Engine), isdefined(Main, :Dynamics), '
                'isdefined(Main, :Quat), isdefined(Main, :Constraints), '
                'isdefined(Main, :ForceElements))'
            )
            self.assertIsNone(res["error"])
            self.assertEqual(res["result"].strip(), "(true, true, true, true, true, true, true)")
        finally:
            solver.release()


class JuliaConsoleWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_console_dock_runs_off_gui_thread_and_pauses_resumes_sim(self):
        events = []

        def pause_sim():
            events.append("pause")
            return True

        def resume_sim():
            events.append("resume")

        with tempfile.TemporaryDirectory() as tmpdir:
            QSettings.setDefaultFormat(QSettings.IniFormat)
            QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, tmpdir)
            dock = JuliaConsoleDock(
                pause_simulation=pause_sim,
                resume_simulation=resume_sim,
            )
            try:
                dock.show()
                QCoreApplication.processEvents()
                # Banner appears on first open
                self.assertIn("sessions", dock.output_view.toPlainText())
                self.assertIn("live engine process", dock.output_view.toPlainText())

                completed = []
                dock.eval_completed.connect(completed.append)
                started = dock.run_code('println("widget_hi"); 2 + 3')
                self.assertTrue(started)
                self.assertTrue(spin_until(lambda: len(completed) == 1 and not dock.is_busy, 15000))
                self.assertEqual(completed[0]["result"].strip(), "5")
                self.assertIn("widget_hi", dock.output_view.toPlainText())
                self.assertEqual(events, ["pause", "resume"])
                self.assertIn('println("widget_hi"); 2 + 3', dock.input_edit.history())
            finally:
                dock.shutdown()
                dock.close()
                dock.deleteLater()
                QCoreApplication.processEvents()


if __name__ == "__main__":
    unittest.main()
