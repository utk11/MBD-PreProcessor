"""Unit and integration tests for joint marker resolution, PLANAR/DISTANCE/FIXED-capture joints, and canonical face recognition."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

os.environ.setdefault("XDG_CONFIG_HOME", tempfile.mkdtemp(prefix="mbd-test-config-"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from core.data_structures import Frame, JointType, RigidBody, State
from core.feature_descriptors import describe_face
from core.geometry_utils import FaceProperties, GeometryUtils
from core.joint_factory import JointFrameOption, make_joint, resolve_joint_markers
from core.kinematics.markers import marker_world
from core.kinematics.solver import KinematicSolver
from core.transforms import body_world_pose


def _frame_with_z(origin, z_vec, name="F") -> Frame:
    """Build a frame using the same Global-X projection convention as GeometryUtils.frame_from_face."""
    z = np.asarray(z_vec, dtype=float)
    z = z / np.linalg.norm(z)
    target_x = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(target_x, z))) > 0.99:
        target_x = np.array([0.0, 1.0, 0.0])
    x = target_x - float(np.dot(target_x, z)) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Frame(np.asarray(origin, dtype=float), np.column_stack((x, y, z)), name=name)


def _dummy_body(body_id: int, origin, R=None) -> RigidBody:
    body = RigidBody(body_id, shape=None, name=f"Body_{body_id}")
    body.local_frame = Frame(
        np.asarray(origin, dtype=float),
        np.eye(3) if R is None else np.asarray(R, dtype=float),
        name=f"Body_{body_id}_COM",
    )
    return body


def _make_state_bodies(specs):
    state = State()
    bodies = []
    for bid, origin, R in specs:
        b = _dummy_body(bid, origin, R)
        state.set_body_pose(bid, b.local_frame.origin, b.local_frame.rotation_matrix)
        b.state = state
        bodies.append(b)
    return bodies, state


class JointMarkerResolutionPureTests(unittest.TestCase):
    def test_antiparallel_planes_flip_z(self):
        w1 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "P1")
        w2 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], "P2")
        orig_w1_R = w1.rotation_matrix.copy()
        orig_w2_R = w2.rotation_matrix.copy()

        r1, r2, adj = resolve_joint_markers(JointType.PLANAR, w1, w2, align="auto")
        self.assertGreater(float(np.dot(r1.get_z_axis(), r2.get_z_axis())), 0.999999)
        self.assertTrue(any(a["kind"] == "flip_z" for a in adj))
        # Input frames must not be mutated
        np.testing.assert_allclose(w1.rotation_matrix, orig_w1_R)
        np.testing.assert_allclose(w2.rotation_matrix, orig_w2_R)

    def test_x_twist_straddling_threshold_fixed_no_rotation(self):
        # Two Z axes within 0.3 deg of each other that straddle |dot(X, z)| = 0.99 (~8.11 deg from +X)
        a1 = math.radians(8.0)   # cos = 0.99027 > 0.99 -> uses Global Y
        a2 = math.radians(8.3)   # cos = 0.98953 < 0.99 -> uses Global X (~90 deg X twist!)
        z1 = [math.cos(a1), 0.0, math.sin(a1)]
        z2 = [math.cos(a2), 0.0, math.sin(a2)]
        f1 = _frame_with_z([0.0, 0.0, 0.0], z1, "F1")
        f2 = _frame_with_z([0.0, 0.0, 0.0], z2, "F2")
        # Confirm raw frames actually have ~90 deg X twist
        self.assertLess(abs(float(np.dot(f1.get_x_axis(), f2.get_x_axis()))), 0.2)

        bodies, state = _make_state_bodies([
            (1, [0.0, 0.0, 0.0], np.eye(3)),
            (2, [0.1, 0.0, 0.0], np.eye(3)),
        ])
        opt1 = JointFrameOption("F1", 1, f1, "world")
        opt2 = JointFrameOption("F2", 2, f2, "world")

        joint = make_joint(
            name="J_Fixed", joint_type=JointType.FIXED,
            body1_id=1, body2_id=2, frame1=opt1, frame2=opt2,
            body1=bodies[0], body2=bodies[1], align="auto",
        )
        self.assertTrue(any(a["kind"] == "align_x" for a in joint.adjustments))
        # User frames remain completely untouched
        self.assertLess(abs(float(np.dot(f1.get_x_axis(), f2.get_x_axis()))), 0.2)

        solver = KinematicSolver(bodies, [joint], state=state, locked_body_ids=[1])
        report = solver.solve_assembly(tol=1e-9)
        self.assertTrue(report.converged and report.joint_feasible)
        R2_after = state.get_body_pose(2).rotation_matrix
        # Body 2 should NOT have rotated by ~90 deg (only the tiny 0.3 deg Z tilt)
        rot_angle_deg = math.degrees(math.acos(np.clip((np.trace(R2_after) - 1.0) / 2.0, -1.0, 1.0)))
        self.assertLess(rot_angle_deg, 1.0, f"Unexpected body-2 rotation: {rot_angle_deg:.2f} deg")
        solver.release()

    def test_pin_in_plate_axial_shift_revolute_keeps_body_in_place(self):
        # Pin (10 mm long, centroid at z=5 mm) inside a 5 mm plate hole (centroid at z=2.5 mm)
        f_plate = _frame_with_z([0.0, 0.0, 0.0025], [0.0, 0.0, 1.0], "Hole")
        f_pin = _frame_with_z([0.0, 0.0, 0.0050], [0.0, 0.0, -1.0], "Pin")
        bodies, state = _make_state_bodies([
            (1, [0.0, 0.0, 0.0025], np.eye(3)),
            (2, [0.0, 0.0, 0.0050], np.eye(3)),
        ])
        opt1 = JointFrameOption("Hole", 1, f_plate, "world")
        opt2 = JointFrameOption("Pin", 2, f_pin, "world")

        joint = make_joint(
            name="J_Rev", joint_type=JointType.REVOLUTE,
            body1_id=1, body2_id=2, frame1=opt1, frame2=opt2,
            body1=bodies[0], body2=bodies[1], align="auto", model_size=0.05,
        )
        kinds = {a["kind"] for a in joint.adjustments}
        self.assertIn("flip_z", kinds)
        self.assertIn("axial_shift", kinds)

        p2_before = state.get_body_pose(2).origin.copy()
        solver = KinematicSolver(bodies, [joint], state=state, locked_body_ids=[1])
        report = solver.solve_assembly(tol=1e-9)
        self.assertTrue(report.converged and report.joint_feasible)
        p2_after = state.get_body_pose(2).origin
        self.assertLess(float(np.linalg.norm(p2_after - p2_before)), 1e-8)
        self.assertEqual(report.dof, 1)
        solver.release()

    def test_non_collinear_axes_no_axial_shift(self):
        w1 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "F1")
        # Laterally offset by 50 mm (well outside line_tol)
        w2 = _frame_with_z([0.05, 0.0, 0.02], [0.0, 0.0, 1.0], "F2")
        r1, r2, adj = resolve_joint_markers(JointType.REVOLUTE, w1, w2, align="auto", model_size=0.5)
        self.assertFalse(any(a["kind"] == "axial_shift" for a in adj))
        np.testing.assert_allclose(r2.origin, w2.origin)

    def test_align_none_leaves_markers_unchanged(self):
        w1 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "F1")
        w2 = _frame_with_z([0.0, 0.0, 0.01], [0.0, 0.0, -1.0], "F2")
        r1, r2, adj = resolve_joint_markers(JointType.REVOLUTE, w1, w2, align="none")
        self.assertEqual(adj, [])
        np.testing.assert_allclose(r1.origin, w1.origin)
        np.testing.assert_allclose(r1.rotation_matrix, w1.rotation_matrix)
        np.testing.assert_allclose(r2.origin, w2.origin)
        np.testing.assert_allclose(r2.rotation_matrix, w2.rotation_matrix)

    def test_distance_default_length_and_rejection_of_zero(self):
        f1 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "F1")
        f2 = _frame_with_z([0.3, 0.4, 0.0], [0.0, 1.0, 0.0], "F2")
        bodies, state = _make_state_bodies([
            (1, [0.0, 0.0, 0.0], np.eye(3)),
            (2, [0.3, 0.4, 0.0], np.eye(3)),
        ])
        opt1 = JointFrameOption("F1", 1, f1, "world")
        opt2 = JointFrameOption("F2", 2, f2, "world")

        joint = make_joint(
            name="J_Dist", joint_type=JointType.DISTANCE,
            body1_id=1, body2_id=2, frame1=opt1, frame2=opt2,
            body1=bodies[0], body2=bodies[1],
        )
        self.assertAlmostEqual(joint.length, 0.5, places=12)
        self.assertEqual(joint.adjustments, [])

        # Reject length <= 1e-9 with error mentioning SPHERICAL
        with self.assertRaises(ValueError) as ctx:
            make_joint(
                name="J_BadDist", joint_type=JointType.DISTANCE,
                body1_id=1, body2_id=2, frame1=opt1, frame2=opt2,
                body1=bodies[0], body2=bodies[1], length=0.0,
            )
        self.assertIn("SPHERICAL", str(ctx.exception))

        # Solve and check DOF == 5
        solver = KinematicSolver(bodies, [joint], state=state, locked_body_ids=[1])
        report = solver.solve_assembly(tol=1e-9)
        self.assertTrue(report.converged and report.joint_feasible)
        self.assertEqual(report.dof, 5)
        solver.release()

    def test_fixed_capture_offset_satisfied_at_creation(self):
        f1 = _frame_with_z([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "F1")
        f2 = _frame_with_z([0.25, -0.15, 0.4], [0.0, 1.0, 0.0], "F2")
        f1_orig = (f1.origin.copy(), f1.rotation_matrix.copy())
        f2_orig = (f2.origin.copy(), f2.rotation_matrix.copy())
        bodies, state = _make_state_bodies([
            (1, [0.0, 0.0, 0.0], np.eye(3)),
            (2, [0.25, -0.15, 0.4], np.eye(3)),
        ])
        opt1 = JointFrameOption("F1", 1, f1, "world")
        opt2 = JointFrameOption("F2", 2, f2, "world")

        joint = make_joint(
            name="J_FixCap", joint_type=JointType.FIXED,
            body1_id=1, body2_id=2, frame1=opt1, frame2=opt2,
            body1=bodies[0], body2=bodies[1], offset="capture",
        )
        p2_before = state.get_body_pose(2).origin.copy()
        R2_before = state.get_body_pose(2).rotation_matrix.copy()
        solver = KinematicSolver(bodies, [joint], state=state, locked_body_ids=[1])
        report = solver.solve_assembly(tol=1e-9)
        self.assertTrue(report.converged and report.joint_feasible)
        self.assertEqual(report.dof, 0)
        np.testing.assert_allclose(state.get_body_pose(2).origin, p2_before, atol=1e-10)
        np.testing.assert_allclose(state.get_body_pose(2).rotation_matrix, R2_before, atol=1e-10)
        # User frames untouched
        np.testing.assert_allclose(f1.origin, f1_orig[0])
        np.testing.assert_allclose(f2.origin, f2_orig[0])
        solver.release()

    def test_nurbs_cylinder_canonical_recognition(self):
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
        from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

        cyl_shape = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(10.0, 20.0, 0.0), gp_Dir(0.0, 1.0, 0.0)), 5.0, 30.0
        ).Shape()
        nurbs_shape = BRepBuilderAPI_NurbsConvert(cyl_shape).Shape()
        faces = GeometryUtils.extract_faces(nurbs_shape, unit_scale=0.001)
        cyl_descs = [describe_face(fp) for fp in faces if describe_face(fp)["surface_type"] == "cylinder"]
        self.assertEqual(len(cyl_descs), 1)
        self.assertAlmostEqual(cyl_descs[0]["radius_meters"], 0.005, places=5)

        cyl_fp = next(fp for fp in faces if describe_face(fp)["surface_type"] == "cylinder")
        frame = GeometryUtils.frame_from_face(cyl_fp, name="NurbsCyl", unit_scale=0.001)
        # Z axis should be along cylinder axis (0, 1, 0)
        self.assertGreater(abs(float(np.dot(frame.get_z_axis(), [0.0, 1.0, 0.0]))), 0.9999)


class JointMarkerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import main as _main_mod  # noqa: F401 - configures Qt plugin path
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PySide6.QtCore import QCoreApplication, QSettings
        from gui.control_bridge import ApplicationControlBridge
        from main import MainWindow
        from tests.test_mcp_control import spin_until

        self._spin_until = spin_until
        self._tmpdir = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, self._tmpdir.name)
        QSettings("MBD-PreProcessor", "MBD-PreProcessor").clear()

        self.window = MainWindow()
        self.window.resize(1280, 800)
        self.window.show()
        QCoreApplication.processEvents()

        self.bridge = ApplicationControlBridge(self.window, "mbd-marker-test-" + uuid.uuid4().hex)
        step_path = str(ROOT / "Fourbar_linkage-Assembly.step")
        op = self.bridge.dispatch("load_step", {"path": step_path})
        ok = spin_until(
            lambda: self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})["status"] != "running",
            timeout_ms=30000,
        )
        self.assertTrue(ok)
        self.assertEqual(
            self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})["status"],
            "completed",
        )

    def tearDown(self):
        from PySide6.QtCore import QCoreApplication

        self.bridge.close()
        w = self.window
        w.dynamics_player.stop()
        w.dynamics_player.release()
        w.close()
        self.assertTrue(self._spin_until(lambda: w.controller.scheduler.is_stopped, 30000))
        w.deleteLater()
        QCoreApplication.processEvents()
        self._tmpdir.cleanup()

    def _wait_idle(self):
        ok = self._spin_until(
            lambda: self.window.controller.scheduler.queue.active is None
            and self.window.controller.scheduler.queue.pending is None,
            timeout_ms=30000,
        )
        self.assertTrue(ok, "Timed out waiting for solver scheduler to go idle")

    def _solve_and_wait(self):
        self._wait_idle()
        op = self.bridge.dispatch("solve_assembly", {})
        ok = self._spin_until(
            lambda: self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})["status"] != "running",
            timeout_ms=30000,
        )
        self.assertTrue(ok)
        self._wait_idle()
        return self.bridge.dispatch("get_operation", {"operation_id": op["operation_id"]})

    def test_fourbar_revolute_bridge_and_proposal_zero_body_shift(self):
        # Find a coaxial pin/hole pair on Fourbar_linkage-Assembly.step via suggest_joints
        sugg_res = self.bridge.dispatch("suggest_joints", {"min_confidence": 0.5})
        rev_suggs = [s for s in sugg_res["suggestions"] if s["joint_type"] == "REVOLUTE"]
        self.assertGreaterEqual(len(rev_suggs), 2)
        s0, s1 = rev_suggs[0], rev_suggs[1]

        # Record initial poses of all bodies
        poses_before = {b.id: body_world_pose(b)[0].copy() for b in self.window.bodies}

        # 1) Create via create_frame_from_face + create_joint
        f1 = self.bridge.dispatch("create_frame_from_face", {
            "body_id": s0["body1_id"], "face_index": s0["feature1"]["index"], "name": "PinFace_1",
        })
        f2 = self.bridge.dispatch("create_frame_from_face", {
            "body_id": s0["body2_id"], "face_index": s0["feature2"]["index"], "name": "HoleFace_1",
        })
        j_res = self.bridge.dispatch("create_joint", {
            "name": "Rev_Bridge",
            "joint_type": "REVOLUTE",
            "body1_id": s0["body1_id"],
            "body2_id": s0["body2_id"],
            "frame1_name": f1["name"],
            "frame2_name": f2["name"],
        })
        self.assertIn("adjustments", j_res)
        self._wait_idle()

        # Verify event log contains adjustments for joint_created
        events = self.bridge.dispatch("get_events", {"since": 0, "kinds": ["joint_created"]})["events"]
        self.assertTrue(any(e["data"]["name"] == "Rev_Bridge" and "adjustments" in e["data"] for e in events))

        # 2) Create second REVOLUTE via propose_joint + accept_proposal and verify ghost == accepted markers
        prop = self.bridge.dispatch("propose_joint", {
            "name": "Rev_Proposed",
            "joint_type": "REVOLUTE",
            "body1_id": s1["body1_id"],
            "body2_id": s1["body2_id"],
            "frame1": s1["feature1"],
            "frame2": s1["feature2"],
            "rationale": "Test pin/hole proposal",
        })
        self.assertIn("adjustments", prop)
        listed = self.bridge.dispatch("list_proposals", {})["proposals"]
        self.assertTrue(any(p["id"] == prop["id"] and "adjustments" in p for p in listed))

        ghost_w1, ghost_w2 = self.window._proposal_ghost_frames[prop["id"]]
        self.window.accept_proposal(prop["id"])
        # Wait for accept_proposal's assembly solve to finish
        self.assertTrue(self._spin_until(
            lambda: self.window.controller.scheduler.queue.active is None
            and self.window.controller.scheduler.queue.pending is None,
            timeout_ms=30000,
        ))
        j_prop = self.window.joints["Rev_Proposed"]
        acc_w1 = marker_world(j_prop.marker1, *self.window._body_pose_tuple(j_prop.body1_id))
        acc_w2 = marker_world(j_prop.marker2, *self.window._body_pose_tuple(j_prop.body2_id))
        np.testing.assert_allclose(ghost_w1.origin, acc_w1.origin, atol=1e-5)
        np.testing.assert_allclose(ghost_w2.origin, acc_w2.origin, atol=1e-5)
        np.testing.assert_allclose(ghost_w1.rotation_matrix, acc_w1.rotation_matrix, atol=1e-5)
        np.testing.assert_allclose(ghost_w2.rotation_matrix, acc_w2.rotation_matrix, atol=1e-5)

        # Solve assembly explicitly and confirm no body moved by more than 1e-6 m
        solve_op = self._solve_and_wait()
        self.assertEqual(solve_op["status"], "completed")
        self.assertTrue(solve_op["result"]["converged"])
        self.assertTrue(solve_op["result"]["joint_feasible"])
        for b in self.window.bodies:
            shift = float(np.linalg.norm(body_world_pose(b)[0] - poses_before[b.id]))
            self.assertLess(shift, 1e-6, f"Body {b.id} shifted by {shift:.3e} m")

    def test_planar_distance_dof_and_save_load_roundtrip(self):
        b1 = self.window.bodies[0].id
        b2 = self.window.bodies[1].id
        # Fix body 1 to ground with offset="capture"
        self.bridge.dispatch("create_frame", {"name": "G_F", "body_id": -1, "origin_meters": [0.0, 0.0, 0.0]})
        self.bridge.dispatch("create_frame", {"name": "B1_F", "body_id": b1, "origin_meters": [0.0, 0.0, 0.0]})
        self.bridge.dispatch("create_frame", {"name": "B2_F", "body_id": b2, "origin_meters": [0.1, 0.0, 0.0]})
        self.bridge.dispatch("create_joint", {
            "name": "FixGround", "joint_type": "FIXED",
            "body1_id": -1, "body2_id": b1,
            "frame1_name": "G_F", "frame2_name": "B1_F",
            "offset": "capture",
        })
        self._wait_idle()

        # Add a PLANAR joint between body 1 and body 2 (leaving 3 DOF on body 2)
        self.bridge.dispatch("create_joint", {
            "name": "Pl_12", "joint_type": "PLANAR",
            "body1_id": b1, "body2_id": b2,
            "frame1_name": "B1_F", "frame2_name": "B2_F",
        })
        self._wait_idle()
        # Fix other bodies to ground so total DOF reflects only body 2
        for b in self.window.bodies[2:]:
            fname = f"Fix_{b.id}_F"
            self.bridge.dispatch("create_frame", {"name": fname, "body_id": b.id, "origin_meters": [0.0, 0.0, 0.0]})
            self.bridge.dispatch("create_joint", {
                "name": f"FixG_{b.id}", "joint_type": "FIXED",
                "body1_id": -1, "body2_id": b.id,
                "frame1_name": "G_F", "frame2_name": fname,
                "offset": "capture",
            })
            self._wait_idle()

        op_pl = self._solve_and_wait()
        self.assertTrue(op_pl["result"]["converged"])
        self.assertEqual(op_pl["result"]["dof"], 3)

        # Replace PLANAR with DISTANCE (leaving 5 DOF on body 2)
        self.bridge.dispatch("delete_joint", {"name": "Pl_12"})
        self._wait_idle()
        j_dist = self.bridge.dispatch("create_joint", {
            "name": "Dist_12", "joint_type": "DISTANCE",
            "body1_id": b1, "body2_id": b2,
            "frame1_name": "B1_F", "frame2_name": "B2_F",
            "length": 0.12,
        })
        self._wait_idle()
        self.assertAlmostEqual(j_dist["length"], 0.12, places=9)
        state_j = self.bridge.dispatch("get_state", {})["joints"]
        dist_entry = next(j for j in state_j if j["name"] == "Dist_12")
        self.assertAlmostEqual(dist_entry["length"], 0.12, places=9)

        op_d = self._solve_and_wait()
        self.assertTrue(op_d["result"]["converged"])
        self.assertEqual(op_d["result"]["dof"], 5)

        # Also add a PLANAR joint on body 2->body 3 (if available) or keep both for save/load roundtrip
        self.bridge.dispatch("create_joint", {
            "name": "Pl_RT", "joint_type": "PLANAR",
            "body1_id": b1, "body2_id": b2,
            "frame1_name": "B1_F", "frame2_name": "B2_F",
        })
        self._wait_idle()
        m1_dist_before = self.window.joints["Dist_12"].marker1.origin.copy()
        m2_dist_before = self.window.joints["Dist_12"].marker2.origin.copy()

        save_path = str(Path(self._tmpdir.name) / "roundtrip.mbdp")
        self.bridge.dispatch("save_project", {"path": save_path, "overwrite": True})
        load_op = self.bridge.dispatch("load_project", {"path": save_path})
        ok = self._spin_until(
            lambda: self.bridge.dispatch("get_operation", {"operation_id": load_op["operation_id"]})["status"] != "running",
            timeout_ms=30000,
        )
        self.assertTrue(ok)
        self.assertEqual(
            self.bridge.dispatch("get_operation", {"operation_id": load_op["operation_id"]})["status"],
            "completed",
        )
        self.assertIn("Dist_12", self.window.joints)
        self.assertIn("Pl_RT", self.window.joints)
        self.assertEqual(self.window.joints["Pl_RT"].joint_type, JointType.PLANAR)
        self.assertEqual(self.window.joints["Dist_12"].joint_type, JointType.DISTANCE)
        self.assertAlmostEqual(self.window.joints["Dist_12"].length, 0.12, places=12)
        np.testing.assert_allclose(self.window.joints["Dist_12"].marker1.origin, m1_dist_before)
        np.testing.assert_allclose(self.window.joints["Dist_12"].marker2.origin, m2_dist_before)


if __name__ == "__main__":
    unittest.main()
