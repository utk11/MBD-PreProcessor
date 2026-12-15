"""End-to-end forward dynamics tests through the shared Julia worker."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data_structures import Force, Frame, Joint, JointType, RigidBody, State, Torque
from core.dynamics import DynamicsSession, commit_poses
from core.kinematics import KinematicSolver, capture_joint_markers
from core.project_store import build_payload, apply_project, LoadedProject, PROJECT_SCHEMA_VERSION
from core.assembly_document import AssemblyDocument
from tests.kinematics_fixtures import (
    GROUND_POSE,
    Ry,
    Rz,
    build_four_bar,
    joint_world_frame,
    make_body,
    make_state,
    pose_of,
)


def set_box_mass_props(body: RigidBody, lx: float, ly: float, lz: float, density=None) -> None:
    vol = float(lx * ly * lz)
    body.volume = vol
    body.density = density
    # RigidBody.inertia_tensor is per unit density about COM
    body.inertia_tensor = np.diag([
        vol * (ly * ly + lz * lz) / 12.0,
        vol * (lx * lx + lz * lz) / 12.0,
        vol * (lx * lx + ly * ly) / 12.0,
    ])


class ForwardDynamicsEndToEndTests(unittest.TestCase):
    def test_physical_pendulum_period_and_drift_bounds(self):
        lx, ly, lz = 0.06, 0.08, 1.0
        d = 0.5 * lz
        rho = 7850.0  # default density (body.density left as None)
        m_body = rho * lx * ly * lz
        I_com_y = m_body * (lx * lx + lz * lz) / 12.0
        I_pivot = I_com_y + m_body * d * d
        g_mag = 9.81
        T_exact = 2.0 * math.pi * math.sqrt(I_pivot / (m_body * g_mag * d))

        body = make_body(1, origin=[0.0, 0.0, -d], name="PendulumBox")
        set_box_mass_props(body, lx, ly, lz, density=None)
        state = make_state([body])
        joint = Joint("hinge", JointType.REVOLUTE, -1, 1, joint_world_frame([0.0, 0.0, 0.0]), axis="+Y")
        capture_joint_markers(joint, GROUND_POSE, pose_of(state, 1))

        # Tilt by 2 degrees about +Y around pivot (0, 0, 0)
        R0 = Ry(2.0)
        p0 = R0 @ np.array([0.0, 0.0, -d])
        state.set_body_pose(1, p0, R0)

        session = DynamicsSession([body], [joint], state, gravity=(0.0, 0.0, -g_mag))
        try:
            init_snap = session.initialize()
            self.assertAlmostEqual(init_snap.t, 0.0)
            # Step 8 seconds in chunks of 10 ms (10 x 1 ms) using return_every=1
            report = session.step(1e-3, nsteps=8000, return_every=1)
            self.assertTrue(report.finite)
            self.assertFalse(report.failed)
            self.assertLess(report.max_pos_drift_after, 1e-8)
            self.assertLess(report.max_vel_drift_after, 1e-9)
            self.assertEqual(len(report.trajectory), 8000)

            crossings = []
            prev_x = p0[0]
            prev_t = 0.0
            for snap in report.trajectory:
                cur_x = snap.poses[1][0][0]
                cur_t = snap.t
                if prev_x < 0.0 and cur_x >= 0.0:
                    frac = -prev_x / (cur_x - prev_x)
                    crossings.append(prev_t + frac * (cur_t - prev_t))
                prev_x = cur_x
                prev_t = cur_t

            self.assertGreaterEqual(len(crossings), 3)
            T_meas = float(np.mean(np.diff(crossings)))
            rel_err = abs(T_meas - T_exact) / T_exact
            self.assertLess(rel_err, 0.005, f"Pendulum period error {rel_err*100:.3f}% >= 0.5%")

            # Verify commit_poses writes into State
            written = commit_poses(state, report)
            self.assertEqual(written, [1])
            np.testing.assert_allclose(state.get_body_pose(1).origin, report.poses[1][0])
        finally:
            session.release()

    def test_four_bar_energy_drift_and_dense_vs_sparse(self):
        # Build a hanging parallelogram four-bar in XZ plane (hinges along +Y)
        crank = make_body(1, origin=[0.0, 0.0, -0.5], name="Crank")
        coupler = make_body(2, origin=[1.0, 0.0, -1.0], name="Coupler")
        rocker = make_body(3, origin=[2.0, 0.0, -0.5], name="Rocker")
        for b in (crank, coupler, rocker):
            set_box_mass_props(b, 0.08, 0.08, 1.0, density=1000.0)
        bodies = [crank, coupler, rocker]
        state = make_state(bodies)
        joints = [
            Joint("A", JointType.REVOLUTE, -1, 1, joint_world_frame([0.0, 0.0, 0.0]), "+Y"),
            Joint("B", JointType.REVOLUTE, 1, 2, joint_world_frame([0.0, 0.0, -1.0]), "+Y"),
            Joint("C", JointType.REVOLUTE, 2, 3, joint_world_frame([2.0, 0.0, -1.0]), "+Y"),
            Joint("D", JointType.REVOLUTE, 3, -1, joint_world_frame([2.0, 0.0, 0.0]), "+Y"),
        ]
        capture_joint_markers(joints[0], GROUND_POSE, pose_of(state, 1))
        capture_joint_markers(joints[1], pose_of(state, 1), pose_of(state, 2))
        capture_joint_markers(joints[2], pose_of(state, 2), pose_of(state, 3))
        capture_joint_markers(joints[3], pose_of(state, 3), GROUND_POSE)

        # Tilt hanging four-bar by 30 deg about +Y
        th = math.radians(30.0)
        Rth = Ry(30.0)
        state.set_body_pose(1, Rth @ np.array([0.0, 0.0, -0.5]), Rth)
        state.set_body_pose(2, Rth @ np.array([0.0, 0.0, -1.0]) + np.array([1.0, 0.0, 0.0]), np.eye(3))
        state.set_body_pose(3, np.array([2.0, 0.0, 0.0]) + Rth @ np.array([0.0, 0.0, -0.5]), Rth)

        sess_d = DynamicsSession(bodies, joints, state, linear_solver="dense")
        sess_s = DynamicsSession(bodies, joints, state, linear_solver="sparse")
        try:
            snap0 = sess_d.initialize()
            sess_s.initialize()
            E0 = snap0.total_energy
            # Lowest PE at theta=0
            m_each = 1000.0 * 0.08 * 0.08 * 1.0
            pe_min = -9.81 * m_each * (0.5 + 1.0 + 0.5)
            E_scale = max(abs(E0 - pe_min), 1.0)

            rep_d = sess_d.step(1e-3, nsteps=5000, return_every=10, trace=True)
            self.assertTrue(rep_d.finite)
            self.assertFalse(rep_d.failed)
            self.assertEqual(rep_d.linear_failures, 0)
            self.assertLess(rep_d.max_pos_drift_after, 1e-8)
            self.assertLess(rep_d.max_vel_drift_after, 1e-9)
            self.assertIn("vel_project", rep_d.phases_s)
            self.assertIn("ipc", rep_d.phases_s)

            energies = [s.total_energy for s in rep_d.trajectory]
            rel_drift = (max(energies) - min(energies)) / E_scale
            mean_first = float(np.mean(energies[:50]))
            mean_last = float(np.mean(energies[-50:]))
            self.assertLess(rel_drift, 0.01)
            self.assertLess(abs(mean_last - mean_first) / E_scale, 0.005)

            # Compare 1 s sparse vs dense
            sess_d.set_state(
                poses={
                    1: (Rth @ np.array([0.0, 0.0, -0.5]), Rth),
                    2: (Rth @ np.array([0.0, 0.0, -1.0]) + np.array([1.0, 0.0, 0.0]), np.eye(3)),
                    3: (np.array([2.0, 0.0, 0.0]) + Rth @ np.array([0.0, 0.0, -0.5]), Rth),
                },
                velocities={1: ([0, 0, 0], [0, 0, 0]), 2: ([0, 0, 0], [0, 0, 0]), 3: ([0, 0, 0], [0, 0, 0])},
                t=0.0,
            )
            r_d1 = sess_d.step(1e-3, nsteps=500)
            r_s1 = sess_s.step(1e-3, nsteps=500)
            for bid in (1, 2, 3):
                np.testing.assert_allclose(r_d1.poses[bid][0], r_s1.poses[bid][0], atol=1e-9)
                np.testing.assert_allclose(r_d1.poses[bid][1], r_s1.poses[bid][1], atol=1e-9)
                np.testing.assert_allclose(r_d1.velocities[bid][0], r_s1.velocities[bid][0], atol=1e-9)
        finally:
            sess_d.release()
            sess_s.release()

    def test_get_set_state_loads_and_kinematics_still_works_after_dynamics(self):
        # Free body with external Force + Torque
        body = make_body(1, origin=[0.0, 0.0, 0.0], name="FreeBox")
        set_box_mass_props(body, 0.5, 0.5, 0.5, density=8.0)  # vol=0.125, m=1.0
        state = make_state([body])
        f = Force("push", 1, Frame(origin=[0.0, 0.25, 0.0]), 4.0, np.array([1.0, 0.0, 0.0]))
        tq = Torque("twist", 1, Frame(origin=[0.0, 0.0, 0.0]), 1.0, np.array([0.0, 0.0, 1.0]))

        sess = DynamicsSession(
            [body], [], state,
            gravity=(0.0, 0.0, 0.0),
            forces=[f], torques=[tq],
        )
        try:
            sess.initialize()
            rep = sess.step(1e-3, nsteps=10)
            self.assertTrue(rep.finite)
            # Constant F_x = 4N on m=1kg -> v_x(0.01) = 0.04 m/s
            np.testing.assert_allclose(rep.velocities[1][0], [0.04, 0.0, 0.0], atol=1e-12)
            # Check get_state matches report
            snap = sess.get_state()
            self.assertAlmostEqual(snap.t, rep.t)
            np.testing.assert_allclose(snap.poses[1][0], rep.poses[1][0])
            # Reset via set_state
            snap2 = sess.set_state(
                poses={1: (np.zeros(3), np.eye(3))},
                velocities={1: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])},
                t=0.0,
            )
            self.assertAlmostEqual(snap2.t, 0.0)
            self.assertAlmostEqual(snap2.kinetic_energy, 0.0)
        finally:
            sess.release()

        # Verify KinematicSolver still solves cleanly in the SAME shared Julia worker!
        kbodies, kjoints, kstate = build_four_bar(perturbed=True)
        ksolver = KinematicSolver(kbodies, kjoints, kstate, linear_solver="dense")
        try:
            krep = ksolver.solve_assembly(max_iters=50, tol=1e-9)
            self.assertTrue(krep.converged)
            self.assertTrue(krep.finite)
            self.assertLess(krep.max_residual, 1e-9)
        finally:
            ksolver.release()

    def test_project_store_density_backward_compatibility(self):
        doc = AssemblyDocument()
        b1 = make_body(1, origin=[0.0, 0.0, 0.0], name="SteelPart")
        b1.density = 2700.0
        b2 = make_body(2, origin=[1.0, 0.0, 0.0], name="DefaultPart")
        b2.density = None
        doc.replace_bodies([b1, b2])
        doc.state = make_state([b1, b2])

        payload = build_payload(doc, "/tmp/test.mbdp", "/tmp/test.step")
        self.assertEqual(payload["bodies"][0]["density"], 2700.0)
        self.assertNotIn("density", payload["bodies"][1])

        # Load back into fresh document
        doc2 = AssemblyDocument()
        nb1 = make_body(1, origin=[0.0, 0.0, 0.0], name="SteelPart")
        nb2 = make_body(2, origin=[1.0, 0.0, 0.0], name="DefaultPart")
        nb2.density = 9999.0  # should become None when missing in project
        doc2.replace_bodies([nb1, nb2])
        doc2.state = make_state([nb1, nb2])
        loaded = LoadedProject(PROJECT_SCHEMA_VERSION, "/tmp/test.step", None, None, 1.0, payload)
        apply_project(doc2, loaded)
        self.assertEqual(nb1.density, 2700.0)
        self.assertIsNone(nb2.density)


if __name__ == "__main__":
    unittest.main()
