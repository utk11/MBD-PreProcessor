"""End-to-end, persistence, document, and control-bridge tests for force elements."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest
import uuid

import numpy as np
from PySide6.QtCore import QCoreApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.assembly_document import AssemblyDocument
from core.data_structures import Frame, Joint, JointType, RigidBody
from core.dynamics import DynamicsSession
from core.force_elements import (
    Bushing,
    SpringDamper,
    TorsionalSpringDamper,
    capture_element_markers,
)
from core.kinematics import capture_joint_markers
from core.project_store import (
    PROJECT_SCHEMA_VERSION,
    LoadedProject,
    apply_project,
    build_payload,
    read_project,
    save_project,
)
from gui.control_bridge import ApplicationControlBridge
from tests.kinematics_fixtures import GROUND_POSE, Ry, joint_world_frame, make_body, make_state, pose_of
from tests.test_mcp_control import ControlWindow, spin_until


def set_box_mass_props(body: RigidBody, lx: float, ly: float, lz: float, density: float = 1000.0) -> None:
    vol = float(lx * ly * lz)
    body.volume = vol
    body.density = density
    body.inertia_tensor = np.diag([
        vol * (ly * ly + lz * lz) / 12.0,
        vol * (lx * lx + lz * lz) / 12.0,
        vol * (lx * lx + ly * ly) / 12.0,
    ])


class ForceElementsEndToEndTests(unittest.TestCase):
    def test_tsda_period_and_outputs_through_julia_worker(self):
        lx, ly, lz = 0.2, 0.2, 0.2
        vol = lx * ly * lz  # 0.008 m^3
        m = 2.0
        density = m / vol
        k = 200.0
        omega = math.sqrt(k / m)
        T_exact = 2.0 * math.pi / omega
        L0 = 1.0
        x0 = 1.2

        body = make_body(1, origin=[x0, 0.0, 0.0], name="Mass")
        set_box_mass_props(body, lx, ly, lz, density=density)
        state = make_state([body])

        sd = SpringDamper(
            name="spring1",
            body1_id=-1,
            body2_id=1,
            frame1=Frame(origin=[0.0, 0.0, 0.0], name="gnd_pt"),
            frame2=Frame(origin=[x0, 0.0, 0.0], name="mass_pt"),
            stiffness=k,
            damping=0.0,
            free_length=L0,
            preload=0.0,
        )
        capture_element_markers(sd, GROUND_POSE, pose_of(state, 1))

        sess = DynamicsSession(
            [body], [], state,
            gravity=(0.0, 0.0, 0.0),
            force_elements=[sd],
            implicit_theta=0.5,
        )
        try:
            snap0 = sess.initialize()
            E0 = snap0.total_energy
            self.assertAlmostEqual(snap0.element_energy, 0.5 * k * (x0 - L0) ** 2, places=10)
            self.assertEqual(len(snap0.element_outputs), 1)
            self.assertEqual(snap0.element_outputs[0]["name"], "spring1")
            self.assertAlmostEqual(snap0.element_outputs[0]["deflection"], 0.2, places=10)

            h = 2e-3
            nsteps = int(round(6.0 * T_exact / h))
            rep = sess.step(h, nsteps=nsteps, return_every=1)
            self.assertTrue(rep.finite)
            self.assertFalse(rep.failed)
            self.assertEqual(rep.linear_failures, 0)

            crossings = []
            prev_x = x0 - L0
            prev_t = 0.0
            for s in rep.trajectory:
                cur_x = s.poses[1][0][0] - L0
                cur_t = s.t
                if prev_x < 0.0 and cur_x >= 0.0:
                    frac = -prev_x / (cur_x - prev_x)
                    crossings.append(prev_t + frac * (cur_t - prev_t))
                prev_x = cur_x
                prev_t = cur_t

            self.assertGreaterEqual(len(crossings), 4)
            T_meas = float(np.mean(np.diff(crossings)))
            rel_err = abs(T_meas - T_exact) / T_exact
            self.assertLess(rel_err, 0.005, f"TSDA period error {rel_err * 100:.3f}% >= 0.5%")

            # Check energy conservation
            e_err = abs(rep.total_energy - E0) / E0
            self.assertLess(e_err, 0.005)
        finally:
            sess.release()

    def test_rsda_unwrap_get_set_state_roundtrip(self):
        lz = 1.0
        m = 2.0
        vol = 0.1 * 0.1 * lz
        body = make_body(1, origin=[0.0, 0.0, -0.5 * lz], name="Rotor")
        set_box_mass_props(body, 0.1, 0.1, lz, density=m / vol)
        state = make_state([body])
        joint = Joint("hinge", JointType.REVOLUTE, -1, 1, joint_world_frame([0.0, 0.0, 0.0]), axis="+Y")
        capture_joint_markers(joint, GROUND_POSE, pose_of(state, 1))

        rsda = TorsionalSpringDamper(
            name="coil",
            body1_id=-1,
            body2_id=1,
            frame=joint_world_frame([0.0, 0.0, 0.0]),
            axis="+Y",
            stiffness=0.05,
            damping=0.0,
            free_angle=0.0,
            preload=0.0,
        )
        capture_element_markers(rsda, GROUND_POSE, pose_of(state, 1))

        sess = DynamicsSession(
            [body], [joint], state,
            gravity=(0.0, 0.0, 0.0),
            force_elements=[rsda],
        )
        try:
            w0 = np.array([0.0, 20.0, 0.0])
            v0 = np.cross(w0, np.array([0.0, 0.0, -0.5 * lz]))
            sess.initialize(velocities={1: (v0, w0)})
            rep1 = sess.step(1e-3, nsteps=500)
            self.assertTrue(rep1.finite)
            snap_mid = sess.get_state()
            self.assertGreater(snap_mid.element_unwrap[0]["turns"], 0)
            # Save state, advance more, then restore saved state and verify identical replay
            rep2a = sess.step(1e-3, nsteps=200)
            sess.set_state(
                poses=snap_mid.poses,
                velocities=snap_mid.velocities,
                t=snap_mid.t,
                dissipated_energy=snap_mid.dissipated_energy,
                element_unwrap=snap_mid.element_unwrap,
            )
            rep2b = sess.step(1e-3, nsteps=200)
            self.assertAlmostEqual(
                rep2a.element_outputs[0]["deflection"],
                rep2b.element_outputs[0]["deflection"],
                places=10,
            )
        finally:
            sess.release()

    def test_project_store_roundtrip_and_backward_compatibility(self):
        doc = AssemblyDocument()
        b1 = make_body(1, origin=[0.0, 0.0, 0.0], name="Link1")
        b2 = make_body(2, origin=[1.0, 0.0, 0.0], name="Link2")
        doc.replace_bodies([b1, b2])
        doc.state = make_state([b1, b2])
        # Rotate body 2 to ensure non-trivial captured markers
        R2 = Ry(25.0)
        doc.state.set_body_pose(2, np.array([1.2, 0.3, -0.1]), R2)

        sd = SpringDamper(
            name="tsda_1",
            body1_id=-1,
            body2_id=1,
            frame1=Frame(origin=[0.0, 0.5, 0.0], name="f_gnd"),
            frame2=Frame(origin=[0.1, 0.0, 0.0], name="f_b1"),
            stiffness=150.0,
            damping=3.5,
            free_length=0.45,
            preload=-2.0,
        )
        capture_element_markers(sd, GROUND_POSE, pose_of(doc.state, 1))
        sd.marker1_source = "f_gnd"
        sd.marker2_source = "f_b1"

        rsda = TorsionalSpringDamper(
            name="rsda_1",
            body1_id=1,
            body2_id=2,
            frame=Frame(origin=[0.5, 0.0, 0.0], rotation_matrix=Ry(10.0), name="f_hinge"),
            axis="-Y",
            stiffness=12.0,
            damping=0.4,
            free_angle=0.15,
            preload=0.5,
        )
        capture_element_markers(rsda, pose_of(doc.state, 1), pose_of(doc.state, 2))

        bush = Bushing(
            name="bush_1",
            body1_id=1,
            body2_id=2,
            frame=Frame(origin=[0.6, 0.1, 0.0], rotation_matrix=Ry(-15.0), name="f_bush"),
            translational_stiffness=[1e5, 2e5, 3e5],
            translational_damping=[10.0, 20.0, 30.0],
            rotational_stiffness=[100.0, 200.0, 300.0],
            rotational_damping=[1.0, 2.0, 3.0],
            preload_force=[1.0, -2.0, 3.0],
            preload_torque=[0.1, 0.2, -0.3],
        )
        capture_element_markers(bush, pose_of(doc.state, 1), pose_of(doc.state, 2))

        for el in (sd, rsda, bush):
            doc.add_force_element(el)

        with tempfile.TemporaryDirectory() as td:
            step_path = str(Path(td) / "dummy.step")
            Path(step_path).write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
            proj_path = str(Path(td) / "model.mbdp")
            save_project(proj_path, doc, step_path)
            loaded = read_project(proj_path)

            doc2 = AssemblyDocument()
            nb1 = make_body(1, origin=[0.0, 0.0, 0.0], name="Link1")
            nb2 = make_body(2, origin=[1.0, 0.0, 0.0], name="Link2")
            doc2.replace_bodies([nb1, nb2])
            doc2.state = make_state([nb1, nb2])
            apply_project(doc2, loaded)

            self.assertEqual(set(doc2.force_elements.keys()), {"tsda_1", "rsda_1", "bush_1"})

            r_sd = doc2.force_elements["tsda_1"]
            self.assertIsInstance(r_sd, SpringDamper)
            self.assertEqual((r_sd.body1_id, r_sd.body2_id), (-1, 1))
            self.assertAlmostEqual(r_sd.stiffness, 150.0)
            self.assertAlmostEqual(r_sd.damping, 3.5)
            self.assertAlmostEqual(r_sd.free_length, 0.45)
            self.assertAlmostEqual(r_sd.preload, -2.0)
            np.testing.assert_allclose(r_sd.marker1.origin, sd.marker1.origin)
            np.testing.assert_allclose(r_sd.marker2.origin, sd.marker2.origin)
            np.testing.assert_allclose(r_sd.marker2.rotation_matrix, sd.marker2.rotation_matrix)

            r_rsda = doc2.force_elements["rsda_1"]
            self.assertIsInstance(r_rsda, TorsionalSpringDamper)
            self.assertEqual(r_rsda.axis, "-Y")
            self.assertAlmostEqual(r_rsda.stiffness, 12.0)
            self.assertAlmostEqual(r_rsda.damping, 0.4)
            self.assertAlmostEqual(r_rsda.free_angle, 0.15)
            self.assertAlmostEqual(r_rsda.preload, 0.5)
            np.testing.assert_allclose(r_rsda.marker2.origin, rsda.marker2.origin)
            np.testing.assert_allclose(r_rsda.marker2.rotation_matrix, rsda.marker2.rotation_matrix)

            r_bush = doc2.force_elements["bush_1"]
            self.assertIsInstance(r_bush, Bushing)
            np.testing.assert_allclose(r_bush.translational_stiffness, [1e5, 2e5, 3e5])
            np.testing.assert_allclose(r_bush.translational_damping, [10.0, 20.0, 30.0])
            np.testing.assert_allclose(r_bush.rotational_stiffness, [100.0, 200.0, 300.0])
            np.testing.assert_allclose(r_bush.rotational_damping, [1.0, 2.0, 3.0])
            np.testing.assert_allclose(r_bush.preload_force, [1.0, -2.0, 3.0])
            np.testing.assert_allclose(r_bush.preload_torque, [0.1, 0.2, -0.3])
            np.testing.assert_allclose(r_bush.marker1.origin, bush.marker1.origin)
            np.testing.assert_allclose(r_bush.marker2.origin, bush.marker2.origin)

            # Backward compatibility: missing "force_elements" key loads cleanly with empty dict
            payload_legacy = build_payload(doc, proj_path, step_path)
            del payload_legacy["force_elements"]
            doc3 = AssemblyDocument()
            lb1 = make_body(1, origin=[0.0, 0.0, 0.0], name="Link1")
            lb2 = make_body(2, origin=[1.0, 0.0, 0.0], name="Link2")
            doc3.replace_bodies([lb1, lb2])
            doc3.state = make_state([lb1, lb2])
            apply_project(doc3, LoadedProject(PROJECT_SCHEMA_VERSION, step_path, None, None, 1.0, payload_legacy))
            self.assertEqual(doc3.force_elements, {})

            # Deleting body 2 removes rsda_1 and bush_1, leaving tsda_1 intact
            chg = doc2.delete_bodies([2])
            self.assertEqual(set(chg.deleted_force_elements), {"rsda_1", "bush_1"})
            self.assertEqual(set(doc2.force_elements.keys()), {"tsda_1"})


class ForceElementsBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        self.window = ControlWindow()
        self.socket_name = "mbd-fe-test-" + uuid.uuid4().hex
        self.bridge = ApplicationControlBridge(self.window, self.socket_name)
        # Add frames on ground and body 1
        self.window.document.add_frame(Frame(origin=[0.0, 0.0, 0.0], name="F_gnd"), -1, "world")
        self.window.document.add_frame(Frame(origin=[1.0, 0.0, -1.0], name="F_b1"), 1, "world")

    def tearDown(self):
        self.bridge.close()
        self.window.controller.shutdown()
        self.assertTrue(spin_until(lambda: self.window.controller.scheduler.is_stopped))
        self.window.deleteLater()

    def test_bridge_create_list_delete_and_validation_errors(self):
        # Create all 3 types via bridge
        r1 = self.bridge.dispatch("create_spring_damper", {
            "name": "s1",
            "body1_id": -1,
            "body2_id": 1,
            "frame1_name": "F_gnd",
            "frame2_name": "F_b1",
            "stiffness": 100.0,
            "damping": 2.0,
        })
        self.assertEqual(r1["name"], "s1")
        self.assertEqual(r1["type"], "tsda")
        self.assertAlmostEqual(r1["free_length"], math.sqrt(2.0), places=6)

        r2 = self.bridge.dispatch("create_torsional_spring", {
            "name": "r1",
            "body1_id": -1,
            "body2_id": 1,
            "frame_name": "F_gnd",
            "axis": "+Y",
            "stiffness": 15.0,
            "damping": 0.5,
        })
        self.assertEqual(r2["type"], "rsda")

        r3 = self.bridge.dispatch("create_bushing", {
            "name": "b1",
            "body1_id": -1,
            "body2_id": 1,
            "frame_name": "F_b1",
            "translational_stiffness": [1e4, 1e4, 1e4],
            "translational_damping": [10.0, 10.0, 10.0],
            "rotational_stiffness": [50.0, 50.0, 50.0],
            "rotational_damping": [0.5, 0.5, 0.5],
        })
        self.assertEqual(r3["type"], "bushing")

        # Listed in get_state
        st = self.bridge.dispatch("get_state", {})
        self.assertEqual({e["name"] for e in st["force_elements"]}, {"s1", "r1", "b1"})

        # Validation errors:
        # 1. Unknown frame
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_spring_damper", {
                "name": "bad_frame",
                "body1_id": -1,
                "body2_id": 1,
                "frame1_name": "NO_SUCH_FRAME",
                "frame2_name": "F_b1",
                "stiffness": 10.0,
                "damping": 0.0,
            })
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_bushing", {
                "name": "bad_bframe",
                "body1_id": -1,
                "body2_id": 1,
                "frame_name": "NO_SUCH_FRAME",
                "translational_stiffness": [1.0, 1.0, 1.0],
                "translational_damping": [0.0, 0.0, 0.0],
                "rotational_stiffness": [1.0, 1.0, 1.0],
                "rotational_damping": [0.0, 0.0, 0.0],
            })
        # 2. Negative stiffness / damping
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_spring_damper", {
                "name": "neg_k",
                "body1_id": -1,
                "body2_id": 1,
                "frame1_name": "F_gnd",
                "frame2_name": "F_b1",
                "stiffness": -5.0,
                "damping": 0.0,
            })
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_torsional_spring", {
                "name": "neg_c",
                "body1_id": -1,
                "body2_id": 1,
                "frame_name": "F_gnd",
                "axis": "+Z",
                "stiffness": 10.0,
                "damping": -1.0,
            })
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_bushing", {
                "name": "neg_bush",
                "body1_id": -1,
                "body2_id": 1,
                "frame_name": "F_b1",
                "translational_stiffness": [10.0, -1.0, 10.0],
                "translational_damping": [0.0, 0.0, 0.0],
                "rotational_stiffness": [10.0, 10.0, 10.0],
                "rotational_damping": [0.0, 0.0, 0.0],
            })
        # 3. Duplicate name
        with self.assertRaises(ValueError):
            self.bridge.dispatch("create_spring_damper", {
                "name": "s1",
                "body1_id": -1,
                "body2_id": 1,
                "frame1_name": "F_gnd",
                "frame2_name": "F_b1",
                "stiffness": 10.0,
                "damping": 0.0,
            })
        # 4. Delete existing and non-existent
        del_res = self.bridge.dispatch("delete_force_element", {"name": "r1"})
        self.assertEqual(del_res, {"deleted": "r1"})
        self.assertNotIn("r1", self.window.document.force_elements)
        with self.assertRaises(ValueError):
            self.bridge.dispatch("delete_force_element", {"name": "r1"})


if __name__ == "__main__":
    unittest.main()
