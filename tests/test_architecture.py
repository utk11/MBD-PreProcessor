"""Document, queue, session-cache, and pose checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.assembly_document import AssemblyDocument
from core.data_structures import Force, Frame, Joint, JointType, MotorType, Torque
from core.kinematics import KinematicSolver
from core.kinematics.reports import SolveReport, commit_poses
from core.kinematics.solver import SolveRequest
from core.kinematics.reports import RevisionStamp
from core.project_store import (
    apply_project,
    read_project,
    save_project,
    validate_against_bodies,
    ProjectValidationError,
)
from gui.solve_scheduler import SolveQueue, result_is_acceptable
from tests.kinematics_fixtures import (
    GROUND_POSE,
    build_four_bar,
    build_pendulum,
    make_body,
    make_state,
    pose_of,
)


def _report(**kwargs):
    report = SolveReport(True, 1, 0.0, 0.0, finite=True, **kwargs)
    return report


class SessionTests(unittest.TestCase):
    def test_marker_edit_refreshes_constants_and_reuses_topology(self):
        bodies, joints, state = build_pendulum(True)
        solver = KinematicSolver(bodies, joints, state)
        self.addCleanup(solver.release)
        solver.solve_assembly(max_iters=5, tol=1e-8, analyze=False)
        original = solver._model
        joints[0].marker1.origin += np.array([0.01, 0.0, 0.0])
        solver.solve_assembly(max_iters=5, tol=1e-8, analyze=False)
        self.assertIs(solver._model.components, original.components)
        self.assertNotEqual(solver._model.constant_signature, original.constant_signature)
        solver.bodies, solver.joints, solver.state = build_four_bar(True)
        solver.invalidate("topology")
        solver.solve_assembly(max_iters=2, tol=1e-8, analyze=False)
        self.assertNotEqual(solver._model.structural_signature, original.structural_signature)

    def test_drag_skips_rank_unless_asked(self):
        bodies, joints, state = build_pendulum(True)
        solver = KinematicSolver(bodies, joints, state)
        self.addCleanup(solver.release)
        origin, rotation = pose_of(state, 1)
        report = solver.solve_drag(
            1, origin + np.array([0.05, 0.02, 0.0]), rotation,
            pin_weight=1.0, max_iters=12, tol=1e-6, pin_orientation=False,
        )
        self.assertIsNone(report.dof)
        analyzed = solver.solve_drag(
            1, origin + np.array([0.08, 0.01, 0.0]), rotation,
            pin_weight=1.0, max_iters=12, tol=1e-6, pin_orientation=False,
            analyze=True,
        )
        self.assertIsNotNone(analyzed.dof)

    def test_nonfinite_pose_is_not_committed(self):
        bodies, joints, state = build_pendulum(False)
        kept = pose_of(state, 1)
        solver = KinematicSolver(bodies, joints, state)
        self.addCleanup(solver.release)
        request = SolveRequest(
            kind="assembly",
            bodies=bodies,
            joints=joints,
            poses={1: (np.array([np.nan, 0.0, 0.0]), np.eye(3))},
            ground_pose=GROUND_POSE,
            stamp=RevisionStamp(kind="assembly"),
            max_iters=4,
            tol=1e-9,
            analyze=False,
        )
        report = solver.solve_request(request)
        self.assertFalse(report.finite)
        self.assertEqual(report.poses, {})
        origin, rotation = pose_of(state, 1)
        np.testing.assert_allclose(origin, kept[0])
        np.testing.assert_allclose(rotation, kept[1])
        poisoned = SolveReport(
            False, 1, 1.0, 1.0, finite=False,
            poses={1: (np.ones(3), np.eye(3))},
        )
        commit_poses(state, poisoned)
        origin, _rotation = pose_of(state, 1)
        np.testing.assert_allclose(origin, kept[0])


class DocumentTests(unittest.TestCase):
    def _scene(self):
        document = AssemblyDocument()
        first = make_body(1, [0.0, 0.0, 0.0], name="first")
        second = make_body(2, [1.0, 0.0, 0.0], name="second")
        document.replace_bodies([first, second])
        document.state = make_state([first, second])
        frame = Frame(origin=np.array([0.2, 0.0, 0.0]), name="user")
        document.add_frame(frame, 1, "reference_geometry")
        joint = Joint("hinge", JointType.REVOLUTE, 1, 2, Frame(name="joint"), "+Z")
        document.add_joint(joint)
        document.add_force(Force("push", 1, Frame(name="force"), 3.0, np.array([1.0, 0.0, 0.0])))
        document.add_torque(Torque("twist", 2, Frame(name="torque"), 1.5, np.array([0.0, 0.0, 1.0])))
        return document

    def test_delete_one_and_many_bodies(self):
        document = self._scene()
        change = document.delete_bodies([1])
        self.assertEqual([body.id for body in document.bodies], [2])
        self.assertEqual(change.deleted_joints, ["hinge"])
        self.assertEqual(change.deleted_frames, ["user"])
        self.assertEqual(change.deleted_forces, ["push"])
        self.assertNotIn("hinge", document.joints)
        self.assertNotIn("user", document.frames)
        self.assertIsNone(document.state.get_body_pose(1))

        document = self._scene()
        change = document.delete_bodies([1, 2])
        self.assertEqual(document.bodies, [])
        self.assertEqual(change.deleted_torques, ["twist"])
        self.assertEqual(document.joints, {})
        self.assertEqual(document.forces, {})
        self.assertEqual(document.torques, {})


class ProjectTests(unittest.TestCase):
    def test_v2_round_trip_and_v1_migration(self):
        document = AssemblyDocument()
        body = make_body(1, [0.0, 0.0, 0.0])
        document.replace_bodies([body])
        document.state = make_state([body])
        document.state.set_body_pose(1, np.array([0.3, -0.1, 0.2]), np.eye(3))
        document.add_frame(Frame(origin=np.array([0.1, 0.0, 0.0]), name="face"), 1, "reference_geometry")
        joint = Joint("hinge", JointType.REVOLUTE, -1, 1, Frame(name="jf"), "+Z")
        joint.marker1 = Frame(origin=np.array([0.0, 0.0, 0.0]), name="m1")
        joint.marker2 = Frame(origin=np.array([0.0, 0.0, 0.2]), name="m2")
        joint.add_motor(MotorType.VELOCITY, 1.25)
        document.add_joint(joint)
        document.add_force(Force("push", 1, Frame(name="ff"), 4.0, np.array([0.0, 1.0, 0.0])))
        with tempfile.TemporaryDirectory() as folder:
            step = os.path.join(folder, "part.step")
            with open(step, "wb") as handle:
                handle.write(b"step-bytes")
            path = os.path.join(folder, "model.mbdp")
            save_project(path, document, step)
            self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(folder)))
            loaded = read_project(path)
            self.assertEqual(loaded.schema_version, 2)
            validate_against_bodies(loaded, [1])
            restored = AssemblyDocument()
            restored_body = make_body(1, [0.0, 0.0, 0.0])
            restored.replace_bodies([restored_body])
            restored.state = make_state([restored_body])
            apply_project(restored, loaded)
            origin, _rotation = pose_of(restored.state, 1)
            np.testing.assert_allclose(origin, [0.3, -0.1, 0.2])
            self.assertEqual(restored.frame_coordinates["face"], "reference_geometry")
            self.assertEqual(restored.frame_to_body["face"], 1)
            self.assertTrue(restored.joints["hinge"].is_motorized)
            np.testing.assert_allclose(restored.joints["hinge"].marker2.origin, [0.0, 0.0, 0.2])
            self.assertIn("push", restored.forces)

            v1_path = os.path.join(folder, "old.mbdp")
            payload = {
                "version": "1.0",
                "step_file": step,
                "unit_scale": 0.001,
                "frames": [{
                    "name": "worldish",
                    "origin": [1.0, 0.0, 0.0],
                    "rotation_matrix": np.eye(3).tolist(),
                }],
                "joints": [{
                    "name": "old",
                    "type": "REVOLUTE",
                    "body1_id": -1,
                    "body2_id": 1,
                    "frame_name": "jf",
                    "frame_origin": [0.0, 0.0, 0.0],
                    "frame_rotation": np.eye(3).tolist(),
                    "axis": "+Z",
                }],
            }
            with open(v1_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            old = read_project(v1_path)
            self.assertEqual(old.schema_version, 1)
            self.assertGreaterEqual(len(old.notes), 4)
            fresh = AssemblyDocument()
            fresh_body = make_body(1, [0.4, 0.0, 0.0])
            fresh.replace_bodies([fresh_body])
            fresh.state = make_state([fresh_body])
            notes = apply_project(fresh, old)
            self.assertTrue(any("version 1" in note for note in notes))
            origin, _rotation = pose_of(fresh.state, 1)
            np.testing.assert_allclose(origin, [0.4, 0.0, 0.0])
            self.assertIsNone(fresh.frame_to_body.get("worldish"))
            self.assertEqual(fresh.frame_coordinates["worldish"], "world")
            self.assertIsNotNone(fresh.joints["old"].marker1)
            self.assertIsNotNone(fresh.joints["old"].marker2)

    def test_unknown_body_reference_is_rejected(self):
        payload = {
            "version": "1.0",
            "step_file": "missing.step",
            "frames": [],
            "joints": [{
                "name": "bad",
                "type": "FIXED",
                "body1_id": -1,
                "body2_id": 99,
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.mbdp")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            loaded = read_project(path)
            with self.assertRaises(ProjectValidationError):
                validate_against_bodies(loaded, [1])


class QueueTests(unittest.TestCase):
    def test_one_pending_target_and_final_is_kept(self):
        queue = SolveQueue()
        queue.begin_gesture()
        queue.submit_drag(1, np.zeros(3))
        latest = queue.submit_drag(1, np.array([0.2, 0.0, 0.0]))
        self.assertIs(queue.pending, latest)
        self.assertEqual(queue.pending.request_id, 2)
        queue.mark_final()
        self.assertTrue(queue.pending.finalize)
        dispatched = queue.pop_for_dispatch()
        self.assertTrue(dispatched.finalize)
        self.assertIsNone(queue.pending)

    def test_prewarm_does_not_replace_a_pending_drag(self):
        queue = SolveQueue()
        queue.begin_gesture()
        queue.submit_drag(1, np.ones(3))
        queue.request_prewarm()
        first = queue.pop_for_dispatch()
        self.assertEqual(first.kind, "prewarm")
        self.assertEqual(queue.pending.kind, "drag")
        queue.active = None
        second = queue.pop_for_dispatch()
        self.assertEqual(second.kind, "drag")

    def test_epoch_rejects_and_intermediate_drag_can_commit(self):
        queue = SolveQueue()
        queue.begin_gesture()
        drag = queue.submit_drag(1, np.zeros(3))
        older = _report(
            document_generation=1,
            topology_revision=2,
            marker_revision=3,
            external_pose_epoch=4,
            pose_revision=5,
            request_id=drag.request_id,
            gesture_id=drag.gesture_id,
            epoch=drag.epoch,
            kind="drag",
        )
        self.assertTrue(result_is_acceptable(
            older, generation=1, topology=2, marker=3, external=4, pose=5,
            epoch=drag.epoch, gesture=drag.gesture_id, last_committed=0,
        ))
        queue.submit_assembly()
        self.assertFalse(result_is_acceptable(
            older, generation=1, topology=2, marker=3, external=4, pose=5,
            epoch=queue.epoch, gesture=drag.gesture_id, last_committed=0,
        ))
        queue.note_accepted(drag.request_id)
        self.assertFalse(result_is_acceptable(
            older, generation=1, topology=2, marker=3, external=4, pose=9,
            epoch=drag.epoch, gesture=drag.gesture_id, last_committed=queue.last_committed_request_id,
        ))


if __name__ == "__main__":
    unittest.main()
