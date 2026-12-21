"""Keeping the reference body fixed during assembly, without creating any window."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QCoreApplication, QObject

from core.assembly_document import AssemblyDocument
from core.data_structures import Joint, JointType
from core.kinematics import KinematicSolver, capture_joint_markers
from core.kinematics.reports import RevisionStamp
from core.kinematics.solver import SolveRequest
from gui.application_controller import ApplicationController
from tests.kinematics_fixtures import (
    GROUND_POSE,
    joint_world_frame,
    make_body,
    make_state,
    pose_of,
)

DISPLACED = np.array([1.4, 0.2, 0.0])


def _scene():
    """Two hinged bodies, with body 2 pulled away from the hinge."""
    bodies = [make_body(1, [0.0, 0.0, 0.0]), make_body(2, [1.0, 0.0, 0.0])]
    state = make_state(bodies)
    joint = Joint("Hinge", JointType.REVOLUTE, 1, 2, joint_world_frame([0.5, 0.0, 0.0]), "+Z")
    capture_joint_markers(joint, pose_of(state, 1), pose_of(state, 2))
    state.set_body_pose(2, DISPLACED, np.eye(3))
    return bodies, state, joint


class _Window(QObject):
    """The parts of MainWindow that the controller needs here."""

    def __init__(self, document):
        super().__init__()
        self.document = document

    def _body_pose_tuple(self, _body_id):
        return np.zeros(3), np.eye(3)


class ControllerLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        bodies, state, self.joint = _scene()
        self.document = AssemblyDocument()
        self.document.replace_bodies(bodies)
        self.document.state = state
        self.window = _Window(self.document)
        self.controller = ApplicationController(self.window)
        self.finished = []
        self.controller.scheduler.report_processed.connect(
            lambda report, accepted: self.finished.append((report.kind, accepted)))
        self.addCleanup(self._shutdown)

    def _shutdown(self):
        self.controller.shutdown()
        self._wait(lambda: self.controller.scheduler.is_stopped)

    def _wait(self, condition, timeout=60.0):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, "Timed out waiting for the solver")
            self.app.processEvents()
            time.sleep(0.005)

    def _origin(self, body_id):
        return self.document.state.get_body_pose(body_id).origin.copy()

    def _assemble(self, reference_body_id):
        self.controller.solve_assembly(
            notify=False, require_feasible=True, reference_body_id=reference_body_id)
        self._wait(lambda: ("assembly", True) in self.finished)

    def _assert_only_body_2_moved(self):
        np.testing.assert_allclose(self._origin(1), np.zeros(3), atol=1e-12)
        self.assertGreater(np.linalg.norm(self._origin(2) - DISPLACED), 0.1)

    def test_reference_body_stays_when_solver_is_idle(self):
        self.document.add_joint(self.joint)
        self._assemble(1)
        self._assert_only_body_2_moved()

    def test_reference_body_stays_when_solver_is_busy(self):
        self.document.add_joint(self.joint)
        self.controller.on_topology_changed()
        self.assertIsNotNone(self.controller.scheduler.queue.active)
        self._assemble(1)
        self._assert_only_body_2_moved()

    def test_reference_body_can_be_dragged_afterwards(self):
        self.document.add_joint(self.joint)
        self._assemble(1)
        target = np.array([0.0, 0.5, 0.0])
        self.controller.on_drag_start(1)
        self.controller.submit_drag_target(1, target)
        self._wait(lambda: ("drag", True) in self.finished)
        np.testing.assert_allclose(self._origin(1), target, atol=1e-3)


class PreparedModelLockTests(unittest.TestCase):
    def test_changing_locks_rebuilds_the_model_and_same_locks_reuse_it(self):
        bodies, state, joint = _scene()
        poses = {body.id: pose_of(state, body.id) for body in bodies}
        solver = KinematicSolver(bodies, [joint])
        self.addCleanup(solver.release)

        def solve(request_id, locked):
            return solver.solve_request(SolveRequest(
                kind="assembly", bodies=bodies, joints=[joint], poses=poses,
                ground_pose=GROUND_POSE, locked_body_ids=locked, max_iters=80, tol=1e-9,
                stamp=RevisionStamp(topology_revision=1, marker_revision=1,
                                    request_id=request_id, kind="assembly", use_revisions=True)))

        self.assertEqual(sorted(solve(1, ()).moved_bodies), [1, 2])
        self.assertEqual(sorted(solve(2, (1,)).moved_bodies), [2])
        locked_model = solver._model
        self.assertEqual(sorted(solve(3, (1,)).moved_bodies), [2])
        self.assertIs(solver._model, locked_model)
        self.assertEqual(sorted(solve(4, ()).moved_bodies), [1, 2])


if __name__ == "__main__":
    unittest.main()
