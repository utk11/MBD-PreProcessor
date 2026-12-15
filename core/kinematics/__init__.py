"""Kinematic constraint solver package.

A SolveSpace-style position-level assembly solver backed by a persistent Julia
worker using ForwardDiff automatic differentiation on SE(3) and fused
dense/sparse Levenberg-Marquardt iteration.

Public API:
    KinematicSolver       -- production solver session
    SolveReport           -- solve outcome, including an explicit trace
    capture_joint_markers -- helper to populate Joint.marker1/marker2
"""

from core.kinematics.reports import SolveReport
from core.kinematics.solver import KinematicSolver
from core.kinematics import markers

__all__ = [
    "KinematicSolver",
    "SolveReport",
    "make_solver",
    "markers",
    "capture_joint_markers",
]


def make_solver(bodies, joints, state, backend="julia", ground_id=-1,
                ground_pose=None, locked_body_ids=None, **options):
    """Build the persistent Julia AD solver session."""
    key = str(backend).strip().lower()
    if key not in ("julia", "julia_ad"):
        raise ValueError(f"Unsupported kinematics backend {backend!r}. Use 'julia'.")
    return KinematicSolver(
        bodies, joints, state,
        ground_id=ground_id,
        ground_pose=ground_pose,
        locked_body_ids=locked_body_ids,
        **options,
    )


def capture_joint_markers(joint, body1_pose, body2_pose):
    """Populate ``joint.marker1`` and ``joint.marker2`` from current world poses."""
    joint.marker1 = markers.capture_marker(joint.frame, body1_pose[0], body1_pose[1])
    joint.marker2 = markers.capture_marker(joint.frame, body2_pose[0], body2_pose[1])
    return joint
