"""Marker math and rigid-pose helpers for the kinematic solver and renderers.

A *marker* is a coordinate frame rigidly attached to a body, expressed in that
body's local (COM-referenced) coordinates.  Every joint owns two markers:

    marker1 : pose of the joint frame in body1's local coordinates
    marker2 : pose of the joint frame in body2's local coordinates

They are captured once, at joint-creation time, from the bodies' poses at that
instant (``M_i = T_i^{-1} . J_world``).  From then on the joint moves with the
bodies: at solve time the joint's two world frames are ``P_i = T_i . M_i``.

Poses at the Python/GUI boundary are represented as plain
``(origin, rotation_matrix)`` numpy pairs; the Julia solver converts to unit
quaternions at the IPC boundary.

Only stdlib + numpy are used here so this module stays headless-testable.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from core.data_structures import Frame, Pose


# ---------------------------------------------------------------------------
# Axis resolution
# ---------------------------------------------------------------------------

def axis_vector(axis_str: str) -> np.ndarray:
    """Map an axis token ("+X", "-Z", ...) to a unit vector in the marker frame."""
    table = {
        "+X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
        "+Y": np.array([0.0, 1.0, 0.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "+Z": np.array([0.0, 0.0, 1.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    try:
        return table[axis_str].copy()
    except KeyError:
        raise ValueError(f"Unknown axis token: {axis_str!r}")


# ---------------------------------------------------------------------------
# SE(3) pose helpers  (pose == (origin, rotation_matrix))
# ---------------------------------------------------------------------------

def pose_to_matrix(origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from origin + rotation matrix."""
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = origin
    return T


def matrix_to_pose(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a 4x4 homogeneous transform into (origin, rotation_matrix)."""
    return T[0:3, 3].copy(), T[0:3, 0:3].copy()


def compose(o1: np.ndarray, R1: np.ndarray, o2: np.ndarray, R2: np.ndarray):
    """Compose two poses: (o1,R1) . (o2,R2)."""
    return o1 + R1 @ o2, R1 @ R2


def invert(o: np.ndarray, R: np.ndarray):
    """Invert a rigid pose."""
    Rt = R.T
    return -Rt @ o, Rt


def frame_to_pose(frame: Frame) -> Pose:
    """Convert a Frame to a Pose (copies arrays)."""
    return Pose(origin=frame.origin.copy(), rotation_matrix=frame.rotation_matrix.copy())


def pose_to_frame(pose: Pose, name: str = "Frame") -> Frame:
    """Convert a Pose to a Frame (copies arrays)."""
    return Frame(origin=pose.origin.copy(), rotation_matrix=pose.rotation_matrix.copy(), name=name)


def capture_marker(joint_world_frame: Frame, body_origin: np.ndarray,
                   body_R: np.ndarray) -> Frame:
    """Express a world-coordinate joint frame in a body's local coordinates.

    M = T_body^{-1} . J_world
    """
    inv_o, inv_R = invert(np.asarray(body_origin, dtype=float),
                          np.asarray(body_R, dtype=float))
    m_o, m_R = compose(inv_o, inv_R,
                       np.asarray(joint_world_frame.origin, dtype=float),
                       np.asarray(joint_world_frame.rotation_matrix, dtype=float))
    return Frame(origin=m_o, rotation_matrix=m_R,
                 name=f"{joint_world_frame.name}_local")


def marker_world(marker: Frame, body_origin: np.ndarray, body_R: np.ndarray) -> Frame:
    """Transform a body-local marker into world coordinates:  P = T_body . M."""
    w_o, w_R = compose(np.asarray(body_origin, dtype=float),
                       np.asarray(body_R, dtype=float),
                       np.asarray(marker.origin, dtype=float),
                       np.asarray(marker.rotation_matrix, dtype=float))
    return Frame(origin=w_o, rotation_matrix=w_R, name=marker.name)
