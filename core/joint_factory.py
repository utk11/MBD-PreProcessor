"""Create two-ended joints from frames owned by their respective bodies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.data_structures import Frame, Joint, JointType
from core.kinematics.markers import capture_marker
from core.transforms import attachment_world_frame


AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
AXIAL_JOINTS = (JointType.REVOLUTE, JointType.PRISMATIC, JointType.CYLINDRICAL, JointType.PLANAR)

_Z_SIGN_JOINTS = (
    JointType.REVOLUTE,
    JointType.CYLINDRICAL,
    JointType.PRISMATIC,
    JointType.FIXED,
    JointType.PLANAR,
)
_X_REF_JOINTS = (
    JointType.FIXED,
    JointType.PRISMATIC,
    JointType.REVOLUTE,
    JointType.CYLINDRICAL,
)
_AXIAL_SHIFT_JOINTS = (
    JointType.REVOLUTE,
    JointType.FIXED,
)
_PARALLEL_COS_TOL = math.cos(math.radians(1.0))


@dataclass(frozen=True)
class JointFrameOption:
    """A frame offered for one specific body, in its recorded coordinates."""

    name: str
    owner_body_id: int
    frame: Frame
    coordinates: str = "world"

    @property
    def key(self) -> Tuple[int, str, str]:
        return int(self.owner_body_id), self.name, self.coordinates

    @property
    def label(self) -> str:
        return f"{self.name} [{self.coordinates.replace('_', ' ')}]"


def axis_alignment(axis: str) -> np.ndarray:
    """Return a right-handed rotation that carries ``axis`` onto local +Z."""
    vectors = {
        "+X": np.array([1.0, 0.0, 0.0]), "-X": np.array([-1.0, 0.0, 0.0]),
        "+Y": np.array([0.0, 1.0, 0.0]), "-Y": np.array([0.0, -1.0, 0.0]),
        "+Z": np.array([0.0, 0.0, 1.0]), "-Z": np.array([0.0, 0.0, -1.0]),
    }
    if axis not in vectors:
        raise ValueError(f"Unsupported joint-frame axis {axis!r}.")
    source = vectors[axis]
    target = np.array([0.0, 0.0, 1.0])
    cross = np.cross(source, target)
    cosine = float(np.dot(source, target))
    if np.linalg.norm(cross) < 1e-12:
        if cosine > 0.0:
            return np.eye(3)
        return np.diag([1.0, -1.0, -1.0])
    skew = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ])
    return np.eye(3) + skew + (skew @ skew) / (1.0 + cosine)


def _validate_frame(frame: Frame, label: str) -> None:
    origin = np.asarray(frame.origin, dtype=float)
    rotation = np.asarray(frame.rotation_matrix, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(f"{label} has an invalid origin.")
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError(f"{label} has an invalid rotation matrix.")
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
        raise ValueError(f"{label} must have a right-handed orthonormal orientation.")


def resolve_frame(option: JointFrameOption, owner_body, *, ground_pose=None) -> Frame:
    """Resolve one selected frame to a copied world frame at creation time."""
    if option.owner_body_id == -1:
        if ground_pose is None:
            if owner_body is None or owner_body.local_frame is None:
                origin, rotation = np.zeros(3), np.eye(3)
            else:
                source = owner_body.local_frame
                origin, rotation = source.origin, source.rotation_matrix
        else:
            origin, rotation = ground_pose
        owner = type("_GroundFrameOwner", (), {"id": -1, "local_frame": Frame(origin, rotation)})()
    else:
        owner = owner_body
    if owner is None or int(owner.id) != int(option.owner_body_id):
        raise ValueError(f"Frame '{option.name}' is not attached to its selected body.")
    _validate_frame(option.frame, f"Frame '{option.name}'")
    world = attachment_world_frame(option.frame, owner, option.coordinates)
    _validate_frame(world, f"Frame '{option.name}'")
    return Frame(np.array(world.origin, copy=True),
                 np.array(world.rotation_matrix, copy=True), option.name)


def resolve_joint_markers(
    joint_type: JointType,
    world1: Frame,
    world2: Frame,
    *,
    align: str = "auto",
    tol: Optional[float] = None,
    model_size: float = 1.0,
) -> Tuple[Frame, Frame, List[Dict[str, Any]]]:
    """Resolve creation-time marker pairing in world coordinates without mutating inputs.

    Rules (applied only when ``align == "auto"``):
    - **Z sign** (REVOLUTE, CYLINDRICAL, PRISMATIC, FIXED, PLANAR): if ``z1·z2 < 0``,
      rotate marker 2 by 180° about its own X axis.
    - **X reference** (FIXED, PRISMATIC, REVOLUTE, CYLINDRICAL): if ``z1`` and ``z2``
      are parallel within 1°, rotate marker 2 about its Z so ``x2`` aligns with the
      normalised projection of ``x1`` onto marker 2's XY plane.
    - **Axial shift** (REVOLUTE, FIXED): if the two Z axes are collinear within
      ``tol`` (default ``max(1e-5 m, 1e-3 * model_size)``), move marker 2's origin
      along its own Z axis to the point nearest marker 1's origin.

    Returns ``(resolved_world1, resolved_world2, adjustments)``.
    """
    align_key = str(align).strip().lower()
    if align_key not in ("auto", "none"):
        raise ValueError(f"Unsupported align mode {align!r}. Expected 'auto' or 'none'.")

    w1 = Frame(
        np.array(world1.origin, dtype=float, copy=True),
        np.array(world1.rotation_matrix, dtype=float, copy=True),
        world1.name,
    )
    w2 = Frame(
        np.array(world2.origin, dtype=float, copy=True),
        np.array(world2.rotation_matrix, dtype=float, copy=True),
        world2.name,
    )
    adjustments: List[Dict[str, Any]] = []

    if align_key == "none" or joint_type in (JointType.SPHERICAL, JointType.DISTANCE):
        return w1, w2, adjustments

    # 1. Z sign alignment
    if joint_type in _Z_SIGN_JOINTS:
        z1 = w1.rotation_matrix[:, 2]
        z2 = w2.rotation_matrix[:, 2]
        if float(np.dot(z1, z2)) < 0.0:
            w2.rotation_matrix = w2.rotation_matrix @ np.diag([1.0, -1.0, -1.0])
            adjustments.append({
                "kind": "flip_z",
                "detail": "Flipped body-2 frame Z 180° to match body-1 Z",
                "amount": 180.0,
            })

    # Re-read Z axes after possible flip
    z1 = w1.rotation_matrix[:, 2]
    z2 = w2.rotation_matrix[:, 2]
    z_dot = float(np.dot(z1, z2))
    is_parallel = z_dot >= _PARALLEL_COS_TOL

    # 2. X reference alignment (only when Z axes are parallel within 1 deg)
    if joint_type in _X_REF_JOINTS and is_parallel:
        x1 = w1.rotation_matrix[:, 0]
        x2_old = w2.rotation_matrix[:, 0]
        x_proj = x1 - float(np.dot(x1, z2)) * z2
        n_proj = float(np.linalg.norm(x_proj))
        if n_proj > 1e-9:
            x2_new = x_proj / n_proj
            y2_new = np.cross(z2, x2_new)
            y2_norm = float(np.linalg.norm(y2_new))
            if y2_norm > 1e-9:
                y2_new = y2_new / y2_norm
                cos_a = float(np.clip(np.dot(x2_old, x2_new), -1.0, 1.0))
                sin_a = float(np.dot(z2, np.cross(x2_old, x2_new)))
                angle_deg = math.degrees(math.atan2(sin_a, cos_a))
                if abs(angle_deg) > 1e-3:
                    w2.rotation_matrix = np.column_stack((x2_new, y2_new, z2))
                    adjustments.append({
                        "kind": "align_x",
                        "detail": f"Aligned body-2 frame X by {angle_deg:+.1f}° about Z",
                        "amount": float(angle_deg),
                    })

    # 3. Axial shift (REVOLUTE and FIXED only, when Z axes are collinear within tolerance)
    if joint_type in _AXIAL_SHIFT_JOINTS and is_parallel:
        ms = float(model_size) if (model_size is not None and math.isfinite(model_size) and model_size > 0.0) else 1.0
        line_tol = float(tol) if tol is not None else max(1e-5, 1e-3 * ms)
        diff = w1.origin - w2.origin
        axial = float(np.dot(diff, z2))
        perp = diff - axial * z2
        perp_dist = float(np.linalg.norm(perp))
        if perp_dist < line_tol and abs(axial) > 1e-7:
            w2.origin = w2.origin + axial * z2
            adjustments.append({
                "kind": "axial_shift",
                "detail": f"Shifted body-2 frame {abs(axial) * 1000.0:.2f} mm along axis",
                "amount": float(axial),
            })

    return w1, w2, adjustments


def make_joint(
    *, name: str, joint_type: JointType, body1_id: int, body2_id: int,
    frame1: JointFrameOption, frame2: JointFrameOption,
    body1=None, body2=None, pose1=None, pose2=None,
    axis1: str = "+Z", axis2: str = "+Z",
    flip1: bool = False, flip2: bool = False,
    align: str = "auto",
    length: Optional[float] = None,
    offset: str = "coincident",
    tol: Optional[float] = None,
    model_size: float = 1.0,
) -> Joint:
    """Build a fully marked joint; no document mutation occurs on failure."""
    name = str(name).strip()
    if not name:
        raise ValueError("Joint name cannot be empty.")
    if int(body1_id) == int(body2_id):
        raise ValueError("A joint must connect two different bodies.")
    if int(frame1.owner_body_id) != int(body1_id):
        raise ValueError(f"Frame '{frame1.name}' does not belong to Body 1.")
    if int(frame2.owner_body_id) != int(body2_id):
        raise ValueError(f"Frame '{frame2.name}' does not belong to Body 2.")
    offset_key = str(offset).strip().lower()
    if offset_key not in ("coincident", "capture"):
        raise ValueError(f"Unsupported offset mode {offset!r}. Expected 'coincident' or 'capture'.")

    world1 = resolve_frame(frame1, body1, ground_pose=pose1)
    world2 = resolve_frame(frame2, body2, ground_pose=pose2)
    if joint_type in AXIAL_JOINTS:
        world1.rotation_matrix = world1.rotation_matrix @ axis_alignment(axis1)
        world2.rotation_matrix = world2.rotation_matrix @ axis_alignment(axis2)
    flip_rotation = np.diag([1.0, -1.0, -1.0])
    if flip1:
        world1.rotation_matrix = world1.rotation_matrix @ flip_rotation
    if flip2:
        world2.rotation_matrix = world2.rotation_matrix @ flip_rotation

    adjustments: List[Dict[str, Any]] = []
    if joint_type == JointType.FIXED and offset_key == "capture":
        world2 = Frame(
            np.array(world1.origin, dtype=float, copy=True),
            np.array(world1.rotation_matrix, dtype=float, copy=True),
            world2.name,
        )
    else:
        world1, world2, adjustments = resolve_joint_markers(
            joint_type, world1, world2, align=align, tol=tol, model_size=model_size,
        )

    joint_length: Optional[float] = None
    if joint_type == JointType.DISTANCE:
        if length is None:
            joint_length = float(np.linalg.norm(world2.origin - world1.origin))
        else:
            joint_length = float(length)
        if not math.isfinite(joint_length) or joint_length <= 1e-9:
            raise ValueError(
                f"DISTANCE joint '{name}' requires length > 1e-9 m (got {joint_length}). "
                "Use SPHERICAL for coincident points."
            )

    joint = Joint(name, joint_type, int(body1_id), int(body2_id), world1, "+Z", length=joint_length)
    local_pose1 = pose1 if pose1 is not None else _owner_pose(body1)
    local_pose2 = pose2 if pose2 is not None else _owner_pose(body2)
    joint.marker1 = capture_marker(world1, local_pose1[0], local_pose1[1])
    joint.marker2 = capture_marker(world2, local_pose2[0], local_pose2[1])
    joint.marker1.name = f"{name}_Body1"
    joint.marker2.name = f"{name}_Body2"
    joint.marker1_source = frame1.name
    joint.marker2_source = frame2.name
    joint.marker1_axis = axis1 if joint_type in AXIAL_JOINTS else None
    joint.marker2_axis = axis2 if joint_type in AXIAL_JOINTS else None
    joint.marker1_flip = bool(flip1)
    joint.marker2_flip = bool(flip2)
    joint.adjustments = adjustments
    return joint


def _owner_pose(body):
    if body is None:
        return np.zeros(3), np.eye(3)
    from core.transforms import body_world_pose
    return body_world_pose(body)
