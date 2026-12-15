"""Compliant force elements (springs, dampers, and bushings) for forward dynamics."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

from core.data_structures import Frame
from core.kinematics.markers import axis_vector, capture_marker


VALID_AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def _validate_name_and_bodies(name: str, body1_id: int, body2_id: int) -> Tuple[str, int, int]:
    clean = str(name).strip()
    if not clean:
        raise ValueError("Force element name cannot be empty.")
    b1 = int(body1_id)
    b2 = int(body2_id)
    if b1 == b2:
        raise ValueError("A force element must connect two different bodies.")
    if b1 == -1 and b2 == -1:
        raise ValueError("At least one side of a force element must be movable (not ground).")
    return clean, b1, b2


def _validate_nonneg_scalar(val: float, label: str) -> float:
    f = float(val)
    if not (np.isfinite(f) and f >= 0.0):
        raise ValueError(f"{label} must be finite and non-negative (got {val}).")
    return f


def _validate_finite_scalar(val: float, label: str) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"{label} must be finite (got {val}).")
    return f


def _validate_vec3(values: Sequence[float], label: str, *, nonneg: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain 3 finite numbers.")
    if nonneg and np.any(arr < 0.0):
        raise ValueError(f"{label} entries must be non-negative (got {arr.tolist()}).")
    return arr.copy()


class ForceElement:
    """Common base for two-ended compliant force elements."""

    element_type: str = ""

    def __init__(self, name: str, body1_id: int, body2_id: int):
        clean, b1, b2 = _validate_name_and_bodies(name, body1_id, body2_id)
        self.name: str = clean
        self.body1_id: int = b1
        self.body2_id: int = b2
        self.marker1: Optional[Frame] = None
        self.marker2: Optional[Frame] = None
        self.marker1_source: Optional[str] = None
        self.marker2_source: Optional[str] = None


class SpringDamper(ForceElement):
    """Point-to-point translational spring-damper (TSDA)."""

    element_type: str = "tsda"

    def __init__(
        self,
        name: str,
        body1_id: int,
        body2_id: int,
        frame1: Frame,
        frame2: Frame,
        stiffness: float,
        damping: float = 0.0,
        free_length: Optional[float] = None,
        preload: float = 0.0,
    ):
        super().__init__(name, body1_id, body2_id)
        if frame1 is None or frame2 is None:
            raise ValueError("SpringDamper requires both frame1 and frame2.")
        self.frame1: Frame = Frame(
            np.array(frame1.origin, dtype=np.float64, copy=True),
            np.array(frame1.rotation_matrix, dtype=np.float64, copy=True),
            frame1.name,
        )
        self.frame2: Frame = Frame(
            np.array(frame2.origin, dtype=np.float64, copy=True),
            np.array(frame2.rotation_matrix, dtype=np.float64, copy=True),
            frame2.name,
        )
        self.stiffness: float = _validate_nonneg_scalar(stiffness, "stiffness")
        self.damping: float = _validate_nonneg_scalar(damping, "damping")
        if free_length is None:
            fl = float(np.linalg.norm(self.frame2.origin - self.frame1.origin))
        else:
            fl = _validate_nonneg_scalar(free_length, "free_length")
        self.free_length: float = fl
        self.preload: float = _validate_finite_scalar(preload, "preload")

    def __repr__(self) -> str:
        return (
            f"SpringDamper(name={self.name!r}, bodies=({self.body1_id}, {self.body2_id}), "
            f"k={self.stiffness}, c={self.damping}, L0={self.free_length})"
        )


class TorsionalSpringDamper(ForceElement):
    """Single-axis rotational spring-damper (RSDA)."""

    element_type: str = "rsda"

    def __init__(
        self,
        name: str,
        body1_id: int,
        body2_id: int,
        frame: Frame,
        axis: str = "+Z",
        stiffness: float = 0.0,
        damping: float = 0.0,
        free_angle: float = 0.0,
        preload: float = 0.0,
    ):
        super().__init__(name, body1_id, body2_id)
        if frame is None:
            raise ValueError("TorsionalSpringDamper requires a frame.")
        axis_str = str(axis).strip()
        if axis_str not in VALID_AXES:
            raise ValueError(f"Unsupported axis {axis!r}. Valid: {VALID_AXES}")
        self.frame: Frame = Frame(
            np.array(frame.origin, dtype=np.float64, copy=True),
            np.array(frame.rotation_matrix, dtype=np.float64, copy=True),
            frame.name,
        )
        self.axis: str = axis_str
        self.stiffness: float = _validate_nonneg_scalar(stiffness, "stiffness")
        self.damping: float = _validate_nonneg_scalar(damping, "damping")
        self.free_angle: float = _validate_finite_scalar(free_angle, "free_angle")
        self.preload: float = _validate_finite_scalar(preload, "preload")

    @property
    def axis_local(self) -> np.ndarray:
        return axis_vector(self.axis)

    def __repr__(self) -> str:
        return (
            f"TorsionalSpringDamper(name={self.name!r}, bodies=({self.body1_id}, {self.body2_id}), "
            f"axis={self.axis!r}, k={self.stiffness}, c={self.damping})"
        )


class Bushing(ForceElement):
    """6-DOF translational + rotational bushing expressed in marker1's frame."""

    element_type: str = "bushing"

    def __init__(
        self,
        name: str,
        body1_id: int,
        body2_id: int,
        frame: Frame,
        translational_stiffness: Sequence[float],
        translational_damping: Sequence[float],
        rotational_stiffness: Sequence[float],
        rotational_damping: Sequence[float],
        preload_force: Optional[Sequence[float]] = None,
        preload_torque: Optional[Sequence[float]] = None,
    ):
        super().__init__(name, body1_id, body2_id)
        if frame is None:
            raise ValueError("Bushing requires a frame.")
        self.frame: Frame = Frame(
            np.array(frame.origin, dtype=np.float64, copy=True),
            np.array(frame.rotation_matrix, dtype=np.float64, copy=True),
            frame.name,
        )
        self.translational_stiffness: np.ndarray = _validate_vec3(
            translational_stiffness, "translational_stiffness", nonneg=True
        )
        self.translational_damping: np.ndarray = _validate_vec3(
            translational_damping, "translational_damping", nonneg=True
        )
        self.rotational_stiffness: np.ndarray = _validate_vec3(
            rotational_stiffness, "rotational_stiffness", nonneg=True
        )
        self.rotational_damping: np.ndarray = _validate_vec3(
            rotational_damping, "rotational_damping", nonneg=True
        )
        self.preload_force: np.ndarray = (
            np.zeros(3, dtype=np.float64)
            if preload_force is None
            else _validate_vec3(preload_force, "preload_force", nonneg=False)
        )
        self.preload_torque: np.ndarray = (
            np.zeros(3, dtype=np.float64)
            if preload_torque is None
            else _validate_vec3(preload_torque, "preload_torque", nonneg=False)
        )

    def __repr__(self) -> str:
        return (
            f"Bushing(name={self.name!r}, bodies=({self.body1_id}, {self.body2_id}), "
            f"kt={self.translational_stiffness.tolist()}, kr={self.rotational_stiffness.tolist()})"
        )


ForceElementType = Union[SpringDamper, TorsionalSpringDamper, Bushing]


def capture_element_markers(
    element: ForceElement,
    body1_pose: Tuple[np.ndarray, np.ndarray],
    body2_pose: Tuple[np.ndarray, np.ndarray],
) -> ForceElement:
    """Populate ``element.marker1`` and ``element.marker2`` from current world poses."""
    if isinstance(element, SpringDamper):
        f1, f2 = element.frame1, element.frame2
    else:
        f1 = f2 = element.frame
    element.marker1 = capture_marker(f1, body1_pose[0], body1_pose[1])
    element.marker2 = capture_marker(f2, body2_pose[0], body2_pose[1])
    element.marker1.name = f"{element.name}_Body1"
    element.marker2.name = f"{element.name}_Body2"
    return element
