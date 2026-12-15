"""Typed forward-dynamics results and state-commit helpers.

Mirrors ``core/kinematics/reports.py``: pose and velocity arrays on reports are
owned NumPy copies; writing them back into a live ``State`` is an explicit
caller action via ``commit_poses``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class DynamicsSnapshot:
    """Instantaneous dynamics state (poses, velocities, time, energies)."""

    t: float
    kinetic_energy: float
    potential_energy: float
    external_work: float = 0.0
    element_energy: float = 0.0
    dissipated_energy: float = 0.0
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    velocities: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    max_pos_drift_after: float = 0.0
    max_vel_drift_after: float = 0.0
    element_outputs: List[Dict[str, object]] = field(default_factory=list)
    element_unwrap: List[Dict[str, object]] = field(default_factory=list)

    @property
    def total_energy(self) -> float:
        return self.kinetic_energy + self.potential_energy + self.element_energy


@dataclass
class DynamicsReport:
    """Outcome of a forward-dynamics ``step`` call."""

    finite: bool
    failed: bool
    failure_reason: str = ""
    t: float = 0.0
    steps: int = 0
    kinetic_energy: float = 0.0
    potential_energy: float = 0.0
    external_work: float = 0.0
    element_energy: float = 0.0
    dissipated_energy: float = 0.0
    max_pos_drift_before: float = 0.0
    max_pos_drift_after: float = 0.0
    max_vel_drift_before: float = 0.0
    max_vel_drift_after: float = 0.0
    stab_iters: int = 0
    linear_solves: int = 0
    linear_failures: int = 0
    linear_solver: str = ""
    wall_s: float = 0.0
    julia_wall_s: float = 0.0
    phases_s: Dict[str, float] = field(default_factory=dict)
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    velocities: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    trajectory: List[DynamicsSnapshot] = field(default_factory=list)
    element_outputs: List[Dict[str, object]] = field(default_factory=list)

    @property
    def total_energy(self) -> float:
        return self.kinetic_energy + self.potential_energy + self.element_energy


def commit_poses(
    state,
    report: Union[DynamicsReport, DynamicsSnapshot],
) -> List[int]:
    """Copy owned pose arrays from a dynamics report or snapshot into ``state``.

    Non-finite reports write nothing. Returns the list of body ids written.
    """
    if state is None:
        return []
    if isinstance(report, DynamicsReport) and not report.finite:
        return []
    written: List[int] = []
    for body_id, pair in report.poses.items():
        origin, rotation = pair
        state.set_body_pose(
            int(body_id),
            np.asarray(origin, dtype=np.float64),
            np.asarray(rotation, dtype=np.float64),
        )
        written.append(int(body_id))
    return written
