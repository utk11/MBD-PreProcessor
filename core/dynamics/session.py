"""Persistent Julia forward-dynamics session.

Mirrors ``core.kinematics.solver.KinematicSolver``: reuses the shared persistent
Julia worker client and ``prepare`` / ``serialize_prepared_model`` without
duplicating model serialization.
"""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np

from core.data_structures import Force, Joint, RigidBody, State, Torque
from core.dynamics.reports import DynamicsReport, DynamicsSnapshot
from core.kinematics.backends.julia_client import (
    get_shared_julia_client,
    serialize_prepared_model,
)
from core.kinematics.prepared import (
    FORMULATION_COMPAT,
    GROUPING_COMPATIBILITY,
    PreparedModel,
    prepare,
)
from core.kinematics.solver import _normalize_linear_solver


DEFAULT_DENSITY = 7850.0
DEFAULT_GRAVITY = (0.0, 0.0, -9.81)


def _float_or_nan(val) -> float:
    return float("nan") if val is None else float(val)


def _decode_poses(raw_poses: dict) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for k, pair in (raw_poses or {}).items():
        out[int(k)] = (
            np.asarray(pair[0], dtype=np.float64),
            np.asarray(pair[1], dtype=np.float64),
        )
    return out


def _decode_velocities(raw_vels: dict) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for k, pair in (raw_vels or {}).items():
        out[int(k)] = (
            np.asarray(pair[0], dtype=np.float64),
            np.asarray(pair[1], dtype=np.float64),
        )
    return out


def _normalize_damping(damping: Union[float, Tuple[float, float], Sequence[float]]) -> Tuple[float, float]:
    if isinstance(damping, (int, float)):
        val = float(damping)
        return val, val
    seq = list(damping)
    if len(seq) != 2:
        raise ValueError("damping must be a scalar or a 2-element (linear, angular) sequence.")
    return float(seq[0]), float(seq[1])


class DynamicsSession:
    """Forward-dynamics session backed by the shared persistent Julia worker."""

    def __init__(
        self,
        bodies: Sequence[RigidBody],
        joints: Sequence[Joint],
        state: Optional[State] = None,
        ground_id: int = -1,
        ground_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        locked_body_ids: Optional[Iterable[int]] = None,
        *,
        gravity: Sequence[float] = DEFAULT_GRAVITY,
        default_density: float = DEFAULT_DENSITY,
        damping: Union[float, Tuple[float, float]] = 0.0,
        linear_solver: str = "dense",
        eps: float = 1e-10,
        tol: float = 1e-10,
        max_stab_iters: int = 5,
        forces: Optional[Sequence[Force]] = None,
        torques: Optional[Sequence[Torque]] = None,
        formulation_version: str = FORMULATION_COMPAT,
        grouping: str = GROUPING_COMPATIBILITY,
    ):
        self.bodies: List[RigidBody] = list(bodies)
        self.joints: List[Joint] = list(joints)
        self.state = state
        self.ground_id = int(ground_id)
        if ground_pose is None:
            self.ground_pose = (np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
        else:
            self.ground_pose = (
                np.asarray(ground_pose[0], dtype=np.float64).copy(),
                np.asarray(ground_pose[1], dtype=np.float64).copy(),
            )
        self.locked_body_ids = set(int(b) for b in (locked_body_ids or []))
        self.locked_body_ids.add(self.ground_id)

        g_arr = np.asarray(gravity, dtype=np.float64).reshape(3)
        if not np.isfinite(g_arr).all():
            raise ValueError("gravity must contain 3 finite numbers.")
        self.gravity = g_arr

        if not (np.isfinite(default_density) and float(default_density) > 0.0):
            raise ValueError("default_density must be positive and finite.")
        self.default_density = float(default_density)

        c_lin, c_ang = _normalize_damping(damping)
        if not (np.isfinite(c_lin) and c_lin >= 0.0 and np.isfinite(c_ang) and c_ang >= 0.0):
            raise ValueError("damping coefficients must be finite and non-negative.")
        self.linear_damping = c_lin
        self.angular_damping = c_ang

        self.linear_solver_name = _normalize_linear_solver(linear_solver)
        self.eps = float(eps)
        self.tol = float(tol)
        self.max_stab_iters = int(max_stab_iters)
        self.forces: List[Force] = list(forces) if forces is not None else []
        self.torques: List[Torque] = list(torques) if torques is not None else []
        self.formulation_version = formulation_version
        self.grouping = grouping

        self._model: Optional[PreparedModel] = None
        self._uploaded_key = None
        self._initialized = False
        self._session_id = uuid.uuid4().hex
        self._client = get_shared_julia_client()

    def set_linear_solver(self, name: str) -> None:
        self.linear_solver_name = _normalize_linear_solver(name)

    def _ensure_prepared_and_uploaded(self) -> PreparedModel:
        if self._model is None:
            self._model = prepare(
                self.bodies,
                self.joints,
                self.locked_body_ids,
                ground_id=self.ground_id,
                formulation_version=self.formulation_version,
                grouping=self.grouping,
            )
            self._uploaded_key = None
        key = (self._model.structural_signature, self._model.constant_signature)
        if key != self._uploaded_key or self._client._proc is None or self._client._proc.poll() is not None:
            self._client.call({
                "cmd": "prepare",
                "session_id": self._session_id,
                "model": serialize_prepared_model(self._model),
            })
            self._uploaded_key = key
            self._initialized = False
        return self._model

    def _ground_pose_lists(self):
        origin, rotation = self.ground_pose
        return (
            np.asarray(origin, dtype=float).tolist(),
            np.asarray(rotation, dtype=float).tolist(),
        )

    def _gather_poses(
        self,
        model: PreparedModel,
        pose_map: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], Dict[str, list]]:
        raw_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        serialized: Dict[str, list] = {}
        by_id = {int(b.id): b for b in self.bodies}
        for bid in model.body_ids:
            bid_i = int(bid)
            if pose_map is not None and bid_i in pose_map:
                p = np.asarray(pose_map[bid_i][0], dtype=np.float64).reshape(3)
                R = np.asarray(pose_map[bid_i][1], dtype=np.float64).reshape(3, 3)
            elif self.state is not None and self.state.get_body_pose(bid_i) is not None:
                pose = self.state.get_body_pose(bid_i)
                p = np.asarray(pose.origin, dtype=np.float64).reshape(3)
                R = np.asarray(pose.rotation_matrix, dtype=np.float64).reshape(3, 3)
            else:
                body = by_id.get(bid_i)
                if body is not None and body.local_frame is not None:
                    p = np.asarray(body.local_frame.origin, dtype=np.float64).reshape(3)
                    R = np.asarray(body.local_frame.rotation_matrix, dtype=np.float64).reshape(3, 3)
                else:
                    p = np.zeros(3, dtype=np.float64)
                    R = np.eye(3, dtype=np.float64)
            raw_map[bid_i] = (p, R)
            serialized[str(bid_i)] = [p.tolist(), R.tolist()]
        return raw_map, serialized

    def _gather_mass_properties(self, model: PreparedModel) -> Tuple[Dict[str, float], Dict[str, list]]:
        by_id = {int(b.id): b for b in self.bodies}
        movable = set(int(b) for b in model.analysis_plan.movable_body_ids)
        masses: Dict[str, float] = {}
        inertias: Dict[str, list] = {}
        for bid in model.body_ids:
            bid_i = int(bid)
            if bid_i not in movable:
                continue
            body = by_id[bid_i]
            rho_attr = getattr(body, "density", None)
            rho = self.default_density if rho_attr is None else float(rho_attr)
            if not (np.isfinite(rho) and rho > 0.0):
                raise ValueError(f"Body {bid_i} ({body.name}) has invalid density {rho}.")
            vol = float(body.volume) if body.volume is not None else 0.0
            if not (np.isfinite(vol) and vol > 0.0):
                raise ValueError(f"Movable body {bid_i} ({body.name}) must have positive volume (got {vol}).")
            if body.inertia_tensor is None:
                raise ValueError(f"Movable body {bid_i} ({body.name}) has no inertia_tensor.")
            I_unit = np.asarray(body.inertia_tensor, dtype=np.float64)
            if I_unit.shape != (3, 3) or not np.isfinite(I_unit).all():
                raise ValueError(f"Movable body {bid_i} ({body.name}) has invalid inertia_tensor.")
            m = rho * vol
            I_body = rho * 0.5 * (I_unit + I_unit.T)
            masses[str(bid_i)] = float(m)
            inertias[str(bid_i)] = I_body.tolist()
        return masses, inertias

    def _serialize_loads(
        self,
        model: PreparedModel,
        pose_map: Dict[int, Tuple[np.ndarray, np.ndarray]],
        forces: Sequence[Force],
        torques: Sequence[Torque],
    ) -> Tuple[List[dict], List[dict]]:
        movable = set(int(b) for b in model.analysis_plan.movable_body_ids)
        forces_out: List[dict] = []
        for f in forces:
            bid = int(f.body_id)
            if bid not in movable:
                continue
            p0, R0 = pose_map[bid]
            f_vec = np.asarray(f.get_force_vector(), dtype=np.float64).reshape(3)
            if f.frame is not None and f.frame.origin is not None:
                app_world = np.asarray(f.frame.origin, dtype=np.float64).reshape(3)
                local_point = R0.T @ (app_world - p0)
            else:
                local_point = np.zeros(3, dtype=np.float64)
            forces_out.append({
                "body_id": bid,
                "force": f_vec.tolist(),
                "local_point": local_point.tolist(),
            })

        torques_out: List[dict] = []
        for tq in torques:
            bid = int(tq.body_id)
            if bid not in movable:
                continue
            t_vec = np.asarray(tq.get_torque_vector(), dtype=np.float64).reshape(3)
            torques_out.append({
                "body_id": bid,
                "torque": t_vec.tolist(),
            })
        return forces_out, torques_out

    def _serialize_velocities(
        self,
        velocities: Optional[Dict[int, Tuple[Sequence[float], Sequence[float]]]],
    ) -> Optional[Dict[str, list]]:
        if velocities is None:
            return None
        out: Dict[str, list] = {}
        for bid, pair in velocities.items():
            v = np.asarray(pair[0], dtype=np.float64).reshape(3)
            w = np.asarray(pair[1], dtype=np.float64).reshape(3)
            out[str(int(bid))] = [v.tolist(), w.tolist()]
        return out

    def initialize(
        self,
        velocities: Optional[Dict[int, Tuple[Sequence[float], Sequence[float]]]] = None,
        *,
        poses: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        forces: Optional[Sequence[Force]] = None,
        torques: Optional[Sequence[Torque]] = None,
        t: float = 0.0,
    ) -> DynamicsSnapshot:
        """Upload model (if needed) and initialize dynamics state in Julia."""
        model = self._ensure_prepared_and_uploaded()
        pose_map, poses_json = self._gather_poses(model, poses)
        masses_json, inertias_json = self._gather_mass_properties(model)
        active_forces = self.forces if forces is None else list(forces)
        active_torques = self.torques if torques is None else list(torques)
        forces_json, torques_json = self._serialize_loads(model, pose_map, active_forces, active_torques)

        payload = {
            "cmd": "dyn_init",
            "session_id": self._session_id,
            "ground_pose": self._ground_pose_lists(),
            "poses": poses_json,
            "masses": masses_json,
            "inertias": inertias_json,
            "gravity": self.gravity.tolist(),
            "forces": forces_json,
            "torques": torques_json,
            "linear_damping": self.linear_damping,
            "angular_damping": self.angular_damping,
            "eps": self.eps,
            "tol": self.tol,
            "max_stab_iters": self.max_stab_iters,
            "t": float(t),
            "linear_solver": self.linear_solver_name,
        }
        vels_json = self._serialize_velocities(velocities)
        if vels_json is not None:
            payload["velocities"] = vels_json

        raw = self._client.call(payload)
        self._initialized = True
        return DynamicsSnapshot(
            t=_float_or_nan(raw.get("t")),
            kinetic_energy=_float_or_nan(raw.get("kinetic_energy")),
            potential_energy=_float_or_nan(raw.get("potential_energy")),
            external_work=_float_or_nan(raw.get("external_work", 0.0)),
            poses=_decode_poses(raw.get("poses")),
            velocities=_decode_velocities(raw.get("velocities")),
        )

    def step(
        self,
        h: float,
        nsteps: int = 1,
        *,
        return_every: Optional[int] = None,
        linear_solver: Optional[str] = None,
        trace: bool = False,
    ) -> DynamicsReport:
        """Advance dynamics by ``nsteps`` substeps of size ``h``."""
        if not self._initialized:
            raise RuntimeError("DynamicsSession must be initialized before calling step().")
        solver = self.linear_solver_name if linear_solver is None else _normalize_linear_solver(linear_solver)
        payload = {
            "cmd": "dyn_step",
            "session_id": self._session_id,
            "h": float(h),
            "nsteps": int(nsteps),
            "linear_solver": solver,
            "trace": bool(trace),
        }
        if return_every is not None:
            payload["return_every"] = int(return_every)

        started = time.perf_counter()
        raw = self._client.call(payload)
        wall_s = time.perf_counter() - started
        julia_wall_s = float(raw.get("wall_s", 0.0))

        phases_s = {str(k): float(v) for k, v in (raw.get("phases_s") or {}).items()}
        if trace:
            phases_s["ipc"] = max(0.0, wall_s - julia_wall_s)

        trajectory: List[DynamicsSnapshot] = []
        for snap in raw.get("trajectory") or []:
            trajectory.append(DynamicsSnapshot(
                t=_float_or_nan(snap.get("t")),
                kinetic_energy=_float_or_nan(snap.get("kinetic_energy")),
                potential_energy=_float_or_nan(snap.get("potential_energy")),
                external_work=_float_or_nan(snap.get("external_work", 0.0)),
                poses=_decode_poses(snap.get("poses")),
                velocities=_decode_velocities(snap.get("velocities")),
                max_pos_drift_after=_float_or_nan(snap.get("max_pos_drift_after", 0.0)),
                max_vel_drift_after=_float_or_nan(snap.get("max_vel_drift_after", 0.0)),
            ))

        return DynamicsReport(
            finite=bool(raw.get("finite", False)),
            failed=bool(raw.get("failed", True)),
            failure_reason=str(raw.get("failure_reason", "")),
            t=_float_or_nan(raw.get("t")),
            steps=int(raw.get("steps", 0)),
            kinetic_energy=_float_or_nan(raw.get("kinetic_energy")),
            potential_energy=_float_or_nan(raw.get("potential_energy")),
            external_work=_float_or_nan(raw.get("external_work", 0.0)),
            max_pos_drift_before=_float_or_nan(raw.get("max_pos_drift_before")),
            max_pos_drift_after=_float_or_nan(raw.get("max_pos_drift_after")),
            max_vel_drift_before=_float_or_nan(raw.get("max_vel_drift_before")),
            max_vel_drift_after=_float_or_nan(raw.get("max_vel_drift_after")),
            stab_iters=int(raw.get("stab_iters", 0)),
            linear_solves=int(raw.get("linear_solves", 0)),
            linear_failures=int(raw.get("linear_failures", 0)),
            linear_solver=str(raw.get("linear_solver", solver)),
            wall_s=wall_s,
            julia_wall_s=julia_wall_s,
            phases_s=phases_s,
            poses=_decode_poses(raw.get("poses")),
            velocities=_decode_velocities(raw.get("velocities")),
            trajectory=trajectory,
        )

    def get_state(self) -> DynamicsSnapshot:
        """Retrieve current poses, velocities, time, and energies from Julia."""
        if not self._initialized:
            raise RuntimeError("DynamicsSession is not initialized.")
        raw = self._client.call({
            "cmd": "dyn_get_state",
            "session_id": self._session_id,
        })
        return DynamicsSnapshot(
            t=_float_or_nan(raw.get("t")),
            kinetic_energy=_float_or_nan(raw.get("kinetic_energy")),
            potential_energy=_float_or_nan(raw.get("potential_energy")),
            external_work=_float_or_nan(raw.get("external_work", 0.0)),
            poses=_decode_poses(raw.get("poses")),
            velocities=_decode_velocities(raw.get("velocities")),
        )

    def set_state(
        self,
        *,
        poses: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        velocities: Optional[Dict[int, Tuple[Sequence[float], Sequence[float]]]] = None,
        t: Optional[float] = None,
        external_work: Optional[float] = None,
        ground_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> DynamicsSnapshot:
        """Overwrite poses, velocities, and/or time in the active Julia dynamics session."""
        if not self._initialized:
            raise RuntimeError("DynamicsSession is not initialized.")
        payload: Dict[str, object] = {
            "cmd": "dyn_set_state",
            "session_id": self._session_id,
        }
        if ground_pose is not None:
            self.ground_pose = (
                np.asarray(ground_pose[0], dtype=np.float64).copy(),
                np.asarray(ground_pose[1], dtype=np.float64).copy(),
            )
            payload["ground_pose"] = self._ground_pose_lists()
        if poses is not None:
            payload["poses"] = {
                str(int(bid)): [
                    np.asarray(pair[0], dtype=np.float64).reshape(3).tolist(),
                    np.asarray(pair[1], dtype=np.float64).reshape(3, 3).tolist(),
                ]
                for bid, pair in poses.items()
            }
        if velocities is not None:
            payload["velocities"] = self._serialize_velocities(velocities)
        if t is not None:
            payload["t"] = float(t)
        if external_work is not None:
            payload["external_work"] = float(external_work)

        raw = self._client.call(payload)
        return DynamicsSnapshot(
            t=_float_or_nan(raw.get("t")),
            kinetic_energy=_float_or_nan(raw.get("kinetic_energy")),
            potential_energy=_float_or_nan(raw.get("potential_energy")),
            external_work=_float_or_nan(raw.get("external_work", 0.0)),
            poses=_decode_poses(raw.get("poses")),
            velocities=_decode_velocities(raw.get("velocities")),
        )

    def release(self) -> None:
        """Drop dynamics and prepared model state for this session in Python and Julia."""
        self._model = None
        self._uploaded_key = None
        self._initialized = False
        try:
            if self._client._proc is not None and self._client._proc.poll() is None:
                self._client.call({"cmd": "dyn_release", "session_id": self._session_id})
                self._client.call({"cmd": "release", "session_id": self._session_id})
        except Exception:
            pass
