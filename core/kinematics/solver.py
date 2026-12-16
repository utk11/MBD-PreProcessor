"""Persistent Julia AD kinematic assembly session.

One ``KinematicSolver`` is one session backed by the shared persistent Julia
worker process. Topology/markers are prepared and uploaded once per structural
or marker revision. Each assembly, drag, or diagnostics solve executes in a
single round-trip with the entire ForwardDiff AD + LM + drag-projection loop
running natively in Julia.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import uuid

import numpy as np

from core.data_structures import Joint, State
from core.kinematics.backends.julia_client import (
    get_shared_julia_client,
    serialize_prepared_model,
)
from core.kinematics.prepared import (
    FORMULATION_COMPAT,
    GROUPING_COMPATIBILITY,
    constant_signature,
    prepare,
    refresh_constants,
    structural_signature,
)
from core.kinematics.reports import RevisionStamp, SolveReport, apply_stamp, commit_poses
from core.kinematics.trace import PhaseTrace


VALID_LINEAR_SOLVERS = ("dense", "sparse")


def _normalize_linear_solver(name: str) -> str:
    key = str(name).strip().lower()
    if key == "superlu":
        return "sparse"
    if key not in VALID_LINEAR_SOLVERS:
        raise ValueError(
            f"Unknown linear solver {name!r}. Valid options: {list(VALID_LINEAR_SOLVERS)}."
        )
    return key


@dataclass
class SolveRequest:
    """Owned numerical inputs for one worker request."""

    kind: str
    bodies: list
    joints: list
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]]
    ground_pose: Tuple[np.ndarray, np.ndarray]
    stamp: RevisionStamp
    dragged_body_id: Optional[int] = None
    target_origin: Optional[np.ndarray] = None
    target_rotation: Optional[np.ndarray] = None
    max_iters: int = 30
    tol: float = 1e-8
    pin_weight: float = 1.0
    pin_orientation: bool = False
    analyze: bool = False
    locked_body_ids: Tuple[int, ...] = ()
    linear_solver: Optional[str] = None
    trace: bool = False


class KinematicSolver:
    """Persistent Julia AD session over the fused Levenberg-Marquardt engine."""

    def __init__(
        self,
        bodies,
        joints: Sequence[Joint],
        state: Optional[State] = None,
        ground_id: int = -1,
        ground_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        locked_body_ids: Optional[Iterable[int]] = None,
        formulation_version: str = FORMULATION_COMPAT,
        grouping: str = GROUPING_COMPATIBILITY,
        diagnostics: str = "policy",
        linear_solver: str = "dense",
    ):
        if diagnostics not in ("policy", "compat", "off"):
            raise ValueError("diagnostics must be 'policy', 'compat', or 'off'.")
        self.bodies = bodies if isinstance(bodies, list) else list(bodies)
        self.joints = joints if isinstance(joints, list) else list(joints)
        self.state = state
        self.ground_id = int(ground_id)
        self.ground_pose = ground_pose if ground_pose is not None else (np.zeros(3), np.eye(3))
        self.locked_body_ids = set(int(b) for b in (locked_body_ids or []))
        self.locked_body_ids.add(self.ground_id)
        self.formulation_version = formulation_version
        self.grouping = grouping
        self.diagnostics = diagnostics
        self.linear_solver_name = _normalize_linear_solver(linear_solver)
        self._model = None
        self._uploaded_key = None
        self._topology_revision = None
        self._marker_revision = None
        self._session_id = uuid.uuid4().hex
        self._client = get_shared_julia_client()

    def set_linear_solver(self, name: str) -> None:
        """Switch linear methods while retaining prepared data in Julia."""
        self.linear_solver_name = _normalize_linear_solver(name)

    def release(self) -> None:
        """Drop this session's prepared data from Python and Julia."""
        self._model = None
        self._uploaded_key = None
        self._topology_revision = None
        self._marker_revision = None
        try:
            if self._client._proc is not None and self._client._proc.poll() is None:
                self._client.call({"cmd": "release", "session_id": self._session_id})
        except Exception:
            pass

    def invalidate(self, category: str) -> None:
        """Drop cached preparation for topology, marker, or pose changes."""
        key = category.strip().lower()
        if key in ("topology", "structure", "locks", "bodies", "joints"):
            self._model = None
            self._uploaded_key = None
            self._topology_revision = None
            self._marker_revision = None
        elif key in ("constants", "markers", "axes"):
            if self._model is not None:
                self._model = replace(self._model, constant_signature="invalid")
            self._uploaded_key = None
            self._marker_revision = None
        elif key in ("poses", "state"):
            pass
        else:
            raise ValueError(
                f"Unknown invalidation category {category!r}. "
                "Use 'topology', 'constants', or 'poses'."
            )

    def prewarm(self) -> None:
        """Ensure the persistent Julia worker is booted and model is uploaded."""
        trace = PhaseTrace(enabled=False)
        model = self._ensure_model(trace, None)
        self._ensure_uploaded(model)

    def solve_assembly(
        self,
        max_iters: int = 50,
        tol: float = 1e-9,
        analyze: Optional[bool] = None,
        trace: bool = False,
        stamp: Optional[RevisionStamp] = None,
        commit: Optional[bool] = None,
    ) -> SolveReport:
        do_analyze = self._wants_analysis(analyze, drag=False)
        return self._run_assembly(
            max_iters=max_iters,
            tol=tol,
            analyze=do_analyze,
            trace_enabled=trace,
            stamp=stamp,
            commit=commit,
            pose_map=None,
        )

    def solve_drag(
        self,
        dragged_body_id: int,
        target_origin: np.ndarray,
        target_R: Optional[np.ndarray] = None,
        pin_weight: float = 100.0,
        max_iters: int = 30,
        tol: float = 1e-8,
        pin_orientation: bool = False,
        trace: bool = False,
        analyze: Optional[bool] = None,
        stamp: Optional[RevisionStamp] = None,
        commit: Optional[bool] = None,
    ) -> SolveReport:
        if target_R is None:
            target_R = self._current_rotation(int(dragged_body_id))
        do_analyze = self._wants_analysis(analyze, drag=True)
        return self._run_drag(
            dragged_body_id=int(dragged_body_id),
            target_origin=np.asarray(target_origin, dtype=np.float64),
            target_rotation=np.asarray(target_R, dtype=np.float64),
            pin_weight=pin_weight,
            max_iters=max_iters,
            tol=tol,
            pin_orientation=pin_orientation,
            analyze=do_analyze,
            trace_enabled=trace,
            stamp=stamp,
            commit=commit,
            pose_map=None,
        )

    def solve_request(self, request: SolveRequest) -> SolveReport:
        """Solve from an owned snapshot. Does not write a live ``State``."""
        if request.linear_solver is not None:
            self.set_linear_solver(request.linear_solver)
        self.bodies = list(request.bodies)
        self.joints = list(request.joints)
        self.ground_pose = (
            np.array(request.ground_pose[0], dtype=np.float64, copy=True),
            np.array(request.ground_pose[1], dtype=np.float64, copy=True),
        )
        self.locked_body_ids = set(int(b) for b in request.locked_body_ids)
        self.locked_body_ids.add(self.ground_id)
        kind = request.kind

        if kind == "prewarm":
            started = time.perf_counter()
            trace = PhaseTrace(enabled=bool(request.trace))
            try:
                model = self._ensure_model(trace, request.stamp, request.poses)
                self._ensure_uploaded(model)
            except ValueError as exc:
                return self._invalid(f"Invalid model: {exc}", request.stamp, trace)
            report = SolveReport(
                True, 0, 0.0, 0.0, message="Prepared", finite=True, trace=trace
            )
            report.wall_s = time.perf_counter() - started
            report.linear_solver = self.linear_solver_name
            trace.backend = "julia_ad"
            trace.compile_s = self._client.warmup_s
            trace.compile_count = self._client.boot_count
            apply_stamp(report, request.stamp)
            return report

        if kind == "diagnose":
            return self._run_diagnose(request)

        if kind == "assembly":
            return self._run_assembly(
                max_iters=request.max_iters,
                tol=request.tol,
                analyze=True,
                trace_enabled=bool(request.trace),
                stamp=request.stamp,
                commit=False,
                pose_map=request.poses,
            )

        return self._run_drag(
            dragged_body_id=int(request.dragged_body_id),
            target_origin=np.asarray(request.target_origin, dtype=np.float64),
            target_rotation=np.asarray(request.target_rotation, dtype=np.float64),
            pin_weight=request.pin_weight,
            max_iters=request.max_iters,
            tol=request.tol,
            pin_orientation=request.pin_orientation,
            analyze=bool(request.analyze),
            trace_enabled=bool(request.trace),
            stamp=request.stamp,
            commit=False,
            pose_map=request.poses,
        )

    def _wants_analysis(self, override: Optional[bool], drag: bool) -> bool:
        if override is not None:
            return bool(override)
        if self.diagnostics == "off":
            return False
        if drag:
            return False
        return True

    def _current_rotation(self, body_id: int) -> np.ndarray:
        if self.state is not None:
            pose = self.state.get_body_pose(body_id)
            if pose is not None:
                return np.array(pose.rotation_matrix, dtype=np.float64, copy=True)
        return np.eye(3)

    def _ground_pose_lists(self):
        origin, rotation = self.ground_pose
        return (
            np.asarray(origin, dtype=float).tolist(),
            np.asarray(rotation, dtype=float).tolist(),
        )

    def _poses_dict(self, model, pose_map) -> Dict[str, list]:
        out: Dict[str, list] = {}
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        zero = [0.0, 0.0, 0.0]
        if pose_map is not None:
            for bid in model.body_ids:
                pair = pose_map.get(int(bid))
                if pair is None:
                    out[str(int(bid))] = [zero, eye]
                else:
                    out[str(int(bid))] = [
                        np.asarray(pair[0], dtype=float).tolist(),
                        np.asarray(pair[1], dtype=float).tolist(),
                    ]
            return out
        for bid in model.body_ids:
            pose = self.state.get_body_pose(int(bid)) if self.state is not None else None
            if pose is None:
                out[str(int(bid))] = [zero, eye]
            else:
                out[str(int(bid))] = [
                    np.asarray(pose.origin, dtype=float).tolist(),
                    np.asarray(pose.rotation_matrix, dtype=float).tolist(),
                ]
        return out

    def _body_rotations(self, pose_map=None) -> Dict[int, np.ndarray]:
        rot_map: Dict[int, np.ndarray] = {}
        if pose_map is not None:
            for bid, pair in pose_map.items():
                rot_map[int(bid)] = np.asarray(pair[1], dtype=np.float64)
            return rot_map
        for b in self.bodies:
            bid = int(b.id)
            pose = self.state.get_body_pose(bid) if self.state is not None else None
            if pose is not None:
                rot_map[bid] = np.asarray(pose.rotation_matrix, dtype=np.float64)
            elif getattr(b, "local_frame", None) is not None and b.local_frame.rotation_matrix is not None:
                rot_map[bid] = np.asarray(b.local_frame.rotation_matrix, dtype=np.float64)
        return rot_map

    def _ensure_model(self, trace: PhaseTrace, stamp: Optional[RevisionStamp], pose_map=None):
        use_revisions = stamp is not None and stamp.use_revisions
        if use_revisions:
            if self._model is None or stamp.topology_revision != self._topology_revision:
                trace.stale_model = self._model is not None
                self._model = self._prepare(pose_map)
                self._uploaded_key = None
                self._topology_revision = stamp.topology_revision
                self._marker_revision = stamp.marker_revision
            elif stamp.marker_revision != self._marker_revision:
                trace.stale_model = True
                self._model = refresh_constants(
                    self._model,
                    self.joints,
                    body_rotations=self._body_rotations(pose_map),
                    ground_rotation=self.ground_pose[1],
                )
                self._uploaded_key = None
                self._marker_revision = stamp.marker_revision
            return self._model

        struct = structural_signature(
            [int(b.id) for b in self.bodies],
            self.joints,
            self.locked_body_ids,
            self.ground_id,
            self.formulation_version,
            self.grouping,
        )
        const = constant_signature(
            [int(b.id) for b in self.bodies],
            self.joints,
            self.locked_body_ids,
            self.ground_id,
            self.formulation_version,
            self.grouping,
        )
        if self._model is None or struct != self._model.structural_signature:
            if self._model is not None:
                trace.stale_model = True
            self._model = self._prepare(pose_map)
            self._uploaded_key = None
        elif const != self._model.constant_signature:
            trace.stale_model = True
            self._model = refresh_constants(
                self._model,
                self.joints,
                body_rotations=self._body_rotations(pose_map),
                ground_rotation=self.ground_pose[1],
            )
            self._uploaded_key = None
        return self._model

    def _prepare(self, pose_map=None):
        return prepare(
            self.bodies,
            self.joints,
            self.locked_body_ids,
            ground_id=self.ground_id,
            formulation_version=self.formulation_version,
            grouping=self.grouping,
            body_rotations=self._body_rotations(pose_map),
            ground_rotation=self.ground_pose[1],
        )

    def _ensure_uploaded(self, model) -> None:
        key = (model.structural_signature, model.constant_signature)
        if key == self._uploaded_key and self._client._proc is not None and self._client._proc.poll() is None:
            return
        self._client.call({
            "cmd": "prepare",
            "session_id": self._session_id,
            "model": serialize_prepared_model(model),
        })
        self._uploaded_key = key

    def _decode_report(
        self,
        raw: Dict,
        trace: PhaseTrace,
        wall_s: float,
        stamp: Optional[RevisionStamp],
        dragged_body_id: Optional[int] = None,
    ) -> SolveReport:
        poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for k, pair in raw.get("poses", {}).items():
            poses[int(k)] = (
                np.asarray(pair[0], dtype=np.float64),
                np.asarray(pair[1], dtype=np.float64),
            )
        tr_raw = raw.get("trace") or {}
        trace.backend = str(tr_raw.get("backend", "julia_ad"))
        trace.iterations = int(tr_raw.get("iterations", raw.get("iterations", 0)))
        trace.accepted_steps = int(tr_raw.get("accepted_steps", 0))
        trace.rejected_steps = int(tr_raw.get("rejected_steps", 0))
        trace.linear_solves = int(tr_raw.get("linear_solves", 0))
        trace.linear_iterations = int(tr_raw.get("linear_iterations", 0))
        trace.linear_failures = int(tr_raw.get("linear_failures", 0))
        trace.linear_solver = str(tr_raw.get("linear_solver", self.linear_solver_name))
        trace.last_step_norm = float(tr_raw.get("last_step_norm") or 0.0)
        trace.pin_error = tr_raw.get("pin_error")
        trace.joint_feasible = bool(tr_raw.get("joint_feasible", raw.get("joint_feasible", False)))
        trace.numerical_failure = bool(tr_raw.get("numerical_failure", not raw.get("finite", True)))
        trace.failure_reason = str(tr_raw.get("failure_reason", ""))
        trace.compile_s = self._client.warmup_s
        trace.compile_count = self._client.boot_count
        for k, v in (tr_raw.get("phases_s") or {}).items():
            trace.phases_s[str(k)] = float(v)
        # Track IPC + serialization overhead explicitly in trace
        julia_wall = float(raw.get("wall_s", 0.0))
        if trace.enabled:
            trace.phases_s["ipc"] = max(0.0, wall_s - julia_wall)

        report = SolveReport(
            converged=bool(raw.get("converged", False)),
            iterations=int(raw.get("iterations", 0)),
            final_residual_norm=float(raw["final_residual_norm"]) if raw.get("final_residual_norm") is not None else float("inf"),
            max_residual=float(raw["max_residual"]) if raw.get("max_residual") is not None else float("inf"),
            per_joint_residual={
                str(k): (float(v) if v is not None else float("inf"))
                for k, v in (raw.get("per_joint_residual") or {}).items()
            },
            moved_bodies=[int(b) for b in (raw.get("moved_bodies") or [])],
            redundant_joints=[str(x) for x in (raw.get("redundant_joints") or [])],
            dof=raw.get("dof"),
            message=str(raw.get("message", "")),
            trace=trace,
            finite=bool(raw.get("finite", False)),
            poses=poses,
            target_error=raw.get("target_error"),
            joint_feasible=raw.get("joint_feasible"),
            wall_s=wall_s,
            linear_solver=self.linear_solver_name,
            dragged_body_id=dragged_body_id,
        )
        apply_stamp(report, stamp)
        return report

    def _run_assembly(
        self,
        *,
        max_iters: int,
        tol: float,
        analyze: bool,
        trace_enabled: bool,
        stamp: Optional[RevisionStamp],
        commit: Optional[bool],
        pose_map,
    ) -> SolveReport:
        started = time.perf_counter()
        trace = PhaseTrace(enabled=trace_enabled)
        try:
            with trace.phase("prepare"):
                model = self._ensure_model(trace, stamp, pose_map)
                self._ensure_uploaded(model)
        except ValueError as exc:
            return self._invalid(f"Invalid model: {exc}", stamp, trace)

        raw = self._client.call({
            "cmd": "solve_assembly",
            "session_id": self._session_id,
            "ground_pose": self._ground_pose_lists(),
            "poses": self._poses_dict(model, pose_map),
            "max_iters": int(max_iters),
            "tol": float(tol),
            "joint_weight": 1e3,
            "analyze": bool(analyze),
            "diagnostics_tol": 1e-8,
            "linear_solver": self.linear_solver_name,
            "trace": bool(trace_enabled),
        })
        wall_s = time.perf_counter() - started
        report = self._decode_report(raw, trace, wall_s, stamp)
        should_commit = (self.state is not None) if commit is None else bool(commit)
        if should_commit and report.finite and self.state is not None:
            commit_poses(self.state, report)
        return report

    def _run_drag(
        self,
        *,
        dragged_body_id: int,
        target_origin: np.ndarray,
        target_rotation: np.ndarray,
        pin_weight: float,
        max_iters: int,
        tol: float,
        pin_orientation: bool,
        analyze: bool,
        trace_enabled: bool,
        stamp: Optional[RevisionStamp],
        commit: Optional[bool],
        pose_map,
    ) -> SolveReport:
        started = time.perf_counter()
        trace = PhaseTrace(enabled=trace_enabled)
        try:
            with trace.phase("prepare"):
                model = self._ensure_model(trace, stamp, pose_map)
                self._ensure_uploaded(model)
        except ValueError as exc:
            return self._invalid(f"Invalid model: {exc}", stamp, trace)

        raw = self._client.call({
            "cmd": "solve_drag",
            "session_id": self._session_id,
            "ground_pose": self._ground_pose_lists(),
            "poses": self._poses_dict(model, pose_map),
            "dragged_body_id": int(dragged_body_id),
            "target_origin": np.asarray(target_origin, dtype=float).tolist(),
            "target_rotation": np.asarray(target_rotation, dtype=float).tolist(),
            "max_iters": int(max_iters),
            "tol": float(tol),
            "pin_weight": float(pin_weight),
            "pin_orientation": bool(pin_orientation),
            "joint_weight": 1e3,
            "analyze": bool(analyze),
            "diagnostics_tol": 1e-8,
            "linear_solver": self.linear_solver_name,
            "trace": bool(trace_enabled),
        })
        wall_s = time.perf_counter() - started
        report = self._decode_report(raw, trace, wall_s, stamp, dragged_body_id=dragged_body_id)
        should_commit = (self.state is not None) if commit is None else bool(commit)
        if should_commit and report.finite and self.state is not None:
            commit_poses(self.state, report)
        return report

    def _run_diagnose(self, request: SolveRequest) -> SolveReport:
        started = time.perf_counter()
        trace = PhaseTrace(enabled=bool(request.trace))
        try:
            with trace.phase("prepare"):
                model = self._ensure_model(trace, request.stamp, request.poses)
                self._ensure_uploaded(model)
        except ValueError as exc:
            return self._invalid(f"Invalid model: {exc}", request.stamp, trace)

        raw = self._client.call({
            "cmd": "diagnose",
            "session_id": self._session_id,
            "ground_pose": self._ground_pose_lists(),
            "poses": self._poses_dict(model, request.poses),
            "tol": float(request.tol),
            "diagnostics_tol": 1e-8,
            "trace": bool(request.trace),
        })
        wall_s = time.perf_counter() - started
        return self._decode_report(raw, trace, wall_s, request.stamp)

    def _invalid(self, message: str, stamp: Optional[RevisionStamp], trace: PhaseTrace) -> SolveReport:
        report = SolveReport(
            converged=False,
            iterations=0,
            final_residual_norm=float("inf"),
            max_residual=float("inf"),
            message=message,
            trace=trace,
            finite=False,
        )
        apply_stamp(report, stamp)
        return report
