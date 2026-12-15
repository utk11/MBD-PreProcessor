"""Real-time playback of a forward-dynamics session in the viewer.

Runs on Qt's GUI thread: a single-shot QTimer advances the Julia dynamics
session by up to ``frame_ms`` of simulated time per tick (scaled by ``rate``),
bounded by a per-frame compute budget so frames never pile up and the UI stays
responsive. Poses are written into the document state and moved bodies redrawn.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from core.dynamics import DEFAULT_DENSITY, DynamicsSession, commit_poses


class DynamicsPlayer(QObject):
    MAX_HISTORY = 20000
    MAX_SUBSTEPS_PER_FRAME = 500
    INITIAL_SUBSTEP_CAP = 128

    state_changed = Signal(str)
    frame_updated = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session: Optional[DynamicsSession] = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self.initial_poses = {}
        self.history = []
        self.config = {}
        self.status = "idle"
        self.message = ""
        self.e0 = None
        self.t = 0.0
        self._running = False
        self._session_dirty = False
        self._last_tick_wall: Optional[float] = None
        self._ema_ms_per_step: Optional[float] = None
        self._ema_rtf: float = 0.0
        self._last_metrics: dict = {
            "t": 0.0,
            "realtime_factor": 0.0,
            "energy_drift": 0.0,
            "pos_drift": 0.0,
            "vel_drift": 0.0,
            "steps": 0,
            "wall_ms": 0.0,
            "status": "idle",
        }

    @property
    def running(self) -> bool:
        return bool(self._running)

    @property
    def paused(self) -> bool:
        return self.status == "paused" and not self._running

    @property
    def has_initial_poses(self) -> bool:
        return bool(self.initial_poses)

    def mark_session_dirty(self) -> None:
        """Invalidate the live Julia session so next Play/Step reinitializes from current poses."""
        if self.session is not None:
            self._session_dirty = True

    def _set_status(self, status: str, message: str = "") -> None:
        self.status = status
        self.message = message
        self.state_changed.emit(status)

    def _capture_initial_poses(self) -> None:
        doc = self.window.document
        self.initial_poses = {}
        if doc.state is None:
            return
        for body in doc.bodies:
            pose = doc.state.get_body_pose(body.id)
            if pose is not None:
                self.initial_poses[int(body.id)] = (
                    np.array(pose.origin, dtype=float, copy=True),
                    np.array(pose.rotation_matrix, dtype=float, copy=True),
                )

    def _initialize_session(
        self,
        *,
        gravity=(0.0, 0.0, -9.81),
        dt=5e-4,
        rate=1.0,
        frame_ms=16,
        duration_s=None,
        linear_solver="sparse",
        damping=0.0,
        include_loads=True,
        implicit_theta=0.5,
        default_density=DEFAULT_DENSITY,
        preserve_initial_poses=False,
    ):
        w = self.window
        doc = w.document
        if doc.state is None or not doc.bodies:
            raise ValueError("Load bodies before starting dynamics.")
        if not doc.joints and not getattr(doc, "force_elements", None):
            raise ValueError("Create joints or force elements before starting dynamics.")
        if not (0.0 < float(dt) <= 0.05):
            raise ValueError("dt must be in (0, 0.05] seconds.")
        if not (float(rate) > 0.0 and np.isfinite(float(rate))):
            raise ValueError("Playback rate must be finite and positive.")

        self.release()
        if not preserve_initial_poses or not self.initial_poses:
            self._capture_initial_poses()

        ground = w._body_pose_tuple(-1)
        self.session = DynamicsSession(
            list(doc.bodies),
            list(doc.joints.values()),
            doc.state,
            ground_pose=(np.asarray(ground[0], float), np.asarray(ground[1], float)),
            gravity=tuple(float(g) for g in gravity),
            default_density=float(default_density),
            damping=float(damping),
            linear_solver=linear_solver,
            forces=list(doc.forces.values()) if include_loads else [],
            torques=list(doc.torques.values()) if include_loads else [],
            force_elements=list(getattr(doc, "force_elements", {}).values()),
            implicit_theta=float(implicit_theta),
        )
        started = time.perf_counter()
        snap = self.session.initialize()
        init_ms = (time.perf_counter() - started) * 1000.0
        self.config = dict(
            gravity=list(map(float, gravity)),
            dt=float(dt),
            rate=float(rate),
            frame_ms=int(frame_ms),
            duration_s=None if duration_s is None else float(duration_s),
            linear_solver=str(linear_solver),
            damping=float(damping),
            include_loads=bool(include_loads),
            implicit_theta=float(implicit_theta),
            default_density=float(default_density),
        )
        self.history = []
        self.e0 = snap.total_energy
        self.t = snap.t
        self._session_dirty = False
        self._ema_ms_per_step = None
        self._ema_rtf = 0.0
        self._last_tick_wall = None
        self._last_metrics = {
            "t": float(snap.t),
            "realtime_factor": 0.0,
            "energy_drift": 0.0,
            "pos_drift": 0.0,
            "vel_drift": 0.0,
            "steps": 0,
            "wall_ms": float(init_ms),
            "status": self.status,
        }
        return snap, init_ms

    def start(
        self,
        *,
        gravity=(0.0, 0.0, -9.81),
        dt=1e-3,
        rate=1.0,
        frame_ms=16,
        duration_s=None,
        linear_solver="sparse",
        damping=0.0,
        include_loads=True,
        implicit_theta=0.5,
        default_density=DEFAULT_DENSITY,
        preserve_initial_poses=False,
    ):
        self.stop("replaced")
        snap, init_ms = self._initialize_session(
            gravity=gravity,
            dt=dt,
            rate=rate,
            frame_ms=frame_ms,
            duration_s=duration_s,
            linear_solver=linear_solver,
            damping=damping,
            include_loads=include_loads,
            implicit_theta=implicit_theta,
            default_density=default_density,
            preserve_initial_poses=preserve_initial_poses,
        )
        self._running = True
        self._last_tick_wall = time.perf_counter()
        self._set_status("running", "")
        self._last_metrics["status"] = "running"
        self.frame_updated.emit(dict(self._last_metrics))
        self.timer.start(int(frame_ms))
        return {
            "status": self.status,
            "init_ms": init_ms,
            "t": snap.t,
            "kinetic_energy": snap.kinetic_energy,
            "potential_energy": snap.potential_energy,
            "element_energy": snap.element_energy,
            "dissipated_energy": snap.dissipated_energy,
            "movable_bodies": len(snap.poses),
        }

    def pause(self) -> None:
        """Pause playback, leaving bodies at their current poses and keeping the session."""
        was_running = self._running
        self._running = False
        if self.timer.isActive():
            self.timer.stop()
        if was_running or self.status == "running":
            self._set_status("paused", "")
            self._last_metrics["status"] = "paused"
            self.frame_updated.emit(dict(self._last_metrics))

    def resume(self, settings: Optional[dict] = None) -> bool:
        """Resume a paused session, or reinitialize from current poses if settings changed."""
        if self._running:
            return True
        if self.session is None or self._session_dirty:
            cfg = dict(self.config)
            if settings:
                cfg.update(settings)
            if not cfg:
                return False
            self.start(
                gravity=cfg.get("gravity", (0.0, 0.0, -9.81)),
                dt=cfg.get("dt", 5e-4),
                rate=cfg.get("rate", 1.0),
                frame_ms=cfg.get("frame_ms", 16),
                duration_s=cfg.get("duration_s"),
                linear_solver=cfg.get("linear_solver", "sparse"),
                damping=cfg.get("damping", 0.0),
                include_loads=cfg.get("include_loads", True),
                implicit_theta=cfg.get("implicit_theta", 0.5),
                default_density=cfg.get("default_density", DEFAULT_DENSITY),
                preserve_initial_poses=True,
            )
            return True
        self._running = True
        self._last_tick_wall = time.perf_counter()
        self._set_status("running", "")
        self._last_metrics["status"] = "running"
        self.frame_updated.emit(dict(self._last_metrics))
        self.timer.start(int(self.config.get("frame_ms", 16)))
        return True

    def step_once(self, settings: Optional[dict] = None) -> Optional[dict]:
        """Advance exactly one frame while paused (initializing a session if needed)."""
        if self._running:
            return None
        if self.session is None or self._session_dirty:
            cfg = dict(self.config)
            if settings:
                cfg.update(settings)
            preserve = bool(self.initial_poses) and self.status == "paused"
            self._initialize_session(
                gravity=cfg.get("gravity", (0.0, 0.0, -9.81)),
                dt=cfg.get("dt", 5e-4),
                rate=cfg.get("rate", 1.0),
                frame_ms=cfg.get("frame_ms", 16),
                duration_s=cfg.get("duration_s"),
                linear_solver=cfg.get("linear_solver", "sparse"),
                damping=cfg.get("damping", 0.0),
                include_loads=cfg.get("include_loads", True),
                implicit_theta=cfg.get("implicit_theta", 0.5),
                default_density=cfg.get("default_density", DEFAULT_DENSITY),
                preserve_initial_poses=preserve,
            )
            self._set_status("paused", "")
        self._last_tick_wall = time.perf_counter()
        ok = self._advance_one_frame()
        if ok and self.status not in ("finished", "error", "failed"):
            self._set_status("paused", "")
        return dict(self._last_metrics)

    def _compute_substeps_for_frame(self) -> int:
        cfg = self.config
        frame_ms = float(cfg["frame_ms"])
        target_steps = max(1, int(round(frame_ms * 1e-3 * cfg["rate"] / cfg["dt"])))
        budget_ms = max(frame_ms * 0.85, 20.0)
        if self._ema_ms_per_step is not None and self._ema_ms_per_step > 0.0:
            allowed = max(1, int(budget_ms / self._ema_ms_per_step))
            cap = min(self.MAX_SUBSTEPS_PER_FRAME, allowed)
        else:
            cap = min(self.MAX_SUBSTEPS_PER_FRAME, self.INITIAL_SUBSTEP_CAP)
        return max(1, min(target_steps, cap))

    def _advance_one_frame(self) -> bool:
        if self.session is None:
            return False
        cfg = self.config
        nsteps = self._compute_substeps_for_frame()
        t_call0 = time.perf_counter()
        try:
            report = self.session.step(cfg["dt"], nsteps)
        except Exception as exc:  # worker failure: stop instead of spinning
            self.stop("error", str(exc))
            self.error_occurred.emit(str(exc))
            return False
        t_call1 = time.perf_counter()

        if not report.finite or report.failed:
            reason = report.failure_reason or "non-finite dynamics state"
            self.stop("failed", reason)
            self.error_occurred.emit(reason)
            return False

        self._apply(report)
        self.t = report.t

        # Update per-step wall estimate for adaptive frame budget
        step_wall_ms = (t_call1 - t_call0) * 1000.0
        ms_per_step = step_wall_ms / max(1, report.steps)
        if self._ema_ms_per_step is None:
            self._ema_ms_per_step = ms_per_step
        else:
            self._ema_ms_per_step = 0.7 * self._ema_ms_per_step + 0.3 * ms_per_step

        # Real-time factor based on actual wall time between frames
        now = time.perf_counter()
        if self._last_tick_wall is not None and now > self._last_tick_wall:
            dt_wall = max(now - self._last_tick_wall, 1e-4)
        else:
            dt_wall = max(t_call1 - t_call0, cfg["frame_ms"] * 1e-3)
        self._last_tick_wall = now
        dt_sim = report.steps * cfg["dt"]
        inst_rtf = dt_sim / dt_wall
        if self._ema_rtf <= 0.0:
            self._ema_rtf = inst_rtf
        else:
            self._ema_rtf = 0.75 * self._ema_rtf + 0.25 * inst_rtf

        e_balance = report.total_energy + report.dissipated_energy - report.external_work
        energy_drift = e_balance - self.e0 if self.e0 is not None else 0.0

        if len(self.history) < self.MAX_HISTORY:
            self.history.append({
                "t": report.t,
                "kinetic_energy": report.kinetic_energy,
                "potential_energy": report.potential_energy,
                "element_energy": report.element_energy,
                "dissipated_energy": report.dissipated_energy,
                "total_energy": report.total_energy,
                "energy_drift": energy_drift,
                "pos_drift": report.max_pos_drift_after,
                "vel_drift": report.max_vel_drift_after,
                "steps": report.steps,
                "julia_ms": report.julia_wall_s * 1000.0,
                "wall_ms": report.wall_s * 1000.0,
                "linear_failures": report.linear_failures,
            })

        self._last_metrics = {
            "t": float(report.t),
            "realtime_factor": float(self._ema_rtf),
            "energy_drift": float(energy_drift),
            "pos_drift": float(report.max_pos_drift_after),
            "vel_drift": float(report.max_vel_drift_after),
            "steps": int(report.steps),
            "wall_ms": float(step_wall_ms),
            "status": self.status,
        }
        self.frame_updated.emit(dict(self._last_metrics))

        if cfg["duration_s"] is not None and report.t >= float(cfg["duration_s"]):
            self.stop("finished")
        return True

    def _tick(self):
        if not self._running:
            return
        t0 = time.perf_counter()
        ok = self._advance_one_frame()
        if not ok or not self._running:
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        frame_ms = float(self.config.get("frame_ms", 16))
        delay_ms = max(1, int(round(frame_ms - elapsed_ms)))
        self.timer.start(delay_ms)

    def _apply(self, snapshot_or_report):
        w = self.window
        changed = commit_poses(w.document.state, snapshot_or_report)
        w.document.note_external_pose()
        coordinator = w.controller.coordinator
        if coordinator is not None and changed:
            coordinator.apply(changed)

    def stop(self, status="stopped", message=""):
        was_running = self._running or self.timer.isActive()
        self._running = False
        if self.timer.isActive():
            self.timer.stop()
        if was_running:
            self._set_status(status, message)
        elif status in ("error", "failed"):
            self._set_status(status, message)

    def reset(self):
        self.stop("reset")
        self.release()
        self._session_dirty = False
        w = self.window
        if not self.initial_poses or w.document.state is None:
            self.t = 0.0
            self._ema_rtf = 0.0
            self._set_status("reset", "")
            self._last_metrics.update({"t": 0.0, "realtime_factor": 0.0, "energy_drift": 0.0,
                                       "pos_drift": 0.0, "vel_drift": 0.0, "status": "reset"})
            self.frame_updated.emit(dict(self._last_metrics))
            return []
        for bid, (p, R) in self.initial_poses.items():
            w.document.state.set_body_pose(bid, p, R)
        w.document.note_external_pose()
        if w.controller.coordinator is not None:
            w.controller.coordinator.apply(list(self.initial_poses))
        if hasattr(w, "_refresh_settled_visuals"):
            try:
                w._refresh_settled_visuals()
            except Exception:
                pass
        self.t = 0.0
        self._ema_rtf = 0.0
        self._set_status("reset", "")
        self._last_metrics.update({"t": 0.0, "realtime_factor": 0.0, "energy_drift": 0.0,
                                   "pos_drift": 0.0, "vel_drift": 0.0, "status": "reset"})
        self.frame_updated.emit(dict(self._last_metrics))
        return list(self.initial_poses)

    def release(self):
        if self.session is not None:
            try:
                self.session.release()
            except Exception:
                pass
            self.session = None

    def summary(self, include_history=False, max_points=400):
        h = self.history
        out = {
            "status": self.status,
            "message": self.message,
            "t": self.t,
            "config": self.config,
            "frames": len(h),
        }
        if h:
            wall = np.array([x["wall_ms"] for x in h])
            jl = np.array([x["julia_ms"] for x in h])
            steps = np.array([x["steps"] for x in h])
            out.update({
                "energy_initial": self.e0,
                "energy_drift_max_abs": float(max(abs(x["energy_drift"]) for x in h)),
                "kinetic_energy_max": float(max(x["kinetic_energy"] for x in h)),
                "pos_drift_max": float(max(x["pos_drift"] for x in h)),
                "vel_drift_max": float(max(x["vel_drift"] for x in h)),
                "linear_failures": int(sum(x["linear_failures"] for x in h)),
                "frame_wall_ms_median": float(np.median(wall)),
                "frame_wall_ms_p95": float(np.percentile(wall, 95)),
                "julia_ms_per_step_median": float(np.median(jl / steps)),
                "steps_per_frame": int(steps[-1]),
                "realtime_factor_compute": float(steps.sum() * self.config["dt"] / (wall.sum() / 1000.0)),
            })
            if include_history:
                stride = max(1, len(h) // max_points)
                out["history"] = h[::stride]
        return out
