"""Real-time playback of a forward-dynamics session in the viewer.

Runs on Qt's GUI thread: a QTimer advances the Julia dynamics session by
``frame_ms`` of simulated time per tick (scaled by ``rate``), writes the poses
into the document state and redraws the moved bodies.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer

from core.dynamics import DynamicsSession, commit_poses


class DynamicsPlayer(QObject):
    MAX_HISTORY = 20000

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session: Optional[DynamicsSession] = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.initial_poses = {}
        self.history = []
        self.config = {}
        self.status = "idle"
        self.message = ""
        self.e0 = None
        self.t = 0.0

    @property
    def running(self) -> bool:
        return self.timer.isActive()

    def start(self, *, gravity=(0.0, 0.0, -9.81), dt=1e-3, rate=1.0, frame_ms=16,
              duration_s=None, linear_solver="sparse", damping=0.0, include_loads=True,
              implicit_theta=0.5):
        w = self.window
        doc = w.document
        if doc.state is None or not doc.bodies:
            raise ValueError("Load bodies before starting dynamics.")
        if not doc.joints and not getattr(doc, "force_elements", None):
            raise ValueError("Create joints or force elements before starting dynamics.")
        if not (0.0 < float(dt) <= 0.05):
            raise ValueError("dt must be in (0, 0.05] seconds.")
        self.stop("replaced")
        self.release()
        self.initial_poses = {}
        for body in doc.bodies:
            pose = doc.state.get_body_pose(body.id)
            if pose is not None:
                self.initial_poses[int(body.id)] = (
                    np.array(pose.origin, dtype=float, copy=True),
                    np.array(pose.rotation_matrix, dtype=float, copy=True),
                )
        ground = w._body_pose_tuple(-1)
        self.session = DynamicsSession(
            list(doc.bodies), list(doc.joints.values()), doc.state,
            ground_pose=(np.asarray(ground[0], float), np.asarray(ground[1], float)),
            gravity=tuple(float(g) for g in gravity),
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
        self.config = dict(gravity=list(map(float, gravity)), dt=float(dt), rate=float(rate),
                           frame_ms=int(frame_ms), duration_s=duration_s,
                           linear_solver=linear_solver, damping=float(damping),
                           implicit_theta=float(implicit_theta))
        self.history = []
        self.e0 = snap.total_energy
        self.t = snap.t
        self.status = "running"
        self.message = ""
        self.timer.start(int(frame_ms))
        return {"status": self.status, "init_ms": init_ms, "t": snap.t,
                "kinetic_energy": snap.kinetic_energy, "potential_energy": snap.potential_energy,
                "element_energy": snap.element_energy, "dissipated_energy": snap.dissipated_energy,
                "movable_bodies": len(snap.poses)}

    def _tick(self):
        cfg = self.config
        nsteps = max(1, int(round(cfg["frame_ms"] * 1e-3 * cfg["rate"] / cfg["dt"])))
        try:
            report = self.session.step(cfg["dt"], nsteps)
        except Exception as exc:  # worker failure: stop instead of spinning
            self.stop("error", str(exc))
            return
        if not report.finite or report.failed:
            self.stop("failed", report.failure_reason or "non-finite state")
            return
        self._apply(report)
        self.t = report.t
        e = report.total_energy + report.dissipated_energy - report.external_work
        if len(self.history) < self.MAX_HISTORY:
            self.history.append({
                "t": report.t, "kinetic_energy": report.kinetic_energy,
                "potential_energy": report.potential_energy,
                "element_energy": report.element_energy,
                "dissipated_energy": report.dissipated_energy,
                "total_energy": report.total_energy,
                "energy_drift": e - self.e0,
                "pos_drift": report.max_pos_drift_after, "vel_drift": report.max_vel_drift_after,
                "steps": report.steps, "julia_ms": report.julia_wall_s * 1000.0,
                "wall_ms": report.wall_s * 1000.0, "linear_failures": report.linear_failures,
            })
        if cfg["duration_s"] is not None and report.t >= float(cfg["duration_s"]):
            self.stop("finished")

    def _apply(self, snapshot_or_report):
        w = self.window
        changed = commit_poses(w.document.state, snapshot_or_report)
        w.document.note_external_pose()
        coordinator = w.controller.coordinator
        if coordinator is not None and changed:
            coordinator.apply(changed)

    def stop(self, status="stopped", message=""):
        if self.timer.isActive():
            self.timer.stop()
            self.status = status
            self.message = message
        elif status in ("error", "failed"):
            self.status, self.message = status, message

    def reset(self):
        self.stop("reset")
        w = self.window
        if not self.initial_poses or w.document.state is None:
            return []
        for bid, (p, R) in self.initial_poses.items():
            w.document.state.set_body_pose(bid, p, R)
        w.document.note_external_pose()
        if w.controller.coordinator is not None:
            w.controller.coordinator.apply(list(self.initial_poses))
        self.status = "reset"
        self.t = 0.0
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
        out = {"status": self.status, "message": self.message, "t": self.t,
               "config": self.config, "frames": len(h)}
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
