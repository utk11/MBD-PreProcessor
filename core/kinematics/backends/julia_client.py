"""Persistent Julia worker client for the kinematic solver.

Spawns one long-lived Julia process per Python process (shared across sessions
with a lock) so Julia's JIT compilation happens once at startup and never
recompiles when body/joint counts change.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from core.kinematics.prepared import ComponentPlan, PreparedModel


_REPO_ROOT = Path(__file__).resolve().parents[3]
_JULIA_PROJECT = _REPO_ROOT / "julia_engine"
_JULIA_SERVER = _JULIA_PROJECT / "src" / "Server.jl"


def find_julia_executable() -> str:
    """Locate the Julia binary via MBD_JULIA_EXE, PATH, or ~/.juliaup/bin."""
    override = os.environ.get("MBD_JULIA_EXE")
    if override and Path(override).is_file():
        return override
    found = shutil.which("julia")
    if found:
        return found
    for candidate in (
        Path.home() / ".juliaup" / "bin" / "julia",
        Path.home() / ".juliaup" / "bin" / "julia.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "Julia executable not found. Install Julia (https://julialang.org) "
        "or set MBD_JULIA_EXE to the path of your julia binary."
    )


def _serialize_plan(plan: ComponentPlan) -> Dict[str, Any]:
    return {
        "joint_indices": [int(x) for x in plan.joint_indices.tolist()],
        "joint_names": list(plan.joint_names),
        "movable_body_ids": [int(x) for x in plan.movable_body_ids],
        "movable_slots": [int(x) for x in plan.movable_slots.tolist()],
        "row_offset": [int(x) for x in plan.row_offset.tolist()],
        "row_counts": [int(x) for x in plan.row_counts.tolist()],
        "scatter_col": [[int(r[0]), int(r[1])] for r in plan.scatter_col.tolist()],
        "n_residual_rows": int(plan.n_residual_rows),
        "ncols": int(plan.ncols),
    }


def serialize_ground_pose(ground_pose):
    origin, rotation = ground_pose
    return (
        np.asarray(origin, dtype=float).tolist(),
        np.asarray(rotation, dtype=float).tolist(),
    )


def serialize_prepared_model(model: PreparedModel) -> Dict[str, Any]:
    return {
        "n_slots": int(model.n_slots),
        "n_joints": int(model.n_joints),
        "body_ids": [int(b) for b in model.body_ids],
        "slot_of": {str(int(k)): int(v) for k, v in model.slot_of.items()},
        "slot1": [int(x) for x in model.slot1.tolist()],
        "slot2": [int(x) for x in model.slot2.tolist()],
        "joint_type": [int(x) for x in model.joint_type.tolist()],
        "n_rows": [int(x) for x in model.n_rows.tolist()],
        "marker1_origin": np.asarray(model.marker1_origin, dtype=float).tolist(),
        "marker2_origin": np.asarray(model.marker2_origin, dtype=float).tolist(),
        "marker1_R": np.asarray(model.marker1_R, dtype=float).tolist(),
        "marker2_R": np.asarray(model.marker2_R, dtype=float).tolist(),
        "axis_local": np.asarray(model.axis_local, dtype=float).tolist(),
        "joint_param": np.asarray(model.joint_param, dtype=float).tolist(),
        "components": [_serialize_plan(c) for c in model.components],
        "analysis_plan": _serialize_plan(model.analysis_plan),
    }


class JuliaEngineClient:
    """Thread-safe persistent Julia worker RPC client."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self.warmup_s: float = 0.0
        self.julia_version: str = ""
        self.boot_count: int = 0

    def ensure_started(self) -> None:
        with self._lock:
            self._ensure_started_locked()

    def _ensure_started_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        julia_exe = find_julia_executable()
        if not _JULIA_SERVER.is_file():
            raise RuntimeError(f"Julia server script missing: {_JULIA_SERVER}")

        started = time.perf_counter()
        self._proc = subprocess.Popen(
            [
                julia_exe,
                f"--project={_JULIA_PROJECT}",
                "--startup-file=no",
                str(_JULIA_SERVER),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read()
            self._proc = None
            raise RuntimeError(f"Julia worker failed to start:\n{err}")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"Unexpected Julia startup handshake: {info}")
        self.julia_version = str(info.get("julia_version", ""))
        self.warmup_s = time.perf_counter() - started
        self.boot_count += 1

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._ensure_started_locked()
            assert self._proc is not None
            assert self._proc.stdin is not None
            assert self._proc.stdout is not None
            line = json.dumps(payload, allow_nan=False) + "\n"
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
                reply_line = self._proc.stdout.readline()
            except BrokenPipeError as exc:
                self._proc = None
                raise RuntimeError("Julia worker pipe broke.") from exc
            if not reply_line:
                err = ""
                if self._proc.stderr is not None and self._proc.poll() is not None:
                    err = self._proc.stderr.read()
                self._proc = None
                raise RuntimeError(f"Julia worker exited unexpectedly. {err}")
            reply = json.loads(reply_line)
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "Julia solver command failed."))
            return reply["result"]

    def eval(self, code: str) -> Dict[str, Any]:
        """Evaluate Julia code in the persistent worker's Main module.

        Returns ``{"output": str, "result": str, "error": Optional[str]}``.
        Serialized through the shared client lock (solver calls wait while an
        eval is running).
        """
        return self.call({"cmd": "eval", "code": str(code)})

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None or proc.poll() is not None:
                return
            try:
                if proc.stdin is not None:
                    proc.stdin.write('{"cmd":"shutdown"}\n')
                    proc.stdin.flush()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()


_SHARED_CLIENT: Optional[JuliaEngineClient] = None
_SHARED_LOCK = threading.Lock()


def get_shared_julia_client() -> JuliaEngineClient:
    """Return the process-wide persistent Julia worker client."""
    global _SHARED_CLIENT
    with _SHARED_LOCK:
        if _SHARED_CLIENT is None:
            _SHARED_CLIENT = JuliaEngineClient()
            atexit.register(_SHARED_CLIENT.shutdown)
        return _SHARED_CLIENT
