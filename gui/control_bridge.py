"""Opt-in local IPC; every document and viewer command executes on Qt's GUI thread."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import uuid

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtNetwork import QLocalServer

from core.data_structures import Frame, JointType
from core.force_elements import (
    Bushing,
    SpringDamper,
    TorsionalSpringDamper,
    capture_element_markers,
)
from core.geometry_utils import GeometryUtils
from core.joint_factory import make_joint, resolve_frame
from core.project_store import read_project, resolve_step_file, save_project
from core.transforms import attachment_world_frame, body_world_pose
from gui.dynamics_player import DynamicsPlayer


def json_safe(value):
    """Never put NaN or Infinity into a JSON response."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class ApplicationControlBridge(QObject):
    def __init__(self, window, socket_name="mbd-preprocessor"):
        super().__init__(window)
        self.window = window
        self.operations = OrderedDict()
        self.solve_log = []
        self._max_solve_log = 4096
        self.connections = {}
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.UserAccessOption)
        self.server.newConnection.connect(self._connect)
        if not self.server.listen(socket_name):
            raise RuntimeError(f"Control socket '{socket_name}' unavailable: {self.server.errorString()}")
        window.controller.trace_enabled = True
        window.controller.scheduler.report_processed.connect(self._solve_finished)
        window.load_finished.connect(self._load_finished)
        self.dynamics = DynamicsPlayer(window)

    def close(self):
        self.dynamics.stop()
        self.server.close()
        for socket in list(self.connections):
            socket.abort()

    def _connect(self):
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            self.connections[socket] = bytearray()
            socket.readyRead.connect(lambda s=socket: self._read(s))
            socket.disconnected.connect(lambda s=socket: self._disconnect(s))

    def _disconnect(self, socket):
        self.connections.pop(socket, None)
        socket.deleteLater()

    def _read(self, socket):
        buffer = self.connections[socket]
        buffer.extend(bytes(socket.readAll()))
        if len(buffer) > 65536:
            socket.abort()
            return
        if b"\n" not in buffer:
            return
        try:
            request = json.loads(bytes(buffer).split(b"\n", 1)[0])
            result = self.dispatch(request["command"], request.get("arguments", {}))
            response = {"ok": True, "result": json_safe(result)}
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        socket.write(json.dumps(response, allow_nan=False).encode("utf-8") + b"\n")
        socket.disconnectFromServer()

    def _idle(self):
        w = self.window
        queue = w.controller.scheduler.queue
        if w._load_workers or queue.active is not None or queue.pending is not None or w._dragging_body_ref is not None:
            raise ValueError("Application is busy. Check get_state/get_operation before retrying.")
        if self.dynamics.running:
            raise ValueError("Dynamics is running. Call dynamics_stop first.")

    def _body(self, body_id):
        body = self.window.document.body_by_id(int(body_id))
        if body is None:
            raise ValueError(f"Body {body_id} does not exist.")
        return body

    def _validate_endpoint_body(self, body_id: int) -> None:
        if int(body_id) != -1:
            self._body(int(body_id))

    def _endpoint_pose(self, body_id: int):
        w = self.window
        bid = int(body_id)
        if bid == -1:
            return w._body_pose_tuple(-1)
        body = self._body(bid)
        if w.document.state is not None:
            pose = w.document.state.get_body_pose(bid)
            if pose is not None:
                return pose.origin.copy(), pose.rotation_matrix.copy()
        return body_world_pose(body)

    def _resolve_frame_for_body(self, body_id: int, frame_name: str) -> Frame:
        w = self.window
        bid = int(body_id)
        if hasattr(w, "_joint_frames_for_body"):
            opts = {opt.name: opt for opt in w._joint_frames_for_body(bid)}
            if frame_name in opts:
                bodies_by_id = {-1: getattr(w, "ground_body", None), **{int(b.id): b for b in w.document.bodies}}
                return resolve_frame(opts[frame_name], bodies_by_id.get(bid), ground_pose=self._endpoint_pose(bid))
            raise ValueError(f"Frame '{frame_name}' not available for body {bid}. Available: {list(opts)}")
        # Fallback for minimal/headless window (e.g. ControlWindow in tests)
        if frame_name in w.document.frames:
            parent = w.document.frame_to_body.get(frame_name)
            if parent is not None and int(parent) != bid:
                raise ValueError(f"Frame '{frame_name}' belongs to body {parent}, not body {bid}.")
            coords = w.document.frame_coordinates.get(frame_name, "world")
            owner = None if (parent is None or int(parent) == -1) else self._body(int(parent))
            world = attachment_world_frame(w.document.frames[frame_name], owner, coords)
            return Frame(np.array(world.origin, copy=True), np.array(world.rotation_matrix, copy=True), frame_name)
        if bid == -1 and frame_name == "World Frame":
            p, R = self._endpoint_pose(-1)
            return Frame(np.array(p, copy=True), np.array(R, copy=True), frame_name)
        if bid != -1:
            body = self._body(bid)
            if body.local_frame is not None and body.local_frame.name == frame_name:
                p, R = self._endpoint_pose(bid)
                return Frame(np.array(p, copy=True), np.array(R, copy=True), frame_name)
        raise ValueError(f"Frame '{frame_name}' not available for body {bid}.")

    def _resolve_single_element_frame(self, body1_id: int, body2_id: int, frame_name: str) -> Frame:
        w = self.window
        for bid in (int(body1_id), int(body2_id), -1):
            try:
                return self._resolve_frame_for_body(bid, frame_name)
            except ValueError:
                pass
        if frame_name in w.document.frames:
            parent = w.document.frame_to_body.get(frame_name)
            coords = w.document.frame_coordinates.get(frame_name, "world")
            owner = None if (parent is None or int(parent) == -1) else w.document.body_by_id(int(parent))
            world = attachment_world_frame(w.document.frames[frame_name], owner, coords)
            return Frame(np.array(world.origin, copy=True), np.array(world.rotation_matrix, copy=True), frame_name)
        raise ValueError(f"Frame '{frame_name}' not found.")

    @staticmethod
    def _serialize_force_element(el) -> dict:
        rec = {
            "name": el.name,
            "type": el.element_type,
            "body1_id": el.body1_id,
            "body2_id": el.body2_id,
        }
        if isinstance(el, SpringDamper):
            rec.update({
                "stiffness": el.stiffness,
                "damping": el.damping,
                "free_length": el.free_length,
                "preload": el.preload,
            })
        elif isinstance(el, TorsionalSpringDamper):
            rec.update({
                "axis": el.axis,
                "stiffness": el.stiffness,
                "damping": el.damping,
                "free_angle": el.free_angle,
                "preload": el.preload,
            })
        elif isinstance(el, Bushing):
            rec.update({
                "translational_stiffness": el.translational_stiffness,
                "translational_damping": el.translational_damping,
                "rotational_stiffness": el.rotational_stiffness,
                "rotational_damping": el.rotational_damping,
                "preload_force": el.preload_force,
                "preload_torque": el.preload_torque,
            })
        return rec

    def _operation(self, kind, identity):
        # Bounded history; completed operations can be evicted, active ones cannot.
        for key in list(self.operations):
            if len(self.operations) < 64:
                break
            if self.operations[key]["status"] != "running":
                del self.operations[key]
        key = uuid.uuid4().hex
        result = {"operation_id": key, "kind": kind, "identity": identity, "status": "running"}
        self.operations[key] = result
        return dict(result)

    def _record_solve_log(self, report, accepted):
        trace = getattr(report, "trace", None)
        phases_ms = {}
        if trace is not None and getattr(trace, "phases_s", None):
            phases_ms = {str(k): float(v) * 1000.0 for k, v in trace.phases_s.items()}
        entry = json_safe({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "kind": report.kind,
            "request_id": report.request_id,
            "gesture_id": report.gesture_id,
            "finalize": bool(report.finalize),
            "accepted": bool(accepted),
            "finite": bool(report.finite),
            "converged": bool(report.converged),
            "joint_feasible": report.joint_feasible,
            "dragged_body_id": report.dragged_body_id,
            "linear_solver": report.linear_solver or self.window.controller.linear_solver_name,
            "backend": getattr(trace, "backend", "") if trace is not None else "",
            "wall_ms": float(getattr(report, "wall_s", 0.0)) * 1000.0,
            "phases_ms": phases_ms,
            "iterations": int(report.iterations),
            "accepted_steps": int(getattr(trace, "accepted_steps", 0)) if trace is not None else 0,
            "rejected_steps": int(getattr(trace, "rejected_steps", 0)) if trace is not None else 0,
            "linear_solves": int(getattr(trace, "linear_solves", 0)) if trace is not None else 0,
            "linear_iterations": int(getattr(trace, "linear_iterations", 0)) if trace is not None else 0,
            "linear_failures": int(getattr(trace, "linear_failures", 0)) if trace is not None else 0,
            "copy_count": int(getattr(trace, "copy_count", 0)) if trace is not None else 0,
            "compile_count": int(getattr(trace, "compile_count", 0)) if trace is not None else 0,
            "compile_s": float(getattr(trace, "compile_s", 0.0)) if trace is not None else 0.0,
            "max_residual": report.max_residual,
            "final_residual_norm": report.final_residual_norm,
            "target_error_meters": report.target_error,
            "dof": report.dof,
            "message": report.message,
        })
        self.solve_log.append(entry)
        if len(self.solve_log) > self._max_solve_log:
            del self.solve_log[: len(self.solve_log) - self._max_solve_log]

    @staticmethod
    def _summarize_entries(entries):
        if not entries:
            return {"count": 0}
        walls = np.array([float(e["wall_ms"]) for e in entries if e.get("wall_ms") is not None], dtype=float)
        iters = np.array([int(e["iterations"]) for e in entries], dtype=float)
        res = np.array([float(e["max_residual"]) for e in entries if e.get("max_residual") is not None], dtype=float)
        summary = {
            "count": len(entries),
            "accepted_count": sum(1 for e in entries if e.get("accepted")),
            "converged_count": sum(1 for e in entries if e.get("converged")),
            "feasible_count": sum(1 for e in entries if e.get("joint_feasible")),
            "total_iterations": int(np.sum(iters)),
            "median_iterations": float(np.median(iters)),
        }
        if walls.size:
            summary.update({
                "total_wall_ms": float(np.sum(walls)),
                "min_wall_ms": float(np.min(walls)),
                "mean_wall_ms": float(np.mean(walls)),
                "median_wall_ms": float(np.median(walls)),
                "p95_wall_ms": float(np.percentile(walls, 95)),
                "max_wall_ms": float(np.max(walls)),
            })
        if res.size:
            summary.update({
                "median_max_residual": float(np.median(res)),
                "worst_max_residual": float(np.max(res)),
            })
        return summary

    def _solve_finished(self, report, accepted):
        self._record_solve_log(report, accepted)
        for operation in self.operations.values():
            if operation["kind"] != "load" and operation["status"] == "running" and operation["identity"] == report.request_id:
                operation.update(
                    status="completed" if accepted else "failed" if not report.finite else "superseded",
                    result=json_safe({
                        "converged": report.converged, "joint_feasible": report.joint_feasible,
                        "target_error_meters": report.target_error, "max_residual": report.max_residual,
                        "iterations": report.iterations, "dof": report.dof,
                        "wall_ms": float(getattr(report, "wall_s", 0.0)) * 1000.0,
                        "message": report.message, "per_joint_residual": report.per_joint_residual,
                    }),
                )

    def _load_finished(self, generation, success, message):
        for operation in self.operations.values():
            if operation["kind"] == "load" and operation["identity"] == generation:
                operation.update(status="completed" if success else "failed", message=message)

    def dispatch(self, command, arguments):
        w = self.window
        if w._close_requested:
            raise ValueError("Application is closing.")
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be an object.")
        if command == "get_state":
            queue = w.controller.scheduler.queue
            return json_safe({
                "generation": w.document.generation, "unit_scale": w.document.unit_scale,
                "source_cad_path": w.document.source_cad_path,
                "loading": bool(w._load_workers), "solver_active": None if queue.active is None else queue.active.kind,
                "solver_pending": None if queue.pending is None else queue.pending.kind,
                "bodies": [{
                    "id": b.id, "name": b.name, "visible": b.visible,
                    "origin_meters": body_world_pose(b)[0], "rotation_matrix": body_world_pose(b)[1],
                } for b in w.document.bodies],
                "joints": [{"name": j.name, "type": j.joint_type.name,
                    "body1_id": j.body1_id, "body2_id": j.body2_id, "axis": j.axis,
                    "motorized": j.is_motorized} for j in w.document.joints.values()],
                "frames": [{"name": name, "parent_body_id": w.document.frame_to_body.get(name),
                    "coordinates": w.document.frame_coordinates.get(name, "world"),
                    "origin": f.origin, "rotation_matrix": f.rotation_matrix} for name, f in w.document.frames.items()],
                "forces": list(w.document.forces), "torques": list(w.document.torques),
                "force_elements": [
                    self._serialize_force_element(el)
                    for el in getattr(w.document, "force_elements", {}).values()
                ],
            })
        if command == "get_operation":
            operation = self.operations[arguments["operation_id"]]
            if operation["kind"] == "load" and operation["status"] == "running" and operation["identity"] < w._load_generation:
                operation["status"] = "superseded"
            return dict(operation)
        if command == "get_solve_log":
            kind = arguments.get("kind")
            include_entries = bool(arguments.get("include_entries", True))
            entries = [e for e in self.solve_log if (kind is None or e.get("kind") == kind)]
            by_kind = {}
            for k in sorted({e.get("kind", "") for e in entries}):
                by_kind[k] = self._summarize_entries([e for e in entries if e.get("kind") == k])
            result = {
                "total_entries": len(entries),
                "summary": self._summarize_entries(entries),
                "by_kind": by_kind,
            }
            if include_entries:
                result["entries"] = entries
            return json_safe(result)
        if command == "clear_solve_log":
            cleared = len(self.solve_log)
            self.solve_log.clear()
            return {"cleared": cleared}
        if command == "get_body_features":
            body = self._body(arguments["body_id"])
            faces_props = getattr(w, "face_properties_map", {}).get(body.id, [])
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import (
                GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus,
            )
            features = []
            for fp in faces_props:
                surf = BRepAdaptor_Surface(fp.face, True)
                stype = surf.GetType()
                item = {
                    "face_index": int(fp.face_index),
                    "area_m2": float(fp.area),
                    "center_meters": fp.center.tolist(),
                    "normal": fp.normal.tolist(),
                }
                if stype == GeomAbs_Cylinder:
                    cyl = surf.Cylinder()
                    ax = cyl.Axis()
                    loc = ax.Location()
                    d = ax.Direction()
                    item["surface_type"] = "cylinder"
                    item["radius_meters"] = float(cyl.Radius()) * float(fp.unit_scale)
                    item["axis_location_meters"] = [
                        loc.X() * fp.unit_scale, loc.Y() * fp.unit_scale, loc.Z() * fp.unit_scale,
                    ]
                    item["axis_direction"] = [d.X(), d.Y(), d.Z()]
                elif stype == GeomAbs_Plane:
                    item["surface_type"] = "plane"
                elif stype == GeomAbs_Cone:
                    cone = surf.Cone()
                    ax = cone.Axis()
                    d = ax.Direction()
                    item["surface_type"] = "cone"
                    item["axis_direction"] = [d.X(), d.Y(), d.Z()]
                elif stype == GeomAbs_Sphere:
                    sph = surf.Sphere()
                    item["surface_type"] = "sphere"
                    item["radius_meters"] = float(sph.Radius()) * float(fp.unit_scale)
                elif stype == GeomAbs_Torus:
                    item["surface_type"] = "torus"
                else:
                    item["surface_type"] = "other"
                features.append(item)
            return json_safe({
                "body_id": body.id,
                "name": body.name,
                "origin_meters": body_world_pose(body)[0],
                "faces": features,
            })
        if command == "capture_view":
            with tempfile.NamedTemporaryFile(suffix=".png", prefix="mbd-view-", delete=False) as output:
                path = output.name
            if not w.display.View.Dump(path):
                Path(path).unlink(missing_ok=True)
                raise RuntimeError("Viewer capture failed.")
            return {"path": path}
        if command == "dynamics_status":
            return json_safe(self.dynamics.summary(
                include_history=bool(arguments.get("include_history", False)),
                max_points=int(arguments.get("max_points", 400))))
        if command == "dynamics_stop":
            self.dynamics.stop()
            return json_safe(self.dynamics.summary())
        if command == "dynamics_reset":
            self.dynamics.stop()
            return {"reset_body_ids": self.dynamics.reset()}
        self._idle()
        if command == "dynamics_start":
            gravity = arguments.get("gravity", [0.0, 0.0, -9.81])
            duration = arguments.get("duration_s")
            return json_safe(self.dynamics.start(
                gravity=gravity,
                dt=float(arguments.get("dt", 1e-3)),
                rate=float(arguments.get("rate", 1.0)),
                frame_ms=int(arguments.get("frame_ms", 16)),
                duration_s=None if duration is None else float(duration),
                linear_solver=str(arguments.get("linear_solver", "sparse")),
                damping=float(arguments.get("damping", 0.0)),
                include_loads=bool(arguments.get("include_loads", True)),
                implicit_theta=float(arguments.get("implicit_theta", 0.5)),
            ))
        if command in ("load_step", "load_project"):
            path = Path(arguments["path"]).expanduser().resolve(strict=True)
            project = read_project(str(path)) if command == "load_project" else None
            cad = resolve_step_file(str(path), project) if project else str(path)
            if cad is None:
                raise ValueError("Project's STEP file is missing. Restore the file or correct its saved path.")
            generation = w._start_import(cad, project, interactive=False)
            return self._operation("load", generation)
        if command == "save_project":
            if not w.document.source_cad_path:
                raise ValueError("Load CAD before saving a project.")
            path = Path(arguments["path"]).expanduser().resolve()
            if path.suffix.lower() != ".mbdp":
                raise ValueError("Project filename must end in .mbdp.")
            if path.exists() and not arguments.get("overwrite", False):
                raise ValueError("Destination exists. Pass overwrite=true to replace it.")
            save_project(str(path), w.document, w.document.source_cad_path)
            return {"path": str(path), "saved": True}
        if command == "solve_assembly":
            if not w.document.joints or w.document.state is None:
                raise ValueError("Load bodies and create joints before solving.")
            identity = w.controller.solve_assembly(notify=False)
            if identity is None:
                raise ValueError("Solver did not accept the request.")
            return self._operation("assembly", identity)
        if command == "move_body":
            body = self._body(arguments["body_id"])
            position = np.asarray(arguments["origin_meters"], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("origin_meters must contain three finite numbers.")
            if body.state is None:
                raise ValueError("Body has no live pose.")
            w.controller.on_drag_start(body.id)
            w.controller.submit_drag_target(body.id, position)
            if body.id not in w.document.constrained_body_ids():
                return {"status": "completed", "origin_meters": body_world_pose(body)[0].tolist()}
            identity = w.controller.scheduler.queue.next_request_id - 1
            w.controller.finish_drag(body.id)
            return self._operation("drag", identity)
        if command == "select_body":
            body = self._body(arguments["body_id"])
            w.on_body_selected(body.id)
            return {"selected_body_id": body.id}
        if command == "set_body_visibility":
            body = self._body(arguments["body_id"])
            if not isinstance(arguments["visible"], bool):
                raise ValueError("visible must be a boolean.")
            w.on_body_visibility_changed(body.id, arguments["visible"])
            return {"body_id": body.id, "visible": body.visible}
        if command == "set_linear_solver":
            name = str(arguments["name"]).strip().lower()
            w.controller.set_linear_solver(name)
            return {"linear_solver": w.controller.linear_solver_name}
        if command == "create_frame_from_face":
            body = self._body(arguments["body_id"])
            face_index = int(arguments["face_index"])
            faces_props = getattr(w, "face_properties_map", {}).get(body.id, [])
            if face_index < 0 or face_index >= len(faces_props):
                raise ValueError(f"Face index {face_index} out of range for body {body.id}.")
            face_props = faces_props[face_index]
            frame_name = arguments.get("name")
            if not frame_name:
                base_name = f"Frame_B{body.id}_F{face_index}"
                frame_name = base_name
                suffix = 1
                while frame_name in w.created_frames:
                    frame_name = f"{base_name}_{suffix}"
                    suffix += 1
            elif frame_name in w.created_frames:
                raise ValueError(f"Frame '{frame_name}' already exists.")
            frame = GeometryUtils.frame_from_face(face_props, name=frame_name, unit_scale=w.unit_scale)
            w.document.add_frame(frame, body.id, "reference_geometry")
            trsf = w._body_ais_local_trsf(body.id)
            w.frame_renderer.render_frame(frame, visible=True, local_trsf=trsf)
            w.body_tree.update_frames(w.created_frames.values())
            return json_safe({
                "name": frame_name,
                "body_id": body.id,
                "coordinates": "reference_geometry",
                "origin_meters": frame.origin,
                "rotation_matrix": frame.rotation_matrix,
            })
        if command == "create_frame":
            frame_name = str(arguments["name"]).strip()
            if not frame_name:
                raise ValueError("Frame name cannot be empty.")
            if frame_name in w.created_frames:
                raise ValueError(f"Frame '{frame_name}' already exists.")
            body_id = int(arguments["body_id"])
            if body_id != -1:
                self._body(body_id)
            origin = np.asarray(arguments["origin_meters"], dtype=float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError("origin_meters must contain three finite numbers.")
            rot_arg = arguments.get("rotation_matrix")
            rotation = np.eye(3, dtype=float) if rot_arg is None else np.asarray(rot_arg, dtype=float)
            if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
                raise ValueError("rotation_matrix must be a finite 3x3 matrix.")
            coordinates = str(arguments.get("coordinates", "world"))
            if body_id == -1:
                coordinates = "world"
            frame = Frame(origin, rotation, frame_name)
            w.document.add_frame(frame, body_id, coordinates)
            trsf = None if body_id == -1 else w._body_ais_local_trsf(body_id)
            w.frame_renderer.render_frame(frame, visible=True, local_trsf=trsf)
            w.body_tree.update_frames(w.created_frames.values())
            return json_safe({
                "name": frame_name,
                "body_id": body_id,
                "coordinates": coordinates,
                "origin_meters": frame.origin,
                "rotation_matrix": frame.rotation_matrix,
            })
        if command == "create_joint":
            name = str(arguments["name"]).strip()
            if not name:
                raise ValueError("Joint name cannot be empty.")
            if name in w.joints:
                raise ValueError(f"Joint '{name}' already exists.")
            jt_str = str(arguments["joint_type"]).strip().upper()
            try:
                joint_type = JointType[jt_str]
            except KeyError as exc:
                raise ValueError(f"Unknown joint_type {jt_str!r}. Valid: {[t.name for t in JointType]}") from exc
            body1_id = int(arguments["body1_id"])
            body2_id = int(arguments["body2_id"])
            frame1_name = str(arguments["frame1_name"])
            frame2_name = str(arguments["frame2_name"])
            opts1 = {opt.name: opt for opt in w._joint_frames_for_body(body1_id)}
            opts2 = {opt.name: opt for opt in w._joint_frames_for_body(body2_id)}
            if frame1_name not in opts1:
                raise ValueError(f"Frame '{frame1_name}' not available for body {body1_id}. Available: {list(opts1)}")
            if frame2_name not in opts2:
                raise ValueError(f"Frame '{frame2_name}' not available for body {body2_id}. Available: {list(opts2)}")
            bodies_by_id = {-1: w.ground_body, **{int(b.id): b for b in w.bodies}}
            joint = make_joint(
                name=name,
                joint_type=joint_type,
                body1_id=body1_id,
                body2_id=body2_id,
                frame1=opts1[frame1_name],
                frame2=opts2[frame2_name],
                body1=bodies_by_id.get(body1_id),
                body2=bodies_by_id.get(body2_id),
                pose1=w._body_pose_tuple(body1_id),
                pose2=w._body_pose_tuple(body2_id),
                axis1=str(arguments.get("axis1", "+Z")),
                axis2=str(arguments.get("axis2", "+Z")),
                flip1=bool(arguments.get("flip1", False)),
                flip2=bool(arguments.get("flip2", False)),
            )
            w.document.add_joint(joint)
            w.controller.on_topology_changed()
            w.body_tree.update_joints_list(w.joints.values())
            w.joint_renderer.render_joint(joint, bodies=w.bodies, ground_body=w.ground_body)
            return json_safe({
                "name": joint.name,
                "type": joint.joint_type.name,
                "body1_id": joint.body1_id,
                "body2_id": joint.body2_id,
            })
        if command == "delete_joint":
            name = str(arguments["name"])
            if name not in w.joints:
                raise ValueError(f"Joint '{name}' does not exist.")
            w.on_joint_deleted(name)
            return {"deleted": name}
        if command == "create_spring_damper":
            name = str(arguments["name"]).strip()
            if not name:
                raise ValueError("Force element name cannot be empty.")
            if name in w.document.force_elements:
                raise ValueError(f"Force element '{name}' already exists.")
            body1_id = int(arguments["body1_id"])
            body2_id = int(arguments["body2_id"])
            self._validate_endpoint_body(body1_id)
            self._validate_endpoint_body(body2_id)
            frame1_name = str(arguments["frame1_name"])
            frame2_name = str(arguments["frame2_name"])
            world1 = self._resolve_frame_for_body(body1_id, frame1_name)
            world2 = self._resolve_frame_for_body(body2_id, frame2_name)
            fl = arguments.get("free_length")
            el = SpringDamper(
                name=name,
                body1_id=body1_id,
                body2_id=body2_id,
                frame1=world1,
                frame2=world2,
                stiffness=float(arguments["stiffness"]),
                damping=float(arguments["damping"]),
                free_length=None if fl is None else float(fl),
                preload=float(arguments.get("preload", 0.0)),
            )
            capture_element_markers(el, self._endpoint_pose(body1_id), self._endpoint_pose(body2_id))
            el.marker1_source = frame1_name
            el.marker2_source = frame2_name
            w.document.add_force_element(el)
            if hasattr(w, "force_element_renderer") and w.force_element_renderer is not None:
                w.force_element_renderer.render_element(el, bodies=w.document.bodies, ground_body=getattr(w, "ground_body", None))
            return json_safe(self._serialize_force_element(el))
        if command == "create_torsional_spring":
            name = str(arguments["name"]).strip()
            if not name:
                raise ValueError("Force element name cannot be empty.")
            if name in w.document.force_elements:
                raise ValueError(f"Force element '{name}' already exists.")
            body1_id = int(arguments["body1_id"])
            body2_id = int(arguments["body2_id"])
            self._validate_endpoint_body(body1_id)
            self._validate_endpoint_body(body2_id)
            frame_name = str(arguments["frame_name"])
            world_f = self._resolve_single_element_frame(body1_id, body2_id, frame_name)
            el = TorsionalSpringDamper(
                name=name,
                body1_id=body1_id,
                body2_id=body2_id,
                frame=world_f,
                axis=str(arguments.get("axis", "+Z")),
                stiffness=float(arguments["stiffness"]),
                damping=float(arguments["damping"]),
                free_angle=float(arguments.get("free_angle", 0.0)),
                preload=float(arguments.get("preload", 0.0)),
            )
            capture_element_markers(el, self._endpoint_pose(body1_id), self._endpoint_pose(body2_id))
            el.marker1_source = frame_name
            el.marker2_source = frame_name
            w.document.add_force_element(el)
            if hasattr(w, "force_element_renderer") and w.force_element_renderer is not None:
                w.force_element_renderer.render_element(el, bodies=w.document.bodies, ground_body=getattr(w, "ground_body", None))
            return json_safe(self._serialize_force_element(el))
        if command == "create_bushing":
            name = str(arguments["name"]).strip()
            if not name:
                raise ValueError("Force element name cannot be empty.")
            if name in w.document.force_elements:
                raise ValueError(f"Force element '{name}' already exists.")
            body1_id = int(arguments["body1_id"])
            body2_id = int(arguments["body2_id"])
            self._validate_endpoint_body(body1_id)
            self._validate_endpoint_body(body2_id)
            frame_name = str(arguments["frame_name"])
            world_f = self._resolve_single_element_frame(body1_id, body2_id, frame_name)
            el = Bushing(
                name=name,
                body1_id=body1_id,
                body2_id=body2_id,
                frame=world_f,
                translational_stiffness=arguments["translational_stiffness"],
                translational_damping=arguments["translational_damping"],
                rotational_stiffness=arguments["rotational_stiffness"],
                rotational_damping=arguments["rotational_damping"],
                preload_force=arguments.get("preload_force"),
                preload_torque=arguments.get("preload_torque"),
            )
            capture_element_markers(el, self._endpoint_pose(body1_id), self._endpoint_pose(body2_id))
            el.marker1_source = frame_name
            el.marker2_source = frame_name
            w.document.add_force_element(el)
            if hasattr(w, "force_element_renderer") and w.force_element_renderer is not None:
                w.force_element_renderer.render_element(el, bodies=w.document.bodies, ground_body=getattr(w, "ground_body", None))
            return json_safe(self._serialize_force_element(el))
        if command == "delete_force_element":
            name = str(arguments["name"])
            if name not in w.document.force_elements:
                raise ValueError(f"Force element '{name}' does not exist.")
            w.document.delete_force_element(name)
            if hasattr(w, "force_element_renderer") and w.force_element_renderer is not None:
                w.force_element_renderer.remove_element(name)
            return {"deleted": name}
        if command == "set_camera":
            views = {name: getattr(w, f"set_view_{name}") for name in (
                "top", "bottom", "front", "back", "left", "right", "isometric",
            )}
            preset = arguments["preset"]
            if preset not in views:
                raise ValueError(f"Unknown camera preset {preset!r}.")
            views[preset]()
            if arguments.get("fit_all", True):
                w.display.FitAll()
            return {"preset": preset}
        raise ValueError(f"Unknown control command {command!r}.")
