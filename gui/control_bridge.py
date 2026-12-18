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
from core.feature_descriptors import describe_face
from core.geometry_utils import GeometryUtils
from core.joint_factory import make_joint
from core.joint_suggester import suggest_joints as run_joint_suggester
from core.project_store import read_project, resolve_step_file, save_project
from core.transforms import body_world_pose
from gui.dynamics_player import DynamicsPlayer
from gui import force_element_actions as fe_actions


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
        player = getattr(window, "dynamics_player", None)
        if player is None:
            player = DynamicsPlayer(window)
            window.dynamics_player = player
        self.dynamics = player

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

    def _capture_window(self) -> str:
        """Grab the whole main window, painting each OpenGL viewport's own dump over its area.

        QWidget.grab() cannot read native OpenGL surfaces, so every visible qtViewer3d is
        dumped through OpenCASCADE and composited at its window position.
        """
        from OCC.Display.qtDisplay import qtViewer3d
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QImage, QPainter

        w = self.window
        pixmap = w.grab()
        painter = QPainter(pixmap)
        try:
            for viewer in w.findChildren(qtViewer3d):
                if not viewer.isVisible() or viewer.width() <= 0 or viewer.height() <= 0:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".png", prefix="mbd-vp-", delete=False) as tmp:
                    vp_path = tmp.name
                try:
                    if viewer._display.View.Dump(vp_path):
                        image = QImage(vp_path)
                        if not image.isNull():
                            top_left = viewer.mapTo(w, QPoint(0, 0))
                            target = image.scaled(viewer.width(), viewer.height())
                            painter.drawImage(top_left, target)
                finally:
                    Path(vp_path).unlink(missing_ok=True)
        finally:
            painter.end()
        with tempfile.NamedTemporaryFile(suffix=".png", prefix="mbd-window-", delete=False) as output:
            path = output.name
        if not pixmap.save(path, "PNG"):
            Path(path).unlink(missing_ok=True)
            raise RuntimeError("Window capture failed.")
        return path

    def _body(self, body_id):
        body = self.window.document.body_by_id(int(body_id))
        if body is None:
            raise ValueError(f"Body {body_id} does not exist.")
        return body

    @staticmethod
    def _serialize_force_element(el) -> dict:
        return fe_actions.serialize_force_element(el)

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
            event_log = getattr(w, "event_log", None)
            return json_safe({
                "generation": w.document.generation, "unit_scale": w.document.unit_scale,
                "source_cad_path": w.document.source_cad_path,
                "loading": bool(w._load_workers), "solver_active": None if queue.active is None else queue.active.kind,
                "solver_pending": None if queue.pending is None else queue.pending.kind,
                "latest_event_seq": 0 if event_log is None else event_log.latest_seq,
                "bodies": [{
                    "id": b.id, "name": b.name, "visible": b.visible,
                    "origin_meters": body_world_pose(b)[0], "rotation_matrix": body_world_pose(b)[1],
                } for b in w.document.bodies],
                "joints": [{
                    "name": j.name, "type": j.joint_type.name,
                    "body1_id": j.body1_id, "body2_id": j.body2_id, "axis": j.axis,
                    "motorized": j.is_motorized,
                    "created_by": str(getattr(j, "created_by", "user") or "user"),
                    **({"length": float(j.length)} if getattr(j, "length", None) is not None else {}),
                } for j in w.document.joints.values()],
                "frames": [{"name": name, "parent_body_id": w.document.frame_to_body.get(name),
                    "coordinates": w.document.frame_coordinates.get(name, "world"),
                    "origin": f.origin, "rotation_matrix": f.rotation_matrix,
                    "created_by": str(getattr(f, "created_by", "user") or "user")}
                    for name, f in w.document.frames.items()],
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
            features = [describe_face(fp) for fp in faces_props]
            return json_safe({
                "body_id": body.id,
                "name": body.name,
                "origin_meters": body_world_pose(body)[0],
                "faces": features,
            })
        if command == "get_user_selection":
            return json_safe(w.get_user_selection_payload())
        if command == "get_events":
            event_log = getattr(w, "event_log", None)
            if event_log is None:
                return {"events": [], "latest_seq": 0}
            since = int(arguments.get("since", 0))
            kinds = arguments.get("kinds")
            if kinds is not None:
                kinds = [str(k) for k in kinds]
            limit = int(arguments.get("limit", 200))
            events, latest_seq = event_log.since(since, kinds=kinds, limit=limit)
            return json_safe({"events": events, "latest_seq": latest_seq})
        if command == "list_proposals":
            return json_safe({"proposals": [dict(p) for p in getattr(w, "proposals", {}).values()]})
        if command == "suggest_joints":
            min_conf = float(arguments.get("min_confidence", 0.3))
            body_ids = arguments.get("body_ids")
            if body_ids is not None:
                body_ids = [int(bid) for bid in body_ids]
            bodies_data = w.build_suggester_bodies_data()
            suggestions = run_joint_suggester(bodies_data, min_confidence=min_conf, body_ids=body_ids)
            w._last_joint_suggestions = {s["id"]: s for s in suggestions}
            return json_safe({"suggestions": suggestions, "count": len(suggestions)})
        if command == "capture_view":
            with tempfile.NamedTemporaryFile(suffix=".png", prefix="mbd-view-", delete=False) as output:
                path = output.name
            if not w.display.View.Dump(path):
                Path(path).unlink(missing_ok=True)
                raise RuntimeError("Viewer capture failed.")
            return {"path": path}
        if command == "capture_window":
            return {"path": self._capture_window()}
        if command == "set_window_state":
            state = str(arguments.get("state", "maximized")).lower()
            if state == "maximized":
                w.showMaximized()
            elif state == "normal":
                w.showNormal()
            elif state == "fullscreen":
                w.showFullScreen()
            else:
                raise ValueError("state must be 'maximized', 'normal' or 'fullscreen'.")
            return {"state": state}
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
            w._last_drag_source = "agent"
            w.controller.on_drag_start(body.id)
            w.controller.submit_drag_target(body.id, position)
            if body.id not in w.document.constrained_body_ids():
                origin_out = body_world_pose(body)[0].tolist()
                emit = getattr(w, "_emit_event", None)
                if callable(emit):
                    emit(
                        "drag_finished",
                        {"body_id": int(body.id), "origin_meters": origin_out, "converged": True},
                        source="agent",
                    )
                return {"status": "completed", "origin_meters": origin_out}
            identity = w.controller.scheduler.queue.next_request_id - 1
            w.controller.finish_drag(body.id)
            return self._operation("drag", identity)
        if command == "select_body":
            body = self._body(arguments["body_id"])
            try:
                w.on_body_selected(body.id, source="agent")
            except TypeError:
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
            frame = w.create_frame_from_feature(
                "face", body.id, face_index, name=arguments.get("name"), created_by="agent"
            )
            return json_safe({
                "name": frame.name,
                "body_id": body.id,
                "coordinates": "reference_geometry",
                "origin_meters": frame.origin,
                "rotation_matrix": frame.rotation_matrix,
                "created_by": frame.created_by,
            })
        if command == "clear_user_selection":
            try:
                cleared = w.clear_user_selection(emit_event=False)
            except TypeError:
                cleared = w.clear_user_selection()
            return {"cleared": cleared}
        if command == "create_frame_from_selection":
            sel = getattr(w, "user_selection", [])
            if not sel:
                raise ValueError("User selection is empty. Ask the user to pick a face, edge, or vertex first.")
            idx = int(arguments.get("item", -1))
            try:
                chosen = sel[idx]
            except IndexError as exc:
                raise ValueError(f"Selection index {idx} out of range (have {len(sel)} items).") from exc
            frame = w.create_frame_from_feature(
                chosen["kind"],
                int(chosen["body_id"]),
                int(chosen["index"]),
                name=arguments.get("name"),
                created_by="agent",
            )
            return json_safe({
                "name": frame.name,
                "body_id": int(chosen["body_id"]),
                "kind": chosen["kind"],
                "index": int(chosen["index"]),
                "coordinates": "reference_geometry",
                "origin_meters": frame.origin,
                "rotation_matrix": frame.rotation_matrix,
                "created_by": frame.created_by,
            })
        if command == "highlight":
            items = arguments.get("items")
            if not isinstance(items, list):
                raise ValueError("items must be a list of {kind, body_id, index} objects.")
            color = str(arguments.get("color", "orange"))
            label = arguments.get("label")
            count = w.highlight_features(items, color=color, label=label)
            return {"highlighted": count, "color": color, "label": label}
        if command == "clear_highlights":
            return {"cleared": w.clear_agent_highlights()}
        if command == "request_pick":
            prompt = str(arguments.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("prompt cannot be empty.")
            kind = str(arguments.get("kind", "face")).strip().lower()
            count = int(arguments.get("count", 1))
            op_info = self._operation("pick", uuid.uuid4().hex)
            op_ref = self.operations[op_info["operation_id"]]
            op_ref["prompt"] = prompt
            op_ref["pick_kind"] = kind
            op_ref["count"] = count
            try:
                w.start_pick_request(op_ref, prompt=prompt, kind=kind, count=count)
            except Exception:
                del self.operations[op_info["operation_id"]]
                raise
            return json_safe(dict(op_ref))
        if command == "propose_joint":
            length_arg = arguments.get("length")
            proposal = w.add_proposal(
                name=str(arguments["name"]),
                joint_type=str(arguments["joint_type"]),
                body1_id=int(arguments["body1_id"]),
                body2_id=int(arguments["body2_id"]),
                frame1=arguments["frame1"],
                frame2=arguments["frame2"],
                rationale=str(arguments.get("rationale", "")),
                axis1=str(arguments.get("axis1", "+Z")),
                axis2=str(arguments.get("axis2", "+Z")),
                flip1=bool(arguments.get("flip1", False)),
                flip2=bool(arguments.get("flip2", False)),
                align=str(arguments.get("align", "auto")),
                length=None if length_arg is None else float(length_arg),
                offset=str(arguments.get("offset", "coincident")),
            )
            return json_safe(proposal)
        if command == "withdraw_proposal":
            return json_safe(w.withdraw_proposal(str(arguments["proposal_id"])))
        if command == "propose_suggestions":
            ids = arguments.get("ids")
            if not isinstance(ids, list) or not ids:
                raise ValueError("ids must be a non-empty list of suggestion IDs from suggest_joints.")
            cache = getattr(w, "_last_joint_suggestions", {})
            created = []
            existing_names = set(w.joints.keys()) | {
                p["name"] for p in getattr(w, "proposals", {}).values() if p.get("status") == "pending"
            }
            for sid in ids:
                sugg = cache.get(str(sid))
                if sugg is None:
                    raise ValueError(f"Unknown suggestion id {sid!r}. Call suggest_joints first.")
                jt_short = sugg["joint_type"][:3].capitalize()
                base = f"Suggested_{jt_short}_B{sugg['body1_id']}_B{sugg['body2_id']}"
                name = base
                suffix = 1
                while name in existing_names:
                    name = f"{base}_{suffix}"
                    suffix += 1
                existing_names.add(name)
                prop = w.add_proposal(
                    name=name,
                    joint_type=sugg["joint_type"],
                    body1_id=int(sugg["body1_id"]),
                    body2_id=int(sugg["body2_id"]),
                    frame1=sugg["feature1"],
                    frame2=sugg["feature2"],
                    rationale=sugg.get("reason", ""),
                )
                created.append(prop)
            return json_safe({"proposals": created})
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
            frame = Frame(origin, rotation, frame_name, created_by="agent")
            w.document.add_frame(frame, body_id, coordinates)
            trsf = None if body_id == -1 else w._body_ais_local_trsf(body_id)
            w.frame_renderer.render_frame(frame, visible=True, local_trsf=trsf)
            w.body_tree.update_frames(w.created_frames.values())
            emit = getattr(w, "_emit_event", None)
            if callable(emit):
                emit(
                    "frame_created",
                    {"name": frame_name, "bodies": [body_id], "created_by": frame.created_by},
                    source="agent",
                )
            return json_safe({
                "name": frame_name,
                "body_id": body_id,
                "coordinates": coordinates,
                "origin_meters": frame.origin,
                "rotation_matrix": frame.rotation_matrix,
                "created_by": frame.created_by,
            })
        if command == "create_joint":
            length_arg = arguments.get("length")
            joint = w.create_joint_from_spec(
                name=str(arguments["name"]),
                joint_type_str=str(arguments["joint_type"]),
                body1_id=int(arguments["body1_id"]),
                body2_id=int(arguments["body2_id"]),
                frame1_name=str(arguments["frame1_name"]),
                frame2_name=str(arguments["frame2_name"]),
                axis1=str(arguments.get("axis1", "+Z")),
                axis2=str(arguments.get("axis2", "+Z")),
                flip1=bool(arguments.get("flip1", False)),
                flip2=bool(arguments.get("flip2", False)),
                align=str(arguments.get("align", "auto")),
                length=None if length_arg is None else float(length_arg),
                offset=str(arguments.get("offset", "coincident")),
                created_by="agent",
            )
            out = {
                "name": joint.name,
                "type": joint.joint_type.name,
                "body1_id": joint.body1_id,
                "body2_id": joint.body2_id,
                "created_by": joint.created_by,
                "adjustments": list(joint.adjustments),
            }
            if joint.length is not None:
                out["length"] = float(joint.length)
            return json_safe(out)
        if command == "delete_joint":
            name = str(arguments["name"])
            if name not in w.joints:
                raise ValueError(f"Joint '{name}' does not exist.")
            try:
                w.on_joint_deleted(name, source="agent")
            except TypeError:
                w.on_joint_deleted(name)
            return {"deleted": name}
        if command == "create_spring_damper":
            fl = arguments.get("free_length")
            el = fe_actions.create_spring_damper(
                w,
                name=str(arguments["name"]),
                body1_id=int(arguments["body1_id"]),
                body2_id=int(arguments["body2_id"]),
                frame1_name=str(arguments["frame1_name"]),
                frame2_name=str(arguments["frame2_name"]),
                stiffness=float(arguments["stiffness"]),
                damping=float(arguments["damping"]),
                free_length=None if fl is None else float(fl),
                preload=float(arguments.get("preload", 0.0)),
            )
            return json_safe(fe_actions.serialize_force_element(el))
        if command == "create_torsional_spring":
            el = fe_actions.create_torsional_spring(
                w,
                name=str(arguments["name"]),
                body1_id=int(arguments["body1_id"]),
                body2_id=int(arguments["body2_id"]),
                frame_name=str(arguments["frame_name"]),
                axis=str(arguments.get("axis", "+Z")),
                stiffness=float(arguments["stiffness"]),
                damping=float(arguments["damping"]),
                free_angle=float(arguments.get("free_angle", 0.0)),
                preload=float(arguments.get("preload", 0.0)),
            )
            return json_safe(fe_actions.serialize_force_element(el))
        if command == "create_bushing":
            el = fe_actions.create_bushing(
                w,
                name=str(arguments["name"]),
                body1_id=int(arguments["body1_id"]),
                body2_id=int(arguments["body2_id"]),
                frame_name=str(arguments["frame_name"]),
                translational_stiffness=arguments["translational_stiffness"],
                translational_damping=arguments["translational_damping"],
                rotational_stiffness=arguments["rotational_stiffness"],
                rotational_damping=arguments["rotational_damping"],
                preload_force=arguments.get("preload_force"),
                preload_torque=arguments.get("preload_torque"),
            )
            return json_safe(fe_actions.serialize_force_element(el))
        if command == "delete_force_element":
            deleted = fe_actions.delete_force_element(w, str(arguments["name"]))
            return {"deleted": deleted}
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
