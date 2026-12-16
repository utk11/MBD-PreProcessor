"""MCP stdio adapter. Does not launch the GUI or write logs to stdout."""

import argparse
from pathlib import Path

from PySide6.QtCore import QCoreApplication
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import ToolAnnotations

from control_client import call_application, wait_for_events as poll_for_events


def build_server(socket_name="mbd-preprocessor"):
    server = FastMCP("MBD PreProcessor")
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    edit = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    replace = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)

    def call(command, **arguments):
        return call_application(command, arguments, socket_name)

    @server.tool(annotations=read)
    def get_state() -> dict:
        """Inspect live body poses in meters, joints, frames (with created_by provenance), loads, latest_event_seq, and solver/import activity. Call this first to orient yourself in the assembly and obtain latest_event_seq for wait_for_events."""
        return call("get_state")

    @server.tool(annotations=read)
    def get_operation(operation_id: str) -> dict:
        """Poll an async load, solve, move, or request_pick operation by ID. 'completed' does not imply converged; inspect result fields."""
        return call("get_operation", operation_id=operation_id)

    @server.tool(annotations=replace)
    def load_step(path: str) -> dict:
        """Replace the current document with a local STEP file. Returns an operation ID to poll with get_operation."""
        return call("load_step", path=path)

    @server.tool(annotations=replace)
    def load_project(path: str) -> dict:
        """Restore a local .mbdp project. Current document survives failure. Poll the returned operation ID with get_operation."""
        return call("load_project", path=path)

    @server.tool(annotations=replace)
    def save_project(path: str, overwrite: bool = False) -> dict:
        """Save the current assembly (including frame/joint provenance) to a local .mbdp file; replacing an existing file needs overwrite=true."""
        return call("save_project", path=path, overwrite=overwrite)

    @server.tool(annotations=edit)
    def solve_assembly() -> dict:
        """Run the kinematic assembly solver to satisfy all joints. Poll the returned operation ID; no GUI dialog is opened."""
        return call("solve_assembly")

    @server.tool(annotations=edit)
    def move_body(body_id: int, origin_meters: list[float]) -> dict:
        """Move a body toward an absolute world position through the normal drag solver. Connected joints constrain reachable motion."""
        return call("move_body", body_id=body_id, origin_meters=origin_meters)

    @server.tool(annotations=edit)
    def select_body(body_id: int) -> dict:
        """Select and highlight an entire body in the GUI body tree and viewport."""
        return call("select_body", body_id=body_id)

    @server.tool(annotations=edit)
    def set_body_visibility(body_id: int, visible: bool) -> dict:
        """Show or hide a body in the viewport (useful to uncover occluded internal faces)."""
        return call("set_body_visibility", body_id=body_id, visible=visible)

    @server.tool(annotations=edit)
    def dynamics_start(gravity: list[float] | None = None, dt: float = 1e-3, rate: float = 1.0,
                       frame_ms: int = 16, duration_s: float | None = None,
                       linear_solver: str = "sparse", damping: float = 0.0) -> dict:
        """Start real-time forward dynamics from the current poses (bodies start at rest). Use rate to scale playback speed."""
        return call("dynamics_start", gravity=gravity or [0.0, 0.0, -9.81], dt=dt, rate=rate,
                    frame_ms=frame_ms, duration_s=duration_s, linear_solver=linear_solver, damping=damping)

    @server.tool(annotations=read)
    def dynamics_status(include_history: bool = False, max_points: int = 400) -> dict:
        """Inspect simulation time, energy drift, constraint drift, and per-frame timing of the running dynamics."""
        return call("dynamics_status", include_history=include_history, max_points=max_points)

    @server.tool(annotations=edit)
    def dynamics_stop() -> dict:
        """Pause forward dynamics; bodies remain at their current simulated poses."""
        return call("dynamics_stop")

    @server.tool(annotations=edit)
    def dynamics_reset() -> dict:
        """Stop dynamics and restore bodies to the poses from the last dynamics_start."""
        return call("dynamics_reset")

    @server.tool(annotations=read)
    def get_body_features(body_id: int) -> dict:
        """Inspect extracted CAD faces (cylinders, planes, cones, spheres, radii, axes, centers in meters) for a single body."""
        return call("get_body_features", body_id=body_id)

    @server.tool(annotations=read)
    def get_solve_log(kind: str | None = None, include_entries: bool = True) -> dict:
        """Read timing and numerical telemetry for recent solves (including live mouse drags)."""
        args = {"include_entries": include_entries}
        if kind is not None:
            args["kind"] = kind
        return call("get_solve_log", **args)

    @server.tool(annotations=edit)
    def clear_solve_log() -> dict:
        """Clear accumulated solve/drag telemetry before starting a new benchmark or measurement session."""
        return call("clear_solve_log")

    @server.tool(annotations=edit)
    def set_linear_solver(name: str) -> dict:
        """Select the assembly linear solver backend: 'dense' or 'sparse'."""
        return call("set_linear_solver", name=name)

    @server.tool(annotations=edit)
    def create_frame_from_face(body_id: int, face_index: int, name: str | None = None) -> dict:
        """Create and render a body-attached frame from a known CAD face index (e.g. from get_body_features)."""
        args = {"body_id": body_id, "face_index": face_index}
        if name is not None:
            args["name"] = name
        return call("create_frame_from_face", **args)

    @server.tool(annotations=edit)
    def create_frame(
        name: str,
        body_id: int,
        origin_meters: list[float],
        rotation_matrix: list[list[float]] | None = None,
        coordinates: str = "world",
    ) -> dict:
        """Create and render a coordinate frame at explicit coordinates attached to ground (body_id=-1) or a rigid body."""
        args = {
            "name": name,
            "body_id": body_id,
            "origin_meters": origin_meters,
            "coordinates": coordinates,
        }
        if rotation_matrix is not None:
            args["rotation_matrix"] = rotation_matrix
        return call("create_frame", **args)

    @server.tool(annotations=edit)
    def create_joint(
        name: str,
        joint_type: str,
        body1_id: int,
        body2_id: int,
        frame1_name: str,
        frame2_name: str,
        axis1: str = "+Z",
        axis2: str = "+Z",
        flip1: bool = False,
        flip2: bool = False,
        align: str = "auto",
        length: float | None = None,
        offset: str = "coincident",
    ) -> dict:
        """Directly create a kinematic joint (FIXED, REVOLUTE, PRISMATIC, CYLINDRICAL, SPHERICAL, PLANAR, DISTANCE) between two bodies. align='auto' resolves opposing Z signs, X twists, and collinear axial offsets on marker2 without mutating user frames (use align='none' to disable). For DISTANCE, length is in meters (default: measured distance between the two frames). For FIXED, offset='capture' locks the current relative pose instead of pulling frames coincident. Returns created joint metadata including any marker adjustments. Prefer propose_joint when user confirmation is helpful."""
        args = {
            "name": name,
            "joint_type": joint_type,
            "body1_id": body1_id,
            "body2_id": body2_id,
            "frame1_name": frame1_name,
            "frame2_name": frame2_name,
            "axis1": axis1,
            "axis2": axis2,
            "flip1": flip1,
            "flip2": flip2,
            "align": align,
            "offset": offset,
        }
        if length is not None:
            args["length"] = length
        return call("create_joint", **args)

    @server.tool(annotations=edit)
    def delete_joint(name: str) -> dict:
        """Delete an existing kinematic joint by name."""
        return call("delete_joint", name=name)

    @server.tool(annotations=edit)
    def create_spring_damper(
        name: str,
        body1_id: int,
        body2_id: int,
        frame1_name: str,
        frame2_name: str,
        stiffness: float,
        damping: float,
        free_length: float | None = None,
        preload: float = 0.0,
    ) -> dict:
        """Create a point-to-point translational spring-damper (TSDA) between two frames on two bodies."""
        args = {
            "name": name,
            "body1_id": body1_id,
            "body2_id": body2_id,
            "frame1_name": frame1_name,
            "frame2_name": frame2_name,
            "stiffness": stiffness,
            "damping": damping,
            "preload": preload,
        }
        if free_length is not None:
            args["free_length"] = free_length
        return call("create_spring_damper", **args)

    @server.tool(annotations=edit)
    def create_torsional_spring(
        name: str,
        body1_id: int,
        body2_id: int,
        frame_name: str,
        axis: str = "+Z",
        stiffness: float = 0.0,
        damping: float = 0.0,
        free_angle: float = 0.0,
        preload: float = 0.0,
    ) -> dict:
        """Create a torsional spring-damper (RSDA) about a frame axis between two bodies."""
        return call(
            "create_torsional_spring",
            name=name,
            body1_id=body1_id,
            body2_id=body2_id,
            frame_name=frame_name,
            axis=axis,
            stiffness=stiffness,
            damping=damping,
            free_angle=free_angle,
            preload=preload,
        )

    @server.tool(annotations=edit)
    def create_bushing(
        name: str,
        body1_id: int,
        body2_id: int,
        frame_name: str,
        translational_stiffness: list[float],
        translational_damping: list[float],
        rotational_stiffness: list[float],
        rotational_damping: list[float],
        preload_force: list[float] | None = None,
        preload_torque: list[float] | None = None,
    ) -> dict:
        """Create a 6-DOF translational and rotational bushing between two bodies at a frame."""
        args = {
            "name": name,
            "body1_id": body1_id,
            "body2_id": body2_id,
            "frame_name": frame_name,
            "translational_stiffness": translational_stiffness,
            "translational_damping": translational_damping,
            "rotational_stiffness": rotational_stiffness,
            "rotational_damping": rotational_damping,
        }
        if preload_force is not None:
            args["preload_force"] = preload_force
        if preload_torque is not None:
            args["preload_torque"] = preload_torque
        return call("create_bushing", **args)

    @server.tool(annotations=edit)
    def delete_force_element(name: str) -> dict:
        """Delete a compliant force element (spring-damper, torsional spring, or bushing) by name."""
        return call("delete_force_element", name=name)

    @server.tool(annotations=edit)
    def set_camera(preset: str, fit_all: bool = True) -> dict:
        """Snap the viewport camera to top, bottom, front, back, left, right, or isometric view; optionally fit the assembly."""
        return call("set_camera", preset=preset, fit_all=fit_all)

    @server.tool(annotations=read)
    def capture_view() -> Image:
        """Return a PNG screenshot of the live CAD viewport to visually verify geometry, highlights, or proposals."""
        result = call("capture_view")
        path = Path(result["path"])
        try:
            return Image(data=path.read_bytes(), format="png")
        finally:
            path.unlink(missing_ok=True)

    @server.tool(annotations=read)
    def get_user_selection() -> dict:
        """Call this when the user says 'this', 'here', 'these faces', 'what I selected', etc. Returns the ordered list of faces/edges/vertices the user clicked in the viewport along with their geometry descriptors in meters."""
        return call("get_user_selection")

    @server.tool(annotations=edit)
    def clear_user_selection() -> dict:
        """Clear the user's current face/edge/vertex selection set and its viewport highlights."""
        return call("clear_user_selection")

    @server.tool(annotations=edit)
    def create_frame_from_selection(item: int = -1, name: str | None = None) -> dict:
        """Create a body-attached frame from one of the user's currently picked features (default item=-1 is the most recent pick)."""
        args = {"item": item}
        if name is not None:
            args["name"] = name
        return call("create_frame_from_selection", **args)

    @server.tool(annotations=edit)
    def highlight(items: list[dict], color: str = "orange", label: str | None = None) -> dict:
        """Visually point at faces, edges, vertices, or bodies ({kind, body_id, index}) in the 3D viewport with an optional 3D text label, without altering the user's selection. Call this when asking 'do you mean this face?' or explaining a candidate joint."""
        args = {"items": items, "color": color}
        if label is not None:
            args["label"] = label
        return call("highlight", **args)

    @server.tool(annotations=edit)
    def clear_highlights() -> dict:
        """Remove all agent-owned 3D highlights and text labels from the viewport."""
        return call("clear_highlights")

    @server.tool(annotations=edit)
    def request_pick(prompt: str, kind: str = "face", count: int = 1) -> dict:
        """Ask the user to click one or more faces/edges/vertices in the viewport via a non-modal banner. Returns immediately with an operation_id; poll get_operation until status is 'completed' or 'cancelled'."""
        return call("request_pick", prompt=prompt, kind=kind, count=count)

    @server.tool(annotations=edit)
    def propose_joint(
        name: str,
        joint_type: str,
        body1_id: int,
        body2_id: int,
        frame1: str | dict,
        frame2: str | dict,
        rationale: str = "",
        axis1: str = "+Z",
        axis2: str = "+Z",
        flip1: bool = False,
        flip2: bool = False,
        align: str = "auto",
        length: float | None = None,
        offset: str = "coincident",
    ) -> dict:
        """Propose a joint (FIXED, REVOLUTE, PRISMATIC, CYLINDRICAL, SPHERICAL, PLANAR, DISTANCE) with a resolved ghost preview and Accept/Reject UI in the Proposals panel instead of modifying the model directly. frame1/frame2 can be existing frame names or {kind, body_id, index} feature specs. Supports align ('auto'|'none'), length (meters, for DISTANCE), and offset ('coincident'|'capture', for FIXED); returns the proposal including any marker adjustments."""
        args = {
            "name": name,
            "joint_type": joint_type,
            "body1_id": body1_id,
            "body2_id": body2_id,
            "frame1": frame1,
            "frame2": frame2,
            "rationale": rationale,
            "axis1": axis1,
            "axis2": axis2,
            "flip1": flip1,
            "flip2": flip2,
            "align": align,
            "offset": offset,
        }
        if length is not None:
            args["length"] = length
        return call("propose_joint", **args)

    @server.tool(annotations=read)
    def list_proposals() -> dict:
        """List all joint proposals (pending, accepted, rejected, withdrawn) and any resulting joint names. Call this to check whether the user accepted or rejected your proposals."""
        return call("list_proposals")

    @server.tool(annotations=edit)
    def withdraw_proposal(proposal_id: str) -> dict:
        """Withdraw a pending joint proposal and remove its ghost preview from the viewport."""
        return call("withdraw_proposal", proposal_id=proposal_id)

    @server.tool(annotations=read)
    def suggest_joints(min_confidence: float = 0.3, body_ids: list[int] | None = None) -> dict:
        """Automatically detect candidate joints (coaxial cylinders -> REVOLUTE/CYLINDRICAL, concentric spheres -> SPHERICAL, coplanar opposing planes -> PLANAR) from mating CAD geometry without modifying the model. Call this on a newly loaded assembly to find candidate joints."""
        args = {"min_confidence": min_confidence}
        if body_ids is not None:
            args["body_ids"] = body_ids
        return call("suggest_joints", **args)

    @server.tool(annotations=edit)
    def propose_suggestions(ids: list[str]) -> dict:
        """Turn chosen suggestion IDs from the most recent suggest_joints call into GUI joint proposals with ghost previews for the user to Accept or Reject."""
        return call("propose_suggestions", ids=ids)

    @server.tool(annotations=read)
    def get_events(since: int = 0, kinds: list[str] | None = None, limit: int = 200) -> dict:
        """Return buffered user/agent/system activity events with seq > since immediately without blocking the GUI. Workflow: read latest_event_seq from get_state, then loop wait_for_events(since=latest_event_seq) (or poll get_events) to react to user activity."""
        args = {"since": since, "limit": limit}
        if kinds is not None:
            args["kinds"] = kinds
        return call("get_events", **args)

    @server.tool(annotations=read)
    def wait_for_events(
        since: int,
        kinds: list[str] | None = None,
        timeout_s: float = 60.0,
        settle_s: float = 1.5,
        include_agent: bool = False,
    ) -> dict:
        """Block in the MCP process (polling get_events every ~0.25s; never blocks the GUI) until at least one matching event arrives and settles for settle_s, or timeout_s elapses. pick_completed, pick_cancelled, and proposal_* return immediately without settling. Workflow: read latest_event_seq from get_state, then loop wait_for_events(since=latest_event_seq) updating since=result['latest_seq']."""
        def _fetch(since=0, kinds=None, limit=200):
            args = {"since": since, "limit": limit}
            if kinds is not None:
                args["kinds"] = kinds
            return call("get_events", **args)

        return poll_for_events(
            _fetch,
            since=since,
            kinds=kinds,
            timeout_s=timeout_s,
            settle_s=settle_s,
            poll_interval_s=0.25,
            include_agent=include_agent,
        )

    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-socket", default="mbd-preprocessor")
    options = parser.parse_args()
    app = QCoreApplication.instance() or QCoreApplication([])
    server = build_server(options.control_socket)
    server.run(transport="stdio")
    return app


if __name__ == "__main__":
    main()
