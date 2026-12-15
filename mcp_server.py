"""MCP stdio adapter. Does not launch the GUI or write logs to stdout."""

import argparse
from pathlib import Path

from PySide6.QtCore import QCoreApplication
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import ToolAnnotations

from control_client import call_application


def build_server(socket_name="mbd-preprocessor"):
    server = FastMCP("MBD PreProcessor")
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    edit = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    replace = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)

    def call(command, **arguments):
        return call_application(command, arguments, socket_name)

    @server.tool(annotations=read)
    def get_state() -> dict:
        """Inspect live body poses in meters, joints, frames, loads and solver/import activity."""
        return call("get_state")

    @server.tool(annotations=read)
    def get_operation(operation_id: str) -> dict:
        """Read a load/solve/move result. completed does not imply converged; inspect result fields."""
        return call("get_operation", operation_id=operation_id)

    @server.tool(annotations=replace)
    def load_step(path: str) -> dict:
        """Replace the current document with a local STEP file. Returns an operation ID."""
        return call("load_step", path=path)

    @server.tool(annotations=replace)
    def load_project(path: str) -> dict:
        """Restore a local .mbdp project. Current document survives failure. Poll the operation ID."""
        return call("load_project", path=path)

    @server.tool(annotations=replace)
    def save_project(path: str, overwrite: bool = False) -> dict:
        """Save the current assembly to a local .mbdp file; replacing a file needs overwrite=true."""
        return call("save_project", path=path, overwrite=overwrite)

    @server.tool(annotations=edit)
    def solve_assembly() -> dict:
        """Run the assembly solver. Poll the operation ID; no GUI dialog is opened."""
        return call("solve_assembly")

    @server.tool(annotations=edit)
    def move_body(body_id: int, origin_meters: list[float]) -> dict:
        """Move toward an absolute world position through the normal drag solver. Joints limit reachable motion."""
        return call("move_body", body_id=body_id, origin_meters=origin_meters)

    @server.tool(annotations=edit)
    def select_body(body_id: int) -> dict:
        """Select and highlight a body in the GUI."""
        return call("select_body", body_id=body_id)

    @server.tool(annotations=edit)
    def set_body_visibility(body_id: int, visible: bool) -> dict:
        """Show or hide a body in the current document and viewer."""
        return call("set_body_visibility", body_id=body_id, visible=visible)

    @server.tool(annotations=edit)
    def dynamics_start(gravity: list[float] | None = None, dt: float = 1e-3, rate: float = 1.0,
                       frame_ms: int = 16, duration_s: float | None = None,
                       linear_solver: str = "sparse", damping: float = 0.0) -> dict:
        """Start real-time forward dynamics from the current poses (bodies start at rest). rate scales sim speed."""
        return call("dynamics_start", gravity=gravity or [0.0, 0.0, -9.81], dt=dt, rate=rate,
                    frame_ms=frame_ms, duration_s=duration_s, linear_solver=linear_solver, damping=damping)

    @server.tool(annotations=read)
    def dynamics_status(include_history: bool = False, max_points: int = 400) -> dict:
        """Simulation time, energy drift, constraint drift and per-frame timing of the running dynamics."""
        return call("dynamics_status", include_history=include_history, max_points=max_points)

    @server.tool(annotations=edit)
    def dynamics_stop() -> dict:
        """Pause dynamics; bodies stay where they are."""
        return call("dynamics_stop")

    @server.tool(annotations=edit)
    def dynamics_reset() -> dict:
        """Stop dynamics and restore the poses from the last dynamics_start."""
        return call("dynamics_reset")

    @server.tool(annotations=read)
    def get_body_features(body_id: int) -> dict:
        """Inspect extracted CAD faces (cylinders, planes, radii, axes, centers in meters) for a body."""
        return call("get_body_features", body_id=body_id)

    @server.tool(annotations=read)
    def get_solve_log(kind: str | None = None, include_entries: bool = True) -> dict:
        """Read timing and numerical telemetry for all solves (including live mouse drags)."""
        args = {"include_entries": include_entries}
        if kind is not None:
            args["kind"] = kind
        return call("get_solve_log", **args)

    @server.tool(annotations=edit)
    def clear_solve_log() -> dict:
        """Clear accumulated solve/drag telemetry before starting a new benchmark session."""
        return call("clear_solve_log")

    @server.tool(annotations=edit)
    def set_linear_solver(name: str) -> dict:
        """Select linear solver: 'dense' or 'sparse'."""
        return call("set_linear_solver", name=name)

    @server.tool(annotations=edit)
    def create_frame_from_face(body_id: int, face_index: int, name: str | None = None) -> dict:
        """Create and render a body-attached frame from an extracted face index."""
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
        """Create and render a frame attached to ground (body_id=-1) or a rigid body."""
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
    ) -> dict:
        """Create a kinematic joint (FIXED, REVOLUTE, PRISMATIC, CYLINDRICAL, SPHERICAL) between two bodies."""
        return call(
            "create_joint",
            name=name,
            joint_type=joint_type,
            body1_id=body1_id,
            body2_id=body2_id,
            frame1_name=frame1_name,
            frame2_name=frame2_name,
            axis1=axis1,
            axis2=axis2,
            flip1=flip1,
            flip2=flip2,
        )

    @server.tool(annotations=edit)
    def delete_joint(name: str) -> dict:
        """Delete a joint by name."""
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
        """Create a point-to-point translational spring-damper (TSDA) between two bodies."""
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
        """Delete a force element (spring-damper, torsional spring, or bushing) by name."""
        return call("delete_force_element", name=name)

    @server.tool(annotations=edit)
    def set_camera(preset: str, fit_all: bool = True) -> dict:
        """Use top, bottom, front, back, left, right, or isometric view; optionally fit the assembly."""
        return call("set_camera", preset=preset, fit_all=fit_all)

    @server.tool(annotations=read)
    def capture_view() -> Image:
        """Return a PNG image of the live CAD viewport."""
        result = call("capture_view")
        path = Path(result["path"])
        try:
            return Image(data=path.read_bytes(), format="png")
        finally:
            path.unlink(missing_ok=True)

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
