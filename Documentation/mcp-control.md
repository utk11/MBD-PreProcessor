# Application Control through MCP

`mcp_server.py` exposes the running MBD-PreProcessor over the Model Context Protocol (MCP) stdio transport. It drives the live application through its own command layer (`gui/control_bridge.py`) without simulating mouse clicks or executing arbitrary Python.

## Start the Application

Start the GUI with the local control bridge enabled:

```bash
python -B main.py --enable-mcp
```

Control is disabled during ordinary `main.py` startup. Passing `--enable-mcp` opens an OS-local socket named `mbd-preprocessor` restricted to the current user (no network port). For multiple instances, pass a matching `--control-socket <name>` to both `main.py` and `mcp_server.py`.

Install the optional MCP SDK into your environment (or an isolated venv inheriting system site packages):

```bash
pip install -r requirements-mcp.txt
```

## MCP Client Configuration

Configure your local MCP client to launch `mcp_server.py` over stdio using the Python interpreter that has both `PySide6` and `mcp` installed:

```toml
[mcp_servers.mbd_preprocessor]
command = "/path/to/python"
args = ["-B", "/path/to/MBD-PreProcessor/mcp_server.py"]
cwd = "/path/to/MBD-PreProcessor"
startup_timeout_sec = 20
tool_timeout_sec = 20
```

The GUI must be started with `--enable-mcp` before calling tools. Application logs remain in the GUI process; MCP stdout carries protocol messages only.

## Available Tools

### Inspection & Telemetry
| Tool | Behavior |
| --- | --- |
| `get_state` | Live body poses (meters), visibility, joints, frames, loads, and solver/import activity |
| `get_operation` | Status (`pending`, `running`, `completed`, `failed`, `superseded`) and numerical results for an operation ID |
| `get_body_features` | Extracted CAD faces (cylinders, planes, radii, axes, centers in meters) for a body |
| `get_solve_log` | Timing and numerical telemetry for kinematic solves and drags |
| `clear_solve_log` | Clear accumulated solve/drag telemetry |

### Documents, Bodies & Viewport
| Tool | Behavior |
| --- | --- |
| `load_step` | Import a STEP file and replace the current document |
| `load_project` | Restore a `.mbdp` project (preserves the current document on failure) |
| `save_project` | Save a `.mbdp` project (existing files require `overwrite=true`) |
| `select_body` | Select and highlight a body in the 3D viewer |
| `set_body_visibility` | Show or hide a body |
| `set_camera` | Snap to `top`, `bottom`, `front`, `back`, `left`, `right`, or `isometric` view with optional `fit_all` |
| `capture_view` | Return a PNG capture of the live OpenCASCADE 3D viewport |

### Modeling (Frames, Joints & Force Elements)
| Tool | Behavior |
| --- | --- |
| `create_frame` | Create a body- or ground-attached reference frame |
| `create_frame_from_face` | Create a frame from an extracted CAD face index |
| `create_joint` | Create a kinematic joint (`FIXED`, `REVOLUTE`, `PRISMATIC`, `CYLINDRICAL`, `SPHERICAL`) |
| `delete_joint` | Delete a joint by name |
| `create_spring_damper` | Create a point-to-point translational spring-damper (TSDA) |
| `create_torsional_spring` | Create a torsional spring-damper (RSDA) about a frame axis |
| `create_bushing` | Create a 6-DOF translational/rotational bushing |
| `delete_force_element` | Delete a force element by name |

### Kinematics & Forward Dynamics
| Tool | Behavior |
| --- | --- |
| `set_linear_solver` | Select `'dense'` or `'sparse'` linear solver |
| `solve_assembly` | Run the Julia assembly solver without opening a GUI dialog |
| `move_body` | Move a body toward a world-space target (meters) through the constrained drag solver |
| `dynamics_start` | Start real-time forward dynamics (`gravity`, `dt`, `rate`, `frame_ms`, `duration_s`, `linear_solver`, `damping`) |
| `dynamics_status` | Read simulation time, energy drift, constraint drift, and per-frame timing |
| `dynamics_stop` | Pause forward dynamics at the current poses |
| `dynamics_reset` | Stop dynamics and restore initial poses from the last `dynamics_start` |

## Usage Notes

- `completed` on an operation means the result was applied, not necessarily that the target was reachable; inspect numerical fields such as `joint_feasible` and `target_error_meters`.
- Mutation commands reject busy states instead of interrupting an active import or solve. After a drag completes, brief automatic diagnostics may run—check `solver_active` via `get_state` before issuing the next mutation.

## Architecture & Validation

`mcp_server.py` defines the MCP tools over stdio, `control_client.py` sends JSON-line requests over a short-lived `QLocalSocket`, and `gui/control_bridge.py` dispatches commands on the Qt GUI thread using `ApplicationController` and the Julia numerical engine.

Run the MCP integration tests:

```bash
python -B -m unittest tests.test_mcp_control -v
```
