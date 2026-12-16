# MBD-PreProcessor

A desktop CAD pre-processor and interactive multi-body dynamics (MBD) simulator built with **Python (PySide6 + OpenCASCADE)** and a persistent **Julia** numerical engine. Import STEP assemblies, extract physical properties, define joints and compliant force elements, drag closed-loop mechanisms in real time, simulate forward dynamics, and export solver-ready models.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PySide6](https://img.shields.io/badge/GUI-PySide6-green.svg)
![Julia](https://img.shields.io/badge/Engine-Julia-9558B2.svg)
![License](https://img.shields.io/badge/License-GPL--3.0-blue.svg)

---

## Showcase

All animations below were recorded directly from the live OpenCASCADE 3D viewport using the built-in [MCP control bridge](Documentation/mcp-control.md).

### 1. Closed-Loop Kinematic Dragging — Strandbeest Pair (14 bodies, 20 joints)
Interactive constrained dragging solved in real time by the Julia Levenberg–Marquardt solver while keeping all closed kinematic loops satisfied.

![Strandbeest Kinematics](assets/strandbeest_kinematics.gif)

### 2. Multi-Body Assembly Kinematics — 4-Cylinder Engine (29 bodies, 33 joints)
Full crankshaft revolution driving four synchronized connecting rods and reciprocating pistons with dense or sparse CHOLMOD linear solves.

![4-Cylinder Engine Kinematics](assets/engine_kinematics.gif)

### 3. Real-Time Forward Dynamics & Force Elements — 10-DOF Chain + Spring-Damper
Velocity-level semi-implicit Euler dynamics with constraint impulse projection, post-stabilization, gravity, and a translational spring-damper (TSDA) attached to the tip.

![10-DOF Spring-Damper Forward Dynamics](assets/snake_dynamics.gif)

---

## Features

- **CAD Import & Mass Properties**: Load `.step` / `.stp` assemblies via `pythonocc-core`, extract individual rigid bodies, and automatically compute volume, center of mass, inertia tensors, and convex hulls in SI units.
- **Interactive 3D Viewport**: Pan, rotate, zoom, snap to standard orthographic/isometric views, and pick bodies, faces, edges, or vertices directly on the CAD geometry.
- **Two-Frame Kinematic Joints**: Attach reference frames to geometric features and define **Fixed** (coincident or captured relative offset), **Revolute**, **Prismatic**, **Cylindrical**, **Spherical**, **Planar**, and **Distance** joints with creation-time marker auto-alignment (resolving opposing Z normals, X twists, and collinear axial offsets without mutating user frames), plus automatic DOF and redundancy diagnostics.
- **Interactive Constrained Dragging & Assembly Solving**: Drag any body in 3D space while the solver maintains all joint constraints; choose between **Dense** and **Sparse (CHOLMOD)** linear solvers.
- **Real-Time Forward Dynamics**: Simulate constrained Newton–Euler dynamics under gravity and external loads with live playback controls, energy/constraint drift tracking, and configurable time step, rate, and damping.
- **Compliant Force Elements & Loads**: Add **Translational Spring-Dampers (TSDA)**, **Torsional Spring-Dampers (RSDA)**, **6-DOF Bushings**, external **Forces/Torques**, and **Motors**.
- **Persistent Julia Engine**: Allocation-free `ForwardDiff` constraint residuals/Jacobians, reusable sparse CHOLMOD symbolic factorizations, and an in-app **Julia Console** dock for live inspection.
- **Project Save/Load & Export**: Save and restore `.mbdp` projects (schema v2) or export assemblies to JSON + COM-centered OBJ meshes for external dynamics solvers.
- **MCP Application Control**: Optional local-socket [Model Context Protocol (MCP)](Documentation/mcp-control.md) server allowing AI agents or scripts to load models, build joints/springs, drive kinematics, run dynamics, and capture viewport images.

---

## Installation

### Prerequisites

- **Python 3.10+** via [Conda](https://docs.conda.io/en/latest/) (recommended for `pythonocc-core`)
- **Julia 1.10+** ([julialang.org](https://julialang.org/downloads/) or `juliaup`)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/utk11/MBD-PreProcessor.git
   cd MBD-PreProcessor
   ```

2. **Create a Conda environment and install `pythonocc-core`:**
   ```bash
   conda create -n mbd-preprocessor python=3.10
   conda activate mbd-preprocessor
   conda install -c conda-forge pythonocc-core
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Instantiate the Julia engine environment:**
   ```bash
   julia --project=julia_engine -e 'using Pkg; Pkg.instantiate()'
   ```
   *(If `julia` is not on your `PATH`, set the `MBD_JULIA_EXE` environment variable to your Julia binary.)*

---

## Usage

Launch the application:
```bash
python main.py
```

### Typical Workflow

1. **Import CAD**: `File → Open STEP` (or open an existing `.mbdp` project from `benchmarks/`, such as `benchmarks/strandbeest_pair.mbdp` or `benchmarks/4cyl_engine.mbdp`).
2. **Create Reference Frames**: Select faces, edges, or vertices on bodies in the 3D viewport to create body-attached frames.
3. **Define Joints**: Use `Edit → Create Joint` to connect two frames with a kinematic joint, choose joint axes/orientations, and click **Create & Assemble** (or run `Assembly → Solve Assembly` / `Ctrl+K`).
4. **Drag & Inspect**: Drag bodies directly in the viewport to verify range of motion; switch between **Dense** and **Sparse** linear solvers from the toolbar.
5. **Add Loads & Force Elements**: Attach springs, torsional springs, bushings, forces, torques, or motors.
6. **Simulate Dynamics**: Open the **Simulation Settings** dock, configure gravity, time step (`dt`), and playback rate, and press **Play** to run real-time forward dynamics.
7. **Save or Export**: Save your work as a `.mbdp` project or export JSON + OBJ meshes via `File → Export`.

### Optional MCP Control

Start the GUI with the local control bridge enabled:
```bash
python main.py --enable-mcp
```
See [Documentation/mcp-control.md](Documentation/mcp-control.md) for MCP client setup and the full tool list.

### Collaborating with an agent

When working alongside an AI agent over MCP, you can point at geometry for each other instead of trading raw face/edge indices:

1. **You point, the agent sees**: In **Face**, **Edge**, or **Vertex** selection mode, click a feature to select it or **Shift/Ctrl+click** to build an ordered multi-pick selection (press **Esc** or click **Clear Selection** to reset). The agent calls `get_user_selection` to read the picked features and their world-space geometry descriptors (radii, axes, normals, endpoints), `clear_user_selection` to clear them, or `create_frame_from_selection` to attach a frame directly to a pick.
2. **The agent points, asks, and proposes**: The agent can call `highlight` (with an optional 3D text label and color) and `clear_highlights` to point at geometry without disturbing your selection, `request_pick` to show a non-modal yellow prompt banner asking you to click one or more features (polled via `get_operation`), and `propose_joint` / `list_proposals` / `withdraw_proposal` to render semi-transparent ghost joint previews (using the same creation-time marker resolver that Accept uses) with **Accept / Reject** controls and any marker auto-alignment adjustments shown in the **Proposals** panel.
3. **Automatic joint suggestions & provenance**: The agent can run `suggest_joints` to detect mating geometry (coaxial cylinders → `REVOLUTE`/`CYLINDRICAL`, concentric spheres → `SPHERICAL`, coplanar opposing planes → `PLANAR`) and `propose_suggestions` to turn chosen candidates into GUI proposals for review. Every frame and joint records `created_by` (`"user"`, `"agent"`, or `"agent-proposed"`), exposed in `get_state` and persisted in `.mbdp` project files.
4. **Live event stream (reactive agent loop)**: The app records user and solver activity (`selection_changed`, `pick_completed`/`pick_cancelled`, `proposal_accepted`/`proposal_rejected`/`proposal_withdrawn`, `joint_created`/`joint_deleted`, `frame_created`/`frame_deleted`, `body_selected`, `drag_finished`, `solve_finished`, `model_loaded`, `selection_mode_changed`) in a monotonic event log. An MCP agent reads `latest_event_seq` from `get_state` and loops on `wait_for_events(since=latest_event_seq)` (or polls `get_events` immediately without blocking the GUI), updating `since = result["latest_seq"]` after each batch. For CLI agents that cannot hold a long-running MCP tool call, run the standalone watcher script instead:
   ```bash
   python tools/watch_events.py --since <seq> --timeout 1800 --settle 1.5
   ```
   The watcher ignores `source="agent"` events by default (pass `--include-agent` to keep them), batches rapid Shift-clicks during the settle window, returns immediately on `pick_completed`/`pick_cancelled`/`proposal_*`, and prints a single JSON object `{events, latest_seq}` to stdout.

---

## Project Structure

```text
├── main.py                      # Application entry point & MainWindow
├── mcp_server.py                # MCP stdio server adapter
├── control_client.py            # Local IPC client for the MCP control bridge
├── core/                        # Domain model, CAD import & solver clients
│   ├── data_structures.py       # RigidBody, Frame, Joint, Force, Torque, Motor
│   ├── force_elements.py        # TSDA, RSDA, and 6-DOF Bushing definitions
│   ├── assembly_document.py     # Document state and revision tracking
│   ├── project_store.py         # Versioned .mbdp save/load
│   ├── step_parser.py           # OpenCASCADE STEP loading & solid extraction
│   ├── physics_calculator.py    # Volume, COM, and inertia calculation
│   ├── kinematics/              # Model preparation, graph decomposition & Julia RPC
│   └── dynamics/                # Forward dynamics session & telemetry reports
├── julia_engine/                # Persistent Julia numerical engine
│   ├── src/
│   │   ├── Server.jl            # JSON-line RPC server
│   │   ├── Constraints.jl       # Joint residuals & ForwardDiff Jacobians
│   │   ├── Engine.jl            # Levenberg-Marquardt kinematics & diagnostics
│   │   ├── Dynamics.jl          # Semi-implicit Euler + impulse projection
│   │   ├── ForceElements.jl     # Spring-damper & bushing force evaluation
│   │   ├── LinearSolvers.jl     # Dense & reusable sparse CHOLMOD solvers
│   │   └── Quat.jl              # Unit-quaternion algebra & Shepperd conversion
│   ├── test/                    # Julia unit & allocation tests
│   └── bench/                   # Julia solver benchmarks
├── gui/                         # PySide6 UI, 3D viewer & controllers
│   ├── viewer_3d.py             # OpenCASCADE 3D viewport & picking
│   ├── application_controller.py
│   ├── solve_scheduler.py       # Background kinematic solve queue
│   ├── dynamics_player.py       # Real-time dynamics playback loop
│   ├── simulation_settings_dock.py
│   ├── julia_console.py         # Embedded Julia process console
│   ├── control_bridge.py        # Qt local-socket command dispatcher
│   └── *_dialog.py              # Joint, force, motor & force-element dialogs
├── visualization/               # OpenCASCADE AIS renderers
├── export/                      # JSON + OBJ assembly exporter
├── benchmarks/                  # Sample CAD assemblies (.step) & projects (.mbdp)
├── assets/                      # README demo animations
├── Documentation/               # Architecture, dynamics & MCP guides
└── tests/                       # Python unit & integration tests
```

---

## Documentation

- **[Codebase Guide](Documentation/codebase-guide.md)** — Layered walkthrough of both the mathematics and software architecture.
- **[Dynamics Design](Documentation/dynamics-design.md)** — Mathematical formulation of the velocity-level forward dynamics integrator, constraint projection, and force elements.
- **[MCP Control Setup](Documentation/mcp-control.md)** — Controlling the live application programmatically through the Model Context Protocol.

---

## Running Tests

Python tests:
```bash
python -m unittest discover -s tests -v
```

Julia engine tests:
```bash
julia --project=julia_engine -e '
for f in sort(readdir("julia_engine/test"; join=true))
    endswith(f, ".jl") && include(f)
end'
```

---

## License

This project is licensed under the GPL-3.0 License — see [LICENSE](LICENSE) for details.
