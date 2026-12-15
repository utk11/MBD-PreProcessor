# Understanding MBD-PreProcessor: a layered guide

Read this top to bottom. Each level covers the same system twice: once as
**maths** and once as **software**. Level 0 is the most abstract. Each level
below it removes one abstraction and shows the detail underneath. Stop at the
level you need.

State of the code: branch `julia-engine`, December 2026. File references name
functions instead of line numbers, because line numbers shift.

---

## Level 0: what it is

- **Maths:** Given rigid bodies and the joints that connect them, find body
  positions and orientations that satisfy every joint. Keep them satisfied
  while the user drags a body.
- **Software:** A desktop CAD tool. It imports a STEP assembly, lets you define
  joints, assembles the mechanism, and lets you drag it interactively. It
  exports the model for a dynamics solver. Later goals are interactive
  dynamics, then contact.

---

## Level 1: the major parts

### Maths
1. **Geometry and mass:** solid shapes give each body a volume, centre of mass
   and inertia tensor.
2. **Configuration:** each body has a pose, a position *p* ∈ ℝ³ plus an
   orientation *R* ∈ SO(3). The whole assembly is the product of all body poses.
3. **Constraints:** each joint is a residual function *r(q)* that is zero
   exactly when the joint is satisfied.
4. **Solving:** assembly is a nonlinear least-squares problem,
   min ½‖r(q)‖², solved with damped Gauss-Newton (Levenberg-Marquardt, LM).
5. **Dragging:** the same problem plus a soft "pin" term that pulls the dragged
   body toward the mouse target.
6. **Diagnostics:** the rank of the constraint Jacobian gives the degrees of
   freedom (DOF) and identifies redundant joints.

### Software
1. **CAD layer:** `core/step_parser.py`, `core/physics_calculator.py`, both on
   pythonocc / OpenCascade.
2. **Document model:** `core/data_structures.py` and `core/assembly_document.py`
   hold bodies, frames, joints, forces and torques, plus revision counters.
3. **GUI:** `main.py` (`MainWindow`), `gui/` (viewer, dialogs, panels) and
   `visualization/` (renderers).
4. **Solve orchestration (Python):** `gui/application_controller.py` and
   `gui/solve_scheduler.py` (a worker thread), then
   `core/kinematics/solver.py` (`KinematicSolver`).
5. **Numerical engine (Julia):** `julia_engine/src/`, a long-running process
   that Python talks to over JSON.
6. **Agent control:** `mcp_server.py` and `gui/control_bridge.py` let an LLM
   agent drive the app. The benchmarks were recorded this way.
7. **Export:** `export/exporter.py` writes JSON plus OBJ meshes.

---

## Level 2: models and data flow

### Maths
- **Coordinates are full Cartesian**, with 6 unknowns per movable body and no
  minimal (joint) coordinates. Every joint therefore touches at most two
  bodies, so the Jacobian is sparse: block-structured with 6×6 blocks.
- **Ground** is a fixed body with id `-1`. "Locked" bodies are also held fixed.
- **Markers:** each joint stores a frame fixed in each body,
  M₁ = T_body1⁻¹ · J_world, captured when the joint is created. In world
  coordinates the frames are T_body·M. Every joint condition compares the two
  marker frames.
- **Decomposition:** bodies that share no joint between movable unknowns form
  independent components. Each component is solved separately with its own
  smaller system.
- **Assembly problem:** min Σ_joints w²‖r_j(q)‖², with joint weight w = 10³.
- **Drag problem:** min w²‖r(q)‖² + k‖p_drag − p_target‖², plus optionally an
  orientation term. Here k is the pin weight, 100 by default for drags.
- **Rank analysis:** DOF = 6·n_movable − rank(J). A joint is redundant if
  removing its rows leaves the rank unchanged.

### Software: one drag tick from start to finish
1. `viewer_3d.SelectableViewer3d.mouseMoveEvent` passes the cursor to
   `gui/drag_projection.screen_drag_delta`. That function casts rays through
   the camera onto a plane through the body and returns a displacement in
   metres.
2. `ApplicationController.submit_drag_target` passes it to
   `SolveScheduler.submit_drag`. The queue keeps one active solve and one
   pending target, and a new target replaces the pending one rather than
   queueing behind it.
3. The worker thread (`_NumericalWorker`) calls
   `ApplicationController._build_request`, which takes a snapshot of the poses
   and a `RevisionStamp`, then `KinematicSolver.solve_request`.
4. `KinematicSolver` (`core/kinematics/solver.py`):
   - prepares the model with `prepared.prepare`, which packs it into arrays
   - uploads it to Julia only when the topology or marker revision changed
   - sends one `solve_drag` request
5. `julia_client.JuliaEngineClient.call` sends one line of JSON over stdin and
   reads one line of JSON back from stdout. The process is shared and guarded
   by a lock.
6. In Julia, `Server.jl` dispatches to `Engine.solve_drag!`, which runs the
   whole LM loop natively.
7. The reply is decoded into a `SolveReport`, with its revision stamp checked
   against the current document. `reports.commit_poses` writes it into `State`,
   and the renderers move the AIS objects (OpenCascade's display objects).

Revision counters (`AssemblyDocument.note_topology`, `note_markers` and others)
are how stale results get dropped, and how Python knows when to re-upload the
model.

---

## Level 3: algorithms and modules

### Maths: the LM iteration (`_solve_plan!`)
For each component, starting with λ = 10⁻³:
1. Evaluate the residuals r and the Jacobian blocks at the current poses.
2. Stop if max|r| < tol, the pin has settled, and the step is tiny.
3. Solve the Marquardt-damped normal equations
   (JᵀJ + λ·diag(max(diag JᵀJ, 10⁻⁶))) δ = −Jᵀr.
4. When dragging, scale δ down so no body rotates more than 0.1 rad per step.
   This keeps the linkage on its current branch.
5. Apply a trial step to every movable body:
   p ← p + δp, R ← exp([δω]ₓ)·R, then re-orthonormalize R.
6. When dragging, run a **correction**: up to 5 Gauss-Newton steps on the
   joint residual alone, with λ = 10⁻⁹. This pulls the trial pose back onto the
   constraint manifold.
7. Accept the step if the weighted norm did not grow, and set λ ← λ/2.
   Otherwise reject it and set λ ← 4λ, capped at 10⁶.
8. Optionally, after the solve: run the SVD rank analysis to get DOF and
   redundant joints.

### Software: module map
| Concern | Python side | Julia side |
|---|---|---|
| Joint data and markers | `data_structures.Joint`, `kinematics/markers.py`, `joint_factory.py` | — |
| Packing and partitioning | `kinematics/prepared.py` (`prepare`, `ComponentPlan`, `PreparedModel`), `kinematics/graph.py` | `Server.jl` parses into `PreparedModelJL` / `ComponentPlanJL` |
| Session and caching | `kinematics/solver.py` (`KinematicSolver`, upload keyed by signature) | `Server.jl`: a `sessions` dict of `(model, workspace)` |
| Residual and Jacobian | — | `Constraints.jl` (`joint_residual_delta`, `evaluate_joint_ad`), `SO3.jl` |
| Assembly of J | — | `Engine.jl` (`assemble_dense!`, `assemble_sparse!` plus `SparsePlanCache`) |
| Linear solve | — | `LinearSolvers.jl` (`solve_dense_damped!`, `solve_sparse_damped!` plus `SparseNormalCache`) |
| LM, drag, diagnostics | — | `Engine.jl` (`_solve_plan!`, `_correct_drag_trial!`, `_analyze_plan`, `solve_assembly!`, `solve_drag!`, `diagnose_model!`) |
| Results and tracing | `reports.py` (`SolveReport`, `commit_poses`), `trace.py` (`PhaseTrace`) | `PhaseTraceJL`, `SolveResultJL` |
| Threading and UI | `gui/solve_scheduler.py`, `gui/application_controller.py` | single-threaded worker, BLAS set to 1 thread |

---

## Level 4: formulas and functions

### Maths: joint residuals (`Constraints.joint_residual_delta`)
Notation: marker frames in world coordinates are (o₁, R₁) and (o₂, R₂). The
joint axis in marker coordinates is `axis`, so a₁ = R₁·axis and a₂ = R₂·axis.
Each joint has 6 padded rows.

| Joint | Position rows | Orientation rows | Unconstrained motion |
|---|---|---|---|
| Fixed | o₁ − o₂ | log(R₂R₁ᵀ) | none |
| Revolute | o₁ − o₂ | a₁ × a₂ | rotation about a |
| Prismatic | a₁ × (o₂ − o₁) | log(R₂R₁ᵀ) | translation along a |
| Cylindrical | a₁ × (o₂ − o₁) | a₁ × a₂ | rotation about a and translation along a |
| Spherical | o₁ − o₂ | (3 rows, unused) | all rotation |

- **Tangent parametrisation:** the Jacobian is taken with respect to a 12-vector
  δ = [δp₁, δω₁, δp₂, δω₂] using a *left (world-frame)* increment,
  R' = exp([δω]ₓ)R. The Jacobian is ∂r/∂δ evaluated at δ = 0.
- **exp and log on SO(3):** `exp_so3` is Rodrigues' formula. `log_so3` returns
  θ/(2 sin θ)·vee(R − Rᵀ), the rotation vector.
- **Pin residual (`_write_pin!`):** √k·(p − p*). With orientation pinned, it
  adds √k·log(R*Rᵀ).

### Software: what runs per call
- **`evaluate_joint_ad`:** calls `ForwardDiff.jacobian` on a closure over the
  12-vector δ and returns (r, J₁, J₂) as `SMatrix{6,6}`. It allocates nothing
  (checked in `test_ad_bricks.jl`).
- **`evaluate_plan!`:** loops over the component's joints. It writes each
  residual into a packed vector and each 6×6 block into `ws.blocks1` /
  `ws.blocks2`, indexed by global joint.
- **Scatter:** `ComponentPlan.scatter_col[local, endpoint]` is the column offset
  of each body in J, or −1 if the body is fixed. `row_offset` and `row_counts`
  place each joint's rows.
- **Dense path:** the solver forms H = JᵀJ with `mul!`, then tries Cholesky,
  then LU (LAPACK `getrf!`/`getrs!` called directly), then a truncated-SVD
  least-squares solve. Every buffer is preallocated in `WorkspaceJL`.
- **Sparse path:** a fixed CSC pattern per (model, plan, pin column, pin width)
  plus a scatter index map, so each iteration only rewrites `nzval`. The upper
  triangle of JᵀJ is accumulated in place with a fused row-wise loop. The AMD
  ordering and CHOLMOD symbolic analysis run once. Each iteration then calls
  CHOLMOD's C routines directly (`cholmod_l_rowfac` or
  `cholmod_l_super_numeric`, then `cholmod_l_solve2`) on a pre-permuted matrix
  with persistent buffers, so a steady-state solve allocates nothing. The
  UMFPACK `lu!` fallback is also cached. Because these calls depend on
  SparseArrays/CHOLMOD internals, rerun `test_sparse_reuse.jl` and
  `test_allocations.jl` after any Julia upgrade.
- **Protocol:** `serialize_prepared_model` sends arrays as JSON lists. The ops
  include `upload`, `solve_assembly`, `solve_drag`, `diagnose` and `release`.
  The Julia worker sends `stdout` logs to `stderr` so the protocol stream
  stays clean.

---

## Level 5: numerical details, conventions and known issues

### Maths
- **Padded rows are rank-deficient by design.** a₁ × a₂ has 3 rows but only
  rank 2, so a revolute joint has 6 rows and rank 5, and a cylindrical joint has
  rank 4. The LM damping absorbs this, and the DOF count uses the SVD rank, not
  the row count. This matters for dynamics: the KKT system needs either a
  regularized or rank-revealing solve, or a minimal 2-row parametrization such
  as two perpendicular vectors b₁, b₂ with rows b·a₂ = 0.
- **Axis flips:** a₁ × a₂ = 0 also holds when a₁ = −a₂. A flipped marker gives a
  valid but mirrored assembly. The joint dialog has a flip control for this.
- **Branch tracking:** a closed loop such as a four-bar or the strandbeest has
  several assembly branches. The 0.1 rad rotation clamp and the per-tick warm
  start keep a drag on its current branch.
- **AD-safe special cases:** `exp_so3` switches to a Taylor series when θ² is
  below 10⁻¹². `log_so3` uses a Taylor series near θ = 0, where cos θ > 1 − 10⁻⁶,
  and an axis-extraction branch near θ = π. Without them ForwardDiff produces
  NaN or infinite derivatives.
- **Drift:** after every increment the rotation is re-orthonormalized with an
  SVD (`project_to_so3`), so poses stay on SO(3) exactly rather than only
  approximately.
- **Weights set the conditioning:** joints use w = 10³ and the pin uses k = 100
  for drags. The initial λ is scaled by k/w², so the pin acts as a soft
  preference and the joints act as near-hard constraints.

### Software
- **Hot spots in the real drag benchmark** (strandbeest, dense, 12 ms median,
  before the sparse-cache and allocation work):
  - drag correction: 5.9 ms
  - linear solve: 1.7 ms
  - JSON round-trip: 1.5 ms
  - evaluate: 0.75 ms

  See `benchmarks/julia_vs_jax_comparison_2026-12-14.md`.
- **Caches and their lifetime:**
  - Python re-uploads the model only when `structural_signature` or
    `constant_signature` changes.
  - Each upload creates a new Julia `WorkspaceJL`, so the sparse caches go with
    it.
  - Julia itself compiles once, at a cold start of about 10 s.
- **Threading:** the Qt main thread never blocks on a solve. The worker thread
  is the only owner of `KinematicSolver`, and the Julia client serializes calls
  with a lock.
- **Stale text and known gaps:**
  - `solve_scheduler.py`'s docstring still says "JAX session".
  - The README still describes JAX and four linear methods.
  - The README lists Universal and Planar joints, but `JointType` and the solver
    support only Fixed, Revolute, Prismatic, Cylindrical and Spherical.
  - The Python tests `test_kinematics`, `test_linear_methods`,
    `test_architecture`, `test_refactor_regressions` and `test_solver_selection`
    still import modules from the removed JAX engine. `test_joint_renderer`
    mocks no longer match the batched rendering.
- **How to run things:**
  - Python tests use `~/miniconda3/envs/mbd-preprocessor/bin/python`. Run
    them as scripts with `PYTHONPATH=. QT_QPA_PLATFORM=offscreen`; pytest is not
    installed.
  - Julia tests: `julia --project=julia_engine --startup-file=no
    julia_engine/test/<file>.jl`
  - Benchmark: `julia_engine/bench/bench_sparse.jl`

---

## Suggested reading order
1. **Maths path:** `SO3.jl`, then `Constraints.jl`, then `_solve_plan!` in
   `Engine.jl`, then `LinearSolvers.jl`, then `_analyze_plan`.
2. **Software path:** `main.py` `MainWindow` (skim the menus), then
   `application_controller.py`, then `solve_scheduler.py`, then
   `kinematics/solver.py`, then `prepared.py`, then `julia_client.py`, then
   `Server.jl`.
3. **Where the two meet:** `prepared._make_plan`, which builds the row and
   column layout, and `Engine.evaluate_plan!` plus `assemble_*`, which consume
   it.
