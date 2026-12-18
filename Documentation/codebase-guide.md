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
   orientation represented inside the solver as a unit quaternion
   *q* = (w, x, y, z) ∈ ℝ⁴ (scalar first) subject to |q|² − 1 = 0. The GUI and
   JSON boundary keep 3×3 rotation matrices and convert via Shepperd's method
   (sign-canonical w ≥ 0).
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
7. **Export** – `export/exporter.py` writes JSON plus OBJ meshes. Version 1.1
   adds `gravity_m_s2` and per-body `density_kg_m3`, `mass_kg` and
   `inertia_kg_m2` about the COM. The legacy `inertia_tensor` remains per unit
   density. The `forces`, `torques` and `force_elements` arrays use the same
   records as project files. Force directions and torque axes are world vectors.
   Load frames are in world coordinates, and captured element markers are local
   to their respective bodies. Lengths, angles, forces and torques use metres,
   radians, newtons and newton-metres.

---

## Level 2: models and data flow

### Maths
- **Coordinates are full Cartesian**, with 7 unknowns per movable body
  (p ∈ ℝ³, q ∈ ℝ⁴) plus one unit-norm constraint |q|² − 1 = 0 per movable body,
  and no minimal (joint) coordinates. Every joint therefore touches at most two
  bodies, so the Jacobian is sparse: block-structured with (row_count × 7)
  joint blocks plus 1×4 norm blocks.
- **Ground** is a fixed body with id `-1`. "Locked" bodies are also held fixed.
- **Markers:** each joint stores a frame fixed in each body,
  M₁ = T_body1⁻¹ · J_world, captured when the joint is created. Inside the
  solver, marker orientations are stored as unit quaternions (q_m1, q_m2). Every
  joint condition compares the two world marker frames.
- **Decomposition:** bodies that share no joint between movable unknowns form
  independent components. Each component is solved separately with its own
  smaller system.
- **Assembly problem:** min Σ_joints w²‖r_j(p, q)‖² + Σ_bodies w²(|q_b|² − 1)²,
  with joint weight w = 10³.
- **Drag problem:** the same constraint objective plus k‖p_drag − p_target‖²
  (and optionally k‖vec(conj(q_target) ⊗ q_drag)‖²). Here k is the pin weight,
  100 by default for drags.
- **Rank analysis:** DOF = 7·n_movable − rank(J), where J includes both the
  exact-row joint constraints and the n_movable unit-norm rows. A joint is
  redundant if removing its rows (while keeping the norm rows) leaves the rank
  unchanged.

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
4. When dragging, scale δ down so no body rotates more than 0.1 rad per step
   (2‖δq‖ ≤ 0.1). This keeps the linkage on its current branch.
5. Apply an additive trial step to every movable body:
   p ← p + δp, q ← q + δq. No exponential map or SVD projection is used; the
   unit-norm constraint row |q|² − 1 = 0 drives |q| → 1 during the solve.
6. When dragging, run a **correction**: up to 5 Gauss-Newton steps on the
   joint + unit-norm residuals alone, with λ = 10⁻⁹. This pulls the trial pose
   back onto the constraint manifold.
7. Accept the step if the weighted norm did not grow, and set λ ← λ/2.
   Otherwise reject it and set λ ← 4λ, capped at 10⁶.
8. After the loop finishes, renormalize each body quaternion q ← q / ‖q‖ to
   machine precision, and optionally run the SVD rank analysis to get DOF and
   redundant joints.

### Software: module map
| Concern | Python side | Julia side |
|---|---|---|
| Joint data and markers | `data_structures.Joint`, `kinematics/markers.py`, `joint_factory.py` | — |
| Packing and partitioning | `kinematics/prepared.py` (`prepare`, `ComponentPlan`, `PreparedModel`), `kinematics/graph.py` | `Server.jl` parses into `PreparedModelJL` / `ComponentPlanJL` |
| Session and caching | `kinematics/solver.py` (`KinematicSolver`, upload keyed by signature) | `Server.jl`: a `sessions` dict of `(model, workspace)` |
| Residual and Jacobian | — | `Constraints.jl` (`joint_residual_delta`, `evaluate_joint_ad`), `Quat.jl` |
| Assembly of J | — | `Engine.jl` (`assemble_dense!`, `assemble_sparse!` plus `SparsePlanCache`) |
| Linear solve | — | `LinearSolvers.jl` (`solve_dense_damped!`, `solve_sparse_damped!` plus `SparseNormalCache`) |
| LM, drag, diagnostics | — | `Engine.jl` (`_solve_plan!`, `_correct_drag_trial!`, `_analyze_plan`, `solve_assembly!`, `solve_drag!`, `diagnose_model!`) |
| Results and tracing | `reports.py` (`SolveReport`, `commit_poses`), `trace.py` (`PhaseTrace`) | `PhaseTraceJL`, `SolveResultJL` |
| Threading and UI | `gui/solve_scheduler.py`, `gui/application_controller.py` | single-threaded worker, BLAS set to 1 thread |

---

## Level 4: formulas and functions

### Maths: joint residuals (`Constraints.joint_residual_delta`)
Notation: world marker origins are o₁ = p₁ + rotate(q₁, m₁), o₂ = p₂ + rotate(q₂, m₂)
where rotate(q, v) = (w² − u·u)v + 2(u·v)u + 2w(u × v) (valid for non-unit q
during iteration). World marker orientations are q_m1 = q₁ ⊗ m₁_q and
q_m2 = q₂ ⊗ m₂_q, and the relative quaternion is q_rel = conj(q_m1) ⊗ q_m2.
For an arbitrary unit joint axis `a` in marker-1 coordinates, `(e₁, e₂)` is a
right-handed orthonormal basis perpendicular to `a`, and R₁e = rotate(q_m1, e).
Each joint uses its exact minimal row count (no padded rows), plus one unit-norm
row `q·q − 1 = 0` per movable body:

| Joint | Rows | Position rows | Orientation rows | Unconstrained motion |
|---|---|---|---|---|
| Fixed | 6 | o₁ − o₂ (3) | vec(q_rel) (3) | none |
| Revolute | 5 | o₁ − o₂ (3) | vec(q_rel)·e₁, vec(q_rel)·e₂ (2) | rotation about a |
| Prismatic | 5 | (o₂ − o₁)·(R₁e₁), (o₂ − o₁)·(R₁e₂) (2) | vec(q_rel) (3) | translation along a |
| Cylindrical | 4 | (o₂ − o₁)·(R₁e₁), (o₂ − o₁)·(R₁e₂) (2) | vec(q_rel)·e₁, vec(q_rel)·e₂ (2) | rotation about a and translation along a |
| Spherical | 3 | o₁ − o₂ (3) | — | all rotation |
| Planar | 3 | (o₂ − o₁)·(R₁a) (1) | vec(q_rel)·e₁, vec(q_rel)·e₂ (2) | 2 in-plane translations + rotation about a |
| Distance | 1 | ((o₂ − o₁)·(o₂ − o₁) − L²) / (2L) (1) | — | 5 DOF (sphere of radius L > 0 + free rotation) |

- **Additive coordinate parametrisation:** the Jacobian is taken with respect
  to the 14-vector δ = [δp₁(3), δq₁(4), δp₂(3), δq₂(4)] using additive updates
  p' = p + δp, q' = q + δq. The Jacobian is ∂r/∂δ evaluated at δ = 0.
- **Smoothness through 180°:** `vec(q_rel) = 0` has only the identity rotation
  as a solution (q and −q represent the same rotation) and is polynomial in q,
  so no `exp`/`log` or near-π special branch is needed.
- **Pin residual (`_write_pin!`):** √k·(p − p*). With orientation pinned, it
  adds √k·vec(conj(q*) ⊗ q), whose 3×4 Jacobian w.r.t. q is constant in q*.

### Software: what runs per call
- **`evaluate_joint_ad`:** calls `ForwardDiff.jacobian` on a closure over the
  14-vector δ and returns (r, J₁, J₂) as `SVector{6}` and `SMatrix{6,7}`. It
  allocates nothing (checked in `test_ad_bricks.jl`).
- **`evaluate_plan!`:** loops over the component's joints, writing exact row
  counts into `ws.residual` and 6×7 blocks into `ws.blocks1` / `ws.blocks2`,
  followed by one norm residual `q·q − 1` per movable body.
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
- **Exact minimal joint rows (no padded rows).** Each joint contributes its
  exact number of independent constraints (6, 5, 5, 4, 3, 3, or 1), and each movable
  body contributes one unit-norm row `|q|² − 1 = 0`. A single revolute joint
  therefore has full row rank (5 joint + 1 norm = 6 rows on 7 unknowns, DOF = 1,
  no redundant rows). Closed loops (such as a planar four-bar in 3D) can still
  have geometric overconstraints, which LM damping and SVD rank analysis handle.
- **Creation-time marker resolution (`core/joint_factory.py::resolve_joint_markers`):**
  Because user frames (`document.frames`) are never mutated and solver equations
  are sign-sensitive (`a₁ = +a₂`), `make_joint` resolves marker 2 in world space
  at creation time (when `align="auto"`, default):
  1. *Z sign* (REVOLUTE, CYLINDRICAL, PRISMATIC, FIXED, PLANAR): if `z₁·z₂ < 0`,
     rotate marker 2 by 180° about its own X axis.
  2. *X reference* (FIXED, PRISMATIC, REVOLUTE, CYLINDRICAL): if `z₁` and `z₂`
     are parallel within 1°, rotate marker 2 about its Z so `x₂` matches the
     normalised projection of `x₁` onto marker 2's XY plane (eliminating 90°
     twists near the world-X projection threshold).
  3. *Axial shift* (REVOLUTE, FIXED): if the two Z axes are collinear within
     `max(1e-5 m, 1e-3 * model_size)`, shift marker 2's origin along its own Z
     to the point nearest marker 1's origin (preventing pin/hole centroid height
     mismatch from pulling assembled bodies). Never shifts non-collinear axes.
  Passing `align="none"` disables all three rules. For FIXED joints,
  `offset="capture"` sets marker 2 to marker 1's current world pose expressed in
  body 2 so the joint is satisfied exactly at creation regardless of separation.
  For backward compatibility with existing `.mbdp` files whose captured
  revolute/cylindrical markers have `z₁·z₂ < 0` at the initial pose, `prepared.py`
  still rotates `marker2_R` by 180° about its X axis in the packed solver array
  without modifying the saved `Joint`.
- **Branch tracking:** a closed loop such as a four-bar or the strandbeest has
  several assembly branches. The 0.1 rad rotation clamp (`2‖δq‖ ≤ 0.1`) and the
  per-tick warm start keep a drag on its current branch.
- **No AD special branches:** all joint residuals and `qrotate` are pure
  polynomials in `p` and `q`, smooth everywhere including at 180°, so ForwardDiff
  never hits trigonometric singularities.
- **Unit-norm enforcement:** the constraint row `|q|² − 1 = 0` drives `|q| → 1`
  during LM iterations, and each body quaternion is renormalized (`q / ‖q‖`) to
  machine precision once the solve finishes. No SVD projection is needed.
- **Weights set the conditioning:** joints and norm rows use w = 10³ and the
  pin uses k = 100 for drags. The initial λ is scaled by k/w², so the pin acts
  as a soft preference and the joints + norm rows act as near-hard constraints.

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
- **How to run things:**
  - Run `python -m unittest discover -s tests -v` in the project environment.
    The OpenCASCADE integration tests require a display. On headless Linux,
    run `xvfb-run -a python -m unittest discover -s tests -v`.
  - Julia tests: `julia --project=julia_engine --startup-file=no
    julia_engine/test/<file>.jl`
  - Benchmark: `julia_engine/bench/bench_sparse.jl`

---

## Suggested reading order
1. **Maths path:** `Quat.jl`, then `Constraints.jl`, then `_solve_plan!` in
   `Engine.jl`, then `LinearSolvers.jl`, then `_analyze_plan!`.
2. **Software path:** `main.py` `MainWindow` (skim the menus), then
   `application_controller.py`, then `solve_scheduler.py`, then
   `kinematics/solver.py`, then `prepared.py`, then `julia_client.py`, then
   `Server.jl`.
3. **Where the two meet:** `prepared._make_plan`, which builds the row and
   column layout, and `Engine.evaluate_plan!` plus `assemble_*`, which consume
   it.
