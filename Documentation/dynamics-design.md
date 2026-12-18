# Dynamics design (phase 1)

Goal: interactive forward dynamics for the same mechanisms the kinematic
solver handles (closed loops, redundant constraints). The design should
extend to contact later without a rewrite. Decided 2026-12-15.

## Coordinates and data
- **Maximal (Cartesian) coordinates, as in kinematics.** Each movable body has:
  - position x (its centre of mass)
  - unit quaternion orientation q = (w, x, y, z) ∈ ℝ⁴, |q| = 1
  - linear velocity v
  - world-frame (spatial) angular velocity ω

  Velocity variables remain 6-DOF `u = [v; ω]` per body (keeping the 6×6
  block-diagonal mass matrix). Quaternion rates satisfy
  `q̇ = ½ (0, ω) ⊗ q = H(q) ω`, so each 6×7 coordinate Jacobian block
  `J = [∂r/∂p, ∂r/∂q]` maps to the 6×6 velocity Jacobian block
  `G = [∂r/∂p, (∂r/∂q) H(q)]` (`quat_block_to_vel`). Because `qᵀ H(q) = 0`,
  the unit-norm constraint is automatically satisfied at the velocity level and
  is not included in the Schur complement.
- **Mass properties:**
  - Mass m = ρ·V.
  - Body-frame inertia I_b = ρ·I_unit. `RigidBody.inertia_tensor` is per unit
    density, about the centre of mass, in world axes at the reference pose.
    Body frames are world-aligned at reference, so it is also the body-frame
    tensor.
  - World inertia I_w = R I_b Rᵀ.
  - ρ comes from an optional per-body `density` (kg/m³). The default is 7850
    (steel), configurable.
- **Ground and locked bodies:** they have infinite mass, are excluded from the
  unknowns (same plans and columns as kinematics), and have zero velocity.

## Equations
Newton-Euler, block-diagonal mass matrix M = diag(m I₃, I_w) per body:

    M u̇ = f_ext(q, u) + Gᵀ λ,   G u = 0   (velocity-level constraints)

Here u = [v; ω] for each body, and f_ext includes:
- gravity m·g, with g configurable and defaulting to (0, 0, −9.81)
- the explicit gyroscopic torque −ω × (I_w ω)
- user `Force`s and `Torque`s applied at their frames, constant in world
  direction
- optional linear and angular damping

## Time stepping
Velocity-level semi-implicit (symplectic) Euler, with post-stabilization.
For each step of size h:
1. Unconstrained velocity: u* = u + h M⁻¹ f_ext.
2. **Velocity projection**, an impulse solve:

       (G M⁻¹ Gᵀ + εD) Λ = −G u*,   u⁺ = u* + M⁻¹ Gᵀ Λ

   D = diag(G M⁻¹ Gᵀ) and ε ≈ 1e-10. This small relative regularization makes
   the system symmetric positive definite even with the padded, rank-deficient
   joint rows and redundant joints, so a Cholesky factorization always applies.
   The pattern of G M⁻¹ Gᵀ is fixed per topology, so the sparse path reuses a
   fixed pattern and the CHOLMOD symbolic factorization, as the LM solver does.
3. Integrate: `x ← x + h v⁺`, `q ← normalize(q + h H(q) ω⁺)` (no `exp` or SVD).
4. **Position post-stabilization (SHAKE):** run mass-weighted Gauss-Newton steps
   on the joint residual until `max|r| < tol` (`Δu_pos = −M⁻¹Gᵀ(GM⁻¹Gᵀ+εD)⁻¹ r`),
   updating `x ← x + Δp` and `q ← normalize(q + H(q) Δθ)`.
5. **Velocity re-projection** at the corrected configuration (step 2 with
   u* = u⁺). This keeps G u = 0 exactly at the new q.

Why this scheme:
- It's first order but symplectic-like, so energy drift stays bounded for
  conservative systems.
- It's robust at large interactive time steps.
- Step 2 is the same structure a velocity-level contact solver needs: contacts
  become extra rows in G, with λ ≥ 0 and friction-cone limits.

A higher-order or implicit integrator (generalized-α, implicit gyroscopic) is a
later option behind the same interface.

## Interfaces
- **Julia** (`julia_engine/src/Dynamics.jl`): `DynamicsStateJL` (u per slot,
  time), `DynamicsParamsJL` (mass, I_b per slot, g, loads, damping, ε, tol),
  and `step_dynamics!(model, ws, dyn, h, nsteps)`. Its result holds poses,
  velocities, energies (kinetic, gravitational potential, external work),
  constraint drift before and after projection, and phase timings.
  Allocation-free after warmup.
- **Server ops:** `dyn_init` (mass properties, loads, gravity, initial
  velocities), `dyn_step` (h, nsteps, return_every), `dyn_get_state`,
  `dyn_set_state`, `dyn_release`.
- **Python** (`core/dynamics/`): a `DynamicsSession` that mirrors
  `KinematicSolver`. It reuses the prepared model upload, gathers mass from
  `RigidBody`, and returns a `DynamicsReport`.

## Out of scope for phase 1
- GUI play/pause and time controls
- mouse spring dragging during simulation
- motors (velocity and position motors become constraint rows; torque motors
  become force pairs)
- contact
- implicit integrators

## Validation targets
- **Physical pendulum:** the small-angle period matches 2π√(I_pivot/(m g d))
  within 0.5%.
- **Energy:** conservative double pendulum and four-bar, no damping, 10 s at
  h = 1 ms: relative energy drift < 1% and no secular growth.
- **Constraint drift:** max|r| < 1e-8 and max|Gu| < 1e-9 after each step.
- **Redundancy:** a body held by duplicate joints, or a parallelogram
  four-bar, runs without factorization failure.
- **Free body:** no constraints and no gravity. Linear momentum is conserved
  exactly, and angular momentum within the explicit-gyroscopic error.

---

## Force elements

Compliant force elements — translational spring-dampers (**TSDA**), torsional
spring-dampers (**RSDA**), and 6-DOF **bushings** — act between two bodies
`body1` and `body2` (either may be ground `-1` or locked; at least one must be
movable). Each element owns two body-local attachment markers `(a_i, Q_i)`
captured from world frames at creation time, matching joint markers:

    x_i = p_i + R_i a_i,    R_{m,i} = R_i Q_i,    r_i = R_i a_i

When a model has no force elements, the solver skips the force-element path
entirely and produces bit-identical results to the Phase 1 scheme above.

### Element constitutive laws
1. **TSDA (point-to-point spring-damper):**
   With $L = \|x_2 - x_1\|$, $e = (x_2 - x_1)/L$, and
   $\dot{L} = e \cdot (\dot{x}_2 - \dot{x}_1)$:

       f = k (L - L_0) + c L̇ + f_0

   Force on body 2 at $x_2$ is $-f e$; on body 1 at $x_1$ is $+f e$. For
   $L < 10^{-9}$, force and Jacobian contributions are zeroed. The 1-row
   deflection Jacobian is
   $J_{e,1} = [-e^T,\; -(r_1 \times e)^T]$,
   $J_{e,2} = [e^T,\; (r_2 \times e)^T]$.

2. **RSDA (torsional spring-damper):**
   Given a marker-local axis $a_{\text{loc}}$ (world axis $a_w = R_{m1} a_{\text{loc}}$)
   and right-handed perpendicular basis $(e_1, e_2, a_{\text{loc}})$ in marker 1,
   the wrapped relative angle $\theta_w \in (-\pi, \pi]$ is computed from
   $R_{\text{rel}} = R_{m1}^T R_{m2}$ via the swing-invariant twist formula
   $\theta_w = \operatorname{atan2}(e_2 \cdot R_{\text{rel}} e_1 - e_1 \cdot R_{\text{rel}} e_2,\; e_1 \cdot R_{\text{rel}} e_1 + e_2 \cdot R_{\text{rel}} e_2)$
   and **unwrapped across steps** using a per-element turn counter
   `(turns, prev_angle)` stored in `DynamicsStateJL` (exposed in
   `dyn_get_state` / `dyn_set_state`). With $\dot{\theta} = a_w \cdot (\omega_2 - \omega_1)$:

       τ = k (θ - θ_0) + c θ̇ + τ_0

   Torque on body 2 is $-\tau a_w$ and on body 1 is $+\tau a_w$, with Jacobian
   $J_{e,1} = [0,\; -a_w^T]$, $J_{e,2} = [0,\; a_w^T]$.

3. **Bushing (6-DOF):**
   Expressed in marker 1's frame `q_m1 = q_1 ⊗ m1_q`, with `r_{12} = x_2 - p_1`
   and `q_rel = conj(q_m1) ⊗ q_m2 = (w_rel, v_rel)` (canonicalized to `w_rel ≥ 0`):

       d = rotate(conj(q_m1), x_2 - x_1),
       φ = 2 atan2(‖v_rel‖, w_rel) (v_rel / ‖v_rel‖)
       ḋ = rotate(conj(q_m1), (v_2 + ω_2 × r_2) - (v_1 + ω_1 × r_{12}))
       ω_rel = rotate(conj(q_m1), ω_2 - ω_1)

   With diagonal 3-vector stiffness/damping $K_t, C_t, K_r, C_r$ and optional
   preloads $F_0, T_0$:
   - Force on body 2 at $x_2$: $-R_{m1}(K_t d + C_t \dot{d} + F_0)$
   - Torque on body 2: $-R_{m1}(K_r \phi + C_r \omega_{\text{rel}} + T_0)$
   - Equal and opposite force on body 1 applied at $x_2$ (moment arm $r_{12} = x_2 - p_1$)
     and opposite torque, preserving angular momentum and matching the exact
     6-row Jacobian $J_e = [J_{e,1},\; J_{e,2}]$.

### Linearly-implicit step (Step 1b) and operator split
CAD bodies can be light and bushings stiff ($\omega h \gg 1$), so explicit
spring integration is unstable. When force elements are present, Step 1 is
replaced by a linearly-implicit solve using the SPD tangent approximations
$K \approx -\sum J_e^T K_e J_e$ and $C \approx -\sum J_e^T C_e J_e$ (dropping
geometric-stiffness terms). Positions still advance with $u^+$ in Step 3
(symplectic Euler) for every body, so bodies and forces not touched by an
element integrate exactly as without elements. Each spring mode acts at
$q_n + h(\beta\,\Delta u + (\beta - \gamma) u_n)$ and each damper at $u^+$:

    (M + h Σ J_e^T C_e J_e + Σ β_e h² J_e^T K_e J_e) Δu
        = h (f_ext + f_el(q_n, u_n) − Σ (β_e − γ_e) h J_e^T K_e J_e u_n)

    u* = u_n + Δu,   β = θ,   γ = θ (2 − 2θ)

For one linear mode with $\alpha = \omega h$ the per-step energy factor is
$(1 + \gamma \alpha^2)/(1 + \beta \alpha^2)$: exactly 1 at $\theta = 1/2$
(conservative and unconditionally stable; an unresolved mode beats inside a
bounded envelope instead of growing), strictly dissipative for
$\theta > 1/2$, and Baraff–Witkin backward Euler at $\theta = 1$. Dampers are
always backward Euler, so they are unconditionally dissipative.

**Per-mode θ.** A conservative scheme cannot let physical damping remove a mode
the step does not resolve: at $\omega h = 200$ the $\beta h^2 k$ term outweighs
$h c$ by orders of magnitude. So θ is chosen per element mode each step from
$\alpha_e = h \sqrt{k_e / m_{\text{eff}}}$, with $m_{\text{eff}}^{-1} = J_e M^{-1} J_e^T$
(per bushing axis): the user's `implicit_theta` (default 1/2) when
$\alpha_e \le 1$, ramping linearly to 1 at $\alpha_e = 4$. Resolved springs keep
their energy; stiff bushings settle like soft constraints.

An earlier variant integrated positions with $(1-\theta) u_n + \theta u^+$. It made
an isolated spring exact but changed the integrator for every other body: with
an inert ($k = c = 0$) element present, a gravity pendulum gained 14.5% energy in
20 s at $h = 1$ ms. Test (j) guards against this.

- **Linear solver:** $A$ is $6n \times 6n$ SPD and block-sparse across all
  movable bodies (diagonal $6 \times 6$ mass + element blocks and off-diagonal
  $6 \times 6$ blocks for elements linking two movable bodies, including across
  separate kinematic components). Its sparsity pattern is fixed for a model +
  element set: dense LAPACK Cholesky when `linear_solver = "dense"`, sparse
  CHOLMOD (one-time AMD + symbolic analysis, zero-allocation numeric refactor
  and solve each step) when `linear_solver = "sparse"`.
- **Operator split:** Step 1+1b solves the compliant dynamics globally with $A$,
  while Steps 2–5 remain unchanged and enforce the hard joint constraints per
  connected component using the mass matrix $M$. The joint impulse therefore
  does not see element stiffness within a step (first-order splitting error,
  no effect on stability).

### Energy accounting and element outputs
- `element_energy`: sum of element potential energies
  $\frac{1}{2} k (L - L_0)^2$, $\frac{1}{2} k (\theta - \theta_0)^2$, and
  $\frac{1}{2} d^T K_t d + \frac{1}{2} \phi^T K_r \phi$.
- `dissipated_energy`: accumulated damper work $\sum h \cdot P_{\text{damp}}$
  evaluated with end-of-step velocities ($c \dot{L}^2$, $c \dot{\theta}^2$,
  $\dot{d}^T C_t \dot{d} + \omega_{\text{rel}}^T C_r \omega_{\text{rel}}$, plus
  global linear/angular damping when active).
- The energy balance quantity is
  $\text{KE} + \text{PE}_{\text{gravity}} + \text{element\_energy} + \text{dissipated\_energy} - \text{external\_work}$.
- Each result/snapshot reports per-element deflections ($L - L_0$,
  $\theta - \theta_0$, or $d$ and $\phi$), force/torque magnitudes, and energy.
