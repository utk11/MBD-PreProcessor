# Dynamics design (phase 1)

Goal: interactive forward dynamics for the same mechanisms the kinematic
solver handles (closed loops, redundant constraints). The design should
extend to contact later without a rewrite. Decided 2026-12-15.

## Coordinates and data
- **Maximal (Cartesian) coordinates, as in kinematics.** Each movable body has:
  - position x (its centre of mass)
  - rotation R ∈ SO(3)
  - linear velocity v
  - world-frame angular velocity ω

  This matches the kinematic increment convention (`p ← p + δp`,
  `R ← exp([δω]ₓ)R`), so **the constraint Jacobian G is exactly the
  kinematic J**. The same per-joint ForwardDiff blocks and the same sparsity
  pattern are reused.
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
3. Integrate: x ← x + h v⁺, R ← exp([h ω⁺]ₓ) R, re-orthonormalize.
4. **Position post-stabilization:** run Gauss-Newton steps on the joint
   residual until max|r| < tol. This reuses the existing allocation-free
   evaluate, assemble and linear path, with a mass-weighted minimum-norm
   correction (`Δq = −M⁻¹Gᵀ(GM⁻¹Gᵀ+εD)⁻¹ r`).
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
