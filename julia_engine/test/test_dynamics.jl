using Test
using LinearAlgebra
using StaticArrays
using Statistics
using Printf

if !@isdefined(Quat)
    include(joinpath(@__DIR__, "..", "src", "Quat.jl"))
end
using .Quat
if !@isdefined(Constraints)
    include(joinpath(@__DIR__, "..", "src", "Constraints.jl"))
end
using .Constraints
if !@isdefined(LinearSolvers)
    include(joinpath(@__DIR__, "..", "src", "LinearSolvers.jl"))
end
using .LinearSolvers
if !@isdefined(Engine)
    include(joinpath(@__DIR__, "..", "src", "Engine.jl"))
end
using .Engine
if !@isdefined(Dynamics)
    include(joinpath(@__DIR__, "..", "src", "Dynamics.jl"))
end
using .Dynamics
if !@isdefined(make_fourbar_chain_model)
    include(joinpath(@__DIR__, "..", "bench", "chain_models.jl"))
end

BLAS.set_num_threads(1)

# ---------------------------------------------------------------------------
# Helpers to build test mechanisms
# ---------------------------------------------------------------------------

"""Uniform rectangular box inertia tensor about COM (kg*m^2)."""
function box_inertia(m::Float64, lx::Float64, ly::Float64, lz::Float64)::SMatrix{3,3,Float64,9}
    ixx = m * (ly^2 + lz^2) / 12.0
    iyy = m * (lx^2 + lz^2) / 12.0
    izz = m * (lx^2 + ly^2) / 12.0
    return SMatrix{3,3,Float64,9}(Diagonal(SVector(ixx, iyy, izz)))
end

"""
Physical pendulum: uniform box of size (lx, ly, lz) hanging along -Z from pivot
at (0, 0, 0) about horizontal axis +Y. COM is at (0, 0, -lz/2) at theta = 0.
If `duplicate_joint=true`, adds a second identical revolute joint for redundancy testing.
"""
function make_box_pendulum(lz::Float64=1.0; duplicate_joint::Bool=false)::PreparedModelJL
    axY = SVector(0.0, 1.0, 0.0)
    d = 0.5 * lz
    if !duplicate_joint
        plan = ComponentPlanJL(
            [1], ["hinge"], [1], [2], [0], [5], reshape([-1, 0], 1, 2), 5, 7,
        )
        return PreparedModelJL(
            2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [5],
            [zero(SVector{3,Float64})], [SVector(0.0, 0.0, d)],
            [QUAT_ID], [QUAT_ID], [axY], [plan], plan,
        )
    else
        plan = ComponentPlanJL(
            [1, 2], ["hinge1", "hinge2"], [1], [2], [0, 5], [5, 5],
            [-1 0; -1 0], 10, 7,
        )
        return PreparedModelJL(
            2, 2, [1], Dict(1 => 2), [1, 1], [2, 2], [JT_REVOLUTE, JT_REVOLUTE], [5, 5],
            [zero(SVector{3,Float64}), zero(SVector{3,Float64})],
            [SVector(0.0, 0.0, d), SVector(0.0, 0.0, d)],
            [QUAT_ID, QUAT_ID], [QUAT_ID, QUAT_ID], [axY, axY], [plan], plan,
        )
    end
end

function set_pendulum_angle!(ws::WorkspaceJL, lz::Float64, theta::Float64)
    q = qfrom_axis_angle(SVector(0.0, 1.0, 0.0), theta)
    ws.origin[1] = zero(SVector{3,Float64})
    ws.quat[1] = QUAT_ID
    ws.origin[2] = qrotate(q, SVector(0.0, 0.0, -0.5 * lz))
    ws.quat[2] = q
end

"""Double pendulum: two rods of length L=1m hanging along -Z, hinged about +Y."""
function make_double_pendulum()::PreparedModelJL
    axY = SVector(0.0, 1.0, 0.0)
    plan = ComponentPlanJL(
        [1, 2], ["J1", "J2"],
        [1, 2], [2, 3],
        [0, 5], [5, 5],
        [-1 0; 0 7], 10, 14,
    )
    return PreparedModelJL(
        3, 2, [1, 2], Dict(1 => 2, 2 => 3),
        [1, 2], [2, 3], [JT_REVOLUTE, JT_REVOLUTE], [5, 5],
        [SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, -0.5)],
        [SVector(0.0, 0.0, 0.5), SVector(0.0, 0.0, 0.5)],
        [QUAT_ID, QUAT_ID], [QUAT_ID, QUAT_ID], [axY, axY],
        [plan], plan,
    )
end

function set_double_pendulum!(ws::WorkspaceJL, th1::Float64, th2::Float64)
    q1 = qfrom_axis_angle(SVector(0.0, 1.0, 0.0), th1)
    q2 = qfrom_axis_angle(SVector(0.0, 1.0, 0.0), th2)
    ws.origin[1] = zero(SVector{3,Float64})
    ws.quat[1] = QUAT_ID
    ws.origin[2] = qrotate(q1, SVector(0.0, 0.0, -0.5))
    ws.quat[2] = q1
    elbow = qrotate(q1, SVector(0.0, 0.0, -1.0))
    ws.origin[3] = elbow + qrotate(q2, SVector(0.0, 0.0, -0.5))
    ws.quat[3] = q2
end

"""Single free body (no joints, no constraints)."""
function make_free_body_model()::PreparedModelJL
    plan = ComponentPlanJL(
        Int[], String[], [1], [2], Int[], Int[], Matrix{Int}(undef, 0, 2), 0, 7,
    )
    return PreparedModelJL(
        2, 0, [1], Dict(1 => 2),
        Int[], Int[], Int32[], Int[],
        SVector{3,Float64}[], SVector{3,Float64}[],
        SVector{4,Float64}[], SVector{4,Float64}[],
        SVector{3,Float64}[],
        ComponentPlanJL[], plan,
    )
end

function _reset_vels!(dyn::DynamicsWorkspaceJL)
    z3 = zero(SVector{3,Float64})
    fill!(dyn.state.v, z3)
    fill!(dyn.state.omega, z3)
    dyn.state.t = 0.0
    dyn.state.external_work = 0.0
end

# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

@testset "Forward Dynamics Phase 1 Tests" begin

    @testset "(a) Physical pendulum small-angle period within 0.5%" begin
        lx, ly, lz = 0.06, 0.08, 1.0
        rho = 7850.0
        m_body = rho * lx * ly * lz
        Ib = box_inertia(m_body, lx, ly, lz)
        g_mag = 9.81
        d = 0.5 * lz
        I_pivot = Ib[2, 2] + m_body * d^2
        T_exact = 2.0 * pi * sqrt(I_pivot / (m_body * g_mag * d))

        model = make_box_pendulum(lz)
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        params = make_dynamics_params(model, [0.0, m_body], [I3, Ib]; gravity=SVector(0.0, 0.0, -g_mag))
        dyn = make_dynamics(model, params)

        theta0 = deg2rad(2.0)
        set_pendulum_angle!(ws, lz, theta0)
        _reset_vels!(dyn)

        h = 1e-3
        # Measure upward zero crossings of COM x-coordinate over 10 seconds
        crossings = Float64[]
        prev_x = ws.origin[2][1]
        prev_t = 0.0
        max_r = 0.0
        max_gu = 0.0
        for _ in 1:10000
            res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test res.finite && !res.failed
            max_r = max(max_r, res.max_pos_drift_after)
            max_gu = max(max_gu, res.max_vel_drift_after)
            cur_x = ws.origin[2][1]
            cur_t = res.t
            if prev_x < 0.0 && cur_x >= 0.0
                # Linear interpolation of crossing time
                frac = -prev_x / (cur_x - prev_x)
                push!(crossings, prev_t + frac * (cur_t - prev_t))
            end
            prev_x = cur_x
            prev_t = cur_t
        end

        @test length(crossings) >= 4
        periods = diff(crossings)
        T_meas = mean(periods)
        rel_err = abs(T_meas - T_exact) / T_exact
        @info @sprintf("(a) Pendulum period: exact=%.6f s, meas=%.6f s, rel_err=%.4f%%, max|r|=%.2e, max|Gu|=%.2e",
                       T_exact, T_meas, rel_err * 100, max_r, max_gu)
        @test rel_err < 0.005
        @test max_r < 1e-8
        @test max_gu < 1e-9
    end

    @testset "(b) & (c) Double pendulum: 10 s at h=1 ms energy & drift bounds" begin
        model = make_double_pendulum()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m1, m2 = 1.5, 1.0
        Ib1 = box_inertia(m1, 0.08, 0.08, 1.0)
        Ib2 = box_inertia(m2, 0.08, 0.08, 1.0)
        params = make_dynamics_params(model, [0.0, m1, m2], [I3, Ib1, Ib2]; gravity=SVector(0.0, 0.0, -9.81))
        dyn = make_dynamics(model, params)

        set_double_pendulum!(ws, deg2rad(45.0), deg2rad(75.0))
        _reset_vels!(dyn)
        ke0, pe0 = compute_energies(ws, dyn)
        E0 = ke0 + pe0
        # Available mechanical energy above lowest equilibrium (z1=-0.5, z2=-1.5)
        pe_min = -9.81 * (m1 * 0.5 + m2 * 1.5)
        E_scale = max(abs(E0 - pe_min), abs(E0), 1.0)

        h = 1e-3
        E_samples = Float64[]
        max_r = 0.0
        max_gu = 0.0
        for s in 1:1000
            res = step_dynamics!(model, ws, dyn, h, 10; linear_solver="dense")
            @test res.finite && !res.failed
            @test res.max_pos_drift_after < 1e-8
            @test res.max_vel_drift_after < 1e-9
            max_r = max(max_r, res.max_pos_drift_after)
            max_gu = max(max_gu, res.max_vel_drift_after)
            push!(E_samples, res.kinetic_energy + res.potential_energy)
        end

        E_min, E_max = extrema(E_samples)
        rel_drift = (E_max - E_min) / E_scale
        mean_first = mean(E_samples[1:100])
        mean_last = mean(E_samples[901:1000])
        sec_drift = abs(mean_last - mean_first) / E_scale
        @info @sprintf("(b) Double pendulum 10s: rel_drift=%.4f%%, |E_last-E_first|/E_scale=%.4f%%, max|r|=%.2e, max|Gu|=%.2e",
                       rel_drift * 100, sec_drift * 100, max_r, max_gu)
        @test rel_drift < 0.01
        @test sec_drift < 0.005
        @test max_r < 1e-8
        @test max_gu < 1e-9
    end

    @testset "(b), (c) & (d) Parallelogram four-bar closed loop (redundant): 10 s at h=1 ms" begin
        model = make_fourbar_chain_model(1)
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        Ib = box_inertia(2.0, 0.1, 1.0, 0.1)
        params = make_dynamics_params(
            model, [0.0, 2.0, 2.0, 2.0], [I3, Ib, Ib, Ib];
            gravity=SVector(0.0, -9.81, 0.0),
        )
        dyn = make_dynamics(model, params)

        # Hanging below pivots with initial 35 deg offset
        set_chain_pose!(ws, 1, pi - deg2rad(35.0))
        _reset_vels!(dyn)
        ke0, pe0 = compute_energies(ws, dyn)
        E0 = ke0 + pe0
        pe_min = -9.81 * (2.0 * 0.5 + 2.0 * 1.0 + 2.0 * 0.5)
        E_scale = max(abs(E0 - pe_min), abs(E0), 1.0)

        h = 1e-3
        E_samples = Float64[]
        max_r = 0.0
        max_gu = 0.0
        total_lfails = 0
        for s in 1:1000
            res = step_dynamics!(model, ws, dyn, h, 10; linear_solver="dense")
            @test res.finite && !res.failed
            @test res.linear_failures == 0
            @test res.max_pos_drift_after < 1e-8
            @test res.max_vel_drift_after < 1e-9
            max_r = max(max_r, res.max_pos_drift_after)
            max_gu = max(max_gu, res.max_vel_drift_after)
            total_lfails += res.linear_failures
            push!(E_samples, res.kinetic_energy + res.potential_energy)
        end

        E_min, E_max = extrema(E_samples)
        rel_drift = (E_max - E_min) / E_scale
        mean_first = mean(E_samples[1:100])
        mean_last = mean(E_samples[901:1000])
        sec_drift = abs(mean_last - mean_first) / E_scale
        @info @sprintf("(b/d) Parallelogram four-bar 10s: rel_drift=%.4f%%, |E_last-E_first|/E_scale=%.4f%%, max|r|=%.2e, max|Gu|=%.2e, lfails=%d",
                       rel_drift * 100, sec_drift * 100, max_r, max_gu, total_lfails)
        @test total_lfails == 0
        @test rel_drift < 0.01
        @test sec_drift < 0.005
        @test max_r < 1e-8
        @test max_gu < 1e-9
    end

    @testset "(d) Redundant duplicate revolute joints on single pendulum" begin
        lz = 1.0
        m_body = 3.0
        Ib = box_inertia(m_body, 0.1, 0.1, lz)
        I3 = SMatrix{3,3,Float64,9}(I)
        model = make_box_pendulum(lz; duplicate_joint=true)
        ws = make_workspace(model)
        params = make_dynamics_params(model, [0.0, m_body], [I3, Ib]; gravity=SVector(0.0, 0.0, -9.81))
        dyn = make_dynamics(model, params)

        for solver in ("dense", "sparse")
            set_pendulum_angle!(ws, lz, deg2rad(30.0))
            _reset_vels!(dyn)
            ke0, pe0 = compute_energies(ws, dyn)
            E0 = ke0 + pe0
            pe_min = -9.81 * m_body * 0.5
            E_scale = max(abs(E0 - pe_min), 1.0)

            E_samples = Float64[]
            max_r = 0.0
            max_gu = 0.0
            for _ in 1:1000
                res = step_dynamics!(model, ws, dyn, 1e-3, 10; linear_solver=solver)
                @test res.finite && !res.failed
                @test res.linear_failures == 0
                @test res.max_pos_drift_after < 1e-8
                @test res.max_vel_drift_after < 1e-9
                max_r = max(max_r, res.max_pos_drift_after)
                max_gu = max(max_gu, res.max_vel_drift_after)
                push!(E_samples, res.kinetic_energy + res.potential_energy)
            end
            rel_drift = (maximum(E_samples) - minimum(E_samples)) / E_scale
            sec_drift = abs(mean(E_samples[901:1000]) - mean(E_samples[1:100])) / E_scale
            @info @sprintf("(d) Duplicate-revolute pendulum (%s) 10s: rel_drift=%.4f%%, sec=%.4f%%, max|r|=%.2e, max|Gu|=%.2e",
                           solver, rel_drift * 100, sec_drift * 100, max_r, max_gu)
            @test rel_drift < 0.01
            @test sec_drift < 0.005
        end
    end

    @testset "(e) Free body: no gravity, no constraints, momentum conservation" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m_body = 2.5
        # Asymmetric box so gyroscopic torque -w x (Iw w) is non-trivial
        Ib = box_inertia(m_body, 0.3, 0.6, 1.0)
        params = make_dynamics_params(model, [0.0, m_body], [I3, Ib]; gravity=SVector(0.0, 0.0, 0.0))
        dyn = make_dynamics(model, params)

        ws.origin[1] = zero(SVector{3,Float64})
        ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(0.1, -0.2, 0.3)
        ws.quat[2] = qfrom_rotvec(SVector(0.2, -0.3, 0.4))
        _reset_vels!(dyn)
        v0 = SVector(1.2, -0.7, 0.5)
        w0 = SVector(1.5, 0.8, -0.6)
        dyn.state.v[2] = v0
        dyn.state.omega[2] = w0

        p0 = m_body * v0
        R0 = quat_to_mat(ws.quat[2])
        Iw0 = R0 * Ib * transpose(R0)
        L0 = Iw0 * w0

        h = 1e-3
        res = step_dynamics!(model, ws, dyn, h, 2000; linear_solver="dense")
        @test res.finite && !res.failed

        p_end = m_body * dyn.state.v[2]
        R_end = quat_to_mat(ws.quat[2])
        Iw_end = R_end * Ib * transpose(R_end)
        L_end = Iw_end * dyn.state.omega[2]

        p_rel_err = norm(p_end - p0) / norm(p0)
        L_rel_err = norm(L_end - L0) / norm(L0)
        # Position must equal x0 + v0 * t to machine precision
        pos_err = norm(ws.origin[2] - (SVector(0.1, -0.2, 0.3) + v0 * res.t))
        @info @sprintf("(e) Free body 2s: lin_mom_rel_err=%.2e, ang_mom_rel_err=%.2e, pos_err=%.2e",
                       p_rel_err, L_rel_err, pos_err)
        @test p_rel_err < 1e-12
        @test pos_err < 1e-12
        # Explicit gyroscopic error is O(h) over 2s
        @test L_rel_err < 5e-3
    end

    @testset "(f) Dense vs sparse trajectory agreement (< 1e-9 over 1 s)" begin
        model = make_fourbar_chain_model(3)
        I3 = SMatrix{3,3,Float64,9}(I)
        n_slots = model.n_slots
        masses = fill(1.5, n_slots); masses[1] = 0.0
        Ib = box_inertia(1.5, 0.1, 1.0, 0.1)
        Ibs = fill(Ib, n_slots); Ibs[1] = I3
        params = make_dynamics_params(model, masses, Ibs; gravity=SVector(0.0, -9.81, 0.0))

        ws_d = make_workspace(model)
        ws_s = make_workspace(model)
        dyn_d = make_dynamics(model, params)
        dyn_s = make_dynamics(model, params)

        set_chain_pose!(ws_d, 3, pi - 0.4)
        set_chain_pose!(ws_s, 3, pi - 0.4)
        _reset_vels!(dyn_d)
        _reset_vels!(dyn_s)

        res_d = step_dynamics!(model, ws_d, dyn_d, 1e-3, 1000; linear_solver="dense")
        res_s = step_dynamics!(model, ws_s, dyn_s, 1e-3, 1000; linear_solver="sparse")
        @test res_d.finite && !res_d.failed
        @test res_s.finite && !res_s.failed

        max_pos_diff = 0.0
        max_rot_diff = 0.0
        max_vel_diff = 0.0
        for s in dyn_d.all_movable_slots
            max_pos_diff = max(max_pos_diff, norm(ws_d.origin[s] - ws_s.origin[s]))
            max_rot_diff = max(max_rot_diff, norm(quat_to_mat(ws_d.quat[s]) - quat_to_mat(ws_s.quat[s])))
            max_vel_diff = max(max_vel_diff, norm(dyn_d.state.v[s] - dyn_s.state.v[s]))
            max_vel_diff = max(max_vel_diff, norm(dyn_d.state.omega[s] - dyn_s.state.omega[s]))
        end
        @info @sprintf("(f) Dense vs sparse (K=3 chain, 1 s): max_pos_diff=%.2e, max_rot_diff=%.2e, max_vel_diff=%.2e",
                       max_pos_diff, max_rot_diff, max_vel_diff)
        @test max_pos_diff < 1e-9
        @test max_rot_diff < 1e-9
        @test max_vel_diff < 1e-9
    end

    @testset "(g) Zero steady-state allocations (dense and sparse)" begin
        model = make_fourbar_chain_model(5)
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        n_slots = model.n_slots
        masses = fill(1.0, n_slots); masses[1] = 0.0
        Ib = box_inertia(1.0, 0.1, 1.0, 0.1)
        Ibs = fill(Ib, n_slots); Ibs[1] = I3
        params = make_dynamics_params(model, masses, Ibs; gravity=SVector(0.0, -9.81, 0.0))
        dyn = make_dynamics(model, params)

        for solver in ("dense", "sparse")
            # Warmup twice (builds dense/sparse Schur cache and compiles)
            for _ in 1:2
                set_chain_pose!(ws, 5, pi - 0.3)
                _reset_vels!(dyn)
                step_dynamics!(model, ws, dyn, 1e-3, 5; linear_solver=solver, trace_enabled=false)
                step_dynamics!(model, ws, dyn, 1e-3, 5; linear_solver=solver, trace_enabled=true)
            end
            set_chain_pose!(ws, 5, pi - 0.3)
            _reset_vels!(dyn)
            bytes_notrace = @allocated step_dynamics!(model, ws, dyn, 1e-3, 10; linear_solver=solver, trace_enabled=false)
            bytes_trace = @allocated step_dynamics!(model, ws, dyn, 1e-3, 10; linear_solver=solver, trace_enabled=true)
            @info @sprintf("(g) Allocations K=5 (%s, 10 substeps): trace=false -> %d B, trace=true -> %d B",
                           solver, bytes_notrace, bytes_trace)
            @test bytes_notrace == 0
            @test bytes_trace == 0
        end
    end

    @testset "External forces, torques, and damping" begin
        # Free body pushed off-COM by a constant world force: check linear & angular acceleration
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m_body = 2.0
        Ib = SMatrix{3,3,Float64,9}(Diagonal(SVector(0.5, 0.5, 0.5)))
        ef = ExternalForceJL(2, SVector(4.0, 0.0, 0.0), SVector(0.0, 0.5, 0.0))
        et = ExternalTorqueJL(2, SVector(0.0, 0.0, 1.0))
        params = make_dynamics_params(
            model, [0.0, m_body], [I3, Ib];
            gravity=SVector(0.0, 0.0, 0.0),
            forces=[ef], torques=[et],
        )
        dyn = make_dynamics(model, params)
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = zero(SVector{3,Float64}); ws.quat[2] = QUAT_ID
        _reset_vels!(dyn)

        h = 1e-3
        res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
        # a = F/m = (2, 0, 0) -> v = (2h, 0, 0)
        @test isapprox(dyn.state.v[2], SVector(2.0 * h, 0.0, 0.0); atol=1e-14)
        # tau = r x F + tau_ext = (0, 0.5, 0) x (4, 0, 0) + (0, 0, 1) = (0, 0, -2 + 1) = (0, 0, -1)
        # alpha = I^-1 tau = (0, 0, -2) -> omega = (0, 0, -2h)
        @test isapprox(dyn.state.omega[2], SVector(0.0, 0.0, -2.0 * h); atol=1e-14)
        @test res.external_work > 0.0

        # Damping reduces total energy monotonically
        model_p = make_box_pendulum(1.0)
        ws_p = make_workspace(model_p)
        params_damp = make_dynamics_params(
            model_p, [0.0, 2.0], [I3, box_inertia(2.0, 0.1, 0.1, 1.0)];
            gravity=SVector(0.0, 0.0, -9.81),
            linear_damping=0.5, angular_damping=0.5,
        )
        dyn_damp = make_dynamics(model_p, params_damp)
        set_pendulum_angle!(ws_p, 1.0, deg2rad(30.0))
        _reset_vels!(dyn_damp)
        ke0, pe0 = compute_energies(ws_p, dyn_damp)
        res_damp = step_dynamics!(model_p, ws_p, dyn_damp, 1e-3, 1000; linear_solver="dense")
        @test (res_damp.kinetic_energy + res_damp.potential_energy) < (ke0 + pe0) - 0.1
    end

    @testset "(h) DISTANCE joint simple pendulum period (< 0.5%)" begin
        # Massless rod of length L = 1.0 m from ground origin to point-mass body COM
        L = 1.0
        g_mag = 9.81
        axZ = SVector(0.0, 0.0, 1.0)
        plan = ComponentPlanJL([1], ["rod"], [1], [2], [0], [1], reshape([-1, 0], 1, 2), 1, 7)
        model = PreparedModelJL(
            2, 1, [1], Dict(1 => 2), [1], [2], [JT_DISTANCE], [1],
            [zero(SVector{3,Float64})], [zero(SVector{3,Float64})],
            [QUAT_ID], [QUAT_ID], [axZ], [plan], plan, [L],
        )
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        I_bob = SMatrix{3,3,Float64,9}(Diagonal(SVector(1e-4, 1e-4, 1e-4)))
        params = make_dynamics_params(
            model, [0.0, 1.0], [I3, I_bob];
            gravity=SVector(0.0, 0.0, -g_mag),
        )
        dyn = make_dynamics(model, params)

        theta0 = 0.05
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(L * sin(theta0), 0.0, -L * cos(theta0)); ws.quat[2] = QUAT_ID
        _reset_vels!(dyn)

        # Measure full period from downward-to-negative zero crossings of x
        h = 1e-3
        crossings = Float64[]
        prev_x = ws.origin[2][1]
        prev_t = 0.0
        max_drift = 0.0
        for _ in 1:4500
            r = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test r.finite && !r.failed
            max_drift = max(max_drift, r.max_pos_drift_after)
            cur_x = ws.origin[2][1]
            cur_t = dyn.state.t
            if prev_x > 0.0 && cur_x <= 0.0
                # Linear interpolation of crossing time
                t_cross = prev_t + (prev_x / (prev_x - cur_x)) * (cur_t - prev_t)
                push!(crossings, t_cross)
            end
            prev_x = cur_x
            prev_t = cur_t
            length(crossings) >= 2 && break
        end
        @test length(crossings) >= 2
        T_sim = crossings[2] - crossings[1]
        T_exact = 2.0 * pi * sqrt(L / g_mag) * (1.0 + theta0^2 / 16.0)
        rel_err = abs(T_sim - T_exact) / T_exact
        @info @sprintf("(h) DISTANCE pendulum: T_sim=%.5f s, T_exact=%.5f s, rel_err=%.4f%%, max_drift=%.2e",
                       T_sim, T_exact, 100.0 * rel_err, max_drift)
        @test rel_err < 0.005
        @test max_drift < 1e-9

        # Zero allocations in steady state for DISTANCE dynamics (dense & sparse)
        for solver in ("dense", "sparse")
            for _ in 1:2
                ws.origin[2] = SVector(L * sin(theta0), 0.0, -L * cos(theta0)); ws.quat[2] = QUAT_ID
                _reset_vels!(dyn)
                step_dynamics!(model, ws, dyn, h, 3; linear_solver=solver)
            end
            ws.origin[2] = SVector(L * sin(theta0), 0.0, -L * cos(theta0)); ws.quat[2] = QUAT_ID
            _reset_vels!(dyn)
            bytes = @allocated step_dynamics!(model, ws, dyn, h, 5; linear_solver=solver)
            @test bytes == 0
        end
    end
end
