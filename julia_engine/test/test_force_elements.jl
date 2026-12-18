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

function box_inertia(m::Float64, lx::Float64, ly::Float64, lz::Float64)::SMatrix{3,3,Float64,9}
    ixx = m * (ly^2 + lz^2) / 12.0
    iyy = m * (lx^2 + lz^2) / 12.0
    izz = m * (lx^2 + ly^2) / 12.0
    return SMatrix{3,3,Float64,9}(Diagonal(SVector(ixx, iyy, izz)))
end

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

function make_box_pendulum(lz::Float64=1.0)::PreparedModelJL
    axY = SVector(0.0, 1.0, 0.0)
    d = 0.5 * lz
    plan = ComponentPlanJL(
        [1], ["hinge"], [1], [2], [0], [5], reshape([-1, 0], 1, 2), 5, 7,
    )
    return PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [5],
        [zero(SVector{3,Float64})], [SVector(0.0, 0.0, d)],
        [QUAT_ID], [QUAT_ID], [axY], [plan], plan,
    )
end

function set_pendulum_angle!(ws::WorkspaceJL, lz::Float64, theta::Float64)
    q = qfrom_axis_angle(SVector(0.0, 1.0, 0.0), theta)
    ws.origin[1] = zero(SVector{3,Float64})
    ws.quat[1] = QUAT_ID
    ws.origin[2] = qrotate(q, SVector(0.0, 0.0, -0.5 * lz))
    ws.quat[2] = q
end

function _reset_dyn!(dyn::DynamicsWorkspaceJL)
    z3 = zero(SVector{3,Float64})
    fill!(dyn.state.v, z3)
    fill!(dyn.state.omega, z3)
    dyn.state.t = 0.0
    dyn.state.external_work = 0.0
    dyn.state.dissipated_energy = 0.0
    fill!(dyn.state.rsda_turns, 0)
    fill!(dyn.state.rsda_prev_angle, NaN)
end

"""Measure average period from upward crossings of a scalar signal `xs` sampled at times `ts` around `mid`."""
function measure_period_upward(ts::Vector{Float64}, xs::Vector{Float64}, mid::Float64=0.0)::Float64
    crossings = Float64[]
    for i in 2:length(xs)
        y0 = xs[i - 1] - mid
        y1 = xs[i] - mid
        if y0 < 0.0 && y1 >= 0.0
            frac = -y0 / (y1 - y0)
            push!(crossings, ts[i - 1] + frac * (ts[i] - ts[i - 1]))
        end
    end
    @assert length(crossings) >= 2 "Not enough crossings ($(length(crossings))) to measure period"
    return mean(diff(crossings))
end

"""Build a planar four-bar where joint 4 (R1 <-> ground) is replaced by a bushing."""
function make_fourbar_with_bushing_model()::PreparedModelJL
    axZ = SVector(0.0, 0.0, 1.0)
    # 3 movable links (slots 2=L, 3=T, 4=R), 3 hard revolute joints:
    # 1: ground <-> L at (0,0,0)
    # 2: L <-> T at (0,1,0)
    # 3: T <-> R at (1,1,0)
    # (Joint 4: R <-> ground at (1,0,0) is omitted here and replaced by a bushing!)
    slot1 = [1, 2, 3]
    slot2 = [2, 3, 4]
    jtype = fill(JT_REVOLUTE, 3)
    nrows = fill(5, 3)
    m1_o = [SVector(0.0, 0.0, 0.0), SVector(0.0, 0.5, 0.0), SVector(0.5, 0.0, 0.0)]
    m2_o = [SVector(0.0, -0.5, 0.0), SVector(-0.5, 0.0, 0.0), SVector(0.0, 0.5, 0.0)]
    m1_q = fill(QUAT_ID, 3)
    m2_q = fill(QUAT_ID, 3)
    axes = fill(axZ, 3)
    scatter = [-1 0; 0 7; 7 14]
    plan = ComponentPlanJL(
        [1, 2, 3], ["L_gnd", "L_T", "T_R"],
        [1, 2, 3], [2, 3, 4],
        [0, 5, 10], [5, 5, 5],
        scatter, 15, 21,
    )
    return PreparedModelJL(
        4, 3, [1, 2, 3], Dict(1 => 2, 2 => 3, 3 => 4),
        slot1, slot2, jtype, nrows, m1_o, m2_o, m1_q, m2_q, axes,
        [plan], plan,
    )
end

@testset "Force Elements Tests" begin

    @testset "(a) TSDA undamped oscillator: period & 50-period energy (theta=0.5, wh=0.05)" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m = 2.0
        k = 200.0
        omega = sqrt(k / m)  # 10 rad/s
        h = 0.05 / omega     # 5 ms, omega * h = 0.05
        T_exact = 2.0 * pi / omega
        L0 = 1.0
        x0 = 1.2  # 0.2 m stretch

        tsda = make_tsda(1, 2, SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0);
                         k=k, c=0.0, free_length=L0, preload=0.0)
        Ib = box_inertia(m, 0.2, 0.2, 0.2)
        params = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, 0.0),
            force_elements=[tsda],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(x0, 0.0, 0.0);    ws.quat[2] = QUAT_ID
        _reset_dyn!(dyn)

        ke0, _ = compute_energies(ws, dyn)
        el0 = compute_element_energy(ws, dyn)
        E0 = ke0 + el0

        nsteps = ceil(Int, 50.0 * T_exact / h)
        ts = Vector{Float64}(undef, nsteps + 1)
        xs = Vector{Float64}(undef, nsteps + 1)
        ts[1] = 0.0
        xs[1] = ws.origin[2][1]
        max_rel_e_err = 0.0
        Es = Vector{Float64}(undef, nsteps)
        for i in 1:nsteps
            res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test res.finite && !res.failed
            ts[i + 1] = res.t
            xs[i + 1] = ws.origin[2][1]
            E = res.kinetic_energy + res.element_energy
            Es[i] = E
            max_rel_e_err = max(max_rel_e_err, abs(E - E0) / E0)
        end
        # Symplectic-Euler-type positions: energy wobbles by O(w h) but must not drift.
        nper = ceil(Int, 5.0 * T_exact / h)
        secular = abs(mean(Es[end-nper+1:end]) - mean(Es[1:nper])) / E0
        @info @sprintf("(a) secular energy change first vs last 5 periods = %.2e", secular)
        @test secular < 1e-3
        T_meas = measure_period_upward(ts, xs, L0)
        period_err = abs(T_meas - T_exact) / T_exact
        @info @sprintf("(a) TSDA 50-period: T_exact=%.6f s, T_meas=%.6f s, period_err=%.4f%%, max_rel_E_err=%.2e",
                       T_exact, T_meas, period_err * 100, max_rel_e_err)
        @test period_err < 0.005
        @test max_rel_e_err < 0.03
    end

    @testset "(b) TSDA damped oscillator: zeta=0.05 logarithmic decrement within 3%" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m = 2.0
        k = 200.0
        zeta_true = 0.05
        c = 2.0 * zeta_true * sqrt(k * m)
        omega = sqrt(k / m)
        h = 1e-3
        L0 = 1.0

        tsda = make_tsda(1, 2, zero(SVector{3,Float64}), zero(SVector{3,Float64});
                         k=k, c=c, free_length=L0, preload=0.0)
        params = make_dynamics_params(
            model, [0.0, m], [I3, box_inertia(m, 0.2, 0.2, 0.2)];
            gravity=SVector(0.0, 0.0, 0.0),
            force_elements=[tsda],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(L0 + 0.2, 0.0, 0.0); ws.quat[2] = QUAT_ID
        _reset_dyn!(dyn)

        nsteps = 6000
        xs = Vector{Float64}(undef, nsteps + 1)
        xs[1] = ws.origin[2][1] - L0
        for i in 1:nsteps
            res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test res.finite && !res.failed
            xs[i + 1] = ws.origin[2][1] - L0
        end

        # Find positive local maxima
        peaks = Float64[]
        for i in 2:(length(xs) - 1)
            if xs[i] > xs[i - 1] && xs[i] >= xs[i + 1] && xs[i] > 0.0
                push!(peaks, xs[i])
            end
        end
        @test length(peaks) >= 5
        n_cycles = min(length(peaks) - 1, 6)
        delta = log(peaks[1] / peaks[1 + n_cycles]) / n_cycles
        zeta_meas = delta / sqrt(4.0 * pi^2 + delta^2)
        rel_err = abs(zeta_meas - zeta_true) / zeta_true
        @info @sprintf("(b) TSDA damping: zeta_true=%.5f, zeta_meas=%.5f, rel_err=%.4f%% (n_cycles=%d)",
                       zeta_true, zeta_meas, rel_err * 100, n_cycles)
        @test rel_err < 0.03
    end

    @testset "(c) Stiff TSDA: wh=200 with theta=0.5 and theta=1 over 1000 steps" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m = 1.0
        omega = 2.0e5
        k = m * omega^2  # 4e10 N/m
        h = 1e-3         # omega * h = 200
        L0 = 1.0

        tsda = make_tsda(1, 2, zero(SVector{3,Float64}), zero(SVector{3,Float64});
                         k=k, c=0.0, free_length=L0, preload=0.0)
        Ib = box_inertia(m, 0.2, 0.2, 0.2)

        for theta in (0.5, 1.0)
            params = make_dynamics_params(
                model, [0.0, m], [I3, Ib];
                gravity=SVector(0.0, 0.0, 0.0),
                force_elements=[tsda],
                implicit_theta=theta,
            )
            dyn = make_dynamics(model, params)
            ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
            ws.origin[2] = SVector(L0 + 1e-3, 0.0, 0.0); ws.quat[2] = QUAT_ID
            _reset_dyn!(dyn)

            ke0, _ = compute_energies(ws, dyn)
            E0 = ke0 + compute_element_energy(ws, dyn)
            max_excess_rel = -Inf
            E_end = E0
            ok_all = true
            for _ in 1:1000
                res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
                ok_all = ok_all && res.finite && !res.failed
                E = res.kinetic_energy + res.element_energy
                max_excess_rel = max(max_excess_rel, (E - E0) / E0)
                E_end = E
            end
            @info @sprintf("(c) Stiff TSDA wh=200 (theta=%.1f): ok=%s, max_excess_rel=%.2e, E_end/E0=%.6f",
                           theta, string(ok_all), max_excess_rel, E_end / E0)
            @test ok_all
            # theta = 0.5 conserves a modified energy: for an unresolved mode (w h = 200)
            # the plain energy beats between 0 and 4 beta / (4 beta - 1) = 2 x E0 but
            # never grows beyond it. theta = 1 dissipates monotonically.
            if theta == 0.5
                @test max_excess_rel < 1.0 + 1e-6
            else
                @test max_excess_rel <= 1e-12
            end
        end
    end

    @testset "(c2) Stiff TSDA with physical damping settles (w h = 200, zeta = 0.05, theta = 0.5)" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m = 1.0; omega = 2.0e5; k = m * omega^2; c = 2 * 0.05 * m * omega; h = 1e-3; L0 = 1.0
        tsda = make_tsda(1, 2, zero(SVector{3,Float64}), zero(SVector{3,Float64}); k=k, c=c, free_length=L0)
        params = make_dynamics_params(model, [0.0, m], [I3, box_inertia(m, 0.2, 0.2, 0.2)];
            gravity=SVector(0.0, 0.0, 0.0), force_elements=[tsda], implicit_theta=0.5)
        dyn = make_dynamics(model, params)
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(L0 + 1e-3, 0.0, 0.0); ws.quat[2] = QUAT_ID
        _reset_dyn!(dyn)
        ke0, _ = compute_energies(ws, dyn); E0 = ke0 + compute_element_energy(ws, dyn)
        E = E0
        for _ in 1:100
            res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test res.finite && !res.failed
            E = res.kinetic_energy + res.element_energy
            @test E <= E0 * (1 + 1e-9)
        end
        @info @sprintf("(c2) stiff damped TSDA after 100 steps: E/E0 = %.3e", E / E0)
        @test E / E0 < 1e-6
    end

    @testset "(d) RSDA on revolute pendulum: period & 3-turn continuous unwrapping" begin
        lz = 1.0
        m = 2.0
        Ib = box_inertia(m, 0.1, 0.1, lz)
        d = 0.5 * lz
        I_pivot = Ib[2, 2] + m * d^2
        k_rot = 25.0
        T_exact = 2.0 * pi * sqrt(I_pivot / k_rot)

        I3 = SMatrix{3,3,Float64,9}(I)
        axY = SVector(0.0, 1.0, 0.0)
        model = make_box_pendulum(lz)
        ws = make_workspace(model)

        # Part 1: Period test (no gravity)
        rsda = make_rsda(1, 2, zero(SVector{3,Float64}), SVector(0.0, 0.0, d), QUAT_ID, QUAT_ID;
                         axis_local=axY, k=k_rot, c=0.0, free_angle=0.0, preload=0.0)
        params = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, 0.0),
            force_elements=[rsda],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        set_pendulum_angle!(ws, lz, deg2rad(15.0))
        _reset_dyn!(dyn)

        h = 1e-3
        nsteps = 5000
        ts = Vector{Float64}(undef, nsteps + 1)
        ths = Vector{Float64}(undef, nsteps + 1)
        ts[1] = 0.0
        ths[1] = deg2rad(15.0)
        for i in 1:nsteps
            res = step_dynamics!(model, ws, dyn, h, 1; linear_solver="dense")
            @test res.finite && !res.failed
            ts[i + 1] = res.t
            ths[i + 1] = res.element_outputs[1].deflection_scalar
        end
        T_meas = measure_period_upward(ts, ths, 0.0)
        rel_err = abs(T_meas - T_exact) / T_exact
        @info @sprintf("(d1) RSDA pendulum period: T_exact=%.6f s, T_meas=%.6f s, rel_err=%.4f%%",
                       T_exact, T_meas, rel_err * 100)
        @test rel_err < 0.005

        # Part 2: Weak RSDA with initial spin winding > 3 full turns (> 6*pi)
        k_weak = 0.05
        rsda_weak = make_rsda(1, 2, zero(SVector{3,Float64}), SVector(0.0, 0.0, d), QUAT_ID, QUAT_ID;
                              axis_local=axY, k=k_weak, c=0.0, free_angle=0.0, preload=0.0)
        params_w = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, 0.0),
            force_elements=[rsda_weak],
            implicit_theta=0.5,
        )
        dyn_w = make_dynamics(model, params_w)
        set_pendulum_angle!(ws, lz, 0.0)
        _reset_dyn!(dyn_w)
        # Initial angular velocity about +Y: w0 = 20 rad/s (KE = 0.5*I*400 >> 0.5*k*(6pi)^2 = 8.88 J)
        w0 = 20.0
        dyn_w.state.omega[2] = SVector(0.0, w0, 0.0)
        dyn_w.state.v[2] = cross(dyn_w.state.omega[2], ws.origin[2])
        init_rsda_unwrap!(ws, dyn_w)

        prev_th = 0.0
        max_jump = 0.0
        max_th = 0.0
        tau_at_2pi = 0.0
        tau_at_4pi = 0.0
        tau_at_6pi = 0.0
        for _ in 1:1500  # 1.5 s -> ~30 rad > 4.7 turns
            res = step_dynamics!(model, ws, dyn_w, 1e-3, 1; linear_solver="dense")
            @test res.finite && !res.failed
            eo = res.element_outputs[1]
            th = eo.deflection_scalar
            tau = eo.torque_magnitude
            max_jump = max(max_jump, abs(th - prev_th))
            if prev_th < 2 * pi && th >= 2 * pi
                tau_at_2pi = tau
            end
            if prev_th < 4 * pi && th >= 4 * pi
                tau_at_4pi = tau
            end
            if prev_th < 6 * pi && th >= 6 * pi
                tau_at_6pi = tau
            end
            prev_th = th
            max_th = max(max_th, th)
        end
        @info @sprintf("(d2) RSDA multi-turn unwrap: max_theta=%.2f rad (%.2f turns), max_step_jump=%.4f rad, tau@(2pi,4pi,6pi)=(%.3f, %.3f, %.3f) N*m",
                       max_th, max_th / (2 * pi), max_jump, tau_at_2pi, tau_at_4pi, tau_at_6pi)
        @test max_th > 6.0 * pi
        @test max_jump < 0.05  # continuous, no 2pi jumps
        @test tau_at_6pi > tau_at_4pi > tau_at_2pi > k_weak * pi
        @test isapprox(tau_at_6pi, k_weak * 6.0 * pi; rtol=0.02)
    end

    @testset "(e) Bushing only (no joints): static deflection & 3-axis rotational frequencies" begin
        model = make_free_body_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        m = 3.0
        g_mag = 9.81
        Ib = box_inertia(m, 0.3, 0.5, 0.8)  # distinct principal inertias!

        # Part 1: Static deflection under gravity with damping
        kt = SVector(5000.0, 5000.0, 2000.0)
        ct = SVector(200.0, 200.0, 200.0)
        kr = SVector(500.0, 500.0, 500.0)
        cr = SVector(20.0, 20.0, 20.0)
        bush = make_bushing(1, 2, zero(SVector{3,Float64}), zero(SVector{3,Float64}), QUAT_ID, QUAT_ID;
                            kt=kt, ct=ct, kr=kr, cr=cr)
        params = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, -g_mag),
            force_elements=[bush],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
        ws.origin[2] = zero(SVector{3,Float64}); ws.quat[2] = QUAT_ID
        _reset_dyn!(dyn)

        res = step_dynamics!(model, ws, dyn, 1e-3, 3000; linear_solver="dense")
        @test res.finite && !res.failed
        dz_exact = -m * g_mag / kt[3]
        dz_meas = ws.origin[2][3]
        static_err = abs(dz_meas - dz_exact) / abs(dz_exact)
        @info @sprintf("(e1) Bushing static deflection: exact=%.6f m, meas=%.6f m, rel_err=%.4f%%",
                       dz_exact, dz_meas, static_err * 100)
        @test static_err < 0.005

        # Part 2: Rotational frequencies about X, Y, Z (no gravity, no damping)
        kr2 = SVector(40.0, 60.0, 80.0)
        bush_nd = make_bushing(1, 2, zero(SVector{3,Float64}), zero(SVector{3,Float64}), QUAT_ID, QUAT_ID;
                               kt=kt, ct=zero(SVector{3,Float64}), kr=kr2, cr=zero(SVector{3,Float64}))
        params_nd = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, 0.0),
            force_elements=[bush_nd],
            implicit_theta=0.5,
        )
        dyn_nd = make_dynamics(model, params_nd)
        axis_names = ("X", "Y", "Z")
        for ax in 1:3
            ws.origin[1] = zero(SVector{3,Float64}); ws.quat[1] = QUAT_ID
            ws.origin[2] = zero(SVector{3,Float64})
            ang = 0.02  # small rotation
            rot_vec = SVector(ax == 1 ? ang : 0.0, ax == 2 ? ang : 0.0, ax == 3 ? ang : 0.0)
            ws.quat[2] = qfrom_rotvec(rot_vec)
            _reset_dyn!(dyn_nd)

            w_exact = sqrt(kr2[ax] / Ib[ax, ax])
            T_exact = 2.0 * pi / w_exact
            h = 5e-4
            nsteps = ceil(Int, 5.0 * T_exact / h)
            ts = Vector{Float64}(undef, nsteps + 1)
            phis = Vector{Float64}(undef, nsteps + 1)
            ts[1] = 0.0
            phis[1] = ang
            for i in 1:nsteps
                r = step_dynamics!(model, ws, dyn_nd, h, 1; linear_solver="dense")
                @test r.finite && !r.failed
                ts[i + 1] = r.t
                phis[i + 1] = r.element_outputs[1].deflection_rot[ax]
            end
            T_meas = measure_period_upward(ts, phis, 0.0)
            w_meas = 2.0 * pi / T_meas
            freq_err = abs(w_meas - w_exact) / w_exact
            @info @sprintf("(e2) Bushing rot freq %s: exact=%.4f rad/s, meas=%.4f rad/s, rel_err=%.4f%%",
                           axis_names[ax], w_exact, w_meas, freq_err * 100)
            @test freq_err < 0.01
        end
    end

    @testset "(f) Four-bar with one revolute replaced by stiff bushing under gravity (h=1ms, 2s)" begin
        model = make_fourbar_with_bushing_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        Ib = box_inertia(2.0, 0.1, 1.0, 0.1)

        # Bushing replaces joint 4 (R <-> ground at (1, 0, 0)):
        # On R (slot 4), local attachment is (0, -0.5, 0); on ground (slot 1), (1, 0, 0).
        # At pose theta = pi - 0.5, R is rotated by theta, so marker1 on ground has R = I3
        # and marker2 on R has local orientation matching ground at theta = 0 (or at initial pose).
        # Let's capture marker1/marker2 at the initial pose (theta0 = pi - 0.4) so bushing starts unstressed!
        theta0 = pi - 0.4
        set_chain_pose!(ws, 1, theta0)
        # World frame at joint 4 is at (1, 0, 0), identity orientation
        p_j4 = SVector(1.0, 0.0, 0.0)
        m1_o = p_j4
        m1_q = QUAT_ID
        m2_o = qrotate_inv(ws.quat[4], p_j4 - ws.origin[4])
        m2_q = qconj(ws.quat[4])

        bush = make_bushing(
            1, 4, m1_o, m2_o, m1_q, m2_q;
            kt=SVector(1e6, 1e6, 1e6),
            ct=SVector(1e2, 1e2, 1e2),
            kr=SVector(1e3, 1e3, 1e3),
            cr=SVector(1.0, 1.0, 1.0),
        )
        params = make_dynamics_params(
            model, [0.0, 2.0, 2.0, 2.0], [I3, Ib, Ib, Ib];
            gravity=SVector(0.0, -9.81, 0.0),
            force_elements=[bush],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        _reset_dyn!(dyn)

        max_r = 0.0
        max_gu = 0.0
        total_lfails = 0
        ok_all = true
        for _ in 1:2000
            res = step_dynamics!(model, ws, dyn, 1e-3, 1; linear_solver="dense")
            ok_all = ok_all && res.finite && !res.failed
            total_lfails += res.linear_failures
            max_r = max(max_r, res.max_pos_drift_after)
            max_gu = max(max_gu, res.max_vel_drift_after)
            @test res.max_pos_drift_after < 1e-8
        end
        @info @sprintf("(f) Four-bar + stiff bushing 2s: ok=%s, lfails=%d, max|r|=%.2e, max|Gu|=%.2e",
                       string(ok_all), total_lfails, max_r, max_gu)
        @test ok_all
        @test total_lfails == 0
        @test max_r < 1e-8
    end

    @testset "(g) Energy balance with damping: TSDA + gravity pendulum over 5 s (< 1%)" begin
        lz = 1.0
        m = 2.0
        Ib = box_inertia(m, 0.1, 0.1, lz)
        I3 = SMatrix{3,3,Float64,9}(I)
        model = make_box_pendulum(lz)
        ws = make_workspace(model)

        # TSDA from ground point (0.8, 0, -0.5) to pendulum COM (local [0,0,0])
        tsda = make_tsda(1, 2, SVector(0.8, 0.0, -0.5), SVector(0.0, 0.0, 0.0);
                         k=40.0, c=3.0, free_length=0.8, preload=0.0)
        params = make_dynamics_params(
            model, [0.0, m], [I3, Ib];
            gravity=SVector(0.0, 0.0, -9.81),
            force_elements=[tsda],
            implicit_theta=0.5,
        )
        dyn = make_dynamics(model, params)
        set_pendulum_angle!(ws, lz, deg2rad(40.0))
        _reset_dyn!(dyn)

        ke0, pe0 = compute_energies(ws, dyn)
        el0 = compute_element_energy(ws, dyn)
        E0 = ke0 + pe0 + el0
        # Reference scale: initial mechanical energy relative to lowest equilibrium (theta=0)
        pe_ref = -9.81 * m * 0.5
        E_scale = max(abs(E0 - pe_ref), abs(E0), 1.0)

        max_balance_err = 0.0
        final_diss = 0.0
        for _ in 1:5000
            res = step_dynamics!(model, ws, dyn, 1e-3, 1; linear_solver="dense")
            @test res.finite && !res.failed
            E_bal = res.kinetic_energy + res.potential_energy + res.element_energy + res.dissipated_energy - res.external_work
            max_balance_err = max(max_balance_err, abs(E_bal - E0) / E_scale)
            final_diss = res.dissipated_energy
        end
        @info @sprintf("(g) TSDA + gravity pendulum 5s: max_balance_err=%.4f%%, dissipated=%.4f J, E_scale=%.4f J",
                       max_balance_err * 100, final_diss, E_scale)
        @test final_diss > 0.5  # confirm damper actually dissipated significant energy
        @test max_balance_err < 0.01
    end

    @testset "(h) Dense vs sparse with elements (< 1e-9 over 1 s) & 0 steady-state allocations" begin
        K = 3
        model = make_fourbar_chain_model(K)
        I3 = SMatrix{3,3,Float64,9}(I)
        n_slots = model.n_slots
        masses = fill(1.5, n_slots); masses[1] = 0.0
        Ib = box_inertia(1.5, 0.1, 1.0, 0.1)
        Ibs = fill(Ib, n_slots); Ibs[1] = I3

        # Capture bushing markers at the initial pose so they start aligned (not twisted ~180 deg)
        ws_init = make_workspace(model)
        set_chain_pose!(ws_init, K, pi - 0.35)
        b23_m1q = qconj(ws_init.quat[2])
        b23_m2q = qconj(ws_init.quat[3])
        b45_m1q = qconj(ws_init.quat[4])
        b45_m2q = qconj(ws_init.quat[5])

        # Add a mix of TSDA, RSDA, and Bushing elements across consecutive links and ground
        elements = ForceElementJL[
            make_tsda(1, 2, SVector(0.5, 0.0, 0.0), SVector(0.0, 0.25, 0.0); k=500.0, c=5.0, free_length=0.5),
            make_rsda(1, 2, zero(SVector{3,Float64}), SVector(0.0, -0.5, 0.0), QUAT_ID, b23_m1q;
                      axis_local=SVector(0.0, 0.0, 1.0), k=20.0, c=0.5),
            make_bushing(2, 3, SVector(0.0, 0.5, 0.0), SVector(-0.5, 0.0, 0.0), b23_m1q, b23_m2q;
                         kt=SVector(1e4, 1e4, 1e4), ct=SVector(10.0, 10.0, 10.0),
                         kr=SVector(50.0, 50.0, 50.0), cr=SVector(1.0, 1.0, 1.0)),
            make_bushing(4, 5, zero(SVector{3,Float64}), zero(SVector{3,Float64}), b45_m1q, b45_m2q;
                         kt=SVector(5e3, 5e3, 5e3), ct=SVector(5.0, 5.0, 5.0),
                         kr=SVector(25.0, 25.0, 25.0), cr=SVector(0.5, 0.5, 0.5)),
            make_tsda(5, 8, SVector(0.0, 0.2, 0.0), SVector(0.0, 0.2, 0.0); k=300.0, c=2.0, free_length=1.0),
        ]
        params = make_dynamics_params(
            model, masses, Ibs;
            gravity=SVector(0.0, -9.81, 0.0),
            force_elements=elements,
            implicit_theta=0.5,
        )

        ws_d = make_workspace(model); ws_s = make_workspace(model)
        dyn_d = make_dynamics(model, params); dyn_s = make_dynamics(model, params)
        set_chain_pose!(ws_d, K, pi - 0.35); set_chain_pose!(ws_s, K, pi - 0.35)
        _reset_dyn!(dyn_d); _reset_dyn!(dyn_s)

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
        @info @sprintf("(h1) Dense vs sparse with elements (K=%d, 1s): pos=%.2e, rot=%.2e, vel=%.2e",
                       K, max_pos_diff, max_rot_diff, max_vel_diff)
        @test max_pos_diff < 1e-9
        @test max_rot_diff < 1e-9
        @test max_vel_diff < 1e-9

        # Steady-state allocations test (dense & sparse)
        ws_a = make_workspace(model)
        dyn_a = make_dynamics(model, params)
        for solver in ("dense", "sparse")
            for _ in 1:2
                set_chain_pose!(ws_a, K, pi - 0.35)
                _reset_dyn!(dyn_a)
                step_dynamics!(model, ws_a, dyn_a, 1e-3, 5; linear_solver=solver, trace_enabled=false)
                step_dynamics!(model, ws_a, dyn_a, 1e-3, 5; linear_solver=solver, trace_enabled=true)
            end
            set_chain_pose!(ws_a, K, pi - 0.35)
            _reset_dyn!(dyn_a)
            b_nt = @allocated step_dynamics!(model, ws_a, dyn_a, 1e-3, 10; linear_solver=solver, trace_enabled=false)
            b_tr = @allocated step_dynamics!(model, ws_a, dyn_a, 1e-3, 10; linear_solver=solver, trace_enabled=true)
            @info @sprintf("(h2) Allocations with elements (%s, 10 steps): trace=false -> %d B, trace=true -> %d B",
                           solver, b_nt, b_tr)
            @test b_nt == 0
            @test b_tr == 0
        end
    end

    @testset "(i) No force elements: bit-identical to baseline" begin
        model = make_fourbar_chain_model(2)
        I3 = SMatrix{3,3,Float64,9}(I)
        n_slots = model.n_slots
        masses = fill(1.5, n_slots); masses[1] = 0.0
        Ib = box_inertia(1.5, 0.1, 1.0, 0.1)
        Ibs = fill(Ib, n_slots); Ibs[1] = I3

        params_default = make_dynamics_params(model, masses, Ibs; gravity=SVector(0.0, -9.81, 0.0))
        params_empty = make_dynamics_params(
            model, masses, Ibs;
            gravity=SVector(0.0, -9.81, 0.0),
            force_elements=ForceElementJL[],
            implicit_theta=0.75,  # must be completely ignored when no elements exist!
        )

        ws1 = make_workspace(model); ws2 = make_workspace(model)
        dyn1 = make_dynamics(model, params_default)
        dyn2 = make_dynamics(model, params_empty)
        @test !dyn1.has_elements
        @test !dyn2.has_elements
        @test dyn1.implicit_cache === nothing
        @test dyn2.implicit_cache === nothing

        set_chain_pose!(ws1, 2, pi - 0.35)
        set_chain_pose!(ws2, 2, pi - 0.35)
        _reset_dyn!(dyn1); _reset_dyn!(dyn2)

        r1 = step_dynamics!(model, ws1, dyn1, 1e-3, 500; linear_solver="dense")
        r2 = step_dynamics!(model, ws2, dyn2, 1e-3, 500; linear_solver="dense")
        @test r1.kinetic_energy === r2.kinetic_energy
        @test r1.potential_energy === r2.potential_energy
        @test r1.element_energy === 0.0
        @test r2.element_energy === 0.0
        @test r1.dissipated_energy === 0.0
        @test r2.dissipated_energy === 0.0
        @test r1.max_pos_drift_after === r2.max_pos_drift_after
        @test r1.max_vel_drift_after === r2.max_vel_drift_after
        for s in dyn1.all_movable_slots
            @test ws1.origin[s] === ws2.origin[s]
            @test ws1.quat[s] === ws2.quat[s]
            @test dyn1.state.v[s] === dyn2.state.v[s]
            @test dyn1.state.omega[s] === dyn2.state.omega[s]
        end

        # Also check bit-identity against an explicit single-body free-fall analytical step
        m_free = make_free_body_model()
        ws_f = make_workspace(m_free)
        p_f = make_dynamics_params(m_free, [0.0, 2.0], [I3, box_inertia(2.0, 0.3, 0.4, 0.5)];
                                   gravity=SVector(0.0, 0.0, -9.81))
        d_f = make_dynamics(m_free, p_f)
        ws_f.origin[1] = zero(SVector{3,Float64}); ws_f.quat[1] = QUAT_ID
        ws_f.origin[2] = SVector(0.1, 0.2, 0.3);   ws_f.quat[2] = QUAT_ID
        _reset_dyn!(d_f)
        h = 1e-3
        step_dynamics!(m_free, ws_f, d_f, h, 1; linear_solver="dense")
        # Symplectic Euler: v1 = h * g, x1 = x0 + h * v1 (NOT 0.5*h*v1!)
        v_expected = zero(SVector{3,Float64}) + (h * 0.5) * (2.0 * SVector(0.0, 0.0, -9.81))
        x_expected = SVector(0.1, 0.2, 0.3) + h * v_expected
        @test d_f.state.v[2] === v_expected
        @test ws_f.origin[2] === x_expected
        @info "(i) No-elements bit-identity verified (0 ULP difference, symplectic Euler preserved)."
    end

    @testset "(j) Inert element does not change other bodies' integration (gravity pendulum, 20 s)" begin
        # Regression: an element anywhere must not alter how unrelated explicit forces
        # (gravity through a revolute joint) are integrated; energy must stay bounded.
        function pend_energy(elements, theta)
            lz = 1.0; m = 2.0; Ib = box_inertia(m, 0.1, 0.1, lz); I3 = SMatrix{3,3,Float64,9}(I)
            model = make_box_pendulum(lz); ws = make_workspace(model)
            params = make_dynamics_params(model, [0.0, m], [I3, Ib];
                gravity=SVector(0.0, 0.0, -9.81), force_elements=elements, implicit_theta=theta)
            dyn = make_dynamics(model, params); set_pendulum_angle!(ws, lz, deg2rad(40.0)); _reset_dyn!(dyn)
            es = Float64[]
            for _ in 1:20000
                r = step_dynamics!(model, ws, dyn, 1e-3, 1; linear_solver="dense")
                push!(es, r.kinetic_energy + r.potential_energy + r.element_energy + r.dissipated_energy)
            end
            return es
        end
        base = pend_energy(ForceElementJL[], 0.5)
        for theta in (0.5, 0.75, 1.0)
            inert = [make_tsda(1, 2, SVector(0.8, 0.0, -0.5), SVector(0.0, 0.0, 0.0); k=0.0, c=0.0, free_length=0.8)]
            es = pend_energy(inert, theta)
            @test maximum(abs.(es .- base)) < 1e-9
        end
    end

end
