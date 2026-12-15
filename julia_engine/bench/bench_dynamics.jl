using LinearAlgebra
using Printf
using Statistics
using StaticArrays

include(joinpath(@__DIR__, "..", "src", "SO3.jl"))
using .SO3
include(joinpath(@__DIR__, "..", "src", "Constraints.jl"))
using .Constraints
include(joinpath(@__DIR__, "..", "src", "LinearSolvers.jl"))
using .LinearSolvers
include(joinpath(@__DIR__, "..", "src", "Engine.jl"))
using .Engine
include(joinpath(@__DIR__, "..", "src", "Dynamics.jl"))
using .Dynamics

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "chain_models.jl"))

function p95(xs::Vector{Float64})
    s = sort(xs)
    idx = clamp(ceil(Int, 0.95 * length(s)), 1, length(s))
    return s[idx]
end

function bench_case(K::Int; h::Float64=1e-3, nsub::Int=10, n_trials::Int=15, with_bushings::Bool=false)
    model = make_fourbar_chain_model(K)
    ws = make_workspace(model)
    n_slots = model.n_slots
    I3 = SMatrix{3,3,Float64,9}(I)
    masses = fill(1.5, n_slots); masses[1] = 0.0
    Ib = SMatrix{3,3,Float64,9}(Diagonal(SVector(
        1.5 * (1.0^2 + 0.1^2) / 12.0,
        1.5 * (0.1^2 + 0.1^2) / 12.0,
        1.5 * (0.1^2 + 1.0^2) / 12.0,
    )))
    Ibs = fill(Ib, n_slots); Ibs[1] = I3

    elements = ForceElementJL[]
    if with_bushings
        set_chain_pose!(ws, K, pi - 0.35)
        for s in 2:(n_slots - 1)
            s1, s2 = s, s + 1
            mid = 0.5 * (ws.origin[s1] + ws.origin[s2])
            m1_o = transpose(ws.rotation[s1]) * (mid - ws.origin[s1])
            m1_R = transpose(ws.rotation[s1])
            m2_o = transpose(ws.rotation[s2]) * (mid - ws.origin[s2])
            m2_R = transpose(ws.rotation[s2])
            push!(elements, make_bushing(
                s1, s2, m1_o, m2_o, m1_R, m2_R;
                kt=SVector(1e4, 1e4, 1e4), ct=SVector(10.0, 10.0, 10.0),
                kr=SVector(100.0, 100.0, 100.0), cr=SVector(1.0, 1.0, 1.0),
            ))
        end
    end

    params = make_dynamics_params(
        model, masses, Ibs;
        gravity=SVector(0.0, -9.81, 0.0),
        force_elements=elements,
        implicit_theta=0.5,
    )
    dyn = make_dynamics(model, params)

    ncols = model.analysis_plan.ncols
    nrows = model.analysis_plan.n_residual_rows
    tag = with_bushings ? ", bushings=$(length(elements))" : ""
    @printf("\n=== Chain K=%d (bodies=%d, joints=%d%s, nrows=%d, ncols=%d, h=%.0fms, nsteps=%d) ===\n",
            K, 3 * K, model.n_joints, tag, nrows, ncols, h * 1e3, nsub)
    @printf("%-8s %10s %10s %10s %10s %10s %8s\n",
            "solver", "ms/step", "p95_ms/st", "alloc_B", "max|r|", "max|Gu|", "ok")

    z3 = zero(SVector{3,Float64})
    for solver in ("dense", "sparse")
        # Warmup twice
        for _ in 1:2
            set_chain_pose!(ws, K, pi - 0.35)
            fill!(dyn.state.v, z3)
            fill!(dyn.state.omega, z3)
            dyn.state.t = 0.0
            dyn.state.dissipated_energy = 0.0
            step_dynamics!(model, ws, dyn, h, nsub; linear_solver=solver, trace_enabled=false)
        end

        set_chain_pose!(ws, K, pi - 0.35)
        fill!(dyn.state.v, z3)
        fill!(dyn.state.omega, z3)
        dyn.state.t = 0.0
        dyn.state.dissipated_energy = 0.0

        trials = K >= 100 && solver == "dense" ? 5 : n_trials
        step_ms = Float64[]
        allocs = Int[]
        max_r = 0.0
        max_gu = 0.0
        ok_all = true
        for _ in 1:trials
            res_ref = Ref{DynamicsResultJL}()
            t0 = time_ns()
            bytes = @allocated begin
                res_ref[] = step_dynamics!(model, ws, dyn, h, nsub; linear_solver=solver, trace_enabled=false)
            end
            dt_ms = (time_ns() - t0) * 1e-6 / nsub
            r = res_ref[]
            push!(step_ms, dt_ms)
            push!(allocs, bytes)
            max_r = max(max_r, r.max_pos_drift_after)
            max_gu = max(max_gu, r.max_vel_drift_after)
            ok_all = ok_all && r.finite && !r.failed && r.linear_failures == 0
        end
        @printf("%-8s %10.4f %10.4f %10d %10.2e %10.2e %8s\n",
                solver, median(step_ms), p95(step_ms), Int(median(allocs)),
                max_r, max_gu, string(ok_all))
    end
end

function main()
    println("Julia version: ", VERSION)
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Model family:  coupled planar 4-bar chain (3K bodies, 5K-1 revolute joints, gravity=(0,-9.81,0))")
    for K in (5, 25, 100)
        bench_case(K; with_bushings=false)
    end
    for K in (25, 100)
        bench_case(K; with_bushings=true)
    end
end

main()
