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

BLAS.set_num_threads(1)

"""
Build a chain of `K` coupled planar four-bar parallelogram loops along +X.
- Each loop `c` (1..K) has 3 movable links:
    L_c (vertical crank at x = c-1, y in [0,1])
    T_c (horizontal coupler at x in [c-1,c], y = 1)
    R_c (vertical rocker at x = c, y in [0,1])
- Loop `c` has 4 revolute joints (axis +Z):
    ground <-> L_c at (c-1, 0, 0)
    L_c    <-> T_c at (c-1, 1, 0)
    T_c    <-> R_c at (c,   1, 0)
    R_c    <-> ground at (c, 0, 0)
- Adjacent loops `c-1` and `c` are coupled by a revolute joint:
    R_{c-1} <-> L_c at (c-1, 0.5, 0)
- Total movable bodies: 3K (ncols = 18K), total joints: 5K - 1 (nrows = 30K - 6).
- All 3K bodies form a single 1-DOF connected component.
"""
function make_fourbar_chain_model(K::Int)::PreparedModelJL
    I3 = SMatrix{3,3,Float64}(I)
    axZ = SVector(0.0, 0.0, 1.0)

    n_bodies = 3 * K
    n_slots = n_bodies + 1  # slot 1 = ground
    body_ids = collect(1:n_bodies)
    slot_of = Dict{Int,Int}(b => b + 1 for b in body_ids)
    movable_slots = [b + 1 for b in body_ids]

    n_joints = 5 * K - 1
    slot1 = Vector{Int}(undef, n_joints)
    slot2 = Vector{Int}(undef, n_joints)
    jtype = fill(JT_REVOLUTE, n_joints)
    nrows = fill(6, n_joints)
    m1_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m2_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m1_R = fill(I3, n_joints)
    m2_R = fill(I3, n_joints)
    axes = fill(axZ, n_joints)
    jnames = Vector{String}(undef, n_joints)
    scatter = Matrix{Int}(undef, n_joints, 2)

    @inline body_col(slot::Int) = slot == 1 ? -1 : 6 * (slot - 2)

    j = 0
    for c in 1:K
        x0 = Float64(c - 1)
        x1 = Float64(c)
        sL = 3 * (c - 1) + 2
        sT = 3 * (c - 1) + 3
        sR = 3 * (c - 1) + 4

        # 1. ground <-> L_c at (x0, 0, 0)
        j += 1
        slot1[j] = 1; slot2[j] = sL
        m1_o[j] = SVector(x0, 0.0, 0.0)
        m2_o[j] = SVector(0.0, -0.5, 0.0)
        jnames[j] = "L$(c)_gnd"
        scatter[j, 1] = body_col(1); scatter[j, 2] = body_col(sL)

        # 2. L_c <-> T_c at (x0, 1, 0)
        j += 1
        slot1[j] = sL; slot2[j] = sT
        m1_o[j] = SVector(0.0, 0.5, 0.0)
        m2_o[j] = SVector(-0.5, 0.0, 0.0)
        jnames[j] = "L$(c)_T$(c)"
        scatter[j, 1] = body_col(sL); scatter[j, 2] = body_col(sT)

        # 3. T_c <-> R_c at (x1, 1, 0)
        j += 1
        slot1[j] = sT; slot2[j] = sR
        m1_o[j] = SVector(0.5, 0.0, 0.0)
        m2_o[j] = SVector(0.0, 0.5, 0.0)
        jnames[j] = "T$(c)_R$(c)"
        scatter[j, 1] = body_col(sT); scatter[j, 2] = body_col(sR)

        # 4. R_c <-> ground at (x1, 0, 0)
        j += 1
        slot1[j] = sR; slot2[j] = 1
        m1_o[j] = SVector(0.0, -0.5, 0.0)
        m2_o[j] = SVector(x1, 0.0, 0.0)
        jnames[j] = "R$(c)_gnd"
        scatter[j, 1] = body_col(sR); scatter[j, 2] = body_col(1)

        # 5. Couple R_{c-1} <-> L_c at (x0, 0.5, 0)
        if c > 1
            sR_prev = 3 * (c - 2) + 4
            j += 1
            slot1[j] = sR_prev; slot2[j] = sL
            m1_o[j] = SVector(0.0, 0.0, 0.0)
            m2_o[j] = SVector(0.0, 0.0, 0.0)
            jnames[j] = "couple_$(c-1)_$(c)"
            scatter[j, 1] = body_col(sR_prev); scatter[j, 2] = body_col(sL)
        end
    end

    row_offset = [6 * (i - 1) for i in 1:n_joints]
    row_counts = fill(6, n_joints)
    plan = ComponentPlanJL(
        collect(1:n_joints), jnames,
        body_ids, movable_slots,
        row_offset, row_counts,
        scatter, 6 * n_joints, 6 * n_bodies,
    )
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of,
        slot1, slot2, jtype, nrows,
        m1_o, m2_o, m1_R, m2_R, axes,
        [plan], plan,
    )
end

"""Set exact feasible chain pose at angle `theta`."""
function set_chain_pose!(ws::WorkspaceJL, K::Int, theta::Float64=0.0)
    I3 = SMatrix{3,3,Float64}(I)
    Rth = exp_so3(SVector(0.0, 0.0, theta))
    s = sin(theta)
    c_th = cos(theta)

    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.rotation[1] = I3
    for c in 1:K
        x0 = Float64(c - 1)
        x1 = Float64(c)
        sL = 3 * (c - 1) + 2
        sT = 3 * (c - 1) + 3
        sR = 3 * (c - 1) + 4

        ws.origin[sL] = SVector(x0 - 0.5 * s, 0.5 * c_th, 0.0)
        ws.rotation[sL] = Rth

        ws.origin[sT] = SVector(x0 + 0.5 - s, c_th, 0.0)
        ws.rotation[sT] = I3

        ws.origin[sR] = SVector(x1 - 0.5 * s, 0.5 * c_th, 0.0)
        ws.rotation[sR] = Rth
    end
end

"""Set deterministic perturbed initial pose around theta = 0."""
function set_perturbed_pose!(ws::WorkspaceJL, K::Int)
    set_chain_pose!(ws, K, 0.0)
    for b in 1:(3 * K)
        slot = b + 1
        dx = 0.03 * sin(1.7 * b)
        dy = 0.03 * cos(2.3 * b)
        dz = 0.01 * sin(3.1 * b)
        wx = 0.02 * cos(1.3 * b)
        wy = 0.02 * sin(2.9 * b)
        wz = 0.08 * sin(0.9 * b)
        ws.origin[slot] = ws.origin[slot] + SVector(dx, dy, dz)
        ws.rotation[slot] = ws.rotation[slot] * exp_so3(SVector(wx, wy, wz))
    end
end

function p95(xs::Vector{Float64})
    s = sort(xs)
    idx = clamp(ceil(Int, 0.95 * length(s)), 1, length(s))
    return s[idx]
end

function bench_case(K::Int; dense_col_limit::Int=1500)
    model = make_fourbar_chain_model(K)
    ws = make_workspace(model)
    ncols = model.analysis_plan.ncols
    nrows = model.analysis_plan.n_residual_rows
    drag_body = 3 * K  # last rocker in the chain
    drag_slot = model.slot_of[drag_body]
    I3 = SMatrix{3,3,Float64}(I)

    n_asm = K <= 25 ? 11 : 7
    n_drag = K <= 25 ? 25 : 15

    @printf("\n=== Chain K=%d (bodies=%d, joints=%d, nrows=%d, ncols=%d) ===\n",
            K, 3 * K, model.n_joints, nrows, ncols)
    @printf("%-8s %-10s %10s %10s %12s %8s %8s\n",
            "solver", "op", "median_ms", "p95_ms", "alloc_KiB", "iters", "ok")

    for solver in ("dense", "sparse")
        if solver == "dense" && ncols > dense_col_limit
            @printf("%-8s %-10s %10s %10s %12s %8s %8s\n",
                    solver, "assembly", "SKIP", "SKIP", "-", "-", "-")
            @printf("%-8s %-10s %10s %10s %12s %8s %8s\n",
                    solver, "drag", "SKIP", "SKIP", "-", "-", "-")
            continue
        end

        # Warmup assembly
        for _ in 1:2
            set_perturbed_pose!(ws, K)
            solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=false,
                            linear_solver=solver, trace_enabled=false)
        end

        # Benchmark solve_assembly!
        asm_times = Float64[]
        asm_allocs = Int[]
        asm_iters = Int[]
        asm_ok = true
        for _ in 1:n_asm
            set_perturbed_pose!(ws, K)
            res = Ref{SolveResultJL}()
            t0 = time_ns()
            bytes = @allocated begin
                res[] = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=false,
                                        linear_solver=solver, trace_enabled=false)
            end
            dt_ms = (time_ns() - t0) * 1e-6
            push!(asm_times, dt_ms)
            push!(asm_allocs, bytes)
            push!(asm_iters, res[].iterations)
            asm_ok = asm_ok && res[].converged && res[].joint_feasible
        end
        @printf("%-8s %-10s %10.3f %10.3f %12.1f %8.1f %8s\n",
                solver, "assembly", median(asm_times), p95(asm_times),
                median(asm_allocs) / 1024.0, median(asm_iters), string(asm_ok))

        # Warmup drag
        set_chain_pose!(ws, K, 0.0)
        for i in 1:2
            th = 0.06 * sin(i * 0.3)
            tgt = SVector(Float64(K) - 0.5 * sin(th), 0.5 * cos(th), 0.0)
            solve_drag!(model, ws, drag_body, tgt, ws.rotation[drag_slot];
                        max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                        linear_solver=solver, trace_enabled=false)
        end

        # Benchmark solve_drag!
        set_chain_pose!(ws, K, 0.0)
        drag_times = Float64[]
        drag_allocs = Int[]
        drag_iters = Int[]
        drag_ok = true
        for i in 1:n_drag
            th = 0.08 * sin(i * 0.35)
            tgt = SVector(Float64(K) - 0.5 * sin(th), 0.5 * cos(th), 0.0)
            res = Ref{SolveResultJL}()
            t0 = time_ns()
            bytes = @allocated begin
                res[] = solve_drag!(model, ws, drag_body, tgt, I3;
                                    max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                                    linear_solver=solver, trace_enabled=false)
            end
            dt_ms = (time_ns() - t0) * 1e-6
            push!(drag_times, dt_ms)
            push!(drag_allocs, bytes)
            push!(drag_iters, res[].iterations)
            drag_ok = drag_ok && res[].finite && res[].joint_feasible
        end
        @printf("%-8s %-10s %10.3f %10.3f %12.1f %8.1f %8s\n",
                solver, "drag", median(drag_times), p95(drag_times),
                median(drag_allocs) / 1024.0, median(drag_iters), string(drag_ok))
    end
end

function main()
    println("Julia version: ", VERSION)
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Model family:  coupled planar 4-bar chain (3K bodies, 5K-1 revolute joints, 18K cols)")
    for K in (5, 25, 100, 250)
        bench_case(K; dense_col_limit=1500)
    end
end

main()
