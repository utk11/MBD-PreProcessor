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

include(joinpath(@__DIR__, "chain_models.jl"))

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
