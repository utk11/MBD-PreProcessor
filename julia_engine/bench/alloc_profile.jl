"""
Allocation profiler for the Julia kinematics engine on the K=25 coupled 4-bar chain.
Reports per-call allocated bytes across dense/sparse, assembly/drag, trace on/off,
and analyze on/off, plus Profile.Allocs source-line attribution.
"""

using LinearAlgebra
using Printf
using Profile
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

const SRC_DIR = normpath(joinpath(@__DIR__, "..", "src"))

function _short_path(file_sym)
    p = String(file_sym)
    if startswith(p, SRC_DIR)
        return "julia_engine/src/" * relpath(p, SRC_DIR)
    end
    return basename(p)
end

function _find_engine_frame(st)
    for sf in st
        p = String(sf.file)
        if occursin("julia_engine/src", p)
            return "$(_short_path(sf.file)):$(sf.line) ($(sf.func))"
        end
    end
    if !isempty(st)
        sf = st[1]
        return "$(_short_path(sf.file)):$(sf.line) ($(sf.func))"
    end
    return "<unknown>"
end

function _top_non_base_frame(st)
    for sf in st
        p = String(sf.file)
        if !startswith(p, "./") && !occursin("boot.jl", p) && !occursin("essentials.jl", p)
            return "$(_short_path(sf.file)):$(sf.line) ($(sf.func))"
        end
    end
    if !isempty(st)
        sf = st[1]
        return "$(_short_path(sf.file)):$(sf.line) ($(sf.func))"
    end
    return "<unknown>"
end

function profile_call(label::String, run_fn::Function; top_n::Int=20)
    # Run once warm before profiling
    run_fn()
    # Measure exact @allocated
    bytes_exact = @allocated run_fn()

    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate=1 begin
        run_fn()
    end
    res = Profile.Allocs.fetch()

    by_engine = Dict{String,Tuple{Int,Int}}()
    by_detail = Dict{Tuple{String,String,String},Tuple{Int,Int}}()
    total_bytes = 0
    total_count = 0

    for a in res.allocs
        total_bytes += a.size
        total_count += 1
        esite = _find_engine_frame(a.stacktrace)
        b0, c0 = get(by_engine, esite, (0, 0))
        by_engine[esite] = (b0 + a.size, c0 + 1)

        tsite = _top_non_base_frame(a.stacktrace)
        tname = string(a.type)
        key = (esite, tsite, tname)
        bd, cd = get(by_detail, key, (0, 0))
        by_detail[key] = (bd + a.size, cd + 1)
    end

    @printf("\n--- Profile.Allocs: %s ---\n", label)
    @printf("Exact @allocated: %d bytes (%.2f KiB) | Profiled: %d bytes (%.2f KiB) across %d allocs\n",
            bytes_exact, bytes_exact / 1024.0, total_bytes, total_bytes / 1024.0, total_count)

    if total_count == 0
        println("  (0 allocations)")
        return bytes_exact
    end

    println("Top engine sites (aggregated by first frame in julia_engine/src):")
    @printf("  %10s %7s %8s  %s\n", "bytes", "pct", "count", "site")
    sorted_eng = sort(collect(by_engine); by=kv -> kv[2][1], rev=true)
    for (site, (b, cnt)) in Iterators.take(sorted_eng, top_n)
        pct = total_bytes > 0 ? 100.0 * b / total_bytes : 0.0
        @printf("  %10d %6.2f%% %8d  %s\n", b, pct, cnt, site)
    end

    println("Top detailed sites (engine_site -> leaf_site [type]):")
    @printf("  %10s %7s %8s  %s\n", "bytes", "pct", "count", "detail")
    sorted_det = sort(collect(by_detail); by=kv -> kv[2][1], rev=true)
    for ((esite, tsite, tname), (b, cnt)) in Iterators.take(sorted_det, top_n)
        pct = total_bytes > 0 ? 100.0 * b / total_bytes : 0.0
        detail = esite == tsite ? "$esite [$tname]" : "$esite -> $tsite [$tname]"
        @printf("  %10d %6.2f%% %8d  %s\n", b, pct, cnt, detail)
    end

    return bytes_exact
end

function main()
    K = 25
    model = make_fourbar_chain_model(K)
    ws = make_workspace(model)
    drag_body = 3 * K
    I3 = SMatrix{3,3,Float64}(I)
    th = 0.08 * sin(0.35)
    tgt = SVector(Float64(K) - 0.5 * sin(th), 0.5 * cos(th), 0.0)

    println("Julia version: ", VERSION)
    println("BLAS threads:  ", BLAS.get_num_threads())
    @printf("Model: Chain K=%d (bodies=%d, joints=%d, nrows=%d, ncols=%d)\n\n",
            K, 3 * K, model.n_joints, model.analysis_plan.n_residual_rows, model.analysis_plan.ncols)

    # 1. Summary matrix
    println("=== Per-Call Allocation Summary (K=25, after warmup) ===")
    @printf("%-8s %-10s %-6s %-8s %12s %10s %8s %6s\n",
            "solver", "op", "trace", "analyze", "alloc_bytes", "alloc_KiB", "iters", "ok")

    for solver in ("dense", "sparse")
        for analyze in (false, true)
            for trace in (false, true)
                # Assembly
                asm_fn = function ()
                    set_perturbed_pose!(ws, K)
                    return solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                                           linear_solver=solver, trace_enabled=trace)
                end
                # Warmup (twice so sparse caches are built and compiled)
                asm_fn(); asm_fn()
                set_perturbed_pose!(ws, K)
                res_ref = Ref{SolveResultJL}()
                b_asm = @allocated begin
                    res_ref[] = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                                                linear_solver=solver, trace_enabled=trace)
                end
                r = res_ref[]
                @printf("%-8s %-10s %-6s %-8s %12d %10.2f %8d %6s\n",
                        solver, "assembly", string(trace), string(analyze),
                        b_asm, b_asm / 1024.0, r.iterations, string(r.converged && r.joint_feasible))

                # Drag
                drag_fn = function ()
                    set_chain_pose!(ws, K, 0.0)
                    return solve_drag!(model, ws, drag_body, tgt, I3;
                                       max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                                       analyze=analyze, linear_solver=solver, trace_enabled=trace)
                end
                drag_fn(); drag_fn()
                set_chain_pose!(ws, K, 0.0)
                b_drag = @allocated begin
                    res_ref[] = solve_drag!(model, ws, drag_body, tgt, I3;
                                            max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                                            analyze=analyze, linear_solver=solver, trace_enabled=trace)
                end
                r = res_ref[]
                @printf("%-8s %-10s %-6s %-8s %12d %10.2f %8d %6s\n",
                        solver, "drag", string(trace), string(analyze),
                        b_drag, b_drag / 1024.0, r.iterations, string(r.finite && r.joint_feasible))
            end
        end
    end

    # 2. Detailed Profile.Allocs attributions
    # Note: reset pose outside the profiled call so pose setup isn't counted
    for (solver, op, trace, analyze) in (
        ("dense",  "assembly", false, false),
        ("dense",  "drag",     false, false),
        ("sparse", "assembly", false, false),
        ("sparse", "drag",     false, false),
        ("sparse", "drag",     true,  false),
        ("sparse", "assembly", false, true),
    )
        label = "$solver $op (trace=$trace, analyze=$analyze)"
        if op == "assembly"
            run_once = function ()
                set_perturbed_pose!(ws, K)
                return solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                                       linear_solver=solver, trace_enabled=trace)
            end
            # Warmup
            run_once(); run_once()
            # Profile only solve_assembly! by setting pose right before
            Profile.Allocs.clear()
            set_perturbed_pose!(ws, K)
            b_exact = @allocated solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                                                 linear_solver=solver, trace_enabled=trace)
            set_perturbed_pose!(ws, K)
            Profile.Allocs.@profile sample_rate=1 begin
                solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                                linear_solver=solver, trace_enabled=trace)
            end
            res = Profile.Allocs.fetch()
            _print_profile_results(label, b_exact, res)
        else
            run_once = function ()
                set_chain_pose!(ws, K, 0.0)
                return solve_drag!(model, ws, drag_body, tgt, I3;
                                   max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                                   analyze=analyze, linear_solver=solver, trace_enabled=trace)
            end
            run_once(); run_once()
            Profile.Allocs.clear()
            set_chain_pose!(ws, K, 0.0)
            b_exact = @allocated solve_drag!(model, ws, drag_body, tgt, I3;
                                             max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                                             analyze=analyze, linear_solver=solver, trace_enabled=trace)
            set_chain_pose!(ws, K, 0.0)
            Profile.Allocs.@profile sample_rate=1 begin
                solve_drag!(model, ws, drag_body, tgt, I3;
                            max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false,
                            analyze=analyze, linear_solver=solver, trace_enabled=trace)
            end
            res = Profile.Allocs.fetch()
            _print_profile_results(label, b_exact, res)
        end
    end
end

function _print_profile_results(label::String, bytes_exact::Int, res; top_n::Int=20)
    by_engine = Dict{String,Tuple{Int,Int}}()
    by_detail = Dict{Tuple{String,String,String},Tuple{Int,Int}}()
    total_bytes = 0
    total_count = 0

    for a in res.allocs
        total_bytes += a.size
        total_count += 1
        esite = _find_engine_frame(a.stacktrace)
        b0, c0 = get(by_engine, esite, (0, 0))
        by_engine[esite] = (b0 + a.size, c0 + 1)

        tsite = _top_non_base_frame(a.stacktrace)
        tname = string(a.type)
        key = (esite, tsite, tname)
        bd, cd = get(by_detail, key, (0, 0))
        by_detail[key] = (bd + a.size, cd + 1)
    end

    @printf("\n--- Profile.Allocs: %s ---\n", label)
    @printf("Exact @allocated: %d bytes (%.2f KiB) | Profiled: %d bytes (%.2f KiB) across %d allocs\n",
            bytes_exact, bytes_exact / 1024.0, total_bytes, total_bytes / 1024.0, total_count)

    if total_count == 0
        println("  (0 allocations)")
        return
    end

    println("Top engine sites (first frame in julia_engine/src):")
    @printf("  %10s %7s %8s  %s\n", "bytes", "pct", "count", "site")
    sorted_eng = sort(collect(by_engine); by=kv -> kv[2][1], rev=true)
    for (site, (b, cnt)) in Iterators.take(sorted_eng, top_n)
        pct = total_bytes > 0 ? 100.0 * b / total_bytes : 0.0
        @printf("  %10d %6.2f%% %8d  %s\n", b, pct, cnt, site)
    end

    println("Top detailed sites (engine_site -> leaf_site [type]):")
    @printf("  %10s %7s %8s  %s\n", "bytes", "pct", "count", "detail")
    sorted_det = sort(collect(by_detail); by=kv -> kv[2][1], rev=true)
    for ((esite, tsite, tname), (b, cnt)) in Iterators.take(sorted_det, top_n)
        pct = total_bytes > 0 ? 100.0 * b / total_bytes : 0.0
        detail = esite == tsite ? "$esite [$tname]" : "$esite -> $tsite [$tname]"
        @printf("  %10d %6.2f%% %8d  %s\n", b, pct, cnt, detail)
    end
end

main()
