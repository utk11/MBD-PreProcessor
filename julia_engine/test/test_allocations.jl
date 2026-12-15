using Test
using LinearAlgebra
using StaticArrays

include(joinpath(@__DIR__, "..", "src", "SO3.jl"))
using .SO3
include(joinpath(@__DIR__, "..", "src", "Constraints.jl"))
using .Constraints
include(joinpath(@__DIR__, "..", "src", "LinearSolvers.jl"))
using .LinearSolvers
include(joinpath(@__DIR__, "..", "src", "Engine.jl"))
using .Engine
include(joinpath(@__DIR__, "..", "bench", "chain_models.jl"))

BLAS.set_num_threads(1)

function _make_fourbar_alloc_model()::PreparedModelJL
    I3 = SMatrix{3,3,Float64,9}(I)
    axZ = SVector(0.0, 0.0, 1.0)
    slot1 = [1, 2, 3, 4]
    slot2 = [2, 3, 4, 1]
    jtype = fill(JT_REVOLUTE, 4)
    nrows = fill(6, 4)
    m1_o = [SVector(0.0, 0.0, 0.0), SVector(0.5, 0.0, 0.0), SVector(0.0, 0.5, 0.0), SVector(-0.5, 0.0, 0.0)]
    m2_o = [SVector(-0.5, 0.0, 0.0), SVector(0.0, -0.5, 0.0), SVector(0.5, 0.0, 0.0), SVector(0.0, 1.0, 0.0)]
    m1_R = fill(I3, 4)
    m2_R = fill(I3, 4)
    axes = fill(axZ, 4)
    scatter = [-1 0; 0 6; 6 12; 12 -1]
    plan = ComponentPlanJL(
        [1, 2, 3, 4], ["J1", "J2", "J3", "J4"],
        [1, 2, 3], [2, 3, 4],
        [0, 6, 12, 18], [6, 6, 6, 6],
        scatter, 24, 18,
    )
    return PreparedModelJL(
        4, 4, [1, 2, 3], Dict(1 => 2, 2 => 3, 3 => 4),
        slot1, slot2, jtype, nrows, m1_o, m2_o, m1_R, m2_R, axes,
        [plan], plan,
    )
end

function _reset_fourbar_perturbed!(ws::WorkspaceJL)
    I3 = SMatrix{3,3,Float64,9}(I)
    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.rotation[1] = I3
    ws.origin[2] = SVector(0.55, 0.08, 0.02)
    ws.rotation[2] = exp_so3(SVector(0.05, -0.04, 0.25))
    ws.origin[3] = SVector(1.05, 0.55, -0.02)
    ws.rotation[3] = exp_so3(SVector(-0.04, 0.05, -0.15))
    ws.origin[4] = SVector(0.45, 0.95, 0.01)
    ws.rotation[4] = exp_so3(SVector(0.03, 0.02, 0.12))
end

function _reset_fourbar_exact!(ws::WorkspaceJL)
    I3 = SMatrix{3,3,Float64,9}(I)
    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.rotation[1] = I3
    ws.origin[2] = SVector(0.5, 0.0, 0.0)
    ws.rotation[2] = I3
    ws.origin[3] = SVector(1.0, 0.5, 0.0)
    ws.rotation[3] = I3
    ws.origin[4] = SVector(0.5, 1.0, 0.0)
    ws.rotation[4] = I3
end

function _make_single_pendulum_model()::PreparedModelJL
    I3 = SMatrix{3,3,Float64,9}(I)
    axZ = SVector(0.0, 0.0, 1.0)
    plan = ComponentPlanJL(
        [1], ["hinge"], [1], [2], [0], [6], reshape([-1, 0], 1, 2), 6, 6,
    )
    return PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [6],
        [zero(SVector{3,Float64})], [SVector(-0.5, 0.0, 0.0)],
        [I3], [I3], [axZ], [plan], plan,
    )
end

function _measure_assembly(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    reset_fn::Function,
    solver::String;
    analyze::Bool=false,
    trace_enabled::Bool=false,
)
    # Warmup twice (builds sparse caches / analysis scratch and compiles)
    for _ in 1:2
        reset_fn(ws)
        solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                        linear_solver=solver, trace_enabled=trace_enabled)
    end
    reset_fn(ws)
    res_ok = Ref(false)
    res_iters = Ref(0)
    bytes = @allocated begin
        r = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=analyze,
                            linear_solver=solver, trace_enabled=trace_enabled)
        res_ok[] = r.converged && r.joint_feasible && r.finite
        res_iters[] = r.iterations
    end
    return bytes, res_ok[], res_iters[]
end

function _measure_drag(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    reset_fn::Function,
    drag_body::Int,
    target_o::SVector{3,Float64},
    target_R::SMatrix{3,3,Float64,9},
    solver::String;
    pin_orientation::Bool=false,
    analyze::Bool=false,
    trace_enabled::Bool=false,
)
    for _ in 1:2
        reset_fn(ws)
        solve_drag!(model, ws, drag_body, target_o, target_R;
                    max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=pin_orientation,
                    analyze=analyze, linear_solver=solver, trace_enabled=trace_enabled)
    end
    reset_fn(ws)
    res_ok = Ref(false)
    res_iters = Ref(0)
    bytes = @allocated begin
        r = solve_drag!(model, ws, drag_body, target_o, target_R;
                        max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=pin_orientation,
                        analyze=analyze, linear_solver=solver, trace_enabled=trace_enabled)
        res_ok[] = r.finite && r.joint_feasible
        res_iters[] = r.iterations
    end
    return bytes, res_ok[], res_iters[]
end

function _measure_diagnose(
    model::PreparedModelJL,
    ws::WorkspaceJL;
    trace_enabled::Bool=false,
)
    for _ in 1:2
        diagnose_model!(model, ws; tol=1e-9, diagnostics_tol=1e-8, trace_enabled=trace_enabled)
    end
    res_ok = Ref(false)
    res_dof = Ref(-1)
    bytes = @allocated begin
        r = diagnose_model!(model, ws; tol=1e-9, diagnostics_tol=1e-8, trace_enabled=trace_enabled)
        res_ok[] = r.finite && r.joint_feasible
        res_dof[] = r.dof === nothing ? -1 : r.dof
    end
    return bytes, res_ok[], res_dof[]
end

const MAX_SOLVE_ALLOC_BYTES = 0

@testset "Zero-Allocation Per-Call Solve Regression Tests" begin

    @testset "Four-bar linkage (ncols=18): dense & sparse, trace off/on, analyze on/off" begin
        model = _make_fourbar_alloc_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        tgt_o = SVector(0.95, 0.75, 0.0)

        for solver in ("dense", "sparse")
            # trace=false, analyze=false
            b_asm, ok_asm, it_asm = _measure_assembly(model, ws, _reset_fourbar_perturbed!, solver;
                                                      analyze=false, trace_enabled=false)
            @test ok_asm
            @test it_asm >= 2
            @test b_asm <= MAX_SOLVE_ALLOC_BYTES

            b_drag, ok_drag, it_drag = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, I3, solver;
                                                     pin_orientation=false, analyze=false, trace_enabled=false)
            @test ok_drag
            @test it_drag >= 2
            @test b_drag <= MAX_SOLVE_ALLOC_BYTES

            # pin_orientation=true
            b_drag6, ok_drag6, _ = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, I3, solver;
                                                 pin_orientation=true, analyze=false, trace_enabled=false)
            @test ok_drag6
            @test b_drag6 <= MAX_SOLVE_ALLOC_BYTES

            # trace=true
            b_drag_tr, ok_drag_tr, _ = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, I3, solver;
                                                     pin_orientation=false, analyze=false, trace_enabled=true)
            @test ok_drag_tr
            @test b_drag_tr <= MAX_SOLVE_ALLOC_BYTES

            # analyze=true (after scratch warmup)
            b_asm_an, ok_asm_an, _ = _measure_assembly(model, ws, _reset_fourbar_perturbed!, solver;
                                                       analyze=true, trace_enabled=false)
            @test ok_asm_an
            @test b_asm_an <= MAX_SOLVE_ALLOC_BYTES
        end

        # diagnose_model! after warmup
        _reset_fourbar_exact!(ws)
        b_diag, ok_diag, dof_diag = _measure_diagnose(model, ws; trace_enabled=false)
        @test ok_diag
        @test dof_diag == 1
        @test b_diag <= MAX_SOLVE_ALLOC_BYTES
    end

    @testset "Small system (ncols=6, dense LU path): zero allocations" begin
        model = _make_single_pendulum_model()
        ws = make_workspace(model)
        I3 = SMatrix{3,3,Float64,9}(I)
        reset_pend! = function (w)
            w.origin[1] = zero(SVector{3,Float64})
            w.rotation[1] = I3
            w.origin[2] = SVector(0.55, 0.05, 0.0)
            w.rotation[2] = exp_so3(SVector(0.0, 0.0, 0.1))
        end
        for solver in ("dense", "sparse")
            b_asm, ok_asm, _ = _measure_assembly(model, ws, reset_pend!, solver;
                                                 analyze=false, trace_enabled=false)
            @test ok_asm
            @test b_asm <= MAX_SOLVE_ALLOC_BYTES

            b_drag, ok_drag, _ = _measure_drag(model, ws, reset_pend!, 1, SVector(0.45, 0.2, 0.0), I3, solver;
                                               pin_orientation=false, analyze=false, trace_enabled=false)
            @test ok_drag
            @test b_drag <= MAX_SOLVE_ALLOC_BYTES
        end
    end

    @testset "Chain K=5 vs K=25: zero allocations and O(1) w.r.t. model size" begin
        I3 = SMatrix{3,3,Float64,9}(I)
        allocs_by_K = Dict{Tuple{Int,String,String},Int}()

        for K in (5, 25)
            model = make_fourbar_chain_model(K)
            ws = make_workspace(model)
            drag_body = 3 * K
            th = 0.08 * sin(0.35)
            tgt = SVector(Float64(K) - 0.5 * sin(th), 0.5 * cos(th), 0.0)
            reset_asm! = w -> set_perturbed_pose!(w, K)
            reset_drag! = w -> set_chain_pose!(w, K, 0.0)

            for solver in ("dense", "sparse")
                b_asm, ok_asm, it_asm = _measure_assembly(model, ws, reset_asm!, solver;
                                                          analyze=false, trace_enabled=false)
                @test ok_asm
                @test it_asm >= 2
                @test b_asm <= MAX_SOLVE_ALLOC_BYTES
                allocs_by_K[(K, solver, "assembly")] = b_asm

                b_drag, ok_drag, it_drag = _measure_drag(model, ws, reset_drag!, drag_body, tgt, I3, solver;
                                                         pin_orientation=false, analyze=false, trace_enabled=false)
                @test ok_drag
                @test it_drag >= 2
                @test b_drag <= MAX_SOLVE_ALLOC_BYTES
                allocs_by_K[(K, solver, "drag")] = b_drag
            end
        end

        # Bound must not grow with K (K=25 vs K=5)
        for solver in ("dense", "sparse"), op in ("assembly", "drag")
            @test allocs_by_K[(25, solver, op)] <= allocs_by_K[(5, solver, op)]
        end
    end
end
