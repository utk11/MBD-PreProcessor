using Test
using LinearAlgebra
using StaticArrays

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
if !@isdefined(make_fourbar_chain_model)
    include(joinpath(@__DIR__, "..", "bench", "chain_models.jl"))
end

BLAS.set_num_threads(1)

function _make_fourbar_alloc_model()::PreparedModelJL
    axZ = SVector(0.0, 0.0, 1.0)
    slot1 = [1, 2, 3, 4]
    slot2 = [2, 3, 4, 1]
    jtype = fill(JT_REVOLUTE, 4)
    nrows = fill(5, 4)
    m1_o = [SVector(0.0, 0.0, 0.0), SVector(0.5, 0.0, 0.0), SVector(0.0, 0.5, 0.0), SVector(-0.5, 0.0, 0.0)]
    m2_o = [SVector(-0.5, 0.0, 0.0), SVector(0.0, -0.5, 0.0), SVector(0.5, 0.0, 0.0), SVector(0.0, 1.0, 0.0)]
    m1_q = fill(QUAT_ID, 4)
    m2_q = fill(QUAT_ID, 4)
    axes = fill(axZ, 4)
    scatter = [-1 0; 0 7; 7 14; 14 -1]
    plan = ComponentPlanJL(
        [1, 2, 3, 4], ["J1", "J2", "J3", "J4"],
        [1, 2, 3], [2, 3, 4],
        [0, 5, 10, 15], [5, 5, 5, 5],
        scatter, 20, 21,
    )
    return PreparedModelJL(
        4, 4, [1, 2, 3], Dict(1 => 2, 2 => 3, 3 => 4),
        slot1, slot2, jtype, nrows, m1_o, m2_o, m1_q, m2_q, axes,
        [plan], plan,
    )
end

function _reset_fourbar_perturbed!(ws::WorkspaceJL)
    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.quat[1] = QUAT_ID
    ws.origin[2] = SVector(0.55, 0.08, 0.02)
    ws.quat[2] = qfrom_rotvec(SVector(0.05, -0.04, 0.25))
    ws.origin[3] = SVector(1.05, 0.55, -0.02)
    ws.quat[3] = qfrom_rotvec(SVector(-0.04, 0.05, -0.15))
    ws.origin[4] = SVector(0.45, 0.95, 0.01)
    ws.quat[4] = qfrom_rotvec(SVector(0.03, 0.02, 0.12))
end

function _reset_fourbar_exact!(ws::WorkspaceJL)
    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.quat[1] = QUAT_ID
    ws.origin[2] = SVector(0.5, 0.0, 0.0)
    ws.quat[2] = QUAT_ID
    ws.origin[3] = SVector(1.0, 0.5, 0.0)
    ws.quat[3] = QUAT_ID
    ws.origin[4] = SVector(0.5, 1.0, 0.0)
    ws.quat[4] = QUAT_ID
end

function _make_single_pendulum_model()::PreparedModelJL
    axZ = SVector(0.0, 0.0, 1.0)
    plan = ComponentPlanJL(
        [1], ["hinge"], [1], [2], [0], [5], reshape([-1, 0], 1, 2), 5, 7,
    )
    return PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [5],
        [zero(SVector{3,Float64})], [SVector(-0.5, 0.0, 0.0)],
        [QUAT_ID], [QUAT_ID], [axZ], [plan], plan,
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
    target_q::SVector{4,Float64},
    solver::String;
    pin_orientation::Bool=false,
    analyze::Bool=false,
    trace_enabled::Bool=false,
)
    for _ in 1:2
        reset_fn(ws)
        solve_drag!(model, ws, drag_body, target_o, target_q;
                    max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=pin_orientation,
                    analyze=analyze, linear_solver=solver, trace_enabled=trace_enabled)
    end
    reset_fn(ws)
    res_ok = Ref(false)
    res_iters = Ref(0)
    bytes = @allocated begin
        r = solve_drag!(model, ws, drag_body, target_o, target_q;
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

    @testset "Four-bar linkage (ncols=21): dense & sparse, trace off/on, analyze on/off" begin
        model = _make_fourbar_alloc_model()
        ws = make_workspace(model)
        tgt_o = SVector(0.95, 0.75, 0.0)

        for solver in ("dense", "sparse")
            # trace=false, analyze=false
            b_asm, ok_asm, it_asm = _measure_assembly(model, ws, _reset_fourbar_perturbed!, solver;
                                                      analyze=false, trace_enabled=false)
            @test ok_asm
            @test it_asm >= 2
            @test b_asm <= MAX_SOLVE_ALLOC_BYTES

            b_drag, ok_drag, it_drag = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, QUAT_ID, solver;
                                                     pin_orientation=false, analyze=false, trace_enabled=false)
            @test ok_drag
            @test it_drag >= 2
            @test b_drag <= MAX_SOLVE_ALLOC_BYTES

            # pin_orientation=true
            b_drag6, ok_drag6, _ = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, QUAT_ID, solver;
                                                 pin_orientation=true, analyze=false, trace_enabled=false)
            @test ok_drag6
            @test b_drag6 <= MAX_SOLVE_ALLOC_BYTES

            # trace=true
            b_drag_tr, ok_drag_tr, _ = _measure_drag(model, ws, _reset_fourbar_exact!, 2, tgt_o, QUAT_ID, solver;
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

    @testset "Small system (ncols=7, dense LU path): zero allocations" begin
        model = _make_single_pendulum_model()
        ws = make_workspace(model)
        reset_pend! = function (w)
            w.origin[1] = zero(SVector{3,Float64})
            w.quat[1] = QUAT_ID
            w.origin[2] = SVector(0.55, 0.05, 0.0)
            w.quat[2] = qfrom_axis_angle(SVector(0.0, 0.0, 1.0), 0.1)
        end
        for solver in ("dense", "sparse")
            b_asm, ok_asm, _ = _measure_assembly(model, ws, reset_pend!, solver;
                                                 analyze=false, trace_enabled=false)
            @test ok_asm
            @test b_asm <= MAX_SOLVE_ALLOC_BYTES

            b_drag, ok_drag, _ = _measure_drag(model, ws, reset_pend!, 1, SVector(0.45, 0.2, 0.0), QUAT_ID, solver;
                                               pin_orientation=false, analyze=false, trace_enabled=false)
            @test ok_drag
            @test b_drag <= MAX_SOLVE_ALLOC_BYTES
        end
    end

    @testset "Chain K=5 vs K=25: zero allocations and O(1) w.r.t. model size" begin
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

                b_drag, ok_drag, it_drag = _measure_drag(model, ws, reset_drag!, drag_body, tgt, QUAT_ID, solver;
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

    @testset "PLANAR and DISTANCE joints: zero allocations and exact DOF" begin
        axZ = SVector(0.0, 0.0, 1.0)
        # PLANAR: 3 rows -> 3 DOF
        plan_pl = ComponentPlanJL([1], ["planar"], [1], [2], [0], [3], reshape([-1, 0], 1, 2), 3, 7)
        model_pl = PreparedModelJL(
            2, 1, [1], Dict(1 => 2), [1], [2], [JT_PLANAR], [3],
            [zero(SVector{3,Float64})], [zero(SVector{3,Float64})],
            [QUAT_ID], [QUAT_ID], [axZ], [plan_pl], plan_pl, [0.0],
        )
        ws_pl = make_workspace(model_pl)
        reset_pl! = function (w)
            w.origin[1] = zero(SVector{3,Float64}); w.quat[1] = QUAT_ID
            w.origin[2] = SVector(0.3, -0.2, 0.15); w.quat[2] = qfrom_rotvec(SVector(0.2, -0.1, 0.5))
        end
        for solver in ("dense", "sparse")
            b_asm, ok_asm, _ = _measure_assembly(model_pl, ws_pl, reset_pl!, solver)
            @test ok_asm && b_asm <= MAX_SOLVE_ALLOC_BYTES
            b_drag, ok_drag, _ = _measure_drag(model_pl, ws_pl, reset_pl!, 1, SVector(0.6, 0.4, 0.0), QUAT_ID, solver)
            @test ok_drag && b_drag <= MAX_SOLVE_ALLOC_BYTES
        end
        b_diag, ok_diag, dof_pl = _measure_diagnose(model_pl, ws_pl)
        @test ok_diag && dof_pl == 3 && b_diag <= MAX_SOLVE_ALLOC_BYTES

        # DISTANCE: 1 row -> 5 DOF
        plan_d = ComponentPlanJL([1], ["dist"], [1], [2], [0], [1], reshape([-1, 0], 1, 2), 1, 7)
        model_d = PreparedModelJL(
            2, 1, [1], Dict(1 => 2), [1], [2], [JT_DISTANCE], [1],
            [zero(SVector{3,Float64})], [zero(SVector{3,Float64})],
            [QUAT_ID], [QUAT_ID], [axZ], [plan_d], plan_d, [1.0],
        )
        ws_d = make_workspace(model_d)
        reset_d! = function (w)
            w.origin[1] = zero(SVector{3,Float64}); w.quat[1] = QUAT_ID
            w.origin[2] = SVector(1.3, 0.2, -0.1); w.quat[2] = qfrom_rotvec(SVector(0.1, 0.2, 0.3))
        end
        for solver in ("dense", "sparse")
            b_asm, ok_asm, _ = _measure_assembly(model_d, ws_d, reset_d!, solver)
            @test ok_asm && b_asm <= MAX_SOLVE_ALLOC_BYTES
            b_drag, ok_drag, _ = _measure_drag(model_d, ws_d, reset_d!, 1, SVector(0.8, 0.6, 0.0), QUAT_ID, solver)
            @test ok_drag && b_drag <= MAX_SOLVE_ALLOC_BYTES
        end
        b_diag, ok_diag, dof_d = _measure_diagnose(model_d, ws_d)
        @test ok_diag && dof_d == 5 && b_diag <= MAX_SOLVE_ALLOC_BYTES
    end
end
