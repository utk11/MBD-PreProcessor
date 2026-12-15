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

function make_fourbar_model()
    # 3 movable links (ids 1, 2, 3 -> slots 2, 3, 4; ground -> slot 1)
    # 4 revolute joints along +Z:
    #   J1: ground(1) <-> link1(2) at (0, 0, 0)
    #   J2: link1(2)  <-> link2(3) at (1, 0, 0)
    #   J3: link2(3)  <-> link3(4) at (1, 1, 0)
    #   J4: link3(4)  <-> ground(1) at (0, 1, 0)
    I3 = SMatrix{3,3,Float64}(I)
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

    scatter = [
        -1  0;
         0  6;
         6 12;
        12 -1;
    ]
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

@testset "Brick 3 & 4: LinearSolvers + Fused AD LM Engine" begin
    model = make_fourbar_model()
    ws = make_workspace(model)
    I3 = SMatrix{3,3,Float64}(I)

    # Perturbed initial pose for 4-bar assembly
    function reset_perturbed!(ws)
        ws.origin[1] = SVector(0.0, 0.0, 0.0)
        ws.rotation[1] = I3
        ws.origin[2] = SVector(0.55, 0.08, 0.02)
        ws.rotation[2] = exp_so3(SVector(0.05, -0.04, 0.25))
        ws.origin[3] = SVector(1.05, 0.55, -0.02)
        ws.rotation[3] = exp_so3(SVector(-0.04, 0.05, -0.15))
        ws.origin[4] = SVector(0.45, 0.95, 0.01)
        ws.rotation[4] = exp_so3(SVector(0.03, 0.02, 0.12))
    end

    for solver in ("dense", "sparse")
        reset_perturbed!(ws)
        res = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=true, linear_solver=solver, trace_enabled=true)
        @test res.converged
        @test res.joint_feasible
        @test res.max_residual < 1e-10
        @test res.dof == 1

        # Drag body 2 along a target
        drag = solve_drag!(model, ws, 2, SVector(0.95, 0.75, 0.0), ws.rotation[3];
                           max_iters=12, tol=1e-6, pin_weight=1.0, linear_solver=solver, trace_enabled=true)
        @test drag.finite
        @test drag.joint_feasible
        @test drag.max_residual < 1e-6
    end

    # Benchmark warm 4-bar drag (dense)
    times_ms = Float64[]
    for i in 1:50
        t = 0.01 * sin(i * 0.2)
        d = solve_drag!(model, ws, 2, SVector(0.95 + t, 0.75 + t, 0.0), ws.rotation[3];
                        max_iters=12, tol=1e-6, pin_weight=1.0, linear_solver="dense", trace_enabled=false)
        push!(times_ms, d.wall_s * 1000.0)
    end
    sort!(times_ms)
    @info "Warm Julia AD 4-bar drag (dense): median=$(round(times_ms[25], digits=3)) ms, p95=$(round(times_ms[48], digits=3)) ms"
end
