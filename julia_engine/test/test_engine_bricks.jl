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
if !@isdefined(Dynamics)
    include(joinpath(@__DIR__, "..", "src", "Dynamics.jl"))
end
using .Dynamics

function make_fourbar_model()
    # 3 movable links (ids 1, 2, 3 -> slots 2, 3, 4; ground -> slot 1)
    # 4 revolute joints along +Z (5 rows each, 7 cols per movable body)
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

    scatter = [
        -1  0;
         0  7;
         7 14;
        14 -1;
    ]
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

function make_single_fixed_model()
    axZ = SVector(0.0, 0.0, 1.0)
    plan = ComponentPlanJL(
        [1], ["F1"], [1], [2], [0], [6], reshape([-1, 0], 1, 2), 6, 7,
    )
    return PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_FIXED], [6],
        [zero(SVector{3,Float64})], [SVector(-0.5, 0.0, 0.0)],
        [QUAT_ID], [QUAT_ID], [axZ], [plan], plan,
    )
end

@testset "Brick 3 & 4: LinearSolvers + Fused AD LM Engine" begin
    model = make_fourbar_model()
    ws = make_workspace(model)

    # Perturbed initial pose for 4-bar assembly
    function reset_perturbed!(ws)
        ws.origin[1] = SVector(0.0, 0.0, 0.0)
        ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(0.55, 0.08, 0.02)
        ws.quat[2] = qfrom_rotvec(SVector(0.05, -0.04, 0.25))
        ws.origin[3] = SVector(1.05, 0.55, -0.02)
        ws.quat[3] = qfrom_rotvec(SVector(-0.04, 0.05, -0.15))
        ws.origin[4] = SVector(0.45, 0.95, 0.01)
        ws.quat[4] = qfrom_rotvec(SVector(0.03, 0.02, 0.12))
    end

    for solver in ("dense", "sparse")
        reset_perturbed!(ws)
        res = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=true, linear_solver=solver, trace_enabled=true)
        @test res.converged
        @test res.joint_feasible
        @test res.max_residual < 1e-10
        # Test (d): four-bar DOF = 1 and no redundant rows reported for revolute joints
        @test res.dof == 1
        @test isempty(res.redundant_joints)
        # Test (c): |q| = 1 to 1e-12 after assembly
        for s in 2:4
            @test abs(norm(ws.quat[s]) - 1.0) < 1e-12
        end

        # Drag body 2 along a target
        drag = solve_drag!(model, ws, 2, SVector(0.95, 0.75, 0.0), ws.quat[3];
                           max_iters=12, tol=1e-6, pin_weight=1.0, linear_solver=solver, trace_enabled=true)
        @test drag.finite
        @test drag.joint_feasible
        @test drag.max_residual < 1e-6
        # Test (c): |q| = 1 to 1e-12 after drag
        for s in 2:4
            @test abs(norm(ws.quat[s]) - 1.0) < 1e-12
        end
    end

    # Test (e): quaternion double cover — negating a body's q is a valid solution
    reset_perturbed!(ws)
    res_dc = solve_assembly!(model, ws; max_iters=50, tol=1e-11, analyze=true, linear_solver="dense")
    @test res_dc.converged
    ws.quat[3] = -ws.quat[3]
    diag_dc = diagnose_model!(model, ws; tol=1e-10)
    @test diag_dc.joint_feasible
    @test diag_dc.max_residual < 1e-10
    @test diag_dc.dof == 1

    # Test (a): FIXED joint with markers initially rotated 179.9 deg and 180 deg converges with no special case
    fmodel = make_single_fixed_model()
    fws = make_workspace(fmodel)
    for deg in (179.9, 180.0)
        fws.origin[1] = zero(SVector{3,Float64})
        fws.quat[1] = QUAT_ID
        fws.origin[2] = SVector(0.5, 0.0, 0.0)
        fws.quat[2] = qfrom_axis_angle(SVector(0.0, 0.0, 1.0), deg2rad(deg))
        fres = solve_assembly!(fmodel, fws; max_iters=50, tol=1e-9, analyze=true, linear_solver="dense")
        @test fres.converged
        @test fres.joint_feasible
        @test fres.max_residual < 1e-9
        @test abs(norm(fws.quat[2]) - 1.0) < 1e-12
        @test fres.dof == 0
    end

    # Test (c): |q| = 1 to 1e-12 after 1 s of dynamics
    I3 = SMatrix{3,3,Float64,9}(I)
    Ib = SMatrix{3,3,Float64,9}(Diagonal(SVector(0.1, 0.1, 0.1)))
    reset_perturbed!(ws)
    solve_assembly!(model, ws; max_iters=50, tol=1e-11, analyze=false)
    dparams = make_dynamics_params(model, [0.0, 1.0, 1.0, 1.0], [I3, Ib, Ib, Ib]; gravity=SVector(0.0, -9.81, 0.0))
    dyn = make_dynamics(model, dparams)
    dres = step_dynamics!(model, ws, dyn, 1e-3, 1000; linear_solver="dense")
    @test dres.finite && !dres.failed
    for s in 2:4
        @test abs(norm(ws.quat[s]) - 1.0) < 1e-12
    end

    # Benchmark warm 4-bar drag (dense)
    times_ms = Float64[]
    for i in 1:50
        t = 0.01 * sin(i * 0.2)
        d = solve_drag!(model, ws, 2, SVector(0.95 + t, 0.75 + t, 0.0), ws.quat[3];
                        max_iters=12, tol=1e-6, pin_weight=1.0, linear_solver="dense", trace_enabled=false)
        push!(times_ms, d.wall_s * 1000.0)
    end
    sort!(times_ms)
    @info "Warm Julia AD 4-bar drag (dense): median=$(round(times_ms[25], digits=3)) ms, p95=$(round(times_ms[48], digits=3)) ms"
end
