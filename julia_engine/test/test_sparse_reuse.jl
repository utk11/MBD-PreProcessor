using Test
using LinearAlgebra
using SparseArrays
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

function _make_fourbar()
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

function _make_chain(K::Int)
    axZ = SVector(0.0, 0.0, 1.0)
    n_bodies = 3 * K
    n_slots = n_bodies + 1
    body_ids = collect(1:n_bodies)
    slot_of = Dict{Int,Int}(b => b + 1 for b in body_ids)
    movable_slots = [b + 1 for b in body_ids]
    n_joints = 5 * K - 1
    slot1 = Vector{Int}(undef, n_joints)
    slot2 = Vector{Int}(undef, n_joints)
    jtype = fill(JT_REVOLUTE, n_joints)
    nrows = fill(5, n_joints)
    m1_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m2_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m1_q = fill(QUAT_ID, n_joints)
    m2_q = fill(QUAT_ID, n_joints)
    axes = fill(axZ, n_joints)
    jnames = Vector{String}(undef, n_joints)
    scatter = Matrix{Int}(undef, n_joints, 2)
    bcol(s) = s == 1 ? -1 : 7 * (s - 2)
    j = 0
    for c in 1:K
        x0 = Float64(c - 1); x1 = Float64(c)
        sL = 3 * (c - 1) + 2; sT = 3 * (c - 1) + 3; sR = 3 * (c - 1) + 4
        j += 1; slot1[j] = 1; slot2[j] = sL; m1_o[j] = SVector(x0, 0.0, 0.0); m2_o[j] = SVector(0.0, -0.5, 0.0); jnames[j] = "L$(c)_g"; scatter[j, 1] = bcol(1); scatter[j, 2] = bcol(sL)
        j += 1; slot1[j] = sL; slot2[j] = sT; m1_o[j] = SVector(0.0, 0.5, 0.0); m2_o[j] = SVector(-0.5, 0.0, 0.0); jnames[j] = "L$(c)_T$(c)"; scatter[j, 1] = bcol(sL); scatter[j, 2] = bcol(sT)
        j += 1; slot1[j] = sT; slot2[j] = sR; m1_o[j] = SVector(0.5, 0.0, 0.0); m2_o[j] = SVector(0.0, 0.5, 0.0); jnames[j] = "T$(c)_R$(c)"; scatter[j, 1] = bcol(sT); scatter[j, 2] = bcol(sR)
        j += 1; slot1[j] = sR; slot2[j] = 1; m1_o[j] = SVector(0.0, -0.5, 0.0); m2_o[j] = SVector(x1, 0.0, 0.0); jnames[j] = "R$(c)_g"; scatter[j, 1] = bcol(sR); scatter[j, 2] = bcol(1)
        if c > 1
            sRp = 3 * (c - 2) + 4
            j += 1; slot1[j] = sRp; slot2[j] = sL; m1_o[j] = SVector(0.0, 0.0, 0.0); m2_o[j] = SVector(0.0, 0.0, 0.0); jnames[j] = "c$(c)"; scatter[j, 1] = bcol(sRp); scatter[j, 2] = bcol(sL)
        end
    end
    plan = ComponentPlanJL(
        collect(1:n_joints), jnames, body_ids, movable_slots,
        [5 * (i - 1) for i in 1:n_joints], fill(5, n_joints),
        scatter, 5 * n_joints, 7 * n_bodies,
    )
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of,
        slot1, slot2, jtype, nrows, m1_o, m2_o, m1_q, m2_q, axes,
        [plan], plan,
    )
end

function _set_chain_perturbed!(ws::WorkspaceJL, K::Int; seed::Float64=1.0)
    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.quat[1] = QUAT_ID
    for c in 1:K
        x0 = Float64(c - 1); x1 = Float64(c)
        ws.origin[3*(c-1)+2] = SVector(x0, 0.5, 0.0)
        ws.quat[3*(c-1)+2] = QUAT_ID
        ws.origin[3*(c-1)+3] = SVector(x0 + 0.5, 1.0, 0.0)
        ws.quat[3*(c-1)+3] = QUAT_ID
        ws.origin[3*(c-1)+4] = SVector(x1, 0.5, 0.0)
        ws.quat[3*(c-1)+4] = QUAT_ID
    end
    for b in 1:(3 * K)
        s = b + 1
        ws.origin[s] = ws.origin[s] + SVector(0.02 * sin(seed * 1.7 * b), 0.02 * cos(seed * 2.3 * b), 0.01 * sin(seed * 3.1 * b))
        ws.quat[s] = qmul(ws.quat[s], qfrom_rotvec(SVector(0.02 * cos(seed * 1.3 * b), 0.02 * sin(seed * 2.9 * b), 0.07 * sin(seed * 0.9 * b))))
    end
end

@testset "Sparse Pattern & Symbolic Factorization Reuse" begin

    @testset "(a) Sparse step equals dense step (~1e-10 rel) on 4-bar and K=15 chain" begin
        for (label, model, reset_fn, pin_body_idx) in (
            ("4-bar", _make_fourbar(), _reset_fourbar_perturbed!, 2),
            ("K=15 chain", _make_chain(15), ws -> _set_chain_perturbed!(ws, 15), 45),
        )
            ws = make_workspace(model)
            reset_fn(ws)
            plan = model.components[1]
            n_con = plan.n_residual_rows + length(plan.movable_slots)
            ncols = plan.ncols
            jw = 1e3

            Engine.evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
            tq = qfrom_rotvec(SVector(0.1, -0.2, 0.3))

            for pin_width in (0, 3, 6)
                pin_col = pin_width > 0 ? 7 * (pin_body_idx - 1) : nothing
                pin_sqrt = pin_width > 0 ? 2.5 : 0.0
                n_sys = n_con + pin_width

                # Build dense J and weighted residual
                J_dense = zeros(Float64, n_sys, ncols)
                Engine.assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, @view(J_dense[1:n_con, :]), jw)
                if pin_width > 0
                    Engine._write_pin_jacobian!(J_dense, n_con, pin_col, tq, pin_width == 6, pin_sqrt)
                end
                r_sys = zeros(Float64, n_sys)
                r_sys[1:n_con] .= ws.residual[1:n_con] .* jw
                if pin_width > 0
                    for i in 1:pin_width
                        r_sys[n_con + i] = 0.1 * i
                    end
                end

                # Cached sparse J
                sp_cache = get_sparse_plan_cache!(ws, model, plan, n_sys, pin_col, pin_width)
                J_sp = assemble_sparse!(sp_cache, plan, model, ws, ws.quat, jw, pin_sqrt, tq)
                @test Matrix(J_sp) == J_dense

                H_buf = zeros(Float64, ncols, ncols)
                g_buf = zeros(Float64, ncols)
                sys_buf = zeros(Float64, ncols, ncols)
                d_dense = zeros(Float64, ncols)
                d_sparse = zeros(Float64, ncols)

                for lam in (1e-8, 1e-3, 1.0, 1e2)
                    st_d = solve_dense_damped!(J_dense, r_sys, lam, H_buf, g_buf, d_dense, sys_buf)
                    st_s = solve_sparse_damped!(sp_cache.solver_cache, J_sp, r_sys, lam, d_sparse)
                    @test st_d.finite
                    @test st_s.finite
                    rel_err = norm(d_sparse - d_dense) / max(norm(d_dense), 1e-15)
                    @test rel_err < 1e-10
                end
            end

            # Full end-to-end assembly solve agreement
            ws_d = make_workspace(model)
            ws_s = make_workspace(model)
            reset_fn(ws_d)
            reset_fn(ws_s)
            rd = solve_assembly!(model, ws_d; max_iters=50, tol=1e-9, analyze=false, linear_solver="dense")
            rs = solve_assembly!(model, ws_s; max_iters=50, tol=1e-9, analyze=false, linear_solver="sparse")
            @test rd.converged && rs.converged
            @test rd.joint_feasible && rs.joint_feasible
            @test rs.max_residual < 1e-9
            max_pose_diff = maximum(norm(ws_d.origin[s] - ws_s.origin[s]) for s in plan.movable_slots)
            @test max_pose_diff < 1e-8
        end
    end

    @testset "(b) Cache & symbolic factorization reused across iterations, lam, poses, and drag" begin
        model = _make_chain(10)
        ws = make_workspace(model)
        plan = model.components[1]

        @test ws.sparse_cache_builds == 0

        # First assembly solve: builds exactly 1 plan cache and 1 CHOLMOD symbolic factor
        _set_chain_perturbed!(ws, 10; seed=1.0)
        res1 = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=false, linear_solver="sparse")
        @test res1.converged
        @test res1.iterations >= 2
        @test ws.sparse_cache_builds == 1

        n_con = plan.n_residual_rows + length(plan.movable_slots)
        sp_cache = get_sparse_plan_cache!(ws, model, plan, n_con, nothing, 0)
        @test ws.sparse_cache_builds == 1
        @test sp_cache.solver_cache.symbolic_builds == 1
        refacts_after_1 = sp_cache.solver_cache.chol_refactors
        @test refacts_after_1 >= res1.iterations

        # Second assembly solve with different perturbed pose: ZERO rebuilds
        _set_chain_perturbed!(ws, 10; seed=2.5)
        res2 = solve_assembly!(model, ws; max_iters=50, tol=1e-9, analyze=false, linear_solver="sparse")
        @test res2.converged
        @test ws.sparse_cache_builds == 1
        @test sp_cache.solver_cache.symbolic_builds == 1
        @test sp_cache.solver_cache.chol_refactors >= refacts_after_1 + res2.iterations

        # Changing only lam on the cached solver: ZERO rebuilds
        d_out = zeros(Float64, plan.ncols)
        r_tmp = ones(Float64, n_con) .* 1e-2
        refacts_before_lam = sp_cache.solver_cache.chol_refactors
        for lam in (1e-9, 1e-6, 1e-3, 1e0, 1e3)
            st = solve_sparse_damped!(sp_cache.solver_cache, sp_cache.J, r_tmp, lam, d_out)
            @test st.finite
        end
        @test ws.sparse_cache_builds == 1
        @test sp_cache.solver_cache.symbolic_builds == 1
        @test sp_cache.solver_cache.chol_refactors == refacts_before_lam + 5

        # Drag solves (pin_width = 3) reuse both the pin=3 cache and the pin=0 drag-projection cache
        drag_body = 30
        drag_slot = model.slot_of[drag_body]
        d1 = solve_drag!(model, ws, drag_body, ws.origin[drag_slot] + SVector(-0.02, 0.0, 0.0), QUAT_ID;
                         max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=false, linear_solver="sparse")
        @test d1.finite && d1.joint_feasible
        builds_after_drag1 = ws.sparse_cache_builds
        @test builds_after_drag1 == 2  # pin_width=0 (reused) + pin_width=3 (new)

        # Subsequent drag frames with varying target AND pin_weight cause ZERO rebuilds
        for i in 1:5
            th = 0.05 * sin(i * 0.4)
            tgt = SVector(10.0 - 0.5 * sin(th), 0.5 * cos(th), 0.0)
            di = solve_drag!(model, ws, drag_body, tgt, QUAT_ID;
                             max_iters=12, tol=1e-6, pin_weight=0.5 + 0.3 * i,
                             pin_orientation=false, linear_solver="sparse")
            @test di.finite && di.joint_feasible
        end
        @test ws.sparse_cache_builds == builds_after_drag1

        # Switching to pin_orientation=true (pin_width=6) creates one new cache entry, then reuses it
        d6a = solve_drag!(model, ws, drag_body, ws.origin[drag_slot] + SVector(-0.01, 0.0, 0.0), ws.quat[drag_slot];
                          max_iters=12, tol=1e-6, pin_weight=1.0, pin_orientation=true, linear_solver="sparse")
        @test d6a.finite && d6a.joint_feasible
        @test ws.sparse_cache_builds == builds_after_drag1 + 1
        d6b = solve_drag!(model, ws, drag_body, ws.origin[drag_slot] + SVector(0.01, 0.0, 0.0), ws.quat[drag_slot];
                          max_iters=12, tol=1e-6, pin_weight=2.0, pin_orientation=true, linear_solver="sparse")
        @test d6b.finite && d6b.joint_feasible
        @test ws.sparse_cache_builds == builds_after_drag1 + 1

        # Topology change (new PreparedModelJL) triggers a rebuild even on the same workspace
        model_new = _make_chain(10)
        _set_chain_perturbed!(ws, 10; seed=1.0)
        res_new = solve_assembly!(model_new, ws; max_iters=50, tol=1e-9, analyze=false, linear_solver="sparse")
        @test res_new.converged
        @test ws.sparse_cache_builds == builds_after_drag1 + 2
    end

    @testset "(c) Exact zero -> nonzero Jacobian entry transition handled without rebuild" begin
        model = _make_fourbar()
        ws = make_workspace(model)
        plan = model.components[1]
        n_con = plan.n_residual_rows + length(plan.movable_slots)
        ncols = plan.ncols

        # 1. Kinematic transition: exact aligned pose (many exact 0.0 entries) -> perturbed pose (nonzero)
        _reset_fourbar_exact!(ws)
        Engine.evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        sp_cache = get_sparse_plan_cache!(ws, model, plan, n_con, nothing, 0)
        J_sp = assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1.0, 0.0)
        nnz_fixed = nnz(J_sp)
        n_zeros_at_exact = count(==(0.0), J_sp.nzval)
        @test n_zeros_at_exact > 0  # structural zeros are preserved in CSC!

        # Solve at exact pose with a synthetic RHS
        r_test = [0.01 * sin(i) for i in 1:n_con]
        J_dense = zeros(Float64, n_con, ncols)
        H_buf = zeros(Float64, ncols, ncols)
        g_buf = zeros(Float64, ncols)
        sys_buf = zeros(Float64, ncols, ncols)
        d_dense = zeros(Float64, ncols)
        d_sparse = zeros(Float64, ncols)

        Engine.assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_dense, 1.0)
        solve_dense_damped!(J_dense, r_test, 1e-3, H_buf, g_buf, d_dense, sys_buf)
        solve_sparse_damped!(sp_cache.solver_cache, J_sp, r_test, 1e-3, d_sparse)
        @test norm(d_sparse - d_dense) / max(norm(d_dense), 1e-15) < 1e-10

        # Transition to perturbed pose where previously-zero entries become nonzero
        _reset_fourbar_perturbed!(ws)
        Engine.evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        builds_before = ws.sparse_cache_builds
        sym_before = sp_cache.solver_cache.symbolic_builds

        assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1.0, 0.0)
        @test nnz(J_sp) == nnz_fixed
        @test count(==(0.0), J_sp.nzval) < n_zeros_at_exact
        @test ws.sparse_cache_builds == builds_before
        @test sp_cache.solver_cache.symbolic_builds == sym_before

        Engine.assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_dense, 1.0)
        @test Matrix(J_sp) == J_dense
        solve_dense_damped!(J_dense, r_test, 1e-3, H_buf, g_buf, d_dense, sys_buf)
        solve_sparse_damped!(sp_cache.solver_cache, J_sp, r_test, 1e-3, d_sparse)
        @test norm(d_sparse - d_dense) / max(norm(d_dense), 1e-15) < 1e-10

        # 2. Explicit controlled block entry: 0.0 in iter 1 -> 3.7 in iter 2 -> 0.0 in iter 3
        B_zero_entry = SMatrix{6,7,Float64}(
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        B_nz_entry = SMatrix{6,7,Float64}(
            1.0, 3.7, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        ws.blocks2[1] = B_zero_entry
        assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1.0, 0.0)
        @test J_sp[2, 1] == 0.0
        Engine.assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_dense, 1.0)
        solve_dense_damped!(J_dense, r_test, 1e-3, H_buf, g_buf, d_dense, sys_buf)
        solve_sparse_damped!(sp_cache.solver_cache, J_sp, r_test, 1e-3, d_sparse)
        @test norm(d_sparse - d_dense) / max(norm(d_dense), 1e-15) < 1e-10

        ws.blocks2[1] = B_nz_entry
        assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1.0, 0.0)
        @test J_sp[2, 1] == 3.7
        Engine.assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_dense, 1.0)
        solve_dense_damped!(J_dense, r_test, 1e-3, H_buf, g_buf, d_dense, sys_buf)
        solve_sparse_damped!(sp_cache.solver_cache, J_sp, r_test, 1e-3, d_sparse)
        @test norm(d_sparse - d_dense) / max(norm(d_dense), 1e-15) < 1e-10
        @test ws.sparse_cache_builds == builds_before
        @test sp_cache.solver_cache.symbolic_builds == sym_before
    end

    @testset "(d) Zero-allocation inner assembly/normal-eq update, 3-row spherical joint, and UMFPACK fallback" begin
        # Zero-allocation check for assemble_sparse! and update_normal_equations!
        model = _make_chain(10)
        ws = make_workspace(model)
        plan = model.components[1]
        n_con = plan.n_residual_rows + length(plan.movable_slots)
        _set_chain_perturbed!(ws, 10)
        Engine.evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        sp_cache = get_sparse_plan_cache!(ws, model, plan, n_con, nothing, 0)
        r_view = @view ws.weighted[1:n_con]
        r_view .= ws.residual[1:n_con]

        # Warmup
        assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1e3, 0.0)
        update_normal_equations!(sp_cache.solver_cache, sp_cache.J, r_view, 1e-3)

        @test (@allocated assemble_sparse!(sp_cache, plan, model, ws, ws.quat, 1e3, 0.0)) == 0
        @test (@allocated update_normal_equations!(sp_cache.solver_cache, sp_cache.J, r_view, 1e-3)) == 0

        # Mixed 3-row spherical + 5-row revolute joint model
        axZ = SVector(0.0, 0.0, 1.0)
        sph_plan = ComponentPlanJL(
            [1, 2], ["sph", "rev"], [1, 2], [2, 3],
            [0, 3], [3, 5], [-1 0; 0 7], 8, 14,
        )
        sph_model = PreparedModelJL(
            3, 2, [1, 2], Dict(1 => 2, 2 => 3),
            [1, 2], [2, 3], [JT_SPHERICAL, JT_REVOLUTE], [3, 5],
            [SVector(0.0, 0.0, 0.0), SVector(0.5, 0.0, 0.0)],
            [SVector(-0.5, 0.0, 0.0), SVector(-0.5, 0.0, 0.0)],
            [QUAT_ID, QUAT_ID], [QUAT_ID, QUAT_ID], [axZ, axZ], [sph_plan], sph_plan,
        )
        ws_sph = make_workspace(sph_model)
        ws_sph.origin[1] = SVector(0.0, 0.0, 0.0); ws_sph.quat[1] = QUAT_ID
        ws_sph.origin[2] = SVector(0.6, 0.1, -0.05); ws_sph.quat[2] = qfrom_rotvec(SVector(0.1, -0.1, 0.2))
        ws_sph.origin[3] = SVector(1.5, 0.2, 0.05); ws_sph.quat[3] = qfrom_rotvec(SVector(-0.05, 0.15, -0.1))
        res_sph = solve_assembly!(sph_model, ws_sph; max_iters=50, tol=1e-9, analyze=false, linear_solver="sparse")
        @test res_sph.converged && res_sph.joint_feasible && res_sph.max_residual < 1e-9

        # UMFPACK fallback when CHOLMOD fails (indefinite damping lam < 0 forces non-SPD matrix that LU can solve)
        J_small = sparse([1, 2, 1, 2], [1, 1, 2, 2], [1.0, 0.0, 0.0, 1.0], 2, 2)
        sc = make_sparse_normal_cache(J_small)
        r_small = [2.0, -3.0]
        d_small = zeros(Float64, 2)
        # With lam = -2.0, A = diag(1 - 2, 1 - 2) = diag(-1, -1): non-SPD -> CHOLMOD fails -> UMFPACK succeeds!
        st1 = solve_sparse_damped!(sc, J_small, r_small, -2.0, d_small)
        @test st1.finite
        @test st1.factorization == "umfpack"
        @test sc.umf_builds == 1
        @test sc.umf_refactors == 0
        @test norm(d_small - [2.0, -3.0]) < 1e-12

        # Second UMFPACK fallback reuses symbolic LU factorization via lu!
        st2 = solve_sparse_damped!(sc, J_small, r_small, -3.0, d_small)
        @test st2.finite
        @test st2.factorization == "umfpack"
        @test sc.umf_builds == 1
        @test sc.umf_refactors == 1
        @test norm(d_small - [1.0, -1.5]) < 1e-12

        # Singular matrix (both CHOLMOD and UMFPACK fail cleanly with expected LinearStep)
        st_fail = solve_sparse_damped!(sc, J_small, r_small, -1.0, d_small)
        @test !st_fail.finite
        @test st_fail.failure_reason == "sparse_factorization_failed"
        @test all(==(0.0), d_small)
    end
end
