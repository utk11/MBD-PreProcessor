module Engine

using LinearAlgebra
using SparseArrays
using StaticArrays
using ..SO3
using ..Constraints
using ..LinearSolvers

export ComponentPlanJL, PreparedModelJL, SparsePlanCache, WorkspaceJL, PhaseTraceJL, SolveResultJL
export make_workspace, get_sparse_plan_cache!, assemble_sparse!, solve_assembly!, solve_drag!, diagnose_model!

const LAM0 = 1e-3
const LAM_MIN = 1e-9
const LAM_MAX = 1e6
const ACCEPT_REL = 1e-8
const DRAG_MAX_ROTATION = 0.1

struct ComponentPlanJL
    joint_indices::Vector{Int}          # 1-based global joint indices
    joint_names::Vector{String}
    movable_body_ids::Vector{Int}
    movable_slots::Vector{Int}          # 1-based slots (slot 1 = ground)
    row_offset::Vector{Int}             # 0-based row offset for each local joint
    row_counts::Vector{Int}             # 3 or 6 per local joint
    scatter_col::Matrix{Int}            # (n_local_joints, 2), 0-based col or -1
    n_residual_rows::Int
    ncols::Int
end

struct PreparedModelJL
    n_slots::Int
    n_joints::Int
    body_ids::Vector{Int}
    slot_of::Dict{Int,Int}              # body_id -> 1-based slot (ground is slot 1)
    slot1::Vector{Int}                  # 1-based per joint
    slot2::Vector{Int}                  # 1-based per joint
    joint_type::Vector{Int32}
    n_rows::Vector{Int}
    marker1_o::Vector{SVector{3,Float64}}
    marker2_o::Vector{SVector{3,Float64}}
    marker1_R::Vector{SMatrix{3,3,Float64}}
    marker2_R::Vector{SMatrix{3,3,Float64}}
    axis_local::Vector{SVector{3,Float64}}
    components::Vector{ComponentPlanJL}
    analysis_plan::ComponentPlanJL
end

"""
Fixed structural sparse Jacobian, scatter map, and cached normal-equations solver
for one `(model, plan, pin_col, pin_width)` combination.
"""
struct SparsePlanCache
    model::PreparedModelJL
    plan::ComponentPlanJL
    pin_col::Int          # -1 if no pin, else 0-based pin column
    pin_width::Int        # 0, 3, or 6
    J::SparseMatrixCSC{Float64,Int}
    scatter_nz::Vector{Int}
    has_duplicates::Bool
    pin_nz::Vector{Int}
    solver_cache::SparseNormalCache
end

mutable struct WorkspaceJL
    origin::Vector{SVector{3,Float64}}
    rotation::Vector{SMatrix{3,3,Float64}}
    trial_origin::Vector{SVector{3,Float64}}
    trial_rotation::Vector{SMatrix{3,3,Float64}}
    residual::Vector{Float64}
    weighted::Vector{Float64}
    blocks1::Vector{SMatrix{6,6,Float64}}
    blocks2::Vector{SMatrix{6,6,Float64}}
    jacobian::Matrix{Float64}
    normal::Matrix{Float64}
    system::Matrix{Float64}
    gradient::Vector{Float64}
    delta::Vector{Float64}
    # Sparse assembly buffers (CSC triplets, used only during one-time pattern builds)
    sp_I::Vector{Int}
    sp_J::Vector{Int}
    sp_V::Vector{Float64}
    # Cached fixed-pattern sparse Jacobians & symbolic factorizations per (model, plan, pin_col, pin_width)
    sparse_cache::Dict{Tuple{UInt,UInt,Int,Int},SparsePlanCache}
    sparse_cache_builds::Int
end

function make_workspace(model::PreparedModelJL)::WorkspaceJL
    max_rows = max(model.analysis_plan.n_residual_rows, 1) + 6
    max_cols = max(model.analysis_plan.ncols, 1)
    for c in model.components
        max_rows = max(max_rows, c.n_residual_rows + 6)
        max_cols = max(max_cols, c.ncols)
    end
    I3 = SMatrix{3,3,Float64}(I)
    z3 = zero(SVector{3,Float64})
    z66 = zero(SMatrix{6,6,Float64})
    return WorkspaceJL(
        fill(z3, model.n_slots),
        fill(I3, model.n_slots),
        fill(z3, model.n_slots),
        fill(I3, model.n_slots),
        zeros(Float64, max_rows),
        zeros(Float64, max_rows),
        fill(z66, max(model.n_joints, 1)),
        fill(z66, max(model.n_joints, 1)),
        zeros(Float64, max_rows, max_cols),
        zeros(Float64, max_cols, max_cols),
        zeros(Float64, max_cols, max_cols),
        zeros(Float64, max_cols),
        zeros(Float64, max_cols),
        Int[],
        Int[],
        Float64[],
        Dict{Tuple{UInt,UInt,Int,Int},SparsePlanCache}(),
        0,
    )
end

mutable struct PhaseTraceJL
    enabled::Bool
    phases_s::Dict{String,Float64}
    iterations::Int
    accepted_steps::Int
    rejected_steps::Int
    linear_solves::Int
    linear_iterations::Int
    linear_failures::Int
    linear_solver::String
    last_step_norm::Float64
    pin_error::Union{Nothing,Float64}
    joint_feasible::Bool
    numerical_failure::Bool
    failure_reason::String
end

function PhaseTraceJL(enabled::Bool)
    return PhaseTraceJL(
        enabled, Dict{String,Float64}(), 0, 0, 0, 0, 0, 0, "", 0.0, nothing, false, false, ""
    )
end

@inline function _add_phase!(tr::PhaseTraceJL, name::String, dt::Float64)
    if tr.enabled
        tr.phases_s[name] = get(tr.phases_s, name, 0.0) + dt
    end
end

struct SolveResultJL
    converged::Bool
    finite::Bool
    joint_feasible::Bool
    iterations::Int
    final_residual_norm::Float64
    max_residual::Float64
    per_joint_residual::Dict{String,Float64}
    moved_bodies::Vector{Int}
    redundant_joints::Vector{String}
    dof::Union{Nothing,Int}
    target_error::Union{Nothing,Float64}
    message::String
    wall_s::Float64
    trace::PhaseTraceJL
    poses::Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}
end

"""Evaluate residuals (and optionally ForwardDiff AD Jacobian blocks) for a component."""
function evaluate_plan!(
    model::PreparedModelJL,
    origin::Vector{SVector{3,Float64}},
    rotation::Vector{SMatrix{3,3,Float64}},
    plan::ComponentPlanJL,
    residual_out::Vector{Float64},
    blocks1_out::Vector{SMatrix{6,6,Float64}},
    blocks2_out::Vector{SMatrix{6,6,Float64}},
    write_blocks::Bool,
)::Int
    cursor = 0
    @inbounds for local_i in eachindex(plan.joint_indices)
        k = plan.joint_indices[local_i]
        s1 = model.slot1[k]
        s2 = model.slot2[k]
        w = model.n_rows[k]
        if write_blocks
            res, J1, J2 = evaluate_joint_ad(
                model.joint_type[k],
                origin[s1], rotation[s1],
                origin[s2], rotation[s2],
                model.marker1_o[k], model.marker1_R[k],
                model.marker2_o[k], model.marker2_R[k],
                model.axis_local[k],
            )
            blocks1_out[k] = J1
            blocks2_out[k] = J2
        else
            res = evaluate_joint_residual(
                model.joint_type[k],
                origin[s1], rotation[s1],
                origin[s2], rotation[s2],
                model.marker1_o[k], model.marker1_R[k],
                model.marker2_o[k], model.marker2_R[k],
                model.axis_local[k],
            )
        end
        for r in 1:w
            residual_out[cursor + r] = res[r]
        end
        cursor += w
    end
    return cursor
end

"""Scatter local 6x6 AD blocks into the dense Jacobian buffer."""
function assemble_dense!(
    plan::ComponentPlanJL,
    model::PreparedModelJL,
    blocks1::Vector{SMatrix{6,6,Float64}},
    blocks2::Vector{SMatrix{6,6,Float64}},
    J::AbstractMatrix{Float64},
    joint_weight::Float64,
)
    fill!(J, 0.0)
    @inbounds for local_i in eachindex(plan.joint_indices)
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        c1 = plan.scatter_col[local_i, 1]
        if c1 >= 0
            B1 = blocks1[k]
            for c in 1:6, r in 1:w
                J[row0 + r, c1 + c] += joint_weight * B1[r, c]
            end
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            B2 = blocks2[k]
            for c in 1:6, r in 1:w
                J[row0 + r, c2 + c] += joint_weight * B2[r, c]
            end
        end
    end
end

@inline function _find_csc_nz(J::SparseMatrixCSC{Float64,Int}, row::Int, col::Int)::Int
    lo = J.colptr[col]
    hi = J.colptr[col + 1] - 1
    idx = searchsortedfirst(J.rowval, row, lo, hi, Base.Order.Forward)
    @assert idx <= hi && J.rowval[idx] == row
    return idx
end

"""
Build the fixed structural CSC pattern of `J` (keeping all structural entries,
including exact zeros and optional pin rows), its scatter index map, and its
cached normal-equations + CHOLMOD symbolic factorization once per plan/pin shape.
"""
function _build_sparse_plan_cache(
    model::PreparedModelJL,
    plan::ComponentPlanJL,
    ws::WorkspaceJL,
    n_system::Int,
    pin_col_key::Int,
    pin_width::Int,
)::SparsePlanCache
    I_buf = ws.sp_I
    J_buf = ws.sp_J
    V_buf = ws.sp_V
    empty!(I_buf)
    empty!(J_buf)
    empty!(V_buf)

    n_loc = length(plan.joint_indices)
    est_nnz = 72 * n_loc + pin_width
    sizehint!(I_buf, est_nnz)
    sizehint!(J_buf, est_nnz)
    sizehint!(V_buf, est_nnz)

    has_dup = false
    @inbounds for local_i in 1:n_loc
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        c1 = plan.scatter_col[local_i, 1]
        c2 = plan.scatter_col[local_i, 2]
        if c1 >= 0 && c1 == c2
            has_dup = true
        end
        if c1 >= 0
            for c in 1:6, r in 1:w
                push!(I_buf, row0 + r)
                push!(J_buf, c1 + c)
                push!(V_buf, 1.0)
            end
        end
        if c2 >= 0
            for c in 1:6, r in 1:w
                push!(I_buf, row0 + r)
                push!(J_buf, c2 + c)
                push!(V_buf, 1.0)
            end
        end
    end

    if pin_col_key >= 0 && pin_width > 0
        row0 = plan.n_residual_rows
        for i in 1:pin_width
            push!(I_buf, row0 + i)
            push!(J_buf, pin_col_key + i)
            push!(V_buf, 1.0)
        end
    end

    J = sparse(I_buf, J_buf, V_buf, n_system, plan.ncols)
    if nnz(J) < length(I_buf)
        has_dup = true
    end

    # Precompute scatter map: (local_i, endpoint, c, r) -> index in J.nzval
    scatter_nz = Int[]
    sizehint!(scatter_nz, 72 * n_loc)
    @inbounds for local_i in 1:n_loc
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        c1 = plan.scatter_col[local_i, 1]
        if c1 >= 0
            for c in 1:6, r in 1:w
                push!(scatter_nz, _find_csc_nz(J, row0 + r, c1 + c))
            end
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            for c in 1:6, r in 1:w
                push!(scatter_nz, _find_csc_nz(J, row0 + r, c2 + c))
            end
        end
    end

    pin_nz = Int[]
    if pin_col_key >= 0 && pin_width > 0
        sizehint!(pin_nz, pin_width)
        row0 = plan.n_residual_rows
        for i in 1:pin_width
            push!(pin_nz, _find_csc_nz(J, row0 + i, pin_col_key + i))
        end
    end

    solver_cache = make_sparse_normal_cache(J)
    return SparsePlanCache(
        model, plan, pin_col_key, pin_width,
        J, scatter_nz, has_dup, pin_nz, solver_cache,
    )
end

"""Retrieve or build the cached fixed-pattern sparse Jacobian and solver state."""
function get_sparse_plan_cache!(
    ws::WorkspaceJL,
    model::PreparedModelJL,
    plan::ComponentPlanJL,
    n_system::Int,
    pin_col::Union{Nothing,Int},
    pin_width::Int,
)::SparsePlanCache
    pin_col_key = (pin_col === nothing || pin_width <= 0) ? -1 : pin_col
    pw = (pin_col === nothing || pin_width <= 0) ? 0 : pin_width
    key = (objectid(model), objectid(plan), pin_col_key, pw)
    cached = get(ws.sparse_cache, key, nothing)
    if cached !== nothing && cached.model === model && cached.plan === plan &&
       size(cached.J, 1) == n_system && size(cached.J, 2) == plan.ncols
        return cached
    end
    entry = _build_sparse_plan_cache(model, plan, ws, n_system, pin_col_key, pw)
    ws.sparse_cache[key] = entry
    ws.sparse_cache_builds += 1
    return entry
end

"""Overwrite the fixed-pattern sparse Jacobian's `nzval` in place (allocation-free)."""
function assemble_sparse!(
    cache::SparsePlanCache,
    plan::ComponentPlanJL,
    model::PreparedModelJL,
    ws::WorkspaceJL,
    joint_weight::Float64,
    pin_sqrt::Float64,
)::SparseMatrixCSC{Float64,Int}
    nz = cache.J.nzval
    snz = cache.scatter_nz
    blocks1 = ws.blocks1
    blocks2 = ws.blocks2
    jidx = plan.joint_indices
    nrows_arr = model.n_rows
    scol = plan.scatter_col
    pos = 0

    if cache.has_duplicates
        fill!(nz, 0.0)
        @inbounds for local_i in eachindex(jidx)
            k = jidx[local_i]
            w = nrows_arr[k]
            c1 = scol[local_i, 1]
            if c1 >= 0
                B1 = blocks1[k]::SMatrix{6,6,Float64,36}
                for c in 1:6, r in 1:w
                    pos += 1
                    nz[snz[pos]] += joint_weight * B1[r, c]
                end
            end
            c2 = scol[local_i, 2]
            if c2 >= 0
                B2 = blocks2[k]::SMatrix{6,6,Float64,36}
                for c in 1:6, r in 1:w
                    pos += 1
                    nz[snz[pos]] += joint_weight * B2[r, c]
                end
            end
        end
    else
        @inbounds for local_i in eachindex(jidx)
            k = jidx[local_i]
            w = nrows_arr[k]
            c1 = scol[local_i, 1]
            if c1 >= 0
                B1 = blocks1[k]::SMatrix{6,6,Float64,36}
                for c in 1:6, r in 1:w
                    pos += 1
                    nz[snz[pos]] = joint_weight * B1[r, c]
                end
            end
            c2 = scol[local_i, 2]
            if c2 >= 0
                B2 = blocks2[k]::SMatrix{6,6,Float64,36}
                for c in 1:6, r in 1:w
                    pos += 1
                    nz[snz[pos]] = joint_weight * B2[r, c]
                end
            end
        end
    end

    pin_nz = cache.pin_nz
    n_pin = length(pin_nz)
    if n_pin > 0
        @inbounds for i in 1:min(3, n_pin)
            nz[pin_nz[i]] = pin_sqrt
        end
        if n_pin == 6
            @inbounds for i in 4:6
                nz[pin_nz[i]] = -pin_sqrt
            end
        end
    end

    return cache.J
end

"""Compatibility wrapper returning the cached fixed-pattern sparse Jacobian updated in place."""
function assemble_sparse(
    plan::ComponentPlanJL,
    model::PreparedModelJL,
    ws::WorkspaceJL,
    joint_weight::Float64,
    n_system::Int,
    pin_col::Union{Nothing,Int},
    pin_width::Int,
    pin_sqrt::Float64,
)::SparseMatrixCSC{Float64,Int}
    cache = get_sparse_plan_cache!(ws, model, plan, n_system, pin_col, pin_width)
    return assemble_sparse!(cache, plan, model, ws, joint_weight, pin_sqrt)
end

@inline function _write_pin!(
    out::AbstractVector{Float64},
    row0::Int,
    p::SVector{3,Float64},
    R::SMatrix{3,3,Float64},
    target_p::SVector{3,Float64},
    target_R::SMatrix{3,3,Float64},
    pin_orientation::Bool,
    pin_sqrt::Float64,
)::Int
    dp = (p - target_p) * pin_sqrt
    @inbounds begin
        out[row0 + 1] = dp[1]
        out[row0 + 2] = dp[2]
        out[row0 + 3] = dp[3]
    end
    if !pin_orientation
        return 3
    end
    ang = log_so3(target_R * transpose(R)) * pin_sqrt
    @inbounds begin
        out[row0 + 4] = ang[1]
        out[row0 + 5] = ang[2]
        out[row0 + 6] = ang[3]
    end
    return 6
end

@inline function _write_pin_jacobian!(
    J::AbstractMatrix{Float64},
    row0::Int,
    col0::Int,
    pin_orientation::Bool,
    pin_sqrt::Float64,
)
    w = pin_orientation ? 6 : 3
    ncols = size(J, 2)
    @inbounds for c in 1:ncols, r in 1:w
        J[row0 + r, c] = 0.0
    end
    @inbounds for i in 1:3
        J[row0 + i, col0 + i] = pin_sqrt
    end
    if pin_orientation
        @inbounds for i in 4:6
            J[row0 + i, col0 + i] = -pin_sqrt
        end
    end
end

@inline function _weighted_norm(
    residual::AbstractVector{Float64},
    n_joint::Int,
    joint_weight::Float64,
    weighted::AbstractVector{Float64},
    pin_start::Int,
    pin_width::Int,
)::Float64
    s = 0.0
    @inbounds for i in 1:n_joint
        v = residual[i]
        s += v * v
    end
    total = (joint_weight * joint_weight) * s
    if pin_width > 0
        @inbounds for i in 1:pin_width
            v = weighted[pin_start + i]
            total += v * v
        end
    end
    if total < 0.0 || !isfinite(total)
        return Inf
    end
    return sqrt(total)
end

function _apply_trial!(ws::WorkspaceJL, slots::Vector{Int}, delta::AbstractVector{Float64})
    copyto!(ws.trial_origin, ws.origin)
    copyto!(ws.trial_rotation, ws.rotation)
    @inbounds for (idx, slot) in enumerate(slots)
        col = 6 * (idx - 1)
        dp = SVector{3,Float64}(delta[col + 1], delta[col + 2], delta[col + 3])
        dw = SVector{3,Float64}(delta[col + 4], delta[col + 5], delta[col + 6])
        p_new, R_new = apply_increment(ws.origin[slot], ws.rotation[slot], dp, dw)
        ws.trial_origin[slot] = p_new
        ws.trial_rotation[slot] = project_to_so3(R_new)
    end
end

function _accept_trial!(ws::WorkspaceJL, slots::Vector{Int})
    @inbounds for slot in slots
        ws.origin[slot] = ws.trial_origin[slot]
        ws.rotation[slot] = ws.trial_rotation[slot]
    end
end

function _project_current!(ws::WorkspaceJL, slots::Vector{Int})
    @inbounds for slot in slots
        ws.rotation[slot] = project_to_so3(ws.rotation[slot])
    end
end

function _poses_finite(ws::WorkspaceJL, body_ids::Vector{Int}, model::PreparedModelJL)::Bool
    @inbounds for bid in body_ids
        slot = model.slot_of[bid]
        if !all(isfinite, ws.origin[slot]) || !all(isfinite, ws.rotation[slot])
            return false
        end
    end
    return true
end

"""Retract a mouse-driven trial pose back onto the curved joint manifold."""
function _correct_drag_trial!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    tol::Float64,
    use_sparse::Bool,
    trace::PhaseTraceJL,
)
    nrows = plan.n_residual_rows
    ncols = plan.ncols
    if nrows == 0 || ncols == 0
        return
    end
    target_tol = min(tol * 0.1, 1e-8)
    J_view = @view ws.jacobian[1:nrows, 1:ncols]
    r_view = @view ws.weighted[1:nrows]
    H_view = @view ws.normal[1:ncols, 1:ncols]
    g_view = @view ws.gradient[1:ncols]
    d_view = @view ws.delta[1:ncols]
    sys_view = @view ws.system[1:ncols, 1:ncols]

    sp_cache = use_sparse ? get_sparse_plan_cache!(ws, model, plan, nrows, nothing, 0) : nothing

    for _ in 1:5
        evaluate_plan!(model, ws.trial_origin, ws.trial_rotation, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        max_r = 0.0
        @inbounds for i in 1:nrows
            v = ws.residual[i]
            if !isfinite(v)
                return
            end
            av = abs(v)
            if av > max_r
                max_r = av
            end
            ws.weighted[i] = v
        end
        if max_r <= target_tol
            return
        end

        if use_sparse
            sc = sp_cache::SparsePlanCache
            J_sp = assemble_sparse!(sc, plan, model, ws, 1.0, 0.0)
            step = solve_sparse_damped!(sc.solver_cache, J_sp, r_view, LAM_MIN, d_view)
        else
            assemble_dense!(plan, model, ws.blocks1, ws.blocks2, J_view, 1.0)
            step = solve_dense_damped!(J_view, r_view, LAM_MIN, H_view, g_view, d_view, sys_view)
        end
        trace.linear_solves += 1
        trace.linear_iterations += step.iterations
        trace.linear_failures += (step.finite ? 0 : 1)
        if !step.finite
            return
        end

        @inbounds for (idx, slot) in enumerate(plan.movable_slots)
            col = 6 * (idx - 1)
            dp = SVector{3,Float64}(d_view[col + 1], d_view[col + 2], d_view[col + 3])
            dw = SVector{3,Float64}(d_view[col + 4], d_view[col + 5], d_view[col + 6])
            p_new, R_new = apply_increment(ws.trial_origin[slot], ws.trial_rotation[slot], dp, dw)
            ws.trial_origin[slot] = p_new
            ws.trial_rotation[slot] = project_to_so3(R_new)
        end
    end
end

function _joint_norms(model::PreparedModelJL, ws::WorkspaceJL, plan::ComponentPlanJL)
    norms = Dict{String,Float64}()
    if plan.n_residual_rows == 0
        for name in plan.joint_names
            norms[name] = 0.0
        end
        return norms
    end
    evaluate_plan!(model, ws.origin, ws.rotation, plan, ws.residual, ws.blocks1, ws.blocks2, false)
    cursor = 0
    @inbounds for (local_i, name) in enumerate(plan.joint_names)
        w = plan.row_counts[local_i]
        s = 0.0
        for r in 1:w
            v = ws.residual[cursor + r]
            s += v * v
        end
        norms[name] = sqrt(s)
        cursor += w
    end
    return norms
end

function _rank(svals::Vector{Float64}, tol::Float64)::Int
    isempty(svals) && return 0
    thresh = max(tol, svals[1] * 1e-8)
    c = 0
    @inbounds for v in svals
        if v > thresh
            c += 1
        end
    end
    return c
end

function _analyze_plan(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    tol::Float64,
    trace::PhaseTraceJL,
)::Tuple{Vector{String},Int}
    t0 = trace.enabled ? time_ns() : UInt64(0)
    n_movable = length(plan.movable_body_ids)
    if n_movable == 0
        _add_phase!(trace, "diagnostics", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)
        return String[], 0
    end
    n_unknown = 6 * n_movable
    n_eq = plan.n_residual_rows
    if n_eq == 0
        _add_phase!(trace, "diagnostics", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)
        return String[], n_unknown
    end

    evaluate_plan!(model, ws.origin, ws.rotation, plan, ws.residual, ws.blocks1, ws.blocks2, true)
    J_full = zeros(Float64, n_eq, plan.ncols)
    assemble_dense!(plan, model, ws.blocks1, ws.blocks2, J_full, 1.0)
    svals = svdvals(J_full)
    rank = _rank(svals, tol)
    redundant = String[]
    if n_eq > rank
        start = 1
        for (name, count) in zip(plan.joint_names, plan.row_counts)
            stop = start + count - 1
            n_kept = n_eq - count
            if n_kept > 0
                reduced = Matrix{Float64}(undef, n_kept, plan.ncols)
                if start > 1
                    reduced[1:(start - 1), :] .= @view J_full[1:(start - 1), :]
                end
                if stop < n_eq
                    reduced[start:n_kept, :] .= @view J_full[(stop + 1):n_eq, :]
                end
                r_red = _rank(svdvals(reduced), tol)
            else
                r_red = 0
            end
            if r_red == rank
                push!(redundant, name)
            end
            start = stop + 1
        end
    end
    dof = max(0, n_unknown - rank)
    _add_phase!(trace, "diagnostics", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)
    return redundant, dof
end

"""Core fused Levenberg-Marquardt loop for one connected component."""
function _solve_plan!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    trace::PhaseTraceJL;
    max_iters::Int,
    tol::Float64,
    joint_weight::Float64,
    pin_body_id::Union{Nothing,Int},
    pin_target_o::SVector{3,Float64},
    pin_target_R::SMatrix{3,3,Float64},
    pin_weight::Float64,
    pin_orientation::Bool,
    use_sparse::Bool,
)
    n_joint = plan.n_residual_rows
    ncols = plan.ncols
    slots = plan.movable_slots

    pin_col::Union{Nothing,Int} = nothing
    pin_slot::Union{Nothing,Int} = nothing
    if pin_body_id !== nothing
        idx = findfirst(==(pin_body_id), plan.movable_body_ids)
        if idx !== nothing
            pin_col = 6 * (idx - 1)
            pin_slot = plan.movable_slots[idx]
        end
    end
    use_pin = pin_slot !== nothing
    pin_sqrt = use_pin ? sqrt(max(pin_weight, 0.0)) : 0.0
    pin_width = use_pin ? (pin_orientation ? 6 : 3) : 0
    n_system = n_joint + pin_width

    lam = LAM0
    if use_pin && pin_weight > 0.0
        joint_scale_sq = max(joint_weight * joint_weight, pin_weight)
        lam = max(LAM_MIN, LAM0 * pin_weight / joint_scale_sq)
    end

    converged = false
    iterations = 0
    jnorm = Inf
    jmax = Inf
    stopped_early = false
    numerical_failure = false
    accepted_pose_finite = true

    J_view = @view ws.jacobian[1:n_system, 1:ncols]
    J_joint_view = @view ws.jacobian[1:n_joint, 1:ncols]
    r_sys_view = @view ws.weighted[1:n_system]
    H_view = @view ws.normal[1:ncols, 1:ncols]
    g_view = @view ws.gradient[1:ncols]
    d_view = @view ws.delta[1:ncols]
    sys_view = @view ws.system[1:ncols, 1:ncols]

    sp_cache = (use_sparse && ncols > 0) ?
        get_sparse_plan_cache!(ws, model, plan, n_system, pin_col, pin_width) : nothing

    for iter in 1:max_iters
        t0 = trace.enabled ? time_ns() : UInt64(0)
        evaluate_plan!(model, ws.origin, ws.rotation, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        _add_phase!(trace, "evaluate", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)

        # Residual norms & finiteness check
        s2 = 0.0
        mx = 0.0
        ok = true
        @inbounds for i in 1:n_joint
            v = ws.residual[i]
            if !isfinite(v)
                ok = false
                break
            end
            s2 += v * v
            av = abs(v)
            if av > mx
                mx = av
            end
        end
        iterations = iter
        if !ok
            numerical_failure = true
            break
        end
        jnorm = sqrt(s2)
        jmax = mx
        trace.iterations += 1

        if ncols == 0
            converged = jmax < tol
            stopped_early = true
            break
        end

        @inbounds for i in 1:n_joint
            ws.weighted[i] = ws.residual[i] * joint_weight
        end
        if use_pin
            _write_pin!(
                ws.weighted, n_joint,
                ws.origin[pin_slot], ws.rotation[pin_slot],
                pin_target_o, pin_target_R,
                pin_orientation, pin_sqrt,
            )
        end
        if !all(isfinite, r_sys_view)
            numerical_failure = true
            break
        end

        # Assemble + linear solve
        if use_sparse
            sc = sp_cache::SparsePlanCache
            t1 = trace.enabled ? time_ns() : UInt64(0)
            J_sp = assemble_sparse!(sc, plan, model, ws, joint_weight, pin_sqrt)
            _add_phase!(trace, "assemble", trace.enabled ? (time_ns() - t1) * 1e-9 : 0.0)

            t2 = trace.enabled ? time_ns() : UInt64(0)
            step = solve_sparse_damped!(sc.solver_cache, J_sp, r_sys_view, lam, d_view)
            _add_phase!(trace, "linear", trace.enabled ? (time_ns() - t2) * 1e-9 : 0.0)
        else
            t1 = trace.enabled ? time_ns() : UInt64(0)
            assemble_dense!(plan, model, ws.blocks1, ws.blocks2, J_joint_view, joint_weight)
            if use_pin
                _write_pin_jacobian!(J_view, n_joint, pin_col, pin_orientation, pin_sqrt)
            end
            _add_phase!(trace, "assemble", trace.enabled ? (time_ns() - t1) * 1e-9 : 0.0)

            t2 = trace.enabled ? time_ns() : UInt64(0)
            step = solve_dense_damped!(J_view, r_sys_view, lam, H_view, g_view, d_view, sys_view)
            _add_phase!(trace, "linear", trace.enabled ? (time_ns() - t2) * 1e-9 : 0.0)
        end

        trace.linear_solves += 1
        trace.linear_iterations += step.iterations
        trace.linear_failures += (step.finite ? 0 : 1)
        trace.linear_solver = step.factorization
        if !isempty(step.failure_reason)
            trace.failure_reason = step.failure_reason
        end
        step_norm = step.step_norm
        trace.last_step_norm = step_norm

        if !step.finite
            trace.rejected_steps += 1
            lam = min(lam * 4.0, LAM_MAX)
            continue
        end

        # Clamp rotation step during dragging to stay on the local linkage branch
        if use_pin && pin_weight > 0.0
            max_turn = 0.0
            n_mov = length(slots)
            @inbounds for i in 1:n_mov
                col = 6 * (i - 1)
                tn = sqrt(d_view[col + 4]^2 + d_view[col + 5]^2 + d_view[col + 6]^2)
                if tn > max_turn
                    max_turn = tn
                end
            end
            if max_turn > DRAG_MAX_ROTATION
                frac = DRAG_MAX_ROTATION / max_turn
                d_view .*= frac
                step_norm *= frac
                trace.last_step_norm = step_norm
            end
        end

        pin_settled = (!use_pin || pin_weight <= 0.0 ||
                       norm(ws.origin[pin_slot] - pin_target_o) < tol)
        if jmax < tol && pin_settled && step_norm < max(tol, 1e-10)
            converged = true
            stopped_early = true
            break
        end

        old_norm = _weighted_norm(ws.residual, n_joint, joint_weight, ws.weighted, n_joint, pin_width)

        t3 = trace.enabled ? time_ns() : UInt64(0)
        _apply_trial!(ws, slots, d_view)
        _add_phase!(trace, "pose_update", trace.enabled ? (time_ns() - t3) * 1e-9 : 0.0)

        if use_pin && pin_weight > 0.0
            t4 = trace.enabled ? time_ns() : UInt64(0)
            _correct_drag_trial!(model, ws, plan, tol, use_sparse, trace)
            _add_phase!(trace, "drag_projection", trace.enabled ? (time_ns() - t4) * 1e-9 : 0.0)
        end

        t5 = trace.enabled ? time_ns() : UInt64(0)
        evaluate_plan!(model, ws.trial_origin, ws.trial_rotation, plan, ws.residual, ws.blocks1, ws.blocks2, false)
        _add_phase!(trace, "evaluate", trace.enabled ? (time_ns() - t5) * 1e-9 : 0.0)

        if use_pin
            _write_pin!(
                ws.weighted, n_joint,
                ws.trial_origin[pin_slot], ws.trial_rotation[pin_slot],
                pin_target_o, pin_target_R,
                pin_orientation, pin_sqrt,
            )
        end
        new_norm = _weighted_norm(ws.residual, n_joint, joint_weight, ws.weighted, n_joint, pin_width)

        if isfinite(new_norm) && new_norm < old_norm * (1.0 + ACCEPT_REL)
            _accept_trial!(ws, slots)
            trace.accepted_steps += 1
            lam = max(lam * 0.5, LAM_MIN)
            if !_poses_finite(ws, plan.movable_body_ids, model)
                accepted_pose_finite = false
                numerical_failure = true
                break
            end
        else
            t6 = trace.enabled ? time_ns() : UInt64(0)
            _project_current!(ws, slots)
            _add_phase!(trace, "pose_update", trace.enabled ? (time_ns() - t6) * 1e-9 : 0.0)
            trace.rejected_steps += 1
            lam = min(lam * 4.0, LAM_MAX)
        end
    end

    norms = Dict{String,Float64}()
    if !numerical_failure
        norms = _joint_norms(model, ws, plan)
        s2 = 0.0
        mx = 0.0
        @inbounds for i in 1:n_joint
            v = ws.residual[i]
            s2 += v * v
            av = abs(v)
            if av > mx
                mx = av
            end
        end
        jnorm = n_joint > 0 ? sqrt(s2) : 0.0
        jmax = n_joint > 0 ? mx : 0.0
        converged = converged || (jmax < max(tol * 10.0, 1e-6))
    else
        converged = false
    end

    pin_err = nothing
    if use_pin && !numerical_failure
        pin_err = norm(ws.origin[pin_slot] - pin_target_o)
        trace.pin_error = pin_err
    end

    finite = accepted_pose_finite && _poses_finite(ws, plan.movable_body_ids, model)
    if !finite
        numerical_failure = true
        converged = false
    end
    trace.numerical_failure = trace.numerical_failure || numerical_failure

    return (
        converged=converged,
        finite=finite && !numerical_failure,
        iterations=iterations,
        final_residual_norm=jnorm,
        max_residual=jmax,
        per_joint_residual=norms,
        moved_bodies=copy(plan.movable_body_ids),
        pin_error=pin_err,
    )
end

function _collect_poses(model::PreparedModelJL, ws::WorkspaceJL, body_ids::Vector{Int})
    poses = Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}()
    for bid in body_ids
        slot = model.slot_of[bid]
        poses[bid] = (ws.origin[slot], ws.rotation[slot])
    end
    return poses
end

function solve_assembly!(
    model::PreparedModelJL,
    ws::WorkspaceJL;
    max_iters::Int=50,
    tol::Float64=1e-9,
    joint_weight::Float64=1e3,
    analyze::Bool=true,
    diagnostics_tol::Float64=1e-8,
    linear_solver::String="dense",
    trace_enabled::Bool=false,
)::SolveResultJL
    t_start = time_ns()
    trace = PhaseTraceJL(trace_enabled)
    use_sparse = (linear_solver == "sparse" || linear_solver == "superlu")
    z3 = zero(SVector{3,Float64})
    I3 = SMatrix{3,3,Float64}(I)

    if model.n_joints == 0
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, Dict{String,Float64}(), Int[], String[], 0, nothing,
            "No joints to solve.", (time_ns() - t_start) * 1e-9, trace,
            Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}(),
        )
    end

    overall_conv = true
    overall_iters = 0
    overall_norm = 0.0
    overall_max = 0.0
    overall_finite = true
    per_joint = Dict{String,Float64}()
    moved = Int[]

    for plan in model.components
        r = _solve_plan!(
            model, ws, plan, trace;
            max_iters=max_iters, tol=tol, joint_weight=joint_weight,
            pin_body_id=nothing, pin_target_o=z3, pin_target_R=I3,
            pin_weight=0.0, pin_orientation=true, use_sparse=use_sparse,
        )
        overall_finite = overall_finite && r.finite
        overall_iters += r.iterations
        overall_conv = overall_conv && r.converged
        merge!(per_joint, r.per_joint_residual)
        append!(moved, r.moved_bodies)
        overall_norm = max(overall_norm, r.final_residual_norm)
        overall_max = max(overall_max, r.max_residual)
        if !r.finite
            break
        end
    end

    redundant = String[]
    dof::Union{Nothing,Int} = nothing
    if overall_finite && analyze
        redundant, dof = _analyze_plan(model, ws, model.analysis_plan, diagnostics_tol, trace)
    end

    msg = if !overall_finite
        overall_conv = false
        "Numerical failure"
    else
        overall_conv ? "Converged" : "Did not fully converge"
    end
    feasible = overall_finite && (overall_max < tol)
    trace.joint_feasible = feasible
    poses = overall_finite ? _collect_poses(model, ws, moved) : Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}()

    return SolveResultJL(
        overall_conv, overall_finite, feasible, overall_iters, overall_norm, overall_max,
        per_joint, moved, redundant, dof, nothing, msg, (time_ns() - t_start) * 1e-9, trace, poses,
    )
end

function solve_drag!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    dragged_body_id::Int,
    target_o::SVector{3,Float64},
    target_R::SMatrix{3,3,Float64};
    max_iters::Int=12,
    tol::Float64=1e-6,
    pin_weight::Float64=1.0,
    pin_orientation::Bool=false,
    joint_weight::Float64=1e3,
    analyze::Bool=false,
    diagnostics_tol::Float64=1e-8,
    linear_solver::String="dense",
    trace_enabled::Bool=false,
)::SolveResultJL
    t_start = time_ns()
    trace = PhaseTraceJL(trace_enabled)
    use_sparse = (linear_solver == "sparse" || linear_solver == "superlu")

    plan = nothing
    for c in model.components
        if dragged_body_id in c.movable_body_ids
            plan = c
            break
        end
    end
    if plan === nothing || plan.n_residual_rows == 0 || isempty(plan.movable_body_ids)
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, Dict{String,Float64}(), Int[], String[], nothing, 0.0,
            "Dragged body is not joint-constrained.", (time_ns() - t_start) * 1e-9, trace,
            Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}(),
        )
    end

    r = _solve_plan!(
        model, ws, plan, trace;
        max_iters=max_iters, tol=tol, joint_weight=joint_weight,
        pin_body_id=dragged_body_id, pin_target_o=target_o, pin_target_R=target_R,
        pin_weight=pin_weight, pin_orientation=pin_orientation, use_sparse=use_sparse,
    )

    redundant = String[]
    dof::Union{Nothing,Int} = nothing
    if r.finite && analyze
        redundant, dof = _analyze_plan(model, ws, plan, diagnostics_tol, trace)
    end

    if !r.finite
        return SolveResultJL(
            false, false, false, r.iterations, r.final_residual_norm, r.max_residual,
            r.per_joint_residual, Int[], String[], nothing, nothing,
            "Numerical failure", (time_ns() - t_start) * 1e-9, trace,
            Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}(),
        )
    end

    feasible = r.max_residual < tol
    trace.joint_feasible = feasible
    msg = r.converged ? "Converged" : "Did not fully converge"
    poses = _collect_poses(model, ws, r.moved_bodies)

    return SolveResultJL(
        r.converged, true, feasible, r.iterations, r.final_residual_norm, r.max_residual,
        r.per_joint_residual, r.moved_bodies, redundant, dof, r.pin_error, msg,
        (time_ns() - t_start) * 1e-9, trace, poses,
    )
end

function diagnose_model!(
    model::PreparedModelJL,
    ws::WorkspaceJL;
    tol::Float64=1e-9,
    diagnostics_tol::Float64=1e-8,
    trace_enabled::Bool=false,
)::SolveResultJL
    t_start = time_ns()
    trace = PhaseTraceJL(trace_enabled)
    if model.n_joints == 0
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, Dict{String,Float64}(), Int[], String[], 0, nothing,
            "No joints to analyze.", (time_ns() - t_start) * 1e-9, trace,
            Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}(),
        )
    end

    plan = model.analysis_plan
    norms = _joint_norms(model, ws, plan)
    n_j = plan.n_residual_rows
    s2 = 0.0
    mx = 0.0
    @inbounds for i in 1:n_j
        v = ws.residual[i]
        s2 += v * v
        av = abs(v)
        if av > mx
            mx = av
        end
    end
    jnorm = n_j > 0 ? sqrt(s2) : 0.0
    jmax = n_j > 0 ? mx : 0.0
    redundant, dof = _analyze_plan(model, ws, plan, diagnostics_tol, trace)
    finite = _poses_finite(ws, model.body_ids, model)
    conv = finite && (jmax < tol)
    trace.joint_feasible = conv

    return SolveResultJL(
        conv, finite, conv, 0, jnorm, jmax, norms, Int[], redundant, dof, nothing,
        finite ? "Diagnostics" : "Numerical failure", (time_ns() - t_start) * 1e-9, trace,
        Dict{Int,Tuple{SVector{3,Float64},SMatrix{3,3,Float64}}}(),
    )
end

end # module Engine
