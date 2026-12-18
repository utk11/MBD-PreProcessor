module Engine

using LinearAlgebra
using SparseArrays
using StaticArrays
using ..Quat
using ..Constraints
using ..LinearSolvers

export ComponentPlanJL, PreparedModelJL, SparsePlanCache, WorkspaceJL, PhaseTraceJL, SolveResultJL
export make_workspace, get_sparse_plan_cache!, assemble_sparse!, solve_assembly!, solve_drag!, diagnose_model!

const LAM0 = 1e-3
const LAM_MIN = 1e-9
const LAM_MAX = 1e6
const ACCEPT_REL = 1e-8
const DRAG_MAX_ROTATION = 0.1
const BlasInt = LinearAlgebra.BlasInt

struct ComponentPlanJL
    joint_indices::Vector{Int}          # 1-based global joint indices
    joint_names::Vector{String}
    movable_body_ids::Vector{Int}
    movable_slots::Vector{Int}          # 1-based slots (slot 1 = ground)
    row_offset::Vector{Int}             # 0-based row offset for each local joint
    row_counts::Vector{Int}             # exact row count (1, 3, 4, 5, or 6) per local joint
    scatter_col::Matrix{Int}            # (n_local_joints, 2), 0-based col (multiple of 7) or -1
    n_residual_rows::Int                # sum of joint row_counts (excluding norm rows)
    ncols::Int                          # 7 * length(movable_slots)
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
    marker1_q::Vector{SVector{4,Float64}}
    marker2_q::Vector{SVector{4,Float64}}
    axis_local::Vector{SVector{3,Float64}}
    components::Vector{ComponentPlanJL}
    analysis_plan::ComponentPlanJL
    param::Vector{Float64}              # per-joint scalar parameter (e.g. DISTANCE length)
end

function PreparedModelJL(
    n_slots::Int,
    n_joints::Int,
    body_ids::Vector{Int},
    slot_of::Dict{Int,Int},
    slot1::Vector{Int},
    slot2::Vector{Int},
    joint_type::Vector{Int32},
    n_rows::Vector{Int},
    marker1_o::Vector{SVector{3,Float64}},
    marker2_o::Vector{SVector{3,Float64}},
    marker1_q::Vector{SVector{4,Float64}},
    marker2_q::Vector{SVector{4,Float64}},
    axis_local::Vector{SVector{3,Float64}},
    components::Vector{ComponentPlanJL},
    analysis_plan::ComponentPlanJL,
)
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of, slot1, slot2, joint_type, n_rows,
        marker1_o, marker2_o, marker1_q, marker2_q, axis_local, components, analysis_plan,
        zeros(Float64, n_joints),
    )
end

"""
Fixed structural sparse Jacobian, scatter map, and cached normal-equations solver
for one `(model, plan, pin_col, pin_width)` combination.
"""
mutable struct SparsePlanCache
    model::PreparedModelJL
    plan::ComponentPlanJL
    pin_col::Int          # -1 if no pin, else 0-based pin column (multiple of 7)
    pin_width::Int        # 0, 3, or 6
    J::SparseMatrixCSC{Float64,Int}
    scatter_nz::Vector{Int}
    has_duplicates::Bool
    norm_nz::Vector{Int}  # 4 * n_movable entries for |q|^2 - 1 = 0 rows
    pin_nz::Vector{Int}   # 0, 3, or 15 entries (3 pos + 3x4 ori)
    solver_cache::SparseNormalCache
end

"""Preallocated scratch buffers for zero-allocation LAPACK SVD diagnostics in `_analyze_plan!`."""
mutable struct AnalysisScratch
    j_work::Vector{Float64}
    svals::Vector{Float64}
    work::Vector{Float64}
    iwork::Vector{BlasInt}
    u_dummy::Vector{Float64}
    vt_dummy::Vector{Float64}
    info::Base.RefValue{BlasInt}
end

function _make_analysis_scratch(max_m::Int, max_n::Int)::AnalysisScratch
    minmn = max(min(max_m, max_n), 1)
    return AnalysisScratch(
        Vector{Float64}(undef, max(max_m * max_n, 1)),
        Vector{Float64}(undef, minmn),
        Vector{Float64}(undef, 1),
        Vector{BlasInt}(undef, 8 * minmn),
        Vector{Float64}(undef, 1),
        Vector{Float64}(undef, 1),
        Ref{BlasInt}(0),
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
    phases = Dict{String,Float64}()
    sizehint!(phases, 8)
    return PhaseTraceJL(
        enabled, phases, 0, 0, 0, 0, 0, 0, "", 0.0, nothing, false, false, ""
    )
end

@inline function _reset_trace!(tr::PhaseTraceJL, enabled::Bool)
    tr.enabled = enabled
    empty!(tr.phases_s)
    tr.iterations = 0
    tr.accepted_steps = 0
    tr.rejected_steps = 0
    tr.linear_solves = 0
    tr.linear_iterations = 0
    tr.linear_failures = 0
    tr.linear_solver = ""
    tr.last_step_norm = 0.0
    tr.pin_error = nothing
    tr.joint_feasible = false
    tr.numerical_failure = false
    tr.failure_reason = ""
    return tr
end

@inline function _add_phase!(tr::PhaseTraceJL, name::String, dt::Float64)
    if tr.enabled
        tr.phases_s[name] = get(tr.phases_s, name, 0.0) + dt
    end
end

mutable struct WorkspaceJL
    origin::Vector{SVector{3,Float64}}
    quat::Vector{SVector{4,Float64}}
    trial_origin::Vector{SVector{3,Float64}}
    trial_quat::Vector{SVector{4,Float64}}
    residual::Vector{Float64}
    weighted::Vector{Float64}
    blocks1::Vector{SMatrix{6,7,Float64,42}}
    blocks2::Vector{SMatrix{6,7,Float64,42}}
    jacobian::Matrix{Float64}
    normal::Matrix{Float64}
    system::Matrix{Float64}
    gradient::Vector{Float64}
    delta::Vector{Float64}
    ipiv::Vector{BlasInt}
    # Sparse assembly buffers (CSC triplets, used only during one-time pattern builds)
    sp_I::Vector{Int}
    sp_J::Vector{Int}
    sp_V::Vector{Float64}
    # Cached fixed-pattern sparse Jacobians & symbolic factorizations per (model, plan, pin_col, pin_width)
    sparse_cache::Dict{Tuple{UInt,UInt,Int,Int},SparsePlanCache}
    sparse_cache_builds::Int
    # Reusable per-call output containers (valid until next solve on this workspace)
    trace::PhaseTraceJL
    per_joint_residual::Dict{String,Float64}
    moved_bodies::Vector{Int}
    redundant_joints::Vector{String}
    poses::Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}
    # Lazy scratch for SVD diagnostics (_analyze_plan!)
    analysis::Union{Nothing,AnalysisScratch}
end

function make_workspace(model::PreparedModelJL)::WorkspaceJL
    max_rows = max(model.analysis_plan.n_residual_rows + length(model.analysis_plan.movable_slots), 1) + 6
    max_cols = max(model.analysis_plan.ncols, 1)
    for c in model.components
        max_rows = max(max_rows, c.n_residual_rows + length(c.movable_slots) + 6)
        max_cols = max(max_cols, c.ncols)
    end
    z3 = zero(SVector{3,Float64})
    z67 = zero(SMatrix{6,7,Float64,42})
    per_joint = Dict{String,Float64}()
    sizehint!(per_joint, max(model.n_joints, 1))
    moved = Int[]
    sizehint!(moved, max(length(model.body_ids), 1))
    redundant = String[]
    sizehint!(redundant, max(model.n_joints, 1))
    poses = Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}()
    sizehint!(poses, max(length(model.body_ids), 1))
    return WorkspaceJL(
        fill(z3, model.n_slots),
        fill(QUAT_ID, model.n_slots),
        fill(z3, model.n_slots),
        fill(QUAT_ID, model.n_slots),
        zeros(Float64, max_rows),
        zeros(Float64, max_rows),
        fill(z67, max(model.n_joints, 1)),
        fill(z67, max(model.n_joints, 1)),
        zeros(Float64, max_rows, max_cols),
        zeros(Float64, max_cols, max_cols),
        zeros(Float64, max_cols, max_cols),
        zeros(Float64, max_cols),
        zeros(Float64, max_cols),
        Vector{BlasInt}(undef, max_cols),
        Int[],
        Int[],
        Float64[],
        Dict{Tuple{UInt,UInt,Int,Int},SparsePlanCache}(),
        0,
        PhaseTraceJL(false),
        per_joint,
        moved,
        redundant,
        poses,
        nothing,
    )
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
    poses::Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}
end

struct PlanSolveSummary
    converged::Bool
    finite::Bool
    iterations::Int
    final_residual_norm::Float64
    max_residual::Float64
    has_pin_error::Bool
    pin_error::Float64
end

"""
Evaluate joint residuals (and optionally ForwardDiff AD 6x7 Jacobian blocks) plus
per-body unit-norm residuals `q·q - 1` for a component.
Joint rows occupy `1:plan.n_residual_rows`, norm rows occupy
`(plan.n_residual_rows + 1):(plan.n_residual_rows + length(plan.movable_slots))`.
"""
function evaluate_plan!(
    model::PreparedModelJL,
    origin::Vector{SVector{3,Float64}},
    quat::Vector{SVector{4,Float64}},
    plan::ComponentPlanJL,
    residual_out::Vector{Float64},
    blocks1_out::Vector{SMatrix{6,7,Float64,42}},
    blocks2_out::Vector{SMatrix{6,7,Float64,42}},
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
                origin[s1], quat[s1],
                origin[s2], quat[s2],
                model.marker1_o[k], model.marker1_q[k],
                model.marker2_o[k], model.marker2_q[k],
                model.axis_local[k],
                model.param[k],
            )
            blocks1_out[k] = J1
            blocks2_out[k] = J2
        else
            res = evaluate_joint_residual(
                model.joint_type[k],
                origin[s1], quat[s1],
                origin[s2], quat[s2],
                model.marker1_o[k], model.marker1_q[k],
                model.marker2_o[k], model.marker2_q[k],
                model.axis_local[k],
                model.param[k],
            )
        end
        for r in 1:w
            residual_out[cursor + r] = res[r]
        end
        cursor += w
    end
    @inbounds for slot in plan.movable_slots
        q = quat[slot]
        cursor += 1
        residual_out[cursor] = dot(q, q) - 1.0
    end
    return cursor
end

"""Scatter local 6x7 AD blocks and unit-norm constraint rows into the dense Jacobian buffer."""
function assemble_dense!(
    plan::ComponentPlanJL,
    model::PreparedModelJL,
    blocks1::Vector{SMatrix{6,7,Float64,42}},
    blocks2::Vector{SMatrix{6,7,Float64,42}},
    quat::Vector{SVector{4,Float64}},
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
            for c in 1:7, r in 1:w
                J[row0 + r, c1 + c] += joint_weight * B1[r, c]
            end
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            B2 = blocks2[k]
            for c in 1:7, r in 1:w
                J[row0 + r, c2 + c] += joint_weight * B2[r, c]
            end
        end
    end
    n_joint = plan.n_residual_rows
    two_w = 2.0 * joint_weight
    @inbounds for (idx, slot) in enumerate(plan.movable_slots)
        q = quat[slot]
        row = n_joint + idx
        col = 7 * (idx - 1) + 3
        J[row, col + 1] = two_w * q[1]
        J[row, col + 2] = two_w * q[2]
        J[row, col + 3] = two_w * q[3]
        J[row, col + 4] = two_w * q[4]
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
including joint blocks, per-body norm rows, and optional pin rows), its scatter
index map, and its cached normal-equations + CHOLMOD symbolic factorization once
per plan/pin shape.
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
    n_mov = length(plan.movable_slots)
    n_joint = plan.n_residual_rows
    n_con = n_joint + n_mov
    est_nnz = 84 * n_loc + 4 * n_mov + (pin_width == 6 ? 15 : pin_width)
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
            for c in 1:7, r in 1:w
                push!(I_buf, row0 + r)
                push!(J_buf, c1 + c)
                push!(V_buf, 1.0)
            end
        end
        if c2 >= 0
            for c in 1:7, r in 1:w
                push!(I_buf, row0 + r)
                push!(J_buf, c2 + c)
                push!(V_buf, 1.0)
            end
        end
    end

    # Unit-norm constraint rows: |q|^2 - 1 = 0
    @inbounds for idx in 1:n_mov
        row = n_joint + idx
        col = 7 * (idx - 1) + 3
        for j in 1:4
            push!(I_buf, row)
            push!(J_buf, col + j)
            push!(V_buf, 1.0)
        end
    end

    # Optional drag pin rows
    if pin_col_key >= 0 && pin_width > 0
        row0 = n_con
        for i in 1:min(3, pin_width)
            push!(I_buf, row0 + i)
            push!(J_buf, pin_col_key + i)
            push!(V_buf, 1.0)
        end
        if pin_width == 6
            for c in 1:4, r in 1:3
                push!(I_buf, row0 + 3 + r)
                push!(J_buf, pin_col_key + 3 + c)
                push!(V_buf, 1.0)
            end
        end
    end

    J = sparse(I_buf, J_buf, V_buf, n_system, plan.ncols)
    if nnz(J) < length(I_buf)
        has_dup = true
    end

    # Precompute scatter map: (local_i, endpoint, c, r) -> index in J.nzval
    scatter_nz = Int[]
    sizehint!(scatter_nz, 84 * n_loc)
    @inbounds for local_i in 1:n_loc
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        c1 = plan.scatter_col[local_i, 1]
        if c1 >= 0
            for c in 1:7, r in 1:w
                push!(scatter_nz, _find_csc_nz(J, row0 + r, c1 + c))
            end
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            for c in 1:7, r in 1:w
                push!(scatter_nz, _find_csc_nz(J, row0 + r, c2 + c))
            end
        end
    end

    norm_nz = Vector{Int}(undef, 4 * n_mov)
    @inbounds for idx in 1:n_mov
        row = n_joint + idx
        col = 7 * (idx - 1) + 3
        base = 4 * (idx - 1)
        for j in 1:4
            norm_nz[base + j] = _find_csc_nz(J, row, col + j)
        end
    end

    pin_nz = Int[]
    if pin_col_key >= 0 && pin_width > 0
        sizehint!(pin_nz, pin_width == 6 ? 15 : 3)
        row0 = n_con
        for i in 1:min(3, pin_width)
            push!(pin_nz, _find_csc_nz(J, row0 + i, pin_col_key + i))
        end
        if pin_width == 6
            for c in 1:4, r in 1:3
                push!(pin_nz, _find_csc_nz(J, row0 + 3 + r, pin_col_key + 3 + c))
            end
        end
    end

    solver_cache = make_sparse_normal_cache(J)
    return SparsePlanCache(
        model, plan, pin_col_key, pin_width,
        J, scatter_nz, has_dup, norm_nz, pin_nz, solver_cache,
    )
end

"""Retrieve or build the cached fixed-pattern sparse Jacobian and solver state."""
function get_sparse_plan_cache!(
    ws::WorkspaceJL,
    model::PreparedModelJL,
    plan::ComponentPlanJL,
    n_system::Int,
    pin_col::Int,
    pin_width::Int,
)::SparsePlanCache
    pin_col_key = (pin_col < 0 || pin_width <= 0) ? -1 : pin_col
    pw = (pin_col < 0 || pin_width <= 0) ? 0 : pin_width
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

@inline function get_sparse_plan_cache!(
    ws::WorkspaceJL,
    model::PreparedModelJL,
    plan::ComponentPlanJL,
    n_system::Int,
    pin_col::Nothing,
    pin_width::Int,
)::SparsePlanCache
    return get_sparse_plan_cache!(ws, model, plan, n_system, -1, 0)
end

"""3x4 Jacobian of `vec(conj(target_q) ⊗ q)` with respect to `q = (w, x, y, z)`."""
@inline function _pin_ori_jacobian(target_q::SVector{4,Float64})::SMatrix{3,4,Float64,12}
    tw = target_q[1]
    tx = -target_q[2]
    ty = -target_q[3]
    tz = -target_q[4]
    return @SMatrix [
        tx   tw  -tz   ty;
        ty   tz   tw  -tx;
        tz  -ty   tx   tw
    ]
end

"""Overwrite the fixed-pattern sparse Jacobian's `nzval` in place (allocation-free)."""
function assemble_sparse!(
    cache::SparsePlanCache,
    plan::ComponentPlanJL,
    model::PreparedModelJL,
    ws::WorkspaceJL,
    quat::Vector{SVector{4,Float64}},
    joint_weight::Float64,
    pin_sqrt::Float64,
    pin_target_q::SVector{4,Float64}=QUAT_ID,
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
                B1 = blocks1[k]::SMatrix{6,7,Float64,42}
                for c in 1:7, r in 1:w
                    pos += 1
                    nz[snz[pos]] += joint_weight * B1[r, c]
                end
            end
            c2 = scol[local_i, 2]
            if c2 >= 0
                B2 = blocks2[k]::SMatrix{6,7,Float64,42}
                for c in 1:7, r in 1:w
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
                B1 = blocks1[k]::SMatrix{6,7,Float64,42}
                for c in 1:7, r in 1:w
                    pos += 1
                    nz[snz[pos]] = joint_weight * B1[r, c]
                end
            end
            c2 = scol[local_i, 2]
            if c2 >= 0
                B2 = blocks2[k]::SMatrix{6,7,Float64,42}
                for c in 1:7, r in 1:w
                    pos += 1
                    nz[snz[pos]] = joint_weight * B2[r, c]
                end
            end
        end
    end

    # Unit-norm constraint rows
    norm_nz = cache.norm_nz
    two_w = 2.0 * joint_weight
    @inbounds for (idx, slot) in enumerate(plan.movable_slots)
        q = quat[slot]
        base = 4 * (idx - 1)
        nz[norm_nz[base + 1]] = two_w * q[1]
        nz[norm_nz[base + 2]] = two_w * q[2]
        nz[norm_nz[base + 3]] = two_w * q[3]
        nz[norm_nz[base + 4]] = two_w * q[4]
    end

    pin_nz = cache.pin_nz
    n_pin = length(pin_nz)
    if n_pin > 0
        @inbounds for i in 1:3
            nz[pin_nz[i]] = pin_sqrt
        end
        if n_pin == 15
            Jo = _pin_ori_jacobian(pin_target_q)
            pidx = 3
            @inbounds for c in 1:4, r in 1:3
                pidx += 1
                nz[pin_nz[pidx]] = pin_sqrt * Jo[r, c]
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
    pin_target_q::SVector{4,Float64}=QUAT_ID,
)::SparseMatrixCSC{Float64,Int}
    cache = get_sparse_plan_cache!(ws, model, plan, n_system, pin_col, pin_width)
    return assemble_sparse!(cache, plan, model, ws, ws.quat, joint_weight, pin_sqrt, pin_target_q)
end

@inline function _write_pin!(
    out::AbstractVector{Float64},
    row0::Int,
    p::SVector{3,Float64},
    q::SVector{4,Float64},
    target_p::SVector{3,Float64},
    target_q::SVector{4,Float64},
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
    ang = qvec(qmul(qconj(target_q), q)) * pin_sqrt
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
    target_q::SVector{4,Float64},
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
        Jo = _pin_ori_jacobian(target_q)
        @inbounds for c in 1:4, r in 1:3
            J[row0 + 3 + r, col0 + 3 + c] = pin_sqrt * Jo[r, c]
        end
    end
end

@inline function _weighted_norm(
    residual::AbstractVector{Float64},
    n_con::Int,
    joint_weight::Float64,
    weighted::AbstractVector{Float64},
    pin_start::Int,
    pin_width::Int,
)::Float64
    s = 0.0
    @inbounds for i in 1:n_con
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
    copyto!(ws.trial_quat, ws.quat)
    @inbounds for (idx, slot) in enumerate(slots)
        col = 7 * (idx - 1)
        dp = SVector{3,Float64}(delta[col + 1], delta[col + 2], delta[col + 3])
        dq = SVector{4,Float64}(delta[col + 4], delta[col + 5], delta[col + 6], delta[col + 7])
        ws.trial_origin[slot] = ws.origin[slot] + dp
        ws.trial_quat[slot] = ws.quat[slot] + dq
    end
end

function _accept_trial!(ws::WorkspaceJL, slots::Vector{Int})
    @inbounds for slot in slots
        ws.origin[slot] = ws.trial_origin[slot]
        ws.quat[slot] = ws.trial_quat[slot]
    end
end

function _renormalize_quats!(ws::WorkspaceJL, slots::Vector{Int})
    @inbounds for slot in slots
        ws.quat[slot] = qnormalize(ws.quat[slot])
    end
end

@inline function _vec_finite(v::AbstractVector{Float64})::Bool
    @inbounds for i in eachindex(v)
        if !isfinite(v[i])
            return false
        end
    end
    return true
end

function _poses_finite(ws::WorkspaceJL, body_ids::Vector{Int}, model::PreparedModelJL)::Bool
    @inbounds for bid in body_ids
        slot = model.slot_of[bid]
        if !all(isfinite, ws.origin[slot]) || !all(isfinite, ws.quat[slot])
            return false
        end
    end
    return true
end

function _slots_finite(ws::WorkspaceJL, slots::Vector{Int})::Bool
    @inbounds for slot in slots
        if !all(isfinite, ws.origin[slot]) || !all(isfinite, ws.quat[slot])
            return false
        end
    end
    return true
end

"""Retract a mouse-driven trial pose back onto the curved joint + unit-norm manifold."""
function _correct_drag_trial!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    tol::Float64,
    use_sparse::Bool,
    trace::PhaseTraceJL,
)
    n_con = plan.n_residual_rows + length(plan.movable_slots)
    ncols = plan.ncols
    if n_con == 0 || ncols == 0
        return
    end
    target_tol = min(tol * 0.1, 1e-8)
    J_view = @view ws.jacobian[1:n_con, 1:ncols]
    r_view = @view ws.weighted[1:n_con]
    H_view = @view ws.normal[1:ncols, 1:ncols]
    g_view = @view ws.gradient[1:ncols]
    d_view = @view ws.delta[1:ncols]
    sys_view = @view ws.system[1:ncols, 1:ncols]
    ipiv_view = @view ws.ipiv[1:ncols]

    sp_cache = use_sparse ? get_sparse_plan_cache!(ws, model, plan, n_con, -1, 0) : nothing

    for _ in 1:5
        evaluate_plan!(model, ws.trial_origin, ws.trial_quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        max_r = 0.0
        @inbounds for i in 1:n_con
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
            J_sp = assemble_sparse!(sc, plan, model, ws, ws.trial_quat, 1.0, 0.0)
            step = solve_sparse_damped!(sc.solver_cache, J_sp, r_view, LAM_MIN, d_view)
        else
            assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.trial_quat, J_view, 1.0)
            step = solve_dense_damped!(J_view, r_view, LAM_MIN, H_view, g_view, d_view, sys_view, ipiv_view)
        end
        trace.linear_solves += 1
        trace.linear_iterations += step.iterations
        trace.linear_failures += (step.finite ? 0 : 1)
        if !step.finite
            return
        end

        @inbounds for (idx, slot) in enumerate(plan.movable_slots)
            col = 7 * (idx - 1)
            dp = SVector{3,Float64}(d_view[col + 1], d_view[col + 2], d_view[col + 3])
            dq = SVector{4,Float64}(d_view[col + 4], d_view[col + 5], d_view[col + 6], d_view[col + 7])
            ws.trial_origin[slot] = ws.trial_origin[slot] + dp
            ws.trial_quat[slot] = ws.trial_quat[slot] + dq
        end
    end
end

function _joint_norms!(
    norms::Dict{String,Float64},
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
)
    if plan.n_residual_rows == 0
        @inbounds for name in plan.joint_names
            norms[name] = 0.0
        end
        return norms
    end
    evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, false)
    cursor = 0
    @inbounds for local_i in eachindex(plan.joint_names)
        name = plan.joint_names[local_i]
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

function _rank(svals::Vector{Float64}, k::Int, tol::Float64)::Int
    k <= 0 && return 0
    thresh = max(tol, svals[1] * 1e-8)
    c = 0
    @inbounds for i in 1:k
        if svals[i] > thresh
            c += 1
        end
    end
    return c
end

function _ensure_analysis_scratch!(ws::WorkspaceJL, m::Int, n::Int)::AnalysisScratch
    needed_j = max(m * n, 1)
    minmn = max(min(m, n), 1)
    sc = ws.analysis
    if sc === nothing
        sc = _make_analysis_scratch(m, n)
        ws.analysis = sc
    else
        if length(sc.j_work) < needed_j
            resize!(sc.j_work, needed_j)
        end
        if length(sc.svals) < minmn
            resize!(sc.svals, minmn)
        end
        if length(sc.iwork) < 8 * minmn
            resize!(sc.iwork, 8 * minmn)
        end
    end
    return sc
end

"""
Compute singular values of the packed column-major `(m, n)` matrix stored in
`sc.j_work[1:(m*n)]` (overwriting it in place) via LAPACK `dgesdd_('N', ...)`.
Writes the `min(m, n)` singular values into `sc.svals[1:min(m, n)]`.
Zero heap allocations once `sc.work` has reached optimal size.
"""
function _svdvals_inplace!(sc::AnalysisScratch, m::Int, n::Int)::Int
    k = min(m, n)
    k == 0 && return 0
    bm = BlasInt(m)
    bn = BlasInt(n)
    lda = BlasInt(max(1, m))
    ldu = BlasInt(1)
    ldvt = BlasInt(1)
    job = UInt8('N')
    j_work = sc.j_work
    svals = sc.svals
    u_dummy = sc.u_dummy
    vt_dummy = sc.vt_dummy
    iwork = sc.iwork
    info = sc.info

    # Workspace query (0 allocations)
    lwork_q = BlasInt(-1)
    work = sc.work
    GC.@preserve j_work svals u_dummy vt_dummy work iwork info begin
        ccall((LinearAlgebra.BLAS.@blasfunc(dgesdd_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
              (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64},
               Ref{BlasInt}, Ptr{Float64}, Ptr{Float64}, Ref{BlasInt},
               Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt},
               Ptr{BlasInt}, Ref{BlasInt}, Clong),
              job, bm, bn, j_work, lda, svals, u_dummy, ldu, vt_dummy, ldvt,
              work, lwork_q, iwork, info, 1)
    end
    needed_work = max(1, Int(work[1]))
    if length(sc.work) < needed_work
        resize!(sc.work, needed_work)
        work = sc.work
    end
    lwork = BlasInt(length(work))
    GC.@preserve j_work svals u_dummy vt_dummy work iwork info begin
        ccall((LinearAlgebra.BLAS.@blasfunc(dgesdd_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
              (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64},
               Ref{BlasInt}, Ptr{Float64}, Ptr{Float64}, Ref{BlasInt},
               Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt},
               Ptr{BlasInt}, Ref{BlasInt}, Clong),
              job, bm, bn, j_work, lda, svals, u_dummy, ldu, vt_dummy, ldvt,
              work, lwork, iwork, info, 1)
    end
    if info[] != 0
        A_copy = reshape(copy(@view j_work[1:(m * n)]), m, n)
        sv = svdvals!(A_copy)
        @inbounds for i in 1:k
            svals[i] = sv[i]
        end
    end
    return k
end

function _analyze_plan!(
    redundant::Vector{String},
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    tol::Float64,
    trace::PhaseTraceJL,
)::Int
    t0 = trace.enabled ? time_ns() : UInt64(0)
    empty!(redundant)
    n_movable = length(plan.movable_body_ids)
    if n_movable == 0
        _add_phase!(trace, "diagnostics", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)
        return 0
    end
    n_unknown = 7 * n_movable
    n_joint = plan.n_residual_rows
    n_eq = n_joint + n_movable
    ncols = plan.ncols
    if n_joint == 0
        _add_phase!(trace, "diagnostics", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)
        return 6 * n_movable
    end

    evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
    J_full = @view ws.jacobian[1:n_eq, 1:ncols]
    assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_full, 1.0)

    sc = _ensure_analysis_scratch!(ws, n_eq, ncols)
    j_work = sc.j_work
    @inbounds for col in 1:ncols
        base = (col - 1) * n_eq
        for r in 1:n_eq
            j_work[base + r] = J_full[r, col]
        end
    end
    k_full = _svdvals_inplace!(sc, n_eq, ncols)
    rank = _rank(sc.svals, k_full, tol)

    if n_eq > rank
        start = 1
        @inbounds for local_i in eachindex(plan.joint_names)
            name = plan.joint_names[local_i]
            count = plan.row_counts[local_i]
            stop = start + count - 1
            n_kept = n_eq - count
            if n_kept > 0
                for col in 1:ncols
                    base = (col - 1) * n_kept
                    for r in 1:(start - 1)
                        j_work[base + r] = J_full[r, col]
                    end
                    for r in (stop + 1):n_eq
                        j_work[base + (r - count)] = J_full[r, col]
                    end
                end
                k_red = _svdvals_inplace!(sc, n_kept, ncols)
                r_red = _rank(sc.svals, k_red, tol)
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
    return dof
end

"""Core fused Levenberg-Marquardt loop for one connected component."""
function _solve_plan!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    trace::PhaseTraceJL,
    per_joint_out::Dict{String,Float64};
    max_iters::Int,
    tol::Float64,
    joint_weight::Float64,
    has_pin::Bool,
    pin_body_id::Int,
    pin_target_o::SVector{3,Float64},
    pin_target_q::SVector{4,Float64},
    pin_weight::Float64,
    pin_orientation::Bool,
    use_sparse::Bool,
)::PlanSolveSummary
    n_joint = plan.n_residual_rows
    slots = plan.movable_slots
    n_mov = length(slots)
    n_con = n_joint + n_mov
    ncols = plan.ncols

    pin_col = -1
    pin_slot = 0
    if has_pin
        mids = plan.movable_body_ids
        @inbounds for idx in eachindex(mids)
            if mids[idx] == pin_body_id
                pin_col = 7 * (idx - 1)
                pin_slot = slots[idx]
                break
            end
        end
    end
    use_pin = pin_slot > 0
    pin_sqrt = use_pin ? sqrt(max(pin_weight, 0.0)) : 0.0
    pin_width = use_pin ? (pin_orientation ? 6 : 3) : 0
    n_system = n_con + pin_width

    lam = LAM0
    if use_pin && pin_weight > 0.0
        joint_scale_sq = max(joint_weight * joint_weight, pin_weight)
        lam = max(LAM_MIN, LAM0 * pin_weight / joint_scale_sq)
    end

    converged = false
    iterations = 0
    jnorm = Inf
    jmax = Inf
    numerical_failure = false
    accepted_pose_finite = true

    J_view = @view ws.jacobian[1:n_system, 1:ncols]
    J_con_view = @view ws.jacobian[1:n_con, 1:ncols]
    r_sys_view = @view ws.weighted[1:n_system]
    H_view = @view ws.normal[1:ncols, 1:ncols]
    g_view = @view ws.gradient[1:ncols]
    d_view = @view ws.delta[1:ncols]
    sys_view = @view ws.system[1:ncols, 1:ncols]
    ipiv_view = @view ws.ipiv[1:ncols]

    sp_cache = (use_sparse && ncols > 0) ?
        get_sparse_plan_cache!(ws, model, plan, n_system, pin_col, pin_width) : nothing

    for iter in 1:max_iters
        t0 = trace.enabled ? time_ns() : UInt64(0)
        evaluate_plan!(model, ws.origin, ws.quat, plan, ws.residual, ws.blocks1, ws.blocks2, true)
        _add_phase!(trace, "evaluate", trace.enabled ? (time_ns() - t0) * 1e-9 : 0.0)

        # Residual norms & finiteness check
        s2 = 0.0
        mx = 0.0
        nmx = 0.0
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
        if ok
            @inbounds for i in (n_joint + 1):n_con
                v = ws.residual[i]
                if !isfinite(v)
                    ok = false
                    break
                end
                av = abs(v)
                if av > nmx
                    nmx = av
                end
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
            break
        end

        @inbounds for i in 1:n_con
            ws.weighted[i] = ws.residual[i] * joint_weight
        end
        if use_pin
            _write_pin!(
                ws.weighted, n_con,
                ws.origin[pin_slot], ws.quat[pin_slot],
                pin_target_o, pin_target_q,
                pin_orientation, pin_sqrt,
            )
        end
        if !_vec_finite(r_sys_view)
            numerical_failure = true
            break
        end

        # Assemble + linear solve
        if use_sparse
            sc = sp_cache::SparsePlanCache
            t1 = trace.enabled ? time_ns() : UInt64(0)
            J_sp = assemble_sparse!(sc, plan, model, ws, ws.quat, joint_weight, pin_sqrt, pin_target_q)
            _add_phase!(trace, "assemble", trace.enabled ? (time_ns() - t1) * 1e-9 : 0.0)

            t2 = trace.enabled ? time_ns() : UInt64(0)
            step = solve_sparse_damped!(sc.solver_cache, J_sp, r_sys_view, lam, d_view)
            _add_phase!(trace, "linear", trace.enabled ? (time_ns() - t2) * 1e-9 : 0.0)
        else
            t1 = trace.enabled ? time_ns() : UInt64(0)
            assemble_dense!(plan, model, ws.blocks1, ws.blocks2, ws.quat, J_con_view, joint_weight)
            if use_pin
                _write_pin_jacobian!(J_view, n_con, pin_col, pin_target_q, pin_orientation, pin_sqrt)
            end
            _add_phase!(trace, "assemble", trace.enabled ? (time_ns() - t1) * 1e-9 : 0.0)

            t2 = trace.enabled ? time_ns() : UInt64(0)
            step = solve_dense_damped!(J_view, r_sys_view, lam, H_view, g_view, d_view, sys_view, ipiv_view)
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
            @inbounds for i in 1:n_mov
                col = 7 * (i - 1)
                tn = 2.0 * sqrt(
                    d_view[col + 4]^2 + d_view[col + 5]^2 +
                    d_view[col + 6]^2 + d_view[col + 7]^2
                )
                if tn > max_turn
                    max_turn = tn
                end
            end
            if max_turn > DRAG_MAX_ROTATION
                frac = DRAG_MAX_ROTATION / max_turn
                @inbounds for i in eachindex(d_view)
                    d_view[i] *= frac
                end
                step_norm *= frac
                trace.last_step_norm = step_norm
            end
        end

        pin_settled = (!use_pin || pin_weight <= 0.0 ||
                       norm(ws.origin[pin_slot] - pin_target_o) < tol)
        if max(jmax, nmx) < tol && pin_settled && step_norm < max(tol, 1e-10)
            converged = true
            break
        end

        old_norm = _weighted_norm(ws.residual, n_con, joint_weight, ws.weighted, n_con, pin_width)

        t3 = trace.enabled ? time_ns() : UInt64(0)
        _apply_trial!(ws, slots, d_view)
        _add_phase!(trace, "pose_update", trace.enabled ? (time_ns() - t3) * 1e-9 : 0.0)

        if use_pin && pin_weight > 0.0
            t4 = trace.enabled ? time_ns() : UInt64(0)
            _correct_drag_trial!(model, ws, plan, tol, use_sparse, trace)
            _add_phase!(trace, "drag_projection", trace.enabled ? (time_ns() - t4) * 1e-9 : 0.0)
        end

        t5 = trace.enabled ? time_ns() : UInt64(0)
        evaluate_plan!(model, ws.trial_origin, ws.trial_quat, plan, ws.residual, ws.blocks1, ws.blocks2, false)
        _add_phase!(trace, "evaluate", trace.enabled ? (time_ns() - t5) * 1e-9 : 0.0)

        if use_pin
            _write_pin!(
                ws.weighted, n_con,
                ws.trial_origin[pin_slot], ws.trial_quat[pin_slot],
                pin_target_o, pin_target_q,
                pin_orientation, pin_sqrt,
            )
        end
        new_norm = _weighted_norm(ws.residual, n_con, joint_weight, ws.weighted, n_con, pin_width)

        if isfinite(new_norm) && new_norm < old_norm * (1.0 + ACCEPT_REL)
            _accept_trial!(ws, slots)
            trace.accepted_steps += 1
            lam = max(lam * 0.5, LAM_MIN)
            if !_slots_finite(ws, slots)
                accepted_pose_finite = false
                numerical_failure = true
                break
            end
        else
            trace.rejected_steps += 1
            lam = min(lam * 4.0, LAM_MAX)
        end
    end

    if !numerical_failure
        _renormalize_quats!(ws, slots)
        _joint_norms!(per_joint_out, model, ws, plan)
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

    has_pin_err = false
    pin_err = 0.0
    if use_pin && !numerical_failure
        pin_err = norm(ws.origin[pin_slot] - pin_target_o)
        has_pin_err = true
        trace.pin_error = pin_err
    end

    finite = accepted_pose_finite && _slots_finite(ws, slots)
    if !finite
        numerical_failure = true
        converged = false
    end
    trace.numerical_failure = trace.numerical_failure || numerical_failure

    return PlanSolveSummary(
        converged,
        finite && !numerical_failure,
        iterations,
        jnorm,
        jmax,
        has_pin_err,
        pin_err,
    )
end

function _collect_poses!(
    poses::Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}},
    model::PreparedModelJL,
    ws::WorkspaceJL,
    body_ids::Vector{Int},
)
    empty!(poses)
    @inbounds for bid in body_ids
        slot = model.slot_of[bid]
        poses[bid] = (ws.origin[slot], ws.quat[slot])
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
    trace = _reset_trace!(ws.trace, trace_enabled)
    per_joint = ws.per_joint_residual
    moved = ws.moved_bodies
    redundant = ws.redundant_joints
    poses = ws.poses
    empty!(per_joint)
    empty!(moved)
    empty!(redundant)
    empty!(poses)

    use_sparse = (linear_solver == "sparse" || linear_solver == "superlu")
    z3 = zero(SVector{3,Float64})

    if model.n_joints == 0
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, per_joint, moved, redundant, 0, nothing,
            "No joints to solve.", (time_ns() - t_start) * 1e-9, trace, poses,
        )
    end

    overall_conv = true
    overall_iters = 0
    overall_norm = 0.0
    overall_max = 0.0
    overall_finite = true

    for plan in model.components
        r = _solve_plan!(
            model, ws, plan, trace, per_joint;
            max_iters=max_iters, tol=tol, joint_weight=joint_weight,
            has_pin=false, pin_body_id=0, pin_target_o=z3, pin_target_q=QUAT_ID,
            pin_weight=0.0, pin_orientation=true, use_sparse=use_sparse,
        )
        overall_finite = overall_finite && r.finite
        overall_iters += r.iterations
        overall_conv = overall_conv && r.converged
        append!(moved, plan.movable_body_ids)
        overall_norm = max(overall_norm, r.final_residual_norm)
        overall_max = max(overall_max, r.max_residual)
        if !r.finite
            break
        end
    end

    dof::Union{Nothing,Int} = nothing
    if overall_finite && analyze
        dof = _analyze_plan!(redundant, model, ws, model.analysis_plan, diagnostics_tol, trace)
    end

    msg = if !overall_finite
        overall_conv = false
        "Numerical failure"
    else
        overall_conv ? "Converged" : "Did not fully converge"
    end
    feasible = overall_finite && (overall_max < tol)
    trace.joint_feasible = feasible
    if overall_finite
        _collect_poses!(poses, model, ws, moved)
    end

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
    target_q::SVector{4,Float64};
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
    trace = _reset_trace!(ws.trace, trace_enabled)
    per_joint = ws.per_joint_residual
    moved = ws.moved_bodies
    redundant = ws.redundant_joints
    poses = ws.poses
    empty!(per_joint)
    empty!(moved)
    empty!(redundant)
    empty!(poses)

    use_sparse = (linear_solver == "sparse" || linear_solver == "superlu")

    plan_idx = 0
    comps = model.components
    @inbounds for ci in eachindex(comps)
        mids = comps[ci].movable_body_ids
        for bi in eachindex(mids)
            if mids[bi] == dragged_body_id
                plan_idx = ci
                break
            end
        end
        plan_idx != 0 && break
    end

    if plan_idx == 0
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, per_joint, moved, redundant, nothing, 0.0,
            "Dragged body is not joint-constrained.", (time_ns() - t_start) * 1e-9, trace, poses,
        )
    end

    plan = comps[plan_idx]
    if plan.n_residual_rows == 0 || isempty(plan.movable_body_ids)
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, per_joint, moved, redundant, nothing, 0.0,
            "Dragged body is not joint-constrained.", (time_ns() - t_start) * 1e-9, trace, poses,
        )
    end

    r = _solve_plan!(
        model, ws, plan, trace, per_joint;
        max_iters=max_iters, tol=tol, joint_weight=joint_weight,
        has_pin=true, pin_body_id=dragged_body_id, pin_target_o=target_o, pin_target_q=target_q,
        pin_weight=pin_weight, pin_orientation=pin_orientation, use_sparse=use_sparse,
    )

    dof::Union{Nothing,Int} = nothing
    if r.finite && analyze
        dof = _analyze_plan!(redundant, model, ws, plan, diagnostics_tol, trace)
    end

    if !r.finite
        return SolveResultJL(
            false, false, false, r.iterations, r.final_residual_norm, r.max_residual,
            per_joint, moved, redundant, nothing, nothing,
            "Numerical failure", (time_ns() - t_start) * 1e-9, trace, poses,
        )
    end

    append!(moved, plan.movable_body_ids)
    feasible = r.max_residual < tol
    trace.joint_feasible = feasible
    msg = r.converged ? "Converged" : "Did not fully converge"
    _collect_poses!(poses, model, ws, moved)

    target_err::Union{Nothing,Float64} = r.has_pin_error ? r.pin_error : nothing
    return SolveResultJL(
        r.converged, true, feasible, r.iterations, r.final_residual_norm, r.max_residual,
        per_joint, moved, redundant, dof, target_err, msg,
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
    trace = _reset_trace!(ws.trace, trace_enabled)
    per_joint = ws.per_joint_residual
    moved = ws.moved_bodies
    redundant = ws.redundant_joints
    poses = ws.poses
    empty!(per_joint)
    empty!(moved)
    empty!(redundant)
    empty!(poses)

    if model.n_joints == 0
        trace.joint_feasible = true
        return SolveResultJL(
            true, true, true, 0, 0.0, 0.0, per_joint, moved, redundant, 0, nothing,
            "No joints to analyze.", (time_ns() - t_start) * 1e-9, trace, poses,
        )
    end

    plan = model.analysis_plan
    _joint_norms!(per_joint, model, ws, plan)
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
    dof = _analyze_plan!(redundant, model, ws, plan, diagnostics_tol, trace)
    finite = _poses_finite(ws, model.body_ids, model)
    conv = finite && (jmax < tol)
    trace.joint_feasible = conv

    return SolveResultJL(
        conv, finite, conv, 0, jnorm, jmax, per_joint, moved, redundant, dof, nothing,
        finite ? "Diagnostics" : "Numerical failure", (time_ns() - t_start) * 1e-9, trace, poses,
    )
end

end # module Engine
