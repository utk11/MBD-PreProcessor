module Dynamics

using LinearAlgebra
using SparseArrays
using StaticArrays
using ..Quat
using ..Constraints
using ..Engine

const CHOLMOD = SparseArrays.CHOLMOD
const LSS = SparseArrays.LibSuiteSparse
const BlasInt = LinearAlgebra.BlasInt

export ExternalForceJL, ExternalTorqueJL, DynamicsParamsJL, DynamicsStateJL
export DynamicsWorkspaceJL, DynamicsResultJL
export FE_TSDA, FE_RSDA, FE_BUSHING, ForceElementJL, ForceElementOutputJL
export make_tsda, make_rsda, make_bushing
export make_dynamics_params, make_dynamics_state, make_dynamics
export compute_energies, compute_element_energy, init_rsda_unwrap!, step_dynamics!

const FE_TSDA    = Int32(0)
const FE_RSDA    = Int32(1)
const FE_BUSHING = Int32(2)

struct ForceElementJL
    etype::Int32
    slot1::Int
    slot2::Int
    m1_origin::SVector{3,Float64}
    m2_origin::SVector{3,Float64}
    m1_q::SVector{4,Float64}
    m2_q::SVector{4,Float64}
    # RSDA right-handed orthonormal basis in marker frame: e1 x e2 = axis_local
    axis_local::SVector{3,Float64}
    e1_local::SVector{3,Float64}
    e2_local::SVector{3,Float64}
    # Scalar parameters (TSDA / RSDA)
    k::Float64
    c::Float64
    free_val::Float64   # L0 for TSDA, theta0 for RSDA
    preload::Float64    # f0 for TSDA, tau0 for RSDA
    # Vector parameters (Bushing, expressed in marker1 frame)
    kt::SVector{3,Float64}
    ct::SVector{3,Float64}
    kr::SVector{3,Float64}
    cr::SVector{3,Float64}
    preload_f::SVector{3,Float64}
    preload_t::SVector{3,Float64}
end

struct ForceElementOutputJL
    etype::Int32
    deflection_scalar::Float64
    deflection_trans::SVector{3,Float64}
    deflection_rot::SVector{3,Float64}
    force_magnitude::Float64
    torque_magnitude::Float64
    energy::Float64
end

mutable struct DenseImplicitCache
    N::Int
    A_raw::Matrix{Float64}
    A_work::Matrix{Float64}
    ipiv::Vector{BlasInt}
    fact_mode::Int
end

mutable struct SparseImplicitCache
    N::Int
    Au::SparseMatrixCSC{Float64,Int}
    diag_col_base::Vector{Int}
    off_col_base::Vector{Int}
    perm::Vector{Int}
    perm_from_Au::Vector{Int}
    chol_sparse::CHOLMOD.Sparse{Float64,Int}
    chol_factor::CHOLMOD.Factor{Float64,Int}
    chol_is_super::Bool
    chol_beta::Vector{Float64}
    chol_B::CHOLMOD.Dense{Float64}
    chol_X::CHOLMOD.Dense{Float64}
    chol_Xh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Yh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Eh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    umf_A::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    umf_from_Au::Vector{Int}
    umf_factor::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}
    fact_mode::Int
    symbolic_builds::Int
    chol_refactors::Int
    umf_refactors::Int
end

mutable struct ImplicitElementCache
    n_mov::Int
    N::Int
    el_b1::Vector{Int}
    el_b2::Vector{Int}
    rhs::Vector{Float64}
    du::Vector{Float64}
    dense::Union{Nothing,DenseImplicitCache}
    sparse::Union{Nothing,SparseImplicitCache}
end

struct ExternalForceJL
    slot::Int
    force::SVector{3,Float64}
    local_point::SVector{3,Float64}
end

struct ExternalTorqueJL
    slot::Int
    torque::SVector{3,Float64}
end

mutable struct DynamicsParamsJL
    mass::Vector{Float64}                         # length n_slots (0.0 for ground/locked)
    inv_mass::Vector{Float64}                     # length n_slots (0.0 for ground/locked)
    I_body::Vector{SMatrix{3,3,Float64,9}}        # length n_slots
    inv_I_body::Vector{SMatrix{3,3,Float64,9}}    # length n_slots
    gravity::SVector{3,Float64}
    forces::Vector{ExternalForceJL}
    torques::Vector{ExternalTorqueJL}
    linear_damping::Float64
    angular_damping::Float64
    eps::Float64
    tol::Float64
    max_stab_iters::Int
    force_elements::Vector{ForceElementJL}
    implicit_theta::Float64
end

mutable struct DynamicsStateJL
    v::Vector{SVector{3,Float64}}
    omega::Vector{SVector{3,Float64}}
    t::Float64
    external_work::Float64
    dissipated_energy::Float64
    rsda_turns::Vector{Int}
    rsda_prev_angle::Vector{Float64}
end

"""
Precomputed dense Schur solver cache for `S = G * M^-1 * G' + eps * D`
of one connected component.
"""
mutable struct DenseSchurCache
    m::Int
    S_raw::Matrix{Float64}
    S_work::Matrix{Float64}
    ipiv::Vector{BlasInt}
    fact_mode::Int  # 1 = upper Cholesky (potrf!), 2 = LU (getrf!)
end

function _make_dense_schur_cache(m::Int)::DenseSchurCache
    return DenseSchurCache(
        m,
        zeros(Float64, m, m),
        zeros(Float64, m, m),
        Vector{BlasInt}(undef, max(m, 1)),
        0,
    )
end

"""
Precomputed fixed-pattern sparse Schur solver cache for
`Su = triu(G * M^-1 * G') + eps * D` using direct CHOLMOD C routines
for zero-allocation numeric refactorization and solve, with cached UMFPACK fallback.
"""
mutable struct SparseSchurCache
    m::Int
    Su::SparseMatrixCSC{Float64,Int}
    diag_idx::Vector{Int}
    diag_raw::Vector{Float64}
    # Flat scatter offsets matching ComponentDynCache's pair table:
    # pair_col_base[pair_base_off[idx] + c] is the index in Su.nzval of (row_p + 1, row_q + c)
    pair_base_off::Vector{Int}
    pair_col_base::Vector{Int}
    # Pre-permuted CHOLMOD objects
    perm::Vector{Int}
    perm_from_Su::Vector{Int}
    chol_sparse::CHOLMOD.Sparse{Float64,Int}
    chol_factor::CHOLMOD.Factor{Float64,Int}
    chol_is_super::Bool
    chol_beta::Vector{Float64}
    chol_B::CHOLMOD.Dense{Float64}
    chol_X::CHOLMOD.Dense{Float64}
    chol_Xh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Yh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Eh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    # Lazy UMFPACK LU fallback cache
    umf_A::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    umf_from_Su::Vector{Int}
    umf_factor::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}
    fact_mode::Int  # 1 = CHOLMOD, 2 = UMFPACK
    symbolic_builds::Int
    chol_refactors::Int
    umf_refactors::Int
end

"""
Per-component precomputed incidence topology, vector buffers, and lazy dense/sparse Schur caches.
"""
mutable struct ComponentDynCache
    plan::ComponentPlanJL
    m::Int
    n::Int                      # 6 * n_movable (velocity unknowns)
    vel_col::Matrix{Int}        # (n_local_joints, 2), 0-based velocity col (multiple of 6) or -1
    # Incident joints per movable body index (1..n_bod)
    inc_ptr::Vector{Int}
    inc_joint::Vector{Int}      # global joint index k
    inc_ep::Vector{Int8}        # 1 or 2
    inc_row0::Vector{Int}       # 0-based row offset in component
    inc_w::Vector{Int8}         # 3, 4, 5, or 6
    # Upper-triangle joint pairs sharing the same movable body: for each p in inc(b),
    # pair_ptr[p]:(pair_ptr[p+1]-1) lists q in inc(b) with inc_row0[q] >= inc_row0[p]
    pair_ptr::Vector{Int}
    pair_q::Vector{Int}
    pair_same::Vector{Bool}
    # 3-row regularization groups covering 1..m
    reg_start::Vector{Int}
    reg_end::Vector{Int}
    # Scratch vectors
    u_vec::Vector{Float64}      # length n
    du_vec::Vector{Float64}     # length n
    rhs::Vector{Float64}        # length m
    lambda::Vector{Float64}     # length m
    # Lazy linear solver caches
    dense::Union{Nothing,DenseSchurCache}
    sparse::Union{Nothing,SparseSchurCache}
    factor_valid::Bool
    factor_is_sparse::Bool
end

mutable struct DynamicsWorkspaceJL
    params::DynamicsParamsJL
    state::DynamicsStateJL
    all_movable_slots::Vector{Int}
    all_movable_body_ids::Vector{Int}
    comp_caches::Vector{ComponentDynCache}
    # Per-slot scratch buffers (length n_slots)
    inv_Iw::Vector{SMatrix{3,3,Float64,9}}
    f_ext::Vector{SVector{3,Float64}}
    tau_ext::Vector{SVector{3,Float64}}
    v_prev::Vector{SVector{3,Float64}}
    omega_prev::Vector{SVector{3,Float64}}
    # Force elements (nothing/empty when no elements exist)
    has_elements::Bool
    slot_to_mov::Vector{Int}
    implicit_cache::Union{Nothing,ImplicitElementCache}
    element_outputs::Vector{ForceElementOutputJL}
    # Per-joint 6x6 velocity Jacobian blocks G_k = [∂r/∂p, (∂r/∂q)*H(q)]
    vblocks1::Vector{SMatrix{6,6,Float64,36}}
    vblocks2::Vector{SMatrix{6,6,Float64,36}}
    # Reusable output containers (zero allocations in steady state)
    phases_s::Dict{String,Float64}
    poses::Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}
    velocities::Dict{Int,Tuple{SVector{3,Float64},SVector{3,Float64}}}
end

struct DynamicsResultJL
    finite::Bool
    failed::Bool
    failure_reason::String
    t::Float64
    steps::Int
    kinetic_energy::Float64
    potential_energy::Float64
    element_energy::Float64
    dissipated_energy::Float64
    external_work::Float64
    max_pos_drift_before::Float64
    max_pos_drift_after::Float64
    max_vel_drift_before::Float64
    max_vel_drift_after::Float64
    stab_iters::Int
    linear_solves::Int
    linear_failures::Int
    linear_solver::String
    wall_s::Float64
    phases_s::Dict{String,Float64}
    poses::Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}
    velocities::Dict{Int,Tuple{SVector{3,Float64},SVector{3,Float64}}}
    element_outputs::Vector{ForceElementOutputJL}
end

# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------

function make_dynamics_params(
    model::PreparedModelJL,
    mass::Vector{Float64},
    I_body::Vector{SMatrix{3,3,Float64,9}};
    gravity::SVector{3,Float64}=SVector(0.0, 0.0, -9.81),
    forces::Vector{ExternalForceJL}=ExternalForceJL[],
    torques::Vector{ExternalTorqueJL}=ExternalTorqueJL[],
    linear_damping::Float64=0.0,
    angular_damping::Float64=0.0,
    eps::Float64=1e-10,
    tol::Float64=1e-10,
    max_stab_iters::Int=5,
    force_elements::Vector{ForceElementJL}=ForceElementJL[],
    implicit_theta::Float64=0.5,
)::DynamicsParamsJL
    n_slots = model.n_slots
    length(mass) == n_slots || throw(DimensionMismatch("mass length $(length(mass)) != n_slots $n_slots"))
    length(I_body) == n_slots || throw(DimensionMismatch("I_body length $(length(I_body)) != n_slots $n_slots"))

    # Determine which slots are movable
    is_movable = falses(n_slots)
    for c in model.components
        for s in c.movable_slots
            is_movable[s] = true
        end
    end
    for s in model.analysis_plan.movable_slots
        is_movable[s] = true
    end
    is_movable[1] = false  # slot 1 is always ground

    z33 = zero(SMatrix{3,3,Float64,9})
    m_clean = zeros(Float64, n_slots)
    inv_m = zeros(Float64, n_slots)
    Ib_clean = fill(z33, n_slots)
    inv_Ib = fill(z33, n_slots)

    for s in 1:n_slots
        if !is_movable[s]
            continue
        end
        ms = mass[s]
        if !(isfinite(ms) && ms > 0.0)
            throw(ArgumentError("Movable body at slot $s must have positive finite mass (got $ms)."))
        end
        Ib = 0.5 * (I_body[s] + transpose(I_body[s]))
        if !all(isfinite, Ib)
            throw(ArgumentError("Movable body at slot $s has non-finite inertia tensor."))
        end
        F = cholesky(Symmetric(Matrix(Ib)); check=false)
        if !issuccess(F)
            throw(ArgumentError("Movable body at slot $s inertia tensor is not symmetric positive definite."))
        end
        iIb_raw = inv(Ib)
        iIb = 0.5 * (iIb_raw + transpose(iIb_raw))
        m_clean[s] = ms
        inv_m[s] = 1.0 / ms
        Ib_clean[s] = Ib
        inv_Ib[s] = iIb
    end

    if !(isfinite(implicit_theta) && 0.5 <= implicit_theta <= 1.0)
        throw(ArgumentError("implicit_theta must be in [0.5, 1.0] (got $implicit_theta)."))
    end
    for el in force_elements
        _validate_force_element(el, n_slots, is_movable)
    end

    return DynamicsParamsJL(
        m_clean, inv_m, Ib_clean, inv_Ib,
        gravity, forces, torques,
        linear_damping, angular_damping,
        eps, tol, max_stab_iters,
        copy(force_elements), implicit_theta,
    )
end

function make_dynamics_state(
    n_slots::Int;
    v::Union{Nothing,Vector{SVector{3,Float64}}}=nothing,
    omega::Union{Nothing,Vector{SVector{3,Float64}}}=nothing,
    t::Float64=0.0,
    n_elements::Int=0,
)::DynamicsStateJL
    z3 = zero(SVector{3,Float64})
    v_vec = v === nothing ? fill(z3, n_slots) : copy(v)
    w_vec = omega === nothing ? fill(z3, n_slots) : copy(omega)
    length(v_vec) == n_slots || throw(DimensionMismatch("v length != n_slots"))
    length(w_vec) == n_slots || throw(DimensionMismatch("omega length != n_slots"))
    return DynamicsStateJL(
        v_vec, w_vec, t, 0.0, 0.0,
        zeros(Int, n_elements), fill(NaN, n_elements),
    )
end

function _build_component_dyn_cache(
    model::PreparedModelJL,
    plan::ComponentPlanJL,
)::ComponentDynCache
    m = plan.n_residual_rows
    n_bod = length(plan.movable_slots)
    n = 6 * n_bod
    n_loc = length(plan.joint_indices)

    # 1. Build body -> incident (joint, endpoint) adjacency & 6-col velocity scatter map
    vel_col = fill(-1, n_loc, 2)
    counts = zeros(Int, n_bod)
    @inbounds for local_i in 1:n_loc
        c1 = plan.scatter_col[local_i, 1]
        if c1 >= 0
            b = div(c1, 7) + 1
            counts[b] += 1
            vel_col[local_i, 1] = 6 * (b - 1)
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            b = div(c2, 7) + 1
            counts[b] += 1
            vel_col[local_i, 2] = 6 * (b - 1)
        end
    end

    inc_ptr = Vector{Int}(undef, n_bod + 1)
    inc_ptr[1] = 1
    @inbounds for b in 1:n_bod
        inc_ptr[b + 1] = inc_ptr[b] + counts[b]
    end
    n_inc = inc_ptr[n_bod + 1] - 1

    inc_joint = Vector{Int}(undef, n_inc)
    inc_ep = Vector{Int8}(undef, n_inc)
    inc_row0 = Vector{Int}(undef, n_inc)
    inc_w = Vector{Int8}(undef, n_inc)
    cursor = copy(inc_ptr)
    @inbounds for local_i in 1:n_loc
        k = plan.joint_indices[local_i]
        r0 = plan.row_offset[local_i]
        w = Int8(model.n_rows[k])
        c1 = plan.scatter_col[local_i, 1]
        if c1 >= 0
            b = div(c1, 7) + 1
            pos = cursor[b]
            inc_joint[pos] = k
            inc_ep[pos] = Int8(1)
            inc_row0[pos] = r0
            inc_w[pos] = w
            cursor[b] = pos + 1
        end
        c2 = plan.scatter_col[local_i, 2]
        if c2 >= 0
            b = div(c2, 7) + 1
            pos = cursor[b]
            inc_joint[pos] = k
            inc_ep[pos] = Int8(2)
            inc_row0[pos] = r0
            inc_w[pos] = w
            cursor[b] = pos + 1
        end
    end

    # 2. Build upper-triangle joint-pair list per incident entry
    pair_ptr = Vector{Int}(undef, n_inc + 1)
    pair_q = Int[]
    pair_same = Bool[]
    pair_ptr[1] = 1
    @inbounds for b in 1:n_bod
        lo = inc_ptr[b]
        hi = inc_ptr[b + 1] - 1
        for p in lo:hi
            rp = inc_row0[p]
            for q in lo:hi
                rq = inc_row0[q]
                if rq > rp
                    push!(pair_q, q)
                    push!(pair_same, false)
                elseif rq == rp
                    push!(pair_q, q)
                    push!(pair_same, true)
                end
            end
            pair_ptr[p + 1] = length(pair_q) + 1
        end
    end

    # 3. Build regularization groups (translational vs rotational rows per joint)
    reg_start = Int[]
    reg_end = Int[]
    @inbounds for local_i in 1:n_loc
        k = plan.joint_indices[local_i]
        jt = model.joint_type[k]
        r0 = plan.row_offset[local_i]
        w = plan.row_counts[local_i]
        if jt == JT_FIXED
            push!(reg_start, r0 + 1); push!(reg_end, r0 + 3)
            push!(reg_start, r0 + 4); push!(reg_end, r0 + 6)
        elseif jt == JT_REVOLUTE
            push!(reg_start, r0 + 1); push!(reg_end, r0 + 3)
            push!(reg_start, r0 + 4); push!(reg_end, r0 + 5)
        elseif jt == JT_PRISMATIC
            push!(reg_start, r0 + 1); push!(reg_end, r0 + 2)
            push!(reg_start, r0 + 3); push!(reg_end, r0 + 5)
        elseif jt == JT_CYLINDRICAL
            push!(reg_start, r0 + 1); push!(reg_end, r0 + 2)
            push!(reg_start, r0 + 3); push!(reg_end, r0 + 4)
        elseif jt == JT_PLANAR
            push!(reg_start, r0 + 1); push!(reg_end, r0 + 1)
            push!(reg_start, r0 + 2); push!(reg_end, r0 + 3)
        elseif w > 0
            push!(reg_start, r0 + 1); push!(reg_end, r0 + w)
        end
    end

    return ComponentDynCache(
        plan, m, n, vel_col,
        inc_ptr, inc_joint, inc_ep, inc_row0, inc_w,
        pair_ptr, pair_q, pair_same,
        reg_start, reg_end,
        zeros(Float64, max(n, 1)),
        zeros(Float64, max(n, 1)),
        zeros(Float64, max(m, 1)),
        zeros(Float64, max(m, 1)),
        nothing, nothing,
        false, false,
    )
end

function make_dynamics(
    model::PreparedModelJL,
    params::DynamicsParamsJL;
    state::Union{Nothing,DynamicsStateJL}=nothing,
)::DynamicsWorkspaceJL
    n_slots = model.n_slots
    n_el = length(params.force_elements)
    st = state === nothing ? make_dynamics_state(n_slots; n_elements=n_el) : state
    if length(st.rsda_turns) != n_el
        resize!(st.rsda_turns, n_el)
        fill!(st.rsda_turns, 0)
    end
    if length(st.rsda_prev_angle) != n_el
        resize!(st.rsda_prev_angle, n_el)
        fill!(st.rsda_prev_angle, NaN)
    end

    # Collect all movable slots (from components + analysis_plan, excluding ground slot 1)
    slot_to_bid = zeros(Int, n_slots)
    for (bid, s) in model.slot_of
        if 1 <= s <= n_slots
            slot_to_bid[s] = bid
        end
    end
    seen = falses(n_slots)
    seen[1] = true
    all_slots = Int[]
    all_bids = Int[]
    for c in model.components
        for s in c.movable_slots
            if !seen[s]
                seen[s] = true
                push!(all_slots, s)
                push!(all_bids, slot_to_bid[s])
            end
        end
    end
    for s in model.analysis_plan.movable_slots
        if !seen[s]
            seen[s] = true
            push!(all_slots, s)
            push!(all_bids, slot_to_bid[s])
        end
    end

    # Ensure ground & locked slots have zero initial velocity
    z3 = zero(SVector{3,Float64})
    for s in 1:n_slots
        if params.inv_mass[s] == 0.0
            st.v[s] = z3
            st.omega[s] = z3
        end
    end

    comp_caches = [_build_component_dyn_cache(model, c) for c in model.components]

    phases_s = Dict{String,Float64}(
        "unconstrained" => 0.0,
        "vel_project" => 0.0,
        "integrate" => 0.0,
        "pos_stabilize" => 0.0,
        "vel_reproject" => 0.0,
    )
    poses = Dict{Int,Tuple{SVector{3,Float64},SVector{4,Float64}}}()
    sizehint!(poses, max(length(all_bids), 1))
    velocities = Dict{Int,Tuple{SVector{3,Float64},SVector{3,Float64}}}()
    sizehint!(velocities, max(length(all_bids), 1))

    slot_to_mov = zeros(Int, n_slots)
    for (idx, s) in enumerate(all_slots)
        slot_to_mov[s] = idx
    end
    has_elements = n_el > 0
    implicit_cache = has_elements ? _build_implicit_element_cache(length(all_slots), slot_to_mov, params.force_elements) : nothing
    el_outputs = ForceElementOutputJL[_zero_element_output(el.etype) for el in params.force_elements]

    z33 = zero(SMatrix{3,3,Float64,9})
    z66 = zero(SMatrix{6,6,Float64,36})
    return DynamicsWorkspaceJL(
        params, st, all_slots, all_bids, comp_caches,
        fill(z33, n_slots),
        fill(z3, n_slots),
        fill(z3, n_slots),
        fill(z3, n_slots),
        fill(z3, n_slots),
        has_elements,
        slot_to_mov,
        implicit_cache,
        el_outputs,
        fill(z66, max(model.n_joints, 1)),
        fill(z66, max(model.n_joints, 1)),
        phases_s, poses, velocities,
    )
end

# ---------------------------------------------------------------------------
# Low-level math helpers (stack-allocated, 0 bytes)
# ---------------------------------------------------------------------------

@inline function _all_finite(v::AbstractVector{Float64}, len::Int)::Bool
    @inbounds for i in 1:len
        if !isfinite(v[i])
            return false
        end
    end
    return true
end

@inline function _max_abs_finite(v::AbstractVector{Float64}, len::Int)::Tuple{Float64,Bool}
    mx = 0.0
    @inbounds for i in 1:len
        val = v[i]
        if !isfinite(val)
            return Inf, false
        end
        av = abs(val)
        if av > mx
            mx = av
        end
    end
    return mx, true
end

"""Compute `B * M_b^-1` for 6x6 Jacobian block `B` and block-diagonal `M_b^-1 = diag(inv_m*I3, inv_Iw)`."""
@inline function _mul_block_invM(
    B::SMatrix{6,6,Float64,36},
    inv_m::Float64,
    inv_Iw::SMatrix{3,3,Float64,9},
)::SMatrix{6,6,Float64,36}
    Bv = SMatrix{6,3,Float64,18}(
        B[1,1], B[2,1], B[3,1], B[4,1], B[5,1], B[6,1],
        B[1,2], B[2,2], B[3,2], B[4,2], B[5,2], B[6,2],
        B[1,3], B[2,3], B[3,3], B[4,3], B[5,3], B[6,3],
    )
    Bw = SMatrix{6,3,Float64,18}(
        B[1,4], B[2,4], B[3,4], B[4,4], B[5,4], B[6,4],
        B[1,5], B[2,5], B[3,5], B[4,5], B[5,5], B[6,5],
        B[1,6], B[2,6], B[3,6], B[4,6], B[5,6], B[6,6],
    )
    return hcat(inv_m * Bv, Bw * inv_Iw)
end

@inline function _pack_u!(
    u_vec::Vector{Float64},
    plan::ComponentPlanJL,
    v::Vector{SVector{3,Float64}},
    omega::Vector{SVector{3,Float64}},
)
    @inbounds for (idx, slot) in enumerate(plan.movable_slots)
        col = 6 * (idx - 1)
        vs = v[slot]
        ws = omega[slot]
        u_vec[col + 1] = vs[1]
        u_vec[col + 2] = vs[2]
        u_vec[col + 3] = vs[3]
        u_vec[col + 4] = ws[1]
        u_vec[col + 5] = ws[2]
        u_vec[col + 6] = ws[3]
    end
end

@inline function _rot_tensor(
    q::SVector{4,Float64},
    M::SMatrix{3,3,Float64,9},
)::SMatrix{3,3,Float64,9}
    R = quat_to_mat(q)
    return R * M * transpose(R)
end

"""Evaluate joint residuals and (when requested) 6x6 velocity Jacobian blocks G = [∂r/∂p, (∂r/∂q)*H(q)]."""
function _evaluate_vel_plan!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    plan::ComponentPlanJL,
    dyn::DynamicsWorkspaceJL,
    write_blocks::Bool,
)
    Engine.evaluate_plan!(
        model, ws.origin, ws.quat, plan,
        ws.residual, ws.blocks1, ws.blocks2, write_blocks,
    )
    if write_blocks
        vb1 = dyn.vblocks1
        vb2 = dyn.vblocks2
        b1 = ws.blocks1
        b2 = ws.blocks2
        q = ws.quat
        s1 = model.slot1
        s2 = model.slot2
        @inbounds for k in plan.joint_indices
            vb1[k] = quat_block_to_vel(b1[k], q[s1[k]])
            vb2[k] = quat_block_to_vel(b2[k], q[s2[k]])
        end
    end
    return nothing
end

"""Compute `out = G * u` directly from per-joint 6x6 velocity Jacobian blocks (allocation-free)."""
function _mul_G_u!(
    out::Vector{Float64},
    cc::ComponentDynCache,
    model::PreparedModelJL,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    u::Vector{Float64},
)
    plan = cc.plan
    vcol = cc.vel_col
    @inbounds for local_i in eachindex(plan.joint_indices)
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        c1 = vcol[local_i, 1]
        c2 = vcol[local_i, 2]
        acc = zero(SVector{6,Float64})
        if c1 >= 0
            u1 = SVector{6,Float64}(
                u[c1 + 1], u[c1 + 2], u[c1 + 3], u[c1 + 4], u[c1 + 5], u[c1 + 6]
            )
            acc += blocks1[k] * u1
        end
        if c2 >= 0
            u2 = SVector{6,Float64}(
                u[c2 + 1], u[c2 + 2], u[c2 + 3], u[c2 + 4], u[c2 + 5], u[c2 + 6]
            )
            acc += blocks2[k] * u2
        end
        for r in 1:w
            out[row0 + r] = acc[r]
        end
    end
end

"""Compute `du = M^-1 * G' * lambda` directly from per-joint 6x6 velocity blocks (allocation-free)."""
function _mul_invM_Gt_lam!(
    du::Vector{Float64},
    cc::ComponentDynCache,
    model::PreparedModelJL,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
    lam::Vector{Float64},
)
    plan = cc.plan
    vcol = cc.vel_col
    n = cc.n
    @inbounds for i in 1:n
        du[i] = 0.0
    end
    @inbounds for local_i in eachindex(plan.joint_indices)
        k = plan.joint_indices[local_i]
        row0 = plan.row_offset[local_i]
        w = model.n_rows[k]
        lvec = SVector{6,Float64}(
            w >= 1 ? lam[row0 + 1] : 0.0,
            w >= 2 ? lam[row0 + 2] : 0.0,
            w >= 3 ? lam[row0 + 3] : 0.0,
            w >= 4 ? lam[row0 + 4] : 0.0,
            w >= 5 ? lam[row0 + 5] : 0.0,
            w >= 6 ? lam[row0 + 6] : 0.0,
        )
        c1 = vcol[local_i, 1]
        if c1 >= 0
            g1 = transpose(blocks1[k]) * lvec
            for j in 1:6
                du[c1 + j] += g1[j]
            end
        end
        c2 = vcol[local_i, 2]
        if c2 >= 0
            g2 = transpose(blocks2[k]) * lvec
            for j in 1:6
                du[c2 + j] += g2[j]
            end
        end
    end
    # Multiply by M^-1 per movable body
    @inbounds for (idx, slot) in enumerate(plan.movable_slots)
        col = 6 * (idx - 1)
        im = inv_mass[slot]
        du[col + 1] *= im
        du[col + 2] *= im
        du[col + 3] *= im
        tw = SVector{3,Float64}(du[col + 4], du[col + 5], du[col + 6])
        dw = inv_Iw[slot] * tw
        du[col + 4] = dw[1]
        du[col + 5] = dw[2]
        du[col + 6] = dw[3]
    end
end

# ---------------------------------------------------------------------------
# Dense Schur assembly, factorization, and solve (0 bytes steady state)
# ---------------------------------------------------------------------------

function _assemble_dense_schur!(
    dc::DenseSchurCache,
    cc::ComponentDynCache,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
)
    S = dc.S_raw
    fill!(S, 0.0)
    slots = cc.plan.movable_slots
    inc_ptr = cc.inc_ptr
    inc_joint = cc.inc_joint
    inc_ep = cc.inc_ep
    inc_row0 = cc.inc_row0
    inc_w = cc.inc_w
    pair_ptr = cc.pair_ptr
    pair_q = cc.pair_q
    pair_same = cc.pair_same

    @inbounds for b in eachindex(slots)
        s = slots[b]
        im = inv_mass[s]
        iIw = inv_Iw[s]
        for p in inc_ptr[b]:(inc_ptr[b + 1] - 1)
            kp = inc_joint[p]
            Bp = inc_ep[p] == 1 ? blocks1[kp] : blocks2[kp]
            Ap = _mul_block_invM(Bp, im, iIw)
            rp0 = inc_row0[p]
            wp = Int(inc_w[p])
            for idx in pair_ptr[p]:(pair_ptr[p + 1] - 1)
                q = pair_q[idx]
                kq = inc_joint[q]
                Bq = inc_ep[q] == 1 ? blocks1[kq] : blocks2[kq]
                rq0 = inc_row0[q]
                wq = Int(inc_w[q])
                Mblk = Ap * transpose(Bq)
                if pair_same[idx]
                    for c in 1:wq
                        col = rq0 + c
                        for r in 1:c
                            S[rp0 + r, col] += Mblk[r, c]
                        end
                    end
                else
                    for c in 1:wq
                        col = rq0 + c
                        for r in 1:wp
                            S[rp0 + r, col] += Mblk[r, c]
                        end
                    end
                end
            end
        end
    end
end

@inline function _regularize_dense_upper!(
    S_work::Matrix{Float64},
    S_raw::Matrix{Float64},
    cc::ComponentDynCache,
    eps::Float64,
)
    m = cc.m
    @inbounds for j in 1:m, i in 1:j
        S_work[i, j] = S_raw[i, j]
    end
    reg_start = cc.reg_start
    reg_end = cc.reg_end
    @inbounds for g in eachindex(reg_start)
        r_lo = reg_start[g]
        r_hi = reg_end[g]
        bmax = 0.0
        for r in r_lo:r_hi
            d = S_raw[r, r]
            if d > bmax
                bmax = d
            end
        end
        if bmax > 0.0
            floor_val = 1e-2 * bmax
            for r in r_lo:r_hi
                d = S_raw[r, r]
                S_work[r, r] = d + eps * (d > floor_val ? d : floor_val)
            end
        else
            for r in r_lo:r_hi
                S_work[r, r] = 1.0
            end
        end
    end
end

function _factor_dense_schur!(
    cc::ComponentDynCache,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
    eps::Float64,
)::Bool
    dc = cc.dense
    if dc === nothing
        dc = _make_dense_schur_cache(cc.m)
        cc.dense = dc
    end
    _assemble_dense_schur!(dc, cc, blocks1, blocks2, inv_mass, inv_Iw)

    # Try Cholesky with nominal eps, then escalated eps if ever needed
    scale = 1.0
    for _ in 1:4
        _regularize_dense_upper!(dc.S_work, dc.S_raw, cc, eps * scale)
        _, info = LAPACK.potrf!('U', dc.S_work)
        if info == 0
            dc.fact_mode = 1
            return true
        end
        scale *= 100.0
    end

    # Fallback: symmetric LU via LAPACK getrf! (allocation-free)
    _regularize_dense_upper!(dc.S_work, dc.S_raw, cc, eps)
    m = cc.m
    @inbounds for j in 1:m, i in (j + 1):m
        dc.S_work[i, j] = dc.S_work[j, i]
    end
    _, _, info = LAPACK.getrf!(dc.S_work, dc.ipiv)
    if info == 0
        dc.fact_mode = 2
        return true
    end
    dc.fact_mode = 0
    return false
end

@inline function _solve_dense_schur!(cc::ComponentDynCache)::Bool
    dc = cc.dense::DenseSchurCache
    m = cc.m
    lam = cc.lambda
    rhs = cc.rhs
    @inbounds for i in 1:m
        lam[i] = rhs[i]
    end
    if dc.fact_mode == 1
        LAPACK.potrs!('U', dc.S_work, lam)
        return _all_finite(lam, m)
    elseif dc.fact_mode == 2
        LAPACK.getrs!('N', dc.S_work, dc.ipiv, lam)
        return _all_finite(lam, m)
    end
    return false
end

# ---------------------------------------------------------------------------
# Sparse Schur CHOLMOD cache (fixed pattern, 0 bytes steady state)
# ---------------------------------------------------------------------------

@inline function _find_csc_nz(A::SparseMatrixCSC{Float64,Int}, row::Int, col::Int)::Int
    lo = A.colptr[col]
    hi = A.colptr[col + 1] - 1
    idx = searchsortedfirst(A.rowval, row, lo, hi, Base.Order.Forward)
    @assert idx <= hi && A.rowval[idx] == row
    return idx
end

function _build_permuted_triangle(
    Au::SparseMatrixCSC{Float64,Int},
    inv_perm::Vector{Int},
    upper::Bool,
)
    n = size(Au, 2)
    A_cp = Au.colptr
    A_rv = Au.rowval
    nnz_Au = nnz(Au)

    col_cnt = zeros(Int, n)
    @inbounds for c in 1:n
        pc = inv_perm[c]
        for p in A_cp[c]:(A_cp[c + 1] - 1)
            pr = inv_perm[A_rv[p]]
            col = upper ? max(pr, pc) : min(pr, pc)
            col_cnt[col] += 1
        end
    end

    Ap_cp = Vector{Int}(undef, n + 1)
    Ap_cp[1] = 1
    @inbounds for j in 1:n
        Ap_cp[j + 1] = Ap_cp[j] + col_cnt[j]
    end

    Ap_rv = Vector{Int}(undef, nnz_Au)
    perm_from_Au = Vector{Int}(undef, nnz_Au)
    cursor = copy(Ap_cp)
    @inbounds for c in 1:n
        pc = inv_perm[c]
        for p in A_cp[c]:(A_cp[c + 1] - 1)
            pr = inv_perm[A_rv[p]]
            if upper
                row = min(pr, pc)
                col = max(pr, pc)
            else
                row = max(pr, pc)
                col = min(pr, pc)
            end
            pos = cursor[col]
            Ap_rv[pos] = row
            perm_from_Au[pos] = p
            cursor[col] = pos + 1
        end
    end

    order_buf = Int[]
    rv_tmp = Int[]
    map_tmp = Int[]
    @inbounds for j in 1:n
        lo = Ap_cp[j]
        hi = Ap_cp[j + 1] - 1
        len = hi - lo + 1
        if len > 1
            resize!(order_buf, len)
            resize!(rv_tmp, len)
            resize!(map_tmp, len)
            for idx in 1:len
                order_buf[idx] = idx
                rv_tmp[idx] = Ap_rv[lo + idx - 1]
                map_tmp[idx] = perm_from_Au[lo + idx - 1]
            end
            sort!(order_buf; by=i -> rv_tmp[i])
            for idx in 1:len
                k = order_buf[idx]
                Ap_rv[lo + idx - 1] = rv_tmp[k]
                perm_from_Au[lo + idx - 1] = map_tmp[k]
            end
        end
    end

    Ap_nz = zeros(Float64, nnz_Au)
    @inbounds for j in 1:n
        for p in Ap_cp[j]:(Ap_cp[j + 1] - 1)
            if Ap_rv[p] == j
                Ap_nz[p] = 1.0
            end
        end
    end

    return SparseMatrixCSC(n, n, Ap_cp, Ap_rv, Ap_nz), perm_from_Au
end

function _build_full_symmetric_pattern(Au::SparseMatrixCSC{Float64,Int})
    n = size(Au, 2)
    col_cnt = zeros(Int, n)
    A_cp = Au.colptr
    A_rv = Au.rowval
    @inbounds for j in 1:n
        for p in A_cp[j]:(A_cp[j + 1] - 1)
            i = A_rv[p]
            col_cnt[j] += 1
            if i < j
                col_cnt[i] += 1
            end
        end
    end

    full_cp = Vector{Int}(undef, n + 1)
    full_cp[1] = 1
    @inbounds for j in 1:n
        full_cp[j + 1] = full_cp[j] + col_cnt[j]
    end
    nnz_full = full_cp[n + 1] - 1
    full_rv = Vector{Int}(undef, nnz_full)
    umf_from_Au = Vector{Int}(undef, nnz_full)
    cursor = copy(full_cp)

    @inbounds for j in 1:n
        for p in A_cp[j]:(A_cp[j + 1] - 1)
            i = A_rv[p]
            pos = cursor[j]
            full_rv[pos] = i
            umf_from_Au[pos] = p
            cursor[j] = pos + 1
        end
    end
    @inbounds for j in 1:n
        for p in A_cp[j]:(A_cp[j + 1] - 1)
            i = A_rv[p]
            if i < j
                pos = cursor[i]
                full_rv[pos] = j
                umf_from_Au[pos] = p
                cursor[i] = pos + 1
            end
        end
    end

    return SparseMatrixCSC(n, n, full_cp, full_rv, Vector{Float64}(undef, nnz_full)), umf_from_Au
end

@inline function _sync_cholmod_values!(
    S::CHOLMOD.Sparse{Float64,Int},
    nzval::Vector{Float64},
    perm_from_Su::Vector{Int},
)
    n = length(perm_from_Su)
    n == 0 && return
    GC.@preserve S nzval perm_from_Su begin
        cs = unsafe_load(pointer(S))
        px = Ptr{Float64}(cs.x)
        @inbounds for k in 1:n
            unsafe_store!(px, nzval[perm_from_Su[k]], k)
        end
    end
end

@inline function _sync_full_from_upper!(
    full_nz::Vector{Float64},
    upper_nz::Vector{Float64},
    umf_from_Su::Vector{Int},
)
    @inbounds for p in eachindex(umf_from_Su)
        full_nz[p] = upper_nz[umf_from_Su[p]]
    end
end

include("ForceElements.jl")

function _make_sparse_schur_cache(cc::ComponentDynCache)::SparseSchurCache
    m = cc.m
    I_buf = Int[]
    J_buf = Int[]
    V_buf = Float64[]
    sizehint!(I_buf, max(m, 36 * length(cc.pair_q) + m))
    sizehint!(J_buf, max(m, 36 * length(cc.pair_q) + m))
    sizehint!(V_buf, max(m, 36 * length(cc.pair_q) + m))

    # Diagonal entries always present
    for i in 1:m
        push!(I_buf, i)
        push!(J_buf, i)
        push!(V_buf, 1.0)
    end

    # All structural upper-triangle block entries from shared movable bodies
    @inbounds for b in eachindex(cc.plan.movable_slots)
        for p in cc.inc_ptr[b]:(cc.inc_ptr[b + 1] - 1)
            rp0 = cc.inc_row0[p]
            wp = Int(cc.inc_w[p])
            for idx in cc.pair_ptr[p]:(cc.pair_ptr[p + 1] - 1)
                q = cc.pair_q[idx]
                rq0 = cc.inc_row0[q]
                wq = Int(cc.inc_w[q])
                if cc.pair_same[idx]
                    for c in 1:wq, r in 1:c
                        push!(I_buf, rp0 + r)
                        push!(J_buf, rq0 + c)
                        push!(V_buf, 1.0)
                    end
                else
                    for c in 1:wq, r in 1:wp
                        push!(I_buf, rp0 + r)
                        push!(J_buf, rq0 + c)
                        push!(V_buf, 1.0)
                    end
                end
            end
        end
    end

    Su = sparse(I_buf, J_buf, V_buf, m, m)
    diag_idx = Vector{Int}(undef, m)
    @inbounds for j in 1:m
        idx = Su.colptr[j + 1] - 1
        @assert Su.rowval[idx] == j
        diag_idx[j] = idx
    end

    # Build contiguous base-offset scatter map for every pair in cc.pair_q
    n_pairs = length(cc.pair_q)
    pair_base_off = Vector{Int}(undef, n_pairs)
    pair_col_base = Int[]
    sizehint!(pair_col_base, 6 * n_pairs)
    @inbounds for b in eachindex(cc.plan.movable_slots)
        for p in cc.inc_ptr[b]:(cc.inc_ptr[b + 1] - 1)
            rp0 = cc.inc_row0[p]
            wp = Int(cc.inc_w[p])
            for idx in cc.pair_ptr[p]:(cc.pair_ptr[p + 1] - 1)
                q = cc.pair_q[idx]
                rq0 = cc.inc_row0[q]
                wq = Int(cc.inc_w[q])
                pair_base_off[idx] = length(pair_col_base)
                same = cc.pair_same[idx]
                for c in 1:wq
                    base = _find_csc_nz(Su, rp0 + 1, rq0 + c)
                    rmax = same ? c : wp
                    for r in 1:rmax
                        @assert Su.rowval[base + r - 1] == rp0 + r
                    end
                    push!(pair_col_base, base)
                end
            end
        end
    end

    # One-time AMD permutation and pre-permuted CHOLMOD symbolic + numeric init
    chol_orig = CHOLMOD.Sparse{Float64,Int}(Su, 1)
    F_amd = CHOLMOD.symbolic(chol_orig)
    perm = Vector{Int}(CHOLMOD.get_perm(F_amd))
    inv_perm = Vector{Int}(undef, m)
    @inbounds for i in 1:m
        inv_perm[perm[i]] = i
    end
    id_perm = collect(1:m)

    Ap_up, perm_from_Su = _build_permuted_triangle(Su, inv_perm, true)
    chol_sparse = CHOLMOD.Sparse{Float64,Int}(Ap_up, 1)
    chol_factor = CHOLMOD.symbolic(chol_sparse; perm=id_perm, postorder=false, userperm_only=true)
    cholesky!(chol_factor, chol_sparse; check=false)
    f_info = unsafe_load(pointer(chol_factor))
    chol_is_super = (f_info.is_super != 0)

    if chol_is_super
        Ap_lo, map_lo = _build_permuted_triangle(Su, inv_perm, false)
        chol_sparse_lo = CHOLMOD.Sparse{Float64,Int}(Ap_lo, -1)
        chol_factor_lo = CHOLMOD.symbolic(chol_sparse_lo; perm=id_perm, postorder=false, userperm_only=true)
        cholesky!(chol_factor_lo, chol_sparse_lo; check=false)
        f_lo = unsafe_load(pointer(chol_factor_lo))
        if f_lo.is_super != 0
            chol_sparse = chol_sparse_lo
            chol_factor = chol_factor_lo
            perm_from_Su = map_lo
            chol_is_super = true
        else
            chol_is_super = false
        end
    end

    chol_B = CHOLMOD.allocate_dense(m, 1, m, Float64)
    chol_X = CHOLMOD.allocate_dense(m, 1, m, Float64)
    GC.@preserve chol_B begin
        pb = Ptr{Float64}(unsafe_load(pointer(chol_B)).x)
        @inbounds for i in 1:m
            unsafe_store!(pb, 0.0, i)
        end
    end
    chol_Xh = Ref(pointer(chol_X))
    chol_Yh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))
    chol_Eh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))

    sc = SparseSchurCache(
        m, Su, diag_idx, zeros(Float64, m),
        pair_base_off, pair_col_base,
        perm, perm_from_Su,
        chol_sparse, chol_factor, chol_is_super, [0.0, 0.0],
        chol_B, chol_X, chol_Xh, chol_Yh, chol_Eh,
        nothing, Int[], nothing,
        0, 1, 0, 0,
    )

    finalizer(sc) do c
        if c.chol_Yh[] != C_NULL
            CHOLMOD.free!(c.chol_Yh[])
            c.chol_Yh[] = C_NULL
        end
        if c.chol_Eh[] != C_NULL
            CHOLMOD.free!(c.chol_Eh[])
            c.chol_Eh[] = C_NULL
        end
    end

    # Pre-initialize solve2 internal workspaces Y and E once
    common = CHOLMOD.getcommon(Int)
    GC.@preserve sc common begin
        sc.chol_Xh[] = pointer(sc.chol_X)
        ccall((:cholmod_l_solve2, LSS.libcholmod), Cint,
              (Cint, Ptr{CHOLMOD.cholmod_factor}, Ptr{CHOLMOD.cholmod_dense_struct}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ref{Ptr{CHOLMOD.cholmod_dense_struct}},
               Ref{LSS.cholmod_common_struct}),
              Cint(CHOLMOD.CHOLMOD_A), pointer(sc.chol_factor), pointer(sc.chol_B), C_NULL,
              sc.chol_Xh, C_NULL, sc.chol_Yh, sc.chol_Eh, common)
    end

    return sc
end

function _assemble_sparse_schur!(
    sc::SparseSchurCache,
    cc::ComponentDynCache,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
)
    S_nz = sc.Su.nzval
    fill!(S_nz, 0.0)
    slots = cc.plan.movable_slots
    inc_ptr = cc.inc_ptr
    inc_joint = cc.inc_joint
    inc_ep = cc.inc_ep
    inc_w = cc.inc_w
    pair_ptr = cc.pair_ptr
    pair_q = cc.pair_q
    pair_same = cc.pair_same
    pair_base_off = sc.pair_base_off
    pair_col_base = sc.pair_col_base

    @inbounds for b in eachindex(slots)
        s = slots[b]
        im = inv_mass[s]
        iIw = inv_Iw[s]
        for p in inc_ptr[b]:(inc_ptr[b + 1] - 1)
            kp = inc_joint[p]
            Bp = inc_ep[p] == 1 ? blocks1[kp] : blocks2[kp]
            Ap = _mul_block_invM(Bp, im, iIw)
            wp = Int(inc_w[p])
            for idx in pair_ptr[p]:(pair_ptr[p + 1] - 1)
                q = pair_q[idx]
                kq = inc_joint[q]
                Bq = inc_ep[q] == 1 ? blocks1[kq] : blocks2[kq]
                wq = Int(inc_w[q])
                Mblk = Ap * transpose(Bq)
                boff = pair_base_off[idx]
                if pair_same[idx]
                    for c in 1:wq
                        nz0 = pair_col_base[boff + c]
                        for r in 1:c
                            S_nz[nz0 + r - 1] += Mblk[r, c]
                        end
                    end
                else
                    for c in 1:wq
                        nz0 = pair_col_base[boff + c]
                        for r in 1:wp
                            S_nz[nz0 + r - 1] += Mblk[r, c]
                        end
                    end
                end
            end
        end
    end

    # Snapshot unregularized diagonal
    didx = sc.diag_idx
    draw = sc.diag_raw
    @inbounds for i in 1:sc.m
        draw[i] = S_nz[didx[i]]
    end
end

@inline function _regularize_sparse_diag!(
    sc::SparseSchurCache,
    cc::ComponentDynCache,
    eps::Float64,
)
    S_nz = sc.Su.nzval
    didx = sc.diag_idx
    draw = sc.diag_raw
    reg_start = cc.reg_start
    reg_end = cc.reg_end
    @inbounds for g in eachindex(reg_start)
        r_lo = reg_start[g]
        r_hi = reg_end[g]
        bmax = 0.0
        for r in r_lo:r_hi
            d = draw[r]
            if d > bmax
                bmax = d
            end
        end
        if bmax > 0.0
            floor_val = 1e-2 * bmax
            for r in r_lo:r_hi
                d = draw[r]
                S_nz[didx[r]] = d + eps * (d > floor_val ? d : floor_val)
            end
        else
            for r in r_lo:r_hi
                S_nz[didx[r]] = 1.0
            end
        end
    end
    _sync_cholmod_values!(sc.chol_sparse, S_nz, sc.perm_from_Su)
end

@inline function _cholmod_refactor_schur!(sc::SparseSchurCache)::Bool
    S = sc.chol_sparse
    F = sc.chol_factor
    beta = sc.chol_beta
    m = sc.m
    common = CHOLMOD.getcommon(Int)::Base.RefValue{LSS.cholmod_common_struct}
    st = if sc.chol_is_super
        GC.@preserve S F beta common begin
            ccall((:cholmod_l_super_numeric, LSS.libcholmod), Cint,
                  (Ptr{CHOLMOD.cholmod_sparse}, Ptr{Cvoid}, Ptr{Float64},
                   Ptr{CHOLMOD.cholmod_factor}, Ref{LSS.cholmod_common_struct}),
                  pointer(S), C_NULL, pointer(beta), pointer(F), common)
        end
    else
        GC.@preserve S F beta common begin
            ccall((:cholmod_l_rowfac, LSS.libcholmod), Cint,
                  (Ptr{CHOLMOD.cholmod_sparse}, Ptr{Cvoid}, Ptr{Float64},
                   Csize_t, Csize_t, Ptr{CHOLMOD.cholmod_factor}, Ref{LSS.cholmod_common_struct}),
                  pointer(S), C_NULL, pointer(beta), Csize_t(0), Csize_t(m), pointer(F), common)
        end
    end
    sc.chol_refactors += 1
    return st != 0 && issuccess(F)
end

@inline function _cholmod_solve_schur!(
    lam::Vector{Float64},
    rhs::Vector{Float64},
    sc::SparseSchurCache,
)::Bool
    m = sc.m
    perm = sc.perm
    B = sc.chol_B
    X = sc.chol_X
    F = sc.chol_factor
    Xh = sc.chol_Xh
    Yh = sc.chol_Yh
    Eh = sc.chol_Eh
    common = CHOLMOD.getcommon(Int)::Base.RefValue{LSS.cholmod_common_struct}

    GC.@preserve B rhs perm begin
        pb = Ptr{Float64}(unsafe_load(pointer(B)).x)
        @inbounds for i in 1:m
            unsafe_store!(pb, rhs[perm[i]], i)
        end
    end

    st = GC.@preserve F B X Xh Yh Eh common begin
        Xh[] = pointer(X)
        ccall((:cholmod_l_solve2, LSS.libcholmod), Cint,
              (Cint, Ptr{CHOLMOD.cholmod_factor}, Ptr{CHOLMOD.cholmod_dense_struct}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ref{Ptr{CHOLMOD.cholmod_dense_struct}},
               Ref{LSS.cholmod_common_struct}),
              Cint(CHOLMOD.CHOLMOD_A), pointer(F), pointer(B), C_NULL,
              Xh, C_NULL, Yh, Eh, common)
    end
    st == 0 && return false

    GC.@preserve X lam perm begin
        px = Ptr{Float64}(unsafe_load(pointer(X)).x)
        @inbounds for i in 1:m
            lam[perm[i]] = unsafe_load(px, i)
        end
    end
    return _all_finite(lam, m)
end

function _factor_sparse_schur!(
    cc::ComponentDynCache,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
    eps::Float64,
)::Bool
    sc = cc.sparse
    if sc === nothing
        sc = _make_sparse_schur_cache(cc)
        cc.sparse = sc
    end
    _assemble_sparse_schur!(sc, cc, blocks1, blocks2, inv_mass, inv_Iw)

    # Try CHOLMOD with nominal eps, then escalated eps if ever needed
    scale = 1.0
    for _ in 1:4
        _regularize_sparse_diag!(sc, cc, eps * scale)
        if _cholmod_refactor_schur!(sc)
            sc.fact_mode = 1
            return true
        end
        scale *= 100.0
    end

    # Fallback: cached UMFPACK LU
    _regularize_sparse_diag!(sc, cc, eps)
    try
        if sc.umf_A === nothing
            umf_A, umf_from_Su = _build_full_symmetric_pattern(sc.Su)
            _sync_full_from_upper!(umf_A.nzval, sc.Su.nzval, umf_from_Su)
            F_lu = lu(umf_A; check=false)
            sc.umf_A = umf_A
            sc.umf_from_Su = umf_from_Su
            sc.umf_factor = F_lu
        else
            _sync_full_from_upper!(sc.umf_A.nzval, sc.Su.nzval, sc.umf_from_Su)
            lu!(sc.umf_factor, sc.umf_A; check=false)
        end
        sc.umf_refactors += 1
        F_lu = sc.umf_factor
        if F_lu !== nothing && issuccess(F_lu)
            sc.fact_mode = 2
            return true
        end
    catch
    end
    sc.fact_mode = 0
    return false
end

@inline function _solve_sparse_schur!(cc::ComponentDynCache)::Bool
    sc = cc.sparse::SparseSchurCache
    if sc.fact_mode == 1
        return _cholmod_solve_schur!(cc.lambda, cc.rhs, sc)
    elseif sc.fact_mode == 2
        F_lu = sc.umf_factor
        if F_lu !== nothing
            ldiv!(cc.lambda, F_lu, cc.rhs)
            return _all_finite(cc.lambda, cc.m)
        end
    end
    return false
end

@inline function _factor_schur!(
    cc::ComponentDynCache,
    blocks1::Vector{SMatrix{6,6,Float64,36}},
    blocks2::Vector{SMatrix{6,6,Float64,36}},
    inv_mass::Vector{Float64},
    inv_Iw::Vector{SMatrix{3,3,Float64,9}},
    eps::Float64,
    use_sparse::Bool,
)::Bool
    ok = if use_sparse
        _factor_sparse_schur!(cc, blocks1, blocks2, inv_mass, inv_Iw, eps)
    else
        _factor_dense_schur!(cc, blocks1, blocks2, inv_mass, inv_Iw, eps)
    end
    cc.factor_valid = ok
    cc.factor_is_sparse = use_sparse
    return ok
end

@inline function _solve_schur!(cc::ComponentDynCache, use_sparse::Bool)::Bool
    return use_sparse ? _solve_sparse_schur!(cc) : _solve_dense_schur!(cc)
end

# ---------------------------------------------------------------------------
# Energy computation
# ---------------------------------------------------------------------------

"""Compute (kinetic_energy, gravitational_potential_energy) for all movable bodies."""
function compute_energies(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
)::Tuple{Float64,Float64}
    params = dyn.params
    state = dyn.state
    g = params.gravity
    ke = 0.0
    pe = 0.0
    @inbounds for s in dyn.all_movable_slots
        m = params.mass[s]
        v = state.v[s]
        w = state.omega[s]
        wb = qrotate_inv(ws.quat[s], w)
        ke += 0.5 * m * dot(v, v) + 0.5 * dot(wb, params.I_body[s] * wb)
        pe += -m * dot(g, ws.origin[s])
    end
    return ke, pe
end

# ---------------------------------------------------------------------------
# Main time-stepping loop
# ---------------------------------------------------------------------------

function _populate_outputs!(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
)
    poses = dyn.poses
    vels = dyn.velocities
    empty!(poses)
    empty!(vels)
    slots = dyn.all_movable_slots
    bids = dyn.all_movable_body_ids
    @inbounds for i in eachindex(slots)
        s = slots[i]
        bid = bids[i]
        poses[bid] = (ws.origin[s], ws.quat[s])
        vels[bid] = (dyn.state.v[s], dyn.state.omega[s])
    end
end

function _check_state_finite(ws::WorkspaceJL, dyn::DynamicsWorkspaceJL)::Bool
    @inbounds for s in dyn.all_movable_slots
        if !all(isfinite, ws.origin[s]) || !all(isfinite, ws.quat[s]) ||
           !all(isfinite, dyn.state.v[s]) || !all(isfinite, dyn.state.omega[s])
            return false
        end
    end
    return true
end

"""
Advance forward dynamics by `nsteps` substeps of size `h` using semi-implicit
velocity-level Euler with mass-weighted position post-stabilization and velocity
re-projection.

Poses are read from and updated in place on `ws.origin` / `ws.rotation`; velocities
and time live on `dyn.state`. Steady-state calls allocate 0 bytes for both dense
and sparse linear solvers once caches are built.
"""
function step_dynamics!(
    model::PreparedModelJL,
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
    h::Float64,
    nsteps::Int=1;
    linear_solver::String="dense",
    trace_enabled::Bool=false,
)::DynamicsResultJL
    t_wall0 = time_ns()
    if !(isfinite(h) && h > 0.0)
        throw(ArgumentError("Time step h must be positive and finite (got $h)."))
    end
    if nsteps < 0
        throw(ArgumentError("nsteps must be non-negative (got $nsteps)."))
    end

    use_sparse = (linear_solver == "sparse")
    params = dyn.params
    state = dyn.state
    all_slots = dyn.all_movable_slots
    comp_caches = dyn.comp_caches
    inv_mass = params.inv_mass
    mass = params.mass
    I_body = params.I_body
    inv_I_body = params.inv_I_body
    inv_Iw = dyn.inv_Iw
    f_ext = dyn.f_ext
    tau_ext = dyn.tau_ext
    g = params.gravity
    c_lin = params.linear_damping
    c_ang = params.angular_damping
    eps = params.eps
    tol = params.tol
    max_stab = params.max_stab_iters
    forces = params.forces
    torques = params.torques
    has_forces = !isempty(forces)
    has_torques = !isempty(torques)
    has_elements = dyn.has_elements
    theta_imp = params.implicit_theta
    v_prev = dyn.v_prev
    omega_prev = dyn.omega_prev

    # Invalidate cached Schur factors at the start of a new call (caller may have edited poses)
    @inbounds for ci in eachindex(comp_caches)
        comp_caches[ci].factor_valid = false
    end

    t_unc_ns = UInt64(0)
    t_vproj_ns = UInt64(0)
    t_int_ns = UInt64(0)
    t_stab_ns = UInt64(0)
    t_vreproj_ns = UInt64(0)

    max_pos_before = 0.0
    max_pos_after = 0.0
    max_vel_before = 0.0
    max_vel_after = 0.0
    stab_iters = 0
    linear_solves = 0
    linear_failures = 0
    failed = false
    failure_reason = ""
    steps_done = 0

    for step in 1:nsteps
        # -----------------------------------------------------------------
        # 1. Unconstrained velocity update (and 1b linearly-implicit element solve)
        # -----------------------------------------------------------------
        t0 = trace_enabled ? time_ns() : UInt64(0)
        if !has_elements
            @inbounds for s in all_slots
                q = ws.quat[s]
                Iw = _rot_tensor(q, I_body[s])
                iIw = _rot_tensor(q, inv_I_body[s])
                inv_Iw[s] = iIw
                vs = state.v[s]
                ws_v = state.omega[s]
                f_ext[s] = mass[s] * g - c_lin * vs
                tau_ext[s] = -cross(ws_v, Iw * ws_v) - c_ang * ws_v
            end
            if has_forces
                @inbounds for ef in forces
                    s = ef.slot
                    if inv_mass[s] > 0.0
                        rw = qrotate(ws.quat[s], ef.local_point)
                        f_ext[s] = f_ext[s] + ef.force
                        tau_ext[s] = tau_ext[s] + cross(rw, ef.force)
                    end
                end
            end
            if has_torques
                @inbounds for et in torques
                    s = et.slot
                    if inv_mass[s] > 0.0
                        tau_ext[s] = tau_ext[s] + et.torque
                    end
                end
            end
            @inbounds for s in all_slots
                state.v[s] = state.v[s] + (h * inv_mass[s]) * f_ext[s]
                state.omega[s] = state.omega[s] + h * (inv_Iw[s] * tau_ext[s])
            end
        else
            ok_imp, reason_imp = _step_implicit_elements!(ws, dyn, h, use_sparse)
            linear_solves += 1
            if !ok_imp
                linear_failures += 1
                failed = true
                failure_reason = reason_imp
            end
        end
        if trace_enabled
            t_unc_ns += time_ns() - t0
        end
        failed && break

        # -----------------------------------------------------------------
        # 2. Velocity projection: (G M^-1 G' + eps*D) Lambda = -G u*
        # -----------------------------------------------------------------
        t0 = trace_enabled ? time_ns() : UInt64(0)
        @inbounds for ci in eachindex(comp_caches)
            cc = comp_caches[ci]
            m = cc.m
            (m == 0 || cc.n == 0) && continue
            plan = cc.plan

            if !(cc.factor_valid && cc.factor_is_sparse == use_sparse)
                _evaluate_vel_plan!(model, ws, plan, dyn, true)
                ok_fac = _factor_schur!(cc, dyn.vblocks1, dyn.vblocks2, inv_mass, inv_Iw, eps, use_sparse)
                if !ok_fac
                    linear_failures += 1
                    failed = true
                    failure_reason = "vel_project_factorization_failed"
                    break
                end
            end

            _pack_u!(cc.u_vec, plan, state.v, state.omega)
            _mul_G_u!(cc.rhs, cc, model, dyn.vblocks1, dyn.vblocks2, cc.u_vec)
            vb, fin_vb = _max_abs_finite(cc.rhs, m)
            if !fin_vb
                failed = true
                failure_reason = "nonfinite_vel_rhs"
                break
            end
            if vb > max_vel_before
                max_vel_before = vb
            end
            for i in 1:m
                cc.rhs[i] = -cc.rhs[i]
            end

            ok_sol = _solve_schur!(cc, use_sparse)
            linear_solves += 1
            if !ok_sol
                linear_failures += 1
                failed = true
                failure_reason = "vel_project_solve_failed"
                break
            end

            _mul_invM_Gt_lam!(
                cc.du_vec, cc, model, dyn.vblocks1, dyn.vblocks2,
                inv_mass, inv_Iw, cc.lambda,
            )
            for (idx, slot) in enumerate(plan.movable_slots)
                col = 6 * (idx - 1)
                state.v[slot] = state.v[slot] + SVector{3,Float64}(
                    cc.du_vec[col + 1], cc.du_vec[col + 2], cc.du_vec[col + 3]
                )
                state.omega[slot] = state.omega[slot] + SVector{3,Float64}(
                    cc.du_vec[col + 4], cc.du_vec[col + 5], cc.du_vec[col + 6]
                )
            end
        end
        if trace_enabled
            t_vproj_ns += time_ns() - t0
        end
        failed && break

        # -----------------------------------------------------------------
        # 3. Position integration: x <- x + h v+, q <- normalize(q + h H(q) w+)
        # -----------------------------------------------------------------
        t0 = trace_enabled ? time_ns() : UInt64(0)
        @inbounds for s in all_slots
            if has_forces
                ws.trial_origin[s] = ws.origin[s]
                ws.trial_quat[s] = ws.quat[s]
            end
            ws.origin[s] = ws.origin[s] + h * state.v[s]
            q = ws.quat[s]
            ws.quat[s] = qnormalize(q + h * (qvel_map(q) * state.omega[s]))
        end
        @inbounds for ci in eachindex(comp_caches)
            comp_caches[ci].factor_valid = false
        end
        if trace_enabled
            t_int_ns += time_ns() - t0
        end

        # -----------------------------------------------------------------
        # 4. Mass-weighted position post-stabilization (SHAKE):
        #    dq = -M^-1 G_n' (G_n M^-1 G_n' + eps*D)^-1 r(q), u+ += dq / h
        #    Reuses G_n and factored S_n from Step 2 (no extra AD/Cholesky)
        #    so the chord velocity aligns with the curved manifold and energy
        #    stays bounded without secular decay. Falls back to fresh G(q)
        #    Gauss-Newton if chord-SHAKE stalls on a large step.
        # -----------------------------------------------------------------
        t0 = trace_enabled ? time_ns() : UInt64(0)
        @inbounds for ci in eachindex(comp_caches)
            cc = comp_caches[ci]
            m = cc.m
            (m == 0 || cc.n == 0) && continue
            plan = cc.plan

            prev_max_r = Inf
            use_fresh_G = false

            for iter in 0:max_stab
                _evaluate_vel_plan!(model, ws, plan, dyn, use_fresh_G)
                max_r, fin_r = _max_abs_finite(ws.residual, m)
                if !fin_r
                    failed = true
                    failure_reason = "nonfinite_residual"
                    break
                end
                if iter == 0 && max_r > max_pos_before
                    max_pos_before = max_r
                end
                if max_r < tol || iter == max_stab
                    if max_r > max_pos_after
                        max_pos_after = max_r
                    end
                    break
                end

                # Switch to fresh-G Gauss-Newton if chord-SHAKE stalls
                if !use_fresh_G && iter >= 2 && max_r > 0.25 * prev_max_r
                    use_fresh_G = true
                    for slot in plan.movable_slots
                        inv_Iw[slot] = _rot_tensor(ws.quat[slot], inv_I_body[slot])
                    end
                    _evaluate_vel_plan!(model, ws, plan, dyn, true)
                end
                prev_max_r = max_r

                if use_fresh_G
                    ok_fac = _factor_schur!(cc, dyn.vblocks1, dyn.vblocks2, inv_mass, inv_Iw, eps, use_sparse)
                    if !ok_fac
                        linear_failures += 1
                        failed = true
                        failure_reason = "pos_stab_factorization_failed"
                        break
                    end
                end

                for i in 1:m
                    cc.rhs[i] = -ws.residual[i]
                end
                ok_sol = _solve_schur!(cc, use_sparse)
                linear_solves += 1
                if !ok_sol
                    linear_failures += 1
                    failed = true
                    failure_reason = "pos_stab_solve_failed"
                    break
                end

                _mul_invM_Gt_lam!(
                    cc.du_vec, cc, model, dyn.vblocks1, dyn.vblocks2,
                    inv_mass, inv_Iw, cc.lambda,
                )
                inv_h = 1.0 / h
                for (idx, slot) in enumerate(plan.movable_slots)
                    col = 6 * (idx - 1)
                    dp = SVector{3,Float64}(
                        cc.du_vec[col + 1], cc.du_vec[col + 2], cc.du_vec[col + 3]
                    )
                    dw = SVector{3,Float64}(
                        cc.du_vec[col + 4], cc.du_vec[col + 5], cc.du_vec[col + 6]
                    )
                    p_new = ws.origin[slot] + dp
                    q = ws.quat[slot]
                    q_new = qnormalize(q + qvel_map(q) * dw)
                    ws.origin[slot] = p_new
                    ws.quat[slot] = q_new
                    if !use_fresh_G
                        state.v[slot] = state.v[slot] + inv_h * dp
                        state.omega[slot] = state.omega[slot] + inv_h * dw
                    else
                        inv_Iw[slot] = _rot_tensor(q_new, inv_I_body[slot])
                    end
                end
                if use_fresh_G
                    cc.factor_valid = false
                end
                stab_iters += 1
            end
            failed && break
        end
        if trace_enabled
            t_stab_ns += time_ns() - t0
        end
        failed && break

        # -----------------------------------------------------------------
        # 5. Velocity re-projection at the corrected configuration
        # -----------------------------------------------------------------
        t0 = trace_enabled ? time_ns() : UInt64(0)
        @inbounds for ci in eachindex(comp_caches)
            cc = comp_caches[ci]
            m = cc.m
            (m == 0 || cc.n == 0) && continue
            plan = cc.plan

            for slot in plan.movable_slots
                inv_Iw[slot] = _rot_tensor(ws.quat[slot], inv_I_body[slot])
            end
            _evaluate_vel_plan!(model, ws, plan, dyn, true)
            ok_fac = _factor_schur!(cc, dyn.vblocks1, dyn.vblocks2, inv_mass, inv_Iw, eps, use_sparse)
            if !ok_fac
                linear_failures += 1
                failed = true
                failure_reason = "vel_reproject_factorization_failed"
                break
            end

            _pack_u!(cc.u_vec, plan, state.v, state.omega)
            _mul_G_u!(cc.rhs, cc, model, dyn.vblocks1, dyn.vblocks2, cc.u_vec)
            for i in 1:m
                cc.rhs[i] = -cc.rhs[i]
            end

            ok_sol = _solve_schur!(cc, use_sparse)
            linear_solves += 1
            if !ok_sol
                linear_failures += 1
                failed = true
                failure_reason = "vel_reproject_solve_failed"
                break
            end

            _mul_invM_Gt_lam!(
                cc.du_vec, cc, model, dyn.vblocks1, dyn.vblocks2,
                inv_mass, inv_Iw, cc.lambda,
            )
            for (idx, slot) in enumerate(plan.movable_slots)
                col = 6 * (idx - 1)
                dv = SVector{3,Float64}(
                    cc.du_vec[col + 1], cc.du_vec[col + 2], cc.du_vec[col + 3]
                )
                dw = SVector{3,Float64}(
                    cc.du_vec[col + 4], cc.du_vec[col + 5], cc.du_vec[col + 6]
                )
                state.v[slot] = state.v[slot] + dv
                state.omega[slot] = state.omega[slot] + dw
                cc.u_vec[col + 1] += dv[1]
                cc.u_vec[col + 2] += dv[2]
                cc.u_vec[col + 3] += dv[3]
                cc.u_vec[col + 4] += dw[1]
                cc.u_vec[col + 5] += dw[2]
                cc.u_vec[col + 6] += dw[3]
            end

            _mul_G_u!(cc.rhs, cc, model, dyn.vblocks1, dyn.vblocks2, cc.u_vec)
            va, fin_va = _max_abs_finite(cc.rhs, m)
            if !fin_va
                failed = true
                failure_reason = "nonfinite_vel_after"
                break
            end
            if va > max_vel_after
                max_vel_after = va
            end
            # cc.factor_valid remains true so next substep's Phase 2 reuses this factor!
        end
        if trace_enabled
            t_vreproj_ns += time_ns() - t0
        end
        failed && break

        # Accumulate external work
        if has_forces
            @inbounds for ef in forces
                s = ef.slot
                if inv_mass[s] > 0.0
                    p_old = ws.trial_origin[s] + qrotate(ws.trial_quat[s], ef.local_point)
                    p_new = ws.origin[s] + qrotate(ws.quat[s], ef.local_point)
                    state.external_work += dot(ef.force, p_new - p_old)
                end
            end
        end
        if has_torques
            @inbounds for et in torques
                s = et.slot
                if inv_mass[s] > 0.0
                    state.external_work += h * dot(et.torque, state.omega[s])
                end
            end
        end

        if has_elements
            _update_rsda_unwrap!(ws, dyn)
            _accumulate_element_dissipation!(ws, dyn, h)
        end

        state.t += h
        steps_done += 1
    end

    finite = !failed && _check_state_finite(ws, dyn)
    if !finite && !failed
        failed = true
        failure_reason = "nonfinite_state"
    end

    ke, pe = finite ? compute_energies(ws, dyn) : (NaN, NaN)
    el_energy = if !finite
        NaN
    elseif has_elements
        _evaluate_element_outputs!(ws, dyn)
    else
        0.0
    end
    _populate_outputs!(ws, dyn)

    phases = dyn.phases_s
    phases["unconstrained"] = t_unc_ns * 1e-9
    phases["vel_project"] = t_vproj_ns * 1e-9
    phases["integrate"] = t_int_ns * 1e-9
    phases["pos_stabilize"] = t_stab_ns * 1e-9
    phases["vel_reproject"] = t_vreproj_ns * 1e-9

    wall_s = (time_ns() - t_wall0) * 1e-9
    return DynamicsResultJL(
        finite, failed, failure_reason,
        state.t, steps_done,
        ke, pe, el_energy, state.dissipated_energy, state.external_work,
        max_pos_before, max_pos_after,
        max_vel_before, max_vel_after,
        stab_iters, linear_solves, linear_failures,
        linear_solver, wall_s, phases,
        dyn.poses, dyn.velocities, dyn.element_outputs,
    )
end

end # module Dynamics
