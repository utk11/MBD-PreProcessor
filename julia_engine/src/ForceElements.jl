# Force elements (TSDA, RSDA, Bushing) and linearly-implicit Step 1b solver.
# Included directly inside `module Dynamics` after struct definitions and sparse helpers.

function _zero_element_output(etype::Int32)::ForceElementOutputJL
    z3 = zero(SVector{3,Float64})
    return ForceElementOutputJL(etype, 0.0, z3, z3, 0.0, 0.0, 0.0)
end

function _orthonormal_basis_for_axis(a_raw::SVector{3,Float64})
    an = norm(a_raw)
    if !(isfinite(an) && an > 1e-12)
        throw(ArgumentError("RSDA axis vector must be finite and non-zero."))
    end
    a = a_raw / an
    ax, ay, az = abs(a[1]), abs(a[2]), abs(a[3])
    ref = if ax <= ay && ax <= az
        SVector(1.0, 0.0, 0.0)
    elseif ay <= az
        SVector(0.0, 1.0, 0.0)
    else
        SVector(0.0, 0.0, 1.0)
    end
    e1_raw = cross(ref, a)
    e1 = e1_raw / norm(e1_raw)
    e2 = cross(a, e1)
    return e1, e2, a
end

function make_tsda(
    slot1::Int,
    slot2::Int,
    m1_origin::SVector{3,Float64},
    m2_origin::SVector{3,Float64};
    k::Float64,
    c::Float64=0.0,
    free_length::Float64,
    preload::Float64=0.0,
    m1_R::SMatrix{3,3,Float64,9}=SMatrix{3,3,Float64,9}(I),
    m2_R::SMatrix{3,3,Float64,9}=SMatrix{3,3,Float64,9}(I),
)::ForceElementJL
    z3 = zero(SVector{3,Float64})
    return ForceElementJL(
        FE_TSDA, slot1, slot2,
        m1_origin, m2_origin, m1_R, m2_R,
        SVector(0.0, 0.0, 1.0), SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
        k, c, free_length, preload,
        z3, z3, z3, z3, z3, z3,
    )
end

function make_rsda(
    slot1::Int,
    slot2::Int,
    m1_origin::SVector{3,Float64},
    m2_origin::SVector{3,Float64},
    m1_R::SMatrix{3,3,Float64,9},
    m2_R::SMatrix{3,3,Float64,9};
    axis_local::SVector{3,Float64}=SVector(0.0, 0.0, 1.0),
    k::Float64,
    c::Float64=0.0,
    free_angle::Float64=0.0,
    preload::Float64=0.0,
)::ForceElementJL
    e1, e2, a = _orthonormal_basis_for_axis(axis_local)
    z3 = zero(SVector{3,Float64})
    return ForceElementJL(
        FE_RSDA, slot1, slot2,
        m1_origin, m2_origin, m1_R, m2_R,
        a, e1, e2,
        k, c, free_angle, preload,
        z3, z3, z3, z3, z3, z3,
    )
end

function make_bushing(
    slot1::Int,
    slot2::Int,
    m1_origin::SVector{3,Float64},
    m2_origin::SVector{3,Float64},
    m1_R::SMatrix{3,3,Float64,9},
    m2_R::SMatrix{3,3,Float64,9};
    kt::SVector{3,Float64},
    ct::SVector{3,Float64}=zero(SVector{3,Float64}),
    kr::SVector{3,Float64},
    cr::SVector{3,Float64}=zero(SVector{3,Float64}),
    preload_f::SVector{3,Float64}=zero(SVector{3,Float64}),
    preload_t::SVector{3,Float64}=zero(SVector{3,Float64}),
)::ForceElementJL
    return ForceElementJL(
        FE_BUSHING, slot1, slot2,
        m1_origin, m2_origin, m1_R, m2_R,
        SVector(0.0, 0.0, 1.0), SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
        0.0, 0.0, 0.0, 0.0,
        kt, ct, kr, cr, preload_f, preload_t,
    )
end

function _validate_force_element(
    el::ForceElementJL,
    n_slots::Int,
    is_movable::BitVector,
)
    (1 <= el.slot1 <= n_slots && 1 <= el.slot2 <= n_slots) ||
        throw(ArgumentError("Force element slots ($(el.slot1), $(el.slot2)) out of range 1:$n_slots."))
    el.slot1 != el.slot2 ||
        throw(ArgumentError("Force element must connect two different slots."))
    (is_movable[el.slot1] || is_movable[el.slot2]) ||
        throw(ArgumentError("At least one side of a force element must be movable."))
    (all(isfinite, el.m1_origin) && all(isfinite, el.m2_origin) &&
     all(isfinite, el.m1_R) && all(isfinite, el.m2_R)) ||
        throw(ArgumentError("Force element markers must be finite."))

    if el.etype == FE_TSDA
        (isfinite(el.k) && el.k >= 0.0) || throw(ArgumentError("TSDA stiffness k must be finite and >= 0 (got $(el.k))."))
        (isfinite(el.c) && el.c >= 0.0) || throw(ArgumentError("TSDA damping c must be finite and >= 0 (got $(el.c))."))
        (isfinite(el.free_val) && el.free_val >= 0.0) || throw(ArgumentError("TSDA free_length must be finite and >= 0 (got $(el.free_val))."))
        isfinite(el.preload) || throw(ArgumentError("TSDA preload must be finite."))
    elseif el.etype == FE_RSDA
        (isfinite(el.k) && el.k >= 0.0) || throw(ArgumentError("RSDA stiffness k must be finite and >= 0 (got $(el.k))."))
        (isfinite(el.c) && el.c >= 0.0) || throw(ArgumentError("RSDA damping c must be finite and >= 0 (got $(el.c))."))
        isfinite(el.free_val) || throw(ArgumentError("RSDA free_angle must be finite."))
        isfinite(el.preload) || throw(ArgumentError("RSDA preload must be finite."))
    elseif el.etype == FE_BUSHING
        (all(isfinite, el.kt) && all(x -> x >= 0.0, el.kt)) || throw(ArgumentError("Bushing kt must be finite and >= 0."))
        (all(isfinite, el.ct) && all(x -> x >= 0.0, el.ct)) || throw(ArgumentError("Bushing ct must be finite and >= 0."))
        (all(isfinite, el.kr) && all(x -> x >= 0.0, el.kr)) || throw(ArgumentError("Bushing kr must be finite and >= 0."))
        (all(isfinite, el.cr) && all(x -> x >= 0.0, el.cr)) || throw(ArgumentError("Bushing cr must be finite and >= 0."))
        (all(isfinite, el.preload_f) && all(isfinite, el.preload_t)) || throw(ArgumentError("Bushing preloads must be finite."))
    else
        throw(ArgumentError("Unknown force element type tag $(el.etype)."))
    end
end

# ---------------------------------------------------------------------------
# Dense and Sparse cache builders for the 6n x 6n SPD implicit element system
# ---------------------------------------------------------------------------

function _make_dense_implicit_cache(N::Int)::DenseImplicitCache
    return DenseImplicitCache(
        N,
        zeros(Float64, N, N),
        zeros(Float64, N, N),
        Vector{BlasInt}(undef, max(N, 1)),
        0,
    )
end

function _build_implicit_element_cache(
    n_mov::Int,
    slot_to_mov::Vector{Int},
    elements::Vector{ForceElementJL},
)::ImplicitElementCache
    n_el = length(elements)
    el_b1 = Vector{Int}(undef, n_el)
    el_b2 = Vector{Int}(undef, n_el)
    @inbounds for e in 1:n_el
        el_b1[e] = slot_to_mov[elements[e].slot1]
        el_b2[e] = slot_to_mov[elements[e].slot2]
    end
    N = 6 * n_mov
    return ImplicitElementCache(
        n_mov, N, el_b1, el_b2,
        zeros(Float64, max(N, 1)),
        zeros(Float64, max(N, 1)),
        nothing, nothing,
    )
end

function _make_sparse_implicit_cache(ic::ImplicitElementCache)::SparseImplicitCache
    n_mov = ic.n_mov
    N = ic.N
    n_el = length(ic.el_b1)

    I_buf = Int[]
    J_buf = Int[]
    V_buf = Float64[]
    sizehint!(I_buf, 21 * n_mov + 36 * n_el)
    sizehint!(J_buf, 21 * n_mov + 36 * n_el)
    sizehint!(V_buf, 21 * n_mov + 36 * n_el)

    @inbounds for b in 1:n_mov
        r0 = 6 * (b - 1)
        for c in 1:6
            for r in 1:c
                push!(I_buf, r0 + r)
                push!(J_buf, r0 + c)
                push!(V_buf, r == c ? 100.0 : 1e-9)
            end
        end
    end

    @inbounds for e in 1:n_el
        b1 = ic.el_b1[e]
        b2 = ic.el_b2[e]
        if b1 > 0 && b2 > 0 && b1 != b2
            bi = b1 < b2 ? b1 : b2
            bj = b1 < b2 ? b2 : b1
            ri0 = 6 * (bi - 1)
            rj0 = 6 * (bj - 1)
            for c in 1:6
                for r in 1:6
                    push!(I_buf, ri0 + r)
                    push!(J_buf, rj0 + c)
                    push!(V_buf, 1e-9)
                end
            end
        end
    end

    Au = sparse(I_buf, J_buf, V_buf, N, N)

    diag_col_base = Vector{Int}(undef, 6 * n_mov)
    @inbounds for b in 1:n_mov
        r0 = 6 * (b - 1)
        for c in 1:6
            base = _find_csc_nz(Au, r0 + 1, r0 + c)
            for r in 1:c
                @assert Au.rowval[base + r - 1] == r0 + r
            end
            diag_col_base[r0 + c] = base
        end
    end

    off_col_base = zeros(Int, 6 * n_el)
    @inbounds for e in 1:n_el
        b1 = ic.el_b1[e]
        b2 = ic.el_b2[e]
        if b1 > 0 && b2 > 0 && b1 != b2
            bi = b1 < b2 ? b1 : b2
            bj = b1 < b2 ? b2 : b1
            ri0 = 6 * (bi - 1)
            rj0 = 6 * (bj - 1)
            eoff = 6 * (e - 1)
            for c in 1:6
                base = _find_csc_nz(Au, ri0 + 1, rj0 + c)
                for r in 1:6
                    @assert Au.rowval[base + r - 1] == ri0 + r
                end
                off_col_base[eoff + c] = base
            end
        end
    end

    chol_orig = CHOLMOD.Sparse{Float64,Int}(Au, 1)
    F_amd = CHOLMOD.symbolic(chol_orig)
    perm = Vector{Int}(CHOLMOD.get_perm(F_amd))
    inv_perm = Vector{Int}(undef, N)
    @inbounds for i in 1:N
        inv_perm[perm[i]] = i
    end
    id_perm = collect(1:N)

    Ap_up, perm_from_Au = _build_permuted_triangle(Au, inv_perm, true)
    chol_sparse = CHOLMOD.Sparse{Float64,Int}(Ap_up, 1)
    chol_factor = CHOLMOD.symbolic(chol_sparse; perm=id_perm, postorder=false, userperm_only=true)
    cholesky!(chol_factor, chol_sparse; check=false)
    f_info = unsafe_load(pointer(chol_factor))
    chol_is_super = (f_info.is_super != 0)

    if chol_is_super
        Ap_lo, map_lo = _build_permuted_triangle(Au, inv_perm, false)
        chol_sparse_lo = CHOLMOD.Sparse{Float64,Int}(Ap_lo, -1)
        chol_factor_lo = CHOLMOD.symbolic(chol_sparse_lo; perm=id_perm, postorder=false, userperm_only=true)
        cholesky!(chol_factor_lo, chol_sparse_lo; check=false)
        f_lo = unsafe_load(pointer(chol_factor_lo))
        if f_lo.is_super != 0
            chol_sparse = chol_sparse_lo
            chol_factor = chol_factor_lo
            perm_from_Au = map_lo
            chol_is_super = true
        else
            chol_is_super = false
        end
    end

    chol_B = CHOLMOD.allocate_dense(N, 1, N, Float64)
    chol_X = CHOLMOD.allocate_dense(N, 1, N, Float64)
    GC.@preserve chol_B begin
        pb = Ptr{Float64}(unsafe_load(pointer(chol_B)).x)
        @inbounds for i in 1:N
            unsafe_store!(pb, 0.0, i)
        end
    end
    chol_Xh = Ref(pointer(chol_X))
    chol_Yh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))
    chol_Eh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))

    sc = SparseImplicitCache(
        N, Au, diag_col_base, off_col_base,
        perm, perm_from_Au,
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

function _cholmod_refactor_implicit!(sc::SparseImplicitCache)::Bool
    S = sc.chol_sparse
    F = sc.chol_factor
    beta = sc.chol_beta
    N = sc.N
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
                  pointer(S), C_NULL, pointer(beta), Csize_t(0), Csize_t(N), pointer(F), common)
        end
    end
    sc.chol_refactors += 1
    return st != 0 && issuccess(F)
end

function _cholmod_solve_implicit!(
    du::Vector{Float64},
    rhs::Vector{Float64},
    sc::SparseImplicitCache,
)::Bool
    N = sc.N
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
        @inbounds for i in 1:N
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

    GC.@preserve X du perm begin
        px = Ptr{Float64}(unsafe_load(pointer(X)).x)
        @inbounds for i in 1:N
            du[perm[i]] = unsafe_load(px, i)
        end
    end
    return _all_finite(du, N)
end

# ---------------------------------------------------------------------------
# Element kinematics, unwrapping, and lightweight block scatter (0 bytes)
# ---------------------------------------------------------------------------

@inline function _rsda_wrapped_angle(
    el::ForceElementJL,
    R1::SMatrix{3,3,Float64,9},
    R2::SMatrix{3,3,Float64,9},
)::Float64
    Rm1 = R1 * el.m1_R
    Rm2 = R2 * el.m2_R
    Rrel = transpose(Rm1) * Rm2
    Re1 = Rrel * el.e1_local
    Re2 = Rrel * el.e2_local
    c = dot(el.e1_local, Re1) + dot(el.e2_local, Re2)
    s = dot(el.e2_local, Re1) - dot(el.e1_local, Re2)
    return atan(s, c)
end

@inline function _rsda_unwrap_read(
    theta_w::Float64,
    turns::Int,
    prev::Float64,
)::Tuple{Float64,Int}
    if isnan(prev)
        return theta_w + (2.0 * pi) * turns, turns
    end
    d = theta_w - prev
    new_turns = turns
    if d > pi
        new_turns -= 1
    elseif d < -pi
        new_turns += 1
    end
    return theta_w + (2.0 * pi) * new_turns, new_turns
end

function init_rsda_unwrap!(ws::WorkspaceJL, dyn::DynamicsWorkspaceJL)
    elements = dyn.params.force_elements
    state = dyn.state
    @inbounds for e in eachindex(elements)
        el = elements[e]
        if el.etype == FE_RSDA
            tw = _rsda_wrapped_angle(el, ws.rotation[el.slot1], ws.rotation[el.slot2])
            state.rsda_prev_angle[e] = tw
        end
    end
end

function _update_rsda_unwrap!(ws::WorkspaceJL, dyn::DynamicsWorkspaceJL)
    elements = dyn.params.force_elements
    state = dyn.state
    @inbounds for e in eachindex(elements)
        el = elements[e]
        if el.etype == FE_RSDA
            tw = _rsda_wrapped_angle(el, ws.rotation[el.slot1], ws.rotation[el.slot2])
            _, new_turns = _rsda_unwrap_read(tw, state.rsda_turns[e], state.rsda_prev_angle[e])
            state.rsda_turns[e] = new_turns
            state.rsda_prev_angle[e] = tw
        end
    end
end

# Per-element-mode theta: a mode the step resolves (alpha = omega h <= 1) keeps the
# user's theta (default 1/2: conservative); an unresolved stiff mode ramps to
# backward Euler (theta = 1) by alpha = 4, so stiff bushings settle like soft
# constraints instead of beating at an aliased frequency forever.
# Returns (beta h^2, (beta - gamma) h) with beta = theta, gamma = theta (2 - 2 theta).
@inline function _mode_coeffs(theta_user::Float64, k::Float64, inv_meff::Float64, h::Float64)
    a = h * sqrt(max(k * inv_meff, 0.0))
    th = if a <= 1.0
        theta_user
    elseif a >= 4.0
        1.0
    else
        theta_user + (1.0 - theta_user) * (a - 1.0) / 3.0
    end
    return th * h * h, th * (2.0 * th - 1.0) * h
end

@inline _quad(v::SVector{3,Float64}, M::SMatrix{3,3,Float64,9}) = dot(v, M * v)

# Inverse effective mass of a bushing's translational axis u (force at x2; arms r12, r2).
@inline function _bushing_inv_meff(u::SVector{3,Float64}, im_lin::Float64,
        b1::Int, b2::Int, r12::SVector{3,Float64}, r2::SVector{3,Float64},
        iI1::SMatrix{3,3,Float64,9}, iI2::SMatrix{3,3,Float64,9})
    return im_lin + (b1 > 0 ? _quad(cross(r12, u), iI1) : 0.0) + (b2 > 0 ? _quad(cross(r2, u), iI2) : 0.0)
end

function _diag3_world(
    Rm1::SMatrix{3,3,Float64,9},
    w::SVector{3,Float64},
)::SMatrix{3,3,Float64,9}
    c1 = SVector{3,Float64}(Rm1[1, 1], Rm1[2, 1], Rm1[3, 1])
    c2 = SVector{3,Float64}(Rm1[1, 2], Rm1[2, 2], Rm1[3, 2])
    c3 = SVector{3,Float64}(Rm1[1, 3], Rm1[2, 3], Rm1[3, 3])
    M = w[1] * (c1 * transpose(c1)) + w[2] * (c2 * transpose(c2)) + w[3] * (c3 * transpose(c3))
    return 0.5 * (M + transpose(M))
end

# --- Dense upper-triangle scatter helpers (no SMatrix{6,6} temporaries) ---

function _dense_add_rank1!(
    A::Matrix{Float64},
    b1::Int,
    b2::Int,
    w::Float64,
    j1::SVector{6,Float64},
    j2::SVector{6,Float64},
)
    @inbounds if b1 > 0
        r0 = 6 * (b1 - 1)
        for c in 1:6
            wc = w * j1[c]
            col = r0 + c
            for r in 1:c
                A[r0 + r, col] += j1[r] * wc
            end
        end
    end
    @inbounds if b2 > 0
        r0 = 6 * (b2 - 1)
        for c in 1:6
            wc = w * j2[c]
            col = r0 + c
            for r in 1:c
                A[r0 + r, col] += j2[r] * wc
            end
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        if b1 < b2
            r0 = 6 * (b1 - 1)
            c0 = 6 * (b2 - 1)
            for c in 1:6
                wc = w * j2[c]
                col = c0 + c
                for r in 1:6
                    A[r0 + r, col] += j1[r] * wc
                end
            end
        else
            r0 = 6 * (b2 - 1)
            c0 = 6 * (b1 - 1)
            for c in 1:6
                wc = w * j1[c]
                col = c0 + c
                for r in 1:6
                    A[r0 + r, col] += j2[r] * wc
                end
            end
        end
    end
end

function _dense_add_ang3!(
    A::Matrix{Float64},
    b1::Int,
    b2::Int,
    Aaa::SMatrix{3,3,Float64,9},
)
    @inbounds if b1 > 0
        r0 = 6 * (b1 - 1) + 3
        for c in 1:3, r in 1:c
            A[r0 + r, r0 + c] += Aaa[r, c]
        end
    end
    @inbounds if b2 > 0
        r0 = 6 * (b2 - 1) + 3
        for c in 1:3, r in 1:c
            A[r0 + r, r0 + c] += Aaa[r, c]
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        bi = b1 < b2 ? b1 : b2
        bj = b1 < b2 ? b2 : b1
        ri0 = 6 * (bi - 1) + 3
        rj0 = 6 * (bj - 1) + 3
        for c in 1:3, r in 1:3
            A[ri0 + r, rj0 + c] -= Aaa[r, c]
        end
    end
end

function _dense_add_bushing!(
    A::Matrix{Float64},
    b1::Int,
    b2::Int,
    Wtw::SMatrix{3,3,Float64,9},
    Wrw::SMatrix{3,3,Float64,9},
    S1::SMatrix{3,3,Float64,9},
    S2::SMatrix{3,3,Float64,9},
)
    WtS1 = Wtw * S1
    WtS2 = Wtw * S2
    S1Wt = S1 * Wtw
    S2Wt = S2 * Wtw
    @inbounds if b1 > 0
        B11_rr = -S1Wt * S1 + Wrw
        r0 = 6 * (b1 - 1)
        for c in 1:3, r in 1:c
            A[r0 + r, r0 + c] += Wtw[r, c]
        end
        for c in 1:3, r in 1:3
            A[r0 + r, r0 + 3 + c] -= WtS1[r, c]
        end
        for c in 1:3, r in 1:c
            A[r0 + 3 + r, r0 + 3 + c] += B11_rr[r, c]
        end
    end
    @inbounds if b2 > 0
        B22_rr = -S2Wt * S2 + Wrw
        r0 = 6 * (b2 - 1)
        for c in 1:3, r in 1:c
            A[r0 + r, r0 + c] += Wtw[r, c]
        end
        for c in 1:3, r in 1:3
            A[r0 + r, r0 + 3 + c] -= WtS2[r, c]
        end
        for c in 1:3, r in 1:c
            A[r0 + 3 + r, r0 + 3 + c] += B22_rr[r, c]
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        B12_rr = S1Wt * S2 - Wrw
        if b1 < b2
            r0 = 6 * (b1 - 1)
            c0 = 6 * (b2 - 1)
            for c in 1:3, r in 1:3
                A[r0 + r, c0 + c] -= Wtw[r, c]
                A[r0 + r, c0 + 3 + c] += WtS2[r, c]
                A[r0 + 3 + r, c0 + c] -= S1Wt[r, c]
                A[r0 + 3 + r, c0 + 3 + c] += B12_rr[r, c]
            end
        else
            r0 = 6 * (b2 - 1)
            c0 = 6 * (b1 - 1)
            for c in 1:3, r in 1:3
                A[r0 + r, c0 + c] -= Wtw[c, r]
                A[r0 + r, c0 + 3 + c] -= S1Wt[c, r]
                A[r0 + 3 + r, c0 + c] += WtS2[c, r]
                A[r0 + 3 + r, c0 + 3 + c] += B12_rr[c, r]
            end
        end
    end
end

# --- Sparse upper-triangle scatter helpers (0 bytes) ---

function _sparse_add_rank1!(
    A_nz::Vector{Float64},
    dcb::Vector{Int},
    ocb::Vector{Int},
    e::Int,
    b1::Int,
    b2::Int,
    w::Float64,
    j1::SVector{6,Float64},
    j2::SVector{6,Float64},
)
    @inbounds if b1 > 0
        r0 = 6 * (b1 - 1)
        for c in 1:6
            wc = w * j1[c]
            nz0 = dcb[r0 + c]
            for r in 1:c
                A_nz[nz0 + r - 1] += j1[r] * wc
            end
        end
    end
    @inbounds if b2 > 0
        r0 = 6 * (b2 - 1)
        for c in 1:6
            wc = w * j2[c]
            nz0 = dcb[r0 + c]
            for r in 1:c
                A_nz[nz0 + r - 1] += j2[r] * wc
            end
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        eoff = 6 * (e - 1)
        if b1 < b2
            for c in 1:6
                wc = w * j2[c]
                nz0 = ocb[eoff + c]
                for r in 1:6
                    A_nz[nz0 + r - 1] += j1[r] * wc
                end
            end
        else
            for c in 1:6
                wc = w * j1[c]
                nz0 = ocb[eoff + c]
                for r in 1:6
                    A_nz[nz0 + r - 1] += j2[r] * wc
                end
            end
        end
    end
end

function _sparse_add_ang3!(
    A_nz::Vector{Float64},
    dcb::Vector{Int},
    ocb::Vector{Int},
    e::Int,
    b1::Int,
    b2::Int,
    Aaa::SMatrix{3,3,Float64,9},
)
    @inbounds if b1 > 0
        r0 = 6 * (b1 - 1)
        for c in 1:3
            nz0 = dcb[r0 + 3 + c] + 3
            for r in 1:c
                A_nz[nz0 + r - 1] += Aaa[r, c]
            end
        end
    end
    @inbounds if b2 > 0
        r0 = 6 * (b2 - 1)
        for c in 1:3
            nz0 = dcb[r0 + 3 + c] + 3
            for r in 1:c
                A_nz[nz0 + r - 1] += Aaa[r, c]
            end
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        eoff = 6 * (e - 1)
        for c in 1:3
            nz0 = ocb[eoff + 3 + c] + 3
            for r in 1:3
                A_nz[nz0 + r - 1] -= Aaa[r, c]
            end
        end
    end
end

function _sparse_add_bushing!(
    A_nz::Vector{Float64},
    dcb::Vector{Int},
    ocb::Vector{Int},
    e::Int,
    b1::Int,
    b2::Int,
    Wtw::SMatrix{3,3,Float64,9},
    Wrw::SMatrix{3,3,Float64,9},
    S1::SMatrix{3,3,Float64,9},
    S2::SMatrix{3,3,Float64,9},
)
    WtS1 = Wtw * S1
    WtS2 = Wtw * S2
    S1Wt = S1 * Wtw
    S2Wt = S2 * Wtw
    @inbounds if b1 > 0
        B11_rr = -S1Wt * S1 + Wrw
        r0 = 6 * (b1 - 1)
        for c in 1:3
            nz0 = dcb[r0 + c]
            for r in 1:c
                A_nz[nz0 + r - 1] += Wtw[r, c]
            end
        end
        for c in 1:3
            nz0 = dcb[r0 + 3 + c]
            for r in 1:3
                A_nz[nz0 + r - 1] -= WtS1[r, c]
            end
            for r in 1:c
                A_nz[nz0 + 3 + r - 1] += B11_rr[r, c]
            end
        end
    end
    @inbounds if b2 > 0
        B22_rr = -S2Wt * S2 + Wrw
        r0 = 6 * (b2 - 1)
        for c in 1:3
            nz0 = dcb[r0 + c]
            for r in 1:c
                A_nz[nz0 + r - 1] += Wtw[r, c]
            end
        end
        for c in 1:3
            nz0 = dcb[r0 + 3 + c]
            for r in 1:3
                A_nz[nz0 + r - 1] -= WtS2[r, c]
            end
            for r in 1:c
                A_nz[nz0 + 3 + r - 1] += B22_rr[r, c]
            end
        end
    end
    @inbounds if b1 > 0 && b2 > 0 && b1 != b2
        B12_rr = S1Wt * S2 - Wrw
        eoff = 6 * (e - 1)
        if b1 < b2
            for c in 1:3
                nz0 = ocb[eoff + c]
                for r in 1:3
                    A_nz[nz0 + r - 1] -= Wtw[r, c]
                    A_nz[nz0 + 3 + r - 1] -= S1Wt[r, c]
                end
            end
            for c in 1:3
                nz0 = ocb[eoff + 3 + c]
                for r in 1:3
                    A_nz[nz0 + r - 1] += WtS2[r, c]
                    A_nz[nz0 + 3 + r - 1] += B12_rr[r, c]
                end
            end
        else
            for c in 1:3
                nz0 = ocb[eoff + c]
                for r in 1:3
                    A_nz[nz0 + r - 1] -= Wtw[c, r]
                    A_nz[nz0 + 3 + r - 1] += WtS2[c, r]
                end
            end
            for c in 1:3
                nz0 = ocb[eoff + 3 + c]
                for r in 1:3
                    A_nz[nz0 + r - 1] -= S1Wt[c, r]
                    A_nz[nz0 + 3 + r - 1] += B12_rr[c, r]
                end
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Step 1+1b: separated dense and sparse assembly + solve (fast JIT, 0 alloc)
# ---------------------------------------------------------------------------

function _prep_body_forces_and_save_prev!(ws::WorkspaceJL, dyn::DynamicsWorkspaceJL)
    params = dyn.params
    state = dyn.state
    all_slots = dyn.all_movable_slots
    mass = params.mass
    inv_mass = params.inv_mass
    I_body = params.I_body
    inv_I_body = params.inv_I_body
    inv_Iw = dyn.inv_Iw
    f_ext = dyn.f_ext
    tau_ext = dyn.tau_ext
    v_prev = dyn.v_prev
    omega_prev = dyn.omega_prev
    g = params.gravity
    c_lin = params.linear_damping
    c_ang = params.angular_damping
    forces = params.forces
    torques = params.torques

    @inbounds for s in all_slots
        R = ws.rotation[s]
        Rt = transpose(R)
        Iw = R * I_body[s] * Rt
        inv_Iw[s] = R * inv_I_body[s] * Rt
        vs = state.v[s]
        ws_v = state.omega[s]
        v_prev[s] = vs
        omega_prev[s] = ws_v
        f_ext[s] = mass[s] * g - c_lin * vs
        tau_ext[s] = -cross(ws_v, Iw * ws_v) - c_ang * ws_v
    end
    if !isempty(forces)
        @inbounds for ef in forces
            s = ef.slot
            if inv_mass[s] > 0.0
                rw = ws.rotation[s] * ef.local_point
                f_ext[s] = f_ext[s] + ef.force
                tau_ext[s] = tau_ext[s] + cross(rw, ef.force)
            end
        end
    end
    if !isempty(torques)
        @inbounds for et in torques
            s = et.slot
            if inv_mass[s] > 0.0
                tau_ext[s] = tau_ext[s] + et.torque
            end
        end
    end
end

function _assemble_implicit_elements!(
    A_dense::Union{Nothing,Matrix{Float64}},
    A_nz::Union{Nothing,Vector{Float64}},
    dcb::Vector{Int},
    ocb::Vector{Int},
    ic::ImplicitElementCache,
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
    h::Float64,
)::Bool
    params = dyn.params
    state = dyn.state
    all_slots = dyn.all_movable_slots
    mass = params.mass
    I_body = params.I_body
    f_ext = dyn.f_ext
    tau_ext = dyn.tau_ext
    elements = params.force_elements
    theta = params.implicit_theta
    th_h = theta * h
    # Newmark-type split (positions advance with u+): springs act at
    # q_n + h (beta du + (beta - gamma) u_n), beta = theta, gamma = theta (2 - 2 theta).
    # Per-step energy factor for a linear spring is (1 + gamma a^2) / (1 + beta a^2), a = w h:
    # exactly 1 at theta = 1/2 (conservative; stiff modes rotate by ~90 deg per step
    # instead of piling up at Nyquist), Baraff-Witkin backward Euler at theta = 1.
    # Dampers are always backward Euler (h C in A): unconditionally dissipative, so
    # physical damping removes unresolved stiff modes for any theta.
    # beta h^2 and (beta - gamma) h are chosen per element mode by _mode_coeffs.
    inv_mass = params.inv_mass
    inv_Iw = dyn.inv_Iw
    is_sparse = (A_nz !== nothing)

    if is_sparse
        fill!(A_nz::Vector{Float64}, 0.0)
    else
        fill!(A_dense::Matrix{Float64}, 0.0)
    end

    # Diagonal mass blocks
    @inbounds for b in eachindex(all_slots)
        s = all_slots[b]
        R = ws.rotation[s]
        Iw = R * I_body[s] * transpose(R)
        ms = mass[s]
        r0 = 6 * (b - 1)
        if is_sparse
            nz = A_nz::Vector{Float64}
            nz[dcb[r0 + 1]] += ms
            nz[dcb[r0 + 2] + 1] += ms
            nz[dcb[r0 + 3] + 2] += ms
            for c in 1:3
                nz0 = dcb[r0 + 3 + c] + 3
                for r in 1:c
                    nz[nz0 + r - 1] += Iw[r, c]
                end
            end
        else
            A = A_dense::Matrix{Float64}
            A[r0 + 1, r0 + 1] = ms
            A[r0 + 2, r0 + 2] = ms
            A[r0 + 3, r0 + 3] = ms
            for c in 1:3, r in 1:c
                A[r0 + 3 + r, r0 + 3 + c] = Iw[r, c]
            end
        end
    end

    # Single unified element loop (compiled once instead of twice)
    el_b1 = ic.el_b1
    el_b2 = ic.el_b2
    @inbounds for e in eachindex(elements)
        el = elements[e]
        s1 = el.slot1; s2 = el.slot2
        b1 = el_b1[e]; b2 = el_b2[e]
        p1 = ws.origin[s1]; R1 = ws.rotation[s1]
        p2 = ws.origin[s2]; R2 = ws.rotation[s2]
        v1 = state.v[s1];   w1 = state.omega[s1]
        v2 = state.v[s2];   w2 = state.omega[s2]

        if el.etype == FE_TSDA
            r1 = R1 * el.m1_origin
            r2 = R2 * el.m2_origin
            diff = (p2 + r2) - (p1 + r1)
            L = norm(diff)
            L < 1e-9 && continue
            edir = diff / L
            v_rel = (v2 + cross(w2, r2)) - (v1 + cross(w1, r1))
            Ldot = dot(edir, v_rel)
            r1xe = cross(r1, edir)
            r2xe = cross(r2, edir)
            inv_meff = (b1 > 0 ? inv_mass[s1] + _quad(r1xe, inv_Iw[s1]) : 0.0) +
                       (b2 > 0 ? inv_mass[s2] + _quad(r2xe, inv_Iw[s2]) : 0.0)
            bh2, kv_h = _mode_coeffs(theta, el.k, inv_meff, h)
            sigma = el.k * ((L - el.free_val) + kv_h * Ldot) + el.c * Ldot + el.preload
            fw = sigma * edir
            if b1 > 0
                f_ext[s1] = f_ext[s1] + fw
                tau_ext[s1] = tau_ext[s1] + cross(r1, fw)
            end
            if b2 > 0
                f_ext[s2] = f_ext[s2] - fw
                tau_ext[s2] = tau_ext[s2] + cross(r2, -fw)
            end
            w_sc = h * el.c + bh2 * el.k
            if w_sc > 0.0
                j1 = SVector{6,Float64}(-edir[1], -edir[2], -edir[3], -r1xe[1], -r1xe[2], -r1xe[3])
                j2 = SVector{6,Float64}( edir[1],  edir[2],  edir[3],  r2xe[1],  r2xe[2],  r2xe[3])
                if is_sparse
                    _sparse_add_rank1!(A_nz::Vector{Float64}, dcb, ocb, e, b1, b2, w_sc, j1, j2)
                else
                    _dense_add_rank1!(A_dense::Matrix{Float64}, b1, b2, w_sc, j1, j2)
                end
            end
        elseif el.etype == FE_RSDA
            tw = _rsda_wrapped_angle(el, R1, R2)
            if isnan(state.rsda_prev_angle[e])
                state.rsda_prev_angle[e] = tw
            end
            theta_u, new_turns = _rsda_unwrap_read(tw, state.rsda_turns[e], state.rsda_prev_angle[e])
            state.rsda_turns[e] = new_turns
            state.rsda_prev_angle[e] = tw

            a_w = (R1 * el.m1_R) * el.axis_local
            tdot = dot(a_w, w2 - w1)
            inv_Ieff = (b1 > 0 ? _quad(a_w, inv_Iw[s1]) : 0.0) + (b2 > 0 ? _quad(a_w, inv_Iw[s2]) : 0.0)
            bh2, kv_h = _mode_coeffs(theta, el.k, inv_Ieff, h)
            sigma = el.k * ((theta_u - el.free_val) + kv_h * tdot) + el.c * tdot + el.preload
            t1 = sigma * a_w
            if b1 > 0
                tau_ext[s1] = tau_ext[s1] + t1
            end
            if b2 > 0
                tau_ext[s2] = tau_ext[s2] - t1
            end
            w_sc = h * el.c + bh2 * el.k
            if w_sc > 0.0
                Aaa = w_sc * (a_w * transpose(a_w))
                if is_sparse
                    _sparse_add_ang3!(A_nz::Vector{Float64}, dcb, ocb, e, b1, b2, Aaa)
                else
                    _dense_add_ang3!(A_dense::Matrix{Float64}, b1, b2, Aaa)
                end
            end
        else # FE_BUSHING
            r1 = R1 * el.m1_origin
            r2 = R2 * el.m2_origin
            x1 = p1 + r1
            x2 = p2 + r2
            r12 = x2 - p1
            Rm1 = R1 * el.m1_R
            Rm2 = R2 * el.m2_R
            Rm1t = transpose(Rm1)

            d = Rm1t * (x2 - x1)
            phi = log_so3(Rm1t * Rm2)
            v_rel_w = (v2 + cross(w2, r2)) - (v1 + cross(w1, r12))
            ddot = Rm1t * v_rel_w
            wrel = Rm1t * (w2 - w1)

            # Per-axis mode coefficients (axes of marker1's frame).
            u1 = SVector{3,Float64}(Rm1[1, 1], Rm1[2, 1], Rm1[3, 1])
            u2 = SVector{3,Float64}(Rm1[1, 2], Rm1[2, 2], Rm1[3, 2])
            u3 = SVector{3,Float64}(Rm1[1, 3], Rm1[2, 3], Rm1[3, 3])
            im_lin = (b1 > 0 ? inv_mass[s1] : 0.0) + (b2 > 0 ? inv_mass[s2] : 0.0)
            iIt = (b1 > 0 ? inv_Iw[s1] : zero(SMatrix{3,3,Float64,9})) + (b2 > 0 ? inv_Iw[s2] : zero(SMatrix{3,3,Float64,9}))
            iI1 = inv_Iw[s1]; iI2 = inv_Iw[s2]
            ct1 = _mode_coeffs(theta, el.kt[1], _bushing_inv_meff(u1, im_lin, b1, b2, r12, r2, iI1, iI2), h)
            ct2 = _mode_coeffs(theta, el.kt[2], _bushing_inv_meff(u2, im_lin, b1, b2, r12, r2, iI1, iI2), h)
            ct3 = _mode_coeffs(theta, el.kt[3], _bushing_inv_meff(u3, im_lin, b1, b2, r12, r2, iI1, iI2), h)
            cr1 = _mode_coeffs(theta, el.kr[1], _quad(u1, iIt), h)
            cr2 = _mode_coeffs(theta, el.kr[2], _quad(u2, iIt), h)
            cr3 = _mode_coeffs(theta, el.kr[3], _quad(u3, iIt), h)
            bt = SVector{3,Float64}(ct1[1], ct2[1], ct3[1]); kvt = SVector{3,Float64}(ct1[2], ct2[2], ct3[2])
            br = SVector{3,Float64}(cr1[1], cr2[1], cr3[1]); kvr = SVector{3,Float64}(cr1[2], cr2[2], cr3[2])
            Floc = el.kt .* (d + kvt .* ddot) + el.ct .* ddot + el.preload_f
            Tloc = el.kr .* (phi + kvr .* wrel) + el.cr .* wrel + el.preload_t
            Fw = Rm1 * Floc
            Tw = Rm1 * Tloc
            if b1 > 0
                f_ext[s1] = f_ext[s1] + Fw
                tau_ext[s1] = tau_ext[s1] + cross(r12, Fw) + Tw
            end
            if b2 > 0
                f_ext[s2] = f_ext[s2] - Fw
                tau_ext[s2] = tau_ext[s2] + cross(r2, -Fw) - Tw
            end
            Wtw = _diag3_world(Rm1, h * el.ct + bt .* el.kt)
            Wrw = _diag3_world(Rm1, h * el.cr + br .* el.kr)
            S1 = skew(r12)
            S2 = skew(r2)
            if is_sparse
                _sparse_add_bushing!(A_nz::Vector{Float64}, dcb, ocb, e, b1, b2, Wtw, Wrw, S1, S2)
            else
                _dense_add_bushing!(A_dense::Matrix{Float64}, b1, b2, Wtw, Wrw, S1, S2)
            end
        end
    end

    rhs = ic.rhs
    @inbounds for b in eachindex(all_slots)
        s = all_slots[b]
        col = 6 * (b - 1)
        fs = f_ext[s]; ts = tau_ext[s]
        rhs[col + 1] = h * fs[1]; rhs[col + 2] = h * fs[2]; rhs[col + 3] = h * fs[3]
        rhs[col + 4] = h * ts[1]; rhs[col + 5] = h * ts[2]; rhs[col + 6] = h * ts[3]
    end
    return _all_finite(rhs, ic.N)
end

function _solve_implicit_dense!(dc::DenseImplicitCache, ic::ImplicitElementCache)::Tuple{Bool,String}
    N = ic.N
    A = dc.A_raw
    rhs = ic.rhs
    du = ic.du
    @inbounds for j in 1:N, i in 1:j
        dc.A_work[i, j] = A[i, j]
    end
    _, info = LAPACK.potrf!('U', dc.A_work)
    if info == 0
        dc.fact_mode = 1
        @inbounds for i in 1:N
            du[i] = rhs[i]
        end
        LAPACK.potrs!('U', dc.A_work, du)
        return _all_finite(du, N) ? (true, "") : (false, "implicit_element_solve_failed")
    end
    @inbounds for j in 1:N, i in 1:j
        dc.A_work[i, j] = A[i, j]
        dc.A_work[j, i] = A[i, j]
    end
    _, _, info_lu = LAPACK.getrf!(dc.A_work, dc.ipiv)
    if info_lu == 0
        dc.fact_mode = 2
        @inbounds for i in 1:N
            du[i] = rhs[i]
        end
        LAPACK.getrs!('N', dc.A_work, dc.ipiv, du)
        return _all_finite(du, N) ? (true, "") : (false, "implicit_element_solve_failed")
    end
    return false, "implicit_element_solve_failed"
end

function _solve_implicit_sparse!(sc::SparseImplicitCache, ic::ImplicitElementCache)::Tuple{Bool,String}
    N = ic.N
    A_nz = sc.Au.nzval
    rhs = ic.rhs
    du = ic.du
    _sync_cholmod_values!(sc.chol_sparse, A_nz, sc.perm_from_Au)
    if _cholmod_refactor_implicit!(sc)
        sc.fact_mode = 1
        return _cholmod_solve_implicit!(du, rhs, sc) ? (true, "") : (false, "implicit_element_solve_failed")
    end
    try
        if sc.umf_A === nothing
            umf_A, umf_from_Au = _build_full_symmetric_pattern(sc.Au)
            _sync_full_from_upper!(umf_A.nzval, A_nz, umf_from_Au)
            F_lu = lu(umf_A; check=false)
            sc.umf_A = umf_A
            sc.umf_from_Au = umf_from_Au
            sc.umf_factor = F_lu
        else
            _sync_full_from_upper!(sc.umf_A.nzval, A_nz, sc.umf_from_Au)
            lu!(sc.umf_factor, sc.umf_A; check=false)
        end
        sc.umf_refactors += 1
        F_lu = sc.umf_factor
        if F_lu !== nothing && issuccess(F_lu)
            sc.fact_mode = 2
            ldiv!(du, F_lu, rhs)
            return _all_finite(du, N) ? (true, "") : (false, "implicit_element_solve_failed")
        end
    catch
    end
    return false, "implicit_element_solve_failed"
end

const _EMPTY_INT_VEC = Int[]

function _step_implicit_elements!(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
    h::Float64,
    use_sparse::Bool,
)::Tuple{Bool,String}
    ic = dyn.implicit_cache::ImplicitElementCache
    ic.N == 0 && return true, ""

    _prep_body_forces_and_save_prev!(ws, dyn)

    ok, reason = if use_sparse
        sc = ic.sparse
        if sc === nothing
            sc = _make_sparse_implicit_cache(ic)
            ic.sparse = sc
        end
        fin = _assemble_implicit_elements!(nothing, sc.Au.nzval, sc.diag_col_base, sc.off_col_base, ic, ws, dyn, h)
        fin ? _solve_implicit_sparse!(sc, ic) : (false, "nonfinite_element_rhs")
    else
        dc = ic.dense
        if dc === nothing
            dc = _make_dense_implicit_cache(ic.N)
            ic.dense = dc
        end
        fin = _assemble_implicit_elements!(dc.A_raw, nothing, _EMPTY_INT_VEC, _EMPTY_INT_VEC, ic, ws, dyn, h)
        fin ? _solve_implicit_dense!(dc, ic) : (false, "nonfinite_element_rhs")
    end
    ok || return false, reason

    all_slots = dyn.all_movable_slots
    state = dyn.state
    v_prev = dyn.v_prev
    omega_prev = dyn.omega_prev
    du = ic.du
    @inbounds for b in eachindex(all_slots)
        s = all_slots[b]
        col = 6 * (b - 1)
        state.v[s] = v_prev[s] + SVector{3,Float64}(du[col + 1], du[col + 2], du[col + 3])
        state.omega[s] = omega_prev[s] + SVector{3,Float64}(du[col + 4], du[col + 5], du[col + 6])
    end
    return true, ""
end

# ---------------------------------------------------------------------------
# Element potential energy, dissipation, and per-element reporting (0 bytes)
# ---------------------------------------------------------------------------

function _accumulate_element_dissipation!(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
    h::Float64,
)
    params = dyn.params
    state = dyn.state
    elements = params.force_elements
    power = 0.0
    @inbounds for e in eachindex(elements)
        el = elements[e]
        s1 = el.slot1
        s2 = el.slot2
        p1 = ws.origin[s1]; R1 = ws.rotation[s1]
        p2 = ws.origin[s2]; R2 = ws.rotation[s2]
        v1 = state.v[s1];   w1 = state.omega[s1]
        v2 = state.v[s2];   w2 = state.omega[s2]

        if el.etype == FE_TSDA
            if el.c > 0.0
                r1 = R1 * el.m1_origin
                r2 = R2 * el.m2_origin
                diff = (p2 + r2) - (p1 + r1)
                L = norm(diff)
                if L >= 1e-9
                    edir = diff / L
                    v_rel = (v2 + cross(w2, r2)) - (v1 + cross(w1, r1))
                    Ldot = dot(edir, v_rel)
                    power += el.c * Ldot * Ldot
                end
            end
        elseif el.etype == FE_RSDA
            if el.c > 0.0
                a_w = (R1 * el.m1_R) * el.axis_local
                tdot = dot(a_w, w2 - w1)
                power += el.c * tdot * tdot
            end
        else # FE_BUSHING
            r2 = R2 * el.m2_origin
            x2 = p2 + r2
            r12 = x2 - p1
            Rm1 = R1 * el.m1_R
            Rm1t = transpose(Rm1)
            v_rel_w = (v2 + cross(w2, r2)) - (v1 + cross(w1, r12))
            ddot = Rm1t * v_rel_w
            wrel = Rm1t * (w2 - w1)
            power += dot(ddot, el.ct .* ddot) + dot(wrel, el.cr .* wrel)
        end
    end

    c_lin = params.linear_damping
    c_ang = params.angular_damping
    if c_lin > 0.0 || c_ang > 0.0
        @inbounds for s in dyn.all_movable_slots
            v = state.v[s]
            w = state.omega[s]
            power += c_lin * dot(v, v) + c_ang * dot(w, w)
        end
    end
    state.dissipated_energy += h * power
end

function _evaluate_element_outputs!(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
)::Float64
    elements = dyn.params.force_elements
    state = dyn.state
    outs = dyn.element_outputs
    z3 = zero(SVector{3,Float64})
    total_pe = 0.0
    @inbounds for e in eachindex(elements)
        el = elements[e]
        s1 = el.slot1
        s2 = el.slot2
        p1 = ws.origin[s1]; R1 = ws.rotation[s1]
        p2 = ws.origin[s2]; R2 = ws.rotation[s2]
        v1 = state.v[s1];   w1 = state.omega[s1]
        v2 = state.v[s2];   w2 = state.omega[s2]

        if el.etype == FE_TSDA
            r1 = R1 * el.m1_origin
            r2 = R2 * el.m2_origin
            diff = (p2 + r2) - (p1 + r1)
            L = norm(diff)
            dl = L - el.free_val
            pe = 0.5 * el.k * dl * dl
            fmag = 0.0
            if L >= 1e-9
                edir = diff / L
                v_rel = (v2 + cross(w2, r2)) - (v1 + cross(w1, r1))
                Ldot = dot(edir, v_rel)
                fmag = abs(el.k * dl + el.c * Ldot + el.preload)
            end
            outs[e] = ForceElementOutputJL(FE_TSDA, dl, z3, z3, fmag, 0.0, pe)
            total_pe += pe
        elseif el.etype == FE_RSDA
            tw = _rsda_wrapped_angle(el, R1, R2)
            theta_unwrapped, _ = _rsda_unwrap_read(tw, state.rsda_turns[e], state.rsda_prev_angle[e])
            dth = theta_unwrapped - el.free_val
            pe = 0.5 * el.k * dth * dth
            a_w = (R1 * el.m1_R) * el.axis_local
            tdot = dot(a_w, w2 - w1)
            tmag = abs(el.k * dth + el.c * tdot + el.preload)
            outs[e] = ForceElementOutputJL(FE_RSDA, dth, z3, z3, 0.0, tmag, pe)
            total_pe += pe
        else # FE_BUSHING
            r1 = R1 * el.m1_origin
            r2 = R2 * el.m2_origin
            x1 = p1 + r1
            x2 = p2 + r2
            r12 = x2 - p1
            Rm1 = R1 * el.m1_R
            Rm2 = R2 * el.m2_R
            Rm1t = transpose(Rm1)
            d = Rm1t * (x2 - x1)
            phi = log_so3(Rm1t * Rm2)
            v_rel_w = (v2 + cross(w2, r2)) - (v1 + cross(w1, r12))
            ddot = Rm1t * v_rel_w
            wrel = Rm1t * (w2 - w1)
            Floc = el.kt .* d + el.ct .* ddot + el.preload_f
            Tloc = el.kr .* phi + el.cr .* wrel + el.preload_t
            pe = 0.5 * dot(d, el.kt .* d) + 0.5 * dot(phi, el.kr .* phi)
            outs[e] = ForceElementOutputJL(FE_BUSHING, 0.0, d, phi, norm(Floc), norm(Tloc), pe)
            total_pe += pe
        end
    end
    return total_pe
end

"""Compute total potential energy stored in all force elements (0.0 when none exist)."""
function compute_element_energy(
    ws::WorkspaceJL,
    dyn::DynamicsWorkspaceJL,
)::Float64
    dyn.has_elements || return 0.0
    return _evaluate_element_outputs!(ws, dyn)
end
