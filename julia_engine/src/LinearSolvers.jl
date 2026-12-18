module LinearSolvers

using LinearAlgebra
using SparseArrays

const CHOLMOD = SparseArrays.CHOLMOD
const LSS = SparseArrays.LibSuiteSparse
const BlasInt = LinearAlgebra.BlasInt

export LinearStep, SparseNormalCache, make_sparse_normal_cache, update_normal_equations!
export solve_dense_damped!, solve_sparse_damped!

const DIAG_FLOOR = 1e-6

struct LinearStep
    finite::Bool
    step_norm::Float64
    linear_residual::Float64
    factorization::String
    iterations::Int
    failure_reason::String
end

@inline function _all_finite(v::AbstractVector{Float64})::Bool
    @inbounds for i in eachindex(v)
        if !isfinite(v[i])
            return false
        end
    end
    return true
end

@inline function _marquardt_diag_floor(H::AbstractMatrix{Float64}, i::Int, ncols::Int)::Float64
    # Dimensionally consistent per-body block floor (7 coords = 3 pos + 4 quat):
    # isotropic within each body's 3-position block so rank-1 rows (DISTANCE, PLANAR)
    # step purely along their gradient without blowing up near-zero components, while
    # leaving well-conditioned 3-row position blocks (REVOLUTE/FIXED/SPHERICAL) unchanged.
    if ncols % 7 == 0
        rem = (i - 1) % 7
        base = i - rem
        if rem < 3
            m = max(H[base, base], H[base + 1, base + 1], H[base + 2, base + 2])
            return max(DIAG_FLOOR, m)
        else
            m = max(H[base + 3, base + 3], H[base + 4, base + 4], H[base + 5, base + 5], H[base + 6, base + 6])
            return max(DIAG_FLOOR, 1e-3 * m)
        end
    end
    return DIAG_FLOOR
end

@inline function _marquardt_diag_floor_vec(H_diag::AbstractVector{Float64}, i::Int, ncols::Int)::Float64
    if ncols % 7 == 0
        rem = (i - 1) % 7
        base = i - rem
        if rem < 3
            m = max(H_diag[base], H_diag[base + 1], H_diag[base + 2])
            return max(DIAG_FLOOR, m)
        else
            m = max(H_diag[base + 3], H_diag[base + 4], H_diag[base + 5], H_diag[base + 6])
            return max(DIAG_FLOOR, 1e-3 * m)
        end
    end
    return DIAG_FLOOR
end

"""
Solve the Marquardt-damped normal equations:
    (J' * J + lam * diag(max(diag(J'*J), floor))) * delta = -J' * r
in place using preallocated dense scratch buffers (H, g, sys, delta, ipiv).
"""
function solve_dense_damped!(
    J::AbstractMatrix{Float64},
    r::AbstractVector{Float64},
    lam::Float64,
    H::AbstractMatrix{Float64},
    g::AbstractVector{Float64},
    delta::AbstractVector{Float64},
    sys::AbstractMatrix{Float64},
    ipiv::Union{Nothing,AbstractVector{BlasInt}}=nothing,
)::LinearStep
    ncols = size(J, 2)
    if ncols == 0
        return LinearStep(true, 0.0, 0.0, "empty", 0, "")
    end

    # H = J' * J, g = -J' * r
    mul!(H, transpose(J), J)
    mul!(g, transpose(J), r)
    @inbounds for i in 1:ncols
        g[i] = -g[i]
    end

    copyto!(sys, H)
    @inbounds for i in 1:ncols
        d = max(H[i, i], _marquardt_diag_floor(H, i, ncols))
        sys[i, i] = H[i, i] + lam * d
    end

    copyto!(delta, g)
    fact_name = "cholesky"
    solved = false

    # 1. Try fast Cholesky (SPD)
    if ncols > 12
        F = cholesky!(Symmetric(sys); check=false)
        if issuccess(F)
            ldiv!(F, delta)
            solved = _all_finite(delta)
        end
    end

    # 2. Fallback to LU (also default for tiny systems <= 12 unknowns)
    if !solved
        copyto!(sys, H)
        @inbounds for i in 1:ncols
            sys[i, i] = H[i, i] + lam * max(H[i, i], _marquardt_diag_floor(H, i, ncols))
        end
        copyto!(delta, g)
        fact_name = "lu"
        if ipiv !== nothing
            _, _, info = LAPACK.getrf!(sys, ipiv)
            if info == 0
                LAPACK.getrs!('N', sys, ipiv, delta)
                solved = _all_finite(delta)
            end
        else
            F = lu!(sys; check=false)
            if issuccess(F)
                ldiv!(F, delta)
                solved = _all_finite(delta)
            end
        end
    end

    # 3. Last-resort SVD least-squares fallback for rank-deficient / singular systems
    if !solved
        copyto!(sys, H)
        @inbounds for i in 1:ncols
            sys[i, i] = H[i, i] + lam * max(H[i, i], _marquardt_diag_floor(H, i, ncols))
        end
        fact_name = "svd"
        try
            F = svd(sys)
            tol = max(size(sys)...) * eps(Float64) * (isempty(F.S) ? 1.0 : F.S[1])
            sinv = [s > tol ? inv(s) : 0.0 for s in F.S]
            delta .= F.V * (sinv .* (F.U' * g))
            solved = _all_finite(delta)
        catch
            solved = false
        end
    end

    if !solved
        fill!(delta, 0.0)
        return LinearStep(false, Inf, Inf, fact_name, 0, "factorization_failed")
    end

    snorm = norm(delta)
    if !isfinite(snorm)
        fill!(delta, 0.0)
        return LinearStep(false, Inf, Inf, fact_name, 0, "nonfinite_step")
    end
    return LinearStep(true, snorm, 0.0, fact_name, 1, "")
end

"""
Cached symbolic structure and factorizations for solving the Marquardt-damped
sparse normal equations:
    (J' * J + lam * Diagonal(max.(diag(J'*J), DIAG_FLOOR))) * delta = -J' * r
for a fixed CSC sparsity pattern of `J`.

Per iteration, only the numeric values of `Au = triu(J'J) + D`, `g = -J'r`,
the permuted CHOLMOD numeric values, and the in-place numeric refactorization
and triangular solve are recomputed without heap allocations.
"""
mutable struct SparseNormalCache
    nrows::Int
    ncols::Int
    # CSR view of J mapping each stored row entry back to its index in J.nzval
    row_ptr::Vector{Int}
    row_col::Vector{Int}
    row_jnz::Vector{Int}
    # Fixed upper-triangular CSC pattern of triu(J'J) ∪ diag(1:ncols)
    Au::SparseMatrixCSC{Float64,Int}
    diag_idx::Vector{Int}
    H_diag::Vector{Float64}
    # Reusable numeric scratch buffers
    col_acc::Vector{Float64}
    g::Vector{Float64}
    # AMD fill-reducing permutation and direct map from Au.nzval -> permuted chol_sparse.x
    perm::Vector{Int}
    perm_from_Au::Vector{Int}
    # Persistent pre-permuted CHOLMOD matrix, numeric factor, and solve2 workspace
    chol_sparse::CHOLMOD.Sparse{Float64,Int}
    chol_factor::CHOLMOD.Factor{Float64,Int}
    chol_is_super::Bool
    chol_beta::Vector{Float64}
    chol_B::CHOLMOD.Dense{Float64}
    chol_X::CHOLMOD.Dense{Float64}
    chol_Xh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Yh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    chol_Eh::Base.RefValue{Ptr{CHOLMOD.cholmod_dense_struct}}
    # Lazy UMFPACK LU fallback cache (built only if CHOLMOD fails)
    umf_A::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    umf_from_Au::Vector{Int}
    umf_factor::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}
    # Reuse/diagnostic counters
    symbolic_builds::Int
    chol_refactors::Int
    umf_builds::Int
    umf_refactors::Int
end

"""Copy `Au.nzval` into the pre-permuted `CHOLMOD.Sparse` numeric buffer in place."""
@inline function _sync_cholmod_values!(
    S::CHOLMOD.Sparse{Float64,Int},
    nzval::Vector{Float64},
    perm_from_Au::Vector{Int},
)
    n = length(perm_from_Au)
    n == 0 && return
    GC.@preserve S nzval perm_from_Au begin
        cs = unsafe_load(pointer(S))
        px = Ptr{Float64}(cs.x)
        @inbounds for k in 1:n
            unsafe_store!(px, nzval[perm_from_Au[k]], k)
        end
    end
end

"""
Build the permuted triangular CSC matrix `Ap` with `Ap[i, j] = A[perm[i], perm[j]]`
(upper triangle if `upper == true`, lower triangle if `upper == false`), initialized
to the identity matrix (1.0 on diagonal, 0.0 off-diagonal), along with the 1-to-1
index map `perm_from_Au` such that `Ap.nzval[k] == Au.nzval[perm_from_Au[k]]`.
"""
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

    # Sort each column in ascending row order, keeping perm_from_Au aligned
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

    # Initialize to identity values so initial numeric cholesky! always succeeds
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

@inline function _cholmod_numeric_refactor!(cache::SparseNormalCache)::Bool
    S = cache.chol_sparse
    F = cache.chol_factor
    beta = cache.chol_beta
    n = cache.ncols
    common = CHOLMOD.getcommon(Int)::Base.RefValue{LSS.cholmod_common_struct}
    st = if cache.chol_is_super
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
                  pointer(S), C_NULL, pointer(beta), Csize_t(0), Csize_t(n), pointer(F), common)
        end
    end
    return st != 0 && issuccess(F)
end

@inline function _cholmod_solve_permuted!(
    delta::AbstractVector{Float64},
    cache::SparseNormalCache,
)::Bool
    n = cache.ncols
    perm = cache.perm
    g = cache.g
    B = cache.chol_B
    X = cache.chol_X
    F = cache.chol_factor
    Xh = cache.chol_Xh
    Yh = cache.chol_Yh
    Eh = cache.chol_Eh
    common = CHOLMOD.getcommon(Int)::Base.RefValue{LSS.cholmod_common_struct}

    GC.@preserve B g perm begin
        pb = Ptr{Float64}(unsafe_load(pointer(B)).x)
        @inbounds for i in 1:n
            unsafe_store!(pb, g[perm[i]], i)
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

    GC.@preserve X delta perm begin
        px = Ptr{Float64}(unsafe_load(pointer(X)).x)
        @inbounds for i in 1:n
            delta[perm[i]] = unsafe_load(px, i)
        end
    end
    return true
end

"""Build a full symmetric CSC pattern from upper-triangular `Au` plus an index map."""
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

    # Pass 1: upper entries (i <= j) in ascending row order within each column j
    @inbounds for j in 1:n
        for p in A_cp[j]:(A_cp[j + 1] - 1)
            i = A_rv[p]
            pos = cursor[j]
            full_rv[pos] = i
            umf_from_Au[pos] = p
            cursor[j] = pos + 1
        end
    end
    # Pass 2: strictly lower entries (j > i) placed into column i in ascending j order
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

    full_nz = Vector{Float64}(undef, nnz_full)
    return SparseMatrixCSC(n, n, full_cp, full_rv, full_nz), umf_from_Au
end

@inline function _sync_full_from_upper!(
    full_nz::Vector{Float64},
    upper_nz::Vector{Float64},
    umf_from_Au::Vector{Int},
)
    @inbounds for p in eachindex(umf_from_Au)
        full_nz[p] = upper_nz[umf_from_Au[p]]
    end
end

"""
Precompute the fixed CSR index of `J`, the symbolic upper-triangular pattern of
`A = triu(J'J) ∪ diag`, diagonal entry positions, and the CHOLMOD symbolic
factorization once for the CSC sparsity pattern of `J`.
"""
function make_sparse_normal_cache(J::SparseMatrixCSC{Float64,Int})::SparseNormalCache
    m, n = size(J)
    nnz_J = nnz(J)
    J_cp = J.colptr
    J_rv = J.rowval

    # 1. Build CSR view of J (row_col is sorted ascending per row because j = 1..n)
    row_counts = zeros(Int, m)
    @inbounds for p in 1:nnz_J
        row_counts[J_rv[p]] += 1
    end
    row_ptr = Vector{Int}(undef, m + 1)
    row_ptr[1] = 1
    @inbounds for r in 1:m
        row_ptr[r + 1] = row_ptr[r] + row_counts[r]
    end
    row_col = Vector{Int}(undef, nnz_J)
    row_jnz = Vector{Int}(undef, nnz_J)
    cursor = copy(row_ptr)
    @inbounds for j in 1:n
        for p in J_cp[j]:(J_cp[j + 1] - 1)
            r = J_rv[p]
            pos = cursor[r]
            row_col[pos] = j
            row_jnz[pos] = p
            cursor[r] = pos + 1
        end
    end

    # 2. Symbolic pattern of Au = triu(J'J) ∪ diag(1:n) via Gustavson reachability
    seen = zeros(Int, n)
    Au_colptr = Vector{Int}(undef, n + 1)
    Au_rowval = Int[]
    sizehint!(Au_rowval, max(n, nnz_J))
    Au_colptr[1] = 1
    @inbounds for j in 1:n
        col_start = length(Au_rowval) + 1
        seen[j] = j
        push!(Au_rowval, j)
        for pj in J_cp[j]:(J_cp[j + 1] - 1)
            r = J_rv[pj]
            for pr in row_ptr[r]:(row_ptr[r + 1] - 1)
                c = row_col[pr]
                c > j && break
                if seen[c] != j
                    seen[c] = j
                    push!(Au_rowval, c)
                end
            end
        end
        sort!(@view Au_rowval[col_start:end])
        Au_colptr[j + 1] = length(Au_rowval) + 1
    end

    nnz_Au = length(Au_rowval)
    Au = SparseMatrixCSC(n, n, Au_colptr, Au_rowval, ones(Float64, nnz_Au))
    diag_idx = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        idx = Au_colptr[j + 1] - 1
        @assert Au_rowval[idx] == j
        diag_idx[j] = idx
    end

    # 3. Compute one-time AMD fill-reducing permutation, then pre-permute the CSC
    #    triangle so per-iteration CHOLMOD numeric refactorization & solve2 run in place
    #    with zero heap allocations.
    if n == 0
        chol_sparse = CHOLMOD.Sparse{Float64,Int}(Au, 1)
        chol_factor = CHOLMOD.symbolic(chol_sparse)
        chol_B = CHOLMOD.allocate_dense(0, 1, 1, Float64)
        chol_X = CHOLMOD.allocate_dense(0, 1, 1, Float64)
        return SparseNormalCache(
            m, n,
            row_ptr, row_col, row_jnz,
            Au, diag_idx, zeros(Float64, 0),
            zeros(Float64, 0), zeros(Float64, 0),
            Int[], Int[],
            chol_sparse, chol_factor, false, [0.0, 0.0],
            chol_B, chol_X,
            Ref(pointer(chol_X)),
            Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL)),
            Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL)),
            nothing, Int[], nothing,
            1, 0, 0, 0,
        )
    end

    chol_orig = CHOLMOD.Sparse{Float64,Int}(Au, 1)
    F_amd = CHOLMOD.symbolic(chol_orig)
    perm = Vector{Int}(CHOLMOD.get_perm(F_amd))
    inv_perm = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        inv_perm[perm[i]] = i
    end
    id_perm = collect(1:n)

    # Start with pre-permuted upper triangle (required by cholmod_l_rowfac)
    Ap_up, perm_from_Au = _build_permuted_triangle(Au, inv_perm, true)
    chol_sparse = CHOLMOD.Sparse{Float64,Int}(Ap_up, 1)
    GC.@preserve chol_sparse begin
        cs = unsafe_load(pointer(chol_sparse))
        @assert cs.stype == 1 && cs.sorted != 0 && cs.packed != 0 && cs.nzmax >= nnz_Au
    end
    chol_factor = CHOLMOD.symbolic(chol_sparse; perm=id_perm, postorder=false, userperm_only=true)
    # Initialize numeric LL' factor on identity values (always strictly SPD)
    cholesky!(chol_factor, chol_sparse; check=false)
    f_info = unsafe_load(pointer(chol_factor))
    chol_is_super = (f_info.is_super != 0)

    if chol_is_super
        # Supernodal cholmod_l_super_numeric requires stype == -1 (lower triangle)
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

    chol_B = CHOLMOD.allocate_dense(n, 1, n, Float64)
    chol_X = CHOLMOD.allocate_dense(n, 1, n, Float64)
    GC.@preserve chol_B begin
        pb = Ptr{Float64}(unsafe_load(pointer(chol_B)).x)
        @inbounds for i in 1:n
            unsafe_store!(pb, 0.0, i)
        end
    end
    chol_Xh = Ref(pointer(chol_X))
    chol_Yh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))
    chol_Eh = Ref(Ptr{CHOLMOD.cholmod_dense_struct}(C_NULL))

    cache = SparseNormalCache(
        m, n,
        row_ptr, row_col, row_jnz,
        Au, diag_idx, zeros(Float64, n),
        zeros(Float64, n), zeros(Float64, n),
        perm, perm_from_Au,
        chol_sparse, chol_factor, chol_is_super, [0.0, 0.0],
        chol_B, chol_X, chol_Xh, chol_Yh, chol_Eh,
        nothing, Int[], nothing,
        1, 0, 0, 0,
    )

    finalizer(cache) do c
        if c.chol_Yh[] != C_NULL
            CHOLMOD.free!(c.chol_Yh[])
            c.chol_Yh[] = C_NULL
        end
        if c.chol_Eh[] != C_NULL
            CHOLMOD.free!(c.chol_Eh[])
            c.chol_Eh[] = C_NULL
        end
    end

    # Pre-initialize CHOLMOD solve2 workspace buffers (Y, E) once at cache creation
    common = CHOLMOD.getcommon(Int)
    GC.@preserve cache common begin
        cache.chol_Xh[] = pointer(cache.chol_X)
        ccall((:cholmod_l_solve2, LSS.libcholmod), Cint,
              (Cint, Ptr{CHOLMOD.cholmod_factor}, Ptr{CHOLMOD.cholmod_dense_struct}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ptr{Cvoid},
               Ref{Ptr{CHOLMOD.cholmod_dense_struct}}, Ref{Ptr{CHOLMOD.cholmod_dense_struct}},
               Ref{LSS.cholmod_common_struct}),
              Cint(CHOLMOD.CHOLMOD_A), pointer(cache.chol_factor), pointer(cache.chol_B), C_NULL,
              cache.chol_Xh, C_NULL, cache.chol_Yh, cache.chol_Eh, common)
    end

    return cache
end

"""
Recompute `Au = triu(J'J) + lam * Diagonal(max.(diag(J'J), DIAG_FLOOR))` and
`g = -J'r` in place (allocation-free), then sync `Au.nzval` into `chol_sparse`.
"""
function update_normal_equations!(
    cache::SparseNormalCache,
    J::SparseMatrixCSC{Float64,Int},
    r_vec::AbstractVector{Float64},
    lam::Float64,
)
    m = cache.nrows
    n = cache.ncols
    if size(J, 1) != m || size(J, 2) != n
        throw(DimensionMismatch("J size $(size(J)) does not match cache size ($m, $n)"))
    end
    if length(r_vec) < m
        throw(DimensionMismatch("r length $(length(r_vec)) < cached nrows $m"))
    end
    J_cp = J.colptr
    J_rv = J.rowval
    J_nz = J.nzval
    if length(J_nz) < length(cache.row_jnz)
        throw(DimensionMismatch("J nnz $(length(J_nz)) < cached nnz $(length(cache.row_jnz))"))
    end

    row_ptr = cache.row_ptr
    row_col = cache.row_col
    row_jnz = cache.row_jnz
    Au = cache.Au
    A_cp = Au.colptr
    A_rv = Au.rowval
    A_nz = Au.nzval
    col_acc = cache.col_acc
    g = cache.g
    H_diag = cache.H_diag
    diag_idx = cache.diag_idx

    @inbounds for j in 1:n
        gj = 0.0
        for pj in J_cp[j]:(J_cp[j + 1] - 1)
            r = J_rv[pj]
            vj = J_nz[pj]
            gj += vj * r_vec[r]
            for pr in row_ptr[r]:(row_ptr[r + 1] - 1)
                c = row_col[pr]
                c > j && break
                col_acc[c] += vj * J_nz[row_jnz[pr]]
            end
        end
        g[j] = -gj

        d_pos = diag_idx[j]
        for pa in A_cp[j]:(d_pos - 1)
            i = A_rv[pa]
            A_nz[pa] = col_acc[i]
            col_acc[i] = 0.0
        end
        hjj = col_acc[j]
        col_acc[j] = 0.0
        H_diag[j] = hjj
    end
    @inbounds for j in 1:n
        hjj = H_diag[j]
        A_nz[diag_idx[j]] = hjj + lam * max(hjj, _marquardt_diag_floor_vec(H_diag, j, n))
    end

    _sync_cholmod_values!(cache.chol_sparse, A_nz, cache.perm_from_Au)
    return nothing
end

"""
Solve the Marquardt-damped normal equations using a precomputed `SparseNormalCache`
with zero-allocation in-place CHOLMOD numeric refactorization/solve and cached
UMFPACK LU (`lu!`) fallback.
"""
function solve_sparse_damped!(
    cache::SparseNormalCache,
    J::SparseMatrixCSC{Float64,Int},
    r::AbstractVector{Float64},
    lam::Float64,
    delta::AbstractVector{Float64},
)::LinearStep
    ncols = cache.ncols
    if ncols == 0
        return LinearStep(true, 0.0, 0.0, "empty", 0, "")
    end

    update_normal_equations!(cache, J, r, lam)

    solved = false
    fact_name = "cholmod"
    try
        ok_fac = _cholmod_numeric_refactor!(cache)
        cache.chol_refactors += 1
        if ok_fac && _cholmod_solve_permuted!(delta, cache)
            solved = _all_finite(delta)
        end
    catch
        solved = false
    end

    if !solved
        fact_name = "umfpack"
        try
            if cache.umf_A === nothing
                umf_A, umf_from_Au = _build_full_symmetric_pattern(cache.Au)
                _sync_full_from_upper!(umf_A.nzval, cache.Au.nzval, umf_from_Au)
                F_lu = lu(umf_A; check=false)
                cache.umf_A = umf_A
                cache.umf_from_Au = umf_from_Au
                cache.umf_factor = F_lu
                cache.umf_builds += 1
            else
                _sync_full_from_upper!(cache.umf_A.nzval, cache.Au.nzval, cache.umf_from_Au)
                lu!(cache.umf_factor, cache.umf_A; check=false)
                cache.umf_refactors += 1
            end
            F_lu = cache.umf_factor
            if F_lu !== nothing && issuccess(F_lu)
                ldiv!(delta, F_lu, cache.g)
                solved = _all_finite(delta)
            end
        catch
            solved = false
        end
    end

    if !solved
        fill!(delta, 0.0)
        return LinearStep(false, Inf, Inf, fact_name, 0, "sparse_factorization_failed")
    end

    snorm = norm(delta)
    if !isfinite(snorm)
        fill!(delta, 0.0)
        return LinearStep(false, Inf, Inf, fact_name, 0, "nonfinite_step")
    end
    return LinearStep(true, snorm, 0.0, fact_name, 1, "")
end

"""
Uncached compatibility entry point for solving the Marquardt-damped normal equations
from a one-off `SparseMatrixCSC` Jacobian.
"""
function solve_sparse_damped!(
    J::SparseMatrixCSC{Float64,Int},
    r::AbstractVector{Float64},
    lam::Float64,
    delta::AbstractVector{Float64},
)::LinearStep
    ncols = size(J, 2)
    if ncols == 0
        return LinearStep(true, 0.0, 0.0, "empty", 0, "")
    end
    cache = make_sparse_normal_cache(J)
    return solve_sparse_damped!(cache, J, r, lam, delta)
end

end # module LinearSolvers
