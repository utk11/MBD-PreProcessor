module LinearSolvers

using LinearAlgebra
using SparseArrays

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

"""
Solve the Marquardt-damped normal equations:
    (J' * J + lam * diag(max(diag(J'*J), 1e-6))) * delta = -J' * r
in place using preallocated dense scratch buffers (H, g, sys, delta).
"""
function solve_dense_damped!(
    J::AbstractMatrix{Float64},
    r::AbstractVector{Float64},
    lam::Float64,
    H::AbstractMatrix{Float64},
    g::AbstractVector{Float64},
    delta::AbstractVector{Float64},
    sys::AbstractMatrix{Float64},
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

    # Copy H -> sys and add Marquardt diagonal damping
    copyto!(sys, H)
    @inbounds for i in 1:ncols
        d = max(H[i, i], DIAG_FLOOR)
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
            solved = all(isfinite, delta)
        end
    end

    # 2. Fallback to LU (also default for tiny systems <= 12 unknowns)
    if !solved
        copyto!(sys, H)
        @inbounds for i in 1:ncols
            sys[i, i] = H[i, i] + lam * max(H[i, i], DIAG_FLOOR)
        end
        copyto!(delta, g)
        fact_name = "lu"
        F = lu!(sys; check=false)
        if issuccess(F)
            ldiv!(F, delta)
            solved = all(isfinite, delta)
        end
    end

    # 3. Last-resort SVD least-squares fallback for rank-deficient / singular systems
    if !solved
        copyto!(sys, H)
        @inbounds for i in 1:ncols
            sys[i, i] = H[i, i] + lam * max(H[i, i], DIAG_FLOOR)
        end
        fact_name = "svd"
        try
            F = svd(sys)
            tol = max(size(sys)...) * eps(Float64) * (isempty(F.S) ? 1.0 : F.S[1])
            sinv = [s > tol ? inv(s) : 0.0 for s in F.S]
            delta .= F.V * (sinv .* (F.U' * g))
            solved = all(isfinite, delta)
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
and the numeric refactorization (`cholesky!` / `lu!`) are recomputed in place.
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
    # Persistent CHOLMOD upper-triangular matrix and symbolic/numeric factor
    chol_sparse::SparseArrays.CHOLMOD.Sparse{Float64,Int}
    chol_factor::SparseArrays.CHOLMOD.Factor{Float64,Int}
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

"""Copy `Au.nzval` into the persistent `CHOLMOD.Sparse` numeric buffer in place."""
@inline function _sync_cholmod_values!(
    S::SparseArrays.CHOLMOD.Sparse{Float64,Int},
    nzval::Vector{Float64},
)
    n = length(nzval)
    n == 0 && return
    GC.@preserve S nzval begin
        cs = unsafe_load(pointer(S))
        unsafe_copyto!(Ptr{Float64}(cs.x), pointer(nzval), n)
    end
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

    # 3. Persistent CHOLMOD upper-triangular matrix & one-time symbolic analysis
    chol_sparse = SparseArrays.CHOLMOD.Sparse{Float64,Int}(Au, 1)
    GC.@preserve chol_sparse begin
        cs = unsafe_load(pointer(chol_sparse))
        @assert cs.stype == 1 && cs.sorted != 0 && cs.packed != 0 && cs.nzmax >= nnz_Au
    end
    chol_factor = SparseArrays.CHOLMOD.symbolic(chol_sparse)

    return SparseNormalCache(
        m, n,
        row_ptr, row_col, row_jnz,
        Au, diag_idx, zeros(Float64, n),
        zeros(Float64, n), zeros(Float64, n),
        chol_sparse, chol_factor,
        nothing, Int[], nothing,
        1, 0, 0, 0,
    )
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
        A_nz[d_pos] = hjj + lam * max(hjj, DIAG_FLOOR)
    end

    _sync_cholmod_values!(cache.chol_sparse, A_nz)
    return nothing
end

"""
Solve the Marquardt-damped normal equations using a precomputed `SparseNormalCache`
with CHOLMOD numeric refactorization (`cholesky!`) and cached UMFPACK LU (`lu!`) fallback.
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
        cholesky!(cache.chol_factor, cache.chol_sparse; check=false)
        cache.chol_refactors += 1
        if issuccess(cache.chol_factor)
            ldiv!(delta, cache.chol_factor, cache.g)
            solved = all(isfinite, delta)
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
                solved = all(isfinite, delta)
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
