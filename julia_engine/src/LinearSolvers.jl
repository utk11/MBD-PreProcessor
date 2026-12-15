module LinearSolvers

using LinearAlgebra
using SparseArrays

export LinearStep, solve_dense_damped!, solve_sparse_damped!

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
Solve the Marquardt-damped normal equations using SparseMatrixCSC + SuiteSparse
Cholesky (CHOLMOD) with LU (UMFPACK) fallback.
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

    Jt = sparse(transpose(J))
    H = Jt * J
    g = -(Jt * r)

    # Add Marquardt diagonal damping: A = H + lam * Diagonal(max.(diag(H), DIAG_FLOOR))
    d = Vector{Float64}(undef, ncols)
    @inbounds for i in 1:ncols
        hii = H[i, i]
        d[i] = lam * max(hii, DIAG_FLOOR)
    end
    A = H + spdiagm(0 => d)

    solved = false
    fact_name = "cholmod"
    try
        F = cholesky(Symmetric(A))
        delta .= F \ g
        solved = all(isfinite, delta)
    catch
        solved = false
    end

    if !solved
        fact_name = "umfpack"
        try
            F = lu(A)
            delta .= F \ g
            solved = all(isfinite, delta)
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

end # module LinearSolvers
