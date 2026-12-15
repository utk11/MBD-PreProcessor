module SO3

using LinearAlgebra
using StaticArrays
using ForwardDiff

export skew, exp_so3, log_so3, apply_increment, project_to_so3

@inline _primal(x::Real) = ForwardDiff.value(x)

"""Return the 3x3 skew-symmetric matrix [v]_x."""
@inline function skew(v::SVector{3,T}) where {T<:Real}
    z = zero(T)
    return @SMatrix [
        z     -v[3]  v[2];
        v[3]   z    -v[1];
       -v[2]   v[1]  z
    ]
end

"""AD-safe Rodrigues exponential map exp([w]_x) -> SMatrix{3,3}."""
@inline function exp_so3(w::SVector{3,T}) where {T<:Real}
    th2 = dot(w, w)
    W = skew(w)
    W2 = W * W
    if _primal(th2) < 1e-12
        # Smooth Taylor series avoids sqrt(0) derivative NaNs in ForwardDiff
        A = one(T) - th2 / T(6) + (th2 * th2) / T(120)
        B = T(0.5) - th2 / T(24) + (th2 * th2) / T(720)
    else
        th = sqrt(th2)
        A = sin(th) / th
        B = (one(T) - cos(th)) / th2
    end
    I3 = SMatrix{3,3,T}(I)
    return I3 + A * W + B * W2
end

"""AD-safe logarithm map log(R) -> SVector{3} in so(3)."""
@inline function log_so3(R::SMatrix{3,3,T,9}) where {T<:Real}
    vee = SVector{3,T}(
        R[3, 2] - R[2, 3],
        R[1, 3] - R[3, 1],
        R[2, 1] - R[1, 2],
    )
    c = (R[1, 1] + R[2, 2] + R[3, 3] - one(T)) * T(0.5)
    c_val = _primal(c)
    if c_val > 1.0 - 1e-6
        # Smooth Taylor series near identity: theta / (2*sin(theta)) = 1/2 + sin^2(theta)/12 + ...
        # Avoids acos(1.0) infinite derivative in ForwardDiff!
        s2 = T(0.25) * dot(vee, vee)
        factor = T(0.5) + s2 / T(12)
        return factor * vee
    elseif c_val < -1.0 + 1e-6
        # Near pi: extract rotation axis from 0.5*(R + I)
        I3 = SMatrix{3,3,T}(I)
        A = T(0.5) * (R + I3)
        a1 = sqrt(max(A[1, 1], zero(T)))
        a2 = sqrt(max(A[2, 2], zero(T)))
        a3 = sqrt(max(A[3, 3], zero(T)))
        if _primal(A[1, 2]) < 0.0
            a2 = -a2
        end
        if _primal(A[1, 3]) < 0.0
            a3 = -a3
        end
        axis = SVector{3,T}(a1, a2, a3)
        n = norm(axis)
        if _primal(n) < 1e-12
            return SVector{3,T}(T(pi), zero(T), zero(T))
        end
        return T(pi) * axis / n
    else
        theta = acos(c)
        factor = theta / (T(2) * sin(theta))
        return factor * vee
    end
end

"""Apply left/world-frame SE(3) increment: p' = p + dp, R' = exp([dw]_x) * R."""
@inline function apply_increment(
    p::SVector{3,T1},
    R::SMatrix{3,3,T1,9},
    dp::SVector{3,T2},
    dw::SVector{3,T2},
) where {T1<:Real,T2<:Real}
    return p + dp, exp_so3(dw) * R
end

"""Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3) via SVD."""
@inline function project_to_so3(R::SMatrix{3,3,Float64,9})::SMatrix{3,3,Float64,9}
    F = svd(R)
    Q = F.U * F.Vt
    if det(Q) < 0.0
        D = @SMatrix [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 -1.0]
        Q = F.U * D * F.Vt
    end
    return SMatrix{3,3,Float64,9}(Q)
end

end # module SO3
