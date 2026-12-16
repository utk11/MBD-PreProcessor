module Quat

using LinearAlgebra
using StaticArrays
using ForwardDiff

export QUAT_ID, skew
export qmul, qconj, qvec, qnormalize, qrotate, qrotate_inv
export qfrom_axis_angle, qfrom_rotvec, qto_rotvec, qvel_map
export mat_to_quat, quat_to_mat

const QUAT_ID = SVector{4,Float64}(1.0, 0.0, 0.0, 0.0)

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

"""Hamilton product of two scalar-first quaternions q = (w, x, y, z)."""
@inline function qmul(a::SVector{4,T1}, b::SVector{4,T2}) where {T1<:Real,T2<:Real}
    aw, ax, ay, az = a[1], a[2], a[3], a[4]
    bw, bx, by, bz = b[1], b[2], b[3], b[4]
    T = promote_type(T1, T2)
    return SVector{4,T}(
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )
end

"""Quaternion conjugate (w, -x, -y, -z)."""
@inline function qconj(q::SVector{4,T}) where {T<:Real}
    return SVector{4,T}(q[1], -q[2], -q[3], -q[4])
end

"""Vector (imaginary) part (x, y, z) of quaternion (w, x, y, z)."""
@inline function qvec(q::SVector{4,T}) where {T<:Real}
    return SVector{3,T}(q[2], q[3], q[4])
end

"""Normalize a quaternion to unit length (returns identity if norm is zero)."""
@inline function qnormalize(q::SVector{4,T}) where {T<:Real}
    n2 = dot(q, q)
    if _primal(n2) < 1e-30
        return SVector{4,T}(one(T), zero(T), zero(T), zero(T))
    end
    return q / sqrt(n2)
end

"""
Rotate a 3-vector `v` by quaternion `q = (w, u)` using
    A(q) * v = (w^2 - u·u) v + 2 (u·v) u + 2 w (u × v).
Smooth, polynomial (no division), ForwardDiff-compatible, and valid for non-unit
`q` during Newton/LM iterations; equals exact SO(3) rotation when |q| = 1.
"""
@inline function qrotate(q::SVector{4,T1}, v::SVector{3,T2}) where {T1<:Real,T2<:Real}
    w = q[1]
    u = SVector{3,T1}(q[2], q[3], q[4])
    two = one(T1) + one(T1)
    return (w * w - dot(u, u)) * v + (two * dot(u, v)) * u + (two * w) * cross(u, v)
end

"""Rotate a 3-vector `v` by the conjugate of `q` (transpose of A(q))."""
@inline function qrotate_inv(q::SVector{4,T1}, v::SVector{3,T2}) where {T1<:Real,T2<:Real}
    return qrotate(qconj(q), v)
end

"""Build a unit quaternion from a unit axis and angle (radians)."""
@inline function qfrom_axis_angle(axis::SVector{3,T1}, angle::T2) where {T1<:Real,T2<:Real}
    T = promote_type(T1, T2)
    half = T(0.5) * T(angle)
    s = sin(half)
    c = cos(half)
    an = norm(axis)
    u = _primal(an) > 1e-15 ? axis / an : SVector{3,T1}(zero(T1), zero(T1), one(T1))
    return SVector{4,T}(c, s * u[1], s * u[2], s * u[3])
end

"""Build a unit quaternion from a rotation vector w = theta * axis."""
@inline function qfrom_rotvec(w::SVector{3,T}) where {T<:Real}
    th2 = dot(w, w)
    if _primal(th2) < 1e-12
        half = T(0.5)
        c = one(T) - th2 / T(8) + (th2 * th2) / T(384)
        s = half - th2 / T(48) + (th2 * th2) / T(3840)
        return SVector{4,T}(c, s * w[1], s * w[2], s * w[3])
    end
    th = sqrt(th2)
    half = T(0.5) * th
    s = sin(half) / th
    return SVector{4,T}(cos(half), s * w[1], s * w[2], s * w[3])
end

"""
Convert a unit quaternion `q = (w, v)` to its principal rotation vector
`phi = 2 * atan(|v|, w) * (v / |v|)` with shortest-arc canonical sign (`w >= 0`).
Used for bushing rotational deflection.
"""
@inline function qto_rotvec(q::SVector{4,T}) where {T<:Real}
    w = q[1]
    v = SVector{3,T}(q[2], q[3], q[4])
    if _primal(w) < 0.0
        w = -w
        v = -v
    end
    vn2 = dot(v, v)
    if _primal(vn2) < 1e-24
        # Smooth limit as |v| -> 0: 2 * atan(|v|, w) / |v| -> 2 / w
        return (T(2) / max(w, T(1e-15))) * v
    end
    vn = sqrt(vn2)
    return (T(2) * atan(vn, w) / vn) * v
end

"""
Spatial angular-velocity kinematic map H(q) (4x3) satisfying
    q_dot = 1/2 * (0, omega) ⊗ q = H(q) * omega
for world-frame angular velocity `omega`.
"""
@inline function qvel_map(q::SVector{4,T})::SMatrix{4,3,T,12} where {T<:Real}
    h = T(0.5)
    w, x, y, z = q[1], q[2], q[3], q[4]
    return @SMatrix [
        -h * x  -h * y  -h * z;
         h * w   h * z  -h * y;
        -h * z   h * w   h * x;
         h * y  -h * x   h * w
    ]
end

"""
Convert a 3x3 rotation matrix to a sign-canonical unit quaternion (w >= 0)
using Shepperd's method. Used at the Python/JSON boundary.
"""
@inline function mat_to_quat(R::SMatrix{3,3,Float64,9})::SVector{4,Float64}
    r11, r22, r33 = R[1, 1], R[2, 2], R[3, 3]
    tr = r11 + r22 + r33
    if tr >= r11 && tr >= r22 && tr >= r33
        s = 2.0 * sqrt(max(1.0 + tr, 0.0))
        w = 0.25 * s
        x = (R[3, 2] - R[2, 3]) / s
        y = (R[1, 3] - R[3, 1]) / s
        z = (R[2, 1] - R[1, 2]) / s
    elseif r11 >= r22 && r11 >= r33
        s = 2.0 * sqrt(max(1.0 + r11 - r22 - r33, 0.0))
        w = (R[3, 2] - R[2, 3]) / s
        x = 0.25 * s
        y = (R[1, 2] + R[2, 1]) / s
        z = (R[1, 3] + R[3, 1]) / s
    elseif r22 >= r33
        s = 2.0 * sqrt(max(1.0 + r22 - r11 - r33, 0.0))
        w = (R[1, 3] - R[3, 1]) / s
        x = (R[1, 2] + R[2, 1]) / s
        y = 0.25 * s
        z = (R[2, 3] + R[3, 2]) / s
    else
        s = 2.0 * sqrt(max(1.0 + r33 - r11 - r22, 0.0))
        w = (R[2, 1] - R[1, 2]) / s
        x = (R[1, 3] + R[3, 1]) / s
        y = (R[2, 3] + R[3, 2]) / s
        z = 0.25 * s
    end
    q = qnormalize(SVector{4,Float64}(w, x, y, z))
    if q[1] < 0.0
        return -q
    end
    return q
end

"""
Convert a quaternion `q = (w, x, y, z)` to its 3x3 rotation matrix
    A(q) = (w^2 - u·u) I + 2 u u^T + 2 w [u]_x.
Used at the Python/JSON boundary and for inertia tensor similarity transforms.
"""
@inline function quat_to_mat(q::SVector{4,T})::SMatrix{3,3,T,9} where {T<:Real}
    w, x, y, z = q[1], q[2], q[3], q[4]
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    two = one(T) + one(T)
    xy = two * x * y
    xz = two * x * z
    yz = two * y * z
    wx = two * w * x
    wy = two * w * y
    wz = two * w * z
    return @SMatrix [
        ww + xx - yy - zz   xy - wz             xz + wy;
        xy + wz             ww - xx + yy - zz   yz - wx;
        xz - wy             yz + wx             ww - xx - yy + zz
    ]
end

end # module Quat
