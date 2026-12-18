module Constraints

using LinearAlgebra
using StaticArrays
using ForwardDiff
using ..Quat

export JT_FIXED, JT_REVOLUTE, JT_PRISMATIC, JT_CYLINDRICAL, JT_SPHERICAL, JT_PLANAR, JT_DISTANCE
export joint_row_count, perp_basis
export joint_residual_delta, evaluate_joint_residual, evaluate_joint_ad, quat_block_to_vel

const JT_FIXED       = Int32(0)
const JT_REVOLUTE    = Int32(1)
const JT_PRISMATIC   = Int32(2)
const JT_CYLINDRICAL = Int32(3)
const JT_SPHERICAL   = Int32(4)
const JT_PLANAR      = Int32(5)
const JT_DISTANCE    = Int32(6)

"""Return the exact number of scalar constraint rows for a joint type."""
@inline function joint_row_count(jt::Int32)::Int
    if jt == JT_FIXED
        return 6
    elseif jt == JT_REVOLUTE || jt == JT_PRISMATIC
        return 5
    elseif jt == JT_CYLINDRICAL
        return 4
    elseif jt == JT_SPHERICAL || jt == JT_PLANAR
        return 3
    elseif jt == JT_DISTANCE
        return 1
    else
        return 0
    end
end

"""
Return two unit vectors `(e1, e2)` orthonormal to `axis` with `e1 × e2 = axis/|axis|`.
Pure Float64, stack-allocated, zero heap allocations.
"""
@inline function perp_basis(axis::SVector{3,Float64})::Tuple{SVector{3,Float64},SVector{3,Float64}}
    an = norm(axis)
    a = an > 1e-15 ? axis / an : SVector{3,Float64}(0.0, 0.0, 1.0)
    ax, ay, az = abs(a[1]), abs(a[2]), abs(a[3])
    ref = if ax <= ay && ax <= az
        SVector{3,Float64}(1.0, 0.0, 0.0)
    elseif ay <= az
        SVector{3,Float64}(0.0, 1.0, 0.0)
    else
        SVector{3,Float64}(0.0, 0.0, 1.0)
    end
    e2_raw = cross(a, ref)
    e2 = e2_raw / norm(e2_raw)
    e1 = cross(e2, a)
    return e1, e2
end

"""
Evaluate the joint residual (stored in the first `joint_row_count(jt)` entries of
an `SVector{6,T}`) after applying additive increments
`delta = [dp1(3); dq1(4); dp2(3); dq2(4)]` to body 1 and body 2.
Pure, allocation-free, smooth through 180 deg, and ForwardDiff-compatible.
"""
@inline function joint_residual_delta(
    jt::Int32,
    p1::SVector{3,Float64},
    q1::SVector{4,Float64},
    p2::SVector{3,Float64},
    q2::SVector{4,Float64},
    m1_o::SVector{3,Float64},
    m1_q::SVector{4,Float64},
    m2_o::SVector{3,Float64},
    m2_q::SVector{4,Float64},
    axis::SVector{3,Float64},
    delta::SVector{14,T},
    param::Float64=0.0,
)::SVector{6,T} where {T<:Real}
    dp1 = SVector{3,T}(delta[1], delta[2], delta[3])
    dq1 = SVector{4,T}(delta[4], delta[5], delta[6], delta[7])
    dp2 = SVector{3,T}(delta[8], delta[9], delta[10])
    dq2 = SVector{4,T}(delta[11], delta[12], delta[13], delta[14])

    b1_o = p1 + dp1
    b1_q = q1 + dq1
    b2_o = p2 + dp2
    b2_q = q2 + dq2

    o1 = b1_o + qrotate(b1_q, m1_o)
    o2 = b2_o + qrotate(b2_q, m2_o)
    qm1 = qmul(b1_q, m1_q)
    qm2 = qmul(b2_q, m2_q)
    qrel = qmul(qconj(qm1), qm2)
    vq = qvec(qrel)
    z = zero(T)

    if jt == JT_FIXED
        pos = o1 - o2
        return SVector{6,T}(pos[1], pos[2], pos[3], vq[1], vq[2], vq[3])
    elseif jt == JT_REVOLUTE
        e1, e2 = perp_basis(axis)
        pos = o1 - o2
        return SVector{6,T}(pos[1], pos[2], pos[3], dot(vq, e1), dot(vq, e2), z)
    elseif jt == JT_PRISMATIC
        e1, e2 = perp_basis(axis)
        d = o2 - o1
        w1 = qrotate(qm1, e1)
        w2 = qrotate(qm1, e2)
        return SVector{6,T}(dot(d, w1), dot(d, w2), vq[1], vq[2], vq[3], z)
    elseif jt == JT_CYLINDRICAL
        e1, e2 = perp_basis(axis)
        d = o2 - o1
        w1 = qrotate(qm1, e1)
        w2 = qrotate(qm1, e2)
        return SVector{6,T}(dot(d, w1), dot(d, w2), dot(vq, e1), dot(vq, e2), z, z)
    elseif jt == JT_SPHERICAL
        pos = o1 - o2
        return SVector{6,T}(pos[1], pos[2], pos[3], z, z, z)
    elseif jt == JT_PLANAR
        e1, e2 = perp_basis(axis)
        an = norm(axis)
        a = an > 1e-15 ? axis / an : SVector{3,Float64}(0.0, 0.0, 1.0)
        d = o2 - o1
        wn = qrotate(qm1, a)
        return SVector{6,T}(dot(d, wn), dot(vq, e1), dot(vq, e2), z, z, z)
    elseif jt == JT_DISTANCE
        d = o2 - o1
        L = param > 1e-9 ? param : 1.0
        return SVector{6,T}((dot(d, d) - L * L) / (2.0 * L), z, z, z, z, z)
    else
        return zero(SVector{6,T})
    end
end

"""Evaluate joint residual only (zero increment, no AD)."""
@inline function evaluate_joint_residual(
    jt::Int32,
    p1::SVector{3,Float64},
    q1::SVector{4,Float64},
    p2::SVector{3,Float64},
    q2::SVector{4,Float64},
    m1_o::SVector{3,Float64},
    m1_q::SVector{4,Float64},
    m2_o::SVector{3,Float64},
    m2_q::SVector{4,Float64},
    axis::SVector{3,Float64},
    param::Float64=0.0,
)::SVector{6,Float64}
    return joint_residual_delta(
        jt, p1, q1, p2, q2, m1_o, m1_q, m2_o, m2_q, axis,
        zero(SVector{14,Float64}), param,
    )
end

"""
Evaluate residual and exact (6x7, 6x7) Jacobian blocks w.r.t. body 1 and body 2
coordinates `[p(3), q(4)]` using ForwardDiff forward-mode AD.
Zero heap allocations via StaticArrays.
"""
@inline function evaluate_joint_ad(
    jt::Int32,
    p1::SVector{3,Float64},
    q1::SVector{4,Float64},
    p2::SVector{3,Float64},
    q2::SVector{4,Float64},
    m1_o::SVector{3,Float64},
    m1_q::SVector{4,Float64},
    m2_o::SVector{3,Float64},
    m2_q::SVector{4,Float64},
    axis::SVector{3,Float64},
    param::Float64=0.0,
)::Tuple{SVector{6,Float64},SMatrix{6,7,Float64,42},SMatrix{6,7,Float64,42}}
    z14 = zero(SVector{14,Float64})
    res = joint_residual_delta(jt, p1, q1, p2, q2, m1_o, m1_q, m2_o, m2_q, axis, z14, param)
    J14 = ForwardDiff.jacobian(
        δ -> joint_residual_delta(jt, p1, q1, p2, q2, m1_o, m1_q, m2_o, m2_q, axis, δ, param),
        z14,
    )
    J1 = J14[:, SVector{7,Int}(1, 2, 3, 4, 5, 6, 7)]
    J2 = J14[:, SVector{7,Int}(8, 9, 10, 11, 12, 13, 14)]
    return res, J1, J2
end

"""
Map a 6x7 coordinate Jacobian block `[∂r/∂p, ∂r/∂q]` to the 6x6 velocity
Jacobian block `[∂r/∂p, (∂r/∂q) * H(q)]` for spatial velocity `[v; omega]`.
"""
@inline function quat_block_to_vel(
    J::SMatrix{6,7,Float64,42},
    q::SVector{4,Float64},
)::SMatrix{6,6,Float64,36}
    H = qvel_map(q)
    Jp = J[:, SVector{3,Int}(1, 2, 3)]
    Jq = J[:, SVector{4,Int}(4, 5, 6, 7)]
    return hcat(Jp, Jq * H)
end

end # module Constraints
