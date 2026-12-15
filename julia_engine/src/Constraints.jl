module Constraints

using LinearAlgebra
using StaticArrays
using ForwardDiff
using ..SO3

export JT_FIXED, JT_REVOLUTE, JT_PRISMATIC, JT_CYLINDRICAL, JT_SPHERICAL
export joint_residual_delta, evaluate_joint_residual, evaluate_joint_ad

const JT_FIXED       = Int32(0)
const JT_REVOLUTE    = Int32(1)
const JT_PRISMATIC   = Int32(2)
const JT_CYLINDRICAL = Int32(3)
const JT_SPHERICAL   = Int32(4)

"""
Evaluate the 6-row padded residual for one joint after applying local SE(3)
tangent increments `delta = [dp1(3); dw1(3); dp2(3); dw2(3)]` to body 1 and body 2.
Pure, allocation-free, and ForwardDiff-compatible.
"""
@inline function joint_residual_delta(
    jt::Int32,
    p1::SVector{3,Float64},
    R1_body::SMatrix{3,3,Float64,9},
    p2::SVector{3,Float64},
    R2_body::SMatrix{3,3,Float64,9},
    m1_o::SVector{3,Float64},
    m1_R::SMatrix{3,3,Float64,9},
    m2_o::SVector{3,Float64},
    m2_R::SMatrix{3,3,Float64,9},
    axis::SVector{3,Float64},
    delta::SVector{12,T},
)::SVector{6,T} where {T<:Real}
    dp1 = SVector{3,T}(delta[1], delta[2], delta[3])
    dw1 = SVector{3,T}(delta[4], delta[5], delta[6])
    dp2 = SVector{3,T}(delta[7], delta[8], delta[9])
    dw2 = SVector{3,T}(delta[10], delta[11], delta[12])

    b1_o, b1_R = apply_increment(p1, R1_body, dp1, dw1)
    b2_o, b2_R = apply_increment(p2, R2_body, dp2, dw2)

    o1 = b1_o + b1_R * m1_o
    o2 = b2_o + b2_R * m2_o
    R1 = b1_R * m1_R
    R2 = b2_R * m2_R

    z3 = zero(SVector{3,T})

    if jt == JT_FIXED
        pos = o1 - o2
        ang = log_so3(R2 * transpose(R1))
        return SVector{6,T}(pos[1], pos[2], pos[3], ang[1], ang[2], ang[3])
    elseif jt == JT_REVOLUTE
        pos = o1 - o2
        a1 = R1 * axis
        a2 = R2 * axis
        ang = cross(a1, a2)
        return SVector{6,T}(pos[1], pos[2], pos[3], ang[1], ang[2], ang[3])
    elseif jt == JT_PRISMATIC
        a1 = R1 * axis
        pos = cross(a1, o2 - o1)
        ang = log_so3(R2 * transpose(R1))
        return SVector{6,T}(pos[1], pos[2], pos[3], ang[1], ang[2], ang[3])
    elseif jt == JT_CYLINDRICAL
        a1 = R1 * axis
        a2 = R2 * axis
        pos = cross(a1, o2 - o1)
        ang = cross(a1, a2)
        return SVector{6,T}(pos[1], pos[2], pos[3], ang[1], ang[2], ang[3])
    elseif jt == JT_SPHERICAL
        pos = o1 - o2
        return SVector{6,T}(pos[1], pos[2], pos[3], z3[1], z3[2], z3[3])
    else
        return zero(SVector{6,T})
    end
end

"""Evaluate 6-row residual only (zero increment, no AD)."""
@inline function evaluate_joint_residual(
    jt::Int32,
    p1::SVector{3,Float64},
    R1_body::SMatrix{3,3,Float64,9},
    p2::SVector{3,Float64},
    R2_body::SMatrix{3,3,Float64,9},
    m1_o::SVector{3,Float64},
    m1_R::SMatrix{3,3,Float64,9},
    m2_o::SVector{3,Float64},
    m2_R::SMatrix{3,3,Float64,9},
    axis::SVector{3,Float64},
)::SVector{6,Float64}
    return joint_residual_delta(
        jt, p1, R1_body, p2, R2_body, m1_o, m1_R, m2_o, m2_R, axis,
        zero(SVector{12,Float64}),
    )
end

"""
Evaluate residual and exact (6x6, 6x6) Jacobian blocks w.r.t. body 1 and body 2
using ForwardDiff forward-mode automatic differentiation on SE(3).
Zero heap allocations via StaticArrays.
"""
@inline function evaluate_joint_ad(
    jt::Int32,
    p1::SVector{3,Float64},
    R1_body::SMatrix{3,3,Float64,9},
    p2::SVector{3,Float64},
    R2_body::SMatrix{3,3,Float64,9},
    m1_o::SVector{3,Float64},
    m1_R::SMatrix{3,3,Float64,9},
    m2_o::SVector{3,Float64},
    m2_R::SMatrix{3,3,Float64,9},
    axis::SVector{3,Float64},
)::Tuple{SVector{6,Float64},SMatrix{6,6,Float64,36},SMatrix{6,6,Float64,36}}
    z12 = zero(SVector{12,Float64})
    res = joint_residual_delta(jt, p1, R1_body, p2, R2_body, m1_o, m1_R, m2_o, m2_R, axis, z12)
    J12 = ForwardDiff.jacobian(
        δ -> joint_residual_delta(jt, p1, R1_body, p2, R2_body, m1_o, m1_R, m2_o, m2_R, axis, δ),
        z12,
    )
    J1 = J12[:, SVector{6,Int}(1, 2, 3, 4, 5, 6)]
    J2 = J12[:, SVector{6,Int}(7, 8, 9, 10, 11, 12)]
    return res, J1, J2
end

end # module Constraints
