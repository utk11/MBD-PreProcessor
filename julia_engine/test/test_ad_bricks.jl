using Test
using LinearAlgebra
using StaticArrays

include(joinpath(@__DIR__, "..", "src", "SO3.jl"))
using .SO3
include(joinpath(@__DIR__, "..", "src", "Constraints.jl"))
using .Constraints

function finite_diff_jacobian(jt, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis; eps=1e-7)
    J = zeros(6, 12)
    for col in 1:12
        e = SVector{12,Float64}(ntuple(i -> i == col ? eps : 0.0, 12))
        rp = joint_residual_delta(jt, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis, e)
        rm = joint_residual_delta(jt, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis, -e)
        J[:, col] = (rp - rm) / (2 * eps)
    end
    return J
end

@testset "Brick 1 & 2: SO3 + ForwardDiff AD Constraints" begin
    # Test SO3 round-trip
    for w in (SVector(0.0, 0.0, 0.0), SVector(1e-8, -2e-8, 3e-8), SVector(0.4, -0.7, 1.1))
        R = exp_so3(w)
        @test isapprox(R' * R, I, atol=1e-13)
        @test isapprox(det(R), 1.0, atol=1e-13)
        @test isapprox(log_so3(R), w, atol=1e-12)
    end

    # Test ForwardDiff AD Jacobian vs finite differences for all 5 joint types
    # Both at exact identity (satisfied joint!) and at perturbed 3D poses
    p1 = SVector(0.1, -0.2, 0.3)
    R1 = exp_so3(SVector(0.3, -0.4, 0.5))
    m1o = SVector(0.05, 0.02, -0.01)
    m1R = exp_so3(SVector(-0.1, 0.2, 0.05))
    m2o = SVector(-0.03, 0.04, 0.02)
    m2R = exp_so3(SVector(0.15, -0.05, 0.25))
    axis = SVector(0.0, 0.0, 1.0)

    for (label, p2, R2) in [
        ("satisfied/identity-rel", p1 + R1 * m1o - (R1 * m1R * m2R') * m2o, R1 * m1R * m2R'),
        ("perturbed-3d", SVector(-0.15, 0.35, -0.05), exp_so3(SVector(-0.6, 0.2, 0.8))),
    ]
        for jt in (JT_FIXED, JT_REVOLUTE, JT_PRISMATIC, JT_CYLINDRICAL, JT_SPHERICAL)
            res, J1, J2 = evaluate_joint_ad(jt, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis)
            @test all(isfinite, res)
            @test all(isfinite, J1)
            @test all(isfinite, J2)
            J_fd = finite_diff_jacobian(jt, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis)
            J_ad = hcat(Matrix(J1), Matrix(J2))
            @test isapprox(J_ad, J_fd; atol=1e-6, rtol=1e-6)
        end
    end

    # Verify zero heap allocations on evaluate_joint_ad!
    p2 = SVector(-0.15, 0.35, -0.05)
    R2 = exp_so3(SVector(-0.6, 0.2, 0.8))
    evaluate_joint_ad(JT_REVOLUTE, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis) # warm
    allocs = @allocated evaluate_joint_ad(JT_REVOLUTE, p1, R1, p2, R2, m1o, m1R, m2o, m2R, axis)
    @info "evaluate_joint_ad allocations (bytes): $allocs"
    @test allocs == 0
end
