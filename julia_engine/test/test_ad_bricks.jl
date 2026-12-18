using Test
using LinearAlgebra
using StaticArrays

if !@isdefined(Quat)
    include(joinpath(@__DIR__, "..", "src", "Quat.jl"))
end
using .Quat
if !@isdefined(Constraints)
    include(joinpath(@__DIR__, "..", "src", "Constraints.jl"))
end
using .Constraints

function finite_diff_jacobian(jt, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis, param::Float64=0.0; eps=1e-7)
    J = zeros(6, 14)
    for col in 1:14
        e = SVector{14,Float64}(ntuple(i -> i == col ? eps : 0.0, 14))
        rp = joint_residual_delta(jt, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis, e, param)
        rm = joint_residual_delta(jt, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis, -e, param)
        J[:, col] = (rp - rm) / (2 * eps)
    end
    return J
end

@testset "Brick 1 & 2: Quat + ForwardDiff AD Constraints" begin
    # Test Quat mat_to_quat <-> quat_to_mat round-trip across all Shepperd branches (including 180 deg)
    for w in (
        SVector(0.0, 0.0, 0.0),
        SVector(1e-8, -2e-8, 3e-8),
        SVector(0.4, -0.7, 1.1),
        SVector(pi, 0.0, 0.0),
        SVector(0.0, pi, 0.0),
        SVector(0.0, 0.0, pi),
        SVector(1.0, 1.0, -1.0) * (pi / sqrt(3.0)),
    )
        q = qfrom_rotvec(w)
        R = quat_to_mat(q)
        @test isapprox(R' * R, I, atol=1e-13)
        @test isapprox(det(R), 1.0, atol=1e-13)
        q2 = mat_to_quat(R)
        @test q2[1] >= 0.0
        @test isapprox(norm(q2), 1.0, atol=1e-14)
        @test isapprox(quat_to_mat(q2), R, atol=1e-12)
        # qrotate matches quat_to_mat * v
        v = SVector(0.3, -1.2, 0.7)
        @test isapprox(qrotate(q, v), R * v, atol=1e-13)
        @test isapprox(qrotate_inv(q, R * v), v, atol=1e-13)
        # Non-unit q: qrotate(s*q, v) == s^2 * qrotate(q, v) == quat_to_mat(s*q) * v
        q_scaled = 1.3 * q
        @test isapprox(qrotate(q_scaled, v), quat_to_mat(q_scaled) * v, atol=1e-13)
    end

    # Test qto_rotvec round-trip (including negated quaternion double cover)
    for w in (SVector(0.0, 0.0, 0.0), SVector(1e-8, -2e-8, 3e-8), SVector(0.4, -0.7, 1.1))
        q = qfrom_rotvec(w)
        @test isapprox(qto_rotvec(q), w, atol=1e-12)
        @test isapprox(qto_rotvec(-q), w, atol=1e-12)
    end

    # Row counts for all 7 joint types
    @test joint_row_count(JT_FIXED) == 6
    @test joint_row_count(JT_REVOLUTE) == 5
    @test joint_row_count(JT_PRISMATIC) == 5
    @test joint_row_count(JT_CYLINDRICAL) == 4
    @test joint_row_count(JT_SPHERICAL) == 3
    @test joint_row_count(JT_PLANAR) == 3
    @test joint_row_count(JT_DISTANCE) == 1

    # Test ForwardDiff AD 6x7 Jacobians vs finite differences for all joint types
    p1 = SVector(0.1, -0.2, 0.3)
    q1 = qfrom_rotvec(SVector(0.3, -0.4, 0.5))
    m1o = SVector(0.05, 0.02, -0.01)
    m1q = qfrom_rotvec(SVector(-0.1, 0.2, 0.05))
    m2o = SVector(-0.03, 0.04, 0.02)
    m2q = qfrom_rotvec(SVector(0.15, -0.05, 0.25))
    axis = SVector(0.0, 0.0, 1.0)

    q2_sat = qmul(qmul(q1, m1q), qconj(m2q))
    p2_sat = p1 + qrotate(q1, m1o) - qrotate(q2_sat, m2o)

    for (label, p2, q2) in [
        ("satisfied/identity-rel", p2_sat, q2_sat),
        ("satisfied/negated-q2", p2_sat, -q2_sat),
        ("perturbed-3d", SVector(-0.15, 0.35, -0.05), qfrom_rotvec(SVector(-0.6, 0.2, 0.8))),
    ]
        for jt in (JT_FIXED, JT_REVOLUTE, JT_PRISMATIC, JT_CYLINDRICAL, JT_SPHERICAL, JT_PLANAR)
            res, J1, J2 = evaluate_joint_ad(jt, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis)
            @test all(isfinite, res)
            @test all(isfinite, J1)
            @test all(isfinite, J2)
            J_fd = finite_diff_jacobian(jt, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis)
            J_ad = hcat(Matrix(J1), Matrix(J2))
            @test isapprox(J_ad, J_fd; atol=1e-6, rtol=1e-6)
            if startswith(label, "satisfied")
                w = joint_row_count(jt)
                @test norm(res[1:w]) < 1e-13
            end
        end
    end

    # PLANAR satisfied with in-plane translation + in-plane rotation about marker Z
    qm1_world = qmul(q1, m1q)
    o1_world = p1 + qrotate(q1, m1o)
    q_spin = qfrom_axis_angle(axis, 0.73)
    q2_planar = qmul(qmul(qm1_world, q_spin), qconj(m2q))
    in_plane_shift = qrotate(qm1_world, SVector(0.25, -0.18, 0.0))
    p2_planar = o1_world + in_plane_shift - qrotate(q2_planar, m2o)
    res_pl, J1_pl, J2_pl = evaluate_joint_ad(JT_PLANAR, p1, q1, p2_planar, q2_planar, m1o, m1q, m2o, m2q, axis)
    @test norm(res_pl[1:3]) < 1e-13
    @test isapprox(hcat(Matrix(J1_pl), Matrix(J2_pl)),
                   finite_diff_jacobian(JT_PLANAR, p1, q1, p2_planar, q2_planar, m1o, m1q, m2o, m2q, axis);
                   atol=1e-6, rtol=1e-6)

    # DISTANCE: satisfied at |o2 - o1| == L with arbitrary orientation, and perturbed
    L_dist = 0.75
    q2_arb = qfrom_rotvec(SVector(-0.6, 0.2, 0.8))
    dir_u = normalize(SVector(0.3, -0.5, 0.8))
    p2_dist_sat = o1_world + L_dist * dir_u - qrotate(q2_arb, m2o)
    for (label, p2d, q2d) in [
        ("satisfied", p2_dist_sat, q2_arb),
        ("perturbed", SVector(-0.15, 0.35, -0.05), q2_arb),
    ]
        res_d, J1_d, J2_d = evaluate_joint_ad(JT_DISTANCE, p1, q1, p2d, q2d, m1o, m1q, m2o, m2q, axis, L_dist)
        @test all(isfinite, res_d) && all(isfinite, J1_d) && all(isfinite, J2_d)
        J_fd_d = finite_diff_jacobian(JT_DISTANCE, p1, q1, p2d, q2d, m1o, m1q, m2o, m2q, axis, L_dist)
        @test isapprox(hcat(Matrix(J1_d), Matrix(J2_d)), J_fd_d; atol=1e-6, rtol=1e-6)
        if label == "satisfied"
            @test abs(res_d[1]) < 1e-13
        end
    end

    # Test (b): REVOLUTE and PLANAR with antiparallel marker Z have nonzero residual
    q_flip_x = qfrom_axis_angle(SVector(1.0, 0.0, 0.0), pi)
    for jt_anti in (JT_REVOLUTE, JT_PLANAR)
        res_anti = evaluate_joint_residual(
            jt_anti,
            zero(SVector{3,Float64}), QUAT_ID,
            zero(SVector{3,Float64}), QUAT_ID,
            zero(SVector{3,Float64}), QUAT_ID,
            zero(SVector{3,Float64}), q_flip_x,
            SVector(0.0, 0.0, 1.0),
        )
        @test norm(res_anti[1:joint_row_count(jt_anti)]) > 0.9
    end

    # Verify zero heap allocations on evaluate_joint_ad for REVOLUTE, PLANAR, and DISTANCE!
    p2 = SVector(-0.15, 0.35, -0.05)
    q2 = qfrom_rotvec(SVector(-0.6, 0.2, 0.8))
    for (jt_a, param_a) in ((JT_REVOLUTE, 0.0), (JT_PLANAR, 0.0), (JT_DISTANCE, L_dist))
        evaluate_joint_ad(jt_a, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis, param_a) # warm
        allocs = @allocated evaluate_joint_ad(jt_a, p1, q1, p2, q2, m1o, m1q, m2o, m2q, axis, param_a)
        @info "evaluate_joint_ad(jt=$jt_a) allocations (bytes): $allocs"
        @test allocs == 0
    end
end
