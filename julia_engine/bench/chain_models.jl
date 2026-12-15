"""
Shared model builders for Julia kinematics engine benchmarks and allocation profiling.
Assumes SO3, Constraints, LinearSolvers, and Engine are already loaded in the caller's scope.
"""

"""
Build a chain of `K` coupled planar four-bar parallelogram loops along +X.
- Each loop `c` (1..K) has 3 movable links:
    L_c (vertical crank at x = c-1, y in [0,1])
    T_c (horizontal coupler at x in [c-1,c], y = 1)
    R_c (vertical rocker at x = c, y in [0,1])
- Loop `c` has 4 revolute joints (axis +Z):
    ground <-> L_c at (c-1, 0, 0)
    L_c    <-> T_c at (c-1, 1, 0)
    T_c    <-> R_c at (c,   1, 0)
    R_c    <-> ground at (c, 0, 0)
- Adjacent loops `c-1` and `c` are coupled by a revolute joint:
    R_{c-1} <-> L_c at (c-1, 0.5, 0)
- Total movable bodies: 3K (ncols = 18K), total joints: 5K - 1 (nrows = 30K - 6).
- All 3K bodies form a single 1-DOF connected component.
"""
function make_fourbar_chain_model(K::Int)::PreparedModelJL
    I3 = SMatrix{3,3,Float64}(I)
    axZ = SVector(0.0, 0.0, 1.0)

    n_bodies = 3 * K
    n_slots = n_bodies + 1  # slot 1 = ground
    body_ids = collect(1:n_bodies)
    slot_of = Dict{Int,Int}(b => b + 1 for b in body_ids)
    movable_slots = [b + 1 for b in body_ids]

    n_joints = 5 * K - 1
    slot1 = Vector{Int}(undef, n_joints)
    slot2 = Vector{Int}(undef, n_joints)
    jtype = fill(JT_REVOLUTE, n_joints)
    nrows = fill(6, n_joints)
    m1_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m2_o = Vector{SVector{3,Float64}}(undef, n_joints)
    m1_R = fill(I3, n_joints)
    m2_R = fill(I3, n_joints)
    axes = fill(axZ, n_joints)
    jnames = Vector{String}(undef, n_joints)
    scatter = Matrix{Int}(undef, n_joints, 2)

    @inline body_col(slot::Int) = slot == 1 ? -1 : 6 * (slot - 2)

    j = 0
    for c in 1:K
        x0 = Float64(c - 1)
        x1 = Float64(c)
        sL = 3 * (c - 1) + 2
        sT = 3 * (c - 1) + 3
        sR = 3 * (c - 1) + 4

        # 1. ground <-> L_c at (x0, 0, 0)
        j += 1
        slot1[j] = 1; slot2[j] = sL
        m1_o[j] = SVector(x0, 0.0, 0.0)
        m2_o[j] = SVector(0.0, -0.5, 0.0)
        jnames[j] = "L$(c)_gnd"
        scatter[j, 1] = body_col(1); scatter[j, 2] = body_col(sL)

        # 2. L_c <-> T_c at (x0, 1, 0)
        j += 1
        slot1[j] = sL; slot2[j] = sT
        m1_o[j] = SVector(0.0, 0.5, 0.0)
        m2_o[j] = SVector(-0.5, 0.0, 0.0)
        jnames[j] = "L$(c)_T$(c)"
        scatter[j, 1] = body_col(sL); scatter[j, 2] = body_col(sT)

        # 3. T_c <-> R_c at (x1, 1, 0)
        j += 1
        slot1[j] = sT; slot2[j] = sR
        m1_o[j] = SVector(0.5, 0.0, 0.0)
        m2_o[j] = SVector(0.0, 0.5, 0.0)
        jnames[j] = "T$(c)_R$(c)"
        scatter[j, 1] = body_col(sT); scatter[j, 2] = body_col(sR)

        # 4. R_c <-> ground at (x1, 0, 0)
        j += 1
        slot1[j] = sR; slot2[j] = 1
        m1_o[j] = SVector(0.0, -0.5, 0.0)
        m2_o[j] = SVector(x1, 0.0, 0.0)
        jnames[j] = "R$(c)_gnd"
        scatter[j, 1] = body_col(sR); scatter[j, 2] = body_col(1)

        # 5. Couple R_{c-1} <-> L_c at (x0, 0.5, 0)
        if c > 1
            sR_prev = 3 * (c - 2) + 4
            j += 1
            slot1[j] = sR_prev; slot2[j] = sL
            m1_o[j] = SVector(0.0, 0.0, 0.0)
            m2_o[j] = SVector(0.0, 0.0, 0.0)
            jnames[j] = "couple_$(c-1)_$(c)"
            scatter[j, 1] = body_col(sR_prev); scatter[j, 2] = body_col(sL)
        end
    end

    row_offset = [6 * (i - 1) for i in 1:n_joints]
    row_counts = fill(6, n_joints)
    plan = ComponentPlanJL(
        collect(1:n_joints), jnames,
        body_ids, movable_slots,
        row_offset, row_counts,
        scatter, 6 * n_joints, 6 * n_bodies,
    )
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of,
        slot1, slot2, jtype, nrows,
        m1_o, m2_o, m1_R, m2_R, axes,
        [plan], plan,
    )
end

"""Set exact feasible chain pose at angle `theta`."""
function set_chain_pose!(ws::WorkspaceJL, K::Int, theta::Float64=0.0)
    I3 = SMatrix{3,3,Float64}(I)
    Rth = exp_so3(SVector(0.0, 0.0, theta))
    s = sin(theta)
    c_th = cos(theta)

    ws.origin[1] = SVector(0.0, 0.0, 0.0)
    ws.rotation[1] = I3
    for c in 1:K
        x0 = Float64(c - 1)
        x1 = Float64(c)
        sL = 3 * (c - 1) + 2
        sT = 3 * (c - 1) + 3
        sR = 3 * (c - 1) + 4

        ws.origin[sL] = SVector(x0 - 0.5 * s, 0.5 * c_th, 0.0)
        ws.rotation[sL] = Rth

        ws.origin[sT] = SVector(x0 + 0.5 - s, c_th, 0.0)
        ws.rotation[sT] = I3

        ws.origin[sR] = SVector(x1 - 0.5 * s, 0.5 * c_th, 0.0)
        ws.rotation[sR] = Rth
    end
end

"""Set deterministic perturbed initial pose around theta = 0."""
function set_perturbed_pose!(ws::WorkspaceJL, K::Int)
    set_chain_pose!(ws, K, 0.0)
    for b in 1:(3 * K)
        slot = b + 1
        dx = 0.03 * sin(1.7 * b)
        dy = 0.03 * cos(2.3 * b)
        dz = 0.01 * sin(3.1 * b)
        wx = 0.02 * cos(1.3 * b)
        wy = 0.02 * sin(2.9 * b)
        wz = 0.08 * sin(0.9 * b)
        ws.origin[slot] = ws.origin[slot] + SVector(dx, dy, dz)
        ws.rotation[slot] = ws.rotation[slot] * exp_so3(SVector(wx, wy, wz))
    end
end
