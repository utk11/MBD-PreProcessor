"""Persistent Julia kinematics worker process.

Communicates via newline-delimited JSON on stdin / original stdout while
redirecting normal Julia stdout logs to stderr so the protocol stream stays
strictly clean. Compiles all ForwardDiff AD + dense/sparse LM kernels once at
startup (independent of body/joint count).
"""

const PROTO_OUT = stdout
redirect_stdout(stderr)

using LinearAlgebra
using SparseArrays
using StaticArrays
using JSON

include(joinpath(@__DIR__, "Quat.jl"))
using .Quat
include(joinpath(@__DIR__, "Constraints.jl"))
using .Constraints
include(joinpath(@__DIR__, "LinearSolvers.jl"))
using .LinearSolvers
include(joinpath(@__DIR__, "Engine.jl"))
using .Engine
include(joinpath(@__DIR__, "Dynamics.jl"))
using .Dynamics
const ForceElements = Dynamics

# Keep BLAS single-threaded for predictable low-latency interactive solves
BLAS.set_num_threads(1)

@inline function _to_sv3(v)::SVector{3,Float64}
    return SVector{3,Float64}(Float64(v[1]), Float64(v[2]), Float64(v[3]))
end

@inline function _to_sm3(m)::SMatrix{3,3,Float64,9}
    # Input JSON matrix is row-major [[r11,r12,r13],[r21,r22,r23],[r31,r32,r33]]
    r1, r2, r3 = m[1], m[2], m[3]
    return @SMatrix [
        Float64(r1[1]) Float64(r1[2]) Float64(r1[3]);
        Float64(r2[1]) Float64(r2[2]) Float64(r2[3]);
        Float64(r3[1]) Float64(r3[2]) Float64(r3[3])
    ]
end

@inline function _sm3_to_rows(R::SMatrix{3,3,Float64,9})
    return [
        [R[1, 1], R[1, 2], R[1, 3]],
        [R[2, 1], R[2, 2], R[2, 3]],
        [R[3, 1], R[3, 2], R[3, 3]],
    ]
end

@inline function _safe_float(x::Float64)
    return isfinite(x) ? x : nothing
end

function _parse_plan(d)::ComponentPlanJL
    j_idx = [Int(x) + 1 for x in d["joint_indices"]]  # Python 0-based -> Julia 1-based
    j_names = [String(x) for x in d["joint_names"]]
    mov_ids = [Int(x) for x in d["movable_body_ids"]]
    mov_slots = [Int(x) + 1 for x in d["movable_slots"]]  # slot 0 (ground) -> 1
    row_off = [Int(x) for x in d["row_offset"]]
    row_cnt = [Int(x) for x in d["row_counts"]]
    sc_raw = d["scatter_col"]
    n_loc = length(j_idx)
    scatter = Matrix{Int}(undef, n_loc, 2)
    for i in 1:n_loc
        scatter[i, 1] = Int(sc_raw[i][1])
        scatter[i, 2] = Int(sc_raw[i][2])
    end
    return ComponentPlanJL(
        j_idx, j_names, mov_ids, mov_slots, row_off, row_cnt, scatter,
        Int(d["n_residual_rows"]), Int(d["ncols"]),
    )
end

function _parse_model(d)::PreparedModelJL
    n_slots = Int(d["n_slots"])
    n_joints = Int(d["n_joints"])
    body_ids = [Int(x) for x in d["body_ids"]]
    slot_of = Dict{Int,Int}()
    for (k, v) in d["slot_of"]
        slot_of[parse(Int, String(k))] = Int(v) + 1
    end
    slot1 = [Int(x) + 1 for x in d["slot1"]]
    slot2 = [Int(x) + 1 for x in d["slot2"]]
    jtype = [Int32(x) for x in d["joint_type"]]
    nrows = [Int(x) for x in d["n_rows"]]
    m1_o = [_to_sv3(v) for v in d["marker1_origin"]]
    m2_o = [_to_sv3(v) for v in d["marker2_origin"]]
    m1_q = [mat_to_quat(_to_sm3(m)) for m in d["marker1_R"]]
    m2_q = [mat_to_quat(_to_sm3(m)) for m in d["marker2_R"]]
    axes = [_to_sv3(v) for v in d["axis_local"]]
    param = haskey(d, "joint_param") ? [Float64(x) for x in d["joint_param"]] : zeros(Float64, n_joints)
    comps = [_parse_plan(c) for c in d["components"]]
    aplan = _parse_plan(d["analysis_plan"])
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of, slot1, slot2, jtype, nrows,
        m1_o, m2_o, m1_q, m2_q, axes, comps, aplan, param,
    )
end

function _load_poses!(model::PreparedModelJL, ws::WorkspaceJL, req)
    gp = req["ground_pose"]
    ws.origin[1] = _to_sv3(gp[1])
    ws.quat[1] = mat_to_quat(_to_sm3(gp[2]))
    z3 = zero(SVector{3,Float64})
    poses_dict = req["poses"]
    for bid in model.body_ids
        slot = model.slot_of[bid]
        key = string(bid)
        if haskey(poses_dict, key)
            pair = poses_dict[key]
            ws.origin[slot] = _to_sv3(pair[1])
            ws.quat[slot] = mat_to_quat(_to_sm3(pair[2]))
        else
            ws.origin[slot] = z3
            ws.quat[slot] = QUAT_ID
        end
    end
    copyto!(ws.trial_origin, ws.origin)
    copyto!(ws.trial_quat, ws.quat)
end

function _serialize_result(res::SolveResultJL)
    poses_out = Dict{String,Any}()
    for (bid, (p, q)) in res.poses
        poses_out[string(bid)] = [[p[1], p[2], p[3]], _sm3_to_rows(quat_to_mat(q))]
    end
    per_joint_out = Dict{String,Any}()
    for (k, v) in res.per_joint_residual
        per_joint_out[k] = _safe_float(v)
    end
    tr = res.trace
    trace_out = Dict{String,Any}(
        "enabled" => tr.enabled,
        "phases_s" => tr.phases_s,
        "iterations" => tr.iterations,
        "accepted_steps" => tr.accepted_steps,
        "rejected_steps" => tr.rejected_steps,
        "linear_solves" => tr.linear_solves,
        "linear_iterations" => tr.linear_iterations,
        "linear_failures" => tr.linear_failures,
        "linear_solver" => tr.linear_solver,
        "last_step_norm" => _safe_float(tr.last_step_norm),
        "pin_error" => tr.pin_error === nothing ? nothing : _safe_float(tr.pin_error),
        "joint_feasible" => tr.joint_feasible,
        "numerical_failure" => tr.numerical_failure,
        "failure_reason" => tr.failure_reason,
        "backend" => "julia_ad",
    )
    return Dict{String,Any}(
        "converged" => res.converged,
        "finite" => res.finite,
        "joint_feasible" => res.joint_feasible,
        "iterations" => res.iterations,
        "final_residual_norm" => _safe_float(res.final_residual_norm),
        "max_residual" => _safe_float(res.max_residual),
        "per_joint_residual" => per_joint_out,
        "moved_bodies" => res.moved_bodies,
        "redundant_joints" => res.redundant_joints,
        "dof" => res.dof,
        "target_error" => res.target_error === nothing ? nothing : _safe_float(res.target_error),
        "message" => res.message,
        "wall_s" => res.wall_s,
        "trace" => trace_out,
        "poses" => poses_out,
    )
end

mutable struct DynServerSession
    dyn::DynamicsWorkspaceJL
    origin::Vector{SVector{3,Float64}}
    quat::Vector{SVector{4,Float64}}
    linear_solver::String
    element_names::Vector{String}
end

# Live server session tables exposed in Main so the Julia console can inspect/modify them
const sessions = Dict{String,Tuple{PreparedModelJL,WorkspaceJL}}()
const dyn_sessions = Dict{String,DynServerSession}()

function _serialize_element_outputs(
    outputs::Vector{ForceElementOutputJL},
    names::Vector{String},
)
    out = Vector{Dict{String,Any}}(undef, length(outputs))
    for i in eachindex(outputs)
        eo = outputs[i]
        nm = i <= length(names) ? names[i] : "element_$i"
        if eo.etype == FE_TSDA
            out[i] = Dict{String,Any}(
                "name" => nm,
                "type" => "tsda",
                "deflection" => _safe_float(eo.deflection_scalar),
                "force_magnitude" => _safe_float(eo.force_magnitude),
                "torque_magnitude" => 0.0,
                "energy" => _safe_float(eo.energy),
            )
        elseif eo.etype == FE_RSDA
            out[i] = Dict{String,Any}(
                "name" => nm,
                "type" => "rsda",
                "deflection" => _safe_float(eo.deflection_scalar),
                "force_magnitude" => 0.0,
                "torque_magnitude" => _safe_float(eo.torque_magnitude),
                "energy" => _safe_float(eo.energy),
            )
        else
            dt = eo.deflection_trans
            dr = eo.deflection_rot
            out[i] = Dict{String,Any}(
                "name" => nm,
                "type" => "bushing",
                "deflection_trans" => [_safe_float(dt[1]), _safe_float(dt[2]), _safe_float(dt[3])],
                "deflection_rot" => [_safe_float(dr[1]), _safe_float(dr[2]), _safe_float(dr[3])],
                "force_magnitude" => _safe_float(eo.force_magnitude),
                "torque_magnitude" => _safe_float(eo.torque_magnitude),
                "energy" => _safe_float(eo.energy),
            )
        end
    end
    return out
end

function _serialize_element_unwrap(
    dyn::DynamicsWorkspaceJL,
    names::Vector{String},
)
    n_el = length(dyn.params.force_elements)
    out = Vector{Dict{String,Any}}(undef, n_el)
    for i in 1:n_el
        nm = i <= length(names) ? names[i] : "element_$i"
        out[i] = Dict{String,Any}(
            "name" => nm,
            "turns" => dyn.state.rsda_turns[i],
            "prev_angle" => _safe_float(dyn.state.rsda_prev_angle[i]),
        )
    end
    return out
end

function _serialize_dyn_poses_vels(
    origin::Vector{SVector{3,Float64}},
    quat::Vector{SVector{4,Float64}},
    dyn::DynamicsWorkspaceJL,
)
    poses_out = Dict{String,Any}()
    vels_out = Dict{String,Any}()
    slots = dyn.all_movable_slots
    bids = dyn.all_movable_body_ids
    for i in eachindex(slots)
        s = slots[i]
        bid = string(bids[i])
        p = origin[s]
        q = quat[s]
        v = dyn.state.v[s]
        w = dyn.state.omega[s]
        poses_out[bid] = [[p[1], p[2], p[3]], _sm3_to_rows(quat_to_mat(q))]
        vels_out[bid] = [[v[1], v[2], v[3]], [w[1], w[2], w[3]]]
    end
    return poses_out, vels_out
end

function _serialize_dyn_result(res::DynamicsResultJL, element_names::Vector{String}=String[])
    poses_out = Dict{String,Any}()
    for (bid, (p, q)) in res.poses
        poses_out[string(bid)] = [[p[1], p[2], p[3]], _sm3_to_rows(quat_to_mat(q))]
    end
    vels_out = Dict{String,Any}()
    for (bid, (v, w)) in res.velocities
        vels_out[string(bid)] = [[v[1], v[2], v[3]], [w[1], w[2], w[3]]]
    end
    return Dict{String,Any}(
        "finite" => res.finite,
        "failed" => res.failed,
        "failure_reason" => res.failure_reason,
        "t" => _safe_float(res.t),
        "steps" => res.steps,
        "kinetic_energy" => _safe_float(res.kinetic_energy),
        "potential_energy" => _safe_float(res.potential_energy),
        "element_energy" => _safe_float(res.element_energy),
        "dissipated_energy" => _safe_float(res.dissipated_energy),
        "external_work" => _safe_float(res.external_work),
        "max_pos_drift_before" => _safe_float(res.max_pos_drift_before),
        "max_pos_drift_after" => _safe_float(res.max_pos_drift_after),
        "max_vel_drift_before" => _safe_float(res.max_vel_drift_before),
        "max_vel_drift_after" => _safe_float(res.max_vel_drift_after),
        "stab_iters" => res.stab_iters,
        "linear_solves" => res.linear_solves,
        "linear_failures" => res.linear_failures,
        "linear_solver" => res.linear_solver,
        "wall_s" => res.wall_s,
        "phases_s" => copy(res.phases_s),
        "poses" => poses_out,
        "velocities" => vels_out,
        "element_outputs" => _serialize_element_outputs(res.element_outputs, element_names),
    )
end

function _resolve_fe_slot(model::PreparedModelJL, fe, bid_key::String, slot_key::String)::Int
    if haskey(fe, bid_key) && fe[bid_key] !== nothing
        bid = Int(fe[bid_key])
        if bid == -1
            return 1
        end
        haskey(model.slot_of, bid) || throw(ArgumentError("Force element references unknown body id $bid."))
        return model.slot_of[bid]
    elseif haskey(fe, slot_key) && fe[slot_key] !== nothing
        return Int(fe[slot_key]) + 1
    else
        throw(ArgumentError("Force element missing $bid_key/$slot_key."))
    end
end

function _parse_dyn_init(model::PreparedModelJL, ws::WorkspaceJL, req)::DynServerSession
    _load_poses!(model, ws, req)
    n_slots = model.n_slots
    mass = zeros(Float64, n_slots)
    I3 = SMatrix{3,3,Float64,9}(I)
    I_body = fill(I3, n_slots)

    masses_dict = get(req, "masses", Dict{String,Any}())
    inertias_dict = get(req, "inertias", Dict{String,Any}())
    for bid in model.body_ids
        s = model.slot_of[bid]
        key = string(bid)
        if haskey(masses_dict, key)
            mass[s] = Float64(masses_dict[key])
        end
        if haskey(inertias_dict, key)
            I_body[s] = _to_sm3(inertias_dict[key])
        end
    end

    g_raw = get(req, "gravity", nothing)
    gravity = g_raw === nothing ? SVector(0.0, 0.0, -9.81) : _to_sv3(g_raw)

    forces = ExternalForceJL[]
    for f in get(req, "forces", Any[])
        bid = Int(f["body_id"])
        haskey(model.slot_of, bid) || continue
        s = model.slot_of[bid]
        fvec = _to_sv3(f["force"])
        lpt = haskey(f, "local_point") ? _to_sv3(f["local_point"]) : zero(SVector{3,Float64})
        push!(forces, ExternalForceJL(s, fvec, lpt))
    end

    torques = ExternalTorqueJL[]
    for tq in get(req, "torques", Any[])
        bid = Int(tq["body_id"])
        haskey(model.slot_of, bid) || continue
        s = model.slot_of[bid]
        tvec = _to_sv3(tq["torque"])
        push!(torques, ExternalTorqueJL(s, tvec))
    end

    force_elements = ForceElementJL[]
    element_names = String[]
    z3 = zero(SVector{3,Float64})
    for (idx, fe) in enumerate(get(req, "force_elements", Any[]))
        etype_str = lowercase(strip(String(fe["type"])))
        s1 = _resolve_fe_slot(model, fe, "body1_id", "slot1")
        s2 = _resolve_fe_slot(model, fe, "body2_id", "slot2")
        m1_o = haskey(fe, "marker1_origin") ? _to_sv3(fe["marker1_origin"]) : z3
        m2_o = haskey(fe, "marker2_origin") ? _to_sv3(fe["marker2_origin"]) : z3
        m1_q = haskey(fe, "marker1_R") && fe["marker1_R"] !== nothing ? mat_to_quat(_to_sm3(fe["marker1_R"])) : QUAT_ID
        m2_q = haskey(fe, "marker2_R") && fe["marker2_R"] !== nothing ? mat_to_quat(_to_sm3(fe["marker2_R"])) : QUAT_ID
        nm = String(get(fe, "name", "element_$idx"))
        if etype_str in ("tsda", "spring_damper")
            k_val = Float64(haskey(fe, "stiffness") ? fe["stiffness"] : fe["k"])
            c_val = Float64(haskey(fe, "damping") ? fe["damping"] : get(fe, "c", 0.0))
            fl_raw = haskey(fe, "free_length") ? fe["free_length"] : get(fe, "L0", nothing)
            fl_val = if fl_raw === nothing
                x1 = ws.origin[s1] + qrotate(ws.quat[s1], m1_o)
                x2 = ws.origin[s2] + qrotate(ws.quat[s2], m2_o)
                norm(x2 - x1)
            else
                Float64(fl_raw)
            end
            f0_val = Float64(haskey(fe, "preload") ? fe["preload"] : get(fe, "f0", 0.0))
            push!(force_elements, make_tsda(s1, s2, m1_o, m2_o;
                k=k_val, c=c_val, free_length=fl_val, preload=f0_val, m1_q=m1_q, m2_q=m2_q))
        elseif etype_str in ("rsda", "torsional_spring", "torsional_spring_damper")
            k_val = Float64(haskey(fe, "stiffness") ? fe["stiffness"] : fe["k"])
            c_val = Float64(haskey(fe, "damping") ? fe["damping"] : get(fe, "c", 0.0))
            fa_val = Float64(haskey(fe, "free_angle") ? fe["free_angle"] : get(fe, "theta0", 0.0))
            t0_val = Float64(haskey(fe, "preload") ? fe["preload"] : get(fe, "tau0", 0.0))
            ax_loc = haskey(fe, "axis_local") && fe["axis_local"] !== nothing ? _to_sv3(fe["axis_local"]) : SVector(0.0, 0.0, 1.0)
            push!(force_elements, make_rsda(s1, s2, m1_o, m2_o, m1_q, m2_q;
                axis_local=ax_loc, k=k_val, c=c_val, free_angle=fa_val, preload=t0_val))
        elseif etype_str == "bushing"
            kt_val = _to_sv3(haskey(fe, "kt") ? fe["kt"] : fe["translational_stiffness"])
            ct_raw = haskey(fe, "ct") ? fe["ct"] : get(fe, "translational_damping", nothing)
            ct_val = ct_raw === nothing ? z3 : _to_sv3(ct_raw)
            kr_val = _to_sv3(haskey(fe, "kr") ? fe["kr"] : fe["rotational_stiffness"])
            cr_raw = haskey(fe, "cr") ? fe["cr"] : get(fe, "rotational_damping", nothing)
            cr_val = cr_raw === nothing ? z3 : _to_sv3(cr_raw)
            pf_raw = get(fe, "preload_force", nothing)
            pt_raw = get(fe, "preload_torque", nothing)
            pf_val = pf_raw === nothing ? z3 : _to_sv3(pf_raw)
            pt_val = pt_raw === nothing ? z3 : _to_sv3(pt_raw)
            push!(force_elements, make_bushing(s1, s2, m1_o, m2_o, m1_q, m2_q;
                kt=kt_val, ct=ct_val, kr=kr_val, cr=cr_val, preload_f=pf_val, preload_t=pt_val))
        else
            throw(ArgumentError("Unknown force element type '$etype_str'."))
        end
        push!(element_names, nm)
    end

    params = make_dynamics_params(
        model, mass, I_body;
        gravity=gravity,
        forces=forces,
        torques=torques,
        linear_damping=Float64(get(req, "linear_damping", 0.0)),
        angular_damping=Float64(get(req, "angular_damping", 0.0)),
        eps=Float64(get(req, "eps", 1e-10)),
        tol=Float64(get(req, "tol", 1e-10)),
        max_stab_iters=Int(get(req, "max_stab_iters", 5)),
        force_elements=force_elements,
        implicit_theta=Float64(get(req, "implicit_theta", 0.5)),
    )

    state = make_dynamics_state(n_slots; t=Float64(get(req, "t", 0.0)), n_elements=length(force_elements))
    vels_dict = get(req, "velocities", nothing)
    if vels_dict !== nothing
        for bid in model.body_ids
            s = model.slot_of[bid]
            key = string(bid)
            if haskey(vels_dict, key) && params.inv_mass[s] > 0.0
                pair = vels_dict[key]
                state.v[s] = _to_sv3(pair[1])
                state.omega[s] = _to_sv3(pair[2])
            end
        end
    end

    dyn = make_dynamics(model, params; state=state)
    if dyn.has_elements
        init_rsda_unwrap!(ws, dyn)
    end
    solver = String(get(req, "linear_solver", "dense"))
    return DynServerSession(dyn, copy(ws.origin), copy(ws.quat), solver, element_names)
end

"""Compile all solver kernels once at startup (independent of model size)."""
function _startup_warmup()
    I3 = SMatrix{3,3,Float64}(I)
    axZ = SVector(0.0, 0.0, 1.0)
    plan = ComponentPlanJL(
        [1], ["warmup"], [1], [2], [0], [5], reshape([-1, 0], 1, 2), 5, 7,
    )
    model = PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [5],
        [zero(SVector{3,Float64})], [SVector(-0.5, 0.0, 0.0)],
        [QUAT_ID], [QUAT_ID], [axZ], [plan], plan,
    )
    ws = make_workspace(model)
    for solver in ("dense", "sparse")
        ws.origin[1] = zero(SVector{3,Float64})
        ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(0.55, 0.05, 0.0)
        ws.quat[2] = qfrom_axis_angle(axZ, 0.1)
        solve_assembly!(model, ws; max_iters=5, tol=1e-9, analyze=true, linear_solver=solver, trace_enabled=true)
        solve_drag!(model, ws, 1, SVector(0.45, 0.2, 0.0), QUAT_ID; max_iters=3, tol=1e-6, linear_solver=solver, trace_enabled=true)
    end
    diagnose_model!(model, ws; trace_enabled=true)

    # Warm up forward dynamics kernels (both dense and sparse, multi-step factor reuse)
    dyn_params = make_dynamics_params(
        model,
        [0.0, 1.0],
        [I3, SMatrix{3,3,Float64,9}(Diagonal(SVector(0.1, 0.1, 0.1)))];
        gravity=SVector(0.0, -9.81, 0.0),
    )
    dyn_ws = make_dynamics(model, dyn_params)
    for solver in ("dense", "sparse")
        ws.origin[1] = zero(SVector{3,Float64})
        ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(0.5, 0.0, 0.0)
        ws.quat[2] = QUAT_ID
        dyn_ws.state.v .= Ref(zero(SVector{3,Float64}))
        dyn_ws.state.omega .= Ref(zero(SVector{3,Float64}))
        dyn_ws.state.t = 0.0
        step_dynamics!(model, ws, dyn_ws, 1e-3, 2; linear_solver=solver, trace_enabled=true)
        step_dynamics!(model, ws, dyn_ws, 1e-3, 2; linear_solver=solver, trace_enabled=false)
    end

    # Warm up force-element implicit kernels (TSDA, RSDA, Bushing; dense and sparse)
    fe_warmup = ForceElementJL[
        make_tsda(1, 2, SVector(0.0, 0.5, 0.0), SVector(0.0, 0.0, 0.0); k=100.0, c=1.0, free_length=0.5),
        make_rsda(1, 2, zero(SVector{3,Float64}), SVector(-0.5, 0.0, 0.0), QUAT_ID, QUAT_ID; axis_local=axZ, k=10.0, c=0.5),
        make_bushing(1, 2, zero(SVector{3,Float64}), SVector(-0.5, 0.0, 0.0), QUAT_ID, QUAT_ID;
            kt=SVector(100.0, 100.0, 100.0), ct=SVector(1.0, 1.0, 1.0),
            kr=SVector(10.0, 10.0, 10.0), cr=SVector(0.5, 0.5, 0.5)),
    ]
    dyn_fe_params = make_dynamics_params(
        model,
        [0.0, 1.0],
        [I3, SMatrix{3,3,Float64,9}(Diagonal(SVector(0.1, 0.1, 0.1)))];
        gravity=SVector(0.0, -9.81, 0.0),
        force_elements=fe_warmup,
        implicit_theta=0.5,
    )
    dyn_fe_ws = make_dynamics(model, dyn_fe_params)
    for solver in ("dense", "sparse")
        ws.origin[1] = zero(SVector{3,Float64})
        ws.quat[1] = QUAT_ID
        ws.origin[2] = SVector(0.5, 0.0, 0.0)
        ws.quat[2] = QUAT_ID
        dyn_fe_ws.state.v .= Ref(zero(SVector{3,Float64}))
        dyn_fe_ws.state.omega .= Ref(zero(SVector{3,Float64}))
        dyn_fe_ws.state.t = 0.0
        dyn_fe_ws.state.dissipated_energy = 0.0
        fill!(dyn_fe_ws.state.rsda_turns, 0)
        init_rsda_unwrap!(ws, dyn_fe_ws)
        step_dynamics!(model, ws, dyn_fe_ws, 1e-3, 1; linear_solver=solver, trace_enabled=true)
    end
end

function _handle_dyn_init(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    ds = _parse_dyn_init(model, ws, req)
    dyn_sessions[sid] = ds
    ke, pe = compute_energies(ws, ds.dyn)
    el_e = compute_element_energy(ws, ds.dyn)
    poses_out, vels_out = _serialize_dyn_poses_vels(ds.origin, ds.quat, ds.dyn)
    return Dict("ok" => true, "result" => Dict{String,Any}(
        "initialized" => true,
        "t" => ds.dyn.state.t,
        "kinetic_energy" => _safe_float(ke),
        "potential_energy" => _safe_float(pe),
        "element_energy" => _safe_float(el_e),
        "dissipated_energy" => _safe_float(ds.dyn.state.dissipated_energy),
        "external_work" => _safe_float(ds.dyn.state.external_work),
        "n_movable" => length(ds.dyn.all_movable_slots),
        "poses" => poses_out,
        "velocities" => vels_out,
        "element_outputs" => _serialize_element_outputs(ds.dyn.element_outputs, ds.element_names),
        "element_unwrap" => _serialize_element_unwrap(ds.dyn, ds.element_names),
    ))
end

function _handle_dyn_step(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    ds = dyn_sessions[sid]
    copyto!(ws.origin, ds.origin)
    copyto!(ws.quat, ds.quat)
    h = Float64(req["h"])
    nsteps = Int(get(req, "nsteps", 1))
    ret_every_raw = get(req, "return_every", nothing)
    ret_every = ret_every_raw === nothing ? 0 : Int(ret_every_raw)
    solver = String(get(req, "linear_solver", ds.linear_solver))
    trace_on = Bool(get(req, "trace", false))

    if ret_every > 0 && ret_every < nsteps
        t_wall0 = time_ns()
        traj = Vector{Dict{String,Any}}()
        rem = nsteps
        total_steps = 0
        total_stab = 0
        total_lsolves = 0
        total_lfails = 0
        max_pb = 0.0; max_pa = 0.0
        max_vb = 0.0; max_va = 0.0
        phases_acc = Dict{String,Float64}(
            "unconstrained" => 0.0, "vel_project" => 0.0,
            "integrate" => 0.0, "pos_stabilize" => 0.0, "vel_reproject" => 0.0,
        )
        last_res = nothing
        while rem > 0
            chunk = min(ret_every, rem)
            r = step_dynamics!(model, ws, ds.dyn, h, chunk; linear_solver=solver, trace_enabled=trace_on)
            last_res = r
            total_steps += r.steps
            total_stab += r.stab_iters
            total_lsolves += r.linear_solves
            total_lfails += r.linear_failures
            max_pb = max(max_pb, r.max_pos_drift_before)
            max_pa = max(max_pa, r.max_pos_drift_after)
            max_vb = max(max_vb, r.max_vel_drift_before)
            max_va = max(max_va, r.max_vel_drift_after)
            for (pk, pv) in r.phases_s
                phases_acc[pk] = get(phases_acc, pk, 0.0) + pv
            end
            p_snap, v_snap = _serialize_dyn_poses_vels(ws.origin, ws.quat, ds.dyn)
            push!(traj, Dict{String,Any}(
                "t" => _safe_float(r.t),
                "kinetic_energy" => _safe_float(r.kinetic_energy),
                "potential_energy" => _safe_float(r.potential_energy),
                "element_energy" => _safe_float(r.element_energy),
                "dissipated_energy" => _safe_float(r.dissipated_energy),
                "external_work" => _safe_float(r.external_work),
                "max_pos_drift_after" => _safe_float(r.max_pos_drift_after),
                "max_vel_drift_after" => _safe_float(r.max_vel_drift_after),
                "poses" => p_snap,
                "velocities" => v_snap,
                "element_outputs" => _serialize_element_outputs(r.element_outputs, ds.element_names),
            ))
            rem -= chunk
            r.failed && break
        end
        copyto!(ds.origin, ws.origin)
        copyto!(ds.quat, ws.quat)
        out = _serialize_dyn_result(last_res::DynamicsResultJL, ds.element_names)
        out["steps"] = total_steps
        out["stab_iters"] = total_stab
        out["linear_solves"] = total_lsolves
        out["linear_failures"] = total_lfails
        out["max_pos_drift_before"] = _safe_float(max_pb)
        out["max_pos_drift_after"] = _safe_float(max_pa)
        out["max_vel_drift_before"] = _safe_float(max_vb)
        out["max_vel_drift_after"] = _safe_float(max_va)
        out["phases_s"] = phases_acc
        out["wall_s"] = (time_ns() - t_wall0) * 1e-9
        out["trajectory"] = traj
        return Dict("ok" => true, "result" => out)
    else
        res = step_dynamics!(model, ws, ds.dyn, h, nsteps; linear_solver=solver, trace_enabled=trace_on)
        copyto!(ds.origin, ws.origin)
        copyto!(ds.quat, ws.quat)
        return Dict("ok" => true, "result" => _serialize_dyn_result(res, ds.element_names))
    end
end

function _handle_dyn_get_state(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    ds = dyn_sessions[sid]
    copyto!(ws.origin, ds.origin)
    copyto!(ws.quat, ds.quat)
    ke, pe = compute_energies(ws, ds.dyn)
    el_e = compute_element_energy(ws, ds.dyn)
    poses_out, vels_out = _serialize_dyn_poses_vels(ds.origin, ds.quat, ds.dyn)
    return Dict("ok" => true, "result" => Dict{String,Any}(
        "t" => _safe_float(ds.dyn.state.t),
        "external_work" => _safe_float(ds.dyn.state.external_work),
        "dissipated_energy" => _safe_float(ds.dyn.state.dissipated_energy),
        "kinetic_energy" => _safe_float(ke),
        "potential_energy" => _safe_float(pe),
        "element_energy" => _safe_float(el_e),
        "poses" => poses_out,
        "velocities" => vels_out,
        "element_outputs" => _serialize_element_outputs(ds.dyn.element_outputs, ds.element_names),
        "element_unwrap" => _serialize_element_unwrap(ds.dyn, ds.element_names),
    ))
end

function _handle_dyn_set_state(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    ds = dyn_sessions[sid]
    poses_updated = false
    if haskey(req, "ground_pose") && req["ground_pose"] !== nothing
        gp = req["ground_pose"]
        ds.origin[1] = _to_sv3(gp[1])
        ds.quat[1] = mat_to_quat(_to_sm3(gp[2]))
        poses_updated = true
    end
    if haskey(req, "poses") && req["poses"] !== nothing
        poses_dict = req["poses"]
        for bid in model.body_ids
            s = model.slot_of[bid]
            key = string(bid)
            if haskey(poses_dict, key)
                pair = poses_dict[key]
                ds.origin[s] = _to_sv3(pair[1])
                ds.quat[s] = mat_to_quat(_to_sm3(pair[2]))
            end
        end
        poses_updated = true
    end
    if haskey(req, "velocities") && req["velocities"] !== nothing
        vels_dict = req["velocities"]
        for bid in model.body_ids
            s = model.slot_of[bid]
            key = string(bid)
            if haskey(vels_dict, key) && ds.dyn.params.inv_mass[s] > 0.0
                pair = vels_dict[key]
                ds.dyn.state.v[s] = _to_sv3(pair[1])
                ds.dyn.state.omega[s] = _to_sv3(pair[2])
            end
        end
    end
    t_reset_zero = false
    if haskey(req, "t") && req["t"] !== nothing
        ds.dyn.state.t = Float64(req["t"])
        t_reset_zero = (ds.dyn.state.t == 0.0)
    end
    if haskey(req, "external_work") && req["external_work"] !== nothing
        ds.dyn.state.external_work = Float64(req["external_work"])
    end
    if haskey(req, "dissipated_energy") && req["dissipated_energy"] !== nothing
        ds.dyn.state.dissipated_energy = Float64(req["dissipated_energy"])
    elseif t_reset_zero
        ds.dyn.state.dissipated_energy = 0.0
    end
    copyto!(ws.origin, ds.origin)
    copyto!(ws.quat, ds.quat)
    if haskey(req, "element_unwrap") && req["element_unwrap"] !== nothing
        uw_list = req["element_unwrap"]
        n_el = length(ds.dyn.params.force_elements)
        for i in 1:min(length(uw_list), n_el)
            item = uw_list[i]
            if haskey(item, "turns") && item["turns"] !== nothing
                ds.dyn.state.rsda_turns[i] = Int(item["turns"])
            end
            if haskey(item, "prev_angle")
                pa = item["prev_angle"]
                ds.dyn.state.rsda_prev_angle[i] = pa === nothing ? NaN : Float64(pa)
            end
        end
    elseif poses_updated && ds.dyn.has_elements
        if t_reset_zero
            fill!(ds.dyn.state.rsda_turns, 0)
        end
        init_rsda_unwrap!(ws, ds.dyn)
    end
    ke, pe = compute_energies(ws, ds.dyn)
    el_e = compute_element_energy(ws, ds.dyn)
    poses_out, vels_out = _serialize_dyn_poses_vels(ds.origin, ds.quat, ds.dyn)
    return Dict("ok" => true, "result" => Dict{String,Any}(
        "t" => _safe_float(ds.dyn.state.t),
        "external_work" => _safe_float(ds.dyn.state.external_work),
        "dissipated_energy" => _safe_float(ds.dyn.state.dissipated_energy),
        "kinetic_energy" => _safe_float(ke),
        "potential_energy" => _safe_float(pe),
        "element_energy" => _safe_float(el_e),
        "poses" => poses_out,
        "velocities" => vels_out,
        "element_outputs" => _serialize_element_outputs(ds.dyn.element_outputs, ds.element_names),
        "element_unwrap" => _serialize_element_unwrap(ds.dyn, ds.element_names),
    ))
end

function _handle_prepare(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model = _parse_model(req["model"])
    ws = make_workspace(model)
    sessions[sid] = (model, ws)
    delete!(dyn_sessions, sid)
    return Dict("ok" => true, "result" => Dict("n_slots" => model.n_slots, "n_joints" => model.n_joints))
end

function _handle_release(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    delete!(sessions, sid)
    delete!(dyn_sessions, sid)
    return Dict("ok" => true, "result" => Dict("released" => true))
end

function _handle_solve_assembly(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    _load_poses!(model, ws, req)
    res = solve_assembly!(
        model, ws;
        max_iters=Int(get(req, "max_iters", 50)),
        tol=Float64(get(req, "tol", 1e-9)),
        joint_weight=Float64(get(req, "joint_weight", 1e3)),
        analyze=Bool(get(req, "analyze", true)),
        diagnostics_tol=Float64(get(req, "diagnostics_tol", 1e-8)),
        linear_solver=String(get(req, "linear_solver", "dense")),
        trace_enabled=Bool(get(req, "trace", false)),
    )
    return Dict("ok" => true, "result" => _serialize_result(res))
end

function _handle_solve_drag(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    _load_poses!(model, ws, req)
    res = solve_drag!(
        model, ws,
        Int(req["dragged_body_id"]),
        _to_sv3(req["target_origin"]),
        mat_to_quat(_to_sm3(req["target_rotation"]));
        max_iters=Int(get(req, "max_iters", 12)),
        tol=Float64(get(req, "tol", 1e-6)),
        pin_weight=Float64(get(req, "pin_weight", 1.0)),
        pin_orientation=Bool(get(req, "pin_orientation", false)),
        joint_weight=Float64(get(req, "joint_weight", 1e3)),
        analyze=Bool(get(req, "analyze", false)),
        diagnostics_tol=Float64(get(req, "diagnostics_tol", 1e-8)),
        linear_solver=String(get(req, "linear_solver", "dense")),
        trace_enabled=Bool(get(req, "trace", false)),
    )
    return Dict("ok" => true, "result" => _serialize_result(res))
end

function _handle_diagnose(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    model, ws = sessions[sid]
    _load_poses!(model, ws, req)
    res = diagnose_model!(
        model, ws;
        tol=Float64(get(req, "tol", 1e-9)),
        diagnostics_tol=Float64(get(req, "diagnostics_tol", 1e-8)),
        trace_enabled=Bool(get(req, "trace", false)),
    )
    return Dict("ok" => true, "result" => _serialize_result(res))
end

function _handle_dyn_release(sessions, dyn_sessions, req)
    sid = String(get(req, "session_id", "default"))
    delete!(dyn_sessions, sid)
    return Dict("ok" => true, "result" => Dict("released" => true))
end

function _format_eval_error(err, bt)
    io = IOBuffer()
    showerror(io, err)
    frames = stacktrace(bt)
    shown = 0
    for sf in frames
        sf.func === :_handle_eval && break
        sf.func === :_serve_loop && break
        if shown == 0
            println(io, "\nStacktrace:")
        end
        shown += 1
        println(io, " [$shown] ", sf)
        shown >= 8 && break
    end
    return String(take!(io))
end

function _handle_eval(sessions, dyn_sessions, req)
    code = String(get(req, "code", ""))
    tmp_path, tmp_io = mktemp()
    value = nothing
    err_str = nothing
    captured = ""
    try
        try
            value = redirect_stdio(stdout=tmp_io, stderr=tmp_io) do
                try
                    expr = Meta.parseall(code)
                    return Core.eval(Main, expr)
                finally
                    flush(stdout)
                    flush(stderr)
                end
            end
        catch err
            bt = catch_backtrace()
            err_str = _format_eval_error(err, bt)
        end
        flush(tmp_io)
        seekstart(tmp_io)
        captured = read(tmp_io, String)
    finally
        close(tmp_io)
        rm(tmp_path; force=true)
    end

    res_str = if err_str !== nothing || value === nothing
        ""
    else
        try
            sprint(io -> show(IOContext(io, :limit => true, :color => false), MIME"text/plain"(), value))
        catch show_err
            "<error displaying result: $(sprint(showerror, show_err))>"
        end
    end

    return Dict("ok" => true, "result" => Dict{String,Any}(
        "output" => captured,
        "result" => res_str,
        "error" => err_str,
    ))
end

const _CMD_HANDLERS = Dict{String,Function}(
    "ping" => (s, d, r) -> Dict("ok" => true, "result" => Dict("pong" => true)),
    "prepare" => _handle_prepare,
    "release" => _handle_release,
    "solve_assembly" => _handle_solve_assembly,
    "solve_drag" => _handle_solve_drag,
    "diagnose" => _handle_diagnose,
    "dyn_init" => _handle_dyn_init,
    "dyn_step" => _handle_dyn_step,
    "dyn_get_state" => _handle_dyn_get_state,
    "dyn_set_state" => _handle_dyn_set_state,
    "dyn_release" => _handle_dyn_release,
    "eval" => _handle_eval,
)

function _serve_loop()
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        response = try
            req = JSON.parse(line)
            cmd = String(req["cmd"])
            if cmd == "shutdown"
                println(PROTO_OUT, JSON.json(Dict("ok" => true, "result" => Dict("shutdown" => true))))
                flush(PROTO_OUT)
                break
            end
            handler = get(_CMD_HANDLERS, cmd, nothing)
            if handler === nothing
                Dict("ok" => false, "error" => "Unknown command: $cmd")
            else
                handler(sessions, dyn_sessions, req)
            end
        catch err
            Dict("ok" => false, "error" => sprint(showerror, err))
        end

        println(PROTO_OUT, JSON.json(response))
        flush(PROTO_OUT)
    end
end

function run_server()
    t0 = time_ns()
    _startup_warmup()
    warmup_s = (time_ns() - t0) * 1e-9

    println(PROTO_OUT, JSON.json(Dict(
        "ready" => true,
        "julia_version" => string(VERSION),
        "warmup_s" => warmup_s,
    )))
    flush(PROTO_OUT)

    _serve_loop()
end

run_server()
