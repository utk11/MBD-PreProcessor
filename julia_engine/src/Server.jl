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

include(joinpath(@__DIR__, "SO3.jl"))
using .SO3
include(joinpath(@__DIR__, "Constraints.jl"))
using .Constraints
include(joinpath(@__DIR__, "LinearSolvers.jl"))
using .LinearSolvers
include(joinpath(@__DIR__, "Engine.jl"))
using .Engine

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
    m1_R = [_to_sm3(m) for m in d["marker1_R"]]
    m2_R = [_to_sm3(m) for m in d["marker2_R"]]
    axes = [_to_sv3(v) for v in d["axis_local"]]
    comps = [_parse_plan(c) for c in d["components"]]
    aplan = _parse_plan(d["analysis_plan"])
    return PreparedModelJL(
        n_slots, n_joints, body_ids, slot_of, slot1, slot2, jtype, nrows,
        m1_o, m2_o, m1_R, m2_R, axes, comps, aplan,
    )
end

function _load_poses!(model::PreparedModelJL, ws::WorkspaceJL, req)
    gp = req["ground_pose"]
    ws.origin[1] = _to_sv3(gp[1])
    ws.rotation[1] = _to_sm3(gp[2])
    I3 = SMatrix{3,3,Float64}(I)
    z3 = zero(SVector{3,Float64})
    poses_dict = req["poses"]
    for bid in model.body_ids
        slot = model.slot_of[bid]
        key = string(bid)
        if haskey(poses_dict, key)
            pair = poses_dict[key]
            ws.origin[slot] = _to_sv3(pair[1])
            ws.rotation[slot] = _to_sm3(pair[2])
        else
            ws.origin[slot] = z3
            ws.rotation[slot] = I3
        end
    end
    copyto!(ws.trial_origin, ws.origin)
    copyto!(ws.trial_rotation, ws.rotation)
end

function _serialize_result(res::SolveResultJL)
    poses_out = Dict{String,Any}()
    for (bid, (p, R)) in res.poses
        poses_out[string(bid)] = [[p[1], p[2], p[3]], _sm3_to_rows(R)]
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

"""Compile all solver kernels once at startup (independent of model size)."""
function _startup_warmup()
    I3 = SMatrix{3,3,Float64}(I)
    axZ = SVector(0.0, 0.0, 1.0)
    plan = ComponentPlanJL(
        [1], ["warmup"], [1], [2], [0], [6], reshape([-1, 0], 1, 2), 6, 6,
    )
    model = PreparedModelJL(
        2, 1, [1], Dict(1 => 2), [1], [2], [JT_REVOLUTE], [6],
        [zero(SVector{3,Float64})], [SVector(-0.5, 0.0, 0.0)],
        [I3], [I3], [axZ], [plan], plan,
    )
    ws = make_workspace(model)
    for solver in ("dense", "sparse")
        ws.origin[1] = zero(SVector{3,Float64})
        ws.rotation[1] = I3
        ws.origin[2] = SVector(0.55, 0.05, 0.0)
        ws.rotation[2] = exp_so3(SVector(0.0, 0.0, 0.1))
        solve_assembly!(model, ws; max_iters=5, tol=1e-9, analyze=true, linear_solver=solver, trace_enabled=true)
        solve_drag!(model, ws, 1, SVector(0.45, 0.2, 0.0), I3; max_iters=3, tol=1e-6, linear_solver=solver, trace_enabled=true)
    end
    diagnose_model!(model, ws; trace_enabled=true)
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

    sessions = Dict{String,Tuple{PreparedModelJL,WorkspaceJL}}()

    for line in eachline(stdin)
        isempty(strip(line)) && continue
        response = try
            req = JSON.parse(line)
            cmd = String(req["cmd"])
            if cmd == "ping"
                Dict("ok" => true, "result" => Dict("pong" => true))
            elseif cmd == "shutdown"
                println(PROTO_OUT, JSON.json(Dict("ok" => true, "result" => Dict("shutdown" => true))))
                flush(PROTO_OUT)
                break
            elseif cmd == "prepare"
                sid = String(get(req, "session_id", "default"))
                model = _parse_model(req["model"])
                ws = make_workspace(model)
                sessions[sid] = (model, ws)
                Dict("ok" => true, "result" => Dict("n_slots" => model.n_slots, "n_joints" => model.n_joints))
            elseif cmd == "release"
                sid = String(get(req, "session_id", "default"))
                delete!(sessions, sid)
                Dict("ok" => true, "result" => Dict("released" => true))
            elseif cmd == "solve_assembly"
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
                Dict("ok" => true, "result" => _serialize_result(res))
            elseif cmd == "solve_drag"
                sid = String(get(req, "session_id", "default"))
                model, ws = sessions[sid]
                _load_poses!(model, ws, req)
                res = solve_drag!(
                    model, ws,
                    Int(req["dragged_body_id"]),
                    _to_sv3(req["target_origin"]),
                    _to_sm3(req["target_rotation"]);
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
                Dict("ok" => true, "result" => _serialize_result(res))
            elseif cmd == "diagnose"
                sid = String(get(req, "session_id", "default"))
                model, ws = sessions[sid]
                _load_poses!(model, ws, req)
                res = diagnose_model!(
                    model, ws;
                    tol=Float64(get(req, "tol", 1e-9)),
                    diagnostics_tol=Float64(get(req, "diagnostics_tol", 1e-8)),
                    trace_enabled=Bool(get(req, "trace", false)),
                )
                Dict("ok" => true, "result" => _serialize_result(res))
            else
                Dict("ok" => false, "error" => "Unknown command: $cmd")
            end
        catch err
            Dict("ok" => false, "error" => sprint(showerror, err))
        end

        println(PROTO_OUT, JSON.json(response))
        flush(PROTO_OUT)
    end
end

run_server()
