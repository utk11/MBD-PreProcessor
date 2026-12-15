# JAX Interactive Drag Benchmark — Double Pendulum (2026-12-14)

Baseline benchmark captured from a live interactive mouse-drag session via MCP (`get_solve_log`) before migrating the kinematic engine to Julia.

## Environment & Model
- **Model:** Project Chrono OpenCASCADE assembly ([chrono_assembly.stp](chrono_assembly.stp), saved project [chrono_double_pendulum.mbdp](chrono_double_pendulum.mbdp))
- **Source:** `https://raw.githubusercontent.com/projectchrono/chrono/main/data/cascade/assembly.stp`
- **Mechanism:** 2-DOF double pendulum (`Base_Fixed`, `Shoulder_Revolute`, `Elbow_Revolute`), 3 active bodies (plus 1 hidden duplicate solid)
- **Linear solver:** `dense`
- **Backend:** `jax` (`0.10.2`), NumPy `2.2.6`, SciPy `1.15.3`, Python `3.11.15`, Linux x86_64
- **Raw log:** [jax_drag_benchmark_2026-12-14.json](jax_drag_benchmark_2026-12-14.json)

## Summary by Operation Kind

| Kind | Count | Accepted | Feasible | Median wall (ms) | p95 wall (ms) | Max wall (ms) | Total wall (ms) | Median iters | Worst max residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prewarm` (JAX compile) | 3 | 0 | 0 | 1721.75 | 1730.47 | 1731.44 | 5035.85 | 0 | 0.0 |
| `assembly` | 1 | 1 | 1 | 21.22 | 21.22 | 21.22 | 21.22 | 20 | 3.32e-14 |
| `drag` (live mouse) | 239 | 239 | 239 | **33.61** | **50.37** | **63.69** | 8461.42 | 12 | 9.99e-09 |
| `diagnose` | 2 | 2 | 2 | 2.23 | 2.27 | 2.27 | 4.46 | 0 | 7.02e-13 |

## Drag Phase Breakdown (239 solves across 2 gestures on Body 3)

| Phase | Median (ms) | p95 (ms) | Max (ms) | Total (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `drag_projection` | 20.20 | 33.12 | 47.22 | 5263.50 | Inner constraint-retraction loop (calls `evaluate` + linear + pose update) |
| `materialize` | 10.22 | 20.31 | 25.71 | 2849.64 | JAX -> NumPy host array copies (overlaps `evaluate` and `drag_projection`) |
| `evaluate` | 4.00 | 6.55 | 7.73 | 1026.45 | Outer LM residual/Jacobian calls |
| `pose_update` | 3.37 | 4.59 | 6.27 | 827.03 | Python SO(3) increment & projection loop |
| `linear` | 1.71 | 2.76 | 3.50 | 441.59 | Dense NumPy damped solve |
| `assemble` | 0.49 | 0.62 | 0.70 | 117.75 | Python block scatter |
| `prepare` / `snapshot` | 0.11 | 0.14 | 0.20 | 26.51 | Model check + state copy |

**Key takeaway:** Even on a tiny 3-joint double pendulum, interactive mouse dragging runs at **33.6 ms median / 50.4 ms p95** (~20–30 Hz), with ~10.2 ms/tick spent solely on JAX-to-NumPy host materialization and ~20.2 ms/tick inside the Python `drag_projection` loop, plus **5.04 s** of JAX compilation across 3 joint additions.
