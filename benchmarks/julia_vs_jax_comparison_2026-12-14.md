# Julia ForwardDiff AD vs. JAX — Live Interactive Drag Comparison (2026-12-14)

Head-to-head comparison on the exact same **6-loop Dual-Leg Theo Jansen Strandbeest** ([strandbeest_pair.mbdp](strandbeest_pair.mbdp): **14 rigid bodies**, **20 joints**, **6 coupled closed loops**, **1 global DOF**), captured from live interactive mouse dragging via MCP (`get_solve_log`).

- **JAX baseline raw data:** [jax_strandbeest_benchmark_2026-12-14.json](jax_strandbeest_benchmark_2026-12-14.json) (167 drag ticks)
- **Julia AD raw data:** [julia_strandbeest_benchmark_2026-12-14.json](julia_strandbeest_benchmark_2026-12-14.json) (375 drag ticks, 100% accepted & joint-feasible)

## Headline Interactive Drag Latency

| Linear Solver | Metric | JAX + Python LM | Persistent Julia AD (`ForwardDiff`) | Speedup |
| --- | --- | ---: | ---: | ---: |
| **Dense** | Median wall | 78.37 ms (~12.8 Hz) | **12.01 ms** (~83.3 Hz) | **6.5×** |
| **Dense** | p95 wall | 106.93 ms | **20.19 ms** | **5.3×** |
| **Sparse** (`SuperLU` vs `SuiteSparse`) | Median wall | 97.97 ms (~10.2 Hz) | **16.25 ms** (~61.5 Hz) | **6.0×** |
| **Sparse** | p95 wall | 121.99 ms | **21.92 ms** | **5.6×** |
| **CG** (removed) | Median wall | 198.17 ms | *removed* | — |
| **LSMR** (removed) | Median wall | 323.68 ms | *removed* | — |

## Phase Breakdown Comparison (`dense`, median ms per drag tick)

| Phase | JAX + Python LM (ms) | Persistent Julia AD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `drag_projection` | 45.80 | **5.89** | **7.8×** |
| `materialize` (JAX→NumPy) | 20.10 | **0.00** *(eliminated)* | ∞ |
| `pose_update` (SO(3)) | 12.65 | **0.84** | **15.1×** |
| `evaluate` (Residuals + Jacobian) | 7.25 | **0.75** (`ForwardDiff` AD) | **9.6×** |
| `linear` (84×84 damped solve) | 4.59 | **1.70** | **2.7×** |
| `assemble` | 2.53 | **0.77** | **3.3×** |
| `ipc` (JSON round-trip) | 0.00 | 1.50 | — |
| **Total wall (median)** | **78.37 ms** | **12.01 ms** | **6.5×** |

## Compilation / Prewarm Behavior
- **JAX:** Recompiled on every new `(n_slots, n_joints)` shape — adding 20 joints triggered **50.41 s** of compilation (~2.65 s median per joint).
- **Persistent Julia AD:** One-time cold worker startup + warmup of **9.69 s**, followed by **0.04 ms** on subsequent model/solver prewarms (zero recompilation across topology or solver changes).

## Accuracy & Feasibility
- Both `dense` (123/123 ticks, worst residual `8.56e-09`) and `sparse` (252/252 ticks, worst residual `9.76e-09`) stayed 100% finite, accepted, and joint-feasible across all 375 live drag ticks.
