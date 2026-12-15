# JAX Interactive Drag Benchmark — 6-Loop Theo Jansen Strandbeest (2026-12-14)

Baseline benchmark captured from a live interactive mouse-drag session across **all 4 linear solvers** (`dense`, `superlu`, `cg`, `lsmr`) via MCP (`get_solve_log`) before migrating the kinematic engine to Julia.

## Environment & Model
- **Model:** Dual-leg Theo Jansen Strandbeest ([strandbeest_pair.step](strandbeest_pair.step), saved project [strandbeest_pair.mbdp](strandbeest_pair.mbdp))
- **Source:** `https://raw.githubusercontent.com/snikaash03/Theo-Jansen-Strandbeest/main/cad/Strandbeest.step` (Module 1 dual-leg pair extracted without loose pins)
- **Topology:** **14 rigid bodies** (84 unknowns), **20 joints** (1 `FIXED` frame + 19 `REVOLUTE` pivots), **6 coupled closed kinematic loops** (3 loops per leg sharing 1 central crank), **1 global DOF**
- **Backend:** `jax` (`0.10.2`), NumPy `2.2.6`, SciPy `1.15.3`, Python `3.11.15`, Linux x86_64
- **Raw log:** [jax_strandbeest_benchmark_2026-12-14.json](jax_strandbeest_benchmark_2026-12-14.json)

## Session Summary by Operation Kind

| Kind | Count | Median wall (ms) | p95 wall (ms) | Total wall (ms) |
| --- | ---: | ---: | ---: | ---: |
| `prewarm` (JAX compile) | 23 | 2646.57 | 2806.29 | **50413.41** |
| `assembly` | 1 | 32.96 | 32.96 | 32.96 |
| `drag` (live mouse, all 4 solvers) | 167 | 104.60 | 321.99 | 22899.64 |
| `diagnose` | 5 | 30.48 | 166.09 | 329.81 |

## Live Mouse-Drag Performance by Linear Solver (167 ticks, 100% accepted & feasible)

| Linear Solver | Ticks | Median (ms) | p95 (ms) | Max (ms) | Effective Rate | Median Iters | Worst Max Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dense`** | 56 | **78.37** | **106.93** | 116.83 | ~12.8 Hz | 12 | `7.14e-09` |
| **`superlu`** | 53 | **97.97** | **121.99** | 130.32 | ~10.2 Hz | 12 | `1.83e-10` |
| **`cg`** | 43 | **198.17** | **228.27** | 237.17 | ~5.0 Hz | 12 | `7.71e-09` |
| **`lsmr`** | 15 | **323.68** | **385.83** | 393.57 | ~3.1 Hz | 12 | `3.59e-09` |

## Median Phase Breakdown per Drag Tick (ms)

| Linear Solver | `drag_projection` | `materialize` (JAX→NumPy) | `evaluate` | `linear` | `pose_update` | `assemble` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dense`** | 45.80 | 20.10 | 7.25 | **4.59** | 12.65 | 2.53 |
| **`superlu`** | 56.07 | 17.09 | 6.78 | 17.11 | 13.19 | 0.00 |
| **`cg`** | 116.80 | 22.29 | 7.71 | 55.79 | 11.64 | 0.00 |
| **`lsmr`** | 209.09 | 22.63 | 7.84 | 94.88 | 12.17 | 0.00 |

*(Note: `materialize` overlaps `evaluate` and `drag_projection`, and `drag_projection` internally calls `evaluate`, linear solves, and `pose_update` up to 5 times per outer LM iteration.)*

## Key Takeaways for the Julia Migration
1. **Linear algebra is NOT the bottleneck on `dense`**: out of **78.37 ms** median per drag tick, the actual 84×84 dense solve is only **4.59 ms** (~6%).
2. **Python loops + JAX host materialization dominate**: `materialize` alone burns **20.10 ms/tick**, Python `pose_update` burns **12.65 ms/tick**, and `drag_projection` (which loops in Python calling JAX + NumPy repeatedly) burns **45.80 ms/tick**.
3. **JAX shape-recompilation tax during model building**: adding 20 joints triggered **50.41 seconds** of JAX prewarm compilations (~2.65 s median per joint).
4. **Target for a fused Julia engine**: keeping the entire LM loop + `drag_projection` + SO(3) updates + BLAS/SuiteSparse solve inside a single persistent Julia worker call should eliminate both the ~70 ms Python/JAX boundary overhead and the 50 s model-build compile tax.
