"""Check Julia solver parity through the Python worker protocol.

Low-level linear algebra and pattern reuse are tested in julia_engine/test.
"""

import unittest

import numpy as np

from core.kinematics import KinematicSolver
from tests.kinematics_fixtures import (
    build_four_bar, build_overconstrained, build_pendulum, build_slider,
)


class LinearMethodTests(unittest.TestCase):
    def solve(self, builder, method, iterations):
        solver = KinematicSolver(*builder(), linear_solver=method)
        try:
            report = solver.solve_assembly(max_iters=iterations, analyze=True, trace=True)
            self.assertTrue(report.finite, report.message)
            self.assertEqual(report.linear_solver, method)
            self.assertTrue(report.poses)
            return report
        finally:
            solver.release()

    def test_sparse_matches_dense_for_one_step_and_converged_assembly(self):
        for builder in (build_pendulum, build_slider, build_four_bar, build_overconstrained):
            for iterations in (1, 50):
                with self.subTest(scene=builder.__name__, iterations=iterations):
                    dense = self.solve(builder, "dense", iterations)
                    sparse = self.solve(builder, "sparse", iterations)
                    if iterations == 50:
                        self.assertTrue(dense.converged, dense.message)
                    self.assertEqual(sparse.converged, dense.converged)
                    self.assertEqual(sparse.dof, dense.dof)
                    self.assertEqual(sparse.poses.keys(), dense.poses.keys())
                    for bid, pose in dense.poses.items():
                        for actual, expected in zip(sparse.poses[bid], pose):
                            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_switching_methods_preserves_model_and_drag_constraints(self):
        solver = KinematicSolver(*build_pendulum())
        self.addCleanup(solver.release)
        solver.prewarm()
        model = solver._model
        for method in ("sparse", "dense"):
            solver.set_linear_solver(method)
            report = solver.solve_assembly(analyze=True)
            self.assertTrue(report.converged)
            self.assertEqual(report.dof, 1)
            target = report.poses[1][0] + [0.02, 0.01, 0.0]
            drag = solver.solve_drag(1, target, pin_weight=1, analyze=False)
            self.assertTrue(drag.finite)
            self.assertIsNone(drag.dof)
            self.assertLess(drag.max_residual, 1e-6)
            self.assertIs(solver._model, model)
