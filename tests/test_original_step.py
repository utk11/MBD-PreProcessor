"""Import a real multi-body assembly from the repository."""

from pathlib import Path
import unittest

from core.physics_calculator import PhysicsCalculator
from core.step_parser import StepParser


class AssemblyStepTests(unittest.TestCase):
    def test_fourbar_volumes(self):
        path = Path(__file__).resolve().parents[1] / "Fourbar_linkage-Assembly.step"
        shape, scale = StepParser.load_step_file(str(path))
        bodies = StepParser.extract_bodies_from_compound(shape)
        self.assertEqual(len(bodies), 4)
        PhysicsCalculator.calculate_volumes_for_bodies(bodies, scale)
        for body in bodies:
            self.assertGreater(body.volume, 0)
