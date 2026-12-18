"""Verify SI conversion of a generated 100 × 50 × 30 mm STEP box."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.physics_calculator import PhysicsCalculator
from core.step_parser import StepParser
from tests.create_test_step import write_box


class StepConversionTests(unittest.TestCase):
    def test_millimetre_box_volume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "box.step"
            write_box(path)
            shape, scale = StepParser.load_step_file(str(path))
        self.assertAlmostEqual(scale, 0.001)
        bodies = StepParser.extract_bodies_from_compound(shape)
        self.assertEqual(len(bodies), 1)
        PhysicsCalculator.calculate_volumes_for_bodies(bodies, scale)
        self.assertAlmostEqual(bodies[0].volume, 0.00015, delta=1e-9)
