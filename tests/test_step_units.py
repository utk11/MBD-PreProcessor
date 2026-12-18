"""STEP files in different declared units must import at the same physical size."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib

from core.step_parser import StepParser

MM_FILE = ROOT / "benchmarks" / "tricky" / "tricky_rig.step"
INCH_FILE = ROOT / "benchmarks" / "tricky" / "tricky_rig_inch.step"


def _extent_meters(path):
    shape, scale = StepParser.load_step_file(str(path))
    box = Bnd_Box()
    brepbndlib.Add(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [(x1 - x0) * scale, (y1 - y0) * scale, (z1 - z0) * scale], scale


@unittest.skipUnless(MM_FILE.exists() and INCH_FILE.exists(), "tricky rig STEP files not present")
class StepUnitTests(unittest.TestCase):
    def test_inch_file_matches_mm_file(self):
        mm_ext, _ = _extent_meters(MM_FILE)
        in_ext, _ = _extent_meters(INCH_FILE)
        for a, b in zip(mm_ext, in_ext):
            self.assertAlmostEqual(a, b, delta=1e-6)
        self.assertAlmostEqual(mm_ext[0], 0.910, delta=1e-6)  # base plate is 910 mm long


if __name__ == "__main__":
    unittest.main()
