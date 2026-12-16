"""Unit tests for core.joint_suggester (synthetic descriptors + Fourbar STEP + hexapod speed)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.feature_descriptors import describe_face
from core.geometry_utils import GeometryUtils
from core.joint_suggester import suggest_joints
from core.step_parser import StepParser


def _cyl_face(index: int, center, axis_dir, radius: float, length: float, axis_loc=None):
    c = list(center)
    d = list(axis_dir)
    loc = list(axis_loc) if axis_loc is not None else c
    return {
        "face_index": index,
        "surface_type": "cylinder",
        "area_m2": 2.0 * math.pi * radius * length,
        "center_meters": c,
        "normal": [1.0, 0.0, 0.0],
        "radius_meters": radius,
        "axis_location_meters": loc,
        "axis_direction": d,
        "length_meters": length,
    }


def _sphere_face(index: int, center, radius: float):
    c = list(center)
    return {
        "face_index": index,
        "surface_type": "sphere",
        "area_m2": 2.0 * math.pi * radius * radius,
        "center_meters": c,
        "sphere_center_meters": c,
        "normal": [0.0, 0.0, 1.0],
        "radius_meters": radius,
    }


def _plane_face(index: int, center, normal, area: float = 0.01):
    return {
        "face_index": index,
        "surface_type": "plane",
        "area_m2": area,
        "center_meters": list(center),
        "normal": list(normal),
    }


class JointSuggesterSyntheticTests(unittest.TestCase):
    def test_pin_in_hole_revolute(self):
        bodies = [
            {"body_id": 1, "name": "LinkA", "faces": [_cyl_face(0, [0.0, 0.0, 0.0], [0, 0, 1], 0.01, 0.02)]},
            {"body_id": 2, "name": "LinkB", "faces": [_cyl_face(3, [0.0, 0.0, 0.002], [0, 0, -1], 0.0101, 0.02)]},
        ]
        suggs = suggest_joints(bodies)
        self.assertEqual(len(suggs), 1)
        s = suggs[0]
        self.assertEqual(s["joint_type"], "REVOLUTE")
        self.assertEqual((s["body1_id"], s["body2_id"]), (1, 2))
        self.assertEqual(s["feature1"], {"kind": "face", "body_id": 1, "index": 0})
        self.assertEqual(s["feature2"], {"kind": "face", "body_id": 2, "index": 3})
        self.assertGreater(s["confidence"], 0.8)

    def test_long_shaft_cylindrical(self):
        # Long overlap (0.20 m vs r=0.01 m -> ratio 20 > 4) with no axial stop planes -> CYLINDRICAL
        bodies = [
            {"body_id": 1, "name": "Sleeve", "faces": [_cyl_face(0, [0, 0, 0], [0, 0, 1], 0.01, 0.20)]},
            {"body_id": 2, "name": "Rod", "faces": [_cyl_face(1, [0, 0, 0], [0, 0, 1], 0.01, 0.25)]},
        ]
        suggs = suggest_joints(bodies)
        self.assertEqual(len(suggs), 1)
        self.assertEqual(suggs[0]["joint_type"], "CYLINDRICAL")

    def test_ball_in_socket_spherical(self):
        bodies = [
            {"body_id": 1, "name": "Ball", "faces": [_sphere_face(2, [0.1, 0.2, 0.3], 0.015)]},
            {"body_id": 2, "name": "Socket", "faces": [_sphere_face(5, [0.1, 0.2, 0.3001], 0.0151)]},
        ]
        suggs = suggest_joints(bodies)
        self.assertEqual(len(suggs), 1)
        self.assertEqual(suggs[0]["joint_type"], "SPHERICAL")
        self.assertGreater(suggs[0]["confidence"], 0.8)

    def test_stacked_plates_planar(self):
        bodies = [
            {"body_id": 1, "name": "Base", "faces": [_plane_face(0, [0.0, 0.0, 0.0], [0, 0, 1], area=0.04)]},
            {"body_id": 2, "name": "Slider", "faces": [_plane_face(4, [0.01, 0.0, 0.0], [0, 0, -1], area=0.01)]},
        ]
        suggs = suggest_joints(bodies)
        self.assertEqual(len(suggs), 1)
        self.assertEqual(suggs[0]["joint_type"], "PLANAR")
        self.assertLess(suggs[0]["confidence"], 0.7)
        self.assertGreaterEqual(suggs[0]["confidence"], 0.3)

    def test_negatives_offset_cylinders_and_same_body(self):
        bodies = [
            {
                "body_id": 1,
                "name": "Part1",
                "faces": [
                    _cyl_face(0, [0.0, 0.0, 0.0], [0, 0, 1], 0.01, 0.02),
                    # Coaxial cylinder on the SAME body must never match itself
                    _cyl_face(1, [0.0, 0.0, 0.0], [0, 0, 1], 0.01, 0.02),
                ],
            },
            {
                "body_id": 2,
                "name": "Part2",
                "faces": [
                    # Parallel but laterally offset by 50 mm
                    _cyl_face(0, [0.05, 0.0, 0.0], [0, 0, 1], 0.01, 0.02),
                    # Coaxial but zero axial overlap (separated along Z)
                    _cyl_face(1, [0.0, 0.0, 0.10], [0, 0, 1], 0.01, 0.02),
                ],
            },
        ]
        suggs = suggest_joints(bodies)
        self.assertEqual(suggs, [])

    def test_fourbar_step_finds_revolute_candidates(self):
        step_path = ROOT / "Fourbar_linkage-Assembly.step"
        self.assertTrue(step_path.is_file(), f"Missing {step_path}")
        shape, scale = StepParser.load_step_file(str(step_path))
        self.assertIsNotNone(shape)
        bodies = StepParser.extract_bodies_from_compound(shape)
        bodies_data = []
        for body in bodies:
            faces_props = GeometryUtils.extract_faces(body.shape, unit_scale=scale)
            bodies_data.append({
                "body_id": body.id,
                "name": body.name,
                "faces": [describe_face(fp) for fp in faces_props],
            })
        suggs = suggest_joints(bodies_data, min_confidence=0.3)
        rev = [s for s in suggs if s["joint_type"] == "REVOLUTE"]
        self.assertGreaterEqual(len(rev), 3, f"Expected revolute candidates in fourbar, got: {suggs}")
        for s in rev:
            self.assertNotEqual(s["body1_id"], s["body2_id"])

    def test_hexapod_performance_under_2s(self):
        step_path = ROOT / "benchmarks" / "hexapod_stack_36dof.step"
        if not step_path.is_file():
            self.skipTest("hexapod_stack_36dof.step not present")
        shape, scale = StepParser.load_step_file(str(step_path))
        self.assertIsNotNone(shape)
        bodies = StepParser.extract_bodies_from_compound(shape)
        from OCC.Core.Bnd import Bnd_Box
        from OCC.Core.BRepBndLib import brepbndlib

        bodies_data = []
        for body in bodies:
            faces_props = GeometryUtils.extract_faces(body.shape, unit_scale=scale)
            entry = {
                "body_id": body.id,
                "name": body.name,
                "faces": [describe_face(fp) for fp in faces_props],
            }
            box = Bnd_Box()
            brepbndlib.Add(body.shape, box)
            if not box.IsVoid():
                xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
                entry["bbox_min"] = [xmin * scale, ymin * scale, zmin * scale]
                entry["bbox_max"] = [xmax * scale, ymax * scale, zmax * scale]
            bodies_data.append(entry)

        t0 = time.perf_counter()
        suggs = suggest_joints(bodies_data, min_confidence=0.3)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0, f"suggest_joints took {elapsed:.3f}s on hexapod (limit 2.0s)")
        self.assertIsInstance(suggs, list)


if __name__ == "__main__":
    unittest.main()
