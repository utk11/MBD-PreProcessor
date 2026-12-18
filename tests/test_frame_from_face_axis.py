"""Frames built from cylindrical faces must put Z on the cylinder axis (not the radial normal)."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Sphere
from OCC.Core.TopoDS import topods

from core.geometry_utils import FaceProperties, GeometryUtils


def _face_of_type(shape, stype):
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        if BRepAdaptor_Surface(face, True).GetType() == stype:
            return face
        exp.Next()
    raise AssertionError("face type not found")


class FrameFromFaceAxisTests(unittest.TestCase):
    def test_cylinder_frame_z_is_axis_and_origin_on_axis(self):
        # Cylinder of radius 2.5 along -Z at (10, 20, 0), height 5 (model units = mm, scale 1e-3)
        ax = gp_Ax2(gp_Pnt(10.0, 20.0, 0.0), gp_Dir(0.0, 0.0, -1.0))
        shape = BRepPrimAPI_MakeCylinder(ax, 2.5, 5.0).Shape()
        fp = FaceProperties(_face_of_type(shape, GeomAbs_Cylinder), 0, unit_scale=1e-3)
        frame = GeometryUtils.frame_from_face(fp, name="cyl")
        z = np.asarray(frame.rotation_matrix)[:, 2]
        np.testing.assert_allclose(z, [0.0, 0.0, 1.0], atol=1e-9)  # canonical sign
        np.testing.assert_allclose(np.asarray(frame.origin)[:2], [0.010, 0.020], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(frame.rotation_matrix)), 1.0, places=9)

    def test_pin_and_hole_get_parallel_axes(self):
        a = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2.5, 5.0).Shape()
        b = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 5), gp_Dir(0, 0, -1)), 2.5, 5.0).Shape()
        fa = GeometryUtils.frame_from_face(FaceProperties(_face_of_type(a, GeomAbs_Cylinder), 0, 1e-3))
        fb = GeometryUtils.frame_from_face(FaceProperties(_face_of_type(b, GeomAbs_Cylinder), 0, 1e-3))
        za = np.asarray(fa.rotation_matrix)[:, 2]
        zb = np.asarray(fb.rotation_matrix)[:, 2]
        self.assertAlmostEqual(float(np.dot(za, zb)), 1.0, places=9)

    def test_sphere_frame_origin_is_center(self):
        shape = BRepPrimAPI_MakeSphere(gp_Pnt(1.0, 2.0, 3.0), 4.0).Shape()
        fp = FaceProperties(_face_of_type(shape, GeomAbs_Sphere), 0, unit_scale=1e-3)
        frame = GeometryUtils.frame_from_face(fp, name="sph")
        np.testing.assert_allclose(frame.origin, [0.001, 0.002, 0.003], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
