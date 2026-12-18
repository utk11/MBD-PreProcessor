"""Face and edge selection properties in SI units."""

import unittest

from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

from core.geometry_utils import GeometryUtils


class GeometryExtractionTests(unittest.TestCase):
    def test_box_faces_and_edges(self):
        shape = BRepPrimAPI_MakeBox(100, 50, 30).Shape()
        faces = GeometryUtils.extract_faces(shape, unit_scale=0.001)
        edges = GeometryUtils.extract_edges(shape, unit_scale=0.001)
        self.assertEqual(len(faces), 6)
        self.assertAlmostEqual(sum(face.area for face in faces), 0.019)
        self.assertEqual({round(edge.length, 6) for edge in edges}, {0.1, 0.05, 0.03})
