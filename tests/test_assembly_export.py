"""Assembly exports preserve loads, physical properties and GUI settings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

from core.assembly_document import AssemblyDocument
from core.data_structures import Force, Frame, Torque
from core.force_elements import Bushing, SpringDamper, TorsionalSpringDamper, capture_element_markers
from export.exporter import AssemblyExporter
from main import MainWindow
from tests.kinematics_fixtures import GROUND_POSE, make_body, set_box_mass_props


class AssemblyExportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "assembly.json"
        self.ground = make_body(-1, [0, 0, 0])
        self.link = make_body(1, [1, 0, 0])
        set_box_mass_props(self.link, 1, 2, 3)

    def test_gui_exports_physics_and_local_markers(self):
        doc = AssemblyDocument()
        other = make_body(2, [0, 0, 0])
        set_box_mass_props(other, 1, 1, 1, density=2000)
        doc.replace_bodies([self.link, other])
        frame = Frame([1, 2, 0], name="tip")
        doc.add_force(Force("push", 1, frame, 15, [0, 2, 0]))
        doc.add_torque(Torque("drive", 1, frame, 7, [0, 0, -1]))
        for el in (
            SpringDamper("spring", -1, 1, Frame(), frame, 20, 3, 1.5, -2),
            TorsionalSpringDamper("hinge", -1, 1, frame, "-Y", 5, 2, 0.25),
            Bushing("bush", -1, 1, frame, [1]*3, [2]*3, [3]*3, [4]*3, [5, 6, 7]),
        ):
            capture_element_markers(el, GROUND_POSE, (self.link.local_frame.origin, np.eye(3)))
            doc.add_force_element(el)
        settings = {"default_density": 800, "gravity": [0, -9.81, 0]}
        window = SimpleNamespace(
            document=doc, bodies=doc.bodies, joints={}, created_frames={},
            ground_body=self.ground, unit_scale=0.001,
            sim_settings_dock=SimpleNamespace(get_settings=Mock(return_value=settings)),
        )
        with patch("main.QFileDialog.getSaveFileName", return_value=(str(self.path), "")), \
             patch("main.QMessageBox") as messages:
            MainWindow.export_assembly_json(window)
            messages.information.assert_called_once()
        data = json.loads(self.path.read_text())
        self.assertEqual(data["gravity_m_s2"], settings["gravity"])
        first, second = data["bodies"]
        self.assertEqual(first["mass_kg"], 4800)
        self.assertEqual(second["mass_kg"], 2000)
        np.testing.assert_allclose(first["inertia_kg_m2"], 800 * self.link.inertia_tensor)
        self.assertEqual(data["forces"][0]["direction"], [0, 1, 0])
        self.assertEqual(data["forces"][0]["frame"]["origin"], [1, 2, 0])
        self.assertEqual(data["torques"][0]["axis"], [0, 0, -1])
        elements = {el["type"]: el for el in data["force_elements"]}
        self.assertEqual(elements["tsda"]["marker2"]["origin"], [0, 2, 0])
        self.assertEqual(elements["tsda"]["preload"], -2)
        self.assertEqual(elements["rsda"]["free_angle"], 0.25)
        self.assertEqual(elements["bushing"]["preload_force"], [5, 6, 7])

    def test_original_call_signature_exports_empty_loads(self):
        self.assertTrue(AssemblyExporter.export_assembly_to_json(
            [self.link], {}, {}, self.ground, 1.0, str(self.path), False,
        ))
        data = json.loads(self.path.read_text())
        for key in ("forces", "torques", "force_elements"):
            self.assertEqual(data[key], [])

    def test_box_triangles_point_outward(self):
        self.link.shape = BRepPrimAPI_MakeBox(2, 4, 6).Shape()
        self.link.local_frame.origin = np.array([1., 2., 3.])
        self.assertTrue(AssemblyExporter.export_assembly_to_json(
            [self.link], {}, {}, self.ground, 1.0, str(self.path),
        ))
        mesh = self.path.parent / json.loads(self.path.read_text())["bodies"][0]["mesh_file"]
        lines = mesh.read_text().splitlines()
        vertices = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
        triangles = np.array([line.split()[1:] for line in lines if line.startswith("f ")], int)
        self.assertEqual(triangles.shape, (12, 3))
        for a, b, c in vertices[triangles - 1]:
            self.assertGreater(np.dot(np.cross(b - a, c - a), a), 0)

    def test_failed_mesh_preserves_previous_assembly(self):
        self.link.shape = BRepPrimAPI_MakeBox(1, 1, 1).Shape()
        other = make_body(2, [0, 0, 0])
        other.shape = self.link.shape
        self.path.write_text("prior assembly")
        meshes = self.path.parent / "meshes"
        meshes.mkdir()
        old = meshes / AssemblyExporter._get_mesh_filename(self.link)
        old.write_text("prior mesh")

        def write_mesh(shape, path, name, scale, body):
            Path(path).write_text("partial")
            return body is self.link

        with patch.object(AssemblyExporter, "_export_shape_to_obj", side_effect=write_mesh):
            self.assertFalse(AssemblyExporter.export_assembly_to_json(
                [self.link, other], {}, {}, self.ground, 1.0, str(self.path),
            ))
            self.assertFalse(AssemblyExporter.export_body_meshes_to_obj([other], str(meshes)))
        self.assertEqual(self.path.read_text(), "prior assembly")
        self.assertEqual(old.read_text(), "prior mesh")
        self.assertEqual(list(meshes.iterdir()), [old])
