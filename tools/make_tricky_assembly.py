#!/usr/bin/env python3
"""Generate a deliberately tricky STEP test assembly for MBD-PreProcessor joint creation.

Writes:
  - benchmarks/tricky/tricky_rig.step       (length unit: mm)
  - benchmarks/tricky/tricky_rig_inch.step  (same geometry, length unit: inch)
  - benchmarks/tricky/answer_key.json       (expected joints, features, adjustments, DOFs)

Uses OpenCASCADE XCAF (XCAFDoc_DocumentTool + STEPCAFControl_Writer) so the
exported STEP files have a genuine assembly hierarchy with named parts, a
nested sub-assembly instanced twice, and TopLoc_Location placements.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPCAFControl import STEPCAFControl_Writer
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Controller
from OCC.Core.TDataStd import TDataStd_Name
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "tricky"


# ---------------------------------------------------------------------------
# Geometry helpers (all dimensions in mm)
# ---------------------------------------------------------------------------

def make_box(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(
        gp_Pnt(xmin, ymin, zmin),
        gp_Pnt(xmax, ymax, zmax),
    ).Shape()


def make_cylinder(
    origin: Tuple[float, float, float],
    direction: Tuple[float, float, float],
    radius: float,
    length: float,
) -> TopoDS_Shape:
    ax2 = gp_Ax2(gp_Pnt(*origin), gp_Dir(*direction))
    return BRepPrimAPI_MakeCylinder(ax2, radius, length).Shape()


def make_sphere(center: Tuple[float, float, float], radius: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeSphere(gp_Pnt(*center), radius).Shape()


def cut(base: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
    op = BRepAlgoAPI_Cut(base, tool)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("BRepAlgoAPI_Cut failed")
    return op.Shape()


def fuse(a: TopoDS_Shape, b: TopoDS_Shape) -> TopoDS_Shape:
    op = BRepAlgoAPI_Fuse(a, b)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("BRepAlgoAPI_Fuse failed")
    return op.Shape()


def trsf_translate(dx: float, dy: float, dz: float) -> gp_Trsf:
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dy, dz))
    return t


def trsf_place_rot_z(dx: float, dy: float, dz: float, angle_deg: float) -> gp_Trsf:
    """Return transform: first rotate about world Z by angle_deg, then translate by (dx, dy, dz)."""
    t_rot = gp_Trsf()
    t_rot.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), math.radians(angle_deg))
    t_tr = trsf_translate(dx, dy, dz)
    t_tr.Multiply(t_rot)
    return t_tr


# ---------------------------------------------------------------------------
# Station builders (each returns local shapes; placed via TopLoc_Location)
# ---------------------------------------------------------------------------

def build_s1_long_pin() -> Dict[str, TopoDS_Shape]:
    """S1: Long pin (Ø5 x 20 mm) through thin 5 mm plate with Ø5 hole along +Y.

    Hole face centroid: (0, 0, 20).
    Pin cylindrical face centroid: (0, 7.5, 20).
    Axial separation = 7.5 mm -> expects axial_shift.
    """
    plate_blank = make_box(-20.0, 20.0, -2.5, 2.5, 0.0, 40.0)
    hole_tool = make_cylinder((0.0, -4.0, 20.0), (0.0, 1.0, 0.0), 2.5, 8.0)
    plate = cut(plate_blank, hole_tool)

    # Pin starts flush with plate back face (y = -2.5) and extends 20 mm to y = +17.5
    pin = make_cylinder((0.0, -2.5, 20.0), (0.0, 1.0, 0.0), 2.5, 20.0)
    return {"S1_plate": plate, "S1_pin": pin}


def build_s2_half_bore() -> Dict[str, TopoDS_Shape]:
    """S2: Clevis with 180-deg partial cylindrical bore around a full Ø10 pin along +Y.

    Block top is at Z = 20 and cylinder axis is at Z = 20 -> exact 180° half-bore.
    Partial cylinder centroid is off-axis by 2*r/pi = 3.183 mm.
    Overlap = 16 mm, r = 5 mm (overlap/r = 3.2 <= 4.0 -> REVOLUTE).
    """
    block = make_box(-20.0, 20.0, -8.0, 8.0, 0.0, 20.0)
    bore_tool = make_cylinder((0.0, -10.0, 20.0), (0.0, 1.0, 0.0), 5.0, 20.0)
    clevis = cut(block, bore_tool)

    pin = make_cylinder((0.0, -10.0, 20.0), (0.0, 1.0, 0.0), 5.0, 20.0)
    return {"S2_clevis": clevis, "S2_pin": pin}


def build_s3_spline_cylinder() -> Dict[str, TopoDS_Shape]:
    """S3: Pin converted to NURBS/BSpline (BRepBuilderAPI_NurbsConvert) in a normal Ø10 hole."""
    block = make_box(-20.0, 20.0, -8.0, 8.0, 0.0, 40.0)
    hole_tool = make_cylinder((0.0, -10.0, 20.0), (0.0, 1.0, 0.0), 5.0, 20.0)
    s3_block = cut(block, hole_tool)

    pin_analytical = make_cylinder((0.0, -10.0, 20.0), (0.0, 1.0, 0.0), 5.0, 20.0)
    nurbs_conv = BRepBuilderAPI_NurbsConvert(pin_analytical, True)
    pin_bspline = nurbs_conv.Shape()
    return {"S3_block": s3_block, "S3_pin": pin_bspline}


def build_s4_slider_on_rail() -> Dict[str, TopoDS_Shape]:
    """S4: Inverted-U slider block riding on a rectangular rail along world Y.

    Top/underside opposing planes at Z = 15 plus left/right guide faces at X = ±15.
    """
    rail = make_box(-15.0, 15.0, -50.0, 50.0, 0.0, 15.0)

    slider_outer = make_box(-25.0, 25.0, -15.0, 15.0, 5.0, 30.0)
    slider_slot = make_box(-15.0, 15.0, -17.0, 17.0, 3.0, 15.0)
    slider = cut(slider_outer, slider_slot)
    return {"S4_rail": rail, "S4_slider": slider}


def build_s5_ball_joint() -> Dict[str, TopoDS_Shape]:
    """S5: Ø10 sphere in a spherical socket (block minus sphere, opening on top)."""
    block = make_box(-15.0, 15.0, -15.0, 15.0, 0.0, 22.0)
    cavity = make_sphere((0.0, 0.0, 20.0), 5.0)
    socket = cut(block, cavity)

    ball_sphere = make_sphere((0.0, 0.0, 20.0), 5.0)
    stem = make_cylinder((0.0, 0.0, 24.0), (0.0, 0.0, 1.0), 2.0, 14.0)
    ball = fuse(ball_sphere, stem)
    return {"S5_socket": socket, "S5_ball": ball}


def build_s6_diagonal_hinge() -> Dict[str, TopoDS_Shape]:
    """S6: Pin and hole with axis along local X; placed rotated +45° about Z so axis = (1,1,0)/√2."""
    # Build aligned with local +X, then instance placement rotates +45° about Z.
    block = make_box(-8.0, 8.0, -15.0, 15.0, 0.0, 35.0)
    hole_tool = make_cylinder((-10.0, 0.0, 20.0), (1.0, 0.0, 0.0), 5.0, 20.0)
    s6_block = cut(block, hole_tool)

    pin = make_cylinder((-11.0, 0.0, 20.0), (1.0, 0.0, 0.0), 5.0, 22.0)
    return {"S6_block": s6_block, "S6_pin": pin}


def build_s7_near_x() -> Dict[str, TopoDS_Shape]:
    """S7: Two blocks bolted face to face + integral pin/hole along local X; placed rotated +5° about Z.

    cos(5°) = 0.99619 > 0.99 -> triggers the world-X projection threshold in frame_from_face.
    """
    block_a_blank = make_box(-20.0, 0.0, -15.0, 15.0, 0.0, 35.0)
    hole_tool = make_cylinder((-12.0, 0.0, 17.5), (1.0, 0.0, 0.0), 4.0, 14.0)
    block_a = cut(block_a_blank, hole_tool)

    # Block B sits at Z in [2, 35] so only Block A contacts Base_plate; mating face at X = 0.
    block_b_body = make_box(0.0, 20.0, -15.0, 15.0, 2.0, 35.0)
    locating_pin = make_cylinder((-12.0, 0.0, 17.5), (1.0, 0.0, 0.0), 4.0, 13.0)
    block_b = fuse(block_b_body, locating_pin)
    return {"S7_blockA": block_a, "S7_blockB": block_b}


def build_s8_distance_rod() -> Dict[str, TopoDS_Shape]:
    """S8: Two parts with spherical eyelets 80 mm apart (centers at X = -40 and X = +40, Z = 20)."""
    def make_eyelet(cx: float, z_bot: float) -> TopoDS_Shape:
        pedestal = make_box(cx - 8.0, cx + 8.0, -8.0, 8.0, z_bot, 15.0)
        sphere = make_sphere((cx, 0.0, 20.0), 6.0)
        return fuse(pedestal, sphere)

    eyelet_a = make_eyelet(-40.0, 0.0)
    eyelet_b = make_eyelet(40.0, 2.0)
    return {"S8_eyeletA": eyelet_a, "S8_eyeletB": eyelet_b}


def build_s9_hinge_subasm_parts() -> Dict[str, TopoDS_Shape]:
    """S9: Two-link hinge sub-assembly (local hinge axis along +X, r = 3 mm, overlap = 10 mm)."""
    link_a_blank = make_box(-5.0, 5.0, -18.0, 6.0, 0.0, 16.0)
    hole_tool = make_cylinder((-7.0, 0.0, 10.0), (1.0, 0.0, 0.0), 3.0, 14.0)
    link_a = cut(link_a_blank, hole_tool)

    pin = make_cylinder((-5.0, 0.0, 10.0), (1.0, 0.0, 0.0), 3.0, 11.0)
    arm = make_box(5.0, 11.0, -6.0, 18.0, 4.0, 16.0)
    link_b = fuse(pin, arm)
    return {"S9_linkA": link_a, "S9_linkB": link_b}


def build_s10a_clearance() -> Dict[str, TopoDS_Shape]:
    """S10a: Pin r = 2.50 mm in hole r = 2.55 mm (2% clearance) along +Y."""
    block_blank = make_box(-15.0, 15.0, -5.0, 5.0, 0.0, 30.0)
    hole_tool = make_cylinder((0.0, -7.0, 15.0), (0.0, 1.0, 0.0), 2.55, 14.0)
    block = cut(block_blank, hole_tool)

    pin = make_cylinder((0.0, -7.0, 15.0), (0.0, 1.0, 0.0), 2.50, 14.0)
    return {"S10a_block": block, "S10a_pin": pin}


def build_s10b_misassembly() -> Dict[str, TopoDS_Shape]:
    """S10b: Pin r = 2.50 mm offset 0.3 mm sideways (+X) from hole axis, plus 5 mm axial offset."""
    block_blank = make_box(-15.0, 15.0, -5.0, 5.0, 0.0, 30.0)
    hole_tool = make_cylinder((0.0, -7.0, 15.0), (0.0, 1.0, 0.0), 2.50, 14.0)
    block = cut(block_blank, hole_tool)

    # Pin axis shifted +0.3 mm in X; spans Y in [-5, +15] (centroid at Y = +5 vs hole centroid at Y = 0)
    pin = make_cylinder((0.3, -5.0, 15.0), (0.0, 1.0, 0.0), 2.50, 20.0)
    return {"S10b_block": block, "S10b_pin": pin}


def build_s11_opposing_planes() -> Dict[str, TopoDS_Shape]:
    """S11: Two plates glued face to face at Z = 10 (antiparallel outward normals +Z / -Z)."""
    plate_a = make_box(-20.0, 20.0, -20.0, 20.0, 0.0, 10.0)
    plate_b = make_box(-20.0, 20.0, -20.0, 20.0, 10.0, 20.0)
    return {"S11_plateA": plate_a, "S11_plateB": plate_b}


# ---------------------------------------------------------------------------
# XCAF assembly construction & STEP export
# ---------------------------------------------------------------------------

def _add_named_part(shape_tool, name: str, shape: TopoDS_Shape):
    label = shape_tool.AddShape(shape, False)
    TDataStd_Name.Set(label, name)
    return label


def _add_component(shape_tool, parent_label, child_label, trsf: gp_Trsf, inst_name: str):
    comp = shape_tool.AddComponent(parent_label, child_label, TopLoc_Location(trsf))
    TDataStd_Name.Set(comp, inst_name)
    return comp


def build_xcaf_document() -> TDocStd_Document:
    doc = TDocStd_Document("MDTV-XCAF")
    st = XCAFDoc_DocumentTool.ShapeTool(doc.Main())

    root = st.NewShape()
    TDataStd_Name.Set(root, "TrickyRig")

    # Ground base plate: X in [0, 910], Y in [0, 360], Z in [-10, 0]
    base_shape = make_box(0.0, 910.0, 0.0, 360.0, -10.0, 0.0)
    base_part = _add_named_part(st, "Base_plate", base_shape)
    _add_component(st, root, base_part, gp_Trsf(), "Base_plate")

    # Helper to place a station's parts at (x, y, z) with optional rotation about Z
    def place_station(parts: Dict[str, TopoDS_Shape], x: float, y: float, z: float = 0.0, rot_z_deg: float = 0.0):
        trsf = trsf_place_rot_z(x, y, z, rot_z_deg)
        for name, shape in parts.items():
            part_lbl = _add_named_part(st, name, shape)
            _add_component(st, root, part_lbl, trsf, name)

    # Row 1 (Y = 90)
    place_station(build_s1_long_pin(), 80.0, 90.0)
    place_station(build_s2_half_bore(), 230.0, 90.0)
    place_station(build_s3_spline_cylinder(), 380.0, 90.0)
    place_station(build_s4_slider_on_rail(), 530.0, 90.0)
    place_station(build_s5_ball_joint(), 680.0, 90.0)
    place_station(build_s6_diagonal_hinge(), 830.0, 90.0, rot_z_deg=45.0)

    # Row 2 (Y = 270)
    place_station(build_s7_near_x(), 80.0, 270.0, rot_z_deg=5.0)
    place_station(build_s8_distance_rod(), 230.0, 270.0)

    # Station 9: Nested sub-assembly instanced TWICE at different placements
    s9_subasm = st.NewShape()
    TDataStd_Name.Set(s9_subasm, "S9_hinge_subasm")
    s9_parts = build_s9_hinge_subasm_parts()
    for name, shape in s9_parts.items():
        part_lbl = _add_named_part(st, name, shape)
        _add_component(st, s9_subasm, part_lbl, gp_Trsf(), name)

    _add_component(st, root, s9_subasm, trsf_place_rot_z(365.0, 270.0, 0.0, 0.0), "S9_inst1")
    _add_component(st, root, s9_subasm, trsf_place_rot_z(435.0, 270.0, 0.0, 90.0), "S9_inst2")

    # Station 10 (a: clearance, b: misassembly)
    place_station(build_s10a_clearance(), 550.0, 270.0)
    place_station(build_s10b_misassembly(), 630.0, 270.0)

    # Station 11
    place_station(build_s11_opposing_planes(), 780.0, 270.0)

    st.UpdateAssemblies()
    return doc


def write_step_xcaf(doc: TDocStd_Document, filepath: Path, unit_code: str) -> None:
    """Write XCAF document to STEP with the requested OCCT length unit ('MM' or 'INCH')."""
    STEPControl_Controller.Init()
    if not Interface_Static.SetCVal("xstep.cascade.unit", "MM"):
        raise RuntimeError("Failed to set xstep.cascade.unit=MM")
    if not Interface_Static.SetCVal("write.step.unit", unit_code):
        raise RuntimeError(f"Failed to set write.step.unit={unit_code}")
    Interface_Static.SetCVal("write.step.schema", "AP214")

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetPropsMode(True)
    if not writer.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError(f"STEPCAFControl_Writer.Transfer failed for {filepath}")
    status = writer.Write(str(filepath))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAFControl_Writer.Write failed for {filepath} (status={status})")


# ---------------------------------------------------------------------------
# Answer key
# ---------------------------------------------------------------------------

def build_answer_key() -> dict:
    return {
        "assembly_name": "TrickyRig",
        "files": {
            "mm": "benchmarks/tricky/tricky_rig.step",
            "inch": "benchmarks/tricky/tricky_rig_inch.step",
        },
        "base_plate": {
            "part_name": "Base_plate",
            "bounds_mm": {"x": [0.0, 910.0], "y": [0.0, 360.0], "z": [-10.0, 0.0]},
            "role": "Grounded reference base plate supporting all stations.",
        },
        "total_solid_bodies": 27,
        "stations": [
            {
                "station": 1,
                "id": "S1",
                "name": "Long pin through thin plate",
                "location_mm": [80.0, 90.0, 0.0],
                "parts": ["S1_plate", "S1_pin"],
                "grounded_part": "S1_plate (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "feature_pairs": [
                    {
                        "part1": "S1_plate",
                        "feature1": "cylindrical bore (Ø5 mm, length 5 mm, axis +Y) of S1_plate",
                        "part2": "S1_pin",
                        "feature2": "outer cylindrical surface (Ø5 mm, length 20 mm, axis +Y) of S1_pin",
                    }
                ],
                "expected_adjustments": ["axial_shift"],
                "expected_dof": 1,
                "pitfall": "Pin and hole face centroids are 7.5 mm apart along the axis; requires axial_shift.",
            },
            {
                "station": 2,
                "id": "S2",
                "name": "Half-bore clevis",
                "location_mm": [230.0, 90.0, 0.0],
                "parts": ["S2_clevis", "S2_pin"],
                "grounded_part": "S2_clevis (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "feature_pairs": [
                    {
                        "part1": "S2_clevis",
                        "feature1": "180-degree partial cylindrical bore (Ø10 mm, axis +Y) of S2_clevis",
                        "part2": "S2_pin",
                        "feature2": "full outer cylindrical surface (Ø10 mm, axis +Y) of S2_pin",
                    }
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 1,
                "pitfall": "Partial-cylinder face area centroid is off-axis by 2r/pi (~3.18 mm); frame origin must project onto axis.",
            },
            {
                "station": 3,
                "id": "S3",
                "name": "Spline cylinder pin",
                "location_mm": [380.0, 90.0, 0.0],
                "parts": ["S3_block", "S3_pin"],
                "grounded_part": "S3_block (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "feature_pairs": [
                    {
                        "part1": "S3_block",
                        "feature1": "analytical cylindrical bore (Ø10 mm, axis +Y) of S3_block",
                        "part2": "S3_pin",
                        "feature2": "BSpline-converted cylindrical surface (Ø10 mm, axis +Y) of S3_pin",
                    }
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 1,
                "pitfall": "Pin cylindrical face is stored as a BSpline (BRepBuilderAPI_NurbsConvert); tests canonical cylinder recognition.",
            },
            {
                "station": 4,
                "id": "S4",
                "name": "Slider on rail",
                "location_mm": [530.0, 90.0, 0.0],
                "parts": ["S4_rail", "S4_slider"],
                "grounded_part": "S4_rail (bolted to Base_plate)",
                "expected_joint_type": "PRISMATIC",
                "alternative_contact_type": "PLANAR",
                "rail_axis": [0.0, 1.0, 0.0],
                "feature_pairs": [
                    {
                        "part1": "S4_rail",
                        "feature1": "top planar face (Z=15 mm, normal +Z) of S4_rail",
                        "part2": "S4_slider",
                        "feature2": "inner underside planar face (Z=15 mm, normal -Z) of S4_slider",
                    },
                    {
                        "part1": "S4_rail",
                        "feature1": "left/right guide planar faces (X=±15 mm local) of S4_rail",
                        "part2": "S4_slider",
                        "feature2": "inner left/right slot planar faces of S4_slider",
                    },
                ],
                "expected_adjustments": ["flip_z"],
                "expected_dof": 1,
                "pitfall": "Opposing planes in contact (top + sides) defining a PRISMATIC slide along world Y (suggester only emits PLANAR for opposing planes).",
            },
            {
                "station": 5,
                "id": "S5",
                "name": "Ball joint",
                "location_mm": [680.0, 90.0, 0.0],
                "parts": ["S5_socket", "S5_ball"],
                "grounded_part": "S5_socket (bolted to Base_plate)",
                "expected_joint_type": "SPHERICAL",
                "feature_pairs": [
                    {
                        "part1": "S5_socket",
                        "feature1": "internal spherical socket cavity (Ø10 mm, open on top) of S5_socket",
                        "part2": "S5_ball",
                        "feature2": "external spherical surface (Ø10 mm) of S5_ball",
                    }
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 3,
                "pitfall": "Concentric spherical cavity (trimmed by top opening) and ball-stud sphere.",
            },
            {
                "station": 6,
                "id": "S6",
                "name": "Diagonal hinge (45-deg axis)",
                "location_mm": [830.0, 90.0, 0.0],
                "parts": ["S6_block", "S6_pin"],
                "grounded_part": "S6_block (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "axis_direction": [math.sqrt(0.5), math.sqrt(0.5), 0.0],
                "feature_pairs": [
                    {
                        "part1": "S6_block",
                        "feature1": "cylindrical bore (Ø10 mm, axis (1,1,0)/sqrt(2)) of S6_block",
                        "part2": "S6_pin",
                        "feature2": "outer cylindrical surface (Ø10 mm, axis (1,1,0)/sqrt(2)) of S6_pin",
                    }
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 1,
                "pitfall": "Axis along (1,1,0)/sqrt(2) hits exact 45-deg canonical sign-rule tie (|dx| == |dy|).",
            },
            {
                "station": 7,
                "id": "S7",
                "name": "Near-X bolted blocks with locating pin",
                "location_mm": [80.0, 270.0, 0.0],
                "parts": ["S7_blockA", "S7_blockB"],
                "grounded_part": "S7_blockA (bolted to Base_plate)",
                "expected_joint_type": "FIXED",
                "axis_direction": [math.cos(math.radians(5.0)), math.sin(math.radians(5.0)), 0.0],
                "feature_pairs": [
                    {
                        "part1": "S7_blockA",
                        "feature1": "mating planar face (normal 5 deg from +X) of S7_blockA",
                        "part2": "S7_blockB",
                        "feature2": "opposing mating planar face (normal 5 deg from -X) of S7_blockB",
                    },
                    {
                        "part1": "S7_blockA",
                        "feature1": "locating cylindrical hole (Ø8 mm, axis 5 deg from +X) of S7_blockA",
                        "part2": "S7_blockB",
                        "feature2": "integral locating cylindrical pin (Ø8 mm, axis 5 deg from +X) of S7_blockB",
                    },
                ],
                "expected_adjustments": ["flip_z"],
                "expected_dof": 0,
                "pitfall": "Contact normal and pin axis are 5 deg from world X (cos(5°)=0.9962 > 0.99), crossing the world-X projection threshold in frame_from_face.",
            },
            {
                "station": 8,
                "id": "S8",
                "name": "Distance rod (eyelets only)",
                "location_mm": [230.0, 270.0, 0.0],
                "parts": ["S8_eyeletA", "S8_eyeletB"],
                "grounded_part": "S8_eyeletA (bolted to Base_plate)",
                "expected_joint_type": "DISTANCE",
                "expected_length_mm": 80.0,
                "feature_pairs": [
                    {
                        "part1": "S8_eyeletA",
                        "feature1": "spherical eyelet surface (Ø12 mm, center at X=190, Y=270, Z=20 mm) of S8_eyeletA",
                        "part2": "S8_eyeletB",
                        "feature2": "spherical eyelet surface (Ø12 mm, center at X=270, Y=270, Z=20 mm) of S8_eyeletB",
                    }
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 5,
                "pitfall": "Non-touching spherical eyelets 80 mm apart with no physical rod; tests DISTANCE joint (L=80 mm) and expected suggester miss.",
            },
            {
                "station": 9,
                "id": "S9",
                "name": "Nested sub-assembly instanced twice",
                "sub_assembly": "S9_hinge_subasm",
                "instances": [
                    {
                        "instance_name": "S9_inst1",
                        "location_mm": [365.0, 270.0, 0.0],
                        "rotation_z_deg": 0.0,
                        "hinge_axis": [1.0, 0.0, 0.0],
                        "parts": ["S9_inst1/S9_linkA", "S9_inst1/S9_linkB"],
                        "grounded_part": "S9_inst1/S9_linkA (bolted to Base_plate)",
                        "expected_joint_type": "REVOLUTE",
                        "expected_dof": 1,
                    },
                    {
                        "instance_name": "S9_inst2",
                        "location_mm": [435.0, 270.0, 0.0],
                        "rotation_z_deg": 90.0,
                        "hinge_axis": [0.0, 1.0, 0.0],
                        "parts": ["S9_inst2/S9_linkA", "S9_inst2/S9_linkB"],
                        "grounded_part": "S9_inst2/S9_linkA (bolted to Base_plate)",
                        "expected_joint_type": "REVOLUTE",
                        "expected_dof": 1,
                    },
                ],
                "parts": ["S9_linkA (x2)", "S9_linkB (x2)"],
                "grounded_part": "S9_linkA in each instance (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "feature_pairs": [
                    {
                        "part1": "S9_inst1/S9_linkA",
                        "feature1": "cylindrical bore (Ø6 mm, axis +X) of S9_linkA (instance 1)",
                        "part2": "S9_inst1/S9_linkB",
                        "feature2": "integral cylindrical pin (Ø6 mm, axis +X) of S9_linkB (instance 1)",
                    },
                    {
                        "part1": "S9_inst2/S9_linkA",
                        "feature1": "cylindrical bore (Ø6 mm, axis +Y) of S9_linkA (instance 2, rotated 90 deg about Z)",
                        "part2": "S9_inst2/S9_linkB",
                        "feature2": "integral cylindrical pin (Ø6 mm, axis +Y) of S9_linkB (instance 2, rotated 90 deg about Z)",
                    },
                ],
                "expected_adjustments": ["none"],
                "expected_dof": 2,
                "pitfall": "Shared XCAF sub-assembly geometry instanced twice with distinct TopLoc_Location transforms (0 deg and 90 deg about Z).",
            },
            {
                "station": 10,
                "id": "S10",
                "name": "Clearance + misassembly",
                "sub_stations": [
                    {
                        "id": "S10a",
                        "name": "2% radial clearance",
                        "location_mm": [550.0, 270.0, 0.0],
                        "parts": ["S10a_block", "S10a_pin"],
                        "grounded_part": "S10a_block (bolted to Base_plate)",
                        "expected_joint_type": "REVOLUTE",
                        "feature_pairs": [
                            {
                                "part1": "S10a_block",
                                "feature1": "cylindrical bore (r=2.55 mm, axis +Y) of S10a_block",
                                "part2": "S10a_pin",
                                "feature2": "outer cylindrical surface (r=2.50 mm, axis +Y) of S10a_pin",
                            }
                        ],
                        "expected_adjustments": ["none"],
                        "expected_dof": 1,
                        "pitfall": "2% radial clearance (r=2.50 in r=2.55 hole).",
                    },
                    {
                        "id": "S10b",
                        "name": "0.3 mm sideways misassembly",
                        "location_mm": [630.0, 270.0, 0.0],
                        "parts": ["S10b_block", "S10b_pin"],
                        "grounded_part": "S10b_block (bolted to Base_plate)",
                        "expected_joint_type": "REVOLUTE",
                        "feature_pairs": [
                            {
                                "part1": "S10b_block",
                                "feature1": "cylindrical bore (r=2.50 mm, axis +Y at X=630.0) of S10b_block",
                                "part2": "S10b_pin",
                                "feature2": "outer cylindrical surface (r=2.50 mm, axis +Y at X=630.3, axial offset +5 mm) of S10b_pin",
                            }
                        ],
                        "expected_adjustments": ["none"],
                        "expected_dof": 1,
                        "pitfall": "Pin axis is offset 0.3 mm sideways from hole axis (non-collinear) plus 5 mm axially; should NOT receive axial_shift (solver must pull it in). Note: full-rig model_size (~1 m) makes default 1e-3*model_size line_tol = 1 mm unless a tighter tol is used.",
                    },
                ],
                "parts": ["S10a_block", "S10a_pin", "S10b_block", "S10b_pin"],
                "grounded_part": "S10a_block and S10b_block (bolted to Base_plate)",
                "expected_joint_type": "REVOLUTE",
                "expected_adjustments": ["none"],
                "expected_dof": 2,
            },
            {
                "station": 11,
                "id": "S11",
                "name": "Opposing-plane FIXED",
                "location_mm": [780.0, 270.0, 0.0],
                "parts": ["S11_plateA", "S11_plateB"],
                "grounded_part": "S11_plateA (bolted to Base_plate)",
                "expected_joint_type": "FIXED",
                "feature_pairs": [
                    {
                        "part1": "S11_plateA",
                        "feature1": "top planar face (Z=10 mm, outward normal +Z) of S11_plateA",
                        "part2": "S11_plateB",
                        "feature2": "bottom planar face (Z=10 mm, outward normal -Z) of S11_plateB",
                    }
                ],
                "expected_adjustments": ["flip_z"],
                "expected_dof": 0,
                "pitfall": "Two plates glued face-to-face with antiparallel outward normals (+Z vs -Z); requires flip_z.",
            },
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = build_xcaf_document()

    mm_path = OUT_DIR / "tricky_rig.step"
    inch_path = OUT_DIR / "tricky_rig_inch.step"
    key_path = OUT_DIR / "answer_key.json"

    write_step_xcaf(doc, mm_path, "MM")
    write_step_xcaf(doc, inch_path, "INCH")

    answer_key = build_answer_key()
    key_path.write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {mm_path} ({mm_path.stat().st_size} bytes)")
    print(f"Wrote {inch_path} ({inch_path.stat().st_size} bytes)")
    print(f"Wrote {key_path} ({key_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
