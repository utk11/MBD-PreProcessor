"""Shared CAD feature descriptor helpers (meters) for faces, edges, and vertices."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from core.transforms import body_world_pose, reference_pose


def reference_to_world_transform(body) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(delta_origin, delta_rotation)`` mapping body reference geometry to world coords."""
    if body is None:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    origin, rotation = body_world_pose(body)
    ref_origin, ref_rotation = reference_pose(body)
    delta_rotation = rotation @ ref_rotation.T
    delta_origin = origin - delta_rotation @ ref_origin
    return np.asarray(delta_origin, dtype=float), np.asarray(delta_rotation, dtype=float)


def _xf_point(pt, delta_origin: np.ndarray, delta_rotation: np.ndarray) -> list[float]:
    p = np.asarray(pt, dtype=float)
    return (delta_origin + delta_rotation @ p).tolist()


def _xf_vec(vec, delta_rotation: np.ndarray) -> list[float]:
    v = np.asarray(vec, dtype=float)
    out = delta_rotation @ v
    n = float(np.linalg.norm(out))
    if n > 1e-12:
        out = out / n
    return out.tolist()


def _shape_bbox_meters(shape, unit_scale: float) -> Optional[Tuple[list[float], list[float]]]:
    try:
        from OCC.Core.Bnd import Bnd_Box
        from OCC.Core.BRepBndLib import brepbndlib

        box = Bnd_Box()
        brepbndlib.Add(shape, box)
        if box.IsVoid():
            return None
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
        s = float(unit_scale)
        return [xmin * s, ymin * s, zmin * s], [xmax * s, ymax * s, zmax * s]
    except Exception:
        return None


def _transform_bbox(
    bmin: list[float], bmax: list[float], delta_origin: np.ndarray, delta_rotation: np.ndarray
) -> Tuple[list[float], list[float]]:
    xs = (bmin[0], bmax[0])
    ys = (bmin[1], bmax[1])
    zs = (bmin[2], bmax[2])
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
    world_corners = (delta_rotation @ corners.T).T + delta_origin
    return world_corners.min(axis=0).tolist(), world_corners.max(axis=0).tolist()


def describe_face(face_props, body=None, include_bbox: bool = False) -> Dict:
    """Return a JSON-safe geometric descriptor dict for a ``FaceProperties`` in meters.

    When ``body`` is provided, points and vectors are transformed from body
    reference geometry into the body's current world pose.
    """
    from OCC.Core.GeomAbs import GeomAbs_Cylinder
    from core.geometry_utils import recognize_canonical_face

    scale = float(face_props.unit_scale)
    kind, geom, surf = recognize_canonical_face(face_props.face, unit_scale=scale)

    item: Dict = {
        "face_index": int(face_props.face_index),
        "area_m2": float(face_props.area),
        "center_meters": np.asarray(face_props.center, dtype=float).tolist(),
        "normal": np.asarray(face_props.normal, dtype=float).tolist(),
    }

    if kind == "cylinder" and geom is not None:
        cyl = geom
        ax = cyl.Axis()
        loc = ax.Location()
        d = ax.Direction()
        item["surface_type"] = "cylinder"
        item["radius_meters"] = float(cyl.Radius()) * scale
        item["axis_location_meters"] = [loc.X() * scale, loc.Y() * scale, loc.Z() * scale]
        item["axis_direction"] = [d.X(), d.Y(), d.Z()]
        if surf.GetType() == GeomAbs_Cylinder:
            try:
                v1 = float(surf.FirstVParameter()) * scale
                v2 = float(surf.LastVParameter()) * scale
                if math.isfinite(v1) and math.isfinite(v2):
                    item["axis_extent_meters"] = [min(v1, v2), max(v1, v2)]
            except Exception:
                pass
    elif kind == "plane":
        item["surface_type"] = "plane"
    elif kind == "cone" and geom is not None:
        cone = geom
        ax = cone.Axis()
        loc = ax.Location()
        d = ax.Direction()
        item["surface_type"] = "cone"
        item["axis_location_meters"] = [loc.X() * scale, loc.Y() * scale, loc.Z() * scale]
        item["axis_direction"] = [d.X(), d.Y(), d.Z()]
        item["half_angle_rad"] = float(cone.SemiAngle())
    elif kind == "sphere" and geom is not None:
        sph = geom
        loc = sph.Location()
        item["surface_type"] = "sphere"
        item["radius_meters"] = float(sph.Radius()) * scale
        item["sphere_center_meters"] = [loc.X() * scale, loc.Y() * scale, loc.Z() * scale]
    elif kind == "torus":
        item["surface_type"] = "torus"
    else:
        item["surface_type"] = "other"

    if include_bbox:
        bbox = _shape_bbox_meters(face_props.face, scale)
        if bbox is not None:
            item["bbox_min_meters"], item["bbox_max_meters"] = bbox

    if body is not None:
        delta_o, delta_r = reference_to_world_transform(body)
        item["center_meters"] = _xf_point(item["center_meters"], delta_o, delta_r)
        item["normal"] = _xf_vec(item["normal"], delta_r)
        if "axis_location_meters" in item:
            item["axis_location_meters"] = _xf_point(item["axis_location_meters"], delta_o, delta_r)
        if "axis_direction" in item:
            item["axis_direction"] = _xf_vec(item["axis_direction"], delta_r)
        if "sphere_center_meters" in item:
            item["sphere_center_meters"] = _xf_point(item["sphere_center_meters"], delta_o, delta_r)
        if "bbox_min_meters" in item and "bbox_max_meters" in item:
            item["bbox_min_meters"], item["bbox_max_meters"] = _transform_bbox(
                item["bbox_min_meters"], item["bbox_max_meters"], delta_o, delta_r
            )

    return item


def describe_edge(edge_props, body=None) -> Dict:
    """Return a JSON-safe geometric descriptor dict for an ``EdgeProperties`` in meters."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line

    scale = float(edge_props.unit_scale)
    curve = BRepAdaptor_Curve(edge_props.edge)
    ctype = curve.GetType()

    u_min = curve.FirstParameter()
    u_max = curve.LastParameter()
    p_start = curve.Value(u_min)
    p_end = curve.Value(u_max)
    endpoints = [
        [p_start.X() * scale, p_start.Y() * scale, p_start.Z() * scale],
        [p_end.X() * scale, p_end.Y() * scale, p_end.Z() * scale],
    ]

    item: Dict = {
        "edge_index": int(edge_props.edge_index),
        "length_meters": float(edge_props.length),
        "midpoint_meters": np.asarray(edge_props.midpoint, dtype=float).tolist(),
        "endpoints_meters": endpoints,
    }

    if ctype == GeomAbs_Line:
        line = curve.Line()
        d = line.Direction()
        item["curve_type"] = "line"
        item["direction"] = [d.X(), d.Y(), d.Z()]
    elif ctype == GeomAbs_Circle:
        circ = curve.Circle()
        loc = circ.Location()
        ax = circ.Axis().Direction()
        item["curve_type"] = "circle"
        item["center_meters"] = [loc.X() * scale, loc.Y() * scale, loc.Z() * scale]
        item["radius_meters"] = float(circ.Radius()) * scale
        item["axis_normal"] = [ax.X(), ax.Y(), ax.Z()]
    else:
        item["curve_type"] = "other"
        item["direction"] = np.asarray(edge_props.direction, dtype=float).tolist()

    if body is not None:
        delta_o, delta_r = reference_to_world_transform(body)
        item["midpoint_meters"] = _xf_point(item["midpoint_meters"], delta_o, delta_r)
        item["endpoints_meters"] = [
            _xf_point(endpoints[0], delta_o, delta_r),
            _xf_point(endpoints[1], delta_o, delta_r),
        ]
        if "direction" in item:
            item["direction"] = _xf_vec(item["direction"], delta_r)
        if "center_meters" in item:
            item["center_meters"] = _xf_point(item["center_meters"], delta_o, delta_r)
        if "axis_normal" in item:
            item["axis_normal"] = _xf_vec(item["axis_normal"], delta_r)

    return item


def describe_vertex(vertex_props, body=None) -> Dict:
    """Return a JSON-safe geometric descriptor dict for a ``VertexProperties`` in meters."""
    pos = np.asarray(vertex_props.coordinates, dtype=float).tolist()
    if body is not None:
        delta_o, delta_r = reference_to_world_transform(body)
        pos = _xf_point(pos, delta_o, delta_r)
    return {
        "vertex_index": int(vertex_props.vertex_index),
        "position_meters": pos,
    }
