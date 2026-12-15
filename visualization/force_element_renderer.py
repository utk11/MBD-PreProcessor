"""Simple 3D viewer glyphs for compliant force elements (TSDA, RSDA, Bushing).

- SpringDamper (TSDA): drawn as a line between its two world attachment points.
- TorsionalSpringDamper (RSDA) / Bushing: drawn as a small spherical marker at its frame origin.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from OCC.Core.AIS import AIS_Shape
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Pnt

from core.force_elements import Bushing, ForceElement, SpringDamper, TorsionalSpringDamper
from core.kinematics.markers import marker_world
from core.transforms import body_world_pose


class ForceElementRenderer:
    """Manage OpenCascade AIS shapes for force elements."""

    def __init__(self, display):
        self.display = display
        self.unit_scale: float = 1.0
        self.marker_radius_m: float = 0.015
        self.element_objects: Dict[str, List[AIS_Shape]] = {}

    def set_unit_scale(self, unit_scale: float) -> None:
        self.unit_scale = float(unit_scale) if unit_scale else 1.0

    def set_marker_radius(self, radius_m: float) -> None:
        if radius_m > 0.0:
            self.marker_radius_m = float(radius_m)

    def _world_endpoints(self, element: ForceElement, bodies, ground_body):
        if element.marker1 is None or element.marker2 is None:
            if isinstance(element, SpringDamper):
                return element.frame1.origin.copy(), element.frame2.origin.copy()
            o = element.frame.origin.copy()
            return o, o
        body_by_id = {int(b.id): b for b in (bodies or ())}
        if ground_body is not None:
            body_by_id[-1] = ground_body
        poses = []
        for bid in (element.body1_id, element.body2_id):
            body = body_by_id.get(int(bid))
            if body is None:
                if int(bid) == -1:
                    poses.append((np.zeros(3), np.eye(3)))
                else:
                    return None
            else:
                poses.append(body_world_pose(body))
        w1 = marker_world(element.marker1, *poses[0])
        w2 = marker_world(element.marker2, *poses[1])
        return w1.origin, w2.origin

    def render_element(
        self,
        element: ForceElement,
        *,
        visible: bool = True,
        bodies=None,
        ground_body=None,
        update_viewer: bool = True,
    ) -> None:
        self.remove_element(element.name, update_viewer=False)
        if not visible:
            if update_viewer:
                self.display.Context.UpdateCurrentViewer()
            return

        endpoints = self._world_endpoints(element, bodies, ground_body)
        if endpoints is None:
            return
        o1, o2 = endpoints
        if not (np.isfinite(o1).all() and np.isfinite(o2).all()):
            return

        scale = self.unit_scale or 1.0
        entries: List[AIS_Shape] = []
        if isinstance(element, SpringDamper):
            p1 = gp_Pnt(*(o1 / scale).tolist())
            p2 = gp_Pnt(*(o2 / scale).tolist())
            if p1.Distance(p2) >= 1e-9:
                ais = AIS_Shape(BRepBuilderAPI_MakeEdge(p1, p2).Edge())
                ais.SetColor(Quantity_Color(0.15, 0.85, 0.35, Quantity_TOC_RGB))
                ais.SetWidth(2.5)
                self.display.Context.Display(ais, False)
                entries.append(ais)
        else:
            p = gp_Pnt(*(o1 / scale).tolist())
            r = max(self.marker_radius_m / scale, 1e-5)
            ais = AIS_Shape(BRepPrimAPI_MakeSphere(p, r).Shape())
            if isinstance(element, TorsionalSpringDamper):
                ais.SetColor(Quantity_Color(0.85, 0.25, 0.85, Quantity_TOC_RGB))
            elif isinstance(element, Bushing):
                ais.SetColor(Quantity_Color(0.1, 0.75, 0.95, Quantity_TOC_RGB))
            else:
                ais.SetColor(Quantity_Color(0.9, 0.6, 0.1, Quantity_TOC_RGB))
            self.display.Context.Display(ais, False)
            entries.append(ais)

        if entries:
            self.element_objects[element.name] = entries
        if update_viewer:
            self.display.Context.UpdateCurrentViewer()

    def remove_element(self, name: str, update_viewer: bool = True) -> None:
        objects = self.element_objects.pop(name, ())
        for obj in objects:
            self.display.Context.Remove(obj, False)
        if objects and update_viewer:
            self.display.Context.UpdateCurrentViewer()

    def clear(self) -> None:
        for name in list(self.element_objects):
            self.remove_element(name, update_viewer=False)
        if self.display is not None:
            self.display.Context.UpdateCurrentViewer()
