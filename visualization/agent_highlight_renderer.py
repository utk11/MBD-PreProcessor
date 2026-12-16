"""Agent-owned 3D highlights with optional text labels, independent of user selection."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from OCC.Core.AIS import AIS_Shape
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.gp import gp_Pnt, gp_Trsf


NAMED_COLORS = {
    "orange": (1.0, 0.45, 0.0),
    "magenta": (0.95, 0.15, 0.85),
    "green": (0.1, 0.85, 0.25),
    "blue": (0.15, 0.55, 1.0),
    "cyan": (0.0, 0.85, 0.9),
    "red": (0.95, 0.15, 0.15),
    "purple": (0.65, 0.2, 0.95),
    "lime": (0.6, 0.95, 0.1),
    "yellow": (1.0, 0.9, 0.1),
    "white": (0.95, 0.95, 0.95),
}


def parse_color(color: str) -> Quantity_Color:
    """Convert a named color or ``#RRGGBB`` hex string to an OCC ``Quantity_Color``."""
    key = (color or "orange").strip().lower()
    if key in NAMED_COLORS:
        r, g, b = NAMED_COLORS[key]
        return Quantity_Color(r, g, b, Quantity_TOC_RGB)
    if key.startswith("#") and len(key) == 7:
        try:
            r = int(key[1:3], 16) / 255.0
            g = int(key[3:5], 16) / 255.0
            b = int(key[5:7], 16) / 255.0
            return Quantity_Color(r, g, b, Quantity_TOC_RGB)
        except ValueError:
            pass
    r, g, b = NAMED_COLORS["orange"]
    return Quantity_Color(r, g, b, Quantity_TOC_RGB)


class AgentHighlightRenderer:
    """Renders agent-owned highlights and optional 3D text labels without touching user selection."""

    def __init__(self, display):
        self.display = display
        self.unit_scale: float = 1.0
        self.vertex_radius: float = 0.005
        self._ais_items: List[Tuple[Optional[int], object]] = []
        self._label_items: List[object] = []

    def set_unit_scale(self, scale: float):
        self.unit_scale = float(scale) if scale else 1.0
        self.vertex_radius = 0.0015 / self.unit_scale

    def highlight_items(
        self,
        entries: List[dict],
        color: str = "orange",
        label: Optional[str] = None,
    ) -> int:
        """Display agent highlights for resolved geometry entries.

        Each entry is a dict with keys:
          - ``kind``: ``"face" | "edge" | "vertex" | "body"``
          - ``shape``: OCC TopoDS shape
          - ``trsf``: optional ``gp_Trsf``
          - ``body_id``: optional ``int``
          - ``world_point``: optional 3-element world point in meters (for label placement)
        """
        self.clear(update_viewer=False)
        if not entries:
            self.display.Context.UpdateCurrentViewer()
            return 0

        qcolor = parse_color(color)
        ctx = self.display.Context
        label_points: List[np.ndarray] = []

        for entry in entries:
            kind = entry["kind"]
            shape = entry["shape"]
            trsf = entry.get("trsf")
            body_id = entry.get("body_id")
            if entry.get("world_point") is not None:
                label_points.append(np.asarray(entry["world_point"], dtype=float))

            try:
                if kind == "vertex":
                    pnt = BRep_Tool.Pnt(shape)
                    vis_shape = BRepPrimAPI_MakeSphere(pnt, self.vertex_radius).Shape()
                    ais = AIS_Shape(vis_shape)
                    ctx.Display(ais, False)
                    ctx.SetColor(ais, qcolor, False)
                elif kind == "edge":
                    ais = AIS_Shape(shape)
                    ctx.Display(ais, False)
                    ctx.SetColor(ais, qcolor, False)
                    ctx.SetWidth(ais, 4.0, False)
                elif kind == "body":
                    ais = AIS_Shape(shape)
                    ctx.Display(ais, False)
                    ctx.SetColor(ais, qcolor, False)
                    ctx.SetTransparency(ais, 0.5, False)
                else:  # face
                    ais = AIS_Shape(shape)
                    ctx.Display(ais, False)
                    ctx.SetColor(ais, qcolor, False)
                    ctx.SetTransparency(ais, 0.25, False)

                if trsf is not None:
                    ais.SetLocalTransformation(trsf)
                self._ais_items.append((body_id, ais))
            except Exception as exc:
                print(f"AgentHighlightRenderer: failed to display {kind}: {exc}")

        if label and label_points:
            center_m = np.mean(np.stack(label_points, axis=0), axis=0)
            rgb = (qcolor.Red(), qcolor.Green(), qcolor.Blue())
            self._display_label(str(label), center_m, rgb)

        ctx.UpdateCurrentViewer()
        return len(self._ais_items)

    def _display_label(self, text: str, world_point_m: np.ndarray, rgb: Tuple[float, float, float]):
        try:
            scale = self.unit_scale or 1.0
            pnt = gp_Pnt(*(world_point_m / scale).tolist())
            if hasattr(self.display, "DisplayMessage"):
                struct = self.display.DisplayMessage(
                    pnt, text, height=16.0, message_color=rgb, update=False
                )
                if struct is not None:
                    self._label_items.append(struct)
        except Exception as exc:
            print(f"AgentHighlightRenderer: text label unavailable ({exc})")

    def update_body_transform(self, body_id: int, trsf: gp_Trsf):
        for bid, ais in self._ais_items:
            if bid == body_id:
                ais.SetLocalTransformation(trsf)
                self.display.Context.Redisplay(ais, False)

    @property
    def count(self) -> int:
        return len(self._ais_items)

    def clear(self, update_viewer: bool = True) -> int:
        cleared = len(self._ais_items)
        ctx = self.display.Context
        for _, ais in self._ais_items:
            try:
                ctx.Erase(ais, False)
                ctx.Remove(ais, False)
            except Exception:
                pass
        self._ais_items.clear()
        for lbl in self._label_items:
            try:
                if hasattr(lbl, "Erase"):
                    lbl.Erase()
                if hasattr(lbl, "Clear"):
                    lbl.Clear()
            except Exception:
                pass
        self._label_items.clear()
        if update_viewer:
            ctx.UpdateCurrentViewer()
        return cleared
