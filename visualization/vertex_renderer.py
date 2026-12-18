"""
Vertex renderer for highlighting selected vertices in the 3D viewer
Increment 27: Vertex Selection Mode
"""

from typing import List, Optional, Tuple
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.AIS import AIS_Shape
from OCC.Core.TopoDS import TopoDS_Vertex
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Pnt, gp_Trsf
from OCC.Display.OCCViewer import Viewer3d


class VertexRenderer:
    """Handles vertex highlighting in the 3D viewer"""
    
    # Color for highlighting - Cyan to distinguish from red COM marker
    HIGHLIGHT_COLOR = Quantity_Color(0.0, 0.8, 1.0, Quantity_TOC_RGB)  # Cyan
    
    def __init__(self, display):
        """
        Initialize the vertex renderer
        
        Args:
            display: The OCC display object from qtViewer3d
        """
        self.display = display
        self.current_ais: Optional[AIS_Shape] = None
        self.highlighted_items: List[Tuple[Optional[int], AIS_Shape]] = []
        self.unit_scale = 1.0
        self.highlight_size = 0.005 # Default 5mm if scale is 1
        
    def set_unit_scale(self, scale: float):
        """Set the unit scale to adjust highlight size properly"""
        self.unit_scale = scale
        # Set highlight size to roughly 5mm (0.005m) converted to model units
        self.highlight_size = 0.001 / scale
        
    def highlight_vertex(self, vertex: TopoDS_Vertex, trsf: Optional[gp_Trsf] = None, body_id: Optional[int] = None):
        """Highlight a single vertex (replaces any existing vertex highlights)."""
        self.highlight_vertices([(vertex, trsf, body_id)])

    def highlight_vertices(self, items: List[Tuple[TopoDS_Vertex, Optional[gp_Trsf], Optional[int]]]):
        """Highlight multiple vertices simultaneously."""
        self.clear_highlight(update_viewer=False)
        if not items:
            self.display.Context.UpdateCurrentViewer()
            return
        try:
            for entry in items:
                if len(entry) == 2:
                    vertex, trsf = entry
                    body_id = None
                else:
                    vertex, trsf, body_id = entry
                pnt = BRep_Tool.Pnt(vertex)
                sphere = BRepPrimAPI_MakeSphere(pnt, self.highlight_size).Shape()
                ais = AIS_Shape(sphere)
                self.display.Context.Display(ais, False)
                self.display.Context.SetColor(ais, self.HIGHLIGHT_COLOR, False)
                if trsf:
                    ais.SetLocalTransformation(trsf)
                self.highlighted_items.append((body_id, ais))
                self.current_ais = ais
            self.display.Context.UpdateCurrentViewer()
        except Exception as e:
            print(f"Error highlighting vertex: {e}")

    def update_body_transform(self, body_id: int, trsf: gp_Trsf):
        """Update local transform of highlighted vertices belonging to ``body_id``."""
        for bid, ais in self.highlighted_items:
            if bid == body_id:
                ais.SetLocalTransformation(trsf)
                self.display.Context.Redisplay(ais, False)

    def clear_highlight(self, update_viewer: bool = True):
        """Remove all current vertex highlights"""
        if self.highlighted_items:
            for _, ais in self.highlighted_items:
                self.display.Context.Erase(ais, False)
            self.highlighted_items.clear()
            self.current_ais = None
            if update_viewer:
                self.display.Context.UpdateCurrentViewer()
        elif self.current_ais:
            self.display.Context.Erase(self.current_ais, False)
            self.current_ais = None
            if update_viewer:
                self.display.Context.UpdateCurrentViewer()
