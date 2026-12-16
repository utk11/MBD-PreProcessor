"""
Face renderer for highlighting selected faces in the 3D viewer
"""

from typing import List, Optional, Tuple
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.AIS import AIS_Shape
from OCC.Core.TopoDS import TopoDS_Face
from OCC.Core.gp import gp_Trsf
from OCC.Display.OCCViewer import Viewer3d


class FaceRenderer:
    """Handles face highlighting in the 3D viewer"""
    
    # Colors for highlighting
    HIGHLIGHT_COLOR = Quantity_Color(1.0, 0.9, 0.0, Quantity_TOC_RGB)  # Yellow
    
    def __init__(self, display):
        """
        Initialize the face renderer
        
        Args:
            display: The OCC display object from qtViewer3d
        """
        self.display = display
        self.current_ais: Optional[AIS_Shape] = None
        self.highlighted_items: List[Tuple[Optional[int], AIS_Shape]] = []
        
    def highlight_face(self, face: TopoDS_Face, trsf: Optional[gp_Trsf] = None, body_id: Optional[int] = None):
        """Highlight a single face (replaces any existing face highlights)."""
        self.highlight_faces([(face, trsf, body_id)])

    def highlight_faces(self, items: List[Tuple[TopoDS_Face, Optional[gp_Trsf], Optional[int]]]):
        """Highlight multiple faces simultaneously."""
        self.clear_highlight(update_viewer=False)
        if not items:
            self.display.Context.UpdateCurrentViewer()
            return
        try:
            for entry in items:
                if len(entry) == 2:
                    face, trsf = entry
                    body_id = None
                else:
                    face, trsf, body_id = entry
                ais = AIS_Shape(face)
                self.display.Context.Display(ais, False)
                self.display.Context.SetColor(ais, self.HIGHLIGHT_COLOR, False)
                if trsf:
                    ais.SetLocalTransformation(trsf)
                self.highlighted_items.append((body_id, ais))
                self.current_ais = ais
            self.display.Context.UpdateCurrentViewer()
        except Exception as e:
            print(f"Error highlighting face: {e}")

    def update_body_transform(self, body_id: int, trsf: gp_Trsf):
        """Update local transform of highlighted faces belonging to ``body_id``."""
        for bid, ais in self.highlighted_items:
            if bid == body_id:
                ais.SetLocalTransformation(trsf)
                self.display.Context.Redisplay(ais, False)

    def clear_highlight(self, update_viewer: bool = True):
        """Remove all current face highlights"""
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
