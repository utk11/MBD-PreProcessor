"""Generate the millimetre STEP fixture without touching files on import."""

from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs


def write_box(path):
    box = BRepPrimAPI_MakeBox(100, 50, 30).Shape()
    writer = STEPControl_Writer()
    if writer.Transfer(box, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("Could not transfer the box to STEP")
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Could not write {path}")


if __name__ == "__main__":
    write_box("tests/test_mm.step")
