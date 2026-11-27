#!/usr/bin/env python3
"""Convert the finger CAD (STEP, one finger) into the STL meshes MuJoCo draws.

Needs the OpenCascade bindings, which are not a dependency of the project.
The meshes in this folder were made in a separate environment with

    pip install cadquery-ocp
    python mujoco_sim/assets/convert_step.py ForPaper_Assembly.step

Parts in the Onshape export share names ("Part 1" ...), so every solid is
identified by its bounding box (see `classify`). Output, binary STL in mm:

    finger_body.stl      main body the pins pass through
    finger_plate.stl     front guide plate
    finger_silicone.stl  silicone block inside the body
    finger_hardware.stl  everything else that is fixed to the body (cover, lugs, screws, nuts)
    pin.stl              one pin: rod, 6 mm collar on the short end, 4 mm domed cap on the long end

Frames. In the CAD the pins lie along y with their long ends at +y and the
grid in (x, z). The meshes are written in the frame of the LEFT finger of
mujoco_sim/gripper.py: pin tips in the plane x = 0 pointing to +x, grid
centre on the x axis, CAD z -> y, CAD x -> z. The pin mesh has its tip at the
origin. The right finger is the mirror image; gripper.py mirrors the meshes
when it loads them.

The surfaces are tessellated by the CAD kernel at the given deflection and
written as they come: no decimation or other mesh processing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Trsf
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound

# Bounding-box sizes (CAD x, y, z) [mm] that identify the parts.
SIZES = {
    "rod": (3.0, 50.0, 3.0),
    "cap": (4.0, 5.0, 4.0),            # 4 mm collar with a domed end, on the long (fruit) end
    "collar": (6.0, 3.0, 6.0),         # 6 mm collar on the short end
    "body": (76.0, 19.0, 82.2),
    "plate": (76.0, 5.0, 57.0),
    "silicone": (47.0, 14.0, 77.0),
}


def bounds(shape) -> np.ndarray:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return np.array([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])


def classify(size: np.ndarray) -> str:
    for name, ref in SIZES.items():
        if np.allclose(size, ref, atol=0.05):
            return name
    return "hardware"


def write_stl(solids: list, trsf: gp_Trsf, path: Path, deflection: float, angle: float) -> None:
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in solids:
        builder.Add(compound, s)
    moved = BRepBuilderAPI_Transform(compound, trsf, True).Shape()
    BRepMesh_IncrementalMesh(moved, deflection, False, angle, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    if not writer.Write(moved, str(path)):
        raise RuntimeError(f"could not write {path}")
    n_tri = (path.stat().st_size - 84) // 50
    b = bounds(moved)
    print(f"  {path.name:22s} {len(solids):3d} solids {n_tri:7d} triangles {path.stat().st_size / 1e3:7.0f} kB   "
          f"x {b[0, 0]:7.2f}..{b[1, 0]:6.2f}  y {b[0, 1]:7.2f}..{b[1, 1]:6.2f}  z {b[0, 2]:7.2f}..{b[1, 2]:6.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", help="path to the STEP file")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--deflection", type=float, default=0.05, help="linear deflection [mm]")
    ap.add_argument("--angle", type=float, default=0.35, help="angular deflection [rad]")
    args = ap.parse_args()

    reader = STEPControl_Reader()
    if reader.ReadFile(args.step) != IFSelect_RetDone:
        raise SystemExit(f"could not read {args.step}")
    reader.TransferRoots()
    parts: dict[str, list] = {}
    explorer = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
    while explorer.More():
        solid = explorer.Current()
        b = bounds(solid)
        parts.setdefault(classify(b[1] - b[0]), []).append((solid, b))
        explorer.Next()
    print("solids found: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(parts.items())))
    if not all(len(parts.get(k, [])) == n for k, n in
               (("rod", 25), ("cap", 25), ("collar", 25), ("body", 1), ("plate", 1), ("silicone", 1))):
        raise SystemExit("the solids do not match the expected finger; check SIZES")

    # Tip plane = end of the caps; grid centre = middle of the rods. One rod sits 0.04 mm off
    # the grid in the CAD, so the median is used.
    tip_y = float(np.median([b[1, 1] for _, b in parts["cap"]]))
    centres = np.array([b.mean(axis=0) for _, b in parts["rod"]])
    grid_x, grid_z = (centres[:, 0].max() + centres[:, 0].min()) / 2, (centres[:, 2].max() + centres[:, 2].min()) / 2
    print(f"tip plane at CAD y = {tip_y:.2f}, grid centre at CAD x, z = {grid_x:.2f}, {grid_z:.2f}, "
          f"plate front at y = {parts['plate'][0][1][1, 1]:.2f}, pitch "
          f"{np.diff(np.unique(np.round(centres[:, 0], 1))).mean():.2f}")

    def frame(x0: float, z0: float) -> gp_Trsf:
        """CAD (x, y, z) -> finger frame (y - tip, z - z0, x - x0)."""
        t = gp_Trsf()
        t.SetValues(0, 1, 0, -tip_y,
                    0, 0, 1, -z0,
                    1, 0, 0, -x0)
        return t

    out = Path(args.out)
    fixed = frame(grid_x, grid_z)
    for name in ("body", "plate", "silicone", "hardware"):
        write_stl([s for s, _ in parts[name]], fixed, out / f"finger_{name}.stl", args.deflection, args.angle)

    # The pin nearest the grid centre, with the cap and collar that sit on its axis.
    def on_axis(kind: str, xz: np.ndarray):
        return min(parts[kind], key=lambda sb: np.hypot(*(sb[1].mean(axis=0)[[0, 2]] - xz)))[0]

    rod, rb = min(parts["rod"], key=lambda sb: np.hypot(sb[1].mean(axis=0)[0] - grid_x, sb[1].mean(axis=0)[2] - grid_z))
    xz = rb.mean(axis=0)[[0, 2]]
    write_stl([rod, on_axis("cap", xz), on_axis("collar", xz)], frame(*xz), out / "pin.stl",
              args.deflection, args.angle)


if __name__ == "__main__":
    main()
