"""Finished scenes of the lab mock-up: rack with room and lamps (lab_rack.py) + artificial strawberries (lab_plant.py).

  python -m sfgen.lab_scene        out/scenes/lab_rack.usda (present state, photo b) and lab_rack_a.usda (older arrangement with the black box, photo a), each with <name>_cams.json

Frame as in lab_spec.py: x to the right from the left edge of the rack, y into the rack, z = 0 top of the shelf board. One root prim /lab, so that a scene can be referenced into another stage.
"""
from __future__ import annotations

import json
import os

from pxr import Sdf, Usd, UsdGeom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LAB = os.path.join(ROOT, "out/lab"); OUT = os.path.join(ROOT, "out/scenes")
NAMES = dict(b="lab_rack", a="lab_rack_a")


def scene(layout):
    f = os.path.join(OUT, NAMES[layout] + ".usda"); l = Sdf.Layer.FindOrOpen(f) if os.path.exists(f) else Sdf.Layer.CreateNew(f); l.Clear(); l.subLayerPaths = [os.path.relpath(os.path.join(LAB, "rack.usdc"), OUT)]; st = Usd.Stage.Open(l); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    lab = st.OverridePrim("/lab"); st.SetDefaultPrim(lab); lab.GetVariantSets().GetVariantSet("layout").SetVariantSelection(layout)
    p = UsdGeom.Xform.Define(st, "/lab/plants"); p.GetPrim().GetReferences().AddReference(os.path.relpath(os.path.join(LAB, f"plants_{layout}.usda"), OUT)); st.GetRootLayer().Save()
    other = "photo_" + ("a" if layout == "b" else "b"); cams = {k: v for k, v in json.load(open(os.path.join(LAB, "cams.json"))).items() if k != other}
    for c in cams.values():                                                      # near_shape exists only in one of the two layouts
        for k in ("hide", "show"):
            if k in c:
                c[k] = [q for q in c[k] if st.GetPrimAtPath(q)]
    json.dump(cams, open(f[:-5] + "_cams.json", "w"), indent=1); n = sum(1 for _ in st.Traverse(Usd.TraverseInstanceProxies())); print(f"{f}: {n} prims, cameras {', '.join(cams)}")


if __name__ == "__main__":
    for k in NAMES:
        if os.path.exists(os.path.join(LAB, f"plants_{k}.usda")):
            scene(k)
