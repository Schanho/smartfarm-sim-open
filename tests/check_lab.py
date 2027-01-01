"""Geometry check of the lab mock-up, no GPU: do fruits of a layout cut into each other in the drawn shape, and does the physics build work for every file?

  .venv/bin/python tests/check_lab.py [b a]        prints every pair closer than .5 mm (negative = gap); exit code 1 when a pair overlaps by more than 1 mm
"""
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from pxr import Usd, UsdGeom  # noqa: E402

from sfgym.organ_params import TISSUES  # noqa: E402
from sfgym.organ_physics import build_plant  # noqa: E402

D = np.random.default_rng(0).normal(size=(3000, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)


def hulls(name, pos):
    """Collision hulls of the fruits of one file, lab frame: {fruit: points}."""
    js = os.path.join(ROOT, f"out/lab/plants/{name}.json"); act = [o["name"] for o in json.load(open(js)) if o["cls"] in ("peduncle", "leaf")]
    if not act:
        return {}
    st = Usd.Stage.Open(build_plant(js, active=act, crop="lab", tissue=TISSUES["lab"]).usd); c = UsdGeom.XformCache(); out = {}
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("c") and p.GetParent().GetName().endswith("_fruit"):
            M = np.array(c.GetLocalToWorldTransform(p)); out[f"{name}/{p.GetParent().GetName()[:-6]}"] = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()) @ M[:3, :3] + M[3, :3] + pos
    return out


def overlap(a, b):
    """Smallest overlap of the shadows of two convex bodies over 3000 directions, m."""
    return float(((a @ D.T).max(0) - (b @ D.T).min(0)).min())


if __name__ == "__main__":
    worst = 0.0
    for lay in sys.argv[1:] or ["b", "a"]:
        f = os.path.join(ROOT, f"out/lab/plants/layout_{lay}.json")
        if not os.path.exists(f):
            print(lay, "is not built"); continue
        H = {}
        for x in json.load(open(f))["plants"]:
            H.update(hulls(x["name"], x["pos"]))
        bad = [(overlap(H[a], H[b]), a, b) for a, b in itertools.combinations(H, 2) if np.linalg.norm(H[a].mean(0) - H[b].mean(0)) < .08]; print(f"layout {lay}: {len(H)} fruits")
        for d, a, b in sorted(bad, reverse=True):
            if d > -.0005:
                print(f"  {a} and {b}: {1e3 * d:+.1f} mm"); worst = max(worst, d)
    sys.exit(int(worst > .001))
