"""Write plants (lists of Organ) as USD: one Xform per organ at its attachment point, class labels, shared look per material key."""
from __future__ import annotations

import json
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from . import usd_materials as UM
from .meshkit import merge

SOLID = dict(hair=((.62, .64, .54), .55), pistil=((.55, .52, .07), .6), filament=((.62, .66, .40), .5), anther=((.72, .42, .03), .7), anther_dry=((.20, .11, .04), .85), petal_solid=((.70, .70, .64), .6))
STEM = ("petiole", "petiole_old", "petiole_dead", "peduncle", "crown", "stipule", "stipule_green", "root", "runner")
TR = dict(mature=(.40, .42, .42), young=(.52, .54, .5), old=(.34, .32, .3), dead=(.22, .2, .2), sepal=(.10, .15, .03), petal=(.36, .36, .34))   # multiplies the _trans map
TINT = {"": (1, 1, 1), "a": (.86, .93, .84), "b": (1.16, 1.07, .92), "c": (1.02, 1.10, 1.02), "d": (.94, .90, .80)}   # shade of a fresh leaf ("leaf:mature_left0@b"), no extra textures
SUBLABEL = {"petiole": "petiole", "petiole_old": "old_petiole", "petiole_dead": "old_petiole", "peduncle": "peduncle", "crown": "crown", "runner": "runner"}


def look(stage, root, key, tex, fruit_sss=False):
    """Material for a mesh key; created on first use under <root>/Looks."""
    name = key.replace(":", "_").replace(".", "_").replace("@", "_"); path = f"{root}/Looks/{name}"
    if stage.GetPrimAtPath(path):
        return UM.UsdShade.Material(stage.GetPrimAtPath(path))
    t = lambda k, s: os.path.join(tex, f"{k}_{s}." + ("png" if s.startswith("normal") else "jpg"))
    if key.startswith("leaf:"):
        k, _, shade = key[5:].partition("@"); age = k.split("_")[0]; age = age if age in TR else "mature"
        g = dict(mature=(.47, .68, .72), young=(.44, .62, .72), old=(.52, .72, .6), dead=(.72, .8, .25), sepal=(.5, .6, .6), petal=(.6, .6, .3))[age]
        return UM.leaf_material(stage, path, t(k, "top"), t(k, "bottom"), t(k, "normal"), t(k, "rough"), t(k, "trans"), transmission_tint=TR[age], roughness_top=g[0], roughness_bottom=g[1], specular_top=g[2], top_tint=TINT[shade], bottom_tint=tuple(.5 + .5 * x for x in TINT[shade]))
    if key.startswith("tex:fruit"):
        k = key[4:].split("@")[0]; ripe = "ripe" in k or "deep" in k or "turning" in k
        return UM.fruit_material(stage, path, t(k, "albedof" if "@f" in key else "albedo"), t(k, "normalf" if "@f" in key else "normal"), t(k, "rough"), sss=fruit_sss, skin_roughness=.5, coat_roughness=.24 if ripe else .34, coat_weight=.9 if ripe else .6,
                                 bleed_color=(.10, .012, .006) if ripe else (.03, .04, .01))
    if key.startswith("tex:"):
        return UM.pbr(stage, path, t(key[4:], "albedo"), .35)
    if key in STEM:
        return UM.pbr(stage, path, t("stem_" + key, "albedo"), t("stem_" + key, "rough"), normal=t("stem_" + key, "normal"))
    c, r = SOLID[key]; return UM.pbr(stage, path, c, r)


def add_mesh(stage, path, m, material, label=None):
    g = UsdGeom.Mesh.Define(stage, path); t = m.tris().astype(np.int32)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.v.astype(np.float32))); g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t), 3, np.int32))); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(t.reshape(-1)))
    g.CreateSubdivisionSchemeAttr("none"); g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(m.normals().astype(np.float32))); g.SetNormalsInterpolation("vertex"); g.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(m.uv.astype(np.float32)))
    g.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([m.v.min(0), m.v.max(0)]).astype(np.float32))); UM.bind(g, material)
    if label:
        UM.add_label(g, label)
    return g


def label_of(organ, key):
    if organ.cls in ("old_leaf", "leaf", "runner", "peduncle", "crown"):
        if key in SUBLABEL and organ.cls != "runner":
            return SUBLABEL[key]
        return "calyx" if key.startswith("leaf:sepal") and organ.cls == "peduncle" else organ.cls
    if key.startswith("leaf:sepal") or key in ("peduncle", "hair"):
        return "calyx" if "fruit" in organ.cls else organ.cls
    return organ.cls


def write_plant(path, organs, tex, root="/plant", hair=True, sss=False, only=None, look=look, label_of=label_of):
    """organs are given in the plant frame; every organ prim sits at its attachment point (translate only). look, label_of: other materials and labels (lab_plant.py)."""
    os.makedirs(os.path.dirname(path), exist_ok=True); stage = Usd.Stage.CreateNew(path) if not os.path.exists(path) else Usd.Stage.Open(path); stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0); r = UsdGeom.Xform.Define(stage, root); stage.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(stage, root + "/Looks"); info = []
    for o in organs:
        if only and o.cls not in only:
            continue
        p = f"{root}/{o.name}"; x = UsdGeom.Xform.Define(stage, p); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, o.base))); by = {}
        for m in o.meshes:
            if m.mat == "hair" and not hair:
                continue
            by.setdefault(m.mat, []).append(m)
        for key, ms in by.items():
            m = merge(ms, key); m.v = m.v - o.base; add_mesh(stage, f"{p}/{key.replace(':', '_').replace('.', '_').replace('@', '_')}", m, look(stage, root, key, tex, sss), label_of(o, key))
        x.GetPrim().SetCustomDataByKey("organ", o.cls); info.append(dict(name=o.name, cls=o.cls, prim=o.name, removable=o.removable, base=list(map(float, o.base)), axis=list(map(float, o.axis)), path=None if o.path is None else np.round(o.path, 5).tolist(), **o.work))
    stage.GetRootLayer().Save(); json.dump(info, open(os.path.splitext(path)[0] + ".json", "w")); return info
