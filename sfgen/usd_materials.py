"""Materials for the smart farm assets. Works with plain usd-core (generators) and inside Isaac Sim.

Every function defines a UsdShade.Material at `path` and returns it. Bind it with bind(prim, material).
Texture arguments: an absolute or relative file path (stored relative to the layer that is being edited) or an (r, g, b) / float
constant in LINEAR values. Colour textures are read as sRGB, normal / roughness / opacity maps as raw data.

The custom MDL files live in sfgen/mdl. By default they are referenced with a relative path. When an asset has to be moved out of
the project call set_mdl_mode("copy"): the .mdl file is then copied to <layer folder>/materials/ and referenced from there.
"""
from __future__ import annotations

import os
import shutil

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

MDL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mdl")
_MDL_MODE = "ref"

# linear reflectance / transmittance presets, see docs/render_recipe.md
LEAF_T_MATURE = (0.085, 0.145, 0.026)   # hemispherical transmittance of a mature strawberry leaf (tuned on the reference photos)
LEAF_T_YOUNG = (0.155, 0.250, 0.045)
LEAF_T_OLD = (0.060, 0.030, 0.006)
PETAL_T = (0.30, 0.30, 0.26)


def set_mdl_mode(mode: str) -> None:
    """"ref" = relative reference into sfgen/mdl, "copy" = copy the mdl next to the asset."""
    global _MDL_MODE
    assert mode in ("ref", "copy")
    _MDL_MODE = mode


# ---------------------------------------------------------------- helpers
def _layer_dir(stage: Usd.Stage) -> str | None:
    layer = stage.GetEditTarget().GetLayer() or stage.GetRootLayer()
    return None if layer.anonymous or not layer.realPath else os.path.dirname(layer.realPath)


def _rel(stage: Usd.Stage, p: str) -> str:
    """Path as stored in the layer: relative with a leading ./ when the layer has a place on disk."""
    if "://" in p or (not os.path.isabs(p) and p.startswith((".", "/"))):
        return p
    d = _layer_dir(stage)
    ap = os.path.abspath(p)
    if d is None:
        return ap
    r = os.path.relpath(ap, d)
    return r if r.startswith(".") else "./" + r


def _mdl_asset(stage: Usd.Stage, name: str) -> str:
    src = os.path.join(MDL_DIR, name)
    if not os.path.exists(src):
        return name            # Kit library module such as OmniPBR.mdl
    d = _layer_dir(stage)
    if _MDL_MODE == "copy" and d is not None:
        dst = os.path.join(d, "materials", name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst) or open(dst, "rb").read() != open(src, "rb").read():
            shutil.copyfile(src, dst)
        return "./materials/" + name
    return _rel(stage, src)


def mdl_material(stage, path, mdl_file, sub_id, colors=None, floats=None, bools=None, textures=None, ints=None):
    """Generic MDL material. textures: name -> (file, "sRGB" | "raw")."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, str(path) + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(_mdl_asset(stage, mdl_file)), "mdl")
    sh.SetSourceAssetSubIdentifier(sub_id, "mdl")
    for k, v in (colors or {}).items():
        sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in v]))
    for k, v in (floats or {}).items():
        sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    for k, v in (bools or {}).items():
        sh.CreateInput(k, Sdf.ValueTypeNames.Bool).Set(bool(v))
    for k, v in (ints or {}).items():
        sh.CreateInput(k, Sdf.ValueTypeNames.Int).Set(int(v))
    for k, (f, cs) in (textures or {}).items():
        inp = sh.CreateInput(k, Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(_rel(stage, f)))
        inp.GetAttr().SetColorSpace(cs)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for create in (mat.CreateSurfaceOutput, mat.CreateDisplacementOutput, mat.CreateVolumeOutput):
        create("mdl").ConnectToSource(out)
    return mat


def _is_tex(v):
    return isinstance(v, (str, os.PathLike))


def add_preview(stage, mat, albedo=(0.5, 0.5, 0.5), roughness=0.5, normal=None, opacity=None, metallic=0.0, clearcoat=0.0, ior=1.5):
    """UsdPreviewSurface on the universal output: fallback for usdview / Blender. Isaac Sim uses the mdl output."""
    base = str(mat.GetPath())
    s = UsdShade.Shader.Define(stage, base + "/Preview")
    s.CreateIdAttr("UsdPreviewSurface")
    st = None

    def tex(name, f, cs, out, typ):
        nonlocal st
        if st is None:
            st = UsdShade.Shader.Define(stage, base + "/PreviewST")
            st.CreateIdAttr("UsdPrimvarReader_float2")
            st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        t = UsdShade.Shader.Define(stage, base + "/Preview_" + name)
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(_rel(stage, str(f))))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        if name == "normal":
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        t.CreateOutput(out, typ)
        return t

    dc = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if _is_tex(albedo):
        dc.ConnectToSource(tex("albedo", albedo, "sRGB", "rgb", Sdf.ValueTypeNames.Float3).ConnectableAPI(), "rgb")
    else:
        dc.Set(Gf.Vec3f(*albedo))
    rg = s.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    if _is_tex(roughness):
        rg.ConnectToSource(tex("roughness", roughness, "raw", "r", Sdf.ValueTypeNames.Float).ConnectableAPI(), "r")
    else:
        rg.Set(float(roughness))
    if normal is not None:
        s.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            tex("normal", normal, "raw", "rgb", Sdf.ValueTypeNames.Float3).ConnectableAPI(), "rgb")
    if opacity is not None:
        o = s.CreateInput("opacity", Sdf.ValueTypeNames.Float)
        if _is_tex(opacity):
            o.ConnectToSource(tex("opacity", opacity, "raw", "r", Sdf.ValueTypeNames.Float).ConnectableAPI(), "r")
            s.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
        else:
            o.Set(float(opacity))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    s.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    s.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    mat.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def bind(prim, material):
    p = prim.GetPrim() if hasattr(prim, "GetPrim") else prim
    UsdShade.MaterialBindingAPI.Apply(p).Bind(material)


def add_label(prim, label: str, taxonomy: str = "class"):
    """Class label for the semantic / instance segmentation annotators (Isaac Sim 5.x reads UsdSemantics.LabelsAPI)."""
    from pxr import UsdSemantics, Vt
    p = prim.GetPrim() if hasattr(prim, "GetPrim") else prim
    api = UsdSemantics.LabelsAPI.Apply(p, taxonomy)
    api.CreateLabelsAttr().Set(Vt.TokenArray([label]))


# ---------------------------------------------------------------- vegetation
def leaf_material(stage, path, top_albedo, bottom_albedo, normal=None, roughness=None, transmission=None, opacity=None,
                  transmission_tint=LEAF_T_MATURE, transmission_scale=1.0, top_tint=(1, 1, 1), bottom_tint=(1, 1, 1),
                  roughness_top=0.42, roughness_bottom=0.65, specular_top=0.85, specular_bottom=0.45, ior=1.42,
                  normal_strength=1.0, backend="sfleaf", preview=True):
    """Two-sided translucent leaf. transmission_tint = linear hemispherical transmittance, multiplied by the optional sRGB map
    `transmission`. The roughness map is centred on 0.5 (value * 2 multiplies roughness_top / roughness_bottom).
    backend: "sfleaf" (default), "omnisurface" and "omnipbr" exist for comparison only."""
    if backend == "sfleaf":
        col = {"transmission_tint": transmission_tint, "top_tint": top_tint, "bottom_tint": bottom_tint}
        tex = {}
        for name, v, tint in (("top_albedo_tex", top_albedo, "top_tint"), ("bottom_albedo_tex", bottom_albedo, "bottom_tint")):
            if _is_tex(v):
                tex[name] = (str(v), "sRGB")
            else:
                col[tint] = tuple(a * b for a, b in zip(v, col[tint]))
        if transmission is not None:
            tex["transmission_tex"] = (str(transmission), "sRGB")
        for name, v in (("normal_tex", normal), ("roughness_tex", roughness), ("opacity_tex", opacity)):
            if v is not None:
                tex[name] = (str(v), "raw")
        m = mdl_material(stage, path, "SfLeaf.mdl", "SfLeaf", colors=col, textures=tex,
                         floats=dict(transmission_scale=transmission_scale, roughness_top=roughness_top, roughness_bottom=roughness_bottom,
                                     specular_top=specular_top, specular_bottom=specular_bottom, ior=ior, normal_strength=normal_strength))
    elif backend == "omnisurface":
        tex = {"diffuse_reflection_color_image": (str(top_albedo), "sRGB"),
               "subsurface_scattering_color_image": (str(top_albedo), "sRGB")}
        if normal is not None:
            tex["geometry_normal_image"] = (str(normal), "raw")
        m = mdl_material(stage, path, "OmniSurface.mdl", "OmniSurface", textures=tex,
                         colors={"subsurface_transmission_color": tuple(min(1.0, 2 * c * transmission_scale) for c in transmission_tint)},
                         floats=dict(diffuse_reflection_weight=1.0, subsurface_weight=0.5, specular_reflection_weight=specular_top,
                                     specular_reflection_roughness=roughness_top, specular_reflection_ior=ior),
                         bools=dict(thin_walled=True, enable_diffuse_transmission=True))
    elif backend == "omnipbr":
        tex = {"diffuse_texture": (str(top_albedo), "sRGB")}
        if normal is not None:
            tex["normalmap_texture"] = (str(normal), "raw")
        m = mdl_material(stage, path, "OmniPBR.mdl", "OmniPBR", textures=tex,
                         floats=dict(reflection_roughness_constant=roughness_top, specular_level=0.5, bump_factor=normal_strength))
    elif backend == "preview":
        m = UsdShade.Material.Define(stage, path)
        preview = True
    else:
        raise ValueError(backend)
    if preview:
        add_preview(stage, m, top_albedo, roughness_top, normal=normal, opacity=opacity)
    return m


def fruit_material(stage, path, albedo, normal=None, roughness=None, albedo_tint=(1, 1, 1), skin_roughness=0.45, coat_roughness=0.16,
                   coat_weight=0.9, ior=1.45, normal_strength=1.0, bleed_color=(0.10, 0.012, 0.006), diffuse_normal_factor=0.45,
                   sss=False, sss_radius_m=0.0015, sss_radius_color=(1.0, 0.25, 0.12), sss_weight=0.75, preview=True):
    """Glossy fruit. sss=False: cheap shading for training. sss=True: volumetric subsurface scattering for path traced stills."""
    col, tex = {"albedo_tint": albedo_tint}, {}
    if _is_tex(albedo):
        tex["albedo_tex"] = (str(albedo), "sRGB")
    else:
        col["albedo_tint"] = tuple(a * b for a, b in zip(albedo, albedo_tint))
    for name, v in (("normal_tex", normal), ("roughness_tex", roughness)):
        if v is not None:
            tex[name] = (str(v), "raw")
    fl = dict(skin_roughness=skin_roughness, coat_roughness=coat_roughness, coat_weight=coat_weight, ior=ior, normal_strength=normal_strength)
    if sss:
        col["sss_radius_color"] = sss_radius_color
        fl.update(sss_radius_m=sss_radius_m, sss_weight=sss_weight)
        m = mdl_material(stage, path, "SfFruit.mdl", "SfFruitSSS", colors=col, floats=fl, textures=tex)
    else:
        col["bleed_color"] = bleed_color
        fl["diffuse_normal_factor"] = diffuse_normal_factor
        m = mdl_material(stage, path, "SfFruit.mdl", "SfFruit", colors=col, floats=fl, textures=tex)
    if preview:
        add_preview(stage, m, albedo, skin_roughness, normal=normal, clearcoat=coat_weight)
    return m


# ---------------------------------------------------------------- hard materials
def pbr(stage, path, albedo=(0.5, 0.5, 0.5), roughness=0.5, metallic=0.0, normal=None, specular=0.5, normal_strength=1.0,
        uv_scale=(1.0, 1.0), albedo_tint=None, roughness_influence=1.0, project_uvw=False, preview=True):
    """OmniPBR with optional textures. project_uvw=True uses world aligned box mapping (1 texture repeat per metre / uv_scale)."""
    tex, col, fl = {}, {}, dict(metallic_constant=metallic, specular_level=specular, bump_factor=normal_strength)
    if _is_tex(albedo):
        tex["diffuse_texture"] = (str(albedo), "sRGB")
        if albedo_tint is not None:
            col["diffuse_tint"] = albedo_tint
    else:
        col["diffuse_color_constant"] = albedo
    if _is_tex(roughness):
        tex["reflectionroughness_texture"] = (str(roughness), "raw")
        fl["reflection_roughness_texture_influence"] = roughness_influence
    else:
        fl["reflection_roughness_constant"] = roughness
    if normal is not None:
        tex["normalmap_texture"] = (str(normal), "raw")
    m = mdl_material(stage, path, "OmniPBR.mdl", "OmniPBR", colors=col, floats=fl, textures=tex,
                     bools=dict(project_uvw=project_uvw, world_or_object=project_uvw))
    UsdShade.Shader(stage.GetPrimAtPath(str(path) + "/Shader")).CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*uv_scale))
    if preview:
        add_preview(stage, m, albedo, roughness, normal=normal, metallic=metallic)
    return m


def plastic(stage, path, albedo=(0.62, 0.62, 0.60), roughness=0.38, **kw):
    """White PP / PVC gutter by default. Keep linear albedo at or below 0.70, real white plastic is never 1.0."""
    return pbr(stage, path, albedo, roughness, metallic=0.0, **kw)


def metal(stage, path, albedo=(0.55, 0.56, 0.57), roughness=0.42, **kw):
    """Galvanised steel by default."""
    return pbr(stage, path, albedo, roughness, metallic=1.0, **kw)


def fabric(stage, path, albedo=(0.50, 0.49, 0.47), roughness=0.95, **kw):
    """Ground cloth, gloves, rope: rough, almost no specular."""
    kw.setdefault("specular", 0.2)
    return pbr(stage, path, albedo, roughness, metallic=0.0, **kw)


# ---------------------------------------------------------------- transparent cover
def cover(stage, path, direct=0.62, scatter_transmission=(0.62, 0.62, 0.60), scatter_reflection=(0.26, 0.26, 0.25), gloss=1.0,
          roughness=0.12, ior=1.6, dirt=None, dirt_amount=0.5, dirt_color=(0.30, 0.28, 0.20), preview=True):
    """Greenhouse roof or wall sheet: ONE layer of polygons, no thickness. The sun passes with correct frame shadows.
    direct = unscattered transmittance; total = direct + (1 - direct) * scatter_transmission."""
    tex = {} if dirt is None else {"dirt_tex": (str(dirt), "raw")}
    m = mdl_material(stage, path, "SfCover.mdl", "SfCover", textures=tex,
                     colors=dict(scatter_transmission=scatter_transmission, scatter_reflection=scatter_reflection, dirt_color=dirt_color),
                     floats=dict(direct=direct, gloss=gloss, roughness=roughness, ior=ior, dirt_amount=dirt_amount))
    if preview:
        add_preview(stage, m, (0.9, 0.9, 0.9), 0.1, opacity=max(0.05, 1 - direct))
    return m


def glass(stage, path, direct=0.86, **kw):
    """Clear 4 mm greenhouse glass (total transmittance about 0.89)."""
    kw = {"scatter_transmission": (0.25, 0.27, 0.26), "scatter_reflection": (0.30, 0.32, 0.31), "roughness": 0.04, **kw}
    return cover(stage, path, direct, **kw)


def film(stage, path, direct=0.55, **kw):
    """PO / PE greenhouse film with haze (total transmittance about 0.83)."""
    return cover(stage, path, direct, **kw)


def clear_solid_glass(stage, path, color=(0.95, 0.97, 0.96), ior=1.5, roughness=0.0):
    """Small glass objects only (bottle, lens). Never for a roof: it blocks the sun light."""
    return mdl_material(stage, path, "OmniGlass.mdl", "OmniGlass", colors=dict(glass_color=color),
                        floats=dict(glass_ior=ior, frosting_roughness=roughness))
