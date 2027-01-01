"""Thin wrapper USDs for assets_src/props: reference the original geometry, replace every material by a plain UsdPreviewSurface (JPG/PNG maps), drop MaterialX.
Output: assets_src/prepared/props/<id>.usda   run: .venv/bin/python sfgen/wrap_props.py"""
import glob, os, re
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf
ROOT = os.path.abspath(os.path.dirname(__file__) + '/../assets_src'); SRC = ROOT + '/props'; DST = ROOT + '/prepared/props'; os.makedirs(DST, exist_ok=True)
def files_of(mat):
    out = set()
    for p in Usd.PrimRange(mat.GetPrim(), Usd.TraverseInstanceProxies()):
        for at in p.GetAttributes():
            v = at.Get()
            if isinstance(v, Sdf.AssetPath) and v.path: out.add(os.path.basename(v.path))
    return out
def pick(have, stem_files, keys):
    """find a jpg/png in the texture folder that belongs to this material for one of the map keys"""
    all_ = [re.sub(r'^(.*)_(?:diff|diffuse|col|color|nor|normal|rough|roughness|metal|metallic|alpha|opacity|mask|arm|ao|translucent|sss|sheen|spec|disp|emission|emissive)(?:_|\.).*$', r'\1', f, flags=re.I) for f in stem_files]; stems = sorted(set(all_), key=lambda q: (-all_.count(q), len(q)))      # the main map set shares its stem most often; variants (dry, dead) do not
    for k in keys:
        for s in stems:
            for f in sorted(have):
                if f.lower().startswith(s.lower() + '_' + k) and f.lower().endswith(('.jpg', '.png')): return f
    return None
rep = []
for d in sorted(os.listdir(SRC)):
    u = sorted(glob.glob(f'{SRC}/{d}/*.usd*'))
    if not u: continue
    src = Usd.Stage.Open(u[0]); dp = src.GetDefaultPrim(); name = re.sub(r'\W', '_', d); name = name if not name[0].isdigit() else '_' + name
    if os.path.exists(f'{DST}/{name}.usda'): os.remove(f'{DST}/{name}.usda')
    st = Usd.Stage.CreateNew(f'{DST}/{name}.usda'); UsdGeom.SetStageMetersPerUnit(st, UsdGeom.GetStageMetersPerUnit(src)); UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(src))
    x = UsdGeom.Xform.Define(st, '/' + name); st.SetDefaultPrim(x.GetPrim()); g = st.DefinePrim(f'/{name}/geo'); g.GetReferences().AddReference(f'../../props/{d}/{os.path.basename(u[0])}'); have = os.listdir(f'{SRC}/{d}/textures') if os.path.isdir(f'{SRC}/{d}/textures') else []
    if d.startswith('3D'): st.GetRootLayer().Save(); rep.append((d, 'ambientCG, already UsdPreviewSurface')); continue
    n = 0; note = []
    for p in list(Usd.PrimRange(g)):
        if not p.IsA(UsdShade.Material): continue
        m = UsdShade.Material(p); fs = files_of(m); T = {k: pick(have, fs, v) for k, v in dict(diff=['diff', 'diffuse', 'col'], nor=['nor_gl', 'nor'], arm=['arm'], rough=['rough'], metal=['metal'], op=['alpha', 'opacity', 'mask']).items()}
        cd = sorted(f for f in fs if re.search(r'_(diff|col)', f)); note += [f'{p.GetName()}: chose {T["diff"]} from {cd}'] if len(cd) > 1 else []
        base = p.GetPath(); sh = UsdShade.Shader.Define(st, base.AppendChild('SF_Surface')); sh.CreateIdAttr('UsdPreviewSurface'); uv = UsdShade.Shader.Define(st, base.AppendChild('SF_UV')); uv.CreateIdAttr('UsdPrimvarReader_float2')
        pv = 'st'
        for q in Usd.PrimRange(g):
            if q.IsA(UsdGeom.Mesh):
                b = UsdShade.MaterialBindingAPI(q).ComputeBoundMaterial()[0]
                if b and b.GetPath() == base or any(UsdShade.MaterialBindingAPI(c).GetDirectBinding().GetMaterialPath() == base for c in q.GetChildren()):
                    c = [v.GetPrimvarName() for v in UsdGeom.PrimvarsAPI(q).GetPrimvars() if v.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array)]
                    if c: pv = 'st' if 'st' in c else c[0]
                    break
        uv.CreateInput('varname', Sdf.ValueTypeNames.String).Set(pv); uvo = uv.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        def tex(key, f, cs, scale=None, bias=None):
            t = UsdShade.Shader.Define(st, base.AppendChild('SF_' + key)); t.CreateIdAttr('UsdUVTexture'); t.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(f'../../props/{d}/textures/{f}'); t.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(cs)
            for w in ('wrapS', 'wrapT'): t.CreateInput(w, Sdf.ValueTypeNames.Token).Set('repeat')
            if scale: t.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale)); t.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
            t.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uvo); return t
        F = Sdf.ValueTypeNames.Float; I = lambda n, t: sh.CreateInput(n, t)
        if T['diff']: I('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex('diff', T['diff'], 'sRGB').CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        else: note.append(f'{p.GetName()}: no colour map'); I('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.6, .6, .6))
        if T['nor']: I('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex('nor', T['nor'], 'raw', (2, 2, 2, 1), (-1, -1, -1, 0)).CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        if T['arm']:
            t = tex('arm', T['arm'], 'raw'); I('occlusion', F).ConnectToSource(t.CreateOutput('r', F)); I('roughness', F).ConnectToSource(t.CreateOutput('g', F)); I('metallic', F).ConnectToSource(t.CreateOutput('b', F))
        elif T['rough']: I('roughness', F).ConnectToSource(tex('rough', T['rough'], 'raw').CreateOutput('r', F))
        else: I('roughness', F).Set(.5); note.append(f'{p.GetName()}: no roughness map')
        if T['op']: I('opacity', F).ConnectToSource(tex('op', T['op'], 'raw').CreateOutput('r', F)); I('opacityThreshold', F).Set(.5)
        so = sh.CreateOutput('surface', Sdf.ValueTypeNames.Token); m.CreateSurfaceOutput().ConnectToSource(so)
        for o in ('outputs:mtlx:surface', 'outputs:mtlx:displacement', 'outputs:displacement'):
            if p.HasAttribute(o): p.GetAttribute(o).SetConnections([])
        n += 1
    st.GetRootLayer().Save(); rep.append((d, f'{n} materials' + (' | ' + '; '.join(note) if note else '')))
for r in rep: print(*r, sep=': ')
