"""Small test scenes for the render recipe (plain usd-core): python tests/make_render_testscene.py [leaf] [bed]
Writes out/render_test/{leaf_compare,bed}.usda and procedural textures. Not a production asset, only a material test."""
import os, sys
import numpy as np, cv2
from scipy.spatial import cKDTree
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sfgen import usd_materials as M
OUT = os.path.join(ROOT, "out", "render_test"); TEX = os.path.join(OUT, "tex"); os.makedirs(TEX, exist_ok=True)

L, W = 0.075, 0.062         # leaflet length, width
NV = 9                      # secondary vein pairs


def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def save(name, a, gray=False):
    p = os.path.join(TEX, name); a = np.clip(a, 0, 1)
    if a.dtype != np.uint8: a = (a * 255 + .5).astype(np.uint8)
    cv2.imwrite(p, a if a.ndim == 2 else a[..., ::-1]); return p


def fbm(n, seed, octs=5, base=4):
    r = np.random.default_rng(seed); o = np.zeros((n, n), np.float32)
    for i in range(octs):
        k = base * 2 ** i
        o += cv2.resize(r.standard_normal((k, k)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * .55 ** i
    return (o - o.min()) / (o.max() - o.min())


def outline(t):             # half width / W at t = 0..1 without teeth
    return 0.5 * np.sin(np.pi * np.clip(t, 0, 1) ** 0.85) ** 0.62 * (0.80 + 0.32 * t)


def vein_curves():
    c = []
    for i in range(NV):
        t0 = 0.03 + 0.80 * (i / (NV - 1)) ** 0.95
        for s in (-1, 1):
            u = np.linspace(0, 1, 120); t1 = min(0.985, t0 + 0.20 - 0.10 * i / NV)
            t = t0 + (t1 - t0) * (u ** 1.15); x = s * u * outline(np.array([t1]))[0] * 0.97
            c.append(np.stack([x * W, t * L], 1))
    return c


def textures(n=2048, seed=0):
    v, u = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n, indexing="ij"); v = 1 - v
    X = (u - .5) * W; Y = v * L; P = np.stack([X.ravel(), Y.ravel()], 1)
    d1 = np.abs(X) / (0.00055 * (1.15 - Y / L))
    sec = np.concatenate(vein_curves()); D, _ = cKDTree(sec).query(P, workers=8); D = D.reshape(n, n); d2 = D / 0.00028
    r = np.random.default_rng(seed); g = 78                                              # reticulation cells
    pts = np.stack(np.meshgrid(np.arange(g), np.arange(g)), -1).reshape(-1, 2) + r.random((g * g, 2)); pts = pts / g * [W, L] - [W / 2, 0]
    F, _ = cKDTree(pts).query(P, k=2, workers=8); ret = ((F[:, 1] - F[:, 0]) / 0.00016).reshape(n, n)
    g = 26; pts = np.stack(np.meshgrid(np.arange(g), np.arange(g)), -1).reshape(-1, 2) + r.random((g * g, 2)); pts = pts / g * [W, L] - [W / 2, 0]
    F, _ = cKDTree(pts).query(P, k=2, workers=8); ter = ((F[:, 1] - F[:, 0]) / 0.00025).reshape(n, n)
    e = lambda d: np.exp(-d.astype(np.float32) ** 2)
    m1, m2, m3, m4 = e(d1), e(d2), e(ter) * .6, e(ret) * .35
    vein = np.maximum.reduce([m1, m2 * .85, m3 * .5, m4 * .5])
    nz, nz2 = fbm(n, seed + 1), fbm(n, seed + 2, 7, 24)
    var = (0.80 + 0.40 * nz) * (0.92 + 0.16 * nz2)
    top = np.array([0.040, 0.078, 0.032])[None, None] * var[..., None]; vt = np.array([0.115, 0.185, 0.070])
    top = top * (1 - vein[..., None] * .55) + vt * vein[..., None] * .55
    bot = np.array([0.215, 0.285, 0.150])[None, None] * (0.9 + .2 * nz[..., None]); vb = np.array([0.36, 0.44, 0.25])
    bot = bot * (1 - vein[..., None] * .7) + vb * vein[..., None] * .7
    tr = np.clip((0.62 + 0.45 * nz) * (1 - .25 * m3 - .2 * m4 - .35 * m2 - .5 * m1), 0, 1)[..., None] * np.array([1, 1, 1.])
    out = [save("leaf_top.png", srgb(top)), save("leaf_bottom.png", srgb(bot)), save("leaf_trans.png", srgb(tr))]
    h = -(m1 * 1.6e-4 + m2 * 1.3e-4 + m3 * 0.7e-4 + m4 * 0.5e-4) + nz2 * 2.0e-5           # veins are grooves on the top side
    gy, gx = np.gradient(cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.2)); nx, ny = -gx / (W / n), gy / (L / n)
    N = np.stack([nx, ny, np.ones_like(nx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    out += [save("leaf_normal.png", N * .5 + .5), save("leaf_rough.png", np.clip(.5 + .22 * (nz2 - .5) + .12 * vein, 0, 1))]
    # fruit: albedo with pale achenes and dimples
    m = 2048; alb = np.ones((m, m, 3), np.float32) * np.array([0.50, 0.016, 0.010]); hh = np.zeros((m, m), np.float32)
    vv = 1 - (np.arange(m) + .5) / m; top_f = np.clip((vv - .80) / .2, 0, 1)[:, None, None]
    alb = alb * (1 - .55 * top_f) + np.array([0.75, 0.36, 0.22]) * .55 * top_f; alb *= (0.8 + .4 * fbm(m, 5))[..., None]
    rows = 15; ach = np.zeros((m, m), np.float32)
    for i in range(rows):
        th = (i + 1) / (rows + 1); k = max(3, int(24 * np.sin(np.pi * th)))
        for j in range(k):
            cx = ((j + .5 * (i % 2) + r.normal() * .06) / k) % 1 * m; cy = (th + r.normal() * .004) * m; sx = 1 / max(np.sin(np.pi * th), .2)
            for o in (-m, 0, m):
                if -80 < cx + o < m + 80:
                    cv2.ellipse(hh, (int(cx + o), int(cy)), (int(26 * sx), 34), 0, 0, 360, 1, -1); cv2.ellipse(ach, (int(cx + o), int(cy)), (int(6.5 * sx), 15), 0, 0, 360, 1, -1)
    hh = cv2.GaussianBlur(hh, (0, 0), 20); hh /= hh.max(); ach = cv2.GaussianBlur(ach, (0, 0), 1.2)
    alb = alb * (1 - ach[..., None]) + np.array([0.62, 0.36, 0.07]) * ach[..., None]; alb *= (1 - .15 * hh * (1 - ach))[..., None]
    H = -hh * 4.5e-4 + ach * 2.2e-4 + fbm(m, 7, 7, 32) * 1.5e-5; gy, gx = np.gradient(H.astype(np.float32)); nx, ny = -gx / (0.09 / m), gy / (0.045 / m)
    N = np.stack([nx, ny, np.ones_like(nx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    out += [save("fruit_albedo.png", srgb(alb)), save("fruit_normal.png", N * .5 + .5)]
    # white plastic with dirt
    a = 0.66 * np.ones((n, n, 3)) * np.array([1, .995, .965]); a *= (0.93 + .09 * fbm(n, 9))[..., None]; sp = np.zeros((n, n), np.uint8)
    for _ in range(420): cv2.circle(sp, tuple(int(q) for q in r.integers(0, n, 2)), int(r.integers(1, 4)), 255, -1)
    a *= (1 - .75 * cv2.GaussianBlur(sp, (0, 0), .8) / 255.)[..., None]; st = np.clip(fbm(n, 11, 6, 6) - .62, 0, 1) * 2; a = a * (1 - st[..., None] * .5) + np.array([.35, .27, .15]) * st[..., None] * .5
    out += [save("gutter.png", srgb(a))]
    return out


def leaf_mesh(stage, path, seed=0, nu=96, nv=140, fold=0.35, droop=0.9, pleat=0.0011, wave=0.004):
    r = np.random.default_rng(seed); t = np.linspace(0.0, 1.0, nv); s = np.linspace(-1, 1, nu)
    S, T = np.meshgrid(s, t); wt = outline(T); k = NV * 1.0
    tooth = np.abs(((T * 11 + .15 * np.sign(S) + 0.08 * np.sin(17 * T + seed)) % 1) - .35) ; prof = 1 - 0.20 * (tooth / .65) ** 1.6 * (T > .06)
    edge = np.abs(S) ** 6
    x = S * wt * W * (1 - edge + edge * prof); y = T * L + 0.004 * edge * (tooth < .3) * (1 - T)
    tip = np.where(T > .97, 1, 1.0); x *= tip
    # pleats between secondary veins, fold on the midrib, droop to the tip
    ph = (T - 0.20 * np.abs(S) ** 1.15 * (1 - .5 * T)) * NV / 0.80
    z = -np.abs(np.cos(np.pi * ph)) ** 0.7 * 0 + pleat * (0.5 - np.abs(np.cos(np.pi * ph)) ** 2) * np.minimum(1, 4 * np.abs(S)) * (1 - .4 * T)
    z += np.abs(x) * np.tan(fold) * (1 - .45 * np.abs(S)) + wave * np.abs(S) ** 2 * np.sin(6.0 * T + r.uniform(0, 6) + np.sign(S))
    a = droop * (y / L) ** 1.3 / 1.0; R = L / max(droop, 1e-3)
    yy = R * np.sin(droop * y / L); zz = -R * (1 - np.cos(droop * y / L)); cy, cz = np.sin(droop * y / L), np.cos(droop * y / L)
    pts = np.stack([x, yy + z * cy, zz + z * cz], -1).reshape(-1, 3)
    i = np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1); q = np.stack([i, i + 1, i + nu + 1, i + nu], -1).reshape(-1, 4)
    uv = np.stack([x / W + .5, y / L], -1).reshape(-1, 2)
    return add_mesh(stage, path, pts, q, uv)


def add_mesh(stage, path, pts, quads, uv):
    m = UsdGeom.Mesh.Define(stage, path); n = np.zeros_like(pts); a, b, c, d = (pts[quads[:, j]] for j in range(4)); fn = np.cross(c - a, d - b)
    for j in range(4): np.add.at(n, quads[:, j], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32))); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.astype(np.int32).ravel())); m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32))); m.SetNormalsInterpolation("vertex")
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True); m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(m.GetPointsAttr().Get()))
    return m


def fruit_mesh(stage, path, h=0.036, w=0.030, seed=0, nu=96, nv=72):
    r = np.random.default_rng(seed); th = np.linspace(0, np.pi, nv); ph = np.linspace(0, 2 * np.pi, nu + 1); P, T = np.meshgrid(ph, th)
    rad = np.sin(T) ** .9 * (0.5 * w) * (1 + .28 * np.cos(T)) * (1 + .05 * np.sin(2 * P + r.uniform(0, 6)) + .03 * np.sin(3 * P))
    pts = np.stack([rad * np.cos(P), rad * np.sin(P), h * .5 * (np.cos(T) - 1)], -1).reshape(-1, 3); w1 = nu + 1
    i = np.arange(nv - 1)[:, None] * w1 + np.arange(nu); q = np.stack([i, i + w1, i + w1 + 1, i + 1], -1).reshape(-1, 4)
    return add_mesh(stage, path, pts, q, np.stack([P / (2 * np.pi), 1 - T / np.pi], -1).reshape(-1, 2))


def xf(prim, t=(0, 0, 0), r=(0, 0, 0), s=None):
    x = UsdGeom.Xformable(prim); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t))); x.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, r)))
    if s is not None: x.AddScaleOp().Set(Gf.Vec3f(*s))


def box(stage, path, c, size, mat, label=None):
    x, y, z = np.array(size) / 2; p = []; q = []; uv = []
    for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        e = np.eye(3); a, b = e[(ax + 1) % 3], e[(ax + 2) % 3]; hs = np.array(size) / 2; k = len(p)
        o = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; o = o if sg > 0 else o[::-1]
        for i, j in o:
            v = (e[ax] * sg + a * i + b * j) * hs; p.append(v); uv.append((v @ a, v @ b))
        q.append([k, k + 1, k + 2, k + 3])
    m = add_mesh(stage, path, np.array(p) + np.array(c), np.array(q), np.array(uv)); M.bind(m, mat)
    if label: M.add_label(m, label)
    return m


def new(name):
    p = os.path.join(OUT, name + ".usda")
    if os.path.exists(p): os.remove(p)
    st = Usd.Stage.CreateNew(p); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim()); return st


def T(n): return os.path.join(TEX, n)


def cam_json(name, cams):
    import json; json.dump(cams, open(os.path.join(OUT, name + "_cams.json"), "w"), indent=1)


def scene_leaf():
    st = new("leaf_compare")
    a = dict(top_albedo=T("leaf_top.png"), bottom_albedo=T("leaf_bottom.png"), normal=T("leaf_normal.png"))
    mats = [M.leaf_material(st, "/World/Looks/pbr", backend="omnipbr", **a), M.leaf_material(st, "/World/Looks/preview", backend="preview", **a),
            M.leaf_material(st, "/World/Looks/osurf", backend="omnisurface", **a),
            M.leaf_material(st, "/World/Looks/sf", transmission=T("leaf_trans.png"), roughness=T("leaf_rough.png"), **a)]
    for row, tilt in enumerate((0, 1)):                 # row 0: upper side towards +Z, row 1: flipped
        for i, m in enumerate(mats):
            g = UsdGeom.Xform.Define(st, f"/World/leaf_{row}_{i}"); lm = leaf_mesh(st, f"/World/leaf_{row}_{i}/m", seed=3); M.bind(lm, m); M.add_label(g, "leaf")
            xf(g, (-.12 + i * .08, -.04 + row * .10, .30), (0, 180 * tilt, 0) if tilt else (0, 0, 0))
    fl = M.plastic(st, "/World/Looks/white"); box(st, "/World/floor", (0, 0, -.01), (1.2, 1.2, .02), fl, "floor")
    cam_json("leaf_compare", {"top": dict(eye=[0, -.02, .72], target=[0, .05, .30], hfov=50), "below": dict(eye=[0, .05, .03], target=[0, .055, .30], hfov=72)})
    st.Save()


def scene_bed(roof="film", name="bed", frame=True, backend="sfleaf"):
    st = new(name); r = np.random.default_rng(1)
    a = dict(top_albedo=T("leaf_top.png"), bottom_albedo=T("leaf_bottom.png"), normal=T("leaf_normal.png"), transmission=T("leaf_trans.png"), roughness=T("leaf_rough.png"))
    leafm = [M.leaf_material(st, f"/World/Looks/leaf{i}", top_tint=tuple(np.array([1, 1, 1]) * r.uniform(.8, 1.35) * [r.uniform(.9, 1.25), 1, r.uniform(.85, 1.1)]), transmission_scale=r.uniform(.8, 1.4), backend=backend, **a) for i in range(5)]
    old = M.leaf_material(st, "/World/Looks/old", top_tint=(3.2, .95, .8), bottom_tint=(1.1, .55, .4), transmission_tint=M.LEAF_T_OLD, roughness_top=.7, **a)
    fr = [M.fruit_material(st, "/World/Looks/fruit_cheap", T("fruit_albedo.png"), normal=T("fruit_normal.png")), M.fruit_material(st, "/World/Looks/fruit_sss", T("fruit_albedo.png"), normal=T("fruit_normal.png"), sss=True)]
    gut = M.plastic(st, "/World/Looks/gutter", T("gutter.png")); dark = M.fabric(st, "/World/Looks/substrate", (.018, .013, .010)); steel = M.metal(st, "/World/Looks/steel")
    cloth = M.fabric(st, "/World/Looks/cloth", (.55, .54, .50)); pet = M.leaf_material(st, "/World/Looks/petiole", (.16, .24, .055), (.16, .24, .055), transmission_tint=(.03, .05, .005), roughness_top=.5)
    box(st, "/World/gutter_front", (0, -.13, .92), (3, .004, .20), gut, "gutter"); box(st, "/World/gutter_lip", (0, -.142, 1.018), (3, .028, .012), gut, "gutter"); box(st, "/World/gutter_back", (0, .13, .92), (3, .004, .20), gut, "gutter")
    box(st, "/World/substrate", (0, 0, .98), (3, .255, .04), dark, "substrate"); box(st, "/World/floor", (0, 0, -.01), (14, 14, .02), cloth, "floor")
    k = 0
    for i in range(150):
        x = r.uniform(-.75, .75); out = r.random() < .55; g = UsdGeom.Xform.Define(st, f"/World/leaf_{i}"); lm = leaf_mesh(st, f"/World/leaf_{i}/m", seed=i, nu=64, nv=96, fold=r.uniform(.1, .5), droop=r.uniform(.3, 1.4))
        isold = r.random() < .05; M.bind(lm, old if isold else leafm[r.integers(5)]); M.add_label(g, "old_leaf" if isold else "leaf")
        y = r.uniform(-.17, -.08) if out else r.uniform(-.06, .16); z = r.uniform(.98, 1.05) if out else r.uniform(1.03, 1.14)
        xf(g, (x, y, z), (r.uniform(-65, 5) if out else r.uniform(-10, 35), r.uniform(-30, 30), 180 + r.uniform(-60, 60) if out else r.uniform(0, 360)), (float(q := r.uniform(.8, 1.35)),) * 3)
    for i in range(12):
        x = -.33 + i * .06 + r.uniform(-.01, .01); z = r.uniform(.80, .90); g = UsdGeom.Xform.Define(st, f"/World/fruit_{i}"); m = fruit_mesh(st, f"/World/fruit_{i}/m", seed=i, h=r.uniform(.03, .045), w=r.uniform(.026, .034))
        M.bind(m, fr[i % 2]); M.add_label(g, "ripe_fruit"); xf(g, (x, -.175 + r.uniform(-.015, .01), z), (r.uniform(-12, 12), r.uniform(-12, 12), r.uniform(0, 360)))
        c = UsdGeom.Cylinder.Define(st, f"/World/ped_{i}"); c.CreateRadiusAttr(.0012); c.CreateHeightAttr(1.02 - z); xf(c, (x, -.172, (1.02 + z) / 2)); M.bind(c, pet); M.add_label(c, "peduncle")
    if frame:                                                              # small gable house 6 x 12 m, eave 3 m, ridge 4.5 m
        for xx in np.arange(-6, 6.01, 1.5):
            for sgn in (-1, 1): box(st, f"/World/frame/post_{int(xx*10)+100}_{sgn+1}", (xx, sgn * 3, 1.5), (.05, .05, 3), steel, "structure")
            for sgn in (-1, 1):
                b = box(st, f"/World/frame/raft_{int(xx*10)+100}_{sgn+1}", (0, 0, 0), (.04, np.hypot(3, 1.5), .06), steel, "structure"); xf(b, (xx, sgn * 1.5, 3.75), (-sgn * np.degrees(np.arctan2(1.5, 3)), 0, 0))
        for j, yy in enumerate((-3, -2, -1, 0, 1, 2, 3)): box(st, f"/World/frame/purlin_{j}", (0, yy, 3 + 1.5 * (1 - abs(yy) / 3) + .04), (12, .04, .04), steel, "structure")
    if roof != "none":
        rm = dict(film=lambda: M.film(st, "/World/Looks/roof"), film_noshadow=lambda: M.film(st, "/World/Looks/roof"), glass=lambda: M.glass(st, "/World/Looks/roof"),
                  omniglass=lambda: M.mdl_material(st, "/World/Looks/roof", "OmniGlass.mdl", "OmniGlass", colors=dict(glass_color=(.95, .97, .96)), bools=dict(thin_walled=True)),
                  opacity=lambda: _opac(st))[roof]()
        for j, (y0, z0, y1, z1) in enumerate(((-3, 3.08, 0, 4.58), (0, 4.58, 3, 3.08), (-3, 0, -3, 3.08), (3, 3.08, 3, 0))):
            m = add_mesh(st, f"/World/roof/p{j}", np.array([[-6, y0, z0], [6, y0, z0], [6, y1, z1], [-6, y1, z1.real]]), np.array([[0, 1, 2, 3]]), np.array([[0, 0], [12, 0], [12, 3], [0, 3.]]))
            M.bind(m, rm); M.add_label(m, "structure")
            if roof == "film_noshadow": UsdGeom.PrimvarsAPI(m).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool, "constant").Set(True)
    cam_json(name, {"front": dict(eye=[.05, -.62, 1.12], target=[.05, -.12, .93], hfov=48), "close": dict(eye=[-.12, -.36, .90], target=[-.10, -.16, .88], hfov=55),
                    "wide": dict(eye=[2.4, -1.6, 1.25], target=[-1.0, .3, 1.25], hfov=70), "under": dict(eye=[-.1, -.34, .80], target=[-.05, -.05, 1.06], hfov=60)})
    st.Save()


def scene_fruit():
    st = new("fruit_compare"); a = dict(albedo=T("fruit_albedo.png"), normal=T("fruit_normal.png")); L_ = "/World/Looks/"
    v = [dict(), dict(coat_roughness=.28), dict(sss=True, sss_radius_m=.0004), dict(sss=True), dict(sss=True, sss_radius_m=.004), dict(sss=True, sss_weight=1.0)]
    ms = [M.fruit_material(st, f"{L_}f{i}", **a, **k) for i, k in enumerate(v)] + [M.pbr(st, L_ + "pbr", a["albedo"], .3, normal=a["normal"])]
    for i, m in enumerate(ms):
        f = fruit_mesh(st, f"/World/f{i}", seed=4); M.bind(f, m); xf(f, (-.135 + .045 * i, 0, .06), (6, 0, 90))
    w = M.plastic(st, L_ + "w"); box(st, "/World/floor", (0, 0, -.01), (1, 1, .02), w); box(st, "/World/wall", (0, .12, .1), (1, .01, .3), w); st.Save()


def _opac(st):
    m = M.pbr(st, "/World/Looks/roof", (.8, .8, .8), .15); sh = UsdShade.Shader(st.GetPrimAtPath("/World/Looks/roof/Shader"))
    sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True); sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(.18); return m


if __name__ == "__main__":
    a = sys.argv[1:] or ["tex", "leaf", "bed"]
    if "tex" in a or not os.path.exists(T("gutter.png")): textures()
    if "leaf" in a: scene_leaf()
    if "bed" in a: scene_bed()
    if "fruit" in a: scene_fruit()
    if "cost" in a:
        for k in ("sfleaf", "omnisurface", "omnipbr", "preview"): scene_bed("film", "bed_leaf_" + k, backend=k)
    if "roofs" in a:
        for k in ("none", "film", "film_noshadow", "glass", "omniglass", "opacity"): scene_bed(k, "bed_" + k)
    print("done", a)
