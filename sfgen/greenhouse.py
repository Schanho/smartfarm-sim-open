"""Glass greenhouse shell and strawberry bench modules as reusable USD parts (instanced by the scene builder).

World frame: beds run along X, spans across Y, floor z = 0. Numbers: docs/research_strawberry_greenhouse.md.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom

from . import hardkit as H, usd_materials as UM, usd_plant as UP
from .meshkit import Mesh, bezier, curve_noise, merge, rot, tube, value_noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = os.path.join(ROOT, "assets_src")
BAY, SPAN, EAVE = 4.0, 8.0, 4.6                       # post pitch along X, span width, gutter height
BED_H = 0.98                                          # substrate surface above the floor
ROW = 0.10                                            # crowns at +-ROW from the bed centre; lip crest at ROW + 0.052
BED_PITCH = 1.333


def _find(d, *keys):
    for r, _, fs in os.walk(d):
        for f in sorted(fs):
            if all(k in f.lower() for k in keys) and f.lower().endswith((".jpg", ".png")):
                return os.path.join(r, f)
    return None


def acg(i):
    d = f"{A}/pbr/{i}"; return dict(albedo=_find(d, "color") or _find(d, "diff"), rough=_find(d, "rough"), normal=_find(d, "normalgl") or _find(d, "nor_gl"))


def prep(n, v):
    d = f"{A}/prepared/materials/{n}/{v}"; return dict(albedo=d + "_albedo.png", rough=d + "_roughness.png", normal=d + "_normal.png")


def materials(st, root):
    """name -> creator, created lazily."""
    G, W, P6, P10 = acg("Metal061C"), acg("Metal037"), acg("Plastic006"), acg("Plastic013A"); c1, c2, gu, gt, su = prep("ground_cloth_white", "ground_cloth_white_v1"), prep("ground_cloth_white", "ground_cloth_white_v2"), prep("gutter_white_plastic", "gutter_white_trim_v1"), prep("gutter_white_plastic", "gutter_white_tile"), prep("substrate_coco_peat", "substrate_coco_peat_v1")
    p = lambda t, s, f=UM.pbr, **k: (lambda path: f(st, path, t["albedo"], t["rough"], normal=t["normal"], uv_scale=s, **k)); c = lambda col, r, f=UM.pbr, **k: (lambda path: f(st, path, col, r, **k))
    M = dict(galv=p(G, (1.6, 1.6), UM.metal, albedo_tint=(.74, .76, .78)), galv_old=p(W, (2, 2), UM.metal, albedo_tint=(1.5, 1.5, 1.5)), alu=c((.62, .63, .64), .38, UM.metal), white_paint=c((.66, .66, .64), .42), gutter=p(gu, (1, 2)), gutter_in=p(gt, (1, 2)), cloth1=p(c1, (.5, .5), UM.fabric), cloth2=p(c2, (.5, .5), UM.fabric),
             substrate=p(su, (2, 2), UM.fabric), black_pipe=c((.018, .018, .019), .42), twine=c((.20, .46, .66), .6), white_pipe=c((.60, .60, .57), .35), glass=lambda path: UM.film(st, path, .50, scatter_transmission=(.70, .70, .69), roughness=.10), film=lambda path: UM.film(st, path, .10, scatter_transmission=(.62, .63, .62), roughness=.22), screen=c((.62, .62, .60), .7),
             screen_alu=c((.55, .55, .56), .45, UM.metal), yellow=c((.75, .55, .03), .45), rubber=c((.03, .03, .03), .7), grey=c((.32, .33, .34), .5), blue_plastic=c((.03, .10, .32), .4), soil_out=p(acg("Ground048"), (.5, .5), UM.fabric), led=c((.85, .85, .85), .4), red=c((.45, .02, .02), .4), white_tag=c((.7, .7, .68), .5))
    cache = {}

    def get(k):
        if k not in cache:
            cache[k] = M[k](f"{root}/Looks/{k}")
        return cache[k]
    return get


class Part:
    """One USD file made of merged meshes per material and label."""

    def __init__(self, path, root="/part"):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.path = path; self.st = Usd.Stage.Open(path) if os.path.exists(path) else Usd.Stage.CreateNew(path); self.st.GetRootLayer().Clear(); self.root = root
        UsdGeom.SetStageUpAxis(self.st, "Z"); UsdGeom.SetStageMetersPerUnit(self.st, 1.0); r = UsdGeom.Xform.Define(self.st, root); self.st.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(self.st, root + "/Looks"); self.get = materials(self.st, root); self.b = {}

    def add(self, m, label="structure", mat=None, collide=False):
        for x in (m if isinstance(m, (list, tuple)) else [m]):
            self.b.setdefault((mat or x.mat, label, collide), []).append(x)
        return self

    def save(self):
        from pxr import UsdPhysics
        n = 0
        for (mat, label, col), ms in self.b.items():
            g = UP.add_mesh(self.st, f"{self.root}/{label}_{mat}" + ("_c" if col else ""), merge(ms, mat), self.get(mat), label); n += sum(len(m.tris()) for m in ms)
            if col:
                UsdPhysics.CollisionAPI.Apply(g.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("none")
        self.st.GetRootLayer().Save(); return n


# ---- bench -----------------------------------------------------------------------------------------
def gutter_profile():
    """Half profile of the white folded gutter from the inside bottom over the lip to the outside bottom centre; (y outwards, z), 0 = crown line / substrate."""
    lip = [(-.044, -.030), (-.0445, .012)] + [(-.0525 + .0082 * np.cos(a), .0135 + .0082 * np.sin(a)) for a in np.radians(np.linspace(0, 200, 11))]
    out = [(-.0600, -.001), (-.0575, -.006), (-.0560, -.046), (-.0572, -.0500), (-.0660, -.0545), (-.0672, -.0570), (-.0668, -.0625), (-.0615, -.0660), (-.0600, -.0690), (-.0575, -.1230), (-.0560, -.1290), (-.0510, -.1330), (.02, -.1370), (.10, -.1380)]
    return np.array(lip + out)


def bench(path, L=4.0, seed=0):
    """Bench module of length L centred on y = 0 (bed centre), x in [0, L], z = 0 at the floor."""
    rng = np.random.default_rng(seed); P = Part(path); h = gutter_profile(); half = np.stack([h[:, 0] - ROW, h[:, 1]], 1); n = len(half)
    segs = 10; x = np.linspace(0, L, segs + 1); wob = .0012 * np.sin(np.linspace(0, np.pi, segs + 1))[:, None]; per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))])
    for sg in (1, -1):
        ang = np.degrees(np.arccos(np.clip(np.sum(H.unit(np.diff(half, axis=0))[:-1] * H.unit(np.diff(half, axis=0))[1:], -1), -1, 1))); cols = [0]; F = []; pr = 0
        for i in range(1, n):
            cols.append(i); F.append((len(cols) - 2, len(cols) - 1))
            if i < n - 1 and ang[i - 1] > 30:
                cols.append(i)
        C = half[cols]; V = np.stack(np.broadcast_arrays(x[:, None], sg * C[None, :, 0] + 0 * wob, BED_H + C[None, :, 1] + wob * .6), -1); tot = per[-1]; low = per[int(np.argmin(np.hypot(h[:, 0] + .0510, h[:, 1] + .1330)))]; uv = np.stack(np.broadcast_arrays(x[:, None] + (0 if sg > 0 else .37) + rng.uniform(0, 1), np.abs(low - per[cols])[None]), -1)   # 1:1 in metres, v = 0 at the lower edge
        k = len(cols); f = np.array([[r * k + a, (r + 1) * k + a, (r + 1) * k + b, r * k + b] for r in range(segs) for a, b in F]); m = Mesh(V.reshape(-1, 3), f if sg < 0 else f[:, ::-1], uv.reshape(-1, 2), "gutter"); P.add(m, "gutter", collide=True)
    for xj in (.012,):                                                                    # joint band between gutter pieces
        for sg in (1, -1):
            q = [(sg * (a - .0012 * (1 if a < -ROW else 0)), b) for a, b in half[12:22]]; P.add(H.extrude(q, [xj, 0, BED_H], [xj + .03, 0, BED_H], closed=False, mat="gutter_in"), "gutter")
    # substrate surface with real relief from the height map
    hm = cv2.imread(f"{A}/prepared/materials/substrate_coco_peat/substrate_coco_peat_v1_height.png", -1).astype(np.float32); hm = cv2.resize(hm if hm.ndim == 2 else hm[..., 0], (512, 512), interpolation=cv2.INTER_AREA); hm = (hm - hm.min()) / (hm.max() - hm.min()) * .0149 - .0074; hm -= hm.mean()
    nx, ny = int(L / .006), 50; X, Y = np.meshgrid(np.linspace(0, L, nx), np.linspace(-(ROW + .044), ROW + .044, ny), indexing="ij"); big = value_noise((nx, ny), 14, rng, 3); big = big * np.sin(np.linspace(0, np.pi, nx))[:, None] ** .3
    U, Vv = X / .5, (Y + .25) / .5; z = cv2.remap(hm, ((U % 1) * 511).astype(np.float32), ((1 - Vv % 1) * 511).astype(np.float32), cv2.INTER_LINEAR); Z = BED_H + .8 * z + .0045 * big - .006 * (np.abs(Y) / ROW) ** 6 * .12
    P.add(Mesh(np.stack([X, Y, Z], -1).reshape(-1, 3), H.grid_faces(nx, ny)[:, ::-1], np.stack([X, Y + .25], -1).reshape(-1, 2), "substrate"), "substrate", collide=False)
    # drip hose with emitters, slightly wandering
    for y0 in (-.035, .035):
        t = np.linspace(0, L, 60); c = np.stack([t, y0 + .006 * curve_noise(60, 5, rng) * np.sin(np.pi * t / L), BED_H + .010 + .002 * curve_noise(60, 7, rng) * np.sin(np.pi * t / L)], 1); P.add(tube(c, .0078, 10, "black_pipe", uv_scale=(.05, 1)), "structure")
        for xd in np.arange(.09 + (.04 if y0 > 0 else 0), L, .175):                           # button drippers, 4 l/h
            q = [xd, y0 + np.sign(y0) * .007, BED_H + .013]; P.add(H.pipe(q, np.array(q) + [0, np.sign(y0) * .011, .004], .0062, 10, "red" if int(xd * 10) % 2 else "black_pipe"))
    # string holders and blue strings on both sides
    for sg in (1, -1):
        for xs in np.arange(.5, L, 1.0):
            y = sg * (ROW + .040); w = bezier([xs, y - sg * .012, BED_H - .04], [xs, y - sg * .012, BED_H + .06], [xs, y, BED_H + .05], [xs, y + sg * .010, BED_H + .088], 12); P.add(tube(w, .0014, 7, "galv"), "structure"); a = np.linspace(0, 5.2, 12); P.add(tube(np.stack([0 * a + xs, y + sg * (.010 + .004 * np.sin(a)), BED_H + .092 - .004 * np.cos(a)], 1), .0014, 6, "galv"), "structure")
        for i, xs in enumerate(np.arange(0, L, 1.0)):
            P.add(H.twine([xs, sg * (ROW + .050), BED_H + .092], [xs + 1.0, sg * (ROW + .050), BED_H + .092], .0015, sag=rng.uniform(.004, .012), rng=rng), "string")
    # legs: square galvanised post with a clamp, cross piece and side rails
    for xl in (L * .25, L * .75):
        P.add(H.beam([xl, 0, 0], [xl, 0, BED_H - .145], .050, .050, .004, (0, 1, 0)), collide=True); P.add(H.beam([xl, 0, .33], [xl, 0, .375], .057, .057, .004, (0, 1, 0))); P.add(H.beam([xl, 0, .0], [xl, 0, .045], .058, .058, .004, (0, 1, 0), "galv_old")); P.add(H.beam([xl, -.165, BED_H - .160], [xl, .165, BED_H - .160], .030, .030, .003))
        for sg in (1, -1):
            P.add(H.pipe([xl + .030, 0, .355], [xl + .036, 0, .355], .008, 6, "galv_old")); P.add(H.beam([xl, sg * .158, BED_H - .172], [xl, sg * .158, BED_H - .118], .004, .030, .0015, (1, 0, 0)))
    # heating pipes, drain pipe, irrigation supply under the bench
    for sg in (1, -1):
        P.add(H.pipe([0, sg * .115, BED_H - .20], [L, sg * .115, BED_H - .20], .0165, 14, "white_paint"))
    P.add(H.pipe([0, .045, BED_H - .215], [L, .045, BED_H - .215], .025, 16, "white_pipe")); P.add(H.pipe([0, -.05, BED_H - .195], [L, -.05, BED_H - .195], .010, 10, "black_pipe", 8, .006))
    return P.save()


# ---- shell -----------------------------------------------------------------------------------------
def girder(y0, y1, x, z, mat="galv"):
    """Lattice girder across a span."""
    out = [H.beam([x, y0, z], [x, y1, z], .050, .050, .004), H.beam([x, y0, z - .48], [x, y1, z - .48], .050, .050, .004)]; n = 8; ys = np.linspace(y0 + .05, y1 - .05, n + 1)
    for i in range(n):
        a, b = (ys[i], ys[i + 1]); out += [H.pipe([x, a, z - .46], [x, (a + b) / 2, z - .02], .0125, 8), H.pipe([x, (a + b) / 2, z - .02], [x, b, z - .46], .0125, 8)]
    return out


def bay(path, vent_open=False, seed=0, equip=False):
    """One structural bay: BAY along X, SPAN along Y, origin at the floor corner."""
    rng = np.random.default_rng(seed); P = Part(path); z = EAVE; ridge = 0.86
    for y in (0.0, SPAN):
        P.add(H.beam([0, y, 0], [0, y, z], .080, .120, .006, (1, 0, 0)), collide=True); P.add(H.beam([0, y, 0], [0, y, .012], .18, .22, .003, (1, 0, 0), "galv_old")); P.add(H.beam([0, y, z - .02], [BAY, y, z - .02], .060, .060, .004))
    P.add(girder(0, SPAN, 0, z - .06))
    for yg in (0.0, SPAN / 2, SPAN):                                                       # aluminium gutters
        q = [(-.09, .10), (-.075, .10), (-.045, .02), (.045, .02), (.075, .10), (.09, .10), (.055, 0), (-.055, 0)]; P.add(H.extrude(q, [0, yg, z], [BAY, yg, z], mat="alu"))
    for k in range(2):
        y0 = k * SPAN / 2; ym, y1 = y0 + SPAN / 4, y0 + SPAN / 2; P.add(H.extrude([(-.030, -.02), (-.022, .03), (.022, .03), (.030, -.02)], [0, ym, z + .10 + ridge], [BAY, ym, z + .10 + ridge], mat="alu"))
        for a, b, side in ((y0 + .08, ym, 0), (y1 - .08, ym, 1)):
            za, zb = z + .10, z + .10 + ridge
            for i in range(4):
                P.add(H.beam([i * 1.0, a, za], [i * 1.0, b, zb], .022, .038, .002, (0, 0, 1), "alu"))
            for i in range(4):                                                             # glass panes, single layer
                opened = vent_open and side == 1 and i in (1, 2); t = .52
                full = (0.0, t if opened else 1.0); pt = lambda f: np.array([0, a + (b - a) * f, za + (zb - za) * f + .022]); o = pt(full[0]) + [i * 1.0 + .012, 0, 0]; P.add(H.sheet(o, [.976, 0, 0], pt(full[1]) - pt(full[0]), mat="glass"), "structure")
                if opened:                                                                 # hinged at the ridge
                    d = pt(t) - pt(1.0); d = rot([1, 0, 0], np.radians(-20 if b < a else 20)) @ d; q = pt(1.0) + [i * 1.0 + .012, 0, .02]; P.add(H.sheet(q, [.976, 0, 0], d, mat="glass"), "structure")
                    for e in (0, .976):
                        P.add(H.beam(q + [e, 0, 0], q + [e, 0, 0] + d, .020, .024, .002, (0, 0, 1), "alu"))
                    P.add(H.beam(q + d, q + d + [.976, 0, 0], .020, .024, .002, (0, 0, 1), "alu")); P.add(H.pipe(pt(t * .9) + [i + .5, 0, -.04], q + d * .8 + [.488, 0, 0], .008, 6, "galv"))
    for y in np.linspace(.4, SPAN - .4, 10):                                               # screen wires
        P.add(H.pipe([0, y, z - .60], [BAY, y, z - .60], .0013, 5, "galv"))
    w = 200; yy = np.linspace(.12, SPAN - .12, w); fold = .030 * np.sign(np.sin(yy * 2 * np.pi / .17)) * np.abs(np.sin(yy * 2 * np.pi / .17)) ** .6 + .012 * curve_noise(w, 9, rng); rows = 7       # bunched thermal screen beside the girder
    V = np.stack([np.stack([.10 + .10 * np.sin(np.pi * j / (rows - 1)) + .5 * fold * (j % 2 * 2 - 1), yy, z - .61 - .085 * j / (rows - 1) * (1 + .25 * curve_noise(w, 7, rng)) + 0 * yy], 1) for j in range(rows)]); P.add(Mesh(V.reshape(-1, 3), H.grid_faces(rows, w), np.stack(np.broadcast_arrays(yy[None], np.arange(rows)[:, None] * .03), -1).reshape(-1, 2), "screen"))
    P.add(H.beam([.06, .1, z - .60], [.06, SPAN - .1, z - .60], .028, .028, .003, mat="alu"))
    for y in (1.6, SPAN - 1.6):                                                            # ceiling pipes, hot water main
        P.add(H.pipe([0, y, z - .82], [BAY, y, z - .82], .0255, 16, "white_paint")); P.add(H.pipe([0.0, y, z - .54], [0.0, y, z - .80], .004, 6, "galv"))
    if equip:
        fan(P, [BAY / 2, SPAN / 2, z - 1.25], rng); sensor(P, [BAY * .7, SPAN * .31, 2.05], z - .6)
    return P.save()


def fan(P, c, rng):
    c = np.asarray(c, float); r = .24; a = np.linspace(0, 2 * np.pi, 41); x = np.linspace(-.16, .16, 5); X, T = np.meshgrid(x, a, indexing="ij"); V = np.stack([c[0] + X, c[1] + r * np.cos(T), c[2] + r * np.sin(T)], -1)
    for s in (1.0, .985):
        W = V.copy(); W[..., 1:] = c[1:] + (V[..., 1:] - c[1:]) * s; P.add(Mesh(W.reshape(-1, 3), H.grid_faces(5, 41)[:, ::(1 if s == 1 else -1)], np.stack([X, T * r], -1).reshape(-1, 2), "galv"))
    P.add(H.pipe(c - [.08, 0, 0], c + [.08, 0, 0], .055, 20, "grey"))
    for i in range(5):
        th = i * 2 * np.pi / 5; u = np.array([0, np.cos(th), np.sin(th)]); v = np.array([1, 0, 0]) * .8 + np.cross([1, 0, 0], u) * .6; s = np.linspace(.05, r * .95, 8); g = np.array([[c + u * q + v * (w - .5) * (.07 + .04 * q / r) for w in (0, .25, .5, .75, 1)] for q in s]); P.add(Mesh(g.reshape(-1, 3), H.grid_faces(8, 5), None, "grey"))
    for sx in (-.165, .165):
        for q in np.linspace(.05, r, 6):
            P.add(tube(np.stack([np.full(25, c[0] + sx), c[1] + q * np.cos(np.linspace(0, 6.2832, 25)), c[2] + q * np.sin(np.linspace(0, 6.2832, 25))], 1), .0014, 5, "galv", cap=False))
        for t in np.linspace(0, np.pi, 5)[:-1]:
            d = np.array([0, np.cos(t), np.sin(t)]) * r; P.add(H.pipe(c + [sx, 0, 0] - d, c + [sx, 0, 0] + d, .0018, 5, "galv"))
    for sy in (-1, 1):
        P.add(H.pipe(c + [0, sy * .12, r * .9], [c[0], c[1] + sy * .12, EAVE - .56], .003, 6, "galv"))


def sensor(P, c, ztop):
    c = np.asarray(c, float)
    for i in range(8):
        r = .055; q = np.linspace(0, 2 * np.pi, 25); rr = np.array([.030, r, r * 1.02, .030]); zz = np.array([.006, -.004, -.007, .0]) + i * .014; Z, T = np.meshgrid(np.arange(4), q, indexing="ij"); P.add(Mesh(np.stack([c[0] + rr[Z] * np.cos(T), c[1] + rr[Z] * np.sin(T), c[2] + zz[Z]], -1).reshape(-1, 3), H.grid_faces(4, 25), None, "white_paint"))
    P.add(H.pipe(c + [0, 0, .11], c + [0, 0, .13], .03, 16, "white_paint")); P.add(tube(np.array([c + [0, 0, .13], c + [.004, 0, .5], c + [-.004, 0, 1.2], [c[0], c[1], ztop]]), .003, 6, "black_pipe")); P.add(H.box(c + [-.06, -.035, .32], c + [.06, .035, .50], .006, "white_pipe"))


def sticky(path, seed=0):
    rng = np.random.default_rng(seed); P = Part(path); w, h = .10, .25; u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 9), indexing="ij"); V = np.stack([u * w / 2, .010 * u ** 2 + .006 * np.sin(v * 3), -v * h], -1); P.add(Mesh(V.reshape(-1, 3), H.grid_faces(9, 9), None, "yellow"))
    fl = []
    for _ in range(46):                                                                    # caught insects
        a, b = rng.uniform(-.9, .9), rng.uniform(.03, .97); s = rng.uniform(.0006, .0016); p = np.array([a * w / 2, .010 * a ** 2 + .006 * np.sin(b * 3) - .0006 * rng.choice([1, -1]) , -b * h]); fl.append(tube(np.stack([p - [s, 0, 0], p, p + [s * .8, 0, s * .4]]), np.array([.3, .8, .3]) * s, 5, "rubber"))
    P.add(fl); P.add(H.pipe([0, 0, 0], [0, 0, 1.5], .0007, 5, "galv")); return P.save()


def floor(path, x0, x1, y0, y1, seed=0):
    """Ground cloth strips 2 m wide with small undulation, plus soil outside."""
    rng = np.random.default_rng(seed); P = Part(path); n = value_noise((400, 400), 30, rng, 4); f = lambda x, y: .0035 * cv2.remap(n, (((x - x0) / (x1 - x0)) * 399).astype(np.float32), (((y - y0) / (y1 - y0)) * 399).astype(np.float32), cv2.INTER_CUBIC) - .002
    k = 0; y = y0
    while y < y1 - 1e-6:
        P.add(H.sheet([x0, y, 0], [x1 - x0, 0, 0], [0, min(2.0, y1 - y), 0], int((x1 - x0) / .08), 25, "cloth1" if k % 2 == 0 else "cloth2", f, uv0=(rng.uniform(0, 2), 0)), "floor"); y += 2.0; k += 1
    P.add(H.sheet([x0 - 40, y0 - 40, -.06], [x1 - x0 + 80, 0, 0], [0, y1 - y0 + 80, 0], 1, 1, "soil_out"), "floor"); return P.save()


def side_wall(path, L, axis="x", door=False, seed=0):
    """Glazed wall along +X of length L from the origin, inside towards +Y, with a concrete plinth and glazing bars."""
    P = Part(path); P.add(H.box([0, -.10, 0], [L, .0, .35], .006, "white_paint"), collide=True); n = int(round(L / 1.0)); top = EAVE + .1
    for i in range(n + 1):
        P.add(H.beam([i * L / n, -.05, .35], [i * L / n, -.05, top], .030, .045, .003, (0, 1, 0), "alu"))
    for z in (.36, 1.55, 2.85, top):
        P.add(H.beam([0, -.05, z], [L, -.05, z], .045, .030, .003, (0, 0, 1), "alu"))
    for i in range(n):
        P.add(H.sheet([i * L / n, -.055, .36], [L / n, 0, 0], [0, 0, top - .36], mat="film"))
    if door:
        x = L / 2; P.add(H.box([x - 1.0, .005, 0], [x + 1.0, .045, 2.3], .004, "white_paint"), collide=True); P.add(H.sheet([x - .85, .048, 1.0], [.75, 0, 0], [0, 0, 1.1], mat="glass")); P.add(H.box([x - .03, .045, .95], [x + .0, .085, 1.15], .005, "galv")); P.add(H.box([x + 1.4, 0.0, 1.05], [x + 2.0, .22, 1.85], .01, "white_pipe")); P.add(H.box([x + 1.5, .22, 1.45], [x + 1.75, .226, 1.65], .003, "rubber")); P.add(H.pipe([x + 1.88, .22, 1.6], [x + 1.88, .24, 1.6], .018, 14, "red"))
        P.add(H.beam([0, .06, .45], [L, .06, .45], .05, .05, .02, mat="black_pipe"))
    return P.save()
