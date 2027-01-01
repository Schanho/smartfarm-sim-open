"""Assemble the strawberry greenhouse: plant library (LOD0/1/2 + merged far modules) and scene stages.

python -m sfgen.strawberry_scene plants [workers]     build out/strawberry/plants/*
python -m sfgen.strawberry_scene scene                build out/scenes/strawberry_house.usda
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pxr import Gf, Usd, UsdGeom

from . import greenhouse as GH, strawberry_bank as B, strawberry_plant as SP, usd_plant as UP
from .meshkit import merge, rot

ROOT = GH.ROOT; OUT = os.path.join(ROOT, "out"); TEX = os.path.join(OUT, "strawberry/textures"); PL = os.path.join(OUT, "strawberry/plants")
NV, NH, NFAR, PITCH = 20, 4, 5, 0.175                  # plant variants, of which also LOD0, far modules, plant spacing
STATES = {**{s: "normal" for s in range(1, 13)}, 13: "messy", 14: "messy", 15: "messy", 16: "cleaned", 17: "cleaned", 18: "weak", 19: "weak", 20: "weak"}   # condition of every variant
MIX = dict(normal=.80, messy=.11, cleaned=0, weak=.06, empty=.03)    # shares in a bed; other mixes: before the leaf work dict(messy=.8, normal=.2), after it dict(cleaned=.9, normal=.1)
_bank = None


def bank():
    global _bank
    if _bank is None:
        _bank = B.load(TEX)
    return _bank


def _plant(a):
    seed, lod = a; b, f = bank(); o = SP.plant(b, f, seed, lod, state=STATES[seed]); p = f"{PL}/plant_{seed:02d}_lod{lod}.usdc"; info = UP.write_plant(p, o, TEX, hair=lod == 0); return p, len(info), sum(len(m.tris()) for q in o for m in q.meshes)


def _far(k):
    """1.05 m of bed, both rows, merged per material."""
    b, f = bank(); rng = np.random.default_rng(900 + k); by = {}
    for i in range(6):
        for s in (0, 1):
            state = str(rng.choice(list(MIX), p=list(MIX.values())))
            if state == "empty":
                continue
            org = SP.plant(b, f, 200 + 12 * k + 2 * i + s, 3, n_runner=int(rng.random() < .22), state=state); R = rot([0, 0, 1], np.pi * s + rng.normal(0, .12)); t = np.array([(i + .5) * PITCH + rng.normal(0, .008), (GH.ROW if s else -GH.ROW), 0])
            for o in org:
                for m in o.meshes:
                    if m.mat not in ("hair", "filament"):
                        by.setdefault((m.mat, UP.label_of(o, m.mat)), []).append(m.transform(R, t))
    p = f"{PL}/far_{k}.usdc"; st = Usd.Stage.CreateNew(p) if not os.path.exists(p) else Usd.Stage.Open(p); st.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); r = UsdGeom.Xform.Define(st, "/far"); st.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(st, "/far/Looks"); n = 0
    for i, ((key, lab), ms) in enumerate(by.items()):
        m = merge(ms, key); n += len(m.tris()); UP.add_mesh(st, f"/far/m{i:03d}", m, UP.look(st, "/far", key, TEX), lab)
    st.GetRootLayer().Save(); return p, len(by), n


def litter(k):
    """4 m x 1.33 m floor patch: dead leaflets, petals, soil crumbs and coir fibres, denser under the lips."""
    from .meshkit import Mesh, tube
    b, f = bank(); rng = np.random.default_rng(700 + k); by = {}; put = lambda m, lab="litter": by.setdefault((m.mat, lab), []).append(m)
    def pos(spread):
        side = rng.choice([-1, 1]); return np.array([rng.uniform(0, 4), side * abs(rng.normal(.17, spread)), .002])
    for i in range(16):
        age = "dead" if rng.random() < .7 else "old"; L = b[age][["terminal", "left", "right"][rng.integers(3)]]; lf = L[rng.integers(len(L))]
        m = lf.mesh(dict(seed=int(rng.integers(1e6)), fold=rng.uniform(.1, .7), cup=rng.uniform(-.2, .6), bend0=rng.uniform(-.3, .3), bend1=rng.uniform(-.3, .6), bendn=2, twist=rng.normal(0, .3), wave=.10, roll=rng.uniform(0, .5), crumple=rng.uniform(.002, .005), pleat=1.0), 1)
        m = m.transform(rot([0, 0, 1], rng.uniform(0, 6.28)) @ rot([1, 0, 0], rng.normal(0, .15) + (np.pi if rng.random() < .4 else 0)), None, rng.uniform(.55, .95)); m.v[:, 2] -= m.v[:, 2].min(); m = m.transform(None, pos(.16)); m.mat = "leaf:" + lf.key; put(m)
    for i in range(70):                                                                    # petals
        r = rng.uniform(.0045, .0075); u, v = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(0, 1, 6), indexing="ij"); w = np.sin(np.pi * np.clip(v, .06, .94)) ** .6; V = np.stack([u * w * r, (v - .5) * 2 * r, .25 * r * (u ** 2 + (2 * v - 1) ** 2) * rng.uniform(.3, 1.6)], -1).reshape(-1, 3)
        from .meshkit import grid_faces
        put(Mesh(V, grid_faces(6, 6), np.stack([(u + 1) / 2, v], -1).reshape(-1, 2), "leaf:petal").transform(rot([0, 0, 1], rng.uniform(0, 6.28)), pos(.14)))
    t = np.array([[1, 0, -.7], [-1, 0, -.7], [0, 1, .7], [0, -1, .7]]) * .6; C = []
    for i in range(900):                                                                   # crumbs
        s_ = rng.lognormal(-6.9, .5); m = Mesh(t * s_ * rng.uniform(.6, 1.3, (4, 3)), [[0, 2, 3], [1, 3, 2], [0, 1, 2], [0, 3, 1]], None, "stem_crumb"); C.append(m.transform(rot([0, 0, 1], rng.uniform(0, 6.28)), pos(.13) + [0, 0, s_ * .3]))
    put(merge(C, "crumb"))
    for i in range(130):                                                                   # fibres
        L_ = rng.uniform(.006, .03); a = rng.uniform(0, 6.28); c = pos(.15); n = 6; q = np.linspace(-.5, .5, n); put(tube(np.stack([c[0] + L_ * q * np.cos(a) + .1 * L_ * np.sin(q * 5), c[1] + L_ * q * np.sin(a), c[2] + .0006 + .06 * L_ * np.cos(q * 3)], 1), rng.uniform(.00012, .0003), 4, "root"))
    p = f"{OUT}/greenhouse/litter_{k}.usdc"; st = Usd.Stage.CreateNew(p) if not os.path.exists(p) else Usd.Stage.Open(p); st.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); r = UsdGeom.Xform.Define(st, "/litter"); st.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(st, "/litter/Looks")
    for i, ((key, lab), ms) in enumerate(by.items()):
        mat = UP.UM.pbr(st, "/litter/Looks/crumb", (.035, .022, .013), .95) if key == "crumb" else UP.look(st, "/litter", key, TEX); UP.add_mesh(st, f"/litter/m{i:03d}", merge(ms, key), mat, lab)
    st.GetRootLayer().Save(); return p


def build_plants(workers=6):
    os.makedirs(PL, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        far = ex.map(_far, range(NFAR)); R = list(ex.map(_plant, [(s, l) for l in (0, 1, 2) for s in range(1, (NH if l == 0 else NV) + 1)]))
        for r in R + list(far):
            print(os.path.basename(r[0]), r[1], f"{r[2]/1e3:.0f}k tris", flush=True)


class Stage:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.path = path; os.path.exists(path) and os.remove(path); self.st = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(self.st, "Z"); UsdGeom.SetStageMetersPerUnit(self.st, 1.0); w = UsdGeom.Xform.Define(self.st, "/World"); self.st.SetDefaultPrim(w.GetPrim()); self.n = 0

    def ref(self, name, usd, t, yaw=0.0, scale=None, inst=True, tilt=None):
        x = UsdGeom.Xform.Define(self.st, f"/World/{name}"); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t)))
        if yaw or tilt:
            x.AddRotateXYZOp().Set(Gf.Vec3f(*(tilt or (0, 0)), float(yaw)))
        if scale:
            x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
        x.GetPrim().GetReferences().AddReference(os.path.relpath(usd, os.path.dirname(self.path))); x.GetPrim().SetInstanceable(inst); self.n += 1; return x

    def group(self, name):
        UsdGeom.Xform.Define(self.st, f"/World/{name}")

    def save(self, cams=None):
        self.st.GetRootLayer().Save()
        if cams:
            json.dump(cams, open(os.path.splitext(self.path)[0] + "_cams.json", "w"), indent=1)
        return self.n


def bed_plants(S, name, x0, x1, y, rng, near=None, mix=MIX):
    """Fill a bed. near = (xa, xb, side, lod): individual plants on that side (-1 front, +1 back), far modules elsewhere."""
    S.group(name); mod = 6 * PITCH; n = int((x1 - x0) / mod); xs = x0 + (x1 - x0 - n * mod) / 2
    for i in range(n):
        a = xs + i * mod
        if near and a + mod > near[0] and a < near[1]:
            for j in range(6):
                for s in (0, 1):
                    front = (s == 0) == (near[2] < 0); x = a + (j + .5) * PITCH; d = min(abs(x - c) for c in near[4]); lod = 2 if not front else (0 if d < near[3] else 1)
                    if S.lib[0] == NV:                                                     # full library: draw the condition first, then a variant that is not the neighbour
                        state = str(rng.choice(list(mix), p=np.array(list(mix.values())) / sum(mix.values())))
                        if state == "empty":
                            continue
                        pool = [q for q, w in STATES.items() if w == state and (lod or q <= NH)] or list(range(1, NH + 1))
                    else:
                        pool = list(range(1, (S.lib[1] if lod == 0 else S.lib[0]) + 1))
                    last = S.__dict__.setdefault("last", {}); pool = [q for q in pool if q not in last.get(s, ())] or pool; v = int(rng.choice(pool)); last[s] = (last.get(s, ()) + (v,))[-3:]
                    S.ref(f"{name}/p{i:02d}_{j}_{s}", f"{PL}/plant_{v:02d}_lod{lod}.usdc", [x + rng.normal(0, .008), y + (GH.ROW if s else -GH.ROW), GH.BED_H + .001], (180 if s else 0) + rng.normal(0, 7), (rng.choice([-1, 1]), 1, 1), inst=True)
        else:
            f = rng.integers(2); S.ref(f"{name}/f{i:02d}", f"{PL}/far_{rng.integers(S.lib[2])}.usdc", [a + (mod if f else 0), y, GH.BED_H + .001], 180 if f else 0)


def shell(S, bays=8, spans=2, x_beds=(2.0, 30.0), rng=None):
    D = f"{OUT}/greenhouse"; S.group("shell"); L = bays * GH.BAY; W = spans * GH.SPAN
    for i in range(bays):
        for j in range(spans):
            S.ref(f"shell/bay_{i}_{j}", f"{D}/" + ("bay_equip" if i % 3 == 1 else "bay_vent" if (i + j) % 2 else "bay_a") + ".usdc", [i * GH.BAY, j * GH.SPAN, 0])
    S.ref("shell/floor", f"{D}/floor.usdc", [0, 0, 0]); S.ref("shell/wall_y0", f"{D}/wall_x.usdc", [0, 0, 0]); S.ref("shell/wall_y1", f"{D}/wall_x.usdc", [L, W, 0], 180); S.ref("shell/wall_x0", f"{D}/wall_y.usdc", [0, W, 0], -90); S.ref("shell/wall_x1", f"{D}/wall_y.usdc", [L, 0, 0], 90)


def props(S, ys, L, W, rng):
    """Working clutter at the headland and in one aisle (CC0 scans)."""
    P = f"{ROOT}/assets_src/prepared/props"; S.group("props"); r = lambda n, u, t, yaw=0, sc=None: S.ref("props/" + n, f"{P}/{u}.usda", t, yaw, sc)
    ay = lambda i: (ys[i] + ys[i + 1]) / 2
    r("cart", "tool_cart", [L - 1.35, ay(7) + .1, .005], 78); r("crate_a", "plastic_crate_03", [L - .55, ay(5), .003], 88); r("crate_b", "plastic_crate_03", [L - .56, ay(5) + .01, .262], 91); r("crate_c", "plastic_crate_03", [L - .53, ay(5) + .30, .003], 84); r("crate_d", "plastic_crate_01", [L - .52, ay(5) - .42, .003], 5)
    r("hand_truck", "hand_truck", [L - .45, ay(3), .003], 85); r("boxes1", "cardboard_box_01", [.62, ay(8), .008], 12); r("boxes2", "cardboard_box_01", [.60, ay(8) + .5, .008], 95); r("boots", "rubber_boots", [L - .35, 5.9, .003], 100); r("ext", "korean_fire_extinguisher_01", [L - .30, 10.4, .003], 200); r("bag", "compost_bags", [1.0, 2.2, .06], 80); r("bucket", "industrial_pastic_container", [.65, 5.2, .003], 20)
    r("hose", "garden_hose_wall_mounted_01", [L - .06, 12.2, 1.1], 90); r("broom", "plastic_broom", [L - .25, 4.7, .01], 262); r("crate_e", "plastic_crate_02", [21.4, ay(5) - .28, .004], 7)


def scene(path=f"{OUT}/scenes/strawberry_house.usda", seed=3, near_bed=4, near_x=(12.0, 20.0), lod0=.45, bays=8, nv=NV, nh=NH, nfar=NFAR, mix=MIX):
    rng = np.random.default_rng(seed); S = Stage(path); S.lib = (nv, nh, nfar); shell(S, bays, 2, rng=rng); S.group("bench"); nb = 12; ys = [GH.BED_PITCH * (i + .5) for i in range(nb)]; hero = [near_x[0] + 1.6, sum(near_x) / 2]
    for b, y in enumerate(ys):
        for k in range(int((bays * GH.BAY - 4) / 4)):
            S.ref(f"bench/b{b:02d}_{k}", f"{OUT}/greenhouse/bench_{'ab'[(b + k) % 2]}.usdc", [2 + 4 * k, y + rng.normal(0, .002), rng.normal(0, .0015)])
            f = rng.integers(2); S.ref(f"bench/l{b:02d}_{k}", f"{OUT}/greenhouse/litter_{rng.integers(3)}.usdc", [2 + 4 * k + 4 * f, y, 0], 180 * f)
        near = (near_x[0], near_x[1], -1, lod0, hero) if b == near_bed else (near_x[0], near_x[1], 1, -1, hero) if b == near_bed - 1 else None
        bed_plants(S, f"plants_{b:02d}", 2.0, bays * GH.BAY - 2.0, y, rng, near, mix)
        for xs in np.arange(3.5 + (b % 2) * 2, bays * GH.BAY - 2, 5.0):
            if (b + int(xs)) % 2 == 0:
                S.ref(f"bench/trap_{b:02d}_{int(xs)}", f"{OUT}/greenhouse/sticky.usdc", [xs, y + .02, GH.BED_H + .62], rng.uniform(-25, 25))
    props(S, ys, bays * GH.BAY, 2 * GH.SPAN, rng)
    y = ys[near_bed]; h = GH.BED_H; hx = hero[1]; ya = y - GH.BED_PITCH / 2
    cams = dict(photo=dict(eye=[near_x[0] + .9, y - .50, h - .04], target=[near_x[0] + 4.0, y - 1.05, h - .16], hfov=70, fstop=900, focus=1.1), hero=dict(eye=[hx - .30, y - .74, h + .20], target=[hx + .06, y - .17, h - .04], hfov=54, fstop=900, focus=.62), close=dict(eye=[hero[0], y - .47, h - .02], target=[hero[0] + .04, y - .165, h - .05], hfov=52, fstop=1300, focus=.31),
                aisle=dict(eye=[6.2, ya - .08, 1.50], target=[17, ya + .12, 1.05], hfov=66), wide=dict(eye=[1.1, ya + .1, 2.2], target=[16, ya + .9, 1.45], hfov=80), wrist=dict(eye=[hx + .55, y - .42, h + .02], target=[hx + .55, y - .15, h - .04], hfov=87, res=[1280, 720]),
                under=dict(eye=[hx + .9, y - .42, h - .16], target=[hx + .75, y - .10, h + .08], hfov=58, fstop=900, focus=.33))
    cams["work"] = dict(eye=[hx - 1.35, y - .86, h + .10], target=[hx - .85, y - .14, h - .10], hfov=62, fstop=1100, focus=.95); cams["top"] = dict(eye=[hx + 1.5, y - .55, h + .62], target=[hx + 1.75, y - .05, h + .05], hfov=60)
    for k, e in dict(photo=12.5, aisle=12.7, wide=12.8, hero=12.0, close=11.4, wrist=11.4, under=11.7, work=12.1, top=12.8).items():
        cams[k]["ev"] = e
    return S.save(cams)


def build_house():
    D = f"{OUT}/greenhouse/"; GH.bench(D + "bench_a.usdc", 4.0, 1); GH.bench(D + "bench_b.usdc", 4.0, 2); GH.bay(D + "bay_a.usdc", False, 1); GH.bay(D + "bay_vent.usdc", True, 2); GH.bay(D + "bay_equip.usdc", False, 3, True); GH.sticky(D + "sticky.usdc"); GH.floor(D + "floor.usdc", -1, 33, -.3, 16.3)
    GH.side_wall(D + "wall_x.usdc", 32.0); GH.side_wall(D + "wall_y.usdc", 16.0, door=True); [litter(k) for k in range(3)]


if __name__ == "__main__":
    if sys.argv[1] == "house":
        build_house()
    elif sys.argv[1] == "plants":
        build_plants(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        print(scene())
