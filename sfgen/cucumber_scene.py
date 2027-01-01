"""Assemble the cucumber greenhouse: plant library (LOD0/1/2), merged far modules, stored stems, litter, hooks and the scene stage.

python -m sfgen.cucumber_scene plants [names..]   build out/cucumber/plants/* (only parts whose name starts with one of the names)
python -m sfgen.cucumber_scene scene              build out/scenes/cucumber_house.usda, _cams.json and _plants.json
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import cucumber_house as CH, cucumber_plant as P
from .meshkit import Mesh, curve_noise, grid_faces, merge, rot, unit, value_noise
from .strawberry_scene import Stage

ROOT, TEX = P.ROOT, P.TEX
OUT = os.path.join(ROOT, "out"); PL = os.path.join(OUT, "cucumber/plants")
NV, NB = 16, 12                                               # plant variants: 1-12 Baekdadagi, 13-16 Chwicheong
LOD0 = (1, 2, 3, 4)                                           # variants that also exist as LOD0 (fine organs up to 2.0 m above the floor)
NFAR = {"baekdadagi": 7, "chwicheong": 4}                     # far modules (4 m, one side of a row, 8 plants)
NLIT = CH.NLIT                                                # litter modules (4 m of one path)
# extra leaf tints next to those of cucumber_plant: one colour per plant of the far modules (hue +-4 deg, value +-12 %) and the shades of dry litter
PLANT_TINTS = ((1.0, 1.0, 1.0), (.86, .88, .90), (1.12, 1.11, 1.06), (1.10, 1.00, .84), (.86, 1.0, 1.08), (.98, .90, .78), (1.05, 1.12, 1.02), (.80, .88, .86))
LIT_TINTS = ((.92, .90, 1.12), (.56, .50, .64), (.64, .92, 1.16), (1.22, 1.48, 2.20))                     # brown, dark brown, grey-green, pale grey
TINT0 = len(P.TINTS); LIT0 = TINT0 + len(PLANT_TINTS); P.TINTS = tuple(P.TINTS) + PLANT_TINTS + LIT_TINTS
HERO = {"p2b_16": (3, 0), "p2b_17": (4, 0), "p2b_18": (6, 1)}  # slots in front of the close cameras: (variant, lod)
CHWI_ROWS = (0, 7, 8)                                         # rows of Chwicheong, the rest is Baekdadagi
SPEC = {1: dict(n_ready=2, n_old=2), 2: dict(n_ready=1), 3: dict(n_ready=2), 4: dict(n_ready=1, n_old=2, n_dead=1), 5: dict(n_ready=1), 6: dict(n_ready=2, n_old=3), 7: dict(n_ready=1), 8: dict(n_ready=2), 9: dict(n_ready=1, n_old=2), 10: dict(n_ready=2), 11: dict(n_ready=2, n_old=1), 12: dict(n_ready=1),
        13: dict(n_ready=2), 14: dict(n_ready=1, n_old=2), 15: dict(n_ready=2), 16: dict(n_ready=1, n_old=1, n_dead=1)}          # old leaves on about 40 % of the plants, a dry one on about 10 %
_bank = None


def bank():
    global _bank
    if _bank is None: _bank = P.load_bank(TEX)
    return _bank


def kind_of(v):
    return "baekdadagi" if v <= NB else "chwicheong"


# ------------------------------------------------------------------------------------------------ library
def _look(st, root, key):
    from . import greenhouse as GH, usd_materials as UM
    if key != "litter_soil": return P.look(st, root, key, TEX)
    p = f"{root}/Looks/{key}"; su = GH.prep("substrate_coco_peat", "substrate_coco_peat_v1"); return UM.UsdShade.Material(st.GetPrimAtPath(p)) if st.GetPrimAtPath(p) else UM.fabric(st, p, su["albedo"], su["rough"], normal=su["normal"], uv_scale=(2, 2), albedo_tint=(.95, .82, .70))


def _write(path, items, root):
    """cucumber_plant.write_merged with the extra materials of this module: items = [(mesh, label)], one mesh per material and label."""
    from . import usd_plant as UP
    st = P.new_layer(path, root); by = {}; n = 0
    for m, lab in items:
        if m.mat != "hair": by.setdefault((m.mat, lab), []).append(m)
    for i, ((key, lab), l) in enumerate(by.items()): m = merge(l, key); n += len(m.f); UP.add_mesh(st, f"{root}/m{i:03d}_{lab}", m, _look(st, root, key), lab)
    st.GetRootLayer().Save(); return len(by), n


def _plant(seed, lod):
    o = P.plant(bank(), seed, lod, kind_of(seed), fine=(-1.0, 1.26), **{**dict(n_old=0, n_dead=0), **SPEC[seed]}); p = f"{PL}/plant_{seed:02d}_lod{lod}.usdc"; P.write_plant(p, o, TEX, meta=dict(seed=seed, lod=lod, kind=kind_of(seed))); return p, len(o), P.tris(o)


def _far(k):
    """4 m of one side of a row, 8 plants of clearly different vigour. One plant in twelve is weak (short, small, few leaves) or missing (only its string)."""
    kind = "baekdadagi" if k < NFAR["baekdadagi"] else "chwicheong"; rng = np.random.default_rng(900 + k); items = []; args = inspect.signature(P.plant).parameters; bad = (5 + 7 * k) % 12
    for i in range(8):
        r = rng.random(3); x = .25 + .5 * i + rng.normal(0, .004); seed = 200 + 10 * k + i; n = 8 * k + i; t = np.array([x, 0, 0])
        kw = dict(n_leaves=int(rng.integers(14, 21)), tip=float(rng.uniform(.02, .72)), vig=float(np.clip(rng.normal(1.0, .11), .80, 1.18)), n_old=int(rng.integers(1, 4)) if r[0] < .36 else 0, n_dead=int(r[1] < .09)); main, side = rng.integers(len(PLANT_TINTS), size=2)
        if n % 12 == bad:
            if (n // 12 + k) % 2: items.append((P._string([.0, P.YS, .05], [rng.normal(0, .02), P.YS, P.ZW - P.HOOK], seed, 2).meshes[0].transform(t=t), "string")); continue
            kw.update(n_leaves=int(rng.integers(9, 13)), tip=float(rng.uniform(.75, 1.35)), vig=float(rng.uniform(.62, .78)), n_ready=0)
        o = P.plant(bank(), seed, 2, kind, **{a: b for a, b in kw.items() if a in args}); q = np.random.default_rng([seed, 5])
        for org in o:
            c = TINT0 + int(main if q.random() < .72 else side)
            for m in org.meshes:
                if m.mat.startswith("leaf:") and not m.mat.startswith("leaf:cuc_"): m.mat = m.mat.split("#")[0] + f"#{c}"
                items.append((m.transform(t=t), P.label(org, m.mat)))
    p = f"{PL}/far_{k}.usdc"; n, m = _write(p, items, "/far"); return p, n, m


def _stems(v, s, mode, lod, ends=None, name=None):
    """Stored stems for bed variant v, side s (0: y < 0 of the bed, 1: y > 0, stored turned by 180 deg so that the aisle is at -Y).
    ends, name: made for one place of the house, so that every stem meets the twisted plant that stands there."""
    c = sorted((x if s == 0 else CH.MOD - x, (y + CH.GUT_DY) if s == 0 else -(y - CH.GUT_DY)) for x, y, yaw, sd in CH.cube_poses(v) if (sd < 0) == (s == 0))
    paths = []; ms = P.stored_stems(c, 10 * v + s, lod, CH.MOD if mode == "out" else None, mode == "in", ends, paths); items = [(m, "stem") for m in ms] + _dropped(c, 60 + 10 * v + s, lod, paths); p = f"{PL}/{name or f'stems_{v}{s}_{mode}_lod{lod}'}.usdc"; n, m = P.write_merged(p, items, TEX, "/stems"); return p, n, m


def _ends(rec, r, side, v, s, o, yaw):
    """{cube index: (point in the frame of the stem module, stem radius)} where the plants that stand on the string of these stems start to climb."""
    c = sorted(x if s == 0 else CH.MOD - x for x, y, _, sd in CH.cube_poses(v) if (sd < 0) == (s == 0)); R = rot([0, 0, 1], np.radians(yaw)); out = {}
    for q in rec:
        if (q["row"], q["side"]) != (r, side): continue
        J = (rot([0, 0, 1], np.radians(q["yaw_deg"])) @ P.JOIN + q["translate"] - np.array(o)) @ R; k = int(np.argmin([abs(x + P.STORE + P.JOIN[0] - J[0]) for x in c]))
        if abs(c[k] + P.STORE + P.JOIN[0] - J[0]) < .10: out[k] = (J, json.load(open(f"{PL}/plant_{q['variant']:02d}_lod1.json"))["organs"][0]["diameter"] / 2)
    return out


def _dropped(cubes, seed, lod, paths):
    """What falls down and stays: dry leaves on the slabs and hanging over the stored stems, dry tendrils and cut petioles between them."""
    from . import cucumber_leaf as CL, cucumber_parts as CP
    leaves = bank()[0]; rng = np.random.default_rng(seed); out = []; free = lambda: next(x for x in iter(lambda: rng.uniform(.1, 3.9), None) if min(abs(x - c[0]) for c in cubes) > .14)
    for i in range(int(rng.integers(3, 6))):                  # on the slab
        age = "dead" if rng.random() < .75 else "old"; lf = leaves[age][rng.integers(len(leaves[age]))]; m = lf.mesh(CL.natural_shape(age, int(rng.integers(1 << 30)), droop=rng.uniform(.1, .6), bend=rng.uniform(-.2, .8), gather=-rng.uniform(.2, .6), helix=0.0, crumple=.003, curl=rng.uniform(.2, 1.2)), 1 if lod == 1 else 2).transform(rot([0, 0, 1], rng.uniform(0, 6.28)) @ rot([1, 0, 0], rng.normal(0, .2)), s=rng.uniform(.45, .80)); m.v[:, 2] = (m.v[:, 2] - np.percentile(m.v[:, 2], 2)) * .7; m.mat += f"@f#{rng.integers(4)}"; out.append((m.transform(t=[free(), rng.uniform(-.05, .03), -.0610]), "litter"))
    for i in range(int(rng.integers(3, 7))):                  # hanging from the bundle, tip down
        age = "dead" if rng.random() < .8 else "old"; lf = leaves[age][rng.integers(len(leaves[age]))]; m = lf.mesh(CL.natural_shape(age, int(rng.integers(1 << 30))), 1 if lod == 1 else 2).transform(rot([0, 0, 1], rng.uniform(-1.2, 1.2)) @ rot([1, 0, 0], np.pi - rng.uniform(1.2, 1.6)) @ rot([0, 1, 0], np.pi * (rng.random() < .5)), s=rng.uniform(.45, .85)); m.v[:, 2] *= -1 if m.v[:, 2].mean() > 0 else 1; m.mat += f"@f#{rng.integers(4)}"; out.append((m.transform(t=[rng.uniform(.1, 3.9), rng.uniform(-.235, -.205), rng.uniform(-.13, -.10)]), "litter"))
    for i in range(34 if lod == 1 else 18):
        o = CP.tendril(int(rng.integers(1 << 30)), rng.uniform(.07, .20), "dry", 2, r=rng.uniform(.00045, .0007)); a = rng.uniform(0, 6.28); R = rot([0, 0, 1], a) @ rot([0, 1, 0], rng.uniform(.9, 2.6)); m = o.meshes[0]
        if rng.random() < .35: m.mat = "cuc_tendril"
        out.append((m.transform(R, [rng.uniform(.05, 3.95), rng.uniform(-.23, -.15), rng.uniform(-.13, -.09)]), "tendril"))
    for i in range(12 if lod == 1 else 6):
        l = rng.uniform(.05, .13); q = np.linspace(-.5, .5, 10); age = "cuc_petiole_old" if rng.random() < .6 else "cuc_petiole_dead"; S, rs = paths[rng.integers(len(paths))]; ok = np.flatnonzero((S[:, 0] > .1) & (S[:, 0] < 3.9) & (S[:, 1] < -.13) & (S[:, 2] < -.09))
        if len(ok) < 10: continue
        i = int(rng.choice(ok)); a = rng.choice([-1, 1]) * rng.uniform(.15, .55); al = S[min(i + 4, len(S) - 1)] - S[max(i - 4, 0)]; al = unit(al * [1, 1, 0]); d = rot([0, 0, 1], a) @ al; off = l * q[:, None] * d; over = np.abs(off @ np.array([-al[1], al[0], 0]))          # lies across one stem, the free ends sag
        zs = np.interp(S[i, 0] + off[:, 0], S[max(i - 40, 0):i + 40, 0], S[max(i - 40, 0):i + 40, 2]); C = S[i] + off; C[:, 2] = np.where(over < rs, zs, S[i, 2] + (off @ al) * (S[min(i + 4, len(S) - 1), 2] - S[max(i - 4, 0), 2]) / .05) + rs + .0022 - .9 * np.maximum(over - rs, 0) ** 1.3
        out.append((CP.stalk(C, .0024, age, 5, .16, 7, tile=.06), "litter"))
    return out


def _turn(k):
    p = f"{PL}/stem_turn.usdc"; n, m = P.write_merged(p, [(q, "stem") for q in P.stem_turn(0, 1)], TEX, "/stems"); return p, n, m


def _litter(k):
    """4 m x 1.6 m of path floor, x in [0, 4], |y| < 0.8. Drifts of dry, grey-green, yellow and a few fresh cucumber leaves under the gutters (|y| .45-.79),
    piled on each other with a height map, mixed with torn pieces, stems, tendrils, crumbs and spilled coir; the middle of the path stays nearly free."""
    from . import cucumber_leaf as CL, cucumber_parts as CP
    leaves, parts = bank(); rng = np.random.default_rng(1700 + k); items = []; U = rng.uniform; cell = .008; Hm = np.zeros((int(4 / cell), int(1.7 / cell)), np.float32); ground = lambda y: .0035 + .0045 * (np.abs(y) > .33)
    # drifts: 4-5 on each side, longer than wide, a few of them big
    dr = [(U(.1, 3.9), s * U(.50, .70), U(.10, .30), U(.045, .085), U(.4, 1.8)) for s in (-1, 1) for _ in range(int(rng.integers(3, 6)))]; w = np.array([d[4] * d[2] for d in dr]); w /= w.sum()

    def pos(p_drift=.75, p_strip=.17, p_rail=.05):
        a = rng.random()
        if a < p_drift: d = dr[rng.choice(len(dr), p=w)]; x, y = d[0] + rng.normal(0, d[2]), d[1] + rng.normal(0, d[3])
        elif a < p_drift + p_strip: x, y = U(0, 4), rng.choice([-1, 1]) * rng.normal(.58, .10)
        elif a < p_drift + p_strip + p_rail: x, y = U(0, 4), rng.choice([-1, 1]) * rng.normal(.25, .03)            # stopped by the rail pipe
        else: x, y = U(0, 4), U(-.3, .3)
        return np.array([np.clip(x, .03, 3.97) if 0 < x < 4 else x % 4 * .98 + .04, np.clip(y, -.785, .785)])

    def tone():                                                                            # (bank age, tint): 48 % brown, 38 % grey-green dry, 9 % yellow, 5 % fresh (fewer than counted in photos: they are whole and catch the eye)
        return [("dead", 0), ("dead", 1), ("dead", 2), ("dead", 3), ("old", None), ("mature", None)][rng.choice(6, p=[.29, .19, .24, .14, .09, .05])]

    def pick(age):
        L = leaves[age]; L = [f for f in L if f.key.startswith("old_yel")] or L if age == "old" else L[:3] if age == "mature" else L; return L[rng.integers(len(L))]

    def lay(m, xy, tilt, settle=.75):
        """Turn, tilt and drop a mesh on what already lies there; crushed a little where it would stand too high."""
        m = m.transform(rot([0, 0, 1], U(0, 6.28)) @ rot([1, 0, 0], rng.normal(0, tilt) + (np.pi if rng.random() < .45 else 0)) @ rot([0, 1, 0], rng.normal(0, tilt))); c = m.v[:, :2].mean(0); m.v[:, :2] += xy - c; m.v[:, 2] -= np.percentile(m.v[:, 2], 3); hi = np.ptp(m.v[:, 2]); m.v[:, 2] = np.maximum(m.v[:, 2], 0) * min(1, .055 / max(hi, 1e-6)); m.v[:, 1] = np.clip(m.v[:, 1], -.80, .80)
        i = np.clip((m.v[:, 0] / cell).astype(int), 0, Hm.shape[0] - 1); j = np.clip(((m.v[:, 1] + .85) / cell).astype(int), 0, Hm.shape[1] - 1); h = Hm[i, j]; low = m.v[:, 2] < .012 + m.v[:, 2].min(); z0 = min(float(np.quantile(h[low], settle)), .040); m.v[:, 2] += z0 * .85 + .15 * h; np.maximum.at(Hm, (i, j), np.minimum(m.v[:, 2] * .8, .045)); m.v[:, 2] += ground(m.v[:, 1]); return m

    e = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -.6]]); F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for i in range(1 + k % 2):                                                             # spilled coir: a flat mound that frays out into crumbs
        c = np.array([U(.4, 3.6), rng.choice([-1, 1]) * U(.42, .58)]); R0 = U(.045, .085); nr, nt = 18, 84; q, th = np.meshgrid(np.linspace(0, 1, nr), np.linspace(0, 2 * np.pi, nt + 1), indexing="ij"); f = value_noise((nr, nt + 1), 16, rng, 3); f[:, -1] = f[:, 0]; f[0] = f[0, 0]; e1 = curve_noise(nt + 1, 13, rng, 3); e1 += (e1[0] - e1[-1]) * np.linspace(0, 1, nt + 1); ed = 1 + .20 * np.sin(2 * th + U(0, 6)) + .20 * e1[None] * q; X = c[0] + R0 * 1.6 * q * ed * np.cos(th); Y = c[1] + R0 * .8 * q * ed * np.sin(th); Z = .010 * (1 - q ** 1.2) - .0022 + .0055 * f * (1 - .4 * q) + ground(Y); np.maximum.at(Hm, (np.clip(X / cell, 0, Hm.shape[0] - 1).astype(int), ((Y + .85) / cell).astype(int)), np.maximum(Z - ground(Y), 0).astype(np.float32)); items.append((Mesh(np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(nr, nt + 1), np.stack([X, Y], -1).reshape(-1, 2) * 2, "litter_soil"), "floor"))
        n = 700; d = np.where(rng.random(n) < .72, rng.normal(.93, .13, n), np.abs(rng.normal(0, 1.35, n))); th = U(0, 6.28, n); xy = np.clip(c + R0 * np.stack([1.6 * d * np.cos(th), .85 * d * np.sin(th)], 1), [.01, -.79], [3.99, .79]); s = np.clip(rng.lognormal(np.log(.0019), .5, n), .0006, .006); V = np.concatenate([xy, ground(xy[:, 1:])], 1)[:, None] + e[None] * s[:, None, None] * U(.5, 1.3, (n, 6, 1)); v = V.reshape(-1, 3); items.append((Mesh(v, (F[None] + 6 * np.arange(n)[:, None, None]).reshape(-1, 3), v[:, :2] * 2, "litter_soil"), "floor"))

    def roll(m, R, a):
        """Curl a flat dry blade about an axis in its plane (radius R): dry margins roll up and stand off the floor."""
        c, q = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); o = m.v.mean(0); d = m.v - o; u, w, z = d @ c, d @ q, d[:, 2]; t = np.clip(u / R, -2.6, 2.6); m.v = o + ((R - z) * np.sin(t))[:, None] * c + w[:, None] * q + (R - (R - z) * np.cos(t))[:, None] * [0, 0, 1]; return m

    sheets = []                                                                            # crumpled dry blades from which the pieces are torn
    for i in range(12):
        lf = pick("dead"); sheets.append((lf, lf.mesh(CL.natural_shape("dead", int(rng.integers(1 << 30)), droop=.1, gather=-.1, pleat=U(.1, .5), bend=0.0, crumple=U(.001, .003)), 1), lf.layout(1)["P"]))

    def piece(xy, r):
        lf, m, P0 = sheets[rng.integers(len(sheets))]; n = len(P0); c = P0[rng.integers(n)]; a = U(0, 6.28, 3); d = P0 - c; q = np.hypot(*d.T); th = np.arctan2(d[:, 1], d[:, 0]); keep = np.zeros(len(m.v), bool); keep[:n] = q < r * (1 + .3 * np.sin(3 * th + a[0]) + .2 * np.sin(5 * th + a[1]) + .12 * np.sin(9 * th + a[2])); f = m.f[keep[m.f].all(1)]
        if len(f) < 2: return
        age, tn = tone(); tn = tn if age == "dead" else int(rng.integers(4)); u, inv = np.unique(f, return_inverse=True); q = Mesh(m.v[u].copy(), inv.reshape(-1, 3), m.uv[u], f"{m.mat}@f#{LIT0 + tn}"); q.v -= q.v.mean(0); e, V = np.linalg.eigh(np.cov(q.v.T)); B = V[:, [2, 1, 0]]; B[:, 2] *= np.sign(np.linalg.det(B)); q.v = roll(Mesh(q.v @ B, q.f, q.uv, q.mat), max(r * U(.55, 2.5), .006), U(0, 6.28)).v; items.append((lay(q, xy, .22), "litter"))

    def leaf(xy, tilt):
        age, tn = tone(); lf = pick(age); dry = age == "dead"
        sh = CL.natural_shape(age, int(rng.integers(1 << 30)), droop=U(.05, .65), bend=U(-.3, .7), cup=U(-.15, .2), gather=-U(.10, .70) if dry else 0.0, helix=0.0, fold=U(-.2, .35), crumple=U(.003, .008) if dry else U(.003, .006), twist=rng.normal(0, .25), curl=U(-.2, 1.2) if dry else U(.2, 1.1), curl_w=U(.05, .12)); m = lf.mesh(sh, 2); m = m.transform(s=U(.42, .90) if dry else U(.38, .72)); m.v[:, 2] *= U(.55, 1.0)
        if dry: m = roll(m, U(.016, .040) if rng.random() < .45 else U(.04, .12), U(0, 6.28))
        if dry and rng.random() < .75:                                                     # torn: a wavy cut or two through the blade, everything beyond is gone
            c = m.uv.mean(0); w = np.ptp(m.uv, 0).max(); keep = np.ones(len(m.v), bool)
            for _ in range(int(rng.integers(1, 4))): a = U(0, 6.28); n = np.array([np.cos(a), np.sin(a)]); q = (m.uv - c) @ n; b = (m.uv - c) @ [-n[1], n[0]]; keep &= q < w * (U(.05, .36) + .06 * np.sin(b / w * 14 + U(0, 6)) + .035 * np.sin(b / w * 37 + U(0, 6)) + .02 * np.sin(b / w * 90))
            f = m.f[keep[m.f].all(1)]
            if len(f) > 60: u, inv = np.unique(f, return_inverse=True); m = Mesh(m.v[u], inv.reshape(-1, 3), m.uv[u], m.mat)
        m.mat += f"@f#{LIT0 + tn if dry else rng.integers(4)}"; items.append((lay(m, xy, tilt), "litter"))

    rad = lambda med: float(np.clip(rng.lognormal(np.log(med), .55), .004, .050))
    for i in range(620): piece(pos(.46, .48, .04), rad(.011))
    for i in range(300):
        xy = pos(.58, .41, .008) if i >= 4 else pos(0, 0, .5); leaf(xy, .32 if abs(xy[1]) > .4 else .10)
    for i in range(700): piece(pos(.50, .44, .045), rad(.012))
    for i in range(30):                                                                    # cut stem ends and petioles
        l = U(.03, .10) if i % 3 else U(.10, .28); a = rng.normal(0, .6) + np.pi * rng.integers(2); xy = pos(.7, .25, .03); q = np.linspace(-.5, .5, 9); b = rng.normal(0, .35); r = U(.0019, .0028) if i % 3 else U(.0030, .0046); C = np.stack([l * q * np.cos(a) - b * l * q * q * np.sin(a), l * q * np.sin(a) + b * l * q * q * np.cos(a), r + .05 * l * np.sin(3 * q + b) + .02 * l], 1)
        m = CP.stalk(C, r * np.linspace(1.08, .9, 9), str(rng.choice(["cuc_petiole_old", "cuc_petiole_dead"], p=[.45, .55])) if i % 3 else str(rng.choice(["cuc_petiole_dead", "cuc_stem_a4", "cuc_stem_a5"])), 5, .16, 8, tile=.06); lab = "litter" if i % 3 else "stem"; m.v[:, :2] += xy; g = Hm[np.clip(int(xy[0] / cell), 0, Hm.shape[0] - 1), int((xy[1] + .85) / cell)]; m.v[:, 2] += min(g, .02) + ground(m.v[:, 1]); m.v[:, 1] = np.clip(m.v[:, 1], -.8, .8); items.append((m, lab))
    for i in range(26):
        o = CP.tendril(int(rng.integers(1 << 30)), U(.04, .14), "dry", 2); m = o.meshes[0]; m.v = m.v @ rot([0, 1, 0], np.pi / 2).T; m.v[:, 2] = np.abs(m.v[:, 2]) * .25 + .0008; xy = pos(.6, .3, .06); g = Hm[int(xy[0] / cell) % Hm.shape[0], int((xy[1] + .85) / cell)]; items.append((m.transform(rot([0, 0, 1], U(0, 6.28)), [xy[0], xy[1], float(ground(xy[1])) + min(g, .025)]), "tendril"))
    # crumbs (octahedra) and fine leaf dust (flat flakes)
    n = 620; xy = np.array([pos(.66, .22, .08) for _ in range(n)]); s = np.clip(rng.lognormal(np.log(.0019), .5, n), .0007, .0065); c = np.concatenate([xy, ground(xy[:, 1:])], 1); V = c[:, None] + e[None] * s[:, None, None] * U(.5, 1.3, (n, 6, 1)); fc = (F[None] + 6 * np.arange(n)[:, None, None])
    for a, b, mt in ((0, n // 2, "cuc_petiole_dead"), (n // 2, n, "litter_soil")): v = V[a:b].reshape(-1, 3); items.append((Mesh(v, fc[:b - a].reshape(-1, 3), v[:, :2] * 2, mt), "floor"))
    n = 4200; xy = np.array([pos(.62, .32, .03) for _ in range(n)]); a = U(0, 6.28, n); s = np.clip(rng.lognormal(np.log(.0021), .5, n), .0008, .006); th = np.array([0, 1.4, 3.0, 4.7]); V = np.concatenate([xy[:, None] + s[:, None, None] * U(.6, 1.2, (n, 4, 1)) * np.stack([np.cos(th + a[:, None]), .7 * np.sin(th + a[:, None])], -1), (ground(xy[:, 1])[:, None] + .0006 + s[:, None] * U(0, .5, (n, 4)))[..., None]], -1); lf = sheets[0][0]; uv = U(.40, .60, (n, 1, 2)) + .01 * U(-1, 1, (n, 4, 2))
    for i in range(4): q = slice(i * n // 4, (i + 1) * n // 4); items.append((Mesh(V[q].reshape(-1, 3), (np.array([0, 1, 2, 3])[None] + 4 * np.arange(n // 4)[:, None]).reshape(-1, 4), uv[q].reshape(-1, 2), f"leaf:{lf.key}@f#{LIT0 + i}"), "litter"))
    p = f"{PL}/litter_{k}.usdc"; a, b = _write(p, items, "/litter"); return p, a, b


def _hook(k):
    p = f"{CH.OUT}/hook_{k}.usdc"; n = CH.string(p, k, end=(0, 0, -P.HOOK)); return p, 1, n if isinstance(n, int) else 0


def _run(job):
    f, a = job; return globals()[f](*a)


def jobs():
    J = {f"plant_{s:02d}_lod{l}": ("_plant", (s, l)) for l in (0, 1, 2) for s in range(1, NV + 1) if l or s in LOD0}
    J.update({f"far_{k}": ("_far", (k,)) for k in range(sum(NFAR.values()))}); J.update({f"stems_{v}{s}_{m}_lod{l}": ("_stems", (v, s, m, l)) for v in range(CH.NV) for s in (0, 1) for m, l in (("mid", 1), ("mid", 2), ("in", 2), ("out", 2))})
    J.update({f"litter_{k}": ("_litter", (k,)) for k in range(NLIT)}); J.update({f"hook_{k}": ("_hook", (k,)) for k in range(8)}); J["stem_turn"] = ("_turn", (0,)); return J


def build_library(only=None, workers=5):
    os.makedirs(PL, exist_ok=True); J = [v for k, v in jobs().items() if not only or any(k.startswith(o) for o in only)]
    with ProcessPoolExecutor(min(workers, 5)) as ex:
        for p, n, t in ex.map(_run, J): print(f"{os.path.basename(p):26s} {n:4d} parts {t / 1e3:7.0f}k tris {os.path.getsize(p) / 1e6:6.1f} MB", flush=True)


# ------------------------------------------------------------------------------------------------ cameras that look for their subject
SUN = (47.9, 145.8)                                           # elevation, azimuth from +X (deg) of the default sky of scripts/render_isaac.py


def _cloud(v):
    """Points of a plant variant (LOD2, vertices and triangle centres), plant frame."""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(f"{PL}/plant_{v:02d}_lod2.usdc"); xf = UsdGeom.XformCache(); out = []
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh): g = UsdGeom.Mesh(p); V = np.asarray(g.GetPointsAttr().Get(), float) + np.array(xf.GetLocalToWorldTransform(p).ExtractTranslation()); f = np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3); out += [V, V[f].mean(1)]
    return np.concatenate(out)


def _free(tree, A, B, skip_a=.0, skip_b=.025, r=.007, step=.009):
    """Fraction of the segments A[i] -> B[i] that hit no plant point (skip_a, skip_b = ignored length at the two ends)."""
    A, B = np.broadcast_arrays(np.asarray(A, float), np.asarray(B, float)); d = B - A; L = np.linalg.norm(d, axis=1); n = int(L.max() / step) + 2; s = np.linspace(0, 1, n)[None] * L[:, None]; ok = (s > skip_a) & (s < L[:, None] - skip_b); X = A[:, None] + d[:, None] * (s / L[:, None])[..., None]; hit = np.zeros(ok.shape, bool); hit[ok] = np.isfinite(tree.query(X[ok], distance_upper_bound=r)[0]); return float((~hit.any(1)).mean())


def find_views(rec, y_path, x_range=(10.6, 18.5)):
    """Camera "fruit" (0.35 m from a harvest-size fruit with sun on it) and "old" (yellowing leaf with petiole and stem, 0.45 m), searched among the plants that
    exist as LOD0, so that they stay right when the plants change. Returns ({name: camera}, {names of the plants to load as LOD0})."""
    from scipy.spatial import cKDTree
    el, az = np.radians(SUN); sun = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); W = {v: json.load(open(f"{PL}/plant_{v:02d}_lod2.json"))["organs"] for v in LOD0}; C = {}; pts = []; place = lambda p: (lambda R: lambda X: np.asarray(X, float) @ R.T + p["translate"])(rot([0, 0, 1], np.radians(p["yaw_deg"])))
    for p in rec:
        v = p["variant"]; C.setdefault(v, None); C[v] = _cloud(v) if C[v] is None else C[v]; pts.append(place(p)(C[v]))
    tree = cKDTree(np.concatenate(pts)); best = dict(fruit=(-9, None, None), old=(-9, None, None)); rng = np.random.default_rng(5)
    for p in rec:
        if p["variant"] not in LOD0 or not x_range[0] < p["translate"][0] < x_range[1]: continue
        f = place(p); s = -p["side"]; pen = .0 if p["variant"] in {v for v, l in HERO.values() if l == 0} else .15          # s: from the plant to the aisle is side * y
        for o in W[p["variant"]]:
            if o["cls"] == "ripe_fruit" and p["side"] * sun[1] > 0:             # row whose aisle side faces the sun (what lies behind the other one is not in the tree)
                ax = f([o["path"][-1], o["center"], o["tip"]]); ax = np.concatenate([ax[0] + (ax[1] - ax[0]) * np.linspace(.25, 1, 5)[:, None], ax[1] + (ax[2] - ax[1]) * np.linspace(.2, .9, 4)[:, None]]); r = .5 * o["width"]; tgt = .5 * (f(o["path"][-1]) + f(o["tip"])) + [0, 0, .008]
                for a in np.radians(np.arange(-65, 66, 13)):
                    for dz in (-.05, .03, .11):
                        e = tgt + .37 * unit(np.array([np.sin(a), -s * np.cos(a), 0])) + [0, 0, dz]
                        if abs(e[1] - y_path) > .42: continue
                        view = unit(e - tgt); A = ax + view * r; vis = _free(tree, e[None], A, r=.009); clear = tree.query(e)[0]
                        if vis < .85 or clear < .07: continue
                        n = unit(.75 * view + .8 * sun); lit = _free(tree, ax + n * (r + .004), ax + n * (r + .004) + 2.8 * sun, skip_a=.014, skip_b=0, r=.0115); sc = vis + 1.3 * min(lit, .75) - pen + .1 * min(clear, .2)
                        if sc > best["fruit"][0]: best["fruit"] = (sc, dict(eye=e.round(3).tolist(), target=tgt.round(3).tolist(), hfov=70, ev=11.7, fstop=1100, focus=round(float(np.linalg.norm(e - tgt) - r), 3)), p["prim"], round(vis, 2), round(lit, 2))
            if o["cls"] == "old_leaf" and .45 < o["severity"] < .95 and o["stage"] == "yellowing":
                path = f(o["path"]); b, d = f(o["blade_center"]), f(o["detach"]); tgt = .55 * b + .45 * d; q = np.concatenate([path[::6], [d], b + rng.normal(0, .03, (8, 3))])
                for a in np.radians(np.arange(-70, 71, 14)):
                    for dz in (-.12, -.03, .06, .15):
                        e = tgt + .45 * unit(np.array([np.sin(a), -s * np.cos(a), dz / .45]))
                        if abs(e[1] - y_path) > .42: continue
                        clear = tree.query(e)[0]; k = len(q) - 8; v1, v2 = _free(tree, e[None], q[:k], skip_b=.020), _free(tree, e[None], q[k:], skip_b=.05); side = np.linalg.norm(np.cross(unit(b - d), unit(e - tgt)))
                        if clear < .07: continue
                        sc = 1.4 * v1 + v2 + .5 * side - pen
                        if sc > best["old"][0]: best["old"] = (sc, dict(eye=e.round(3).tolist(), target=tgt.round(3).tolist(), hfov=69, ev=11.3, fstop=800, focus=round(float(np.linalg.norm(e - tgt)), 3)), p["prim"], round(v1, 2), round(v2, 2))
    for k, b in best.items(): print("view", k, b[2], "score %.2f" % b[0], b[3:])
    return {k: b[1] for k, b in best.items() if b[1]}, {b[2].rsplit("/", 1)[-1] for b in best.values() if b[2]}


# ------------------------------------------------------------------------------------------------ scene
def scene(path=f"{OUT}/scenes/cucumber_house.usda", seed=4, near=(10.0, 20.0), near_path=3, hero=HERO, cams=None):
    """32 x 16 m house, 9 double rows, 1008 plants. Both sides of path `near_path` between near = (x0, x1) get single plants with separate
    organs (LOD1, LOD0 for the slots in `hero`), all other plants are merged 4 m modules."""
    rng = np.random.default_rng(seed); S = Stage(path); Pl, slots = CH.layout(0, strings=False, outdir=CH.OUT); g = set()
    for i, (usd, t, yaw, sc) in enumerate(Pl):
        n = os.path.splitext(os.path.basename(usd))[0].lstrip("_"); a = n.split("_")[0]
        if a not in g: S.group(a); g.add(a)
        if a == "litter": usd = f"{PL}/{n}.usdc"
        S.ref(f"{a}/{n}_{i:04d}", usd, t, yaw, sc)
    for a in ("hooks", "stems", "far", "plants"): S.group(a)
    nm = int(round((CH.X1 - CH.X0) / CH.MOD)); near_rows = {(near_path - 1, 1), (near_path, -1)}; rec = []; recent = []; held = []; hero = hero or {}
    for r, y in enumerate(CH.ROWS):
        chwi = r in CHWI_ROWS; hk = [(1, 3, 5, 7), (2, 6), (0, 4)][(0, 0, 1, 1, 0, 2, 0, 0, 1)[r]]
        for side in (-1, 1):
            yaw = 0 if side < 0 else 180; prev = -1
            S.ref(f"stems/turn_{r}{'ab'[side > 0]}", f"{PL}/stem_turn.usdc", [CH.X1 if side < 0 else CH.X0, y, CH.CUBE_Z], yaw)
            for k in range(nm):
                a, b = CH.X0 + k * CH.MOD, CH.X0 + (k + 1) * CH.MOD; v, flip = CH._bed_choice(r, k, 0); s = int((side > 0) != flip); near_m = (r, side) in near_rows and b > near[0] and a < near[1]; first, final = (k == 0, k == nm - 1) if side < 0 else (k == nm - 1, k == 0)
                mode = "in" if first else "out" if final else "mid"; o = [a if side < 0 else b, y + side * CH.GUT_DY, CH.CUBE_Z]; feeds = near_m or ((r, side) in near_rows and b + side * -CH.MOD > near[0] and a + side * -CH.MOD < near[1])          # stems stored here climb up in the next module
                if feeds: held.append((r, side, k, v, s, mode, o, yaw))
                else: S.ref(f"stems/s{r}{'ab'[side > 0]}_{k}", f"{PL}/stems_{v}{s}_{mode}_lod2.usdc", o, yaw)
                if not near_m:
                    f = int(rng.integers(NFAR["chwicheong"])) + NFAR["baekdadagi"] if chwi else int(rng.integers(NFAR["baekdadagi"])); f = f if f != prev else (f + 1 if f + 1 < (sum(NFAR.values()) if chwi else NFAR["baekdadagi"]) else f - 1); prev = f; S.ref(f"far/f{r}{'ab'[side > 0]}_{k}", f"{PL}/far_{f}.usdc", o, yaw)
        for j, (x, yy, side, top, bot) in enumerate(q for q in slots if abs(q[1] - y) < .5):
            yaw = 0 if side < 0 else 180; z = CH.CUBE_Z + float(CH.wire_z(x)) - CH.WIRE_Z; kd = hk if rng.random() > .05 else (0, 2, 4, 6); S.ref(f"hooks/h{r}_{j:03d}", f"{CH.OUT}/hook_{rng.choice(kd)}.usdc", top, yaw); m = int((x - CH.X0) / CH.MOD); a = CH.X0 + m * CH.MOD
            if (r, side) in near_rows and a + CH.MOD > near[0] and a < near[1]:
                n = f"p{r}{'ab'[side > 0]}_{int(round((x - CH.X0 - .25) / .5)):02d}"; pool = range(NB + 1, NV + 1) if chwi else range(1, NB + 1); v, lod = hero.get(n, (0, 1))
                if not v: v = int(rng.choice([q for q in pool if q not in recent[-(len(pool) * 2 // 3):]]))          # no variant twice within the last eight
                recent.append(v); w = float(np.clip(rng.normal(0, 5), -4, 5.5)); t = [x, y + side * CH.GUT_DY, z]; t = [float(q) for q in t]; Rz = rot([0, 0, 1], np.radians(w)); piv = np.array([0, P.YS, 0]); d = rot([0, 0, 1], np.radians(yaw)) @ (piv - Rz @ piv)          # small turn about the string
                rec.append(dict(prim=f"/World/plants/{n}", variant=v, lod=lod, work_points=f"../cucumber/plants/plant_{v:02d}_lod{lod}.json", translate=[t[0] + d[0], t[1] + d[1], t[2]], yaw_deg=yaw + w, row=r, side=side))
    J = {f"stems_near_{r}{'ab'[side > 0]}_{k}": ((v, s, mode, 1, _ends(rec, r, side, v, s, o, yaw), f"stems_near_{r}{'ab'[side > 0]}_{k}"), o, yaw) for r, side, k, v, s, mode, o, yaw in held}
    with ProcessPoolExecutor(min(4, len(J) or 1)) as ex: list(ex.map(_stems, *zip(*[q[0] for q in J.values()]))) if J else None
    for n, (_, o, yaw) in J.items(): S.ref(f"stems/{n}", f"{PL}/{n}.usdc", o, yaw)
    found, fine = find_views(rec, CH.PATHS[near_path]) if cams is None else ({}, set())
    for q in rec:                                             # the plants in front of the close cameras get the fine organs
        n = q["prim"].rsplit("/", 1)[-1]; q["lod"] = 0 if n in fine else q["lod"]; q["work_points"] = f"../cucumber/plants/plant_{q['variant']:02d}_lod{q['lod']}.json"; S.ref(f"plants/{n}", f"{PL}/plant_{q['variant']:02d}_lod{q['lod']}.usdc", q["translate"], q["yaw_deg"])
    json.dump(rec, open(os.path.splitext(path)[0] + "_plants.json", "w"), indent=0); n = S.save(cams or default_cams(found)); return n, len(rec)


def default_cams(found=None):
    """aisle, hero (ripe fruit at 0.6 m), low (old leaves), wrist (0.3 m, D405 like field of view), up (along the strings), rows (1.7 m high, over the row ends),
    fruit and old (see find_views). `ev` = exposure per camera, fstop = f-number x 100."""
    y = CH.PATHS[3]; return dict(aisle=dict(eye=[9.0, y + .02, 1.50], target=[18, y, 1.32], hfov=68, ev=11.8),
        hero=dict(eye=[11.22, 5.86, 1.33], target=[11.52, 5.30, 1.25], hfov=62, ev=11.2, fstop=560, focus=.62),
        low=dict(eye=[11.75, 5.92, 1.12], target=[12.26, 5.22, 1.17], hfov=72, ev=11.3),
        wrist=dict(eye=[12.05, 5.53, 1.17], target=[11.95, 5.25, 1.215], hfov=87, ev=11.2, res=[1280, 720]),
        up=dict(eye=[13.6, 5.72, 1.35], target=[14.9, 5.30, 2.95], hfov=70, ev=12.0),
        rows=dict(eye=[1.75, 3.3, 1.70], target=[8.6, 10.6, 1.28], hfov=66, ev=11.9), **(found or {}))


if __name__ == "__main__":
    if sys.argv[1] == "plants": build_library(sys.argv[2:] or None)
    else: print(scene())
