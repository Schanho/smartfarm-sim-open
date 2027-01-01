"""Whole high-wire cucumber plant as separable organs, the stored bare stems along the row, and the USD writer with work points.

Plant frame: origin = centre of the top of the growing cube, X along the row, aisle at -Y, Z up. The crop string hangs at y = YS from the
crop wire (z = ZW). On the +1 side of a double row the plant is turned by 180 deg.

  bank = load_bank(); organs = plant(bank, seed=3, lod=1); write_plant("p.usdc", organs, TEX)

lowered=True (default): old crop, the bare stem comes out of the bundle of stored stems in the wire bows beside the gutter and climbs up to the
string. lowered=False: young crop, the stem comes straight out of the cube. LODs of the same seed have the same organs in the same place.
Numbers: docs/research_cucumber.md. Leaf order x is counted from the top (x = 1 youngest unfolded leaf below the tip).
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from . import cucumber_leaf as CL, cucumber_parts as CP
from .meshkit import bezier, curve_noise, merge, rot, unit, value_noise
from .strawberry_leaf import lin2srgb8, mix, srgb2lin
from .strawberry_plant import Organ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "out/cucumber/textures")
YS, ZW = -0.200, 2.263                    # string (y) and crop wire (z) in the plant frame: cucumber_house WIRE_DY - GUT_DY, WIRE_Z - CUBE_Z
HOOK = 0.16                               # the hook asset brings the twine down to this distance below the wire
JOIN = np.array([-.60, -.190, -.112])     # where the climbing stem leaves the bundle
STUMP = np.array([.30, -.172, -.108])     # where the stem of a cube reaches the bundle (relative to its own cube)
STORE = 3.0                               # stored length: the stem of the cube at x climbs up at x + STORE
CLIP_R = .0082                            # inner radius of the clip (stem 7-10 mm)
FORCE_LEAF = CP._assumed(15.0, "pull the petiole off the stem, plausible range 8 to 25 N")
TINTS = ((1.0, 1.0, 1.0), (.84, .91, .90), (1.13, 1.08, .98), (1.02, .95, .80))      # leaf colour variation: neutral, darker blue-green, lighter, more yellow


def load_bank(d=TEX):
    """(leaves by age, parts). The interveinal yellowing leaves of this module join the age "old" when their textures exist (see build_yellowing)."""
    L = CL.load_leaf_bank(d)
    for j, (i, sev) in enumerate(YELLOWING):
        if os.path.exists(f"{d}/old_yel{j}_top.jpg"): f = copy.copy(L["mature"][i]); f.key, f.sev, f.age = f"old_yel{j}", sev, "old"; L["old"].append(f)
    return L, CP.load_parts_bank(d)


# ------------------------------------------------------------------------------------------------ yellowing leaves (research_cucumber.md section 3, stages 1 and 2)
YELLOWING = ((0, .34), (5, .50), (3, .66), (1, .80), (4, .93))          # (mature leaf of the bank, severity)


def yellowing(leaf, sev, seed, T):
    """Recolour the textures T of a mature leaf: tissue between the veins turns yellow from the tip and margin, the veins keep a soft green seam of 3-6 mm,
    later a brown wedge grows from the tip along one side (photos refs/cucumber/old_leaf/kz_*). The dead tissue, holes and tears follow leaf.dryness() and leaf.cut(),
    the same fields that shape the mesh. leaf: copy with the key "old_yel<j>" and sev (see _yellow_job). New normal maps when T has them."""
    if leaf.damage() is None: leaf = copy.copy(leaf); leaf.key, leaf.sev = "old_yel", sev
    rng = np.random.default_rng(seed); r = 1024; res = T["top"].shape[0]; X, Y = leaf.grid(r); Q = np.column_stack([X.ravel(), Y.ravel()]).astype(np.float64); im = lambda a: np.asarray(a, np.float32).reshape(r, r); W, k = leaf.W, leaf.k
    d1, d2 = im(leaf.vein(Q, 1)[0]), im(leaf.vein(Q, 2)[0]); e3 = im(leaf.cell3(Q)[0]); sdf = im(leaf._sample(leaf.sdf, Q)); N = lambda c, o=3: value_noise((r, r), c, rng, o).astype(np.float32); n1, n2, n3 = N(4), N(16), N(70, 2); G = lambda d, w: np.exp(-(d / w) ** 2); ss = CL.smooth
    seam = np.clip(np.maximum(.95 * G(d1, .0040 * k * (1.15 - .35 * sev) * (1 + .25 * n2)), .80 * G(d2, .0026 * k * (1.2 - .5 * sev) * (1 + .3 * n2))) + .12 * G(e3, .0011 * k), 0, 1); edge = 1 - np.clip(sdf / (.28 * W), 0, 1); yy = np.clip(Y / leaf.L, -.4, 1); side = rng.choice([-1, 1]); sx = np.clip(side * X / (.5 * W), -1, 1)
    p = 1.75 * sev - .62 + .30 * yy + .42 * edge ** 1.5 + .30 * n1 + .12 * n2 + .05 * n3; q = p - (1.05 - .45 * sev) * seam; yel = ss(-.05, .65, q); full = ss(.42, 1.15, q); n5, n6 = N(210, 2), N(48, 2)
    b = im(leaf.dryness(Q)) + .013 * n3 + .009 * n5; ct = im(leaf.cut(Q)) + .0007 * n2; near = ss(.0030, .0012, ct) * (sdf > .004); br = np.maximum(ss(-.008, .016, b), near); halo = np.maximum(ss(-.17, -.004, b + .03 * n2), ss(.009, .002, ct) * (sdf > .008)) * (1 - br)
    rim = np.maximum(np.exp(-((b - .006) / .013) ** 2), .8 * near * ss(.0008, .0022, ct)); fold = 1 - 1.4 * np.abs(leaf._dn(Q, 1).reshape(r, r)); wr2 = 1 - 2.2 * np.abs(n6); dk = np.clip(.42 + .34 * n1 + .22 * n2 + .20 * n3 + .12 * n5 - .22 * fold - .16 * wr2 + .30 * G(np.minimum(d2, e3), .0005 * k), 0, 1); H = br * (4.2e-4 * wr2 + 1.7e-4 * (1 - 2.2 * np.abs(N(120, 2))) + 3e-5 * n5)
    up = lambda a: cv2.resize(a[::-1], (res, res), interpolation=cv2.INTER_CUBIC).clip(0, 1); one = np.ones((res, res, 3), np.float32); yel, full, br, halo, seam, rim, dk = (up(a) for a in (np.maximum(yel, .8 * halo), full, br, halo, seam, rim, dk)); c = lambda *v: srgb2lin(v).astype(np.float32); L = {a: srgb2lin(b.astype(np.float32)) for a, b in T.items() if a in ("top", "bottom", "trans")}; n4 = cv2.resize((n2 + .7 * n3)[::-1], (res, res), interpolation=cv2.INTER_CUBIC)
    lum = L["top"] @ np.array([.2126, .7152, .0722], np.float32); det = (lum / (cv2.GaussianBlur(lum, (0, 0), res / 60) + 1e-4))[..., None].clip(.55, 1.6) ** .75; yc = mix(c(146, 160, 52) * one, c(196, 184, 70), full); yc = mix(yc, c(206, 172, 84), .65 * halo); bc = mix(c(186, 150, 98) * one, c(92, 64, 38), dk); bc = mix(bc, c(150, 138, 116), .30 * ss(.2, 1.1, n4))
    t = mix(L["top"], yc * det ** .6, .92 * yel); t = mix(t, t * [.80, 1.0, .92], .5 * seam * (1 - yel)); t = mix(t, bc * det ** .7, .97 * br); t = mix(t, c(66, 42, 24), .72 * rim); b = mix(L["bottom"], mix(c(166, 178, 92) * one, c(202, 192, 104), full) * det ** .5, .78 * yel); b = mix(b, bc * 1.20, .93 * br); b = mix(b, c(84, 58, 36), .55 * rim); a = mix(L["trans"], mix(c(196, 204, 62) * one, c(226, 208, 78), full), .85 * yel); a = mix(a, a * [.72, .86, .8], .6 * seam); a = mix(a, c(190, 150, 62), .5 * halo); a = mix(a, c(118, 84, 46), .95 * br); a = a * (1 - .55 * rim)[..., None]; O = {}; gy, gx = np.gradient(H, leaf.S / r); gx, gy = (cv2.resize(v[::-1], (res, res), interpolation=cv2.INTER_LINEAR)[..., None] for v in (gx, gy))
    for s in ({"normal", "normalf"} & set(T)):                                             # crinkles of the dead tissue on top of the quilting of the mature leaf
        v = T[s].astype(np.float32) / 127.5 - 1; v = v / np.maximum(v[..., 2:], .2); q = np.clip(.45 * yel + .35 * br, 0, .7)[..., None]; v = np.concatenate([v[..., :1] * (1 - q) - gx, v[..., 1:2] * (1 - q) - gy, np.ones_like(gx)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True); O[s] = (255 * (v * .5 + .5) + .5).astype(np.uint8)
    return dict(**O, top=lin2srgb8(np.clip(t, 0, 1)), bottom=lin2srgb8(np.clip(b, 0, 1)), trans=lin2srgb8(np.clip(a, 0, 1)), rough=np.clip(T["rough"].astype(np.float32) + 34 * br + 10 * yel, 5, 255).astype(np.uint8))


def _yellow_job(a):
    d, j = a; i, sev = YELLOWING[j]; cv2.setNumThreads(2); lf = copy.copy(CL.load_leaf_bank(d)["mature"][i]); rd = lambda s, f=1: cv2.imread(f"{d}/{lf.key}_{s}", f); T = {s: rd(s + ".jpg")[..., ::-1] for s in ("top", "bottom", "trans")}; T["rough"] = rd("rough.jpg", 0); T.update({s: rd(s + ".png")[..., ::-1] for s in ("normal", "normalf")}); lf.key, lf.sev, lf.age = f"old_yel{j}", sev, "old"; O = yellowing(lf, sev, 5100 + j, T)
    CL.save_tex(d, lf.key, O)


def build_yellowing(d=TEX, workers=5):
    cv2.setNumThreads(1)                                   # stops the OpenCV threads of the parent, they crash forked workers
    with ProcessPoolExecutor(workers) as ex: list(ex.map(_yellow_job, [(d, j) for j in range(len(YELLOWING))]))


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------------------------ growth rules (x = order from the top)
def blade_width(x):
    x = min(x, 10.0); return .01 * (-.2377 * x * x + 4.7643 * x + .762)


def petiole_size(x):
    x = min(x, 10.0); return .01 * (-.1433 * x * x + 2.9855 * x - .277), .001 * (-.0713 * x * x + 1.4364 * x + .944) * .88


def fruit_length(days, full):
    return .034 + (full - .034) / (1 + np.exp(-(days - 6.8) / 1.25)) if days > -.5 else .034 * max(.45, 1 + .16 * days)


# ------------------------------------------------------------------------------------------------ main stem
def stem_curve(rng, z_top, lowered):
    """Centre line of the stem (bottom to top) that winds loosely round the string, plus the clip heights."""
    z1 = rng.uniform(.15, .55) if lowered else rng.uniform(.30, .42); zc = [z1 + rng.uniform(.02, .10)]
    while zc[-1] < z_top - .42: zc.append(zc[-1] + rng.uniform(.38, .60))
    if zc[-1] > z_top - .10: zc.pop()
    rc = CLIP_R + .0022; ph = rng.uniform(0, 6.283); K = []
    for i, z in enumerate(zc):                                                             # at a clip the string lies in its slot, in between the stem bows out
        ph += rng.normal(0, .8); K.append((z, rc * np.cos(ph), rc * np.sin(ph)))
        if i + 1 < len(zc):
            for f in (.3, .7): a = ph + rng.normal(0, .5); q = rc + rng.uniform(.001, .016); K.append((z + f * (zc[i + 1] - z), q * np.cos(a), q * np.sin(a)))
    a = rng.uniform(0, 6.283); K.append((max(z_top - .03, zc[-1] + .06), rc * np.cos(ph) + .012 * np.cos(a), rc * np.sin(ph) + .012 * np.sin(a))); K.append((z_top, K[-1][1] + .012 * np.cos(a), K[-1][2] + .012 * np.sin(a)))
    K.insert(0, (z1 - .02, K[0][1] - .004, K[0][2] + .002)); K = np.array(K); z = np.linspace(z1, z_top, int((z_top - z1) / .006))
    U = np.stack([PchipInterpolator(K[:, 0], K[:, 1])(z), PchipInterpolator(K[:, 0], K[:, 2])(z) + YS, z], 1)
    d = unit(U[4] - U[0]); p3 = U[0]
    if lowered:
        L = bezier(JOIN, JOIN + [rng.uniform(.12, .40), rng.normal(0, .012), rng.uniform(-.030, .015)], p3 - d * rng.uniform(.10, .24) * min(1, z1 / .3) - [rng.uniform(-.05, .15), rng.normal(0, .008), 0], p3, 120); t = np.linspace(0, 1, 120); w = np.sin(np.pi * t) ** .8       # every stem climbs in its own bow: steep, flat, early, late
        L = L + np.stack([.016 * curve_noise(120, 4, rng), .007 * curve_noise(120, 4, rng), .012 * curve_noise(120, 3, rng)], 1) * w[:, None]
    else:
        L = bezier([0, 0, -.022], [0, 0, rng.uniform(.05, .10)], p3 - d * .14, p3, 90)
    P = np.concatenate([L[:-1], U]); P[:, 0] += .004 * curve_noise(len(P), 9, rng) * np.clip(np.arange(len(P)) / 40, 0, 1); return CP.resample(P, int(CP.arc(P)[-1] / .004)), zc


def node_arcs(rng, L, pitch):
    """Arc lengths (bottom to top) of the nodes; the internodes near the tip are still short."""
    d = [.022]; g = [.032, .045, .058, .070, .080]
    while L - d[-1] > .035:
        k = len(d) - 1; d.append(d[-1] + (g[k] * rng.uniform(.88, 1.12) if k < len(g) else pitch * float(np.clip(rng.normal(1, .10), .75, 1.25))))
    return (L - np.array(d))[::-1][1:] if L - d[-1] < .012 else (L - np.array(d))[::-1]


def petiole_curve(p, out, az1, elev0, elev1, length, r, rng, n=46):
    """Petiole from the skin of the stem: starts along `out`, turns to azimuth az1 (towards the light) and from elev0 to elev1."""
    a0 = np.arctan2(out[1], out[0]); da = wrap_pi(az1 - a0); t = np.linspace(0, 1, n); e = elev0 + (elev1 - elev0) * t ** 1.35 + .07 * curve_noise(n, 2, rng) * np.sin(np.pi * t); az = a0 + da * (t * t * (3 - 2 * t)) ** .8 + .06 * curve_noise(n, 2, rng) * np.sin(np.pi * t)
    e = e + .30 * np.exp(-t / .05); D = np.stack([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)], 1); P = np.zeros((n, 3)); P[1:] = np.cumsum(.5 * (D[1:] + D[:-1]), 0) * length / (n - 1); return P + p + out * r * .35 - np.array([0, 0, .0035])


def _foot(P, diameter, node, mat, lod):
    """The petiole runs down into the stem: without this its flat lower end shows as a step where a leaf points at the camera."""
    d = unit(P[1] - P[0]); o, T, r = node["out"], node["tangent"], node["radius"]; q = .5 * diameter * 1.45; h = 3.6 * q + .006; A = node["pos"] + o * r * .80 - T * h; n = 14 if lod == 0 else 9
    C = bezier(A, A + T * h * .50, P[0] - d * h * .25, P[0], n); t = np.linspace(0, 1, n); w = r * .10 + (1.01 * q - r * .10) * t ** 1.25; C = np.concatenate([C, P[0] + d * np.array([[.0025], [.005]])]); return CP.stalk(C, np.concatenate([w, [.96 * q, .70 * q]]), mat, 5, .10, 24 if lod == 0 else 12, tile=.06, cap=False)          # narrow where it leaves the stem, ends inside the petiole


def _leaf(leaf, age, P, seed, lod, tilt, roll, scale, diameter, hair, shape=None, node=None):
    """leaf_organ along an own petiole in the plant frame. node: node of the stem it stands on, for the foot of the petiole (not at LOD2)."""
    d = P[-1] - P[-4]; a = np.arctan2(d[1], d[0]) - np.pi / 2; R = rot([0, 0, 1], a); sev = getattr(leaf, "sev", 0.0); aged = age == "dead" or (age == "old" and sev > .6)
    ms, info = CL.leaf_organ(leaf, seed, age, diameter=diameter, tilt=tilt, roll=roll, yaw=0.0, scale=scale, lod=lod, hair=False, shape=shape, path=(P - P[0]) @ R, aged_petiole=aged)
    ms = [m.transform(R=R, t=P[0]) for m in ms]
    if node is not None and lod < 2: ms.insert(0, _foot(P, diameter, node, next(m.mat for m in ms if m.mat.startswith("cuc_petiole")), lod))
    if hair and lod < 2 and age != "dead":                                                 # the same stiff hairs at LOD0 and LOD1, fine down only at LOD0
        t = np.linspace(0, 1, len(P)); rp = .5 * diameter * np.interp(t, [0, .035, .10, .5, .93, 1], [1.45, 1.28, 1.05, .95, .92, .80]); ms += CP.bristles(P, rp, seed + 9, CP.BRISTLE * {"young": 1.5, "old": .55 if sev < .6 else .3}.get(age, 1.0), lod, amp=.115, length=(.0014, .0029), radius=1.0e-4)
        if lod == 0: ms += CP.stalk_hairs(P, rp, np.random.default_rng(seed + 9), 2.0e5, .0010, 1.5e-5, bristle=0)
    if lod:
        for m in ms: m.mat = m.mat + "@f" if m.mat.startswith("leaf:") else m.mat
    return ms, info


# ------------------------------------------------------------------------------------------------ whole plant
def far_args(seed):
    """Wider spread of vigour, height and leaf number for plants of the merged far modules, so that the canopy there is no even wall: plant(..., **far_args(seed))."""
    r = np.random.default_rng([int(seed), 41]); return dict(vig=float(r.uniform(.82, 1.15)), tip=float(r.uniform(.05, .80)), n_leaves=int(r.integers(13, 20)))


def plant(bank, seed, lod=1, kind="baekdadagi", n_leaves=None, n_old=None, n_dead=None, n_ready=None, n_shoots=None, lowered=True, tip=None, fine=(-1.0, 9.0), hair=True, string=True, vig=None, n_grow=None):
    """List of Organ. n_leaves: leaves on the stem (15-18) including n_old yellowing and n_dead dry ones at the bottom; n_ready: harvest-size
    fruits, n_grow: growing ones with a set fruit of 4 to 21 cm (5-7); tip: height of the growing point below the wire; vig: size of the leaves (1 = normal), see far_args(); fine: with lod=0 only organs whose base is in this z range (plant frame) get LOD0."""
    leaves, parts = bank; g = lambda k: np.random.default_rng([seed, k]); rng = g(0); H = parts[kind, "harvest"]; Y_, O_ = parts[kind, "young"], parts[kind, "ovary"]
    n_leaves = n_leaves or int(rng.integers(16, 19)); n_old = int(rng.integers(2, 4)) * (rng.random() < .4) if n_old is None else n_old; n_dead = int(rng.random() < .10) if n_dead is None else n_dead; n_shoots = int(rng.choice([0, 1, 2, 3], p=[.35, .35, .2, .1])) if n_shoots is None else n_shoots; n_ready = int(rng.integers(1, 3)) if n_ready is None else n_ready
    tip = rng.uniform(.06, .50) if tip is None else tip; z_top = ZW - tip - .05; pitch = rng.uniform(.078, .092); vg = rng.uniform(.93, 1.08); vig = vg if vig is None else vig; of = lambda z: lod if lod or fine[0] <= z <= fine[1] else 1
    C, zc = stem_curve(g(1), z_top, lowered); L = CP.arc(C)[-1]; nodes = node_arcs(g(2), L, pitch); N = len(nodes); order = N - np.arange(N)                       # order[i] = x of node i
    thick = rng.uniform(.93, 1.10); rad = lambda t: thick * np.interp(L * (1 - np.asarray(t)), [0, .10, .35, .8, 1.6, 2.6], [.0027, .0033, .0040, .0044, .0049, .0054]); age = lambda t: np.interp(L * (1 - np.asarray(t)), [0, .5, 1.1, 1.6, 2.4], [0, .14, .36, .62, .92])
    st = CP.stem(C, rad, nodes, int(g(3).integers(1 << 30)), lod, age, zigzag=7.0, scars_below=float(nodes[N - n_leaves]) - 1e-4 if N > n_leaves else 0.0, hair_density=4.2e5 if hair else 0, stub_prob=.55)
    org = [Organ("stem", "stem", st.meshes, st.P[0], unit(st.dense[3] - st.dense[0]), False, dict(diameter=float(2 * np.median(st.r)), length=float(L)), CP.resample(st.dense, 120))]; tp = st.top
    ap = CP.place(CP.apex(int(g(4).integers(1 << 30)), of(z_top), tp["r"], v0=tp["v0"], key=tp["key"]), tp["R"], tp["t"]); org.append(ap)
    clips = []                                                                             # placed first: leaves and fruits keep away from them
    for j, z in enumerate(zc):
        s = float(np.interp(z, np.maximum.accumulate(st.P[:, 2]), st.s)); near = np.abs(nodes - s).min(); s += .028 * np.sign(s - nodes[np.abs(nodes - s).argmin()] + 1e-6) if near < .014 else 0; clips.append((s, int(g(9).integers(1 << 20)) + j, z, f"clip_{j}"))
    clip_o = [_clip(st, s, (0.0, YS), sd, 1, n) for s, sd, z, n in clips]; clip_t = cKDTree(np.concatenate([q for o in clip_o for m in o.meshes for q in (m.v, m.v[m.tris()].mean(1))]))
    stem_t = cKDTree(st.dense[::2]); stem_r = st.dense_r[::2]; blades, stalks, faces = [], [], []                         # clearance tests against what is already there

    def stem_hit(X, skip=None, gap=.002):
        d, i = stem_t.query(X); return np.maximum(stem_r[i] + gap - d, 0).sum() / .004 if skip is None else np.where(np.abs(i - skip) > 6, np.maximum(stem_r[i] + gap - d, 0), 0).sum() / .004

    # leaves ----------------------------------------------------------------------------------------------------------------------------
    last = None; r5 = g(5); info = {}
    for i in range(N - 1, -1, -1):
        x = order[i]
        if x > n_leaves: break
        nd = st.nodes[i]; low = n_leaves - x; ag = "dead" if low < n_dead else "old" if low < n_dead + n_old else "young" if x <= 3 or (x == 4 and r5.random() < .5) else "mature"; q = np.random.default_rng([seed, 100 + int(x)])
        pool = [f for f in leaves[ag] if f.key != last] or leaves[ag]; W = min(blade_width(x) * vig * float(np.clip(q.normal(1, .07), .82, 1.18)) * {"old": .97, "dead": .92}.get(ag, 1), .285); pool.sort(key=lambda f: abs(np.log(f.W / W)) + .25 * q.random()); lf = pool[int(q.integers(min(3, len(pool))))] if ag != "dead" else pool[int(q.integers(len(pool)))]
        if ag == "old": sv = q.uniform(.50, .95) - .25 * (low - n_dead); lf = min(pool, key=lambda f: abs(f.sev - sv) + .06 * q.random() + (.0 if f.key.startswith("old_yel") or f.sev < .3 else .22))          # the lowest leaf is the most yellow one
        last = lf.key; sc = W / lf.W
        lp, dp = petiole_size(x); lp *= float(np.clip(q.normal(1.0, .09), .8, 1.2)); dp *= vig * (.75 if ag == "dead" else 1); a0 = np.arctan2(nd["out"][1], nd["out"][0]); dl = wrap_pi(a0 + np.pi / 2); front = abs(dl) < 2.0; az = -np.pi / 2 + dl * .62 if front else np.pi / 2 + wrap_pi(a0 - np.pi / 2) * .8
        e0 = q.uniform(.55, .90) if x > 3 else q.uniform(.8, 1.1); e1 = {"old": q.uniform(-.75, -.15), "dead": q.uniform(-1.3, -.7)}.get(ag, float(np.interp(x, [1, 4, 8, 14, 20], [.75, .40, .18, .0, -.2])) + q.normal(0, .12)); tl = {"old": q.uniform(.95, 1.35), "dead": q.uniform(1.2, 1.5)}.get(ag, float(np.interp(x, [1, 3, 5, 8, 12, 18], [-.05, .15, .42, .68, .90, 1.08])) + q.normal(0, .15)); sd = int(q.integers(1 << 30)); best = None
        for k in range(26):                                                                # same leaf in slightly different poses, the least tangled one wins
            j = 0 if k == 0 else 1; P = petiole_curve(nd["pos"], nd["out"], az + j * q.normal(0, .33), e0 + j * q.normal(0, .10), e1 + j * q.normal(0, .14), lp * (1 + j * q.normal(0, .07)), nd["radius"], np.random.default_rng(sd)); t2 = tl + j * q.normal(0, .13); ro = q.normal(0, .17); ms, inf = _leaf(lf, ag, P, sd, 2, t2, ro, sc, dp, False); X = ms[-1].v; X2 = np.concatenate([X, X[ms[-1].tris()].mean(1)])
            sh = stem_hit(X2, gap=.0005); hit = 1.5 * stem_hit(X) + 6.0 * sh + stem_hit(P[8:], None) + 6.0 * float((clip_t.query(CP.resample(P, 130))[0] < .5 * dp + .0010).sum()) + 2.0 * float((clip_t.query(X)[0] < .004).sum()) + (0 if not blades else float((blades_t.query(X2)[0] < .0045).sum()) + 2.0 * float((blades_t.query(P[6:])[0] < .006).sum())) + (0 if not stalks else 2.0 * float((stalks_t.query(X)[0] < .006).sum())) + .5 * k
            if best is None or hit < best[0]: best = (hit, P, t2, ro, X, ms[-1].tris())
            if hit < 3 and sh < .1: break
        _, P, t2, ro, X, Fx = best; faces.append(Fx); ld = of(P[-1, 2]); ms, inf = _leaf(lf, ag, P, sd, ld, t2, ro, sc, dp, hair, node=nd); blades.append(X); stalks.append(P[4:]); blades_t, stalks_t = cKDTree(np.concatenate(blades + [b[f].mean(1) for b, f in zip(blades, faces)])), cKDTree(np.concatenate(stalks))
        c = int(np.searchsorted(CP.arc(P), .35 * nd["radius"] + .007 + nd["radius"] * .65)); gr = int(np.searchsorted(CP.arc(P), min(.045, .4 * lp))); tn = int(q.choice(4, p=[.34, .26, .24, .16])) if ag in ("mature", "young") else int(q.choice([0, 2]))
        for m in ms: m.mat = m.mat + f"#{tn}" if m.mat.startswith("leaf:") else m.mat
        aged = ag in ("old", "dead"); w = dict(detach=(nd["pos"] + nd["out"] * nd["radius"]).tolist(), cut=P[c].tolist(), cut_axis=unit(P[c + 1] - P[c - 1]).tolist(), cut_diameter=float(dp * 1.15), grasp=P[gr].tolist(), diameter=float(dp), length=float(lp), mass=inf["mass"], blade_width=float(W), blade_center=X.mean(0).tolist(), stage={"old": "yellowing", "dead": "dry"}.get(ag, ag), severity=float(getattr(lf, "sev", 0) or 0), order=int(x), force_detach=FORCE_LEAF)
        org.append(Organ(f"{'old_leaf' if aged else 'leaf'}_{x:02d}", "old_leaf" if aged else "leaf", ms, P[0], unit(P[3] - P[0]), True if aged else False, w, P)); info[int(x)] = P

    # fruits: about one per two axils, flowers at nearly every young axil ------------------------------------------------------------------
    r6 = g(6); flower_x = r6.uniform(4.4, 5.7); x0 = int(np.ceil(flower_x + 1.5)); grow = [x for x in range(x0, int(np.ceil(flower_x + 9.0)))]; n_grow = int(r6.choice([5, 6, 7], p=[.25, .5, .25])) if n_grow is None else n_grow
    xs = {x for x in range(3, x0) if r6.random() < .85}; drop = r6.permutation(len(grow))[:max(0, len(grow) - n_grow)]; xs |= {x for j, x in enumerate(grow) if j not in drop}                    # flowers and buds, then set fruits (a few axils lost theirs)
    r1 = int(np.ceil(flower_x + 9.7)); ripe = set(int(x) for x in r6.choice(np.arange(r1, r1 + 2 + n_ready), n_ready, replace=False)); xs |= ripe
    pts = np.concatenate(blades + [b[f].mean(1) for b, f in zip(blades, faces)]); others = []; ripe_n = 0
    for x in sorted(xs):
        i = N - x
        if i < 1: continue
        nd = st.nodes[i]; q = np.random.default_rng([seed, 200 + x]); fr = H[int(q.integers(len(H)))]; days = x - flower_x + q.normal(0, .35); days = max(days, 9.7) if x in ripe else min(days, 8.1); r_min = .237 if kind == "baekdadagi" else .230; l = max(fr.L * q.uniform(.95, 1.0), r_min) if x in ripe else fruit_length(days, fr.L); stg = "auto"
        if l < .058: fr = O_[int(q.integers(len(O_)))]; sc = l / fr.L; stg = "open" if -.6 < days < 1.6 else "half" if -1.3 < days <= -.6 else "bud" if days <= -.6 else "withered"; stg = "withered" if x in grow else stg
        elif l < .150: fr = Y_[int(q.integers(len(Y_)))]; sc = l / fr.L
        else: sc = l / fr.L; stg = "withered" if q.random() < np.interp(l, [.15, .25], [.95, .75]) else None
        pl = q.uniform(.012, .024) if l < .058 else q.uniform(.034, .062) * np.interp(l, [.06, .16], [.6, 1.0]); s0 = int(q.integers(1 << 30)); best = None; av = info.get(x)
        for k in range(64 if l > .058 else 12):                                             # hangs beside the petiole; keep it out of stem, petioles and blades
            sd = (-1) ** (k + s0 % 2) * q.uniform(.55, 1.25); R, t = st.axil(i, up=q.uniform(.85, 1.25), side=sd); d0 = R[:, 2]; oh = unit(d0 * [1, 1, 0]); e = None if fr.stage == "ovary" else unit(oh * (q.uniform(.05, .30) if k < 14 else q.uniform(.15, .60)) + [0, 0, -1.0]); o = CP.fruit_organ(fr, t, d0, s0, 2, pl, e, stg, sc); w = o.work; ax = PchipInterpolator([0, .5, .55, 1.0], np.array([o.path[-1], w["center"], w["grasp"], w["tip"]]))(np.linspace(0, 1, 40)); rr = .5 * w["width"] * np.interp(np.linspace(0, 1, 40), [0, .05, .16, .9, 1], [.35, .6, .95, .95, .5]); T = cKDTree(ax)
            def pen(X, r0=0.0, slack=.001): dd, ii = T.query(X, distance_upper_bound=.05); ok = np.isfinite(dd); return float(np.maximum(rr[ii[ok]] + r0 - slack - dd[ok], 0).sum()) / .004
            ps = pen(st.dense[::2], .0045); hard = 2.0 * ps + 5.0 * max(ps - .25, 0) + 2.0 * pen(np.concatenate(stalks), .0032, .0) + 2.0 * pen(pts, .0, .0) + 3.0 * pen(clip_t.data) + 2.0 * float((clip_t.query(o.path)[0] < .5 * w["diameter"] + .001).sum()) + (sum(3.0 * pen(a, b) for a, b in others)); hit = hard + .04 * k
            if best is None or hit < best[0]: best = (hit, t, d0, e, ax, rr)
            if hard < .06: break                                                           # up to 64 poses, wider and leaning out more, until the fruit hangs free
        _, t, d0, e, ax, rr = best; o = CP.fruit_organ(fr, t, d0, s0, of(t[2] - .5 * l), pl, e, stg, sc, name=f"fruit_{x:02d}"); others.append((ax[::3], float(rr.max()))); ln = o.work["length"]
        if fr.stage == "ovary" and x not in grow: o.name = f"flower_{x:02d}"
        else:
            ready = x in ripe; o.cls = "ripe_fruit" if ready else "unripe_fruit"; o.work["stage"] = "harvest" if ready else "growing"; ripe_n += ready
            if not ready: f = (o.work["cut_diameter"] / .005) ** 2; o.work["force_cut"] = CP._assumed(round(float(np.clip(12 * f, .5, 18)), 2), "cut the peduncle, 12 N scaled with its section"); o.work["force_pull"] = CP._assumed(round(float(np.clip(15 * f, .5, 22)), 2), "pull the fruit off, scaled with the stalk section")
        o.work.update(order=int(x), days=float(round(days, 1))); org.append(o)
    # tendrils, side shoots, male flowers ---------------------------------------------------------------------------------------------------
    fr_ax = cKDTree(np.concatenate([a for a, _ in others])) if others else None
    for i in range(N - 1, -1, -1):
        x = int(order[i]); q = np.random.default_rng([seed, 300 + x]); bare = x > n_leaves
        if x < 2 or q.random() > (.60 if bare else .92 if x < 13 else .80) * (.75 if lod == 2 else 1): continue
        nd = st.nodes[i]; sd = q.choice([-1, 1]) * q.uniform(.75, 1.3); R, t = st.axil(i, up=q.uniform(.5, 1.0), side=sd); sp = R.T @ (np.array([0, YS, t[2] + .03]) - t); reach = np.linalg.norm(sp[:2]); s0 = int(q.integers(1 << 30)); u = q.random(3); sup = None
        kd = "young" if x <= 4 else "wrapped" if u[0] < (.25 if bare else .50) else "dry" if (bare and u[1] < .66) or (x > 13 and u[1] < .40) else "free"; dry = kd == "dry" or (kd == "wrapped" and ((bare and u[1] < .66) or (x > 14 and u[1] < .3)))          # the bare stem is alive: a third of its tendrils are still green and long; ld = of(t[2])
        if kd == "wrapped":                                                                # two thirds hold the own string, one third the petiole of another leaf up to 0.35 m away
            if .006 < reach < .09 and (u[2] < .67 or bare): sup = (sp, R.T @ np.array([0, 0, 1.0]), .001)
            else:
                best = None
                for xx, PP in info.items():
                    if xx == x or bare: continue
                    for c in q.uniform(.25, .85, 2):
                        m = int(c * (len(PP) - 2)) + 1; p = PP[m]; v = p - t; D = np.linalg.norm(v); w = t + v * np.linspace(.12, .94, 16)[:, None] + np.outer(np.sin(np.pi * np.linspace(.12, .94, 16)) * .12 * D, R[:, 2])
                        if not .05 < D < .35 or v @ R[:, 2] < -.2 * D: continue
                        h = float((stem_t.query(w)[0] < .008).sum() + (blades_t.query(w)[0] < .006).sum() + (0 if fr_ax is None else (fr_ax.query(w)[0] < .024).sum()) + 6 * D)
                        if best is None or h < best[0]: best = (h, p, PP[m + 1] - PP[m - 1], .5 * petiole_size(xx)[1] * vig)
                if best is None or best[0] > 4.5: kd = "dry" if dry else "free"
                else: sup = (R.T @ (best[1] - t), R.T @ best[2] * q.choice([-1, 1]), best[3], True)
        try: o = CP.tendril(s0, float(np.interp(x, [2, 5], [.05, .12])) * q.uniform(.8, 1.2) if x < 5 else (q.uniform(.07, .22) if dry else q.uniform(.14, .28)) if bare else q.uniform(.15, .29), kd, ld, dry=dry, r=q.uniform(.00075, .00110) * (.85 if dry else .8 if x < 5 else 1), support=sup)
        except (ValueError, IndexError, FloatingPointError): continue
        o.name = f"tendril_{x:02d}"; org.append(CP.place(o, R, t))
    r8 = g(8); cand = [i for i in range(N) if 5 <= order[i] <= n_leaves - 1]
    for i in r8.choice(cand, min(n_shoots, len(cand)), replace=False):
        R, t = st.axil(int(i), up=.55, side=r8.choice([-1, 1]) * r8.uniform(0, .35)); o = CP.side_shoot(int(r8.integers(1 << 30)), float(np.exp(r8.uniform(np.log(.022), np.log(.11)))), of(t[2])); o.name = f"side_shoot_{int(order[i]):02d}"; org.append(CP.place(o, R, t))
    if r8.random() < .08:
        i = int(r8.choice(cand)); R, t = st.axil(i, up=.9, side=.5); o = CP.male_cluster(int(r8.integers(1 << 30)), lod=of(t[2])); o.name = f"male_flowers_{int(order[i]):02d}"; org.append(CP.place(o, R, t))
    # clips and string ----------------------------------------------------------------------------------------------------------------------
    for (c_s, sd, z, n), o in zip(clips, clip_o): org.append(o if of(z) == 1 else _clip(st, c_s, (0.0, YS), sd, of(z), n))
    if string:
        lo = float(g(10).uniform(.02, .22)) if lowered else -.015; org.append(_string([.0, YS if lowered else -.004, lo], [0, YS, ZW - HOOK], seed + 77, lod))
        if g(11).random() < .75: org.append(_string_end(float(g(12).uniform(lo + .01, zc[0] - .01) if g(12).random() < .6 else clips[int(g(12).integers(len(clips)))][2] + .004), YS, seed, lod))          # 1 to 2 loose ends per metre of row
    for o in org:          # tendrils and side shoots come without a full cut description: add cut point, cutter axis and diameter from the centre line
        if o.cls in ("tendril", "side_shoot") and o.path is not None and "cut_axis" not in o.work:
            C = np.asarray(o.path, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; at = lambda d: np.array([np.interp(d, s, C[:, k]) for k in range(3)]); d = min(.006, .2 * s[-1]) if o.cls == "tendril" else min(.003, .2 * s[-1])
            o.work.update(cut=at(d).tolist(), cut_axis=unit(at(d + .001) - at(max(d - .001, 0))).tolist(), cut_diameter=float(o.work["diameter"] * (1.10 if o.cls == "tendril" else 1.0)))
    return org


def _clip(st, s, xy, seed, lod, name):
    """Red ring clip: four tints, never quite level, one in ten has slipped or stands half open."""
    rng = np.random.default_rng(seed + 5); P, T, r = st.at(s); odd = rng.random(); key = f"cuc_clip_r{rng.choice(4, p=[.36, .28, .18, .18])}"; o = CP.vine_clip(seed, key, r_in=CLIP_R, lod=lod, open_=float(rng.uniform(.5, 1.2)) if odd < .05 else 0.0)
    if lod == 2:                                                                           # ring and tab are enough from far away
        a = np.linspace(0, 2 * np.pi, 9); o.meshes = [CP.stalk(np.stack([(CLIP_R + .001) * np.cos(a), (CLIP_R + .001) * np.sin(a), 0 * a], 1), .0024, key, 0, 0, 4, cap=False), CP.stalk(np.array([[-CLIP_R - .001, 0, 0], [-CLIP_R - .008, 0, 0]]), .0026, key, 0, 0, 4)]
    p = np.array(o.work["string_point"]); d = np.array([xy[0] - P[0], xy[1] - P[1], 0]); C = st.dense[(np.linalg.norm(st.dense - P, axis=1) < .02)]; rC = np.interp(np.linalg.norm(C - P, axis=1), [0, .02], [r, r]) * 1.06; best = None; loose = .05 <= odd < .10
    for k in range(24):                                                                    # sits across the stem, tilted as far as the stem inside allows
        z = unit(T + (np.array([0, 0, 1.0]) - T) * rng.uniform(0, .8)); u = unit(d - z * (d @ z)); v = np.cross(z, u); a1 = rng.choice([-1, 1]) * rng.uniform(.38, .55) if loose and k < 16 else rng.normal(0, .18); a2 = rng.normal(0, .12); R = rot(v, a1) @ rot(u, a2) @ np.stack([u, v, z], 1); q = np.array([xy[0], xy[1], P[2]]) - R @ p; m = P - q; q = q + (m - R[:, 2] * (m @ R[:, 2])) * (0 if k < 4 else rng.uniform(0, .8))
        L = (C - q) @ R; w = np.abs(L[:, 2]) < .0042; h = float(np.maximum(np.hypot(L[w, 0], L[w, 1]) + rC[w] - CLIP_R, 0).max()) if w.any() else 0.0
        if best is None or h < best[0]: best = (h, R, q)
        if h < 2e-4: break
    o.name = name; return CP.place(o, best[1], best[2])


def _string_end(z0, y, seed, lod):
    """Loose end of twine tied at height z0: falls down, curls, sometimes lies over the stored stems."""
    rng = np.random.default_rng([seed, 55]); L = rng.uniform(.07, .34); a = rng.uniform(0, 6.283); h = np.array([np.cos(a), .35 * np.sin(a), 0]); n = {0: 60, 1: 26, 2: 10}[lod]; q = np.array([0, y, z0]) + h * .0022; C = bezier(q, q + h * .025 + [0, 0, rng.uniform(-.01, .02)], q + h * rng.uniform(.015, .05) - [0, 0, .5 * L], q + h * rng.uniform(.0, .06) - [0, 0, L], 90); t = np.linspace(0, 1, 90); w = t ** 1.5; k = rng.uniform(.8, 2.4); ph = rng.uniform(0, 6.283)
    C = C + np.stack([np.cos(k * 6.283 * t + ph) - np.cos(ph), .5 * (np.sin(k * 6.283 * t + ph) - np.sin(ph)), .3 * np.sin(2 * k * 6.283 * t)], 1) * (w * rng.uniform(.004, .016))[:, None]; C = CP.resample(C, n)
    return Organ("string_end", "string", [CP.stalk(C, .0008 * np.interp(np.linspace(0, 1, n), [0, .97, 1], [1, 1, 1.5]), "cuc_string", 0, 0, 6 if lod < 2 else 4, tile=.03)], q, np.array([0, 0, -1.0]), False, dict(diameter=.0016, length=float(L)), C)


def _string(p0, p1, seed, lod):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if lod == 0: o = CP.string(p1, p0, seed, r=.0008, slack=.002, lod=1); o.name = "string"; return o
    L = np.linalg.norm(p1 - p0); n = max(8, int(L / (.05 if lod == 1 else .3))); t = np.linspace(0, 1, n)[:, None]; C = p1 * (1 - t) + p0 * t; rng = np.random.default_rng(seed); C[:, :2] += np.stack([curve_noise(n, 5, rng), curve_noise(n, 5, rng)], 1) * .0015 * np.sin(np.pi * t)
    return Organ("string", "string", [CP.stalk(C, .00085, "cuc_string", 0, 0, 6 if lod == 1 else 4, tile=.03, cap=False)], p1, np.array([0, 0, -1.0]), False, dict(diameter=.0016, length=float(L)), C)


# ------------------------------------------------------------------------------------------------ stored stems beside the gutter
LANES = np.array([[-.156, -.137], [-.199, -.134], [-.178, -.120], [-.219, -.121]])          # (y, z) places in the wire bows, plant frame


def stored_stems(cubes, seed=0, lod=1, x_end=None, incoming=False, ends=None, paths=None):
    """Stems that come out of the cubes [(x, y offset)] of a 4 m bed side, bend over the gutter edge and run along +X in the wire bows until
    they climb at x + STORE. x_end: cut the bundle there (row end). incoming: also the stems that arrive from before x = 0. ends {cube index: (point, radius)}:
    where the climbing stem of the plant really starts (default: JOIN of an untwisted plant). paths: list that receives the centre lines. Meshes, frame: x along
    the bed, z = 0 at the cube top, aisle at -Y."""
    rng = np.random.default_rng(4000 + seed); ms = []; jobs = [(k, x, y, True) for k, (x, y) in enumerate(cubes)] + ([(k, x - 4.0, 0.0, False) for k, (x, _) in enumerate(cubes) if x + STORE - 4.0 + JOIN[0] > .05] if incoming else [])
    for k, x, y, stump in jobs:
        q = np.random.default_rng([seed, k, int(stump)]); ln = LANES[k % 4]; a = x + STUMP[0]; J, rj = ends[k] if ends and stump and k in ends else (np.array([x + STORE, 0, 0]) + JOIN, None); b = J[0]; j0, j1 = np.array([a, STUMP[1], STUMP[2]]), np.array([b + .012, J[1], J[2]]); n = 90; t = np.linspace(0, 1, n); X = a + (b + .012 - a) * t
        e = np.interp(X, [a, a + .35, b - .40, b], [0, 1, 1, 0]); e = e * e * (3 - 2 * e); yy = STUMP[1] * (t < .5) + J[1] * (t >= .5); zz = STUMP[2] * (t < .5) + J[2] * (t >= .5); sag = .024 * np.abs(np.sin(np.pi * (X - .5))) ** 1.5                                  # bows stand at x = 0.5, 1.5, ... of the bed
        Y = yy * (1 - e) + (ln[0] + .013 * curve_noise(n, 7, q)) * e; Z = zz * (1 - e) + (ln[1] + .004 * curve_noise(n, 5, q)) * e - sag * (.6 + .4 * e) * q.uniform(.5, 1.1); Y = np.where(X < b - .40, np.clip(Y, -.243, -.138), np.clip(Y, min(-.243, J[1]), max(-.138, J[1]))); C = np.stack([X, Y, Z], 1); C[0], C[-1] = j0, j1
        if stump:                                                                          # out of the cube, over the gutter edge
            h = q.uniform(.014, .085); u = q.uniform(.045, .13); v = -q.uniform(.055, .095); top = np.array([x + u, y + v, h * q.uniform(.75, 1.0) if u > .06 else h]); d = unit(np.array([q.uniform(.5, 1.2), -q.uniform(.4, 1.1), -q.uniform(.0, .5)])); l = np.linalg.norm(j0 - top); bend = q.normal(0, .02, 3) * [1, 1, .4]
            S = np.concatenate([bezier([x, y, -.026], [x + q.normal(0, .006), y + q.normal(0, .006), .012 + h * .8], top - d * .045 + [0, 0, .010], top, 26)[:-1], bezier(top, top + d * l * .36 + bend, j0 - np.array([1.0, 0, -.10]) * l * q.uniform(.25, .5), j0, 40)[:-1]]); C = np.concatenate([S, C])
        if x_end is not None: C = C[C[:, 0] <= x_end]
        if incoming and not stump: C = C[C[:, 0] >= -.02]
        if len(C) < 8: continue
        C = CP.resample(C, int(CP.arc(C)[-1] / .006) + 4); Lc = CP.arc(C)[-1]; nd = np.arange(.055 + q.uniform(0, .04), Lc - .02, q.uniform(.080, .098)); nd = nd + q.normal(0, .006, len(nd)); r0 = q.uniform(.0050, .0062); r0 = rj / .95 if rj else r0
        rad = lambda s, r0=r0, stump=stump: r0 * np.interp(np.asarray(s), [0, .03, .15, 1], [1.28, 1.15, 1.0, .95] if stump else [1.0, 1.0, .98, .95]); ag = q.uniform(.90, 1.0); st = CP.stem(C, rad, nd, int(q.integers(1 << 30)), lod, (ag, .90), zigzag=9.0, scars_below=99.0, hair_density=0, stub_prob=.5 if lod < 2 else .25); ms += st.meshes
        if paths is not None: paths.append((C, r0))
    return ms


def stem_turn(seed=0, lod=1):
    """The stored stems go round the row end to the other side. Frame: x = 0 at the row end, y = 0 at the row centre, z = 0 at the cube top."""
    ms = []
    for k, (y, z) in enumerate(LANES):
        q = np.random.default_rng([4400, seed, k]); R = .25 - y; a = np.linspace(-np.pi / 2, np.pi / 2, 60); ex = .16 + .03 * k; C = np.stack([ex * np.cos(a), R * np.sin(a) * 1.0, z - .02 * np.cos(a) + .005 * curve_noise(60, 6, q)], 1); C = np.concatenate([[C[0] - [.03, 0, 0]], C, [C[-1] - [.03, 0, 0]]]); C = CP.resample(C, 160); L = CP.arc(C)[-1]
        ms += CP.stem(C, float(q.uniform(.005, .006)), np.arange(.05, L - .03, .09) + q.normal(0, .006, len(np.arange(.05, L - .03, .09))), int(q.integers(1 << 30)), lod, (.95, .9), zigzag=8.0, scars_below=99.0, hair_density=0, stub_prob=.4).meshes
    return ms


# ------------------------------------------------------------------------------------------------ materials, labels, USD
LEAF_LOOK = dict(mature=dict(tr=(.36, .40, .42), r=(.57, .68), sp=.95), young=dict(tr=(.46, .50, .50), r=(.52, .62), sp=.90), old=dict(tr=(.27, .33, .32), r=(.55, .70), sp=.65), dead=dict(tr=(.18, .185, .20), r=(.74, .82), sp=.22, top=(.98, 1.0, .84)))


def look(stage, root, key, tex=TEX, sss=False):
    """Material for a mesh key. Adds to cucumber_parts.look_cucumber: "leaf:<key>[@f][#tint]" (@f = full normal map for LOD1/2), petiole ages, red clip."""
    from . import usd_materials as UM
    path = f"{root}/Looks/" + key.replace(":", "_").replace(".", "_").replace("@", "_").replace("#", "_t"); p = stage.GetPrimAtPath(path)
    if p: return UM.UsdShade.Material(p)
    t = lambda k, s: os.path.join(tex, f"{k}_{s}." + ("png" if s.startswith("normal") else "jpg"))
    if key.startswith("leaf:") and not key.startswith("leaf:cuc_"):
        k, _, tn = key[5:].partition("#"); full = k.endswith("@f"); k = k.split("@")[0]; age = k.split("_")[0]; g = LEAF_LOOK[age]; c = TINTS[int(tn or 0)]
        return UM.leaf_material(stage, path, t(k, "top"), t(k, "bottom"), t(k, "normalf" if full else "normal"), t(k, "rough"), t(k, "trans"), transmission_tint=tuple(a * b for a, b in zip(g["tr"], c)), top_tint=tuple(a * b for a, b in zip(c, g.get("top", (1, 1, 1)))), bottom_tint=tuple(.5 + .5 * b for b in c), roughness_top=g["r"][0], roughness_bottom=g["r"][1], specular_top=g["sp"], specular_bottom=.35, ior=1.50)
    if key in ("cuc_petiole_old", "cuc_petiole_dead"): k = "stem_" + key; return UM.pbr(stage, path, t(k, "albedo"), t(k, "rough"), normal=t(k, "normal"), specular=.35)
    if key == "cuc_clip_red": return UM.pbr(stage, path, (.42, .022, .016), .42, specular=.5)
    return CP.look_cucumber(stage, root, key, tex, sss)


def label(o, key):
    if o.cls in ("ripe_fruit", "unripe_fruit") and key in ("cuc_peduncle", "hair"): return "peduncle"
    if o.cls == "leaf" and key.startswith("cuc_petiole"): return "petiole"
    return o.cls


def prim_name(key):
    return key.replace(":", "_").replace(".", "_").replace("@", "_").replace("#", "_t")


def new_layer(path, root):
    from pxr import Usd, UsdGeom
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); st = Usd.Stage.Open(path) if os.path.exists(path) else Usd.Stage.CreateNew(path); st.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    r = UsdGeom.Xform.Define(st, root); st.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(st, root + "/Looks"); return st


def _plain(a):
    """numpy scalars and arrays to plain python, positions rounded to 0.01 mm."""
    if isinstance(a, dict): return {k: _plain(v) for k, v in a.items()}
    if isinstance(a, (list, tuple, np.ndarray)): return [_plain(v) for v in a]
    if isinstance(a, (float, np.floating)): return round(float(a), 5)
    return a.item() if isinstance(a, np.generic) else a


def write_plant(path, organs, tex=TEX, root="/plant", sss=False, meta=None):
    """One Xform per organ at its attachment point (translate only), class labels, and <path>.json with the work points (plant frame)."""
    from pxr import Gf, UsdGeom
    from . import usd_plant as UP
    st = new_layer(path, root); rec = []; used = {}
    for o in organs:
        used[o.name] = used.get(o.name, 0) + 1; name = o.name if used[o.name] == 1 else f"{o.name}_{used[o.name]}"; x = UsdGeom.Xform.Define(st, f"{root}/{name}"); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, o.base))); by = {}
        for m in o.meshes: by.setdefault(m.mat, []).append(m)
        for key, l in by.items():
            m = merge(l, key); m.v = m.v - o.base; UP.add_mesh(st, f"{root}/{name}/{prim_name(key)}", m, look(st, root, key, tex, sss), label(o, key))
        x.GetPrim().SetCustomDataByKey("organ", o.cls); rec.append(dict(name=name, cls=o.cls, prim=name, removable=bool(o.removable), base=list(map(float, o.base)), axis=list(map(float, o.axis)), path=None if o.path is None else np.round(o.path, 5).tolist(), **o.work))
    st.GetRootLayer().Save(); json.dump(_plain(dict(frame="plant: origin = top centre of the growing cube, x along the row, aisle -y, metres", **(meta or {}), organs=rec)), open(os.path.splitext(path)[0] + ".json", "w")); return rec


def write_merged(path, items, tex=TEX, root="/part", skip=("hair",)):
    """items = [(mesh, label)]: one mesh per material and label. Returns (meshes, triangles)."""
    from . import usd_plant as UP
    st = new_layer(path, root); by = {}; n = 0
    for m, lab in items:
        if m.mat not in skip: by.setdefault((m.mat, lab), []).append(m)
    for i, ((key, lab), l) in enumerate(by.items()):
        m = merge(l, key); n += len(m.f); UP.add_mesh(st, f"{root}/m{i:03d}_{lab}", m, look(st, root, key, tex), lab)
    st.GetRootLayer().Save(); return len(by), n


def tris(organs):
    return sum(len(m.tris()) for o in organs for m in o.meshes)


if __name__ == "__main__":
    from sfgen import cucumber_plant as M
    if sys.argv[1:] == ["yellowing"]: M.build_yellowing()
