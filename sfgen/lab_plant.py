"""Artificial strawberries of the lab mock-up, put where the photos show them (lab_spec.SPRAYS, LEAVES, EXTRA_STALKS).

  python -m sfgen.lab_plant [b|a|all] [--bank]      textures (--bank or first run) -> out/lab/textures_plant, plants -> out/lab/plants, plants_<b|a>.usda; prints the checks
What the parts look like (outlines, colour borders, sepals, big leaves) is in lab_looks.py. Every spray and every leaf is one USD + JSON pair as written by usd_plant.write_plant, in a plant frame that has the axes of the lab frame and its origin where the wire
goes into the foam. sfgym.organ_physics.build_plant turns it into an articulation: truss_0 (class peduncle) with its fruits, flowers and buds, or leaf_0.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import permutations

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.interpolate import splev, splprep

from . import lab_looks as LK, lab_parts as LP, lab_spec as S, usd_materials as UM, usd_plant as UP
from .meshkit import Mesh, bezier, curve_noise, frame_from_z, merge, rot, tube, unit
from .strawberry_leaf import smooth
from .strawberry_plant import Organ, resample

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "out/lab"); TEX = os.path.join(OUT, "textures_plant"); TOP = S.G["foam_top"]; K = S.RACK_W / .780                                             # wire diameters were read with RACK_W = 0.780 m and follow it
SOURCE = "artificial plant: mass ASSUMED (hollow plastic or foam, 4 to 8 g per fruit, not weighed); positions and sizes from photo %s with RACK_W = %.3f m; wire diameters as modelled"
DENS = dict(ripe=(6.6, 8.0), turning=(4.8, 6.0), unripe=(4.0, 5.2))                      # g, ASSUMED

# What the pictures show and lab_spec does not hold: wires that can be followed (foot first, pixels + depth), feet that are hidden behind a blade, shades of single leaflets
# (l light, d dark, in the order of the leaflets) and the leaves above the edge of the picture that the free wires must carry (ASSUMED, not in the photo).
WIRE = {"b": dict(
    l01=[(209, 98, .055), (190, 83, .040), (166, 67, .018), (138, 58, -.002), (110, 59, -.014), (80, 64, -.022), (50, 54, -.027), (20, 42, -.030)], l02=[(182, 98, .055), (176, 74, .045), (170, 50, .034), (160, 14, .020), (149, -8, .006)],
    l03=[(420, 92, .060), (424, 40, .058), (428, -8, .030), (428, -14, .004), (426, 8, -.020), (426, 32, -.030)], l04=[(534, 91, .060), (532, 80, .056), (526, 60, .048), (524, 10, .036), (530, -14, .024)], l05=[(645, 90, .060), (643, 50, .052), (640, 0, .030), (634, -24, .000), (629, -26, -.016)],
    l06=[(818, 85, .030), (822, 40, .030), (815, -4, .012), (799, -8, -.012), (791, 22, -.036), (791, 48, -.048)], l07=[(1026, 83, .055), (1034, 58, .045), (1042, 28, .032), (1047, -8, .014), (1047, -34, .002)], l12=[(700, 90, .070), (702, 40, .062), (706, -20, .050), (702, -54, .042)]),
    "a": dict(y6=[(372, 186, .060), (364, 160, .057), (350, 132, .052), (334, 113, .048), (320, 107, .046), (311, 111, .045)], l13=[(452, 170, .030), (456, 156, .010), (466, 160, -.015), (473, 168, -.035), (477, 184, -.050)], l01=[(112, 216, .040), (108, 200, .020), (98, 191, -.005), (75, 192, -.026), (55, 194, -.042), (41, 197, -.050)],
              l14=[(615, 148, .050), (607, 130, .047), (598, 114, .043), (588, 98, .038), (579, 80, .034), (576, 55, .032), (581, 28, .032)], l12=[(533, 159, .050), (524, 138, .044), (510, 120, .030), (492, 105, .010), (484, 101, .002)], l16=[(503, 166, .080), (500, 130, .072), (505, 95, .064), (530, 60, .050), (562, 68, .034)])}
SHADE = {"b": dict(l01="ddd", l02="ddd", l03="_dd", l04="l_l", l05="lll", l06="dd_", l07="lll", l08="_ld", l09="ld_", l10="_l_", l11="__l", l12="ld_"), "a": dict(y1="ddd", y2="dd", y3="_d")}
MORE = {"b": [dict(name="x1", wire=[(300, 96, .070), (277, 74, .066), (240, 43, .060), (195, 14, .054), (163, -24, .049), (150, -58, .045)], leaflets=[((146, -62), (86, -98), 58, .030), ((156, -62), (226, -88), 56, .040), ((150, -66), (146, -150), 66, .040)]),
              dict(name="x2", wire=[(397, 93, .060), (370, 67, .056), (315, 14, .050), (287, -25, .045), (273, -66, .040)], leaflets=[((268, -72), (204, -104), 58, .020), ((278, -72), (338, -112), 56, .030), ((272, -78), (258, -168), 66, .040)]),
              dict(name="x3", wire=[(988, 83, .050), (988, 50, .046), (990, 14, .040), (988, -40, .030), (985, -90, .020)], leaflets=[((981, -97), (922, -128), 56, -.010), ((990, -97), (1046, -136), 56, -.010), ((985, -102), (984, -190), 62, .010)]),
              dict(name="x4", wire=[(1018, 83, .060), (1003, 28, .057), (994, -20, .054), (1003, -75, .052), (1020, -116, .050)], leaflets=[((1016, -122), (944, -152), 60, .060), ((1024, -122), (1096, -148), 60, .040), ((1020, -128), (1034, -216), 70, .060)])],
        "a": [dict(name="x1", wire=[(596, 151, .055), (596, 135, .054), (591, 118, .052), (580, 101, .050), (564, 86, .049), (551, 64, .048), (546, 38, .046), (545, 12, .044)], leaflets=[((541, 8), (488, -12), 48, .030), ((550, 8), (604, -22), 48, .040), ((545, 3), (540, -64), 56, .050)]), dict(name="y4", wire=[(206, 203, .060), (190, 178, .020), (182, 162, .004)], leaflets=[]),
              dict(name="y1", base=(260, 137, .105), foot=(238, 186, .10), leaflets=[]), dict(name="y2", base=(160, 94, .110), foot=(172, 192, .11), leaflets=[]), dict(name="y3", base=(301, 86, .095), foot=(262, 180, .10), leaflets=[]),
              dict(name="y5", base=(119, 128, .095), foot=(136, 206, .10), leaflets=[]), dict(name="y6", base=(311, 113, .045), foot=(343, 186, .07), leaflets=[])]}                        # dark blades in the back of the canopy, seen in the photo, not in lab_spec
BUNDLE = dict(b=("s1", "s7"), a=("s1", "s4"))                                              # sprays whose wires run side by side for a while before they part
TINTS = {"_": (1, 1, 1), "l": (2.0, 2.0, 1.75), "d": (.42, .46, .42), "g": (1.35, 1.36, 1.18), "b": (.72, .80, .84)}
WIRE_LOOK = dict(b=dict(s1=0, s2=2, s3=1, s4=3, s5=3, s6=2, s7=1), a=dict(s1=0, s2=1, s3=1, s4=0, s5=1))      # lab_parts.WIRES of each spray, as light as the photo shows them
SHADED = {("b", "s4", n): 1 for n in ("l", "r1", "r2", "t1", "r3", "e2")} | {("b", "s5", n): 1 for n in ("g1", "r1", "t1", "b1")} | {("b", "s2", n): 1 for n in ("g1", "t1", "g2", "g3")} | {("b", "s6", n): 1 for n in ("t1", "g1", "b3")}     # branches that are darker than their spray
THICK = {("b", "s7", "r"): 1.35, ("b", "s7", "w2"): 1.45}
PATHS = {("b", "s7"): dict(r=("main", [(1121, 194, -.024), (1126, 208, -.026), (1131, 228, -.028), (1137, 250, -.030), (1141, 268, -.032), (1138, 305, -.036), (1132, 335, -.040)]), w2=("main", [(1120, 200, -.024), (1121, 211, -.028), (1126, 231, -.032), (1131, 250, -.034), (1134, 266, -.036), (1138, 284, -.037)]))}     # wires read again: two thick ones run down to the flower
DEPTH = {("b", "s2"): dict(g2=(-.034, -.042), t1=(-.034, -.004), g3=(-.034, -.028), r2=(-.036, -.058), b2=(-.058, -.066), b3=(-.058, -.060)), ("b", "s4"): dict(t1=(-.038, -.047)), ("b", "s6"): dict(b3=(-.050, -.064)), ("b", "s7"): dict(g2=(-.040, -.062)), ("a", "s2"): dict(b1=(-.040, -.058))}   # depth (m) at both ends of a branch
#   where the picture shows that a wire runs in front of or behind a fruit and the depths of lab_spec would send it through


def spec(photo):
    """lab_spec.SPRAYS with DEPTH."""
    out = []
    for sp in S.SPRAYS[photo]:
        D = DEPTH.get((photo, sp["name"]), {}); B = {**sp["branches"], **PATHS.get((photo, sp["name"]), {})}; tri = [{**t, "name": sp["name"], "leaflets": t["leaflets"] + FOLDED.get((photo, sp["name"]), [])} for t in sp.get("tri", [])]; B = {n: (p, [(a[0], a[1], D[n][0] + (D[n][1] - D[n][0]) * i / (len(q) - 1)) for i, a in enumerate(q)] if n in D else q) for n, (p, q) in B.items()}; out.append({**sp, "branches": B, "tri": tri})
    return out


WET = {}                                                                                 # checks collected while building


# ---- looks and labels --------------------------------------------------------------------------------
SOLID = dict(pistil_lab=((.52, .54, .13), .6), filament_lab=((.80, .78, .42), .5), anther_lab=((.88, .66, .13), .55), core_lab=((.30, .31, .28), .35))


def look(stage, root, key, tex, sss=False):
    name = key.replace(":", "_").replace("@", "_"); path = f"{root}/Looks/{name}"; t = lambda k, s: os.path.join(tex, f"{k}_{s}." + ("png" if s == "normal" else "jpg"))
    if stage.GetPrimAtPath(path):
        return UM.UsdShade.Material(stage.GetPrimAtPath(path))
    if key.startswith("leaf:fabric"):
        k, _, c = key[5:].partition("@"); c = np.array(TINTS[c or "_"]); return UM.leaf_material(stage, path, t(k, "top"), t(k, "bottom"), t(k, "normal"), t(k, "rough"), t(k, "trans"), transmission_tint=(.045, .070, .040), roughness_top=.78, roughness_bottom=.85, specular_top=.22, specular_bottom=.15, top_tint=c, bottom_tint=.5 + .5 * c)
    if key.startswith("leaf:petal"):
        return UM.leaf_material(stage, path, t("petal_lab", "top"), t("petal_lab", "bottom"), t("petal_lab", "normal"), t("petal_lab", "rough"), t("petal_lab", "trans"), transmission_tint=(.22, .22, .21), roughness_top=.7, roughness_bottom=.7, specular_top=.2, specular_bottom=.2, top_tint=(.93, .93, .93), bottom_tint=(.90, .90, .90))
    if key.startswith("leaf:sepal"):
        c = float(key.partition("@")[2] or 100) / 100; return UM.pbr(stage, path, t("sepal_lab", "albedo"), t("sepal_lab", "rough"), normal=t("sepal_lab", "normal"), specular=.25, **({} if c == 1 else dict(albedo_tint=(c, c, c))))
    if key.startswith("tex:fruit"):
        k = key[4:]; ripe = "unripe" not in k; full = "fruit_ripe" in k; return UM.fruit_material(stage, path, t(k, "albedo"), t(k, "normal"), t(k, "rough"), skin_roughness=.50 if full else .40, coat_roughness=.15 if full else .10, coat_weight=.55 if full else .50 if ripe else .60, normal_strength=1.1 if full else 1.25, bleed_color=(.07, .008, .006) if ripe else (.03, .05, .004), diffuse_normal_factor=.5 if full else .8 if ripe else 1.0)
    if key[:-1].endswith("_wire"):
        k = "wire" + key[-1]; return UM.fruit_material(stage, path, t(k, "albedo"), t(k, "normal"), t(k, "rough"), skin_roughness=.55, coat_roughness=.27, coat_weight=.95, ior=1.5, diffuse_normal_factor=.8)
    if key.startswith("budskin"):
        c = float(key[7:-4]) / 100; return UM.pbr(stage, path, (.30 * c, .34 * c, .15 * c), .5)
    c, r = SOLID[key]; return UM.pbr(stage, path, c, r)

def label(o, key):
    if key.startswith("leaf:sepal"):
        return "calyx" if "fruit" in o.cls else o.cls
    if key.startswith("leaf:fabric"):
        return "leaf"
    return "petiole" if o.cls in ("leaf", "petiole") else o.cls


def foot_of(photo, q):
    """Where the wire enters the foam: the first two picture points prolonged down to the top of the foam, at most 25 mm sideways."""
    a, b = S.point(photo, q[0]), S.point(photo, q[1]); d = (a - b) / max(b[2] - a[2], 1e-3) * max(a[2] - TOP, 0); d *= min(1, .025 / max(np.hypot(*d[:2]), 1e-6)); f = np.array([a[0] + d[0], max(a[1] + d[1], .012), TOP]); return f


# ---- wires ------------------------------------------------------------------------------------------
def line_distance(p, L):
    """Distance of points p to the polyline L in the picture."""
    a, d = L[:-1], np.diff(L, axis=0); t = np.clip(((p[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1); return np.linalg.norm(p[:, None] - a - t[..., None] * d, axis=-1).min(1)


def spline(photo, q, first=None, d0=None, d1=None, step=.0012, slack=.0006, tag="", lead=None):
    """Smooth centre line through picture points. first: start point (m) instead of the first picture point, lead: point before it, d0 / d1: direction at the start / end."""
    P = np.array([S.point(photo, a) for a in q]); P[0] = P[0] if first is None else first; P = P if lead is None else np.r_[lead[None], P]; X = [P[0]] + ([P[0] + unit(d0) * .003] if d0 is not None else []) + list(P[1:-1]) + ([P[-1] - unit(d1) * .004] if d1 is not None else []) + [P[-1]]; X = np.array(X); w = np.full(len(X), 1.0); w[[0, -1]] = 60
    if d0 is not None:
        w[1] = 4
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1) ** .6)]; tck, _ = splprep(X.T, u=u, w=w, k=min(3, len(X) - 1), s=len(X) * slack ** 2); g = np.stack(splev(np.linspace(0, u[-1], 400), tck), 1); C = resample(g, max(6, int(np.linalg.norm(np.diff(g, axis=0), axis=1).sum() / step)))
    WET.setdefault(photo, []).append((tag, float(line_distance(np.array(q)[1:, :2], S.project(photo, C)[0]).max()))); return C


def coat(P, r, key, rng, knot=False, bundle=0.0, joint=None, taper=1.0, foot=False, seed_kink=.00018):
    """Coated wire along P. knot: tape wound round the end where the branches start, bundle: length (m) before it where the wires already run side by side,
    joint: distance (m) of the sleeve joint from the end: below it the thinner wire of the fruit itself."""
    n = len(P); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L = s[-1]; e = L - s; rad = np.full(n, r) * np.interp(s, [0, L], [1, taper]) * (1 + .015 * curve_noise(n, max(3, L / .020), rng)); lobes = np.zeros(n); P = P + np.stack([curve_noise(n, max(3, L / .010), rng) for _ in range(3)], 1) * seed_kink * np.clip(np.minimum(s, e) / .006, 0, 1)[:, None]
    if bundle:
        k = smooth(bundle + .003, bundle - .003, e); rad = rad * (1 + .24 * k); lobes = .17 * k; rad = rad * (1 + .16 * np.exp(-((e - bundle) / .0022) ** 2))
    if knot:
        rad = rad * (1 + (.34 if not bundle else .10) * np.exp(-((e - .0030) / .0028) ** 4))
    if joint and joint < .8 * L:
        rad = rad * np.where(e < joint, .82, 1.0) * (1 + .13 * smooth(joint + .011, joint + .007, e) * (e >= joint)); P = P + np.array([rng.normal(0, .0004), 0, 0]) * np.clip(1 - np.abs(e - joint) / .008, 0, 1)[:, None]
    if knot:
        rad = rad * np.interp(e, [0, .0015, .005], [.66, .84, 1])
    ph = rng.uniform(0, 6.28); f = lambda th, x: 1 + .030 * np.cos(2 * th - x / .0032 + ph) + np.interp(x, s, lobes) * np.cos(3 * th + x / .012 + ph)
    if foot:                                                                             # a few millimetres inside the foam
        d = unit(P[0] - P[2]); P = np.r_[[P[0] + d * .005], P]; rad = np.r_[rad[0], rad]
    return tube(P, rad, 14, key, f, uv_scale=(1.0, 1 / LP.TILE))


def cut_end(P, r):
    """Bare cut end: the steel core looks out."""
    d = unit(P[-1] - P[-3]); return tube(np.stack([P[-1] - d * .001, P[-1] + d * .0004, P[-1] + d * .0011]), r * .42, 8, "core_lab")


# ---- sprays -------------------------------------------------------------------------------------------
class Placed:
    """Fruit of the bank with its place in the lab frame. Its +Y side (the side that photo b shows) looks to the camera."""

    def __init__(self, photo, spec, fr, dy, seed):
        n, kind, a, b, wd, br = spec["f"]; y = spec["y"] + dy; self.name, self.kind, self.fr, self.br, self.y = n, kind, fr, br, y; self.rng = rng = np.random.default_rng(seed); self.own = photo == "b"; self.look = LP.look_key((spec["spray"], n)) if not self.own and (spec["spray"], n) in LK.LOOKS_A else None
        if self.own:
            (a, b), wd = fr.D["ax"], fr.W / fr.mm
        self.A, self.B = S.point(photo, (*a, y)), S.point(photo, (*b, y)); ax = unit(self.B - self.A); eye = S.camera(photo)[1]; self.axis = ax if self.own else rot(unit(np.cross(ax, eye - self.A)), rng.normal(.03, .06)) @ ax; self.L = float(np.linalg.norm(self.B - self.A)); self.W = float(S.size_at(photo, wd, .5 * (self.A + self.B))); self.sx, self.sz = self.W / fr.W, self.L / fr.L
        z = -self.axis; e = eye - .5 * (self.A + self.B); Y = unit(e - z * e.dot(z)); self.R = np.stack([np.cross(Y, z), Y, z], 1) @ rot([0, 0, 1], 0.0 if self.own else rng.uniform(-.6, .6)); a, b = S.project(photo, np.stack([self.A, self.B]))[0]; w = unit(np.array([-(b - a)[1], (b - a)[0]]))
        for _ in range(3):                                                                # width as it is drawn: a wide lens stretches bodies near the edge of the picture
            f = wd / np.ptp(S.project(photo, self.shell())[0] @ w); self.sx *= f; self.W *= f

    def world(self, m):
        return m.transform(R=self.R, t=self.A)

    def body(self):
        m = self.fr.body(); m.v = m.v * [self.sx, self.sx, self.sz]; m.mat = "tex:" + self.look if self.look else m.mat; return self.world(m)

    def inside(self, X):
        """How deep (m) the points lie in the body, seen from its axis (negative: outside)."""
        q = (X - self.A) @ self.R; z = -q[:, 2]; r = self.fr.radius(z / self.sz, np.arctan2(q[:, 1], q[:, 0])) * self.sx; return np.where((z > 0) & (z < self.L), r - np.hypot(q[:, 0], q[:, 1]), -1.0)

    def shell(self):
        u, v = np.meshgrid(np.linspace(0, 1, 28, endpoint=False), np.linspace(.04, .985, 20)); return self.A + (self.fr.base(u, v).reshape(-1, 3) * [self.sx, self.sx, self.sz]) @ self.R.T


def ball_size(photo, px, X):
    """Radius (m) of a ball at X that is drawn px wide on average (half width)."""
    r = float(S.size_at(photo, px, X)); g = np.arange(200) + .5; q = np.arccos(1 - g / 100); a = g * 2.39996; uv = S.project(photo, X + r * np.stack([np.sin(q) * np.cos(a), np.sin(q) * np.sin(a), np.cos(q)], 1))[0]; return r * px / (.25 * (np.ptp(uv[:, 0]) + np.ptp(uv[:, 1])))


def pull_apart(photo, items, bank, seed):
    """Fruits of all sprays: shape and depth shift of each. Bodies that would share space are moved along the line of sight, which does not change the picture much."""
    dy = np.zeros(len(items)); used = [(it["spray"], it["f"][0]) if photo == "b" else LK.LIKE[it["spray"]][it["f"][0]] for it in items]
    place = lambda: [Placed(photo, it, bank["fruit"][u], d, [seed, 2, k]) for k, (it, u, d) in enumerate(zip(items, used, dy))]; F = place()
    for _ in range(40):
        moved = False
        for i in range(len(F)):
            for j in range(i + 1, len(F)):
                if np.linalg.norm(F[i].A - F[j].A) < .08 and max(F[i].inside(F[j].shell()).max(), F[j].inside(F[i].shell()).max()) > -.0004:
                    s = -1 if F[i].y < F[j].y else 1; dy[i] += s * .0008; dy[j] -= s * .0008; moved = True
        if not moved:
            break
        F = place()
    WET[photo + "_shift"] = {f"{it['spray']} {it['f'][0]}": round(1e3 * d, 1) for it, d in zip(items, dy) if d}; return F, dy


def spray(photo, sp, fruits, dys, bank, seed, others=()):
    """Organs (lab frame) and foot of one spray. others: all fruits of the layout, the sepals keep clear of them."""
    rng = np.random.default_rng(seed); B = sp["branches"]; kids = {n: [m for m, (p, _) in B.items() if p == n] for n in B}; tail = {f.br: f for f in fruits}; tail.update({br: ("flower", u, v, r) for u, v, r, br in sp["flowers"]}); tail.update({br: ("bud", u, v, r) for u, v, r, br in sp["buds"]}); tris = {t["branch"]: t for t in sp.get("tri", [])}
    shade = WIRE_LOOK[photo][sp["name"]]; P, meshes, out = {}, {}, []; r_main = K * rng.uniform(.00138, .00152); foot = None
    for n, (par, q) in B.items():
        q = list(q); t = tail.get(n); d1 = None
        if isinstance(t, Placed):                                                        # the depth shift of the fruit runs out along the branch; the wire enters the calyx along the fruit
            d = dys[(sp["name"], t.name)]; m = len(q) - 1; q = [(a[0], a[1], a[2] + d * (i / m) ** 1.3) for i, a in enumerate(q)]; e = S.point(photo, q[-2]) - S.point(photo, q[-1]); d1 = unit(unit(t.axis) - .6 * unit(e)); q[-1] = (*S.project(photo, t.A)[0][0], t.y)
        if n == "main":
            foot = foot_of(photo, q); first, d0 = None, None
        else:
            C = P[par]; first = C[-1] if np.linalg.norm(S.project(photo, C[-1])[0][0] - np.array(q[0][:2])) < 6 else C[np.argmin(np.linalg.norm(S.project(photo, C)[0] - np.array(q[0][:2]), axis=1))]; i = int(np.argmin(np.linalg.norm(C - first, axis=1))); a = unit(C[min(i + 1, len(C) - 1)] - C[max(i - 3, 0)]); b = unit(S.point(photo, q[1]) - first); d0 = unit(a * .45 + b)
        P[n] = spline(photo, q, first, d0, d1, tag=f"{sp['name']}.{n}", lead=foot if n == "main" else None)
    F = lambda n: any(np.linalg.norm(P[k][0] - P[n][-1]) < .003 for k in kids[n])
    for n, (par, q) in B.items():                                                         # stay in front of the foam and of the beam
        C = P[n]; lim = -(.0016 if n != "main" else .0021); low = C[:, 2] < TOP - .002; C[low, 1] = np.minimum(C[low, 1], lim) if n != "main" else np.where(np.arange(len(C))[low] > 8, np.minimum(C[low, 1], lim), C[low, 1])
    for n, (par, q) in B.items():
        t = tail.get(n); bare = t is None and not kids[n] and n not in tris; r = r_main if n == "main" else K * rng.uniform(.00092, .00104) * (.94 if t is not None and not isinstance(t, Placed) else 1) * THICK.get((photo, sp["name"], n), 1); L = np.linalg.norm(np.diff(P[n], axis=0), axis=1).sum(); sh = SHADED.get((photo, sp["name"], n), shade)
        key = ("free" if bare or (n in tris and n != "main") else "peduncle") + f"_wire{sh}"; bundle = min(.030, .35 * L) if n == "main" and sp["name"] in BUNDLE[photo] else 0
        m = [coat(P[n], r, key, np.random.default_rng([*seed, len(meshes)]), knot=F(n), bundle=bundle, joint=rng.uniform(.012, .028) if isinstance(t, Placed) else None, foot=n == "main")]; meshes[n] = m + ([cut_end(P[n], r)] if bare else [])
    stalk = [m for n in B for m in meshes[n]]; src = SOURCE % (photo, S.RACK_W); main = P["main"]
    if sp["fruits"] or sp["flowers"] or sp["buds"]:
        for t in tris.values():
            stalk += leaflets(photo, t, bank, [*seed, 9], P[t["branch"]][-1], truss=True)[0]
        out.append(Organ("truss_0", "peduncle", stalk, main[0], unit(main[3] - main[0]), False, dict(diameter=2 * r_main, length=float(np.linalg.norm(np.diff(main, axis=0), axis=1).sum()), material="plastic-coated wire", source=src), resample(main, 44)))
    else:                                                                                # s3: a wire that only carries a leaf
        for m in stalk:
            m.mat = m.mat.replace("peduncle", "petiole")
        ms, _ = leaflets(photo, {**sp["tri"][0], "name": sp["name"]}, bank, [*seed, 9], main[-1]); out.append(leaf_organ(stalk + ms, main, 2 * r_main, src)); return out, foot
    for f in fruits:
        body = f.body(); near = [o for o in others if o is not f and np.linalg.norm(o.A - f.A) < .09]; free = lambda m: max([float(o.inside(m.v @ f.R.T + f.A).max()) for o in near], default=0.0); cal, cut = LP.calyx(f.fr, f.sx, f.sz, f.rng, f.fr.D["cal"] if photo == "b" else LP.random_sepals(f.rng), free); cal = [f.world(m) for m in cal]; WET.setdefault(photo + "_sepals", []).append((round(1e3 * max(cut, 0), 2), f"{sp['name']}.{f.name}")); C = resample(P[f.br], 20); mass = float(np.interp(f.W * f.W * f.L / dict(ripe=.028 ** 2 * .039, turning=.0265 ** 2 * .027, unripe=.0245 ** 2 * .026)[f.kind], [.7, 1.4], DENS[f.kind])) * 1e-3; cls = f.kind + "_fruit"
        i = int(np.searchsorted(-np.linalg.norm(np.cumsum(np.diff(C[::-1], axis=0), axis=0), axis=1)[::-1], -.010)); out.append(Organ(f"{cls}_{f.name}", cls, [body] + cal, f.A, f.axis, True, dict(detach=f.A.tolist(), cut=C[max(1, min(i, 17))].tolist(), grasp=(f.A + f.axis * f.L * .48).tolist(), center=(f.A + f.axis * f.L * .48).tolist(), diameter=2 * K * .00098, length=f.L, width=f.W, mass=mass, stage=dict(ripe="ripe", turning="turning", unripe="green")[f.kind], ripeness=dict(ripe=1.0, turning=.66, unripe=.15)[f.kind], artificial=True, source=src), C))
    for i, (br, t) in enumerate((k, v) for k, v in tail.items() if isinstance(v, tuple)):
        what, u, v, r = t; C = P[br]; end = C[-1]; R = ball_size(photo, r, end); eye = unit(S.camera(photo)[1] - end)
        if what == "flower":                                                              # open side to the viewer, middle of the flower where the picture has it
            q = S.point(photo, (u, v, B[br][1][-1][2] - .006)); r2 = np.random.default_rng([*seed, 30, i]); right = unit(np.cross([0, 0, 1.0], eye)); dr, du, a0, cup = LK.FLOWER.get((sp["name"] if photo == "b" else "a:" + sp["name"], br), (*r2.normal([0, .12], [.15, .08]), r2.uniform(0, 72), r2.uniform(.45, .75))); T = unit(eye + dr * right + du * np.cross(eye, right)); X = unit(right - T * right.dot(T)); fr = np.stack([X, np.cross(T, X), T], 1); ms = LP.flower([*seed, 31, i], R * .98, np.radians(a0), cup); back = q - T * .004; link = bezier(end - unit(C[-1] - C[-4]) * .001, end + unit(C[-1] - C[-4]) * .004, back - T * .006, back, 14) if np.linalg.norm(back - end) > .002 else None
            [m.transform(R=fr, t=back) for m in ms]
            if link is not None:
                C = np.r_[C[:-1], link[1:]]; j = [k for k, m in enumerate(stalk) if m is meshes[br][0]][0]; stalk[j] = coat(resample(C, len(C)), K * .00092, stalk[j].mat, np.random.default_rng([*seed, 40, i]))
            end, axis, mass = back, T, .0008
        else:
            r2 = np.random.default_rng([*seed, 30, i]); e, loose, tone, ball, to = LK.BUD.get((sp["name"], br) if photo == "b" else None, (r2.uniform(.95, 1.3), r2.uniform(.15, .5), r2.uniform(.6, 1.1), r2.uniform(.5, 1), None)); axis = unit(unit(C[-1] - C[-5]) + r2.normal(0, .10, 3))
            if to:
                right = unit(np.cross([0, 0, 1.0], eye)); axis = unit(eye + to[0] * right + to[1] * np.cross(eye, right))
            R = R * .97 / (.5 + .5 * e); fr = frame_from_z(axis); ms = [m.transform(R=fr, t=end) for m in LP.bud([*seed, 32, i], R, e, loose, tone, ball)]; mass = .0006
        out.append(Organ(f"{what}_{br}", what, ms, end, axis, True, dict(detach=end.tolist(), cut=resample(C, 18)[-6].tolist(), diameter=2 * K * .00092, length=2 * R, width=2 * R, mass=mass, artificial=True, source=src), resample(C, 18)))
    return out, foot


# ---- leaves -------------------------------------------------------------------------------------------
def sort_depth(photo, ms, gap=.0009, slope=.45):
    """Blades of one leaf that overlap in the picture must not cut each other: one order from back to front is chosen (the one with the shortest way) and every blade is pushed
    towards the camera until it lies in front of those behind it. The push runs along the lines of sight, so the outlines stay, and fades out with the distance from the overlap."""
    if len(ms) < 2:
        return ms
    eye = S.camera(photo)[1]; mm = float(np.mean([S.size_at(photo, 1.0, m.v.mean(0)) for m in ms])); cell = .002 / mm

    def span(m):
        """Nearest and farthest distance from the camera in every cell of the picture (cells and their neighbours)."""
        r = np.linalg.norm(m.v - eye, axis=1); k = np.floor(S.project(photo, m.v)[0] / cell).astype(int); lo, hi = {}, {}
        for (a, b), x in zip(k, r):
            for q in ((a, b), (a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                lo[q] = min(lo.get(q, 9), x); hi[q] = max(hi.get(q, 0), x)
        return lo, hi

    def need(front, back):
        both = [q for q in front[1] if q in back[0]]; return np.array(both, float).reshape(-1, 2), np.array([front[1][q] - back[0][q] for q in both]) + gap

    sp = [span(m) for m in ms]; way = lambda i, j: max(0.0, float(need(sp[i], sp[j])[1].max(initial=0))); W = {(i, j): way(i, j) for i in range(len(ms)) for j in range(len(ms)) if i != j}
    order = min(permutations(range(len(ms))), key=lambda o: sum(W[o[b], o[a]] for a in range(len(o)) for b in range(a + 1, len(o))))                 # back to front
    for n, i in enumerate(order):
        m = ms[i]; v0 = m.v; behind = [sp[j] for j in order[:n]]
        for _ in range(6):
            c, d = (np.concatenate(x) for x in zip(*[need(span(m), b) for b in behind])) if behind else (np.zeros((0, 2)), np.zeros(0))
            if not len(d) or d.max() <= gap * .4:
                break
            g = np.linalg.norm(S.project(photo, m.v)[0][:, None] - ((c + .5) * cell)[None], axis=-1); p = np.maximum((d[None] - slope * mm * np.maximum(g - 1.6 * cell, 0)).max(1), 0); e = eye - m.v; m.v = m.v + e / np.linalg.norm(e, axis=1, keepdims=True) * p[:, None]
        sp[i] = span(m); WET.setdefault(photo + "_push", []).append(round(1e3 * float(np.linalg.norm(m.v - v0, axis=1).max()), 1))
    return ms


BANK = dict(terminal=[("l06", 2), ("l03", 0), ("l05", 0), ("l02", 0)], left=[("l06", 0), ("l03", 1)], right=[("l06", 1), ("l03", 1)])                 # leaflets read from photo b that also serve other leaves
FOLDED = {("b", "s3"): [((424, 268), (423.5, 228), 10, -.038)]}                        # second half of a blade that is folded lengthwise
TIPS = {("b", "l08", 0): ((192, -26), (170, 2), 44, .03), ("b", "l08", 1): ((202, -28), (254, -2), 44, .03), ("b", "l09", 0): ((314, -28), (303, 11), 44, .00), ("b", "l09", 1): ((324, -30), (384, 4), 52, .00)}    # tips that hang less far into the picture than lab_spec has them
BASE_A = dict(l15=(303, 79, .060), l01=(41, 197, -.050))                                   # meeting points of the leaflets read again
SLEEVE = {("b", "l06"): 4}; LONG = {("b", "l06"): .021}                                                              # colour of the moulded joint: the one of the big leaf is pale


def leaflets(photo, l, bank, seed, base, dy=0.0, tries=0, shades=None, truss=False):
    """Leaflets of one leaf between their picture points, with the moulded joint in the middle. Returns meshes and the directions of the leaflets. Leaflets of lab_looks.LEAF keep the outline that was read from the
    photo, the others get a shape of the bank and the width of lab_spec."""
    rng = np.random.default_rng([*seed, tries]); eye = S.camera(photo)[1]; pj = lambda X: S.project(photo, X)[0]; out, D, F = [], [], []; yb = l["base"][2] if "base" in l else l["wire"][-1][2]; Q = l["leaflets"]; dirs = np.array([unit(np.subtract(b, a).astype(float)) for a, b, _, _ in Q]); lead = 0; taken = set(); name = l.get("name", "")
    if len(Q) == 3:                                                                       # terminal leaflet = the one between the two others, away from the stalk
        lead = int(np.argmin([dirs[(i + 1) % 3] @ dirs[(i + 2) % 3] for i in range(3)]))
    for i, (a, b, wd, yt) in enumerate(Q):
        key = (name if photo == "b" else "a:" + name, i); own = (LK.LEAF if photo == "b" else LP.A_LEAF).get(key); kind = "terminal" if i == lead or len(Q) == 1 else "right" if dirs[lead][0] * dirs[i][1] - dirs[lead][1] * dirs[i][0] > 0 else "left"
        if own:
            A, T = S.point(photo, (*own["base"], own["y"][0] + dy)), S.point(photo, (*own["tip"], own["y"][1] + dy)); lf = bank["hero"][key]; best = (0.0, *LP.place_leaflet(lf, lf.sh, A, T, eye, getattr(lf, "roll", 0.0), None, pj)); pull = .92
        else:
            A, T = S.point(photo, (*a, yb + dy)), S.point(photo, (*b, yt + dy)); pool = [k for k in BANK[kind] if k not in taken and k[0] != name] + [(kind, k) for k in bank["leaf"][kind] if (kind, k) not in taken]; k = pool[int(rng.integers(len(pool)))]; taken.add(k); lf = bank["hero"][k] if k in bank["hero"] else bank["leaf"][k[0]][k[1]]; roll, best, pull = rng.normal(0, .14), None, .65
            for _ in range(8):                                                            # the drawn shape whose outline comes closest to the picture (base, tip, width)
                fold = rng.uniform(.03, .22) if rng.random() < .70 else rng.uniform(.3, .6); sh = dict(seed=int(rng.integers(1 << 30)), fold=-fold if rng.random() < .22 else fold, cup=rng.uniform(0, 4), bend0=rng.uniform(-.4, .4), bend1=rng.uniform(.0, .7), bendn=rng.uniform(.2, .5), knee=rng.uniform(.25, .75) * (1 if rng.random() < .85 else -.4), knee_t=rng.uniform(.35, .62), twist=rng.normal(0, .20), wave=rng.uniform(.02, .05), wave_n=int(rng.integers(3, 6)), pleat=rng.uniform(.9, 1.4),
                    hills=[(rng.uniform(-.3, .3) * lf.L, rng.uniform(.2, .8) * lf.L, rng.uniform(.10, .22) * lf.L, rng.normal(0, .0010)) for _ in range(4)])
                m, off = LP.place_leaflet(lf, sh, A, T, eye, roll, wd, pj); e = np.sqrt((off ** 2).sum(1).mean()) / wd; best = (e, m, off) if best is None or e < best[0] else best
                if e < .035:
                    break
        e, m, off = best; ez = unit(eye - m.v.mean(0)); rt = unit(np.cross([0, 0, 1.0], ez)); up = np.cross(ez, rt); o = m.v.mean(0); J = np.stack([pj((o + rt * .001)[None])[0] - pj(o[None])[0], pj((o + up * .001)[None])[0] - pj(o[None])[0]], 1) / .001; q = pull * off @ np.linalg.inv(J).T; m.v = m.v + q[:, :1] * rt + q[:, 1:] * up
        if own:
            WET.setdefault(photo + "_own", {})[f"{name}.{i}"] = (round(float(np.percentile(np.linalg.norm(off, axis=1), 95)), 1), round(float(np.percentile(np.linalg.norm(off * (1 - pull), axis=1), 95)), 1))
        else:
            WET.setdefault(photo + "_outline", []).append((round(e, 3), name))
        c = "_" if own else shades[i] if shades else str(rng.choice(list(TINTS), p=[.45, .12, .15, .14, .14])); m.mat += "" if c == "_" else "@" + c; v = m.v; low = (v[:, 2] < TOP + .0008) & (v[:, 1] > -.0014)
        if low.any():                                                                     # lies on the foam or against its front
            lift = low & (v[:, 1] > TOP - v[:, 2]) & (v[:, 1] > .004); v[lift, 2] = TOP + .0008; v[low & ~lift, 1] = -.0014
        out.append(m.flip() if own and own.get("under") else m); D.append(unit(T - A)); F.append((int(np.argmin(np.linalg.norm(m.v - A, axis=1))), A))
    sort_depth(photo, out)
    for m, d, (k, A) in zip(list(out), D, F):                                              # short stalks from the joint to the blades
        A = m.v[k] + (A - m.v[k]) * .2; k2 = float(np.linalg.norm(A - base)); c1 = bezier(base, base + (A - base) * .4, A - d * .3 * k2, A + d * .004, 8); out.append(tube(c1, K * np.linspace(.00080, .00052, 8), 8, f"{'free' if truss else 'petiole'}_wire{SLEEVE.get((photo, name), 1)}", uv_scale=(1, 1 / LP.TILE)))
    return out, np.array(D)


def leaf_organ(ms, P, d, src, shift=None):
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); s = np.linspace(0, L, 40); C = resample(P, 40); n = sum(m.mat.startswith("leaf:") for m in ms)
    return Organ("leaf_0", "leaf", ms, P[0], unit(P[2] - P[0]), False, dict(detach=P[0].tolist(), grasp=C[int(np.searchsorted(s, min(.035, .4 * L)))].tolist(), diameter=d, length=L, mass=float(.0010 + .0006 * n), stage="artificial", artificial=True, source=src), C)


def leaf(photo, l, bank, seed, dy=0.0, tries=0):
    """One leaf on its own wire, dy = depth shift of the blades."""
    rng = np.random.default_rng([*seed, 77]); q = l.get("wire") or WIRE[photo].get(l["name"]); foot = foot_of(photo, q) if q else S.point(photo, l["foot"]); foot[2] = TOP; b = l["base"] if "base" in l else q[-1]; base = S.point(photo, (b[0], b[1], b[2] + dy)); sh = SHADE[photo].get(l["name"]); ms, D = leaflets(photo, l, bank, seed, base, dy, tries, sh)
    d_in = unit(D.sum(0) + np.array([0, -.3, .0])) if len(D) else unit(base - foot)
    if q:
        n = len(q) - 1; q = [(a[0], a[1], a[2] + dy * (i / n) ** 1.5) for i, a in enumerate(q)]; q[-1] = (*S.project(photo, base)[0][0], b[2] + dy); P = spline(photo, q, tag=l["name"], lead=foot)
    else:
        g = np.linalg.norm(base - foot); P = resample(bezier(foot, foot + np.array([.10 * (base - foot)[0], 0, .45 * g + .012]), base - d_in * (.35 * g + .008), base, 80), max(12, int(g / .0012)))
    r = K * rng.uniform(.00108, .00128); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); w = coat(P, r, f"petiole_wire{int(rng.random() < .35)}", rng, foot=True); out = [w]
    if len(D):                                                                            # moulded joint: a pale green sleeve over the last centimetre
        k = P[-min(len(P) - 2, int(LONG.get((photo, l["name"]), rng.uniform(.009, .013)) / max(L / len(P), 1e-5))):]; e = unit(P[-1] - P[-3]); k = np.r_[k, [P[-1] + e * .0012]]; out.append(tube(k, r * np.interp(np.linspace(0, 1, len(k)), [0, .06, .8, .92, 1], [1.16, 1.30, 1.30, 1.55, 1.1]), 12, f"petiole_wire{SLEEVE.get((photo, l['name']), 1)}", uv_scale=(1, 1 / LP.TILE)))
    else:
        out.append(cut_end(P, r))
    o = leaf_organ(out + ms, P, 2 * r, SOURCE % (photo, S.RACK_W)); o.cls = "leaf" if len(D) else "petiole"; return [o], foot


def hits(E, T, chunk=600):
    """Number of segments E (n, 2, 3) that pass through triangles T (m, 3, 3)."""
    if not len(E) or not len(T):
        return 0
    lo, hi = np.maximum(E.min((0, 1)), T.min((0, 1))), np.minimum(E.max((0, 1)), T.max((0, 1)))
    if (lo > hi).any():
        return 0
    E = E[(E.max(1) >= lo).all(1) & (E.min(1) <= hi).all(1)]; T = T[(T.max(1) >= lo).all(1) & (T.min(1) <= hi).all(1)]; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; n = 0
    for i in range(0, len(E), chunk):
        a = E[i:i + chunk, 0][:, None]; d = E[i:i + chunk, 1][:, None] - a; h = np.cross(d, e2[None]); det = (e1 * h).sum(-1); f = 1 / np.where(np.abs(det) < 1e-16, 1e-16, det); s = a - T[None, :, 0]; u = f * (s * h).sum(-1); q = np.cross(s, e1[None]); v = f * (d * q).sum(-1); t = f * (e2 * q).sum(-1); n += int(((u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).any(1).sum())
    return n


def edges(ms):
    out = []
    for m in ms:
        t = m.tris(); e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), axis=1), axis=0); out.append(m.v[e])
    return np.concatenate(out) if out else np.zeros((0, 2, 3))


def thin(m, k=6):
    """Every k-th column / row would need the grid; the coarse stand-in is made of the triangles of a decimated vertex set."""
    c = np.floor(m.v / (.0022)).astype(np.int64); _, i, inv = np.unique(c, axis=0, return_index=True, return_inverse=True); f = inv.reshape(-1)[m.tris()]; ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]); f = np.unique(np.sort(f[ok], 1), axis=0); return Mesh(m.v[i], f, None, m.mat)


def place_leaves(photo, L, bank, seed, wires):
    """All leaves, one after the other; a leaf that would cut a blade or a wire that is already there is moved a little in depth or drawn again."""
    done, blades, segs, rep = [], [], [wires], {}; moves = [0, -.003, .003, -.006, .006, -.009, .009, -.013, .013, -.017, .017, -.022, .022]
    for k, l in enumerate(L):
        best = None
        for t in range(len(moves) * 4):
            dy, draw = moves[t % len(moves)], t // len(moves); o, foot = leaf(photo, l, bank, [seed, 50 + k], dy, draw); B = [thin(m) for m in o[0].meshes if m.mat.startswith("leaf:")]; seg = o[0].path; seg = np.stack([seg[:-1], seg[1:]], 1)[:-3]; own = 0
            for i in range(len(B)):
                for j in range(i + 1, len(B)):
                    own += hits(edges([B[i]]), B[j].v[B[j].f]) + hits(edges([B[j]]), B[i].v[B[i].f])
            c = own + sum(hits(edges(B), X.v[X.f]) + hits(edges([X]), np.concatenate([b.v[b.f] for b in B])) for X in blades if B) + (hits(np.concatenate(segs), np.concatenate([b.v[b.f] for b in B])) if B else 0) + sum(hits(seg, X.v[X.f]) for X in blades)
            if best is None or c < best[0]:
                best = (c, o, foot, B, seg, dy, draw)
            if c == 0:
                break
        c, o, foot, B, seg, dy, draw = best; rep[l["name"]] = (c, round(1e3 * dy, 1), draw); blades += B; segs.append(seg); done.append((l["name"], o, foot))
    WET[photo + "_leaves"] = rep; return done


def leaves(photo):
    """lab_spec.LEAVES and MORE; for photo "a" with the blades of lab_looks.BLADES_A in place of the rougher ones."""
    L = [dict(l) for l in S.LEAVES[photo] + MORE[photo]]
    for l in L:
        l["leaflets"] = [TIPS.get((photo, l["name"], i), q) for i, q in enumerate(l["leaflets"])]
    if photo == "a":
        for l in L:
            B = [(d["base"], d["tip"], 0, d["y"][1]) for (n, _), d in LP.A_LEAF.items() if n == "a:" + l["name"]]; l["leaflets"] = B + (l["leaflets"][len(B):] if l["name"] == "l14" else [] if B else l["leaflets"])
            if l["name"] in BASE_A:
                l["base"] = BASE_A[l["name"]]
    return L


# ---- layout ----------------------------------------------------------------------------------------------
def layout(photo, bank, seed=11):
    """[(name, organs in the lab frame, foot)] of one photo."""
    [WET.pop(k) for k in list(WET) if k.startswith(photo)]; WET[photo] = []; SP = spec(photo); items = [dict(f=f, y=sp["branches"][f[5]][1][-1][2], spray=sp["name"]) for sp in SP for f in sp["fruits"]]; F, dy = pull_apart(photo, items, bank, seed); dys = {(it["spray"], it["f"][0]): d for it, d in zip(items, dy)}; out = []
    for i, sp in enumerate(SP):
        out.append((sp["name"], *spray(photo, sp, [f for f, it in zip(F, items) if it["spray"] == sp["name"]], dys, bank, [seed, 10 + i], F)))
    W = [np.stack([o.path[:-1], o.path[1:]], 1)[2:] for _, os_, _ in out for o in os_ if o.path is not None]; WET[photo + "_through"] = through(out, F, items); return out + place_leaves(photo, leaves(photo), bank, seed, np.concatenate(W))


def through(sprays, F, items):
    """Wires that run through a fruit body: (spray, organ, fruit, mm)."""
    bad = []
    for n, os_, _ in sprays:
        for o in os_:
            if o.path is None:
                continue
            for f, it in zip(F, items):
                if (n, f.name) == (it["spray"], o.name.split("_")[-1]) and "fruit" in o.cls:
                    continue
                d = f.inside(resample(np.asarray(o.path), 120)).max()
                if d > -.0008:
                    bad.append((n, o.name, f"{it['spray']}.{f.name}", round(1e3 * (d + .0009), 1)))
    return bad


def write(photo, parts):
    """Files of one layout. The plant frame is the lab frame moved to the foot."""
    P = os.path.join(OUT, "plants"); os.makedirs(P, exist_ok=True); rows = []; f = os.path.join(OUT, f"plants_{photo}.usda"); tmp = f"{f[:-5]}_new{os.getpid()}.usda"; st = Usd.Stage.CreateNew(tmp); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/plants").GetPrim())
    for name, organs, foot in parts:
        for o in organs:
            for m in {id(m): m for m in o.meshes}.values():
                m.v = m.v - foot
            o.base = o.base - foot; o.path = None if o.path is None else np.asarray(o.path) - foot
            for k in ("detach", "cut", "grasp", "center"):
                if k in o.work:
                    o.work[k] = (np.array(o.work[k]) - foot).tolist()
        stem = f"{photo}_{name}"; new = os.path.join(P, f"new_{os.getpid()}_{stem}"); UP.write_plant(new + ".usdc", organs, TEX, look=look, label_of=label)
        for e in (".usdc", ".json"):                                                      # by rename: a renderer that has the old file open keeps it, writing into it would crash it
            os.replace(new + e, os.path.join(P, stem + e))
        x = UsdGeom.Xform.Define(st, f"/plants/{stem}"); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, foot))); x.GetPrim().GetReferences().AddReference(f"./plants/{stem}.usdc")
        rows.append(dict(name=stem, kind="spray" if name[0] == "s" else "leaf" if organs[0].cls == "leaf" else "stalk", usd=stem + ".usdc", json=stem + ".json", pos=np.round(foot, 6).tolist(), quat=[1.0, 0.0, 0.0, 0.0], root=organs[0].name, fruits=[o.name for o in organs if "fruit" in o.cls], in_photo=name[0] != "x", triangles=int(sum(len(m.tris()) for o in organs for m in o.meshes))))
    st.GetRootLayer().Save(); os.replace(tmp, f); json.dump(dict(photo=photo, frame="lab frame: metres, Z up, x = 0 left outer edge of the rack, y = 0 front plane, z = 0 top of the shelf board; quat = w x y z", rack_w=S.RACK_W, source=SOURCE % (photo, S.RACK_W), plants=rows), open(os.path.join(P, f"layout_{photo}.json"), "w"), indent=1); return rows


def overlay(photo, parts, path, k=2):
    """Silhouettes of the geometry over the photo (written to /tmp only)."""
    fn = dict(a="lab_strawberry_rack.jpg", b="lab_strawberry_rack_2.jpg")[photo]; im = cv2.imread(os.path.join(ROOT, "refs/lab", fn))
    if im is None:                                                               # the photos are private and not in the shared package
        return
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); col = dict(ripe_fruit=(255, 255, 0), turning_fruit=(255, 0, 255), unripe_fruit=(255, 60, 0), flower=(0, 140, 255), bud=(0, 140, 255), peduncle=(0, 0, 255), leaf=(0, 255, 255), petiole=(0, 255, 255))
    for _, organs, _ in parts:
        for o in organs:
            for m in o.meshes:
                if m.mat.startswith("leaf:sepal"):
                    continue
                mask = np.zeros(im.shape[:2], np.uint8); uv = np.round(S.project(photo, m.v)[0] * k * 8).astype(np.int32)
                for t in uv[m.tris()]:
                    cv2.fillConvexPoly(mask, t, 255, shift=3)
                c, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, c, -1, col.get(o.cls, (255, 255, 255)), 1)
    cv2.imwrite(path, im)


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if not a.startswith("-")] or ["all"]; bank = LP.build(TEX) if "--bank" in sys.argv or not os.path.exists(TEX + "/bank.pkl") else LP.load(TEX); tmp = "/tmp/sfs/lab/plant"; os.makedirs(tmp, exist_ok=True)
    for ph in ("b", "a") if arg[0] == "all" else arg:
        parts = layout(ph, bank); overlay(ph, parts, f"{tmp}/over_{ph}.png", 2 if ph == "b" else 3); rows = write(ph, parts); D = sorted(WET[ph], key=lambda t: -t[1])
        print(ph, len(rows), "files,", sum(r["triangles"] for r in rows), "triangles; wires off the picture points by at most (px):", [(a, round(b, 1)) for a, b in D[:6]]); print("  depth shift of fruits, mm:", WET[ph + "_shift"]); print("  wires through fruits:", WET[ph + "_through"]); print("  drawn outline off the flat one, before the pull (share of the width):", sorted(WET[ph + "_outline"])[-4:]); print("  largest push of a blade towards the camera, mm:", sorted(WET[ph + "_push"])[-6:]); print("  sepals inside other fruits, mm:", [q for q in sorted(WET[ph + "_sepals"], reverse=True)[:5] if q[0] > .12]); print("  leaflets read from the photo, 95 % of their points off the outline before / after the pull (px):", WET.get(ph + "_own")); print("  leaves (cuts left, depth shift mm, draw):", WET[ph + "_leaves"])
