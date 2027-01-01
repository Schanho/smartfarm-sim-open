"""Parts of the ARTIFICIAL strawberries of the lab mock-up: fabric leaflets, moulded fruits, cloth calyx, fabric flowers, buds and plastic-coated wire, geometry and
textures. Everything is made from numbers and noise (outlines and colour borders come from lab_looks.py); the photos in refs/lab were only looked at. Metres.

What makes them look artificial (seen in the enlarged photos) and is modelled on purpose: veins pressed into matt dark cloth, few and steep, so that the panels between them
stand at different angles; a clean cut margin of broad teeth; fruits with a moulded relief instead of seeds (round dimples on the shoulder of the ripe
ones, below only faint rims that catch the light; beads in rows on the turning ones; fine pimples on the green ones) under hard gloss; sepals of thick pale cloth; glossy wire wound with tape, with a sleeve joint above the
fruit and a knot at every fork.
"""
from __future__ import annotations

import os
import pickle
import resource
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from . import lab_looks as K, lab_spec as S, strawberry_fruit as SF, strawberry_leaf as SL
from .meshkit import Mesh, curve_noise, grid_faces, rot, tube, unit, value_noise
from .strawberry_leaf import lin2srgb8, mix, normal_map, smooth, srgb2lin

KINDS = ("ripe", "turning", "unripe")
N_LEAF, N_WIRE = dict(terminal=3, left=2, right=2), 5                                    # shapes drawn at random, besides those of lab_looks.LEAF


def pts(s):
    """"u,v u,v ..." -> (n, 2)."""
    return np.array([[float(x) for x in p.split(",")] for p in s.split()])


# ---- fabric leaflets --------------------------------------------------------------------------------
def margin(s):
    """"edge points | tip notch | tip notch ..." -> list of arrays."""
    return [pts(p) for p in s.split("|")]


def teeth(g, C, rng, start, n):
    """Margin with n broad clean-cut teeth on the curve C (points from base to tip, units of the length), the share `start` of it stays smooth."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; P = lambda q: np.stack([np.interp(q, s, C[:, i]) for i in (0, 1)], -1); a = start * s[-1]; q = a + np.r_[0, np.cumsum(rng.uniform(.8, 1.2, n))]; q = a + (q - a) / (q[-1] - a) * (s[-1] - .045 - a); d = np.diff(q); m = P(q[:-1] + .86 * d); t = unit(P(q[:-1] + .9 * d) - P(q[:-1] + .7 * d)); o = np.stack([t[:, 1], -t[:, 0]], 1) * g; T = m + d[:, None] * (.10 * t + .16 * o); N = P(q) - np.r_[[[0, 0]], .10 * d[:, None] * o]; return [np.r_[P(np.linspace(0, a, 7)[1:-1]), N[:1]]] + [np.stack([T[i], N[i + 1]]) for i in range(n)]


def blades():
    """lab_looks.BLADES_A as records like those of lab_looks.LEAF, keys ("a:<leaf>", number)."""
    out = {}
    for ln in K.BLADES_A.strip().split("\n"):
        k, b, t, p, q, y, w = ln.split("|"); n, i = k.split(); b, t = pts(b)[0], pts(t)[0]; y = [float(x) for x in y.split()]; w = [float(x) for x in w.split()]; out[("a:" + n, int(i))] = dict(base=b, tip=t, y=y, sides=(pts(p), pts(q)), tone=w[0], light=w[1])
    return out


def random_outline(rng, kind):
    """Die-cut leaflet as a pair of margins in units of its length: straight toothless sides at the base, widest above the middle, blunt end, 8 or 9 broad teeth per side."""
    side = {"terminal": (1, 1), "left": (.90, 1.10), "right": (1.10, .90)}[kind]; out = []; wm = rng.uniform(.40, .46)
    for sg, k in zip((1, -1), side):
        t = np.array([0, .10, .22, .36, .50, .62, .76, .88, .96, 1.0]); w = np.array([0, .36, .68, .90, .98, 1.0, .88, .62, .30, .0]) * wm * k; w[1:-1] *= rng.uniform(.96, 1.04, 8); W = PchipInterpolator(t, w); g = np.linspace(0, 1, 600); s = np.r_[0, np.cumsum(np.hypot(np.diff(g), np.diff(W(g))))]
        n = int(rng.integers(8, 10)); a = np.interp(rng.uniform(.27, .36) / (.5 + .5 * k), g, s); q = a + np.r_[0, np.cumsum(rng.uniform(.8, 1.2, n))]; q = a + (q - a) / (q[-1] - a) * (s[-1] - .045 - a); no = np.interp(q, s, g); d = np.diff(q); tip = np.interp(q[:-1] + d * rng.uniform(.80, .95, n), s, g)
        P = lambda y, inset=0: np.stack([sg * np.maximum(W(y) - inset, 0), y], -1); T = P(tip); N = P(no, np.r_[0, d * rng.uniform(.26, .40, n)]); T[:, 1] += d * .10; T[:, 0] += sg * d * .10; e = P(np.linspace(0, no[0], 6)[1:]); e[-1] = N[0]; out.append([e] + [np.stack([T[i], N[i + 1]]) for i in range(n)])
    return out


class FabricLeaflet(SL.Leaflet):
    """Leaflet given by its margin (base at the origin, tip at (0, 1), units of the length L). Points are P(q, r) as in the parent class: q along the margin, r along a vein from the midrib."""

    def __init__(self, seed, L, sides, mid=None, kind="terminal"):
        self.rng = rng = np.random.default_rng([seed, 1]); self.L, self.kind, self.seed = L, kind, seed; self.arc = rng.uniform(.05, .09); self.sides = {}; m = np.array([[0, 0], [0, 1.0]]) if mid is None else np.r_[[[0, 0]], mid, [[0, 1.0]]]; self.midrib = PchipInterpolator(m[:, 1], m[:, 0])
        for sec in sides:
            sg = 1 if np.mean([s[:, 0].mean() for s in sec]) > 0 else -1; no = np.array([sec[0][-1]] + [s[1] for s in sec[1:]]); tip = np.array([s[0] for s in sec[1:]]); last = no[-1]; c = np.array([-last[0], 1 - last[1]]); lobe = last + .52 * c + .13 * np.linalg.norm(c) * unit(np.array([sg * abs(c[1]) + sg * .2 * abs(c[0]), abs(c[0]) + 1e-6]))
            C = np.r_[[[0, 0]], sec[0], no[1:], [lobe], [[0, 1.0]]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = np.linspace(0, 1, 1200); E = np.stack([PchipInterpolator(s / s[-1], C[:, i])(q) for i in (0, 1)], 1); qn = s[len(sec[0]):len(sec[0]) + len(no)] / s[-1]
            pk, V = [], []
            for a, b, T in zip(qn[:-1], qn[1:], tip):
                g = np.linspace(a + .58 * (b - a), a + .93 * (b - a), 40); e = np.stack([np.interp(g, q, E[:, i]) for i in (0, 1)], 1); i = int(np.argmin(np.linalg.norm(e - T, axis=1))); pk.append(g[i]); V.append((T - e[i]) * L)
            E = E * L; pk = np.array(pk); base = qn[0] * rng.uniform(.50, .66); skip = np.zeros(len(pk), bool); skip[rng.choice(np.arange(1, max(len(pk) - 1, 2)), max(1, round(.3 * len(pk))), replace=False) % len(pk)] = True; skip[0] |= pk[0] - base < .07; vein = np.r_[base, pk[~skip]]
            ang = np.radians(np.interp(q, [0, .35, .62, 1], [56, 43, 29, 20]) * rng.uniform(.94, 1.06)); mx = self.midrib(E[:, 1] / L) * L; m = E[:, 1] / L - np.abs(E[:, 0] - mx) / L / np.tan(ang); m = .5 * (m + np.sqrt(m * m + .0016)) - .02 * (1 - q); m = np.maximum.accumulate(np.clip(m, 0, 1)); m = m * (1 - q ** 6) + q ** 6; m[-1] = 1.0
            self.sides[sg] = dict(E=E, q=q, S=s[-1] * L, notch=qn, peak=pk, V=np.array(V), veins=vein, m=np.maximum.accumulate(m), psi=(pf := PchipInterpolator(np.r_[-.25, vein, 1.0], np.arange(-1, len(vein) + 1).astype(float))), fork={int(np.floor(pf(p))): float(pf(p) % 1) for p in pk[skip]}, tilt=rng.uniform(.5, 1.0, len(vein) + 3) * np.where(rng.random(len(vein) + 3) < .5, -1, 1), dome=rng.uniform(.6, 1.3, len(vein) + 3))
        A = np.concatenate([np.r_[sd["E"], np.array([np.array([np.interp(p, sd["q"], sd["E"][:, i]) for i in (0, 1)]) + v for p, v in zip(sd["peak"], sd["V"])])] for sd in self.sides.values()]); self.x0 = .5 * (A[:, 0].min() + A[:, 0].max()); self.y0 = A[:, 1].min(); self.W = np.ptp(A[:, 0]); self.size = 1.06 * max(self.W, np.ptp(A[:, 1]))

    def flat(self, sg, q, r, teeth=True):
        sd = self.sides[sg]; ip = lambda v: np.interp(q, sd["q"], v); E = np.stack([ip(sd["E"][:, 0]), ip(sd["E"][:, 1])], -1); t = ip(sd["m"]); M = np.stack([self.midrib(t) * self.L, t * self.L], -1); D = E - M; ln = np.linalg.norm(D, axis=-1); P = M + D * r[..., None]; P[..., 1] -= self.arc * ln * 2.4 * r * (1 - r) * smooth(1, .7, q)
        if teeth:                                                                         # saw tooth: long round back, short edge
            no, pk = sd["notch"], sd["peak"]; k = np.clip(np.searchsorted(no, q, side="right") - 1, 0, len(pk) - 1); a, b, p = no[k], no[k + 1], pk[k]; d = np.where(q < p, 1 - np.clip((p - q) / (p - a), 0, 1) ** 1.8, np.clip((b - q) / (b - p), 0, 1) ** .85); P = P + (sd["V"][k] * np.where((q < no[0]) | (q > no[-1]), 0, d)[..., None]) * (r ** 5)[..., None]
        return P

    def panels(self, sg, q, r):
        """psi (integer on a vein), spacing of the veins across them (m), relief of the press (m)."""
        sd = self.sides[sg]; e = .012; q0, q1 = np.clip(q - e, 0, 1), np.clip(q + e, 0, 1); D = self.flat(sg, q1, r, False) - self.flat(sg, q0, r, False); a = unit(self.flat(sg, q, np.minimum(r + .02, 1.02), False) - self.flat(sg, q, np.maximum(r - .02, 0), False)); psi = sd["psi"](q); spc = np.abs(D[..., 0] * a[..., 1] - D[..., 1] * a[..., 0]) / np.maximum(np.abs(sd["psi"](q1) - sd["psi"](q0)), 1e-6)
        k = np.clip(np.floor(psi).astype(int) + 1, 0, len(sd["tilt"]) - 1); f = psi - np.floor(psi); w = .10; saw = np.where(f < w, -.5 * f / w, np.where(f > 1 - w, .5 * (1 - f) / w, (f - .5) / (1 - 2 * w) * 1.0)); env = smooth(0, .22, r) * (1 - .55 * smooth(.72, 1.0, r)) * smooth(1.0, .90, q); c = np.minimum(spc, .013)
        return psi, spc, c * env * (.075 * sd["dome"][k] * np.abs(np.sin(np.pi * f)) ** .8 + .20 * sd["tilt"][k] * saw)

    def rows(self, sd, n):
        """n samples of q, dense at the teeth, with a vertex on every tip and notch."""
        no, pk = sd["notch"], sd["peak"]; per = (n - 12) * 4 // 5 // len(pk); a = max(4, per * 6 // 10); b = per - a; out = [np.linspace(0, no[0], n - per * len(pk) - 9, endpoint=False)]
        for i, j, p in zip(no[:-1], no[1:], pk):
            u = np.linspace(0, 1, a, endpoint=False); v = np.linspace(0, 1, b, endpoint=False); out += [i + (p - i) * (.4 * u + .6 * u ** 2), p + (j - p) * v]
        return np.concatenate(out + [np.linspace(no[-1], 1, 9)])

    def solid(self, sh, n=150, cols=22):
        """3D blade: mesh (tip direction +Y, face +Z) and the place of every vertex in the flat blade after its parts were turned over. sh: bend0, bend1, knee, knee_t, bendn, twist (parent class), fold, cup, roll, pleat,
        wave, hills [(x, y, radius, height)], flaps [(point, direction, point of the turned part, angle, radius)] in metres."""
        rng = np.random.default_rng(sh.get("seed", 0)); r = np.linspace(0, 1, cols); r = .7 * r + .3 * (1 - (1 - r) ** 2); Q = {sg: self.rows(sd, n) for sg, sd in self.sides.items()}; ym = np.maximum.accumulate(np.mean([np.interp(Q[sg], sd["q"], sd["m"]) for sg, sd in self.sides.items()], axis=0)); ym[[0, -1]] = 0, 1; V, F, U, X2, off = [], [], [], [], 0
        for sg in (1, -1):
            q, R = np.meshgrid(Q[sg], r, indexing="ij"); P = self.flat(sg, q, R); P[:, 0] = np.stack([self.midrib(ym) * self.L, ym * self.L], -1); z = sh.get("pleat", 1.0) * self.panels(sg, q, R)[2]; wv = np.interp(q, np.linspace(0, 1, 400), curve_noise(400, sh.get("wave_n", 4), rng)) * smooth(0, .12, q); z = z + sh.get("wave", .03) * self.W * wv * R ** 2.2 * smooth(0, .25, 1 - q)
            for x, y, w, h in sh.get("hills", []):
                z = z + h * np.exp(-((P[..., 0] - x) ** 2 + (P[..., 1] - y) ** 2) / (w * w))
            s = P[..., 0] - self.midrib(np.clip(P[..., 1] / self.L, 0, 1)) * self.L; ax = np.abs(s); z = z + (np.sqrt(ax ** 2 + .0008 ** 2) - .0008) * np.tan(sh.get("fold", .1)) - sh.get("cup", 2.0) * ax ** 2; P = P.copy()
            for c, d, o, an, rho in sh.get("flaps", []):
                d = unit(d); m = np.array([-d[1], d[0]]); m = m * np.sign((o - c) @ m); e = (P - c) @ m; A = abs(an); t = np.clip(e, 0, None); b = np.minimum(t / rho, A); out = np.maximum(t - rho * A, 0); z = np.where(e > 0, z * np.cos(b), z) + np.sign(an) * (rho * (1 - np.cos(b)) + out * np.sin(A)); P = P + m * np.where(e > 0, rho * np.sin(b) + out * np.cos(A) - t, 0)[..., None]
            flat = self.flat(sg, q, R); flat[:, 0] = np.stack([self.midrib(ym) * self.L, ym * self.L], -1); X = self.deform(P, z, {**dict(bend0=0, bend1=0), **{k: v for k, v in sh.items() if k in ("bend0", "bend1", "knee", "knee_t", "bendn", "twist", "seed")}, "fold": 0, "cup": 0})
            V.append(X.reshape(-1, 3)); X2.append(P.reshape(-1, 2)); U.append(self.uv(flat).reshape(-1, 2)); f = grid_faces(len(Q[sg]), cols); F.append((f if sg > 0 else f[:, ::-1]) + off); off += q.size
        V, U, X2, F = map(np.concatenate, (V, U, X2, F)); F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); _, idx, inv = np.unique(np.round(U * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True); F = inv.reshape(-1)[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); return Mesh(V[idx], F[ok], U[idx], "leaf:" + self.key), X2[idx]

    def uv(self, P):
        return np.stack([.5 + (P[..., 0] - self.x0) / self.size, .03 + (P[..., 1] - self.y0) / self.size], -1)

    def fields(self, res):
        """Vein coordinates on the texture grid (u right, v up)."""
        lo = 420; g = (np.arange(lo) + .5) / lo; X, Y = np.meshgrid((g - .5) * self.size + self.x0, (g - .03) * self.size + self.y0); out = {}
        for sg in (1, -1):
            q = np.linspace(0, 1, 420); r = np.linspace(0, 1.12, 56); Q, R = np.meshgrid(q, r, indexing="ij"); P = self.flat(sg, Q, np.minimum(R, 1), False); E, M = self.flat(sg, Q, np.ones_like(Q), False), self.flat(sg, Q, np.zeros_like(Q), False); P = P + np.maximum(R - 1, 0)[..., None] * (E - M); psi, spc, _ = self.panels(sg, Q, np.minimum(R, 1)); p = P.reshape(-1, 2) + 1e-9 * np.random.default_rng(0).normal(size=(Q.size, 2)); v = np.stack([Q, R, psi, spc], -1).reshape(-1, 4)
            f = LinearNDInterpolator(p, v)(X, Y); bad = np.isnan(f[..., 0]); f[bad] = v[cKDTree(p).query(np.stack([X[bad], Y[bad]], -1))[1]]; out[sg] = np.stack([cv2.resize(f[..., k].astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR) for k in range(4)], -1)
        g = (np.arange(res) + .5) / res; X, Y = np.meshgrid((g - .5) * self.size + self.x0, (g - .03) * self.size + self.y0); d = X - self.midrib(np.clip(Y / self.L, 0, 1)) * self.L; f = np.where((d > 0)[..., None], out[1], out[-1]); k = np.floor(f[..., 2]).astype(int); to = np.where(d > 0, *(np.array([sd["fork"].get(i, np.nan) for i in range(-1, 40)])[k + 1] for sd in (self.sides[1], self.sides[-1]))); return dict(x=X, y=Y, d=d, q=f[..., 0], r=f[..., 1], psi=f[..., 2], spc=f[..., 3], fork=to)

    def mask(self, res):
        m = np.zeros((res, res), np.uint8); r = np.linspace(0, 1, 2)
        for sg in (1, -1):
            q = np.linspace(0, 1, 1500); a = self.uv(self.flat(sg, q, np.ones_like(q))) * res; b = self.uv(self.flat(sg, q, np.zeros_like(q))) * res; cv2.fillPoly(m, [np.round(np.r_[a, b[::-1]] * 16).astype(np.int32)], 255, shift=4)
        return m


def hero_a(key):
    """Leaflet of photo "a": outline of BLADES_A with teeth and bends drawn at random. A blade that looks narrow is turned to its side, so that its real width stays natural."""
    D = A_LEAF[key]; B, T = D["base"], D["tip"]; seed = 6500 + 13 * list(A_LEAF).index(key); r = np.random.default_rng(seed); n = np.linalg.norm(T - B); Y = (T - B) / n; X = np.array([-Y[1], Y[0]]); L = float(np.linalg.norm(S.point("a", (*T, D["y"][1])) - S.point("a", (*B, D["y"][0])))); sides = []; w = 0
    for p in D["sides"]:
        q = np.r_[[[0, 0]], (p - B) @ np.stack([X, Y], 1) / n, [[0, 1.0]]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; g = np.linspace(0, s[-1], 500); C = np.stack([PchipInterpolator(s, q[:, i])(g) for i in (0, 1)], 1); w += np.abs(q[:, 0]).max(); sides.append(teeth(np.sign(q[1:-1, 0].mean()), C, r, r.uniform(.22, .32), int(np.clip(round(s[-1] / .15), 5, 9))))
    c = float(np.clip(w / .74, .45, 1)); lf = FabricLeaflet(seed, L, sides); lf.roll = float(np.arccos(c) * r.choice([-1, 1]) if c < .97 else r.normal(0, .12)); lf.sh = dict(seed=seed, fold=r.uniform(.05, .30) if c > .7 else r.uniform(.25, .6), cup=r.uniform(0, 4), bend0=r.uniform(-.2, .4), bend1=r.uniform(.1, .7), bendn=r.uniform(.2, .5), knee=r.uniform(.2, .7), knee_t=r.uniform(.35, .62), twist=r.normal(0, .15), wave=r.uniform(.02, .05), wave_n=int(r.integers(3, 6)), pleat=r.uniform(1.0, 1.5), hills=[(r.uniform(-.3, .3) * L, r.uniform(.2, .8) * L, r.uniform(.10, .22) * L, r.normal(0, .0010)) for _ in range(4)])
    lf.pale = [(r.uniform(-.25, .25) * L, r.uniform(.25, .7) * L, .16 * L, .22 * L, r.uniform(.15, .40), np.array([1.0, 0]), np.array([0, 1.0])) for _ in range(2)]; lf.look = dict(tone=D["tone"], light=D["light"], dye=(1.01, 1.0, 1.38)); return lf                      # the cloth looks bluer in photo "a"


def hero(key):
    """Leaflet of lab_looks.LEAF: shape read from the photo, size from its place in lab_spec."""
    if key in A_LEAF:
        return hero_a(key)
    D = K.LEAF[key]; B, T = np.array(D["base"], float), np.array(D["tip"], float); n = np.linalg.norm(T - B); Y = (T - B) / n; X = np.array([-Y[1], Y[0]]); f = lambda p: (np.asarray(p, float) - B) @ np.stack([X, Y], 1) / n; L = float(np.linalg.norm(S.point("b", (*T, D["y"][1])) - S.point("b", (*B, D["y"][0])))); lf = FabricLeaflet(6000 + 13 * list(K.LEAF).index(key), L, [[f(a) for a in margin(D[s])] for s in "ab"], f(pts(D["mid"])))
    num = lambda s: [np.array([float(x) for x in p.split(",")]) for p in s.split()]; v = lambda d: np.asarray(d) @ np.stack([X, Y], 1) / n * L; lf.sh = dict(D["shape"], seed=lf.seed, wave=.02, hills=[(*f(h[:2]) * L, h[2] / n * L, h[3]) for h in num(D["hills"])], flaps=[(f(a[:2]) * L, v(a[2:4]), f(a[4:6]) * L, np.radians(a[6]), a[7] * 1e-3) for a in num(D.get("flaps", ""))]); lf.pale = [(*f(p[:2]) * L, p[2] / n * L, p[3] / n * L, p[4], X, Y) for p in num(D["pale"])]; lf.look = dict(tone=D["tone"], light=D["light"]); return lf


def fabric_textures(lf, res, seed):
    """Dyed polyester cloth with the vein relief of the press: top, bottom, normal, rough, trans (row 0 = top). lf.look: tone = lightness of the dye, light = share of light vein lines (negative: dark ones),
    lf.pale: places where the dye is rubbed or bleached."""
    rng = np.random.default_rng(seed); f = lf.fields(res); x, y, d, r, psi, spc, to = (f[k].astype(np.float32) for k in ("x", "y", "d", "r", "psi", "spc", "fork")); px = lf.size / res; N = lambda c, o=3: value_noise((res, res), c, rng, o); one = np.ones((res, res, 3), np.float32); g = lambda a, w: np.exp(-(a / w) ** 2); t = np.clip(y / lf.L, 0, 1); lk = getattr(lf, "look", dict(tone=1.0, light=.3))
    fr = psi - np.floor(psi); e = (psi - np.round(psi)) * spc + .00010 * N(24, 2); in_ = smooth(1.04, .96, r); start = smooth(.02, .10, r); v1 = g(np.abs(d) + .0001 * N(12, 2), .00055 * (1 - .65 * t)); wv = .00030 * (1 - .45 * np.clip(r, 0, 1)); v2 = g(e, wv) * in_ * start; side = smooth(-.0004, .0004, e); dark = g(e - .00075, .00060) * in_ * start; fork = np.where(np.isnan(to), 1.0, np.abs(fr - np.nan_to_num(to) * smooth(.42, .95, r)) * spc) + .00006 * N(30, 2); v3 = g(fork, .00024) * smooth(.46, .60, r) * in_          # a vein that parts towards two teeth
    fine = (g((np.abs(fr - .30)) * spc + .0001 * N(30, 2), .00020) + g((np.abs(fr - .68)) * spc + .0001 * N(30, 2), .00020)) * smooth(.1, .3, r) * smooth(.98, .8, r) * smooth(-.3, .5, N(5, 2)); p = 2 * np.pi / .00034; weave = .5 * (np.sin(p * (x + .9 * y) + .8 * N(60, 2)) * np.sin(p * (y - .9 * x) + .8 * N(60, 2)) + 1); thread = N(330, 1)
    low, mid = N(3, 3), N(14, 3); h = .00015 * v2 + .00008 * v3 - .00005 * dark + .00004 * fine + .00017 * v1 * smooth(.9, .3, t) - .00016 * v1 * smooth(.3, .9, t) + .00010 * N(9, 3) + .000009 * weave + .000006 * thread
    pale, deep = np.zeros((res, res), np.float32), np.zeros((res, res), np.float32)
    for a in getattr(lf, "pale", []):
        X, Y = a[5], a[6]; u, w = (x - a[0]) * X[0] + (y - a[1]) * Y[0], (x - a[0]) * X[1] + (y - a[1]) * Y[1]; b = abs(a[4]) * np.exp(-((u / a[2]) ** 2 + (w / a[3]) ** 2)); pale, deep = (np.maximum(pale, b), deep) if a[4] > 0 else (pale, np.maximum(deep, b))      # u, w: picture directions
    pale = np.clip(pale * (.50 + .85 * (.5 + .5 * np.cos(2 * np.pi * (fr - .32))) * smooth(.05, .3, r) + .35 * smooth(.3, .05, r)) * (1 + .30 * mid + .12 * N(60, 2)) * (1 - .35 * dark), 0, 1); k = lk["tone"]; li = max(lk["light"], 0); dk = max(-lk["light"], 0)
    sage = smooth(.7, 2.0, k); top = mix(srgb2lin((29, 50, 38)) * (1 - sage) + srgb2lin((37, 51, 37)) * sage, srgb2lin((43, 67, 51)) * (1 - sage) + srgb2lin((51, 68, 47)) * sage, smooth(-.9, .9, low + .35 * mid)) * k; top = mix(top * (1 - .72 * deep)[..., None], srgb2lin((134, 154, 126)) * min(1.25, .8 + .2 * k), pale * (1 - deep))
    top = mix(top, srgb2lin((140, 166, 124)) * np.clip(k, .55, 1.15), np.clip((.20 + .45 * li) * v1 * smooth(.62, .30, t) + (.10 + .34 * li) * v2 * (.6 + .4 * mid) + .10 * li * (v3 + .5 * fine), 0, .8)); top = mix(top, srgb2lin((13, 26, 18)), np.clip(.42 * dark + .55 * v1 * smooth(.35, .7, t) * (1 - .5 * li) + dk * (.75 * v1 + .60 * v2 + .35 * v3), 0, .85))
    top = mix(top, srgb2lin((142, 164, 104)) * min(k, 1.2), .55 * np.exp(-((d * d + y * y) / (.055 * lf.L) ** 2)) * (.35 if k < .8 else 1)); top = top * np.array(lk.get("dye", (1, 1, 1)), np.float32) * (1 + .10 * (weave - .5) + .07 * thread + .06 * N(120, 2))[..., None]
    bot = mix(srgb2lin((92, 122, 92)) * one, srgb2lin((112, 140, 106)), smooth(-.8, .8, low)); bot = mix(bot, srgb2lin((62, 88, 64)), .45 * np.clip(v1 + v2 + .5 * v3, 0, 1)) * (1 + .12 * (weave - .5) + .08 * thread)[..., None]
    din = cv2.distanceTransform(lf.mask(res), cv2.DIST_L2, 5) * px; cut = smooth(.00038, .0001, din + .00008 * N(200, 1)); top = mix(top, srgb2lin((84, 108, 78)) * np.clip(k, .4, 1), .25 * cut); bot = mix(bot, srgb2lin((90, 114, 92)), .3 * cut)              # cut edge of the cloth
    tr = srgb2lin((140, 170, 122)) * one * (1 - .45 * np.clip(v1 + .7 * v2, 0, 1))[..., None] * (1 + .10 * (weave - .5))[..., None]; up = lambda a: a[::-1]
    return dict(top=lin2srgb8(up(np.clip(top, 0, 1))), bottom=lin2srgb8(up(bot)), normal=up(normal_map(h, px)), rough=(255 * np.clip(up(.50 + .04 * mid + .05 * v2 - .05 * pale), .1, 1)).astype(np.uint8), trans=lin2srgb8(up(np.clip(tr, 0, 1))))


def place_leaflet(lf, shape, B, T, eye, roll, width, project):
    """Leaflet from its base point B to its tip T, face turned to `eye`, turned by `roll` about its length. width (px) = extent across B-T in the picture, None: as the outline has it; project(X) -> px.
    Returns the mesh and, for every vertex, how far (px) it is drawn from the place it has in the flat outline between B, T and width."""
    m, q2 = lf.solid(shape); k = int(np.argmin(np.linalg.norm(q2 - [0, lf.L], axis=1))); tip = m.v[k]; ey = unit(tip); ex = unit(np.array([1.0, 0, 0]) - ey * ey[0]); q = m.v @ np.stack([ex, ey, np.cross(ex, ey)], 1)
    Y = unit(T - B); d = unit(eye - .5 * (B + T)); Z = unit(d - Y * d.dot(Y)); F = np.stack([np.cross(Y, Z), Y, Z], 1) @ rot([0, 1, 0], roll); sy = np.linalg.norm(T - B) / np.linalg.norm(tip); s = np.array([sy, sy, sy]); a, b = project(np.stack([B, T])); w = unit(np.array([-(b - a)[1], (b - a)[0]])); n = np.linalg.norm(b - a); kx = 1.0 if width is None else width / (np.ptp(q2[:, 0]) / lf.L * n); width = np.ptp(q2[:, 0]) / lf.L * n * kx
    for _ in range(3):
        e = (project(B + (q * s) @ F.T) - a) @ w; s[0] *= width / np.ptp(e)
    s[2] = .5 * (s[0] + s[1]); X = B + (q * s) @ F.T; flat = a + (b - a) * (q2[:, 1] / lf.L)[:, None] + w * (q2[:, 0] / lf.L * n * kx)[:, None]; return Mesh(X, m.f, m.uv, m.mat), flat - project(X)


A_LEAF = blades()


# ---- moulded fruits ---------------------------------------------------------------------------------
class Moulded(SF.Fruit):
    """Hollow moulded fruit of lab_looks.FRUIT, hanging along -Z from the calyx. Its +Y side is the one the photo shows, -X is right in the picture. Built at the size it has in photo "b"."""

    def __init__(self, key, kind, y):
        self.name, self.kind = key, kind; D = self.D = K.FRUIT[key]; seed = 8000 + 17 * list(K.FRUIT).index(key); self.rng = rng = np.random.default_rng(seed); a, b = (np.array(p, float) for p in D["ax"]); A, B = S.point("b", (*a, y)), S.point("b", (*b, y)); self.L = float(np.linalg.norm(A - B)); n = np.linalg.norm(b - a); self.ax, self.pp = (b - a) / n, self.L / n; self.a = a; self.pr2 = np.array([self.ax[1], -self.ax[0]])      # pr2: right of the axis in the picture
        ez = unit(A - B); e = unit(S.camera("b")[1] - .5 * (A + B)); self.look_down = float(e @ ez); self.mm = float(S.size_at("b", 1.0, .5 * (A + B))); v = np.linspace(0, 1, 800); self.v = v; self.prof = []
        for s, sg in (("L", -1), ("R", 1)):
            p = pts(D[s]) - a; q = np.stack([np.maximum(sg * (p @ self.pr2), .5) * self.mm, (p @ self.ax) / n * self.L], 1); q = np.r_[[[0, 0]], q, [[0, self.L]]]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t /= t[-1]; rr, zz = (PchipInterpolator(t, q[:, i])(v) for i in (0, 1)); rr = gaussian_filter1d(np.r_[-rr[::-1], rr, -rr[::-1]], 20)[800:1600]; zz = gaussian_filter1d(np.pad(zz, 800, mode="reflect"), 20)[800:1600]; self.prof.append((np.maximum(rr, 0) * np.ptp(q[:, 0]) / max(rr.max(), 1e-6), (zz - zz[0]) / (zz[-1] - zz[0]) * self.L))
        self.W = float(self.prof[0][0].max() + self.prof[1][0].max()); self.k = [(k, rng.normal(0, .012 / k), rng.uniform(0, 6.28), rng.uniform(0, 6.28)) for k in (2, 3, 4)]; self.tilt = rng.uniform(0, 6.28, 2); self.key = f"fruit_{kind}_{key[0]}{key[1]}"

    def base(self, u, v):
        th = 2 * np.pi * u; w = .5 - .5 * np.cos(th); ip = lambda i, j: np.interp(v, self.v, self.prof[i][j]); r = ip(0, 0) * (1 - w) + ip(1, 0) * w; z = ip(0, 1) * (1 - w) + ip(1, 1) * w; m = 1 + np.sin(th) ** 2 * sum(a * np.cos(k * th + p + 1.3 * np.sin(3 * v + q)) for k, a, p, q in self.k); return np.stack([r * m * np.cos(th), r * m * np.sin(th), -z], -1)

    def radius(self, z, th):
        """Radius of the body (m) at the depth z below the calyx in the direction th, 0 outside."""
        w = .5 - .5 * np.cos(th); R = [np.interp(z, np.maximum.accumulate(q[1]) + 1e-9 * np.arange(800), q[0], left=0, right=0) for q in self.prof]; return R[0] * (1 - w) + R[1] * w

    def cells(self, size, top=1.0, loose=1.0):
        """Places of dimples or pimples, about `size` (m) apart, in rows round the fruit; `top` times as far apart on the shoulder, loose: how far they leave their rows."""
        g = np.linspace(0, 1, 2000); r = np.mean([np.interp(g, self.v, p[0]) for p in self.prof], axis=0); ds = np.gradient(np.mean([np.interp(g, self.v, np.r_[0, np.cumsum(np.hypot(np.diff(p[0]), np.diff(p[1])))]) for p in self.prof], axis=0)); c = np.cumsum(2 * np.pi * r * ds / self.spread(g, top) ** 2); n = max(20, int(c[-1] / (.87 * size ** 2))); i = np.arange(n); v = np.interp((i + .5) / n * c[-1], c, g); u = np.mod(i * .38196601 + self.rng.normal(0, .07 * loose / np.sqrt(n), n), 1); return np.stack([u, np.clip(v + self.rng.normal(0, .15 * loose / np.sqrt(n), n), .02, .99)], 1)

    MEAN = dict(ripe=.00006, turning=.00014, unripe=.00006)                              # mean height of the relief, m: keeps the mean radius whatever the relief looks like

    def spread(self, v, top): return top + (1 - top) * smooth(.12, .50, v)

    def maps(self, res=1024):
        """albedo, normal, rough; keeps the relief as self.h (m, outwards) for the mesh."""
        rng, D = self.rng, self.D; H = W = res; u = (np.arange(W) + .5) / W; v = (np.arange(H) + .5) / H; U, V = np.meshgrid(u, v); P = self.base(U, V); th = 2 * np.pi * U; one = np.ones((H, W, 3), np.float32); C = lambda c: srgb2lin(c); N = lambda c, o=3: value_noise((H, W), c, rng, o, .55, wrap=True)
        c_ = np.sqrt(max(1 - self.look_down ** 2, .1)); al = (P[..., 1] * self.look_down - P[..., 2] * c_) / c_ / self.pp; la = -P[..., 0] / self.mm; pu, pv = (self.a[i] + self.ax[i] * al + self.pr2[i] * la for i in (0, 1)); pu, pv = (la * 44 * self.mm / self.W, al * 45 * self.pp / self.L) if "own" in D else (pu, pv); front = np.sin(th); vis = 1 - .5 * smooth(-.05, -.7, front) * (.6 + .4 * N(3, 2))                       # where the photo has this texel; the back repeats the front, weaker

        def rings(cu, cv):                                                                # noise with cu cells round the fruit and cv from top to bottom
            g = rng.uniform(-1, 1, (cv + 3, cu)).astype(np.float32); g = np.concatenate([g[:, -2:], g, g[:, :2]], 1); k = W / cu; big = cv2.resize(g, (int(round((cu + 4) * k)), int(H * (cv + 3) / cv)), interpolation=cv2.INTER_CUBIC); return big[int(H * 1.5 / cv):][:H, int(2 * k):int(2 * k) + W]

        def near(size, top=1.0, loose=1.0):                                                          # distance to the middle of the next cell / size, two numbers per cell
            q = self.base(*self.cells(size, top, loose).T); d, i = cKDTree(q).query(P, k=1, workers=4); return (d / size / self.spread(V, top)).astype(np.float32), rng.uniform(.6, 1.25, len(q)).astype(np.float32)[i], rng.random(len(q)).astype(np.float32)[i]

        def worms(size, up=1.0, n=48, band=.16):
            """Winding ridges about `size` (m) apart: sum of plane waves of nearly one length, scatter 1, without a seam. up > 1: ridges run rather round the fruit than along it."""
            k = unit(rng.normal(size=(n, 3)) * [1, 1, up]) * (2 * np.pi / size * np.exp(band * rng.normal(size=n)))[:, None]; f = np.zeros((H, W), np.float32); X = P.astype(np.float32)
            for q, a in zip(k.astype(np.float32), rng.uniform(0, 6.28, n).astype(np.float32)):
                f += np.cos(X @ q + a)
            return f / np.sqrt(n / 2)

        def beads(wide, high, merge=.9, loose=1.0):
            """Cushions in rows round the fruit, `wide` x `high` (m), staggered like bricks; neighbours of a row partly run together. Height of the ground between them and of their domes (0..1), two numbers per bead."""
            g = np.linspace(0, 1, 2000); R, z = (np.mean([np.interp(g, self.v, p[k]) for p in self.prof], axis=0) for k in (0, 1)); arc = np.r_[0, np.cumsum(np.hypot(np.diff(R), np.diff(z)))]; q, row, k = [], [], 0; a = .4 * high
            while a < arc[-1] - .2 * high:
                v0 = np.interp(a, arc, g); n = max(4, int(round(2 * np.pi * np.interp(v0, g, R) / wide))); t = (np.arange(n) + .5 * (k % 2) + rng.normal(0, .17 * loose, n) + rng.random()) / n; s_ = a + high * (.7 * np.sin(2 * np.pi * t + self.tilt[0]) + .5 * np.sin(4 * np.pi * t + self.tilt[1]) + .25 * np.sin(10 * np.pi * t + 1.3 * k) + rng.normal(0, .15 * loose, n)); q.append(np.stack([np.mod(t, 1), np.interp(s_, arc, g)], 1)); row += [k] * n; k += 1; a += high * rng.uniform(.9, 1.1)
            q, row = np.concatenate(q), np.array(row); x = np.sqrt(1 / high ** 2 - 1 / wide ** 2); E = lambda P, v: np.concatenate([P / wide, (np.interp(v, g, arc) * x)[..., None]], -1); Q = E(self.base(*q.T), q[:, 1]); X = E(P, V) + .07 * loose * np.stack([worms(.0050) for _ in range(4)], -1); d, i = cKDTree(Q).query(X, k=6, workers=4); d = d.astype(np.float32); one_ = i[..., 0]; rel = np.ones((H, W), np.float32); f = rng.random(997)
            for j in range(1, 6):
                o = i[..., j]; e = (d[..., j] ** 2 - d[..., 0] ** 2) / (2 * np.linalg.norm(Q[o] - Q[one_], axis=-1)); deep = np.where(row[o] == row[one_], 1 - merge * f[(o + one_) % 997] ** .6, 1 - .6 * merge * f[(o + one_) % 997] ** 2); rel = np.minimum(rel, 1 - deep * (1 - smooth(0, .40, e)))
            rel = gaussian_filter(rel, .00020 * W / (2 * np.pi * R.max()), mode=("nearest", "wrap")); return rel.astype(np.float32), np.clip(1 - (d[..., 0] / .60) ** 2, 0, 1), *(rng.random(len(q)).astype(np.float32)[one_] for _ in range(2))

        def patch(p, colours, c):
            a = p.split(","); w = float(a[4]) * np.exp(-(((pu - float(a[0])) / float(a[2])) ** 2 + ((pv - float(a[1])) / float(a[3])) ** 2) ** 1.3) * vis; return mix(c, C(colours[a[5]]), np.clip(w * (1 + .25 * N(9, 3)), 0, 1)), w
        share = 1.0                                                                       # part of the relief that the mesh carries; the normal map adds the rest, mostly for the gloss
        if self.kind == "ripe":                                                           # soft dimples: deep and wide on the shoulder, below only a faint rim here and there that catches the light
            d, r, o = near(.0041, 1.08, 1.6); up = smooth(.62, .38, V + .05 * N(5, 2)); on = np.maximum(smooth(.25, .45, o), up); pit = np.exp(-(d / .21) ** 2) * r * on; bowl = np.exp(-(d / .36) ** 2) * r * on; ring = np.exp(-((d - .42) / .13) ** 2) * on * smooth(-.6, .6, worms(.0050)); h = -(.00013 + .00015 * up) * pit - (.00005 + .00024 * up) * bowl + (.00011 - .00004 * up) * ring + .00004 * N(8, 2) + .00002 * worms(.0045); share = .25 + .35 * up
            c = mix(C((166, 20, 17)) * one, C((130, 7, 5)), smooth(.26, .66, V + .06 * N(5, 3))); w = 0; high = np.clip(1 - .75 * np.exp(-(d / .34) ** 2) * on, 0, 1)
            for p in D["pink"].split():
                a = patch(p, K.COLOURS, c)[1]; w = np.maximum(w, a); c = mix(c, C(K.COLOURS[p.split(",")[5]]), np.clip(a * (.40 + .60 * high) * (1 + .25 * N(9, 3)), 0, 1))
            c = mix(c, C((204, 50, 88)), D.get("sheen", .3) * smooth(.56, .30, V + .06 * N(5, 2)) * high ** 2); t, a = D.get("spots", (0, 0)); c = mix(c, C((220, 92, 122)), np.clip(np.exp(-(d / .25) ** 2) * on * (r - .3) * (t * smooth(.54, .38, V + .05 * N(5, 2)) + a), 0, 1)); c = c * (1 - .12 * pit * up + .03 * N(60, 2) + .06 * N(7, 2))[..., None]; rough = .50 + .05 * N(30, 2)
        elif self.kind == "turning":                                                      # beads side by side in rows round the fruit, some run together; red in the furrows and bead by bead at the border
            rel, dome, b, b2 = beads(.0027, .0021); vein = .35 * (1 - rel) + .65 * (1 - smooth(0, .75, dome)); q = pts(D["edge"]); ev = np.interp(pu, q[:, 0], q[:, 1]) + 2.0 * N(6, 2); s = pv - ev; soft = D["soft"]
            knob = dome ** 1.6 * (.75 + .4 * b); share = .78; h = .00006 * rel + .00029 * D.get("bead", 1) * knob + .00006 * N(8, 2); cap = C(D["cap"]); c = mix(cap * one, np.minimum(cap * [1.15, 1.28, 1.25], .95), smooth(.35, 1, dome) * (.4 + .6 * b2))
            for p in D["pat"].split():
                c, _ = patch(p, K.COLOURS, c)
            near_red = smooth(-3.5 * soft, .5 * soft, s + 1.5 * soft * (b - .5)); c = mix(c, mix(np.minimum(c * [.85, .55, .40], 1), C((186, 50, 26)), .8 * near_red ** 2), np.clip(D["veins"] * vein * (.36 + .28 * near_red), 0, 1)); low = smooth(-1.6 * soft, 1.6 * soft, s + .5 * soft * (b - .5) + (.45 + .6 * D["veins"]) * soft * (vein - .35) + 1.5 * N(14, 2)); red = mix(C((204, 30, 14)) * one, C((166, 11, 6)), smooth(.45, .90, V)); red = mix(red, C((220, 84, 48)), .55 * dome * (.5 + .5 * b2) * smooth(2.5 * soft, -.5 * soft, s)); red = mix(red, C((146, 9, 7)), .22 * vein); red = mix(red, C((228, 78, 46)), .30 * smooth(.5, 1.0, dome) * b2); c = mix(c, red, low); c = c * (1 + .04 * N(50, 2))[..., None]; rough = .50 + .05 * N(30, 2)
        else:                                                                             # fine pimples in rows, calm below
            _, dome, b, b2 = beads(.0024, .0021, loose=1.5); bump = smooth(.12, 1.0, dome) * (.40 + .70 * b); top = 1.40 - .95 * smooth(.28, .68, V + .08 * N(4, 2)); lump = .6 * N(5, 2) + .5 * rings(11, 9) + .4 * rings(19, 17); w1 = worms(.0034, 1.3); share = .66; h = top * (.00027 * bump + .00002 * w1) + .00006 * lump; rel = smooth(.05, .7, bump)
            c = mix(C((174, 196, 52)) * one, C((166, 192, 50)), smooth(.10, .9, V + .12 * N(4, 3) + .05 * N(12, 2))); c = mix(c, C((112, 144, 26)), .22 * smooth(.1, .9, -lump) + .24 * top * (1 - rel))
            for p in D["pat"].split():
                c, _ = patch(p, {**K.COLOURS, "y": K.YELLOW}, c)
            c = mix(c, C((190, 204, 70)), .20 * smooth(.13, .02, V + .04 * N(6, 2))); c = c * (1 + .04 * N(50, 2))[..., None]; rough = .48 + .05 * N(30, 2)
        su = np.linalg.norm(np.roll(P, -1, 1) - np.roll(P, 1, 1), axis=-1) / 2; sv = np.linalg.norm(np.gradient(P, axis=0), axis=-1); area = su * sv; h = h * smooth(0, .05, V) * smooth(1, .97, V); h = gaussian_filter(h, 1.0, mode=("nearest", "wrap")); h = (h + self.MEAN[self.kind] - (h * area).sum() / area.sum()) * smooth(0, .02, V) * smooth(1, .99, V); fine = h + 4e-6 * N(160, 2)
        m = h * share; m = m + (self.MEAN[self.kind] - (m * area).sum() / area.sum()) * smooth(0, .02, V) * smooth(1, .99, V); hs = gaussian_filter(m, .00022 / np.median(sv), mode=("nearest", "wrap")); self.h = cv2.resize(hs.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA); slope = lambda x: (((np.roll(x, -1, 1) - np.roll(x, 1, 1)) / 2 / np.maximum(su, 2.5e-5)), np.gradient(x, axis=0) / np.maximum(sv, 1e-7))
        (gx, gy), (mx, my) = slope(fine), self.mesh_slope(su, sv); gx, gy = gx - mx, gy - my; n = np.stack([-gx, gy, np.ones_like(gx)], -1); n[..., :2] = np.clip(n[..., :2], -1.2, 1.2); n /= np.linalg.norm(n, axis=-1, keepdims=True)                     # the mesh shows the coarse part, the normal map the rest
        g = pts(D.get("grade", K.GRADE.get(self.name)) or "0,1,1,1"); g = np.stack([np.interp(pv, g[:, 0], g[:, k]) for k in (1, 2, 3)], -1) * D.get("gain", 1)
        g = mix(g, np.minimum(g, 1), smooth(-.05, -.55, front)); c = c * g.astype(np.float32)                              # fitted in the shade of the front: the back hangs in the light of the lamps and is not made brighter
        c = np.maximum(c, 0); c = c * np.minimum(.95 / np.maximum(c.max(-1, keepdims=True), 1e-6), 1)      # a colour that is too bright keeps its hue
        return dict(albedo=lin2srgb8(np.clip(c, 0, 1)), normal=(255 * (n * .5 + .5) + .5).astype(np.uint8), rough=(255 * np.clip(rough, .1, 1)).astype(np.uint8))

    NU, NV = 160, 124                                                                    # cells of the mesh round the fruit and from top to bottom

    def skin(self):
        """v of the rows of the mesh, height of the relief at its corners."""
        v = np.linspace(0, 1, self.NV + 1); v = .6 * v + .4 * (.5 - .5 * np.cos(np.pi * v)); V, U = np.meshgrid(v, np.linspace(0, 1, self.NU + 1), indexing="ij"); H = np.concatenate([self.h[:, -4:], self.h, self.h[:, :4]], 1)
        return v, U, V, cv2.remap(H, (U * self.h.shape[1] - .5 + 4).astype(np.float32), (V * self.h.shape[0] - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def mesh_slope(self, su, sv):
        """Slope of the relief round and along the fruit that the mesh with its smooth normals already shows, on the grid of the textures (su, sv = size of a texel, m)."""
        H, W = su.shape; v, _, _, h = self.skin(); gu = (np.roll(h[:, :-1], -1, 1) - np.roll(h[:, :-1], 1, 1)) * self.NU / 2; gu = np.concatenate([gu, gu[:, :1]], 1); gv = np.gradient(h, v, axis=0); x = np.broadcast_to((np.arange(W) + .5) / W * self.NU, (H, W)).astype(np.float32); y = np.broadcast_to(np.interp((np.arange(H) + .5) / H, v, np.arange(self.NV + 1))[:, None], (H, W)).astype(np.float32)
        gu, gv = (cv2.remap(g.astype(np.float32), x, y, cv2.INTER_LINEAR) for g in (gu, gv)); return gu / np.maximum(su * W, 2.5e-5 * W), gv / np.maximum(sv * H, 1e-7 * H)

    def body(self):
        """Skin mesh with the relief, u around, row 0 at the calyx, hanging along -Z."""
        _, U, V, hs = self.skin(); nv, nu = self.NV, self.NU; P = self.base(U, V); e = 1e-3; n = np.cross(self.base(U + e, V) - self.base(U - e, V), self.base(U, np.clip(V + e, 0, 1)) - self.base(U, np.clip(V - e, 0, 1)))
        n[0], n[-1] = [0, 0, 1], [0, 0, -1]; n = unit(n); mid = n[nv // 2]; n[1:-1] *= np.sign((mid * (P[nv // 2] - P[nv // 2].mean(0))).sum(-1).mean()); P = P + n * hs[..., None]; P[0], P[-1] = P[0].mean(0), P[-1].mean(0)
        m = Mesh(P.reshape(-1, 3), grid_faces(nv + 1, nu + 1), np.stack([U, 1 - V], -1).reshape(-1, 2), "tex:" + self.key); t = m.tris()[len(m.f) // 2]; o = np.cross(m.v[t[1]] - m.v[t[0]], m.v[t[2]] - m.v[t[0]]); return m if o @ (m.v[t[0]] - m.v.mean(0)) > 0 else m.flip()


def outward(m, c):
    """Turns the faces of a closed body away from c."""
    t = m.tris(); a = m.v[t]; return m if (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * (a.mean(1) - c)).sum() > 0 else m.flip()


def sepal(L, W, skin, mode, rng, nl=17, nw=9, thick=.00045):
    """Thick cloth sepal along +Y from the stalk, oval with a blunt point, arched across. skin(s) -> (radius, height, slope) of the fruit at the arc length s; mode: "L" lies on the skin, number = angle above the horizontal (deg)."""
    t = np.linspace(0, 1, nl); r, z, sl = skin(t * L); lie = mode == "L"; up = 0 if lie else np.radians(float(mode)); ds = L / (nl - 1)
    if lie:
        phi = np.maximum(sl, -1.25) + rng.uniform(.0, .06) + rng.uniform(-.05, .28) * t ** 2.2
    else:
        phi = up * smooth(-.25, .22, t) + rng.uniform(-.45, .30) * t ** 1.5 * (1 if up > .4 else .6)
    Y = .0009 + np.r_[0, np.cumsum(np.cos(phi[:-1]) * ds)]; Z = z[0] + .0011 + np.r_[0, np.cumsum(np.sin(phi[:-1]) * ds)]
    if up < .9:                                                                          # never below the skin
        s = np.linspace(0, 1.6 * L, 60); R_, Z_, _ = skin(s); k = np.argmax(R_) + 1; Z = np.maximum(Z, np.interp(Y, R_[:k], Z_[:k]) + thick + .00045)
    w = (t + .10) ** .60 * np.clip(1 - t, 0, 1) ** .68; w = np.maximum(w / w.max(), .62 * (1 - t) ** 2); u = np.linspace(-1, 1, nw); edge = 1 + .05 * np.sin(9 * t + rng.uniform(0, 6)) * np.sin(np.pi * t); x = u[None] * (w * edge)[:, None] * W / 2; T = unit(np.stack([np.zeros(nl), np.gradient(Y), np.gradient(Z)], 1)); n = np.stack([np.zeros(nl), -T[:, 2], T[:, 1]], 1)
    k = -.75 / np.maximum(r, .35 * L) if lie else np.full(nl, rng.choice([-1, 1], p=[.7, .3]) * rng.uniform(40, 110)); C = np.stack([np.zeros(nl), Y, Z], 1); tw = rng.normal(0, .20) * t + (rng.choice([-1, 1]) * rng.uniform(.35, .75) * smooth(.05, .45, t) if not lie and up < .7 else 0); mid = -.00022 * np.exp(-(u / .16) ** 2)                                                 # pressed midrib
    off = k[:, None] * x ** 2 + mid[None] * w[:, None] + .0003 * np.sin(6 * t + rng.uniform(0, 6))[:, None] * u[None] ** 2 * np.sin(np.pi * t)[:, None]; X = np.cos(tw)[:, None] * x - np.sin(tw)[:, None] * off; O = np.sin(tw)[:, None] * x + np.cos(tw)[:, None] * off; top = C[:, None] + n[:, None] * O[..., None]; top[..., 0] = X; e = thick * np.sqrt(np.clip(1 - .85 * np.abs(u) ** 3, 0, 1)) * .5; hi, lo = top + n[:, None] * e[None, :, None], top - n[:, None] * e[None, :, None]
    ring = np.concatenate([hi, lo[:, ::-1]], 1); uv = np.stack([np.r_[.5 + .5 * u, .5 + .5 * u[::-1]][None] * np.ones((nl, 1)), np.repeat(t[:, None], 2 * nw, 1)], -1); m = Mesh(ring.reshape(-1, 3), grid_faces(nl, 2 * nw, wrap_v=True), uv.reshape(-1, 2), "leaf:sepal_lab"); return outward(m, m.v.mean(0))


def calyx(fr, sx, sz, rng, spec, free=None):
    """Cloth star on the shoulder of the fruit (stretched by sx, sz): the sepals of spec ("angle,length,width,mode ...", see lab_looks.FRUIT) and the moulded button in the middle. free(mesh) -> depth (m) by which it
    cuts into something else: a sepal that does is made shorter or turned aside until it is free."""
    R = fr.W * sx / 2; g = np.linspace(0, .55, 160); out = []; left = 0.0
    for i, q in enumerate(spec.split()):
        a, l, w, mode = q.split(","); a, l, w = float(a), float(l), float(w); best = None; seed = int(rng.integers(1 << 30))
        for da, f, md in [(0, 1, mode), (0, .88, mode), (10, .94, mode), (-10, .94, mode), (0, .76, mode), (22, .88, mode), (-22, .88, mode), (0, .85, "38"), (0, .64, mode), (36, .8, mode), (-36, .8, mode), (0, .7, "62"), (0, .52, mode)]:
            r1 = np.random.default_rng(seed); th = np.radians(90 + a + da); P = fr.base(np.full(160, th / (2 * np.pi)), g) * [sx, sx, sz]; r = np.hypot(P[:, 0], P[:, 1]); s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(P[:, 2])))]; sl = gaussian_filter(np.arctan2(np.gradient(P[:, 2]), np.maximum(np.gradient(r), 1e-6)), 5, mode="nearest"); skin = lambda x, s=s, r=r, z=P[:, 2], sl=sl: (np.interp(x, s, r), np.interp(x, s, z), np.interp(x, s, sl))
            tall = md != "L" and float(md) >= 60; m = sepal(R * l * .93 * f * r1.uniform(.97, 1.03), R * (.36 if tall else .47) * w * r1.uniform(.95, 1.05), skin, "90" if tall else md, r1)
            if tall:                                                                      # stands beside the stalk, leans to its side and shows its face
                m = m.transform(R=rot([0, 0, 1], r1.normal(0, .35)) @ rot([0, 1, 0], np.radians(90 - float(md)) * np.sign(np.cos(th) + 1e-9)), t=np.array([np.cos(th), np.sin(th), 0]) * .26 * R)
            else:
                m = m.transform(R=rot([0, 0, 1], th - np.pi / 2))
            c = free(m) if free else 0.0
            if best is None or c < best[0] - 1e-5:
                best = (c, m)
            if c < 1.2e-4:
                break
        left = max(left, best[0]); out.append(best[1])
    D, T = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 2 * np.pi, 21), indexing="ij"); rb = R * .30; z0 = float(fr.base(np.zeros(1), np.zeros(1))[0, 2] * sz); zz = z0 + .0012 + .0011 * (1 - D ** 2) - .0009 * D ** 6; m = Mesh(np.stack([rb * D * np.cos(T), rb * D * np.sin(T), zz], -1).reshape(-1, 3), grid_faces(7, 21), np.stack([.3 + .4 * T / 6.28, .02 + .05 * D], -1).reshape(-1, 2), "leaf:sepal_lab"); out.append(outward(m, np.array([0, 0, z0 - .01]))); return out, left


def random_sepals(rng):
    """Sepals of a fruit whose calyx cannot be read in the photo (layout a)."""
    n = int(rng.integers(7, 9)); a0 = rng.uniform(0, 360); return " ".join(f"{a0 + 360 * (i + rng.normal(0, .12)) / n:.0f},{rng.uniform(.9, 1.4):.2f},{rng.uniform(.85, 1.35):.2f},{'L' if rng.random() < .78 else int(rng.choice([8, 16, 45, 75], p=[.4, .3, .2, .1]))}" for i in range(n))


def sepal_cloth(seed=3, res=512):
    rng = np.random.default_rng(seed); y, x = np.meshgrid(np.linspace(1, 0, res), np.linspace(-1, 1, res), indexing="ij"); N = lambda c, o=3: value_noise((res, res), c, rng, o); v = np.exp(-(x / .05) ** 2)
    c = mix(srgb2lin((166, 182, 122)) * np.ones((res, res, 3), np.float32), srgb2lin((96, 114, 82)), smooth(.08, .40, y + .04 * N(6))); c = mix(c, srgb2lin((62, 80, 55)), .75 * smooth(.35, .95, y + .12 * N(5))); c = mix(c, srgb2lin((134, 154, 114)), .28 * smooth(.2, 1.0, N(9)) + .12 * v); c = c * (1 + .09 * N(150, 2))[..., None]
    return dict(albedo=lin2srgb8(c), normal=normal_map((.00004 * N(60, 2) - .0001 * v)[::-1], .012 / res)[::-1], rough=(255 * np.clip(.74 + .05 * N(20), 0, 1)).astype(np.uint8))


# ---- flower and buds ----------------------------------------------------------------------------------
def flower(seed, R, a0=0.0, cup=.5):
    """Fabric flower facing +Z, stalk at the origin: five broad round petals that overlap to a shallow cup, first one in the direction a0 (rad), a small yellow-green button and a loose tuft of stamens."""
    rng = np.random.default_rng(seed); out = []; nl, nw = 24, 27; u = np.linspace(-1, 1, nw); lay = np.roll([(1, 1), (-1, -1), (1, 1), (-1, -1), (1, -1)], int(rng.integers(5)), 0)     # side that lies over (1) or under (-1) the next petal
    for i in range(5):
        L = R * rng.uniform(.98, 1.08); W = L * rng.uniform(.92, 1.06); t = np.sin(np.linspace(0, np.pi / 2, nl)); w = np.sqrt(np.clip(1 - ((t - .56) / np.where(t > .56, .44, .66)) ** 2, 0, 1)) ** .9; ph = cup + rng.normal(0, .07) + rng.uniform(-.35, .15) * t; y = np.r_[0, np.cumsum(np.cos(ph[:-1]) * np.diff(t))] * L; z = np.r_[0, np.cumsum(np.sin(ph[:-1]) * np.diff(t))] * L
        x = u[None] * w[:, None] * W / 2; b = x ** 2 * rng.uniform(4, 12) + R * (.075 * np.where(u > 0, lay[i][0], lay[i][1]) * np.abs(u) ** 1.2)[None] * np.sin(np.pi * np.clip(t, 0, 1) ** .8)[:, None] + R * .07 * curve_noise(nw, 3, rng)[None] * t[:, None] ** 2 + R * (.020 * np.cos(u * rng.uniform(7, 10) + rng.uniform(0, 6)) + .010 * np.cos(u * rng.uniform(13, 18) + rng.uniform(0, 6)))[None] * np.sin(np.pi * t)[:, None]; V = np.stack([x, y[:, None] - b * np.sin(ph)[:, None], z[:, None] + b * np.cos(ph)[:, None]], -1); m = Mesh(V.reshape(-1, 3), grid_faces(nl, nw)[:, ::-1], np.stack([.5 + .5 * u[None] * w[:, None], np.repeat(t[:, None], nw, 1)], -1).reshape(-1, 2), "leaf:petal_lab"); a = a0 - np.pi / 2 + 2 * np.pi * i / 5
        out.append(m.transform(R=rot([0, 0, 1], a + rng.normal(0, .07)), t=[0, 0, .0016]).transform(t=rot([0, 0, 1], a) @ np.array([0, .0008, 0])))
    s = R * .10; U, Q = np.meshgrid(np.linspace(0, 1.6, 8), np.linspace(0, 2 * np.pi, 15), indexing="ij"); out.append(outward(Mesh((np.stack([np.sin(U) * np.cos(Q), np.sin(U) * np.sin(Q), np.cos(U)], -1) * s * [1.3, 1.3, 1]).reshape(-1, 3) + [0, 0, .002], grid_faces(8, 15), None, "pistil_lab"), np.array([0, 0, .001]))); e = R / .0145
    for j in range(int(rng.integers(38, 48))):                                            # stamens: some short ones over the button, longer ones in bunches round it
        a = rng.uniform(0, 6.28) if j % 3 else a0 + rng.normal(0, .5); q = np.sqrt(rng.random()) * 1.15; d = np.array([np.cos(a), np.sin(a), 0]); l = R * rng.uniform(.14, .40) * (.5 + .6 * q); p0 = d * s * q * .9 + [0, 0, .002 + s * .6 * (1 - q * .6)]; p1 = p0 + d * l * rng.uniform(.3, 1.0) * q + np.array([0, 0, l * rng.uniform(.35, .85)]) + rng.normal(0, .0005, 3); out.append(tube(np.stack([p0, .5 * (p0 + p1) + rng.normal(0, .0003, 3), p1]), .00017, 5, "filament_lab")); k = e * rng.uniform(.55, 1.0)
        m = tube(np.array([[0, 0, -.0009], [0, 0, -.0005], [0, 0, 0], [0, 0, .0005], [0, 0, .0009]]) * k, np.array([.0002, .00048, .00055, .00045, .0002]) * k, 6, "anther_lab"); f = unit(d * .8 + rng.normal(0, .8, 3)); X = unit(np.cross(f, [.3, .2, 1.0])); out.append(m.transform(R=np.stack([X, np.cross(f, X), f], 1), t=p1))
    for i in range(5):                                                                    # sepals behind the petals
        t = np.linspace(0, 1, 9); L = R * rng.uniform(.55, .72); m = SF.blade(L, L * .46, nl=9, nw=5, curl=(0, rng.uniform(-.9, .1)), fold=.10, rng=rng, base_w=.5); m.mat = "leaf:sepal_lab"; out.append(m.transform(R=rot([0, 0, 1], a0 + 2 * np.pi * (i + .5) / 5) @ rot([1, 0, 0], cup - .30), t=[0, 0, -.0004]))
    m = tube(np.array([[0, 0, -.0016], [0, 0, 0], [0, 0, .0014], [0, 0, .0022]]), np.array([.0010, .0016, .0021, .0012]), 12, "leaf:sepal_lab"); m.uv[:, 1] = .12; out.append(m); return out


def bud(seed, r, e=1.1, loose=.25, tone=1.0, ball=1.0):
    """Closed bud along +Z, stalk at the origin: pale green ball (height / width = e), five or six pointed sepals folded over it, the share `loose` of them standing off. tone, ball: lightness of the sepals and of the ball."""
    rng = np.random.default_rng(seed); U, T = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 25), indexing="ij"); flute = 1 + .03 * np.cos(5 * T + 1.2 * U); sk, sm = f"budskin{int(round(ball * 100))}_lab", f"leaf:sepal_lab@{int(round(tone * 100))}"
    b = Mesh((np.stack([np.sin(U) * np.cos(T) * flute, np.sin(U) * np.sin(T) * flute, e * (1 - np.cos(U))], -1) * r).reshape(-1, 3), grid_faces(17, 25), np.stack([T / 6.283, U / np.pi], -1).reshape(-1, 2), sk); out = [outward(b, np.array([0, 0, r * e]))]; a0 = rng.uniform(0, 6.28); n = int(rng.integers(5, 7)); off = rng.permutation(n) < round(loose * n)
    for i in range(n):
        th = a0 + 2 * np.pi * (i + rng.normal(0, .07)) / n; q1 = np.pi * rng.uniform(.52, .80); nl, nw = 12, 7; t = np.linspace(0, 1, nl); w = np.clip(1 - t, 0, 1) ** .7 * (t + .25) ** .5; w /= w.max(); u = np.linspace(-1, 1, nw); q = .10 + (q1 - .10) * t; lift = 1.035 + .035 * np.cos(u * 1.5)[None] + (rng.uniform(.25, .42) if off[i] else .05) * smooth(.40, 1.0, t)[:, None]
        a = th + u[None] * w[:, None] * np.pi / n * 1.04 / np.maximum(np.sin(q)[:, None], .45); sq, cq = np.sin(q)[:, None], np.cos(q)[:, None]; V = np.stack([sq * np.cos(a) * lift, sq * np.sin(a) * lift, e * (1 - cq) - (lift - 1) * cq], -1) * r
        m = Mesh(V.reshape(-1, 3), grid_faces(nl, nw), np.stack([.5 + .5 * u[None] * w[:, None], np.repeat(.15 + .85 * t[:, None], nw, 1)], -1).reshape(-1, 2), sm); out.append(outward(m, np.array([0, 0, r * e])))
    m = tube(np.array([[0, 0, -.0010], [0, 0, -.0004], [0, 0, .0005], [0, 0, .0012]]) * (r / .0045), np.array([.0009, .0011, .0015, .0012]) * (r / .0045), 12, sm); m.uv[:, 1] = .35; out.append(m); return out


def petal_cloth(seed=5, res=512):
    T = SF.petal_textures(seed, res); rng = np.random.default_rng(seed); y, x = np.meshgrid(np.linspace(1, 0, res), np.linspace(-1, 1, res), indexing="ij"); N = lambda c, o=3: value_noise((res, res), c, rng, o)
    c = srgb2lin((250, 250, 248)) * np.ones((res, res, 3), np.float32); c = mix(c, srgb2lin((222, 228, 196)), .6 * smooth(.26, .0, y + .05 * N(6))); c = c * (1 + .015 * N(160, 2))[..., None]; h = 3e-5 * N(8) + 6e-6 * N(150, 1) - 5e-5 * np.exp(-(x / .06) ** 2) * (1 - y)
    T.update(top=lin2srgb8(np.clip(c, 0, 1)), bottom=lin2srgb8(np.clip(c * .98, 0, 1)), normal=normal_map(h[::-1], .015 / res)[::-1], trans=lin2srgb8(np.clip(c, 0, 1))); return T


# ---- wire -----------------------------------------------------------------------------------------------
WIRES = [((38, 58, 30), (22, 36, 19), (76, 100, 54)), ((56, 80, 42), (32, 50, 27), (106, 132, 78)), ((86, 112, 60), (50, 72, 38), (148, 168, 108)), ((102, 126, 68), (58, 82, 42), (168, 184, 122)), ((158, 168, 104), (120, 134, 76), (196, 202, 148))]   # coating, grooves, worn ridges: 0 dark, 1 shaded, 2 and 3 light olive, 4 pale joint of the big leaf
TILE = .012                                                                             # m of wire per texture height


def wire(i, res=(1024, 256)):
    """Glossy tape wound round the wire: diagonal grooves, long streaks along it, the edge of the tape worn light. Seamless."""
    H, W = res; rng = np.random.default_rng(50 + i); v, u = np.meshgrid(np.arange(H) / H, np.arange(W) / W, indexing="ij"); base, dark, light = (srgb2lin(c) for c in WIRES[i]); N = lambda c, o=3: value_noise((H, W), c, rng, o, wrap=True)

    def streak(cu, cv):
        g = rng.uniform(-1, 1, (cv, cu)).astype(np.float32); g = np.pad(g, 2, mode="wrap"); return cv2.resize(g, ((cu + 4) * W // cu, (cv + 4) * H // cv), interpolation=cv2.INTER_CUBIC)[2 * H // cv:][:H, 2 * W // cu:2 * W // cu + W]
    q = u * 1 + v * 4 + .06 * N(6, 2); s = np.abs((q % 1.0) - .5) * 2; fib = np.sin(2 * np.pi * (u * 6 - v * 9) + 1.5 * N(5, 2)); st = streak(16, 4)
    c = mix(base * np.ones((H, W, 3), np.float32), dark, .22 * smooth(.86, 1.0, s) * smooth(-.4, .6, streak(4, 6)) + .25 * smooth(.1, .9, streak(8, 3))); c = mix(c, light, .16 * smooth(.70, .82, s) * smooth(.92, .84, s) * smooth(-.1, .8, streak(4, 6)) + .30 * smooth(.2, .9, st)); c = c * (1 + .06 * fib + .05 * N(60, 2))[..., None]
    h = 1.6e-5 * (1 - s ** 6) + 5e-6 * fib + 7e-6 * st; px = TILE / H; gy = np.gradient(h, px, axis=0); gx = np.gradient(h, .0065 / W, axis=1); n = np.stack([-gx, gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return dict(albedo=lin2srgb8(c), normal=(255 * (n * .5 + .5) + .5).astype(np.uint8), rough=(255 * np.clip(.50 + .10 * smooth(.6, 1, s) + .05 * N(30, 2), .1, 1)).astype(np.uint8))


# ---- bank -----------------------------------------------------------------------------------------------
def save_tex(d, key, T):
    """Files are replaced by rename: a renderer that reads the old ones is not disturbed."""
    for k, v in T.items():
        f = f"{d}/{key}_{k}." + ("png" if k == "normal" else "jpg"); im = v[..., ::-1] if v.ndim == 3 else v; im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if k in ("rough", "trans") and im.shape[0] >= 1500 else im; t = f"{d}/new{os.getpid()}_{key}_{k}{f[-4:]}"; cv2.imwrite(t, im, [cv2.IMWRITE_JPEG_QUALITY, 94] if f.endswith("jpg") else []); os.replace(t, f)


def _job(a):
    d, what, k, i, res = a
    if what == "hero":
        lf = hero(k); lf.key = f"fabric_{k[0]}_{k[1]}".replace(":", "_"); save_tex(d, lf.key, fabric_textures(lf, res * 3 // 8 if k in A_LEAF else res if k[0] in ("l06", "l03") else res * 3 // 4, lf.seed)); return what, k, lf
    if what == "leaf":
        s = 7000 + 31 * i + dict(terminal=0, left=400, right=800)[k]; r = np.random.default_rng(s); lf = FabricLeaflet(s, .078, random_outline(r, k), np.array([[r.normal(0, .015), .35], [r.normal(0, .02), .7]]), k); lf.key = f"fabric_{k}{i}"; lf.look = dict(tone=1.0, light=r.uniform(-.3, .5)); lf.pale = [(r.uniform(-.25, .25) * .078, r.uniform(.25, .7) * .078, .012, .016, r.uniform(.15, .4), np.array([1.0, 0]), np.array([0, 1.0])) for _ in range(2)]; save_tex(d, lf.key, fabric_textures(lf, res * 3 // 4, s)); return what, k, lf
    if what == "fruit":
        f = Moulded(k, *i); save_tex(d, f.key, f.maps(res // 2)); return what, k, f
    if what == "look":                                                                   # a skin of its own on the form of another fruit; the relief stays the same
        f = Moulded(*i); L = K.LOOKS_A[k]; f.D = {**f.D, "grade": None, **L, **({"own": True} if "edge" in L or "pink" in L else {})}; save_tex(d, look_key(k), f.maps(res // 2)); return what, k, None
    save_tex(d, k, wire(i) if what == "wire" else sepal_cloth() if k == "sepal_lab" else petal_cloth()); return what, k, None


def look_key(k): return f"fruit_{dict(r='ripe', t='turning', g='unripe')[k[1][0]]}_a_{k[0]}{k[1]}"


def _guard():
    """A worker that asks for too much memory gets a MemoryError instead of filling the whole (shared) computer."""
    cv2.setNumThreads(2); resource.setrlimit(resource.RLIMIT_AS, (8 * 10 ** 9,) * 2)


def build(d, res=2048, workers=4, only=None):
    """Textures and shapes. only: names of leaflets or fruits to make again, the rest is taken from the bank on the disk."""
    os.makedirs(d, exist_ok=True); F = [((sp["name"], f[0]), (f[1], sp["branches"][f[5]][1][-1][2])) for sp in S.SPRAYS["b"] for f in sp["fruits"]]
    jobs = [(d, "hero", k, 0, res) for k in [*K.LEAF, *A_LEAF]] + [(d, "leaf", k, i, res) for k, n in N_LEAF.items() for i in range(n)] + [(d, "fruit", k, i, res) for k, i in F] + [(d, "look", k, (u, *dict(F)[u]), res) for k in K.LOOKS_A for u in [K.LIKE[k[0]][k[1]]]] + [(d, "wire", f"wire{i}", i, 0) for i in range(N_WIRE)] + [(d, "cloth", k, 0, 0) for k in ("sepal_lab", "petal_lab")]; B = dict(leaf={}, fruit={}, hero={})
    if only:
        B = load(d); jobs = [j for j in jobs if j[1] in only or j[1] == "look" and "fruit" in only or str(j[2]) in only or (isinstance(j[2], tuple) and f"{j[2][0]}_{j[2][1]}" in only)]
    with ProcessPoolExecutor(workers, initializer=_guard) as ex:
        for (_, _, _, i, _), (what, k, o) in zip(jobs, ex.map(_job, jobs)):
            if what == "leaf":
                B[what].setdefault(k, {})[i] = o
            elif o is not None:
                B[what][k] = o
    pickle.dump(B, open(f"{d}/bank_new.pkl", "wb")); os.replace(f"{d}/bank_new.pkl", f"{d}/bank.pkl"); return B


def load(d):
    return pickle.load(open(f"{d}/bank.pkl", "rb"))


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2048)
