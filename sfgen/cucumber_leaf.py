"""Cucumber leaf: one simple palmate blade (geometry LOD 0/1/2) and matching 2K textures from ONE vein skeleton, petiole, bank.

Flat frame: end of the petiole = origin, blade plane +X/+Y, middle lobe along +Y, normal +Z (upper side). Metres.
Skeleton: 7 main veins from the petiole point, traced side veins that end at the margin or on another vein, and three nested levels of
Voronoi cells that are confined to the fields between the traced veins (tertiary ladder, quaternary, finest areoles).
Relief, colours, chlorosis patches and mesh vertices are all functions of that skeleton, so mesh and textures always agree.

  leaf = CucumberLeaf(seed, W=0.20); m = leaf.mesh(natural_shape("mature", seed), lod=0); T = textures(leaf, 2048, "mature", seed)
  meshes, info = leaf_organ(leaf, seed, "mature")        petiole starts at the origin, leaves to +Y, gravity is -Z
  bank = build_leaf_bank("out/cucumber/textures"); bank = load_leaf_bank("out/cucumber/textures")      dict age -> [CucumberLeaf]
"""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import Delaunay, cKDTree

from .meshkit import Mesh, bezier, curve_frames, curve_noise, hairs, rot, tube, unit, value_noise
from .strawberry_leaf import lin2srgb8, mix, normal_map, smooth, srgb2lin

PETIOLE_TILE = 0.06                 # metres per repeat along the stalk, ridges at u = k / 5: same convention as cucumber_parts.petiole
AGES = ("mature", "young", "old", "dead")
LOD_VERTS = {0: 47000, 1: 4150, 2: 660}


def sat(x):
    return 1 - np.exp(-np.maximum(x, 0))


def pillow(e, R):
    """Parabolic dome over the distance to the cell border: steep at the vein, flat in the middle."""
    t = np.clip(e / R, 0, 1); return t * (2 - t)


def polar(deg, r):
    a = np.radians(deg); return np.array([np.sin(a) * r, np.cos(a) * r])


def arclen(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def resample(P, n=None, step=None):
    s = arclen(P); n = n or max(2, int(np.ceil(s[-1] / step)) + 1); u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, P[:, k]) for k in range(P.shape[1])], 1)


def darts(P, cell, rng, keep_first=0, lab=None):
    """Poisson-disc thinning; the first `keep_first` candidates win against the rest. Points with different labels ignore each other. cell: scalar or one per point."""
    cell = np.broadcast_to(cell, len(P))
    Q = P if lab is None else np.concatenate([P, lab[:, None] * 10.0], 1)
    tree = cKDTree(Q); alive = np.ones(len(P), bool); keep = []; order = np.concatenate([rng.permutation(keep_first), keep_first + rng.permutation(len(P) - keep_first)])
    for i in order:
        if alive[i]:
            keep.append(i); alive[tree.query_ball_point(Q[i], cell[i] * rng.uniform(0.82, 1.1))] = False
    return np.array(keep, int)


class CucumberLeaf:
    def __init__(self, seed, W=0.20, sinus=None, lobing=None, tooth_pitch=None):
        """sinus: half gap of the basal sinus in units of W; lobing: 0 (almost round) .. 1 (clearly 5-angled)."""
        self.seed = int(seed); self.W = float(W); self.key = f"cuc{seed}"; self.layouts = {}
        rng = np.random.default_rng(seed)
        self.k = (self.W / 0.20) ** 0.7                                          # vein widths and cells grow slower than the blade
        self.quilt = np.random.default_rng(seed + 1).uniform(.75, 1.25); self._outline(rng, sinus, lobing, tooth_pitch); self._veins(rng); self._regions(); self._cells(rng)

    # ---- outline -----------------------------------------------------------------------------------------------------------
    def _outline(self, rng, sinus, lobing, pitch):
        W = self.W; lob = rng.uniform(0.18, 0.75) if lobing is None else lobing; gap = rng.uniform(0.000, 0.042) if sinus is None else sinus
        A = rng.uniform(0.62, 0.76); a1, r1 = rng.uniform(42, 53), rng.uniform(0.54, 0.62); a2, r2 = rng.uniform(82, 100), rng.uniform(0.49, 0.54); a3, r3 = rng.uniform(122, 138), rng.uniform(0.35, 0.41)
        parts, tipi = [], []; self.lobe = {}
        for sg in (1, -1):
            j = lambda s: rng.normal(0, s)
            ap = np.array([0.0, A]); T1, T2, T3 = polar(a1 + j(2.5), r1 * (1 + j(.045))), polar(a2 + j(4), r2 * (1 + j(.045))), polar(a3 + j(4), r3 * (1 + j(.07)))
            dip = lambda P, Q, w, depth: (P * (1 - w) + Q * w) * (1 - depth)
            S1, S2, S3 = dip(ap, T1, rng.uniform(.50, .62), lob * rng.uniform(.10, .20)), dip(T1, T2, rng.uniform(.4, .6), lob * rng.uniform(.03, .11)), dip(T2, T3, .5, lob * rng.uniform(-.02, .05))
            g = gap * rng.uniform(0.7, 1.3); base = [np.array([0.0, 0.0]), np.array([0.016, -0.012]), np.array([0.020 + 0.3 * g, -0.050]), np.array([g + 0.008, -0.125]), np.array([0.045 + 1.2 * g, -0.195 - j(.01)]), np.array([0.125 + g, -0.245 + j(.012)])]
            ctrl = base + [T3, S3, T2, S2, T1, S1, ap]; bul = [0] * 5 + [.05, .05, .05, .06, .055, .06, .07 * rng.uniform(.6, 1.4)]
            tips = {6, 8, 10, 12}; pts = [ctrl[0][None]]; idx = {}
            for k in range(1, len(ctrl)):
                P, Q = ctrl[k - 1], ctrl[k]; n = max(6, int(np.linalg.norm(Q - P) / 0.0015)); t = np.linspace(0, 1, n + 1)[1:, None]; d = Q - P
                nn = np.array([d[1], -d[0]]); pts.append(P + d * t + nn * bul[k - 1] * 4 * t * (1 - t) * 0.6)
                if k in tips:
                    idx[k] = sum(len(p) for p in pts) - 1
            P = np.concatenate(pts); s = arclen(P); sig = lambda w: max(1, w / (s[-1] / len(s)))
            u = np.linspace(0, s[-1], len(s)); P = np.stack([np.interp(u, s, P[:, k]) for k in (0, 1)], 1); ti = [s[i] for i in idx.values()]
            from scipy.ndimage import gaussian_filter1d as gf
            pad = np.concatenate([P[:1] * 1, P]); soft = gf(P, sig(0.026), axis=0, mode="nearest"); hard = gf(P, sig(0.009), axis=0, mode="nearest")
            w = np.zeros(len(P))
            for x in ti:
                w = np.maximum(w, np.exp(-((u - x) / 0.055) ** 2))
            w = np.maximum(w, smooth(0.30, 0.10, u))[:, None]; P = soft * (1 - w) + hard * w
            P = P + curve_noise(len(P), 11, rng)[:, None] * 0.0075 * np.stack([np.gradient(P[:, 1]), -np.gradient(P[:, 0])], 1) / max(1e-9, np.linalg.norm(np.gradient(P, axis=0), axis=1).mean()) * smooth(.1, .3, u)[:, None]
            P[0] = 0; P[-1] = ap - np.array([0, 0.004]); P[:, 0] = np.maximum(P[:, 0], 0.0012 * smooth(0, .01, u) + 0); P[-1, 0] = 0
            P[:, 0] *= sg; self.lobe[sg] = [T * np.array([sg, 1.0]) for T in (T1, T2, T3)]; parts.append((P, u, ti))
        ext = parts[0][0][:, 0].max() - parts[1][0][:, 0].min(); f = W / ext; self.apex = np.array([0.0, A]) * f; self.L = float(self.apex[1])
        self.lobe = {sg: [T * f for T in v] for sg, v in self.lobe.items()}; out, bare = [], []; pitch = pitch or rng.uniform(0.026, 0.040); self.teeth = []
        for (P, u, ti), sg in zip(parts, (1, -1)):
            P = P * f; s = arclen(P); S = s[-1]; ti = [np.interp(x, u, s) for x in ti]; n = int(S / 0.00022); q = np.linspace(0, S, n); P = np.stack([np.interp(q, s, P[:, k]) for k in (0, 1)], 1)
            T = unit(np.gradient(P, axis=0)); N = np.stack([sg * T[:, 1], -sg * T[:, 0]], 1); wa = smooth(S - .012 * W, S, q)[:, None]; N = unit(N * (1 - wa) + np.array([0, 1.0]) * wa * 1.5); T = T * (1 - wa)
            anchors = [0.17 * W * rng.uniform(.9, 1.2)] + ti; pk, hh = [], []
            for a, b in zip(anchors[:-1], anchors[1:]):
                m = max(1, int(round((b - a) / (pitch * W)))); w = np.exp(rng.normal(0, .38, m)); x = a + (b - a) * np.cumsum(w) / w.sum(); pk += list(x); h = np.clip(.17 * np.exp(rng.normal(0, .42, m)), .05, .40); h[-1] = rng.uniform(0.26, 0.40); hh += list(h)
            pk, hh = np.array(pk), np.array(hh); lo = np.concatenate([[anchors[0]], pk[:-1]]); frac = rng.uniform(0.62, 0.80, len(pk)); d = np.zeros(n); lean = np.zeros(n)
            notch = np.concatenate([lo[:1], lo[1:] + (pk[1:] - lo[1:]) * (1 - frac[1:])]); end = np.concatenate([notch[1:], [S + 1e-6]])
            i = np.clip(np.searchsorted(notch, q, side="right") - 1, 0, len(pk) - 1); on = q >= notch[0]; a, b, c = notch[i], pk[i], end[i]; up = np.clip((q - a) / (b - a), 0, 1); dn = np.clip((c - q) / np.maximum(c - b, 1e-6), 0, 1)
            wd = np.where(i == len(pk) - 1, (b - a) * 1.2, c - a); wd = np.minimum(wd, 0.012 * (W / .2)); prof = np.where(q <= b, 0.35 * up + 0.65 * up ** 2.6, dn ** 1.9)
            muc = 0.00042 * (W / .2) ** .4 * rng.uniform(.6, 1.5, len(pk)); d = on * (hh[i] * wd * prof + muc[i] * np.exp(-((q - b) / (0.00030 * self.k)) ** 2)); d += 0.00010 * curve_noise(n, 160, rng) * smooth(.05 * W, .15 * W, q)
            Q = P + N * d[:, None] + T * (0.30 * d)[:, None]; tip = Q[np.clip(np.searchsorted(q, pk), 0, n - 1)]; self.teeth.append(tip)
            out.append(Q if sg > 0 else Q[::-1]); bare.append(P if sg > 0 else P[::-1])
        self.teeth = np.concatenate(self.teeth); self.out = np.concatenate([out[0], out[1][1:-1]]); self.bare = np.concatenate([bare[0], bare[1][1:-1]])
        lo, hi = self.out.min(0), self.out.max(0); self.S = 1.05 * max(2 * np.abs(self.out[:, 0]).max(), hi[1] - lo[1]); self.v0 = 0.5 - 0.5 * (hi[1] + lo[1]) / self.S
        from shapely.geometry import Polygon
        self.area = abs(Polygon(self.out).area)

    def uv(self, P):
        return np.stack([0.5 + P[..., 0] / self.S, self.v0 + P[..., 1] / self.S], -1)

    def grid(self, res):
        """Flat coordinates of the pixel centres, row 0 = smallest y (flip before saving)."""
        g = (np.arange(res) + 0.5) / res; return np.meshgrid((g - 0.5) * self.S, (g - self.v0) * self.S)

    def mask(self, res, P=None):
        m = np.zeros((res, res), np.uint8); cv2.fillPoly(m, [np.round((self.uv(self.out if P is None else P) * res - 0.5) * 16).astype(np.int32)], 255, shift=4); return m

    def _sample(self, img, P):
        r = img.shape[0]; c = self.uv(P) * r - 0.5; return map_coordinates(img, [c[..., 1], c[..., 0]], order=1, mode="nearest")

    # ---- veins ---------------------------------------------------------------------------------------------------------------
    def _veins(self, rng):
        W = self.W; res = 420; m = self.mask(res, self.bare) > 0; px = self.S / res; self.sdf = (distance_transform_edt(m) - distance_transform_edt(~m)).astype(np.float32) * px
        self.veins = []; k = self.k * 1e-3
        kink = lambda P, a: P + (np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, 8), np.concatenate([[0], rng.normal(0, a, 6), [0]]))[:, None] * np.stack([P[-1][1] - P[0][1], -(P[-1][0] - P[0][0])]) / np.linalg.norm(P[-1] - P[0]) * W)

        def add(P, order, w0, w1, parent=-1, margin=True):
            self.veins.append(dict(P=resample(P, step=0.0022 * W / .2), order=order, w0=w0, w1=w1, parent=parent, margin=margin)); return len(self.veins) - 1
        z3 = lambda p: np.asarray(p, float); ap = self.apex; mid = add(kink(bezier([0, 0], ap * .35 + [rng.normal(0, .008) * W, 0], ap * .7 + [rng.normal(0, .012) * W, 0], ap, 40), .0035), 1, .80 * k, .16 * k); prim = {("m", 0): mid}
        for sg in (1, -1):
            T1, T2, T3 = self.lobe[sg]; ang = lambda T: np.degrees(np.arctan2(T[0] * sg, T[1])); dr = lambda a, r: polar(a, r) * np.array([sg, 1])
            a, r = ang(T1), np.linalg.norm(T1); prim[("u", sg)] = add(kink(bezier([0, 0], dr(a * rng.uniform(.80, .95), .35 * r), T1 - dr(a - rng.uniform(2, 10), .3 * r), T1, 40), .004), 1, .68 * k, .15 * k)
            a, r = ang(T2), np.linalg.norm(T2); P = kink(bezier([0, 0], dr(a * rng.uniform(.84, .98), .35 * r), T2 - dr(a - rng.uniform(4, 14), .3 * r), T2, 40), .004); prim[("l", sg)] = lo = add(P, 1, .62 * k, .14 * k)
            q = self.veins[lo]["P"]; j = int(np.interp(rng.uniform(.045, .085) * W, arclen(q), np.arange(len(q)))); b = q[j]; r = np.linalg.norm(T3 - b); a3 = ang(T3)
            prim[("b", sg)] = add(kink(bezier(b, b + dr(a + rng.uniform(20, 32), .3 * r), T3 - dr(a3 - 6, .3 * r), T3, 30), .004), 1, .48 * k, .13 * k, lo)
        for (kind, sg), i in list(prim.items()):
            stations = {"m": [(t, s) for s in (1, -1) for t in np.arange(rng.uniform(.20, .28), .93, rng.uniform(.125, .165))],
                        "u": [(t, 1) for t in np.arange(rng.uniform(.22, .32), .92, .19)] + [(t, -1) for t in np.arange(rng.uniform(.36, .46), .92, .21)],
                        "l": [(t, 1) for t in np.arange(rng.uniform(.42, .50), .92, .20)] + [(t, -1) for t in np.arange(rng.uniform(.30, .42), .92, .22)],
                        "b": [(t, 1) for t in np.arange(rng.uniform(.25, .35), .9, .22)] + [(t, -1) for t in np.arange(rng.uniform(.40, .5), .9, .25)]}[kind]
            for t, side in sorted(stations):
                self._branch(rng, i, float(np.clip(t + rng.normal(0, .018), .05, .95)), side * (sg if sg else 1), rng.uniform(50, 64), 2, k)
        for i in [i for i, v in enumerate(self.veins) if v["order"] == 2 and arclen(v["P"])[-1] > .26 * W]:
            for t, side in ((rng.uniform(.30, .5), 1), (rng.uniform(.5, .75), -1)):
                self._branch(rng, i, t, side if rng.random() < .8 else -side, rng.uniform(38, 50), 3, k)
        X, Y = self.grid(res)                                                     # fill the widest empty fields until no hole is left
        for _ in range(70):
            im = np.ones((res, res), np.uint8)
            for v in self.veins:
                cv2.polylines(im, [np.round((self.uv(v["P"]) * res - .5) * 16).astype(np.int32)], False, 0, 1, cv2.LINE_8, 4)
            D = np.minimum(cv2.distanceTransform(im, cv2.DIST_L2, 5) * px, np.maximum(self.sdf, 0) * 1.6); iy, ix = np.unravel_index(D.argmax(), D.shape)
            if D[iy, ix] < .048 * W:
                break
            H = np.array([X[iy, ix], Y[iy, ix]]); T, own, ii = self._tree(); d, n = T.query(H); vi, pi = own[n], ii[n]; P = self.veins[vi]["P"]; back = int(d * rng.uniform(.45, .9) / max(1e-6, np.linalg.norm(P[1] - P[0]))); p0 = P[max(0, pi - back)]
            self._trace(rng, p0, unit(H - p0), 3, .26 * k, vi, turn=0.0)

    def _tree(self):
        P = np.concatenate([v["P"] for v in self.veins]); own = np.concatenate([np.full(len(v["P"]), i) for i, v in enumerate(self.veins)]); ii = np.concatenate([np.arange(len(v["P"])) for v in self.veins]); return cKDTree(P), own, ii

    def _branch(self, rng, i, t, side, ang, order, k):
        P = self.veins[i]["P"]; j = int(t * (len(P) - 1)); j = min(max(j, 1), len(P) - 2); T = unit(P[j + 1] - P[j - 1]); a = np.radians(ang) * side; d = np.array([T[0] * np.cos(a) + T[1] * np.sin(a), -T[0] * np.sin(a) + T[1] * np.cos(a)])
        s = arclen(P)[-1] / self.W; self._trace(rng, P[j], d, order, {2: .40, 3: .26}[order] * k * np.clip((1 - t) * s * 2.6, .55, 1.1), i, turn=-side * (rng.uniform(1.5, 3.6) if order == 2 else rng.uniform(-.2, 1.9)))

    def _trace(self, rng, p0, d, order, w0, parent, turn):
        """Grow a vein until it meets the margin or another vein. turn: curvature in rad per W."""
        W = self.W; h = .007 * W; T, own, ii = self._tree(); P = [np.asarray(p0, float)]; d = unit(np.asarray(d, float)); wob = curve_noise(200, 14, rng) * 1.6; margin = False
        for n in range(1, 190):
            a = (turn * np.exp(-n / 26) + wob[n]) * h / W; d = np.array([d[0] * np.cos(a) + d[1] * np.sin(a), -d[0] * np.sin(a) + d[1] * np.cos(a)]); q = P[-1] + d * h
            dd, m = T.query(q)
            if n > 3 and dd < .055 * W and own[m] != parent:                        # keep away from neighbours, then join them
                g = unit(q - T.data[m]); c = d.dot(g); d = unit(d + g * .10 * np.clip(-c, 0, 1) * (1 if dd > .02 * W else 0)); q = P[-1] + d * h
            if self._sample(self.sdf, q[None])[0] < 0:
                P.append(q); margin = True; break
            if n > 5 and dd < 1.15 * h:
                P.append(T.data[m]); break
            P.append(q)
        P = np.array(P); L = arclen(P)[-1]
        if L < .035 * W:
            return
        near, _ = T.query(resample(P, 9)[2:-2])                                       # reject double lines
        if np.median(near) < .010 * W:
            return
        self.veins.append(dict(P=resample(P, step=.0022 * W / .2), order=order, w0=w0, w1=max(.32 * w0, 7e-5), parent=parent, margin=margin))

    def _regions(self, res=1024):
        """Fields between the traced veins (label image) and a dense point set on all veins with normal, half width and order."""
        W = self.W; m = cv2.dilate(self.mask(res), np.ones((3, 3), np.uint8), iterations=int(.02 * W / self.S * res)); rows = []
        for i, v in enumerate(self.veins):
            P = v["P"]
            if v["margin"]:
                j = np.argmin(np.linalg.norm(self.teeth - P[-1], axis=1)); e = self.teeth[j] if v["order"] > 1 and np.linalg.norm(self.teeth[j] - P[-1]) < .022 * W else P[-1]
                if e is not P[-1]:                                                # side veins run into the nearest tooth
                    w = np.linspace(0, 1, len(P))[:, None] ** 4; P = P + (e - P[-1]) * w; v["P"] = P
                P = np.concatenate([P, P[-1] + unit(P[-1] - P[-4])[None] * np.linspace(.004, .07, 8)[:, None] * W])
            cv2.polylines(m, [np.round((self.uv(P) * res - .5) * 16).astype(np.int32)], False, 0, 2, cv2.LINE_8, 4)
            Q = resample(v["P"], step=.00025); T = unit(np.gradient(Q, axis=0)); t = np.linspace(0, 1, len(Q)); hw = (v["w0"] + (v["w1"] - v["w0"]) * t ** .8) * (1 + (.55 if v["order"] == 1 and v["parent"] < 0 else 0) * np.exp(-t / .06))
            rows.append(np.column_stack([Q, T[:, 1], -T[:, 0], hw, np.full(len(Q), v["order"]), np.full(len(Q), i), t]))
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=4); big = np.zeros(n, bool); big[1:] = st[1:, 4] > 25; new = np.cumsum(big) * big; lab = new[lab]
        idx = distance_transform_edt(lab == 0, return_distances=False, return_indices=True); self.region = lab[idx[0], idx[1]].astype(np.uint16); self.vp = np.concatenate(rows).astype(np.float32)

    def region_of(self, P):
        r = self.region.shape[0]; c = np.clip((self.uv(P) * r).astype(int), 0, r - 1); return self.region[c[..., 1], c[..., 0]].astype(np.float64)

    # ---- nested cells ----------------------------------------------------------------------------------------------------------
    def _cells(self, rng):
        c3 = self.c3 = .0092 * self.k * rng.uniform(.90, 1.12); c4 = self.c4 = .0025 * self.k ** .6; rows = []
        for v in self.veins:
            Q = resample(v["P"], step=.0002); T = unit(np.gradient(Q, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); s = arclen(Q)
            for sd in (1, -1):                                                        # ladder rows along both sides of every vein
                x = np.arange(rng.uniform(.2, .7) * c3, s[-1], c3 * .64); x = x + rng.uniform(-.13, .13, len(x)) * c3; j = np.clip(np.searchsorted(s, x), 0, len(Q) - 1); rows.append(Q[j] + sd * N[j] * (c3 * rng.uniform(.58, .84, len(j)))[:, None])
        rows = np.concatenate(rows); n = int(self.S ** 2 / c3 ** 2 * 5); lo = np.array([-.5 * self.S, -self.v0 * self.S]); fill = lo + rng.uniform(0, self.S, (n, 2)); P = np.concatenate([rows, fill]); ok = self._sample(self.sdf, P) > -.012 * self.W
        nr = int(ok[:len(rows)].sum()); P = P[ok]; lab = self.region_of(P); i = darts(P, np.where(np.arange(len(P)) < nr, .57, .86) * c3, rng, nr, lab); self.s3 = np.column_stack([P[i], lab[i]]); self.t3 = None
        self.r3 = rng.uniform(0, 1, len(self.s3)).astype(np.float32); f = rng.normal(0, 1, (10, 2)); self.wk = f / np.linalg.norm(f, axis=1, keepdims=True) * (2 * np.pi / rng.uniform(.004, .016, 10))[:, None]; self.wp = rng.uniform(0, 6.28, (2, 10))
        self.s4 = self._nest(rng, c4, lambda P: self.cell3(P)[1]); self.r4 = rng.uniform(0, 1, len(self.s4)).astype(np.float32)

    def _nest(self, rng, c, parent, jitter=.36):
        """Jittered hexagonal seeds, each tagged with the id of the parent cell it lies in."""
        S = self.S; h = c * .8660254; ny, nx = int(S / h) + 2, int(S / c) + 2; j, i = np.meshgrid(np.arange(nx), np.arange(ny)); P = np.stack([(j + .5 * (i % 2)) * c - .5 * S, i * h - self.v0 * S], -1).reshape(-1, 2) + rng.uniform(-jitter, jitter, (nx * ny, 2)) * c
        P = P[self._sample(self.sdf, P) > -.015 * self.W]; return np.column_stack([P, parent(P)])

    def warp(self, P):
        a = np.sin(P @ self.wk.T.astype(np.float32) + self.wp[0]); b = np.sin(P @ self.wk.T.astype(np.float32) + self.wp[1]); return P + .00013 * self.k * np.stack([a.sum(-1), b.sum(-1)], -1)

    @staticmethod
    def _edge(tree, Q):
        """Distance to the border of the Voronoi cell (exact for the nearest two seeds), id, partner id."""
        d, i = tree.query(Q, k=2, workers=2); i1 = np.minimum(i[..., 1], len(tree.data) - 1); g = np.linalg.norm(tree.data[i[..., 0]] - tree.data[i1], axis=-1); return (d[..., 1] ** 2 - d[..., 0] ** 2) / np.maximum(2 * g, 1e-9), i[..., 0], i1, d[..., 0]

    def cell3(self, P, full=False):
        e, i, j, d = self._edge(cKDTree(self.s3 * [1, 1, 10.0]), np.column_stack([self.warp(P), self.region_of(P) * 10.0])); return (e, i, j, d) if full else (e, i)

    def cell4(self, P, i3):
        return self._edge(cKDTree(self.s4 * [1, 1, 10.0]), np.column_stack([self.warp(P), i3 * 10.0]))

    def vein(self, P, order=9):
        """Distance to the nearest vein with order <= `order`, its half width, order and position 0..1 along it."""
        v = self.vp[self.vp[:, 5] <= order]; d, i = cKDTree(v[:, :2]).query(P, workers=2); w = v[i]; r = P - w[:, :2]; perp = np.abs(r[:, 0] * w[:, 2] + r[:, 1] * w[:, 3]); along = np.abs(-r[:, 0] * w[:, 3] + r[:, 1] * w[:, 2]); return np.hypot(perp, np.maximum(along - .0002, 0)), w[:, 4], w[:, 5], w[:, 7]

    # ---- relief -----------------------------------------------------------------------------------------------------------------
    def blister(self, P):
        """Strength 0.6..1.5 of the quilting: strong beside the main veins, weak towards the margin."""
        n = np.sin(P @ self.wk[:4].T * .22 + self.wp[0, :4]).sum(-1) * .16; r = np.linalg.norm(P, axis=-1) / (.5 * self.W); return self.quilt * np.clip(1.12 + n - .28 * smooth(.55, 1.15, r), .55, 1.5)

    def relief(self, dV, oV, dP, dS, e3, d3, r3, b, lod=0):
        """Part of the relief that is modelled as geometry: grooves at the traced veins (dP, dS: distance to the main / to the main and side veins) with
        arched tissue between them, and quilted cells (LOD0 only)."""
        k = self.k; depth = np.where(oV < 1.5, 1.35, np.where(oV < 2.5, 1.25, .60)) * 1e-3; soft = lambda d, e: np.sqrt(d * d + e * e) - e
        z = b * k * (depth * sat(soft(dV, .00025) / (.0036 * k)) + .0006 * sat(soft(dP, .0006) / (.012 * k)) + .0011 * smooth(0, .0110 * k, soft(dS, .0004)) - .0024)
        return z + (.62 * self.h3(np.minimum(e3, dV), d3, r3, b, .0004) if lod == 0 else 0)          # min(): every cell ends at zero height on its border, also on the veins

    def h3(self, e3, d3, r3, b, soft=.00011):
        """Bulging tissue of one cell: smooth dome over the distance d3 to the cell centre and e3 to its border."""
        e = np.sqrt(e3 ** 2 + soft ** 2) - soft; t = d3 / np.maximum(d3 + e, 1e-6); return b * self.k * .00072 * (.50 + 1.0 * r3) * np.maximum(1 - t ** 2.6, 0) ** .9

    # ---- mesh layout --------------------------------------------------------------------------------------------------------------
    def layout(self, lod=0):
        """Flat triangulation with vertices on the margin (teeth) and on the veins; cached per LOD."""
        if lod in self.layouts:
            return self.layouts[lod]
        import shapely
        from shapely.geometry import LineString, Polygon
        rng = np.random.default_rng(self.seed + 77 + lod); W = self.W; tol, mx = {0: (5e-5, .0011), 1: (.00042 * W / .2, .0065), 2: (.0024 * W / .2, .016)}[lod]
        ring = np.concatenate([self.out, self.out[:1]]); half = len(ring) // 2; s = np.concatenate([np.array(LineString(r).simplify(tol, preserve_topology=False).coords)[:-1] for r in (ring[:half + 1], ring[half:])]); s = np.concatenate([s, s[:1]]); B = []
        for a, b in zip(s[:-1], s[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / (mx * W / .2)))); B.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        B = np.concatenate(B); poly = Polygon(B); poly = poly if poly.is_valid else poly.buffer(0); shapely.prepare(poly); target = LOD_VERTS[lod]; h = np.sqrt(self.area / (.866 * target)); V = np.zeros((0, 2)); tB = cKDTree(B)
        for _ in range(4):
            V = []
            for v in self.veins:
                if v["order"] > {0: 3, 1: 2, 2: 1}[lod]:
                    continue
                Q = resample(v["P"], step=h * (.95 if lod == 0 else 1.0)); T = unit(np.gradient(Q, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); V.append(Q)
                if lod == 0:
                    V += [Q + N * h * .62, Q - N * h * .62]
            V = np.concatenate(V); V = V[(tB.query(V)[0] > .55 * h) & shapely.contains_xy(poly, V[:, 0], V[:, 1])]; V = V[darts(V, .5 * h, rng, 0)] if len(V) else V
            nx = int(self.S / h) + 2; ny = int(self.S / h / .866) + 2; j, i = np.meshgrid(np.arange(nx), np.arange(ny)); I = np.stack([(j + .5 * (i % 2)) * h - .5 * self.S, i * h * .866 - self.v0 * self.S], -1).reshape(-1, 2) + rng.uniform(-.17, .17, (nx * ny, 2)) * h
            I = I[shapely.contains_xy(poly, I[:, 0], I[:, 1])]; I = I[(tB.query(I)[0] > .60 * h) & (cKDTree(V).query(I)[0] > .62 * h)]; n = len(B) + len(V) + len(I)
            if abs(n - target) < .03 * target:
                break
            h *= np.clip((n - len(B)) / max(60, target - len(B)), .5, 2.2) ** .5
        P = np.concatenate([np.zeros((1, 2)), B[np.linalg.norm(B, axis=1) > 1e-6], V, I]); F = Delaunay(P).simplices; c = P[F].mean(1); F = F[shapely.contains_xy(poly, c[:, 0], c[:, 1])]
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; ar = np.cross(np.c_[b - a, np.zeros(len(a))], np.c_[c - a, np.zeros(len(a))])[:, 2]; F = np.where(ar[:, None] < 0, F[:, ::-1], F)[np.abs(ar) > 1e-13]
        used = np.unique(F); mp = np.full(len(P), -1); mp[used] = np.arange(len(used)); L = dict(P=P[used], F=mp[F].astype(np.int32)); L["z"] = self._z(L["P"], lod)
        if lod == 0:
            L["rib"] = self._ribs()
        L.update(self._attr(L["P"])); f32 = lambda d: {k: f32(v) if isinstance(v, dict) else v.astype(np.float32) if v.dtype == np.float64 else v for k, v in d.items()}; self.layouts[lod] = f32(L); return self.layouts[lod]

    def _z(self, P, lod):
        dV, _, oV, _ = self.vein(P, 3 if lod == 0 else 2); dP = self.vein(P, 1)[0]; dS = self.vein(P, 2)[0]; b = self.blister(P); e3, i3, _, d3 = self.cell3(P, True) if lod == 0 else (np.zeros(len(P)), np.zeros(len(P), int), 0, np.zeros(len(P))); return self.relief(dV, oV, dP, dS, e3, d3, self.r3[i3], b, lod)

    def _attr(self, P):
        """Distance to the smooth margin and inward direction there (for curled edges)."""
        d, i = cKDTree(self.bare).query(P, workers=2); ins = self._sample(self.sdf, P) > 0; s = cv2.GaussianBlur(self.sdf, (0, 0), .022 * self.W / self.S * self.sdf.shape[0]); gy, gx = np.gradient(s); n = np.stack([self._sample(gx, P), self._sample(gy, P)], -1); return dict(dm=np.where(ins, d, -d), nin=unit(n))

    def _ribs(self, orders=2, sides=5):
        """Raised veins of the lower side: half tubes under the blade, wound inside out so that they show the lower-side texture."""
        Ps, zs, us, cz, Fs, off = [], [], [], [], [], 0; ph = np.linspace(0, np.pi, sides + 1)
        for v in self.veins:
            if v["order"] > orders:
                continue
            Q = resample(v["P"], step=.0017 * self.W / .2); n = len(Q); T = unit(np.gradient(Q, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); t = np.linspace(0, 1, n); w = (v["w0"] + (v["w1"] - v["w0"]) * t ** .75) * (1.45 if v["order"] == 1 else 1.25) * (1 + (.7 if v["order"] == 1 and v["parent"] < 0 else 0) * np.exp(-t / .05))
            P = Q[:, None] + N[:, None] * (w[:, None] * np.cos(ph))[..., None]; dep = (w * 1.35 * (1 - t ** 6))[:, None] * np.sin(ph) + .00004; ze = self._z(P.reshape(-1, 2), 0); wk = np.tile(np.sin(ph), n); Ps.append(P.reshape(-1, 2)); zs.append(dep.reshape(-1)); c0 = self._z(Q, 0); c0 = np.convolve(np.pad(c0, 4, mode="edge"), np.ones(9) / 9, "valid"); cz.append(np.repeat(c0, sides + 1) * wk + ze * (1 - wk)); us.append(np.repeat(Q, sides + 1, 0) + .30 * (P.reshape(-1, 2) - np.repeat(Q, sides + 1, 0)))
            i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij"); a = i * (sides + 1) + j; f = np.stack([a, a + sides + 1, a + sides + 2, a + 1], -1).reshape(-1, 4) + off; Fs.append(f); off += n * (sides + 1)
        P = np.concatenate(Ps); F = np.concatenate(Fs); F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); c = np.concatenate(us); return dict(P=P, z=np.concatenate(cz) - np.concatenate(zs), uv=c, F=F.astype(np.int32), **self._attr(P))

    # ---- dry margin, holes and tears of a yellowing leaf (functions of the flat position, so textures and all LODs agree) ----------------------
    def damage(self):
        """Parameters of the dead tissue. Only leaves with a key "old_*" have any (the bank leaves old_cuc* and old_yel*, recoloured copies of mature leaves); cached."""
        if not self.key.startswith("old_"):
            return None
        d = self.__dict__.get("_damage")
        if d and d["key"] == (self.key, self.sev):
            return d
        W, sev = self.W, float(self.sev); r = np.random.default_rng([self.seed, int(round(sev * 1000))]); U = r.uniform; oct_ = lambda f, m=9: (lambda k: (k / np.linalg.norm(k, axis=1, keepdims=True) * U(.65, 1.45, (m, 1)) * 2 * np.pi * f / W, U(0, 6.28, m)))(r.normal(0, 1, (m, 2)))
        d = dict(key=(self.key, self.sev), side=r.choice([-1, 1]), n=[oct_(f) for f in (2.2, 7, 24, 70)], q=0.0, holes=[], tears=[], roll=U(.5, 1.5) * r.choice([-1, 1], p=[.7, .3])); self._damage = d
        g = np.linspace(-.5, .5, 180) * self.S; X, Y = np.meshgrid(g, g + (.5 - self.v0) * self.S); G = np.column_stack([X.ravel(), Y.ravel()]); G = G[self._sample(self.sdf, G) > .0005]; b = self.dryness(G); d["q"] = float(np.quantile(b, 1 - np.interp(sev, [.3, .5, .66, .8, .93], [.001, .025, .08, .16, .27]))); b = b - d["q"]
        for _ in range(int(r.integers(0, 2 + round(3.4 * max(0, sev - .3))))):           # holes: most of them in or beside the dead tissue
            w = np.exp(-(np.minimum(b, 0) / .16) ** 2) + .03; c = G[r.choice(len(G), p=w / w.sum())]; d["holes"].append((c, U(.0016, .0060) * (1.5 if r.random() < .2 else 1), U(0, 3.14), U(.45, 1.0)))
        if sev > .45:
            m = self.bare[::25]; w = np.maximum(self.dryness(m) - d["q"], 0) + 1e-4                # tears start at the dry margin and run inwards
            for _ in range(int(r.integers(1, 3))):
                p = m[r.choice(len(m), p=w / w.sum())]; e = unit(-p + r.normal(0, .25, 2) * W); d["tears"].append((p - e * .006, e, U(.07, .19) * W * (.6 + .5 * sev), U(.0008, .0030), r.normal(0, 18)))
        return d

    def _dn(self, P, i):
        k, p = self.damage()["n"][i]; return np.sin(P @ k.T + p).sum(-1) / 2.1                 # about unit variance

    def dryness(self, P):
        """> 0 in the dead brown tissue, 0 at its border: a wedge from the tip along one side plus the margin."""
        d = self.damage(); W = self.W; sdf = self._sample(self.sdf, P); edge = 1 - np.clip(sdf / (.28 * W), 0, 1); y = np.clip(P[:, 1] / self.L, -.4, 1); sx = np.clip(d["side"] * P[:, 0] / (.5 * W), -1, 1); eo = edge * smooth(.35, .8, np.linalg.norm(P, axis=1) / (.5 * W))
        return .55 * y * (y > 0) + .46 * np.maximum(sx, 0) * eo + .26 * eo ** 2 + .110 * self._dn(P, 0) + .070 * self._dn(P, 1) + .022 * self._dn(P, 2) - d["q"]

    def cut(self, P):
        """Signed distance in metres to holes, tears and the nibbled dry margin: < 0 = tissue is missing."""
        d = self.damage(); n2, n3 = self._dn(P, 2), self._dn(P, 3); c = np.full(len(P), .05); b = self.dryness(P); wob = .0011 * n2 + .0005 * n3
        for o, r, a, asp in d["holes"]:
            q = P - o; ca, sa = np.cos(a), np.sin(a); c = np.minimum(c, np.hypot(q[:, 0] * ca + q[:, 1] * sa, (q[:, 1] * ca - q[:, 0] * sa) / asp) * (.5 + .5 * asp) - r + 1.1 * wob * min(1, r / .003))
        for o, e, l, w, k in d["tears"]:
            q = P - o; s = q @ e; t = q[:, 0] * e[1] - q[:, 1] * e[0] - k * s * s * .5 - .0014 * self._dn(P, 1); c = np.minimum(c, np.maximum(np.abs(t) + .35 * wob - w * np.clip(1.6 * (1 - s / l), 0, 1.6) ** .8, np.maximum(s - l, -s)))
        return np.minimum(c, self._sample(self.sdf, P) - .0050 * smooth(.02, .12, b) * np.maximum(.9 * self._dn(P, 1) + .35 * n2 + .12 * n3 - .45, 0) + .0012)

    def _torn(self, lod):
        """Layout of a damaged leaf: vertices next to a hole are moved onto its border, faces inside are dropped."""
        t = self.__dict__.setdefault("_tornL", {}); k = (self.key, self.sev, lod)
        if k in t:
            return t[k]
        L = dict(self.layout(lod)); P = L["P"].astype(float); F = L["F"]; h = np.sqrt(self.area / (.866 * len(P))); c = self.cut(P)
        for _ in range(3):
            i = np.flatnonzero(np.abs(c) < .55 * h); e = 1e-4; g = np.stack([self.cut(P[i] + [e, 0]) - self.cut(P[i] - [e, 0]), self.cut(P[i] + [0, e]) - self.cut(P[i] - [0, e])], 1) / (2 * e); m = np.maximum((g * g).sum(1), .25); st = -(c[i] / m)[:, None] * g; st *= np.minimum(1, .40 * h / np.maximum(np.linalg.norm(st, axis=1), 1e-9))[:, None]; P[i] += st; c = self.cut(P)
        a, b, q = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; ar = (b - a)[:, 0] * (q - a)[:, 1] - (b - a)[:, 1] * (q - a)[:, 0]; F = F[(self.cut((a + b + q) / 3) > 0) & (c[F].min(1) > -.30 * h) & (ar > 1e-12)]
        used = np.unique(F); mp = np.full(len(P), -1); mp[used] = np.arange(len(used)); P = P[used]; N = dict(P=P, F=mp[F].astype(np.int32), z=self._z(P, lod), **self._attr(P))
        if "rib" in L:
            r = dict(L["rib"]); r["F"] = r["F"][self.cut(r["P"][r["F"]].mean(1).astype(float)) > .0004]; N["rib"] = r
        t[k] = N; return N

    # ---- 3D shape -------------------------------------------------------------------------------------------------------------------
    def _mid(self, P, sh):
        """Mid surface: umbrella of curved radial lines, buckling where the circumference is too long, vaulted panels, edge waves."""
        if sh.get("bag", 0) > 0:
            return self._bag(P, sh)
        W = self.W; rho = np.linalg.norm(P, axis=1); th = np.arctan2(P[:, 0], P[:, 1]); u = rho / (.5 * W); rng = np.random.default_rng(sh.get("seed", 0) + 5)
        kn = np.radians([-180, -140, -92, -48, 0, 48, 92, 140, 180]); lob = rng.normal(0, 1, 9) * sh.get("lobe_var", .25); dr = sh.get("droop", .6); w = np.array([1.15, 1.2, 1.1, .95, .8 + sh.get("tip", 0.0), .95, 1.1, 1.2, 1.15]) * sh.get("outer", 1.0) ** np.array([1, 1, 1, .5, 0, .5, 1, 1, 1])
        f1 = PchipInterpolator(kn, dr * w + lob)(th); f0 = -sh.get("cup", .15) + .35 * PchipInterpolator(kn, rng.normal(0, 1, 9) * sh.get("lobe_var", .25))(th); t = (np.arange(20) + .5) / 20; ph = f0[:, None] * np.exp(-(u[:, None] * t / .55) ** 2) + f1[:, None] * (u[:, None] * t) ** 1.25
        r2 = rho * np.cos(ph).mean(1); z = -rho * np.sin(ph).mean(1); pe = f0 * np.exp(-(u / .55) ** 2) + f1 * u ** 1.25; g = sh.get("gather", 0.0); t2 = th * (1 + g); z = z + sh.get("helix", 0.0) * W * th / np.pi * smooth(0, .4, u) * smooth(1.8, 2.8, np.abs(th))
        pr = kn[1:-1]; pr = np.concatenate([[-np.pi - .7], pr, [np.pi + .7]]); i = np.clip(np.searchsorted(pr, th) - 1, 0, len(pr) - 2); x = (th - pr[i]) / (pr[i + 1] - pr[i]); vault = .22 * np.sin(np.pi * x) + .78 * np.sin(np.pi * x) ** 2; sgn = np.where(rng.random(len(pr)) < sh.get("sag", .15), -1.0, 1.0)[i] * rng.uniform(.5, 1.5, len(pr))[i]
        lam = 2 * np.pi * np.maximum(r2, 1e-4) / 7; exc = np.clip(rho / np.maximum(r2 * (1 + g), .12 * rho + 1e-9) - 1, 0, 2.5); amp = sh.get("buckle", .55) * lam * min(1.0, 1 + g) ** .5 / np.pi * np.sqrt(exc) * smooth(.05, .5, u) + sh.get("vault", .018) * W * smooth(.05, .6, u); zn = amp * (sgn * vault - .25)
        q = (th + np.pi) / (2 * np.pi); wv = lambda n: CubicSpline(np.linspace(0, 1, n + 1), np.concatenate([(k := rng.normal(0, 1, n)), k[:1]]), bc_type="periodic")(q); e = np.exp(-np.maximum(self._sample(self.sdf, P), 0) / (sh.get("wave_w", .07) * W)); zn = zn + sh.get("wave", .02) * W * e * (.70 * wv(9) + .52 * wv(21) + .24 * wv(47)) * smooth(.15, .6, u)
        s, c = np.sin(t2), np.cos(t2); n = np.stack([np.sin(pe) * s, np.sin(pe) * c, np.cos(pe)], 1); X = np.stack([r2 * s, r2 * c, z], 1) + n * zn[:, None]
        ax = np.sqrt(X[:, 0] ** 2 + (.02 * W) ** 2) - .02 * W; X[:, 2] += ax * np.tan(sh.get("fold", .05)); kb = sh.get("bend", 0.0) / self.L; tw = sh.get("twist", 0.0) * X[:, 1] / self.L; X = np.stack([X[:, 0] * np.cos(tw) - X[:, 2] * np.sin(tw), X[:, 1], X[:, 0] * np.sin(tw) + X[:, 2] * np.cos(tw)], 1)
        if abs(kb) > 1e-6:                                                     # bend of the whole blade along the midrib
            a = kb * X[:, 1]; X = np.stack([X[:, 0], np.sin(a) / kb + X[:, 2] * np.sin(a), -(1 - np.cos(a)) / kb + X[:, 2] * np.cos(a)], 1)
        if sh.get("pleat", 0) > 0:                                             # dry tissue shrinks between the veins: sharp folds that run along the veins
            tri = lambda a: np.arcsin(.965 * np.sin(a)) / 1.306; o = np.zeros(len(P)); us = np.sin(u * 2.1 + rng.uniform(0, 6.28, 3)[:, None] * 1.0)
            for j, (m, a) in enumerate(((13, 1.0), (29, .62), (61, .36), (127, .20))):
                ph = m * (th + .16 * wv(7) / m ** .5 + .10 * us[j % 3] * wv(9)) + .55 * m ** .5 * np.sin(u * (2.3 + j) + rng.uniform(0, 6.28)) * wv(11); o += a * np.maximum(r2, .1 * rho) * (1 + min(0, g)) * np.pi / m * tri(ph) * np.clip(.75 + .55 * wv(15), .1, 1.6)
            X = X + n * (sh["pleat"] * .62 * o * smooth(.03, .35, u))[:, None]
        if sh.get("crumple", 0) > 0:
            o = np.zeros_like(X); Y = np.column_stack([P, .3 * X[:, 2]])
            for f, a in ((38 * .2 / W, 1.0), (90 * .2 / W, .55), (210 * .2 / W, .26), (420 * .2 / W, .10)):
                k = rng.normal(0, f, (5, 3)); p = rng.uniform(0, 6.28, (5, 3)); o += a * np.sin((Y @ k.T)[:, :, None] + p[None]).mean(1)
            X = X + sh["crumple"] * o * smooth(0, .25, u)[:, None]
        return X

    def _bag(self, P, sh):
        """Mid surface of a dried blade: every radial line turns down to the axis (+Y, the midrib) within the radius `bag` (units of W/2), so that the lobes hang nearly
        parallel round a flattened, slightly open bag; the surplus width lies in irregular lengthwise folds (ridged noise over angle and radius) and fine crinkles."""
        W = self.W; rho = np.linalg.norm(P, axis=1); th = np.arctan2(P[:, 0], P[:, 1]); u = rho / (.5 * W); rng = np.random.default_rng(sh.get("seed", 0) + 5); q = (th + np.pi) / (2 * np.pi); U = rng.uniform
        wv = lambda n: CubicSpline(np.linspace(0, 1, n + 1), np.concatenate([(k := rng.normal(0, 1, n)), k[:1]]), bc_type="periodic")(q); c = sh["bag"] * np.clip(1 + .22 * wv(6), .5, 1.6); fl = sh.get("flare", .16) + .07 * wv(5); nk = U(.10, .36); cl = U(1.0, 1.9); t = (np.arange(24) + .5) / 24; s = u[:, None] * t
        p = np.abs(th)[:, None] * np.exp(-(s / c[:, None]) ** 1.4) + fl[:, None] * smooth(.0, .45, s - nk) * (1 - cl * smooth(.55, 1.40, s)); y = rho * np.cos(p).mean(1) * sh.get("shrink", .92); y = y - .40 * np.maximum(y - .50 * W, 0)          # the middle lobe curls up, no thin tail
        side = 1.45 * np.exp(-(s / c[:, None]) ** 1.4) + fl[:, None] * smooth(.0, .45, s - nk) * (1 - cl * smooth(.55, 1.40, s)); R = rho * np.sin(side).mean(1); R = np.hypot(np.maximum(R, 0), W * (.040 * smooth(.35, .9, u) + .085 * smooth(.95, 1.3, u)))          # half width at this radius, the same for front and sides
        def ridge(a, r, w=.35):                                                    # sharp ridges at irregular distances, a cells round the blade, r cells along the radius
            G = rng.normal(0, 1, (a + 5, r + 5)); v = map_coordinates(G, [2 + q * a + w * np.sin(u * U(1.5, 3.5) + U(0, 6.28)) * wv(5), 2 + np.clip(u / 1.6, 0, 1) * r], order=3, mode="nearest"); return 1 - 2.1 * np.abs(v)
        pl = sh.get("pleat", .4); az = th * sh.get("wrap", .9); az = az + .10 * wv(7) * smooth(.1, .6, u); f = pl * W * (.060 * ridge(12, 2) + .040 * ridge(26, 4) * np.clip(.8 + .4 * wv(9), .35, 1.4) + .016 * ridge(58, 9, .8) * np.clip(R / (.11 * W), .15, 1)); f = f * smooth(.02, .34, u) + .012 * W * np.exp(-(self.vein(P, 1)[0] / .0035) ** 2) * smooth(.05, .3, u) * (1 - .6 * smooth(.6, 1.3, u))
        yn = np.clip(y / (.75 * W), -.2, 1.2); r = np.maximum(R + f, .10 * R); X = np.stack([r * np.sin(az), y, (r * sh.get("flat", .6) * (1 - .45 * smooth(.35, 1.1, yn)) + .5 * f) * np.cos(az) * smooth(0, .22, u)], 1)
        o = np.zeros_like(X); Y = P / W
        for fr, a in ((9, 1.0), (21, .55), (47, .28)):                             # crinkles without direction
            k = rng.normal(0, fr, (6, 2)); h = rng.uniform(0, 6.28, (6, 3)); o += a * (1 - 2 * np.abs(np.sin((Y @ k.T)[:, :, None] + h[None]))).mean(1)
        X = X + sh.get("crumple", .003) * o * smooth(.02, .3, u)[:, None]
        X[:, 0] += W * (sh.get("sway", 0.0) * yn ** 2 + .035 * np.sin(yn * U(3, 6) + U(0, 6.28)) * smooth(0, .5, yn)); X[:, 2] += W * (rng.normal(0, .07) * yn ** 2); tw = sh.get("twist", 0.0) * yn; return np.stack([X[:, 0] * np.cos(tw) - X[:, 2] * np.sin(tw), X[:, 1], X[:, 0] * np.sin(tw) + X[:, 2] * np.cos(tw)], 1)

    def surface(self, P, z, dm, nin, sh, normals=False):
        """Flat points + height above the blade -> 3D. Curls the margin first, then applies the mid surface and its normal."""
        P = np.asarray(P, float); z = np.asarray(z, float); wr = sh.get("curl_w", .06) * self.W; rng = np.random.default_rng(sh.get("seed", 0) + 11); tot = sh.get("curl", 0.0); cv = sh.get("curl_var", .3)
        D = self.damage(); dr = 0.0 if D is None else smooth(-.03, .16, self.dryness(P)); P0 = P
        if tot or cv or D:
            th = np.arctan2(P[:, 0], P[:, 1]); q = (th + np.pi) / (2 * np.pi); n = 11; a = CubicSpline(np.linspace(0, 1, n + 1), np.concatenate([(k := rng.normal(0, 1, n)), k[:1]]), bc_type="periodic")(q); K = (tot + cv * a + dr * D["roll"] * (.75 + .5 * a) if D else tot + cv * a) / wr; K = np.where(np.abs(K) < 1e-3, 1e-3, K)
            s = np.maximum(wr - dm, 0); s = np.where(np.linalg.norm(P, axis=1) < .1 * self.W, 0, s) * smooth(.12 * self.W, .28 * self.W, np.linalg.norm(P, axis=1)); al = K * s; sh1 = s - np.sin(al) / K; P = P + nin * (sh1 + z * np.sin(al))[:, None]; z = z * np.cos(al) + (1 - np.cos(al)) / K
        e = 4e-4; X = self._mid(P, sh); Nn = unit(np.cross(self._mid(P + [e, 0], sh) - self._mid(P - [e, 0], sh), self._mid(P + [0, e], sh) - self._mid(P - [0, e], sh))); 
        if D:                                                                      # shrivelled: sharp little folds, 6 to 20 mm apart
            z = z + dr * (.0042 * (1 - 1.5 * np.abs(self._dn(P0, 1))) + .0011 * (.7 - 1.3 * np.abs(self._dn(P0, 2))) + .0002 * self._dn(P0, 3))
        V = X + Nn * z[:, None]; return (V, Nn) if normals else V

    def mesh(self, shape, lod=0, ribs=True):
        """3D blade as one Mesh with material "leaf:<key>". shape: see natural_shape()."""
        L = self.layout(lod) if self.damage() is None else self._torn(lod); z = L["z"] * shape.get("relief", 1.0); V = self.surface(L["P"], z, L["dm"], L["nin"], shape); U = self.uv(L["P"]); F = L["F"]
        if ribs and "rib" in L:
            r = L["rib"]; V2 = self.surface(r["P"], r["z"], r["dm"], r["nin"], shape); F = np.concatenate([F, r["F"] + len(V)]); V = np.concatenate([V, V2]); U = np.concatenate([U, self.uv(r["uv"])])
        o = self.surface(np.zeros((1, 2)), np.zeros(1), np.ones(1), np.array([[0, 1.0]]), shape)[0]; return Mesh(V - o, F, U, "leaf:" + self.key)

    def hair_mesh(self, shape, density=1.0, mat="hair", length=.0009):
        """Short stiff hairs: both sides of the veins, the margin and thin on the whole blade."""
        rng = np.random.default_rng(shape.get("seed", 0) + 21); v = self.vp; w = np.where(v[:, 5] == 1, 1.0, np.where(v[:, 5] == 2, .75, .5)); n1, n2, n3 = (int(x * density * self.area / .024) for x in (4600, 1100, 2000)); i = rng.choice(len(v), n1, p=w / w.sum()); side = rng.normal(0, 1, n1)
        P1 = v[i, :2] + v[i, 2:4] * (side * (v[i, 4] + .00012))[:, None]; s1 = np.where(rng.random(n1) < .30, 1.0, -1.0); j = rng.integers(0, len(self.out), n2); P2 = self.out[j]; X = rng.uniform(-.5, .5, (n3 * 2, 2)) * self.S + [0, (.5 - self.v0) * self.S]; X = X[self._sample(self.sdf, X) > 0][:n3]; P = np.concatenate([P1, P2, X]).astype(float)
        s = np.concatenate([s1, np.where(rng.random(n2) < .5, 1.0, -1.0), np.where(rng.random(len(X)) < .6, 1.0, -1.0)]); a = self._attr(P); z = self._z(P, 0) * shape.get("relief", 1.0); z[:n1] -= np.where(s1 < 0, v[i, 4] * 1.1 * np.sqrt(np.clip(1 - (side / 1.6) ** 2, 0, 1)), 0); V, N = self.surface(P, z, a["dm"], a["nin"], shape, True); D = N * s[:, None]
        E = self.surface(P - a["nin"] * 1e-3, z, a["dm"], a["nin"], shape) - V; D[n1:n1 + n2] = unit(unit(E[n1:n1 + n2]) + .5 * D[n1:n1 + n2]); o = self.surface(np.zeros((1, 2)), np.zeros(1), np.ones(1), np.array([[0, 1.0]]), shape)[0]; ln = length * self.k ** .5 * np.concatenate([np.where(s1 < 0, np.where(v[i, 5] == 1, 1.55, 1.15), .85), np.full(len(P) - n1, .8)]) * (1.0 if self.damage() is None else self.cut(P) > 0); return hairs(V - o, D, ln, 2.4e-5, rng, mat, bend=.25, seg=1)


def natural_shape(age="mature", seed=0, sag=None, **over):
    """Random but plausible shape dict. Lengths relative to W, angles in rad.
    cup: upward funnel at the petiole point; droop: umbrella droop of all lobes at radius W/2; outer: extra sag of the big outer lobes; tip: extra droop of the
    middle lobe; lobe_var: differences between lobes; vault / sag: arched or sagging panels between the main veins; buckle: folds from surplus circumference;
    gather, helix: turns the basal lobes towards each other, one above the other; fold: V fold along the midrib; bend / twist: whole blade; wave, wave_w: ruffled margin; curl, curl_var, curl_w: rolled margin (+ up); crumple (m): dry wrinkles.
    sag (argument) 0..1: how far a mature blade hangs over all round, 0 upper leaves, 1 lower leaves (default .7; leaf_organ derives it from the tilt or the order).
    bag, flare, wrap, flat, sway, shrink: collapsed dry blade, see CucumberLeaf._bag; a caller that sets gather or droop gets the flat dry leaf without a bag."""
    r = np.random.default_rng(seed + 31); U = r.uniform; sag = .7 if sag is None else float(np.clip(sag, 0, 1))
    s = dict(seed=int(r.integers(1 << 30)), cup=U(.02, .26), droop=U(.30, .65) * (1 - sag) + U(.60, 1.10) * sag, outer=U(.90, 1.40), tip=U(-.30, .15), lobe_var=U(.10, .26), vault=U(.012, .026), sag=.15, buckle=U(.50, .85), gather=0.0, helix=0.0, fold=U(-.16, .08), bend=U(.0, .35) + .35 * sag, twist=r.normal(0, .16), wave=U(.018, .036), wave_w=U(.05, .10), curl=U(-.70, -.10), curl_var=U(.2, .5), curl_w=U(.04, .07), relief=U(.85, 1.15))
    if age == "young":
        s.update(cup=U(.3, .6), droop=U(-.1, .35), fold=U(.15, .5), wave=U(.014, .026), curl=U(-.1, .45), bend=U(-.15, .2), relief=U(1.0, 1.4))
    if age == "old":
        s.update(cup=U(.0, .2), droop=U(.85, 1.35), lobe_var=U(.18, .34), buckle=U(.6, 1.0), sag=.35, wave=U(.018, .034), curl=U(-.8, .5), curl_var=U(.5, .9), curl_w=U(.05, .09), bend=U(.3, .8), crumple=U(.0015, .004), relief=U(.60, .95))
    if age == "dead":
        # a wilted blade hangs like a closed umbrella (gather < 0) with sharp folds along the veins; the tissue is flat between them, not quilted
        s.update(cup=U(-.2, .15), droop=U(.35, .95), outer=U(.9, 1.3), lobe_var=U(.18, .36), buckle=U(.40, .62), sag=.45, vault=.012, wave=U(.012, .030), wave_w=.10, curl=U(-.2, .9), curl_var=U(.4, .9), curl_w=U(.05, .10), bend=U(-.1, .5), twist=r.normal(0, .35), crumple=U(.0010, .0026), relief=.40, fold=U(-.2, .1), pleat=U(.45, 1.15), gather=-U(.34, .68), helix=0.0)
        if not {"gather", "droop"} & set(over):                                                # hangs as a collapsed bag, two to three times longer than wide
            s.update(bag=U(.10, .19), flare=U(.08, .30), wrap=U(.80, 1.0), flat=U(.45, .75), sway=r.normal(0, .13), shrink=U(.86, .96), twist=r.normal(0, .55), pleat=U(.30, .62), crumple=U(.0026, .0050), curl=U(-.5, .5), curl_var=U(.4, .9), curl_w=U(.04, .08), relief=.5)
    if age != "dead" and r.random() < .55:                                                        # basal lobes closed or overlapping
        s.update(gather=U(.02, .075), helix=U(.014, .030) * r.choice([-1, 1]))
    s.update(over); return s


# ---- textures ------------------------------------------------------------------------------------------------------------------------
# sRGB 0-255. Chosen by eye against photographs of greenhouse and field cucumber leaves
PAL = dict(dark=(64, 88, 50), mid=(85, 113, 63), light=(111, 135, 84), young=(110, 146, 70), young_lt=(138, 169, 90), vein=(138, 164, 88), vein_y=(168, 190, 108), under=(130, 148, 92), under_dk=(108, 130, 72), vein_un=(176, 188, 124), margin=(156, 172, 74), callus=(190, 178, 92),
           ygreen=(144, 150, 66), yellow=(192, 168, 84), pale=(204, 190, 136), tan=(182, 156, 116), brown=(128, 90, 54), brown_dk=(78, 54, 34), mildew=(206, 208, 198), dust=(172, 170, 150), hair=(214, 222, 196), grey=(150, 142, 122))


def strokes(leaf, res, rng, n, on_vein=.7, length=(.0003, .0009)):
    """Anti-aliased short hairs as a float layer 0..1 (row 0 = smallest y)."""
    k = 2; im = np.zeros((res, res), np.uint8); nv = int(n * on_vein); v = leaf.vp; w = np.where(v[:, 5] == 1, 1.4, 1.0); i = rng.choice(len(v), nv, p=w / w.sum()); P = np.concatenate([v[i, :2] + v[i, 2:4] * rng.normal(0, .0007, (nv, 1)), rng.uniform(-.5, .5, (n - nv, 2)) * leaf.S + [0, (.5 - leaf.v0) * leaf.S]])
    a = rng.uniform(0, 2 * np.pi, n); L = rng.uniform(*length, n); Q = P + np.stack([np.cos(a), np.sin(a)], 1) * L[:, None]; A, B = (np.round((leaf.uv(X) * res - .5) * 16).astype(np.int32) for X in (P, Q)); s = (40 + 215 * rng.random(n) ** 2.2).astype(int)
    for p, q, c in zip(A, B, s):
        cv2.line(im, tuple(map(int, p)), tuple(map(int, q)), int(c), 1, cv2.LINE_AA, 4)
    return im.astype(np.float32) / 255


def textures(leaf: CucumberLeaf, res=2048, age="mature", seed=0, severity=0.5, mildew=None):
    """dict of images (row 0 = top): top, bottom, normal, rough, trans as in strawberry_leaf (normal = what LOD0 geometry does not carry), plus normalf = the full
    quilting for LOD1 / LOD2. age: young | mature | old | dead; severity 0..1: how far an old leaf has yellowed; mildew: number of powdery mildew colonies."""
    rng = np.random.default_rng(seed + 9000); C = {k: srgb2lin(v) for k, v in PAL.items()}; px = leaf.S / res; k = leaf.k; W = leaf.W; X, Y = leaf.grid(res); mk = leaf.mask(res); pad = cv2.dilate(mk, np.ones((3, 3), np.uint8), iterations=max(4, res // 170)) > 0
    P = np.column_stack([X[pad], Y[pad]]).astype(np.float64); n = len(P); full = lambda a, fill=0.0: (lambda o: (o.__setitem__(pad, a), o)[1])(np.full((res, res), fill, np.float32))
    N = lambda c, o=3, g=.55: value_noise((res, res), c, rng, o, g)[pad]; g = lambda d, w: np.exp(-(d / w) ** 2); one = np.ones((n, 3), np.float32)
    dV, hw, oV, tV = leaf.vein(P + .00006 * np.column_stack([N(70, 2), N(70, 2)])); dP = leaf.vein(P, 1)[0]; dS = leaf.vein(P, 2)[0]; e3, i3, j3, d3 = leaf.cell3(P, True); e4, i4, j4, _ = leaf.cell4(P, i3)
    s5 = leaf._nest(rng, .00086 * k ** .5, lambda Q: leaf.cell4(Q, leaf.cell3(Q)[1])[1], .42); e5, i5, _, c5 = leaf._edge(cKDTree(s5 * [1, 1, 10.0]), np.column_stack([leaf.warp(P), i4 * 10.0])); r5 = rng.uniform(0, 1, len(s5)).astype(np.float32)[i5]
    hs = lambda a, b, q: ((np.minimum(a, b) * 73856093 ^ np.maximum(a, b) * 19349663 ^ q) % 1009 / 1008.0).astype(np.float32); r3, r4 = leaf.r3[i3], leaf.r4[i4]; b = leaf.blister(P)
    q3, q4 = hs(i3, j3, 7), hs(i4, j4, 3); w3 = 1e-4 * k * (.85 + .75 * q3); w4 = 6.0e-5 * k * (.8 + .5 * q4); w5 = 4.0e-5 * k ** .5; rho = np.hypot(P[:, 0], P[:, 1]) / (.5 * W)
    hw = np.where(oV > 1.5, hw * .85, hw * .80); v1 = np.where(oV < 1.5, smooth(1.25, .10, dV / hw), 0); v2 = np.where(oV > 1.5, smooth(1.5, .4, dV / hw), 0); v3, v4, v5 = g(e3, w3) * (.55 + .45 * q3), g(e4, w4) * (.35 + .65 * q4), g(e5, w5) * .7
    blur = lambda a, w: cv2.GaussianBlur(full(a), (0, 0), max(.4, w / px))[pad]                      # rounds creases, width in metres
    mblur = lambda a, w: blur(a, w) / np.maximum(blur(np.ones(n, np.float32), w), 1e-3); low, midf, fine, grain = N(3, 3), N(14, 3), N(230, 2), N(700 if res >= 2048 else 330, 1)
    # ---- relief in metres, upper side positive
    geo = leaf.relief(dV, oV, dP, dS, e3, d3, r3, b, 0); geo1 = leaf.relief(dV, oV, dP, dS, e3, d3, r3, b, 1); m3 = np.minimum(e3, dV); m4 = np.minimum(e4, m3); m5 = np.minimum(e5, m4); base3 = leaf.h3(m3, d3, r3, b); wr = {"young": 1.25, "mature": 1.0, "old": 1.05, "dead": 1.3}[age]
    det = b * k * (8.5e-5 * (.5 + r4) * pillow(m4, 9e-4 * k) + 1.6e-5 * pillow(m5, 3.2e-4)) - k * (7e-5 * v3 + 2.5e-5 * v4) + 2.2e-5 * midf + 4.5e-6 * fine + 2.2e-6 * grain
    det = det - 1.5e-4 * k * v1 * (1 - .5 * tV) - 1.2e-4 * k * v2 + 1.5e-5 * g(c5, 1.05e-4) * (r5 > .5); base3 = blur(base3, 3.2e-4); fl = .30 if age == "dead" else 1.0; H0 = fl * (base3 - (geo - geo1)) + (.5 + .5 * fl) * det; H1 = fl * (base3 + geo1 - mblur(geo1, .003)) + (.5 + .5 * fl) * det      # veins and creases are SUNKEN on the upper side; H1 also carries the grooves that the coarse meshes cannot
    # ---- upper side colour
    yg = age == "young"; cd, cm, cl = (C["young"], C["young"], C["young_lt"]) if yg else (C["dark"], C["mid"], C["light"]); tone = rng.normal(0, .28); top = mix(cd * one, cm, smooth(-.9, .9, low + .4 * midf + tone + .45 * (r3 - .5)))
    top = mix(top, cl, .34 * smooth(.1, 1.2, midf + .3 * low + tone) + .16 * smooth(.7, 1.15, rho)); lum = 1 + .075 * fine + .05 * grain + .13 * (r5 - .5) + .10 * (r4 - .5) + .26 * (pillow(m3, .0032 * k) - .6) + .06 * (sat(dV / .004) - .7) - .13 * (g(dS, .0021 * k) - .15); top = top * lum[:, None]; crease = np.maximum(g(m3, .00042 * k) * (.34 + .40 * q3), np.where(oV < 2.5, 1.1, .8) * g(dV, hw + .00034 * k) * (oV > 1.5))
    top = mix(top, cl, .10 * g(dV, hw + .0008 * k)); top = top * (1 - .40 * crease - .12 * v4)[:, None]; vc = C["vein_y"] if yg else C["vein"]; top = mix(top, vc, np.clip(.50 * v1 * (1 - .75 * tV) * (.86 + .18 * fine + .10 * midf) + np.where(oV < 2.5, .17, .06) * v2 * (1 - .6 * tV) * (.8 + .3 * midf), 0, .92))
    dot = g(c5, 1.0e-4) * (r5 > .55); top = top * (1 - .20 * dot * (1 - v1))[:, None]; mask = mk; din = (cv2.distanceTransform(mask, cv2.DIST_L2, 5) * px)[pad]; edge = smooth(.0011, .0002, din + .00025 * N(120, 2)); tipd = cKDTree(leaf.teeth).query(P, workers=2)[0]
    top = mix(top, C["margin"], .62 * edge + .14 * smooth(.005, .0, din)); top = mix(top, C["callus"], .85 * smooth(.0010, .0004, tipd))
    # ---- lower side
    bot = mix(C["under_dk"] * one, C["under"], smooth(-.9, .8, low + .5 * midf)); bot = bot * (1 + .06 * fine + .05 * grain + .10 * (r5 - .5) + .08 * (r4 - .5))[:, None] * (.86 + .14 * sat(e4 / .0004) * sat(dV / .0006))[:, None]
    bot = mix(bot, C["vein_un"], np.clip(.92 * np.where(oV < 1.5, smooth(2.1, 1.0, dV / hw), 0) + .85 * np.where(oV > 1.5, smooth(2.0, .9, dV / hw), 0) + .62 * g(e3, w3 * 1.35) * (.6 + .4 * q3) + .40 * g(e4, w4 * 1.2) + .14 * v5, 0, .96)); bot = mix(bot, C["margin"], .45 * edge)
    if yg:
        bot = bot * .65 + C["young_lt"] * .35
    rough = .60 + .11 * midf + .07 * low + .04 * fine + .05 * (r5 - .5) - .06 * sat(e3 / .0015) + .13 * v1 + .10 * v2 + .05 * v3 + (.04 if yg else 0)
    tr = mix(srgb2lin((146, 172, 54)) * one, srgb2lin((118, 150, 42)), smooth(-.8, .8, low + .4 * midf)); tr = tr * (1 + .07 * fine + .10 * (r5 - .5) + .10 * (r4 - .5) + .08 * grain)[:, None] * (1 - .12 * dot)[:, None]
    tr = mix(tr, srgb2lin((188, 206, 96)), np.clip(.50 * v3 + .34 * v4 + .12 * v5 + .62 * v2, 0, .9)); tr = mix(tr, srgb2lin((226, 234, 172)), .55 * smooth(2.0, 1.1, dV / hw) * (oV < 2.5))    # the ribs add a second layer there
    f = dict(P=P, dV=dV, hw=hw, oV=oV, dP=dP, e3=e3, e4=e4, i3=i3, i4=i4, r3=r3, r4=r4, din=din, low=low, midf=midf, fine=fine, grain=grain, rho=rho, v1=v1, v2=v2, v3=v3, v4=v4)
    if age in ("old", "dead"):
        top, bot, rough, tr, dh = senesce(leaf, f, C, N, rng, top, bot, rough, tr, severity, age); H0, H1 = H0 + dh, H1 + dh
    # ---- hairs, dust, mildew, scars
    hr = strokes(leaf, res, rng, int((9000 if yg else 6200 if age != "dead" else 1500) * leaf.area / .024))[pad]; top = mix(top, C["hair"], (.42 if yg else .27) * hr); hr2 = strokes(leaf, res, rng, int(8000 * leaf.area / .024), .8)[pad]; bot = mix(bot, C["hair"], .42 * hr2 * (.3 if age == "dead" else 1)); rough = rough + .10 * hr
    dust = smooth(.45, 1.35, N(6, 4) + .45 * N(110, 2)) * (.05 if yg else .11) + .05 * smooth(.6, .0, sat(e4 / .0004)) * smooth(0, 1, N(5, 3)); top = mix(top, C["dust"], dust); rough = rough + .7 * dust
    for _ in range(int(rng.poisson(4 if not yg else 1))):                                       # healed scratches, feeding marks, corky specks
        c = P[rng.integers(n)]; a = rng.uniform(.0003, .0012); d = np.hypot((P[:, 0] - c[0]) * rng.uniform(.6, 1.6), P[:, 1] - c[1]) * (1 + .3 * midf); top = mix(top, C["ygreen"], .5 * smooth(a * 2.6, a, d)); top = mix(top, C["tan"], .8 * smooth(a * 1.1, a * .7, d)); bot = mix(bot, C["tan"], .5 * smooth(a * 1.1, a * .7, d))
    m = mildew if mildew is not None else {"old": int(rng.integers(3, 6 + int(26 * severity))) if rng.random() < .75 else 0, "mature": int(rng.integers(1, 5)) if rng.random() < .15 else 0}.get(age, 0); pm = np.zeros(n, np.float32); ctr = P[rng.integers(0, n, 3)]
    for _ in range(m):                                                                           # powdery mildew: soft white discs with feathery rims, clustered
        c = ctr[rng.integers(3)] + rng.normal(0, .11 * W, 2) if rng.random() < .6 else P[rng.integers(n)]; a = rng.uniform(.0018, .0062) * k * (1.4 if rng.random() < .15 else 1); d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) / a; pm = np.maximum(pm, smooth(1.35, .25, d + .30 * f["fine"] + .22 * midf) * rng.uniform(.35, .85))
    if m:
        pm = pm * np.clip(.72 + .30 * N(330, 2) + .25 * grain, 0, 1) * (1 - .35 * v1); top = mix(top, C["mildew"], .78 * pm); bot = mix(bot, C["mildew"], .18 * pm); rough = rough + .35 * pm; tr = tr * (1 - .3 * pm)[:, None]
    # ---- to images, extended beyond the outline so that mip levels do not bleed
    ix = distance_transform_edt(~pad, return_distances=False, return_indices=True); ext = lambda a: (lambda o: o[ix[0], ix[1]])(np.stack([full(a[:, c]) for c in range(3)], -1) if a.ndim == 2 else full(a)); up = lambda im: im[::-1]
    gk = lambda h: cv2.GaussianBlur(ext(h * wr), (0, 0), .55 if res >= 2048 else .4)
    return dict(top=lin2srgb8(up(ext(np.clip(top, 0, 1)))), bottom=lin2srgb8(up(ext(np.clip(bot, 0, 1)))), normal=up(normal_map(gk(H0), px)), normalf=up(normal_map(gk(H1), px)), rough=(255 * np.clip(up(ext(rough)), .05, 1)).astype(np.uint8), trans=lin2srgb8(up(ext(np.clip(tr, 0, 1)))))


def senesce(leaf, f, C, N, rng, top, bot, rough, tr, sev, age):
    """Old leaf: chlorosis from the margin and between the veins, angular vein-bound patches, tan to brown dry margin. Dead leaf: papery brown."""
    W = leaf.W; one_ = np.ones_like(top); n1, n2, n3 = N(4, 3), N(18, 3), N(90, 2); vein = np.clip(g_(f["dV"], .0009 * leaf.k * (1.1 + .5 * n1) + f["hw"]) * np.where(f["oV"] < 1.5, 1.1, .8) + .50 * g_(f["e3"], .00042 * leaf.k) * (.7 + .4 * n2) + .22 * g_(f["e4"], .00022), 0, 1.1); edge = 1 - np.clip(f["din"] / (.26 * W), 0, 1); c3 = f["r3"] - .5; c4 = f["r4"] - .5
    if sev > .3 and age == "old" and rng.random() < .6:                                     # downy-mildew-like mosaic: whole cells turn yellow, sharp borders on the small veins
        cm = lambda ids, x: (np.bincount(ids, x) / np.maximum(np.bincount(ids), 1))[ids].astype(np.float32); q = .30 * cm(f["i3"], N(22, 3)) + .26 * cm(f["i3"], N(4, 2)) + .55 * c3 + .62 * cm(f["i4"], N(34, 3)) + .40 * c4 + .30 * edge; down = smooth(-.10, .22, q - np.quantile(q, 1 - np.clip(.10 + .62 * sev, 0, .8)))
    else:
        down = np.zeros_like(n1)
    mosaic = rng.uniform(.15, .75); inter = rng.uniform(.35, .8); prog = 1.35 * sev - .52 + .62 * edge ** 1.3 + .34 * n1 + .10 * n2 + mosaic * (.55 * c3 + .45 * c4) - inter * vein
    yel = smooth(-.02, .42, prog - .35 * (down.max() > 0)); full = np.maximum(smooth(.32, .95, prog), down * np.clip(.62 + .5 * c4 + .35 * c3 + .2 * n2, 0, 1) * (1 - .55 * np.clip(vein, 0, 1))); yel = np.maximum(yel, down * (1 - .38 * np.clip(vein, 0, 1))); pale = smooth(.75, 1.2, prog + .25 * n2 + .2 * c4) * rng.uniform(.3, .9)
    dry = (1 - np.clip(f["din"] / ((.018 + .085 * sev) * W), 0, 1)) * smooth(.25, .6, f["rho"]) + .62 * n1 + .24 * n2 + .10 * n3 + .20 * c4 + .55 * sev - .78 - .15 * vein; br = smooth(.13, .20, dry + .06 * N(260, 2)) ; ang = smooth(.30, .36, f["r4"] * .75 + .25 * f["r3"] + .22 * n1 + .1 * n2 - 1.0 + .38 * sev) * (rng.random() < .7); br = np.maximum(br, ang * .9 * (1 - .8 * np.clip(vein, 0, 1)))
    halo = smooth(-.28, .10, dry) * (1 - br); rim = np.exp(-((dry - .18) / .040) ** 2) * (age == "old") * np.clip(.6 + .6 * n2, 0, 1); wr = 0.0
    if age == "old" and leaf.damage() is not None:                                              # the same dead tissue, holes and tears as in the mesh
        bd = leaf.dryness(f["P"]).astype(np.float32) + .013 * n3 + .009 * N(210, 2); ct = leaf.cut(f["P"]).astype(np.float32) + .0007 * n2; near = smooth(.0030, .0012, ct) * (f["din"] > .004); bd_ = smooth(-.008, .016, bd); br = np.maximum(np.maximum(bd_, near), br * (f["din"] > .012) * (bd > -.25)); halo = np.maximum(smooth(-.17, -.004, bd + .03 * n2), smooth(.009, .002, ct)) * (1 - br)
        rim = np.maximum(np.exp(-((bd - .006) / .013) ** 2), .8 * near * smooth(.0008, .0022, ct)); wr = np.maximum(bd_, near) * (4.2e-4 * (1 - 2.2 * np.abs(N(48, 2))) + 1.7e-4 * (1 - 2.2 * np.abs(N(120, 2))))
    if age == "dead":
        yel, full, pale = np.ones_like(yel), np.ones_like(yel), .4 * smooth(0, 1, n2); br = smooth(-2.1, -1.3, n1 + .4 * n2 + .55 * edge); halo = halo * 0
    yl = mix(C["ygreen"] * np.ones_like(top), C["yellow"], full); yl = mix(yl, C["pale"], .75 * pale); t2 = mix(top, yl * (1 + .07 * f["fine"] + .06 * f["grain"] + .10 * c4)[:, None], .93 * np.clip(yel + .55 * halo, 0, 1)); t2 = mix(t2, top, .45 * np.clip(f["v1"] + f["v2"], 0, 1) * (1 - full))
    bc = mix(C["tan"] * np.ones_like(top), C["brown"], smooth(-1.4 if age == "old" else -.9, 1.6 if age == "old" else 2.1, n1 * .8 + .8 * n2 + .35 * n3 + .5 * c4 + (.10 if age == "dead" else 0))); bc = mix(bc, C["brown_dk"], (.6 if age == "old" else .45) * smooth(.3, 1.3, n2 + .6 * n3 - .3 * n1)); bc = mix(bc, C["grey"], (.35 if age == "old" else .25) * smooth(.2, 1.1, N(9, 3))); bc = bc * (1 + .12 * n3 + .08 * f["grain"])[:, None]
    bc = mix(bc, C["brown_dk"], .42 * np.clip(f["v3"] + .5 * f["v4"], 0, 1)); bc = mix(bc, C["tan"] * 1.08 if age == "dead" else C["brown"], .55 * np.clip(f["v1"] + f["v2"], 0, 1)); t2 = mix(t2, bc, .97 * br); t2 = mix(t2, C["brown_dk"], .60 * rim)
    if age == "dead" and sev < .9:                                                               # freshly dried: ochre tissue, the main veins stay green for a few days
        gv = np.clip((.95 - sev) * 2.2, 0, 1) * np.where(f["oV"] < 2.5, 1.0, .35) * g_(np.maximum(f["dV"] - f["hw"], 0), .0015 * leaf.k * np.clip(1 + .8 * n1 + .4 * n2, .2, 2)) * np.clip(1.15 - .75 * f["rho"] + .5 * n1, 0, 1)
        neck = smooth(1.0, .15, f["rho"] + .22 * n1 + .08 * n2); t2 = mix(t2, C["grey"] * np.array([.86, .80, .66]), .55 * (1 - neck)); t2 = mix(t2, one_ * (.55 * C["yellow"] + .45 * C["ygreen"]) * np.array([.92, .88, .74]), np.clip(1.6 * (1 - sev), 0, .8) * neck * (.55 + .45 * smooth(-.9, 1.0, n2))); t2 = mix(t2, C["mid"] * .35 + C["ygreen"] * .65, .88 * gv); br = br * (1 - .7 * gv)
    b2 = mix(bot, yl * 1.02, .72 * yel); b2 = mix(b2, bc * 1.10, .93 * br); b2 = mix(b2, C["brown_dk"], .3 * rim); ro = rough + .10 * yel + .26 * br; tr2 = mix(tr, srgb2lin((178, 150, 66)), .85 * yel); tr2 = mix(tr2, srgb2lin((132, 100, 62)), .95 * br); dh = br * (1.5e-4 * N(46, 3) + 6e-5 * N(150, 2)) + wr
    if age == "dead":                                                                            # wrinkles along the radial veins, between them crinkles
        th = np.arctan2(f["P"][:, 0], f["P"][:, 1]); rw = lambda a, r: (lambda G: map_coordinates(G, [2 + (th + np.pi) / 6.2832 * a + .5 * n2, 2 + f["rho"] / 1.7 * r + .3 * n1], order=3, mode="nearest"))(rng.normal(0, 1, (a + 5, r + 5)))
        w1, w2, w3 = 1 - 2 * np.abs(rw(70, 10)), 1 - 2 * np.abs(rw(170, 26)), 1 - 2.2 * np.abs(N(60, 2)); dh = dh + smooth(.03, .25, f["rho"]) * (4.5e-4 * w1 + 1.6e-4 * w2 + 2.2e-4 * w3); t2 = t2 * (1 + .13 * w1 + .10 * w3 + .05 * w2)[:, None]
    return t2, b2, ro, tr2, dh


def g_(d, w):
    return np.exp(-(d / w) ** 2)


# ---- petiole ---------------------------------------------------------------------------------------------------------------------------
PETIOLE = dict(cuc_petiole=((152, 176, 94), (124, 152, 68), (184, 198, 130), .58, 14), cuc_petiole_old=((172, 168, 92), (142, 126, 66), (196, 188, 130), .60, 60), cuc_petiole_dead=((140, 104, 64), (98, 68, 42), (178, 146, 100), .85, 40))


def petiole_textures(kind="cuc_petiole", seed=0, res=1024):
    """Seamless: u around the stalk (5 ribs), v along it, one repeat = PETIOLE_TILE. dict(albedo, normal, rough). Files: stem_<kind>_*."""
    b, c2, st, ro, sp = PETIOLE[kind]; rng = np.random.default_rng(seed + 5 * list(PETIOLE).index(kind)); b, c2, st = (srgb2lin(x) for x in (b, c2, st)); N = lambda c, o=3: value_noise((res, res), c, rng, o, wrap=True); u = np.linspace(0, 1, res, endpoint=False)[None].repeat(res, 0)
    rib = np.cos(2 * np.pi * 5 * u); line = value_noise((8, res), 34, rng, 2, wrap=True).mean(0)[None].repeat(res, 0) + .4 * N(12); a = mix(c2 * np.ones((res, res, 3), np.float32), b, .35 + .55 * smooth(-.9, .7, rib * .7 + .7 * N(6))); a = mix(a, st, .20 * smooth(.35, 1.0, rib + .25 * line)); a = a * (1 + .06 * line + .07 * N(120, 2))[..., None]; y, x = np.mgrid[0:res, 0:res]
    for _ in range(sp):
        p = rng.uniform(0, res, 2); r = rng.uniform(2, 9); d = np.hypot((np.abs(x - p[0]) + res / 2) % res - res / 2, ((np.abs(y - p[1]) + res / 2) % res - res / 2) * .5); a = mix(a, c2 * .6, .55 * smooth(r, r * .5, d))
    im = np.zeros((res, res), np.uint8)
    for _ in range(420):                                                              # hair bases and hairs
        p = rng.uniform(0, res, 2); an = rng.uniform(0, 6.28); L = rng.uniform(.4, .9); q = p + [np.cos(an) * L * res / 17, np.sin(an) * L * res / 60]; cv2.line(im, tuple(np.int32(p * 16)), tuple(np.int32(q * 16)), int(rng.integers(90, 230)), 2, cv2.LINE_AA, 4)
    a = mix(a, srgb2lin((214, 222, 196)), .40 * im.astype(np.float32) / 255 * (0.3 if "dead" in kind else 1)); h = 4e-5 * line + 1.4e-5 * N(90, 2) + (6e-5 * N(20) if "dead" in kind else 0)
    return dict(albedo=lin2srgb8(np.clip(a, 0, 1)), normal=normal_map(h[::-1], .035 / res)[::-1], rough=(255 * np.clip(ro + .07 * N(20), .1, 1)).astype(np.uint8))


def stalk_hairs(P, rad, rng, density=600000, length=.0015, mat="hair"):
    """Stiff spreading hairs on a tube: density per m2 (thicker than strawberry_organs.tube_hairs)."""
    s = arclen(P); r = np.broadcast_to(rad, len(P)); n = int(2 * np.pi * r.mean() * s[-1] * density); T, N, B = curve_frames(P); u = rng.uniform(0, s[-1], n); th = rng.uniform(0, 2 * np.pi, n); at = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1)
    D = unit(np.cos(th)[:, None] * at(N) + np.sin(th)[:, None] * at(B)); return hairs(at(P) + D * (np.interp(u, s, r) * .94)[:, None], unit(D - .15 * at(T)), length, 3.6e-5, rng, mat, bend=.15, seg=2)


def petiole_path(length, elev, end, seed=0, n=44, yaw=0.0):
    """Centre line that leaves the origin to +Y with angle `elev` above the horizontal and ends with angle `end` (both rad)."""
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, n); a = elev + (end - elev) * t ** 1.5 + .06 * curve_noise(n, 2, rng) * np.sin(np.pi * t); y = yaw * t + .05 * curve_noise(n, 2, rng) * np.sin(np.pi * t); D = np.stack([np.cos(a) * np.sin(y), np.cos(a) * np.cos(y), np.sin(a)], 1); P = np.zeros((n, 3)); P[1:] = np.cumsum(.5 * (D[1:] + D[:-1]), 0) * length / (n - 1); return P


def leaf_organ(leaf, seed=0, age="mature", length=None, diameter=None, elev=None, end=None, tilt=None, roll=None, yaw=None, scale=1.0, lod=0, hair=True, shape=None, path=None, aged_petiole=False, hair_density=1.0, order=None):
    """Petiole + blade as (list of Mesh, info). Petiole base = origin, the leaf leaves to +Y, gravity = -Z (rotate about Z for the azimuth).
    Material keys: "leaf:<key>", "cuc_petiole" (aged_petiole=True: "cuc_petiole_old" / "cuc_petiole_dead" for those ages) and "hair" (LOD0, hair=True).
    elev / end: petiole angle above the horizontal at the stem / at the blade; tilt: pitch of the midrib below the horizontal; path: own centre line (n, 3) that starts at the origin.
    order: leaf number from the top, sets how far a mature blade sags (without it the tilt decides: upper leaves are flatter than lower ones)."""
    rng = np.random.default_rng(seed); U = rng.uniform; R4 = dict(mature=((.45, .95), (-.1, .45), (.45, 1.05)), young=((.7, 1.15), (.35, .8), (-.1, .5)), old=((.05, .5), (-.9, -.2), (.9, 1.35)), dead=((-.3, .2), (-1.45, -.9), (1.2, 1.55)))[age]
    length = length or U(.08, .20) * (1 if age != "young" else .6); diameter = diameter or U(.0056, .0078) * (leaf.W * scale / .2) ** .35 * (.78 if age == "dead" else 1); elev = U(*R4[0]) if elev is None else elev; end = U(*R4[1]) if end is None else end; tilt = U(*R4[2]) if tilt is None else tilt; roll = rng.normal(0, .16) if roll is None else roll; yaw = rng.normal(0, .18) if yaw is None else yaw
    az = rng.normal(0, .1); ph = rng.uniform(0, 6.28); rh = np.random.default_rng(seed + 5); Pf = petiole_path(length, elev, end, seed + 3, 46, yaw * .5) if path is None else np.asarray(path, float); d = unit(Pf[-1] - Pf[-3]); P = Pf if lod == 0 else resample(Pf, 16 if lod == 1 else 7); s = arclen(P); length = s[-1]; t = s / s[-1]; r = .5 * diameter; rad = r * np.interp(t, [0, .035, .10, .5, .93, 1], [1.45, 1.28, 1.05, .95, .92, .80])
    dry = {"dead": .16, "old": .12}.get(age, .115); prof = lambda th, q: 1 + dry * np.cos(5 * th + ph * 0) - (.05 + dry * .5) * np.exp(-((((th - ph) % (2 * np.pi)) - np.pi) / .5) ** 2) + (.03 + (.07 if age == "dead" else 0)) * np.sin(q * 160 + ph) * np.cos(2 * th - ph)
    pm = "cuc_petiole" + ({"old": "_old", "dead": "_dead" if getattr(leaf, "sev", 1.0) > .85 else "_old"}.get(age, "") if aged_petiole else ""); out = [tube(P, rad, {0: 30, 1: 12, 2: 6}[lod], pm, prof if lod < 2 else None, uv_scale=(1.0, 1 / PETIOLE_TILE))]
    if hair and lod == 0 and age != "dead":
        out.append(stalk_hairs(P, rad * .97, rh, 600000 * hair_density * (1.4 if age == "young" else 1)))
    hz = unit(np.array([d[0], d[1], 0]) + np.array([0, 1e-6, 0])); a = np.arctan2(hz[0], hz[1]) + yaw * .5 + az; hz = np.array([np.sin(a), np.cos(a), 0]); fwd = hz * np.cos(tilt) - np.array([0, 0, np.sin(tilt)]); up = hz * np.sin(tilt) + np.array([0, 0, np.cos(tilt)])
    F = np.stack([np.cross(fwd, up), fwd, up], 1) @ rot([0, 1, 0], roll); sh = natural_shape(age, seed + 1, float(np.interp(tilt, [.25, .80], [0, 1]) if order is None else np.interp(order, [4, 9], [0, 1]))) if shape is None else shape; at = P[-1] + d * r * .15 + F @ np.array([0, 0, .35 * r]); m = leaf.mesh(sh, lod); out.append(m.transform(R=F, s=scale, t=at))
    if hair and lod == 0:
        out.append(leaf.hair_mesh(sh, hair_density * {"young": 1.5, "dead": .35}.get(age, 1.0)).transform(R=F, s=scale, t=at))
    g = P[int(np.searchsorted(s, min(.04, .4 * length)))]; ar = leaf.area * scale ** 2; mass = ar * {"dead": .06, "old": .20}.get(age, .23) + np.pi * r * r * length * (900 if age != "dead" else 250)   # fresh blade about 230 g/m2 (assumed)
    return out, dict(path=P, base=P[0], axis=unit(P[2] - P[0]), detach=P[0].tolist(), grasp=g.tolist(), diameter=float(diameter), length=float(length), mass=float(mass), stage=age, blade_width=float(leaf.W * scale), blade_origin=at, blade_frame=F, shape=sh)


# ---- bank ------------------------------------------------------------------------------------------------------------------------------------
def save_tex(d, key, T):
    for k, v in T.items():
        f = f"{d}/{key}_{k}." + ("png" if k.startswith("normal") else "jpg"); cv2.imwrite(f, v[..., ::-1] if v.ndim == 3 else v, [cv2.IMWRITE_JPEG_QUALITY, 94] if f.endswith("jpg") else [])


def _job(a):
    d, age, i, res, sev, lods = a; cv2.setNumThreads(2); seed = 20000 + 100 * AGES.index(age) + i * 7; rng = np.random.default_rng(seed); W = {"mature": rng.uniform(.18, .27), "young": rng.uniform(.14, .17), "old": rng.uniform(.18, .26), "dead": rng.uniform(.16, .22)}[age]
    lf = CucumberLeaf(seed, W); lf.key = f"{age}_cuc{i}"; lf.age = age; lf.sev = sev
    if res:
        save_tex(d, lf.key, textures(lf, res, age, seed, sev))
    for l in lods:
        lf.layout(l)
    return age, lf


def build_leaf_bank(d="out/cucumber/textures", res=2048, n=(6, 3, 5, 5), workers=5, lods=(0, 1, 2)):
    """Leaves and textures in parallel. n = number per age (mature, young, old, dead). Writes <key>_{top,bottom,rough,trans}.jpg, <key>_{normal,normalf}.png, stem_cuc_petiole*.* and leaf_bank.pkl"""
    os.makedirs(d, exist_ok=True); n = n if not isinstance(n, dict) else [n.get(a, 0) for a in AGES]; jobs = [(d, age, i, res, {"old": float(np.interp(i, [0, max(1, m - 1)], [.22, .85])), "dead": float(np.interp(i, [0, m // 2, max(1, m - 1)], [.45, .66, 1.0]))}.get(age, 0.0), lods) for age, m in zip(AGES, n) for i in range(m)]
    cv2.setNumThreads(1)                                                                       # stops the OpenCV threads of the parent, they crash forked workers
    with ProcessPoolExecutor(workers) as ex:
        res_ = list(ex.map(_job, jobs))
    for k in PETIOLE:
        save_tex(d, "stem_" + k, petiole_textures(k))
    bank = {}
    for age, lf in res_:
        bank.setdefault(age, []).append(lf)
    pickle.dump(bank, open(f"{d}/leaf_bank.pkl", "wb")); return bank


def load_leaf_bank(d="out/cucumber/textures"):
    return pickle.load(open(f"{d}/leaf_bank.pkl", "rb"))


if __name__ == "__main__":
    from sfgen import cucumber_leaf as M                                       # pickle the class under its package name, not as __main__
    M.build_leaf_bank(sys.argv[1] if len(sys.argv) > 1 else "out/cucumber/textures", int(sys.argv[2]) if len(sys.argv) > 2 else 2048)
