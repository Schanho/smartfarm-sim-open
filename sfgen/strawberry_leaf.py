"""Strawberry leaflet: geometry (crenate teeth, pleats) and matching 2K textures from one vein skeleton.

Every point of a half blade is P(q, r): q runs along the margin from base (0) to apex (1), r runs along a secondary vein from the
midrib (0) to the margin (1). Lines of constant q at a tooth tip ARE the secondary veins, so geometry and textures always agree.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.spatial import cKDTree

from .meshkit import Mesh, curve_noise, rot, value_noise


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


class Leaflet:
    def __init__(self, seed, L=0.075, W=0.064, teeth=10, kind="terminal", ab=None):       # ab: exponents of the outline at the base and at the tip
        self.rng = np.random.default_rng(seed); rng = self.rng
        self.L, self.W, self.kind = L, W, kind
        a, b = rng.uniform(0.55, 0.74), rng.uniform(0.40, 0.50)
        if kind != "terminal":
            a *= 0.86
        if ab is not None:
            a, b = ab
        tm = a / (a + b); wmax = tm ** a * (1 - tm) ** b
        self.asym = {1: 1.0, -1: 1.0} if kind == "terminal" else {1: 1.13, -1: 0.87} if kind == "right" else {1: 0.87, -1: 1.13}
        self.tooth_h = rng.uniform(0.40, 0.54)
        self.sides = {}
        for sg in (1, -1):
            t = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 1200))
            t = t ** 1.0
            w = 0.5 * W * self.asym[sg] * t ** a * (1 - t) ** b / wmax
            w = w * (1 + 0.035 * curve_noise(len(t), 4, rng) * np.sin(np.pi * t))
            E = np.stack([sg * w, t * L], 1)
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]); S = s[-1]; q = s / S
            n = teeth + int(rng.integers(-1, 2))
            q0 = rng.uniform(0.27, 0.36) if self.asym[sg] <= 1 else rng.uniform(0.20, 0.28)
            half_apex = 0.034
            wts = np.interp(np.linspace(0, 1, n), [0, 0.25, 0.6, 1], [0.80, 1.08, 1.1, 0.72]) * rng.uniform(0.86, 1.14, n)
            notch = q0 + np.concatenate([[0], np.cumsum(wts)]) / wts.sum() * (1 - half_apex - q0)
            peak = notch[:-1] + np.diff(notch) * rng.uniform(0.62, 0.74, n)
            nb = max(1, int(round(q0 / np.diff(notch).mean() * 0.62)))
            base_v = np.linspace(0, notch[0], nb + 2)[1:-1] + 0.01
            veins = np.concatenate([base_v, peak])
            # midrib origin of each vein
            cot = 1 / np.tan(np.radians(np.interp(q, [0, 0.35, 1], [62, 47, 33]) + rng.uniform(-3, 3)))
            m = t - np.abs(E[:, 0]) / L * cot
            m = 0.5 * (m + np.sqrt(m * m + 0.0016)) - 0.02 * (1 - q)          # soft clamp at the base
            m = np.maximum.accumulate(np.clip(m, 0, 1)); m = np.clip(m * (1 - q) + q * m, 0, 1); m[-1] = 1.0
            self.sides[sg] = dict(E=E, q=q, S=S, notch=notch, peak=peak, half_apex=half_apex, veins=veins, m=m,
                                  psi=PchipInterpolator(np.concatenate([[-0.25], veins, [1.0]]), np.arange(-1, len(veins) + 1).astype(float)))
        self.arc = rng.uniform(0.05, 0.10)

    # ---- flat map ------------------------------------------------------------------------------
    def tooth(self, sd, q):
        """Outward displacement / tooth spacing and phase of the crenate margin."""
        no, pk = sd["notch"], sd["peak"]
        k = np.clip(np.searchsorted(no, q, side="right") - 1, 0, len(pk) - 1)
        a, b, p = no[k], no[k + 1], pk[k]
        up = np.clip((q - a) / (p - a), 0, 1); dn = np.clip((b - q) / (b - p), 0, 1)
        ph = np.where(q < p, 0.5 * up, 1 - 0.5 * dn)                            # rounded lobe, steeper on the apical side
        d = np.clip(1 - np.abs(2 * ph - 1) ** 2.3, 0, 1) ** 0.62
        d = d + 0.075 * np.exp(-((q - p) / (0.055 * (b - a))) ** 2)              # small mucro
        w = (b - a) * sd["S"]
        ap = q > no[-1]
        u = np.clip((q - no[-1]) / (1 - no[-1]), 0, 1)
        d = np.where(ap, np.clip(1 - (1 - u) ** 2.2, 0, 1) ** 0.62 + 0.08 * np.exp(-((1 - u) / 0.12) ** 2), d); w = np.where(ap, sd["half_apex"] * 2.2 * sd["S"], w)
        return np.where(q < no[0], 0, d), w, k

    def flat(self, sg, q, r, teeth=True):
        sd = self.sides[sg]
        E = np.stack([np.interp(q, sd["q"], sd["E"][:, i]) for i in (0, 1)], -1)
        M = np.stack([np.zeros_like(q), np.interp(q, sd["q"], sd["m"]) * self.L], -1)
        D = E - M; ln = np.linalg.norm(D, axis=-1, keepdims=True)
        P = M + D * r[..., None]
        P[..., 1] -= self.arc * ln[..., 0] * 4 * r * (1 - r) * 0.6                 # veins arch upward
        if teeth:
            d, w, _ = self.tooth(sd, q)
            e = 1e-3; Tg = np.stack([np.interp(np.clip(q + e, 0, 1), sd["q"], sd["E"][:, i]) - np.interp(np.clip(q - e, 0, 1), sd["q"], sd["E"][:, i]) for i in (0, 1)], -1)
            Tg /= np.maximum(np.linalg.norm(Tg, axis=-1, keepdims=True), 1e-9)
            Nn = np.stack([sg * Tg[..., 1], -sg * Tg[..., 0]], -1)
            ap = (q >= sd["notch"][-1])[..., None]
            Nn = np.where(ap, np.array([0, 1.0]), Nn); Tg = np.where(ap, 0.0, Tg)
            P = P + ((Nn * self.tooth_h + Tg * 0.26) * (d * w)[..., None]) * (r ** 5)[..., None]
        return P

    def grid(self, rows_per_tooth=16, cols=34):
        """q samples per side (denser at tooth tips and notches) and r samples."""
        out = {}
        for sg, sd in self.sides.items():
            qs = [np.linspace(0, sd["notch"][0], int(rows_per_tooth * 1.3), endpoint=False)]
            for a, b, p in zip(sd["notch"][:-1], sd["notch"][1:], sd["peak"]):
                n1 = int(rows_per_tooth * 0.6); n2 = rows_per_tooth - n1
                u = np.linspace(0, 1, n1, endpoint=False); v = np.linspace(0, 1, n2, endpoint=False)
                qs += [a + (p - a) * (0.35 * u + 0.65 * u ** 2), p + (b - p) * (1 - (1 - v) ** 1.6)]
            u = np.linspace(0, 1, max(4, rows_per_tooth // 2)); qs.append(sd["notch"][-1] + (1 - sd["notch"][-1]) * u ** 1.4)
            out[sg] = np.concatenate(qs)
        r = np.linspace(0, 1, cols); r = 0.65 * r + 0.35 * (1 - (1 - r) ** 2)
        return out, r

    # ---- relief carried by geometry ---------------------------------------------------------------
    def relief(self, sg, q, r, pleat=1.0):
        sd = self.sides[sg]; psi = sd["psi"](q); eps = 0.02
        P1 = self.flat(sg, np.clip(q + eps, 0, 1), r, False); P0 = self.flat(sg, np.clip(q - eps, 0, 1), r, False)
        dp = sd["psi"](np.clip(q + eps, 0, 1)) - sd["psi"](np.clip(q - eps, 0, 1))
        spc = np.linalg.norm(P1 - P0, axis=-1) / np.maximum(np.abs(dp), 1e-6)
        dome = np.abs(np.sin(np.pi * psi)) ** 0.70
        amp = 0.150 * np.minimum(spc, 0.0075) * smooth(0.0, 0.30, r) * (1 - 0.45 * smooth(0.75, 1.0, r))
        return pleat * amp * dome, psi, spc

    def mesh(self, shape, lod=0):
        """3D blade. shape: dict(fold, cup, bend0, bend1, twist, wave, roll, crumple, pleat)."""
        rpt, cols = {0: (16, 34), 1: (9, 16), 2: (5, 7), 3: (3, 5)}[lod]
        qs, r = self.grid(rpt, cols); rng = np.random.default_rng(int(self.rng.integers(1 << 31)) if False else shape.get("seed", 0))
        verts, uvs, faces, off = [], [], [], 0
        S = self.tex_size()
        for sg in (1, -1):
            Q, Rr = np.meshgrid(qs[sg], r, indexing="ij")
            P = self.flat(sg, Q, Rr); z, _, _ = self.relief(sg, Q, Rr, shape.get("pleat", 1.0))
            wv = curve_noise(400, shape.get("wave_n", 4), rng); wv = np.interp(Q, np.linspace(0, 1, 400), wv) * smooth(0, 0.12, Q)
            z = z + shape.get("wave", 0.03) * self.W * wv * Rr ** 2.2 * smooth(0, 0.25, 1 - Q)
            V = self.deform(P, z, shape)
            verts.append(V.reshape(-1, 3)); uvs.append(np.stack([0.5 + P[..., 0] / S, 0.06 + P[..., 1] / S], -1).reshape(-1, 2))
            n, m = Q.shape
            i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
            a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
            f = np.stack([a, b, c, d], -1).reshape(-1, 4) if sg > 0 else np.stack([a, d, c, b], -1).reshape(-1, 4)
            faces.append(f + off); off += n * m
        V = np.concatenate(verts); F = np.concatenate(faces); F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        if shape.get("crumple", 0) > 0:
            V = V + self.crumple(V, shape["crumple"], rng)
        # weld by flat position so that both halves share the midrib and get smooth normals
        U = np.concatenate(uvs); key = np.round(U * 2e5).astype(np.int64); _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        F = inv.reshape(-1)[F]; V = V[idx]; U = U[idx]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        return Mesh(V, F[ok], U, "leaf")

    def deform(self, P, z, sh):
        x, y = P[..., 0], P[..., 1]; L = self.L
        ax = np.abs(x)
        z = z + (np.sqrt(ax ** 2 + 0.0008 ** 2) - 0.0008) * np.tan(sh.get("fold", 0.15)) - sh.get("cup", 3.0) * ax ** 2
        roll = sh.get("roll", 0.0)
        if roll:                                                              # curl both margins (up > 0) for senescent blades
            k = roll / (0.5 * self.W); an = ax * k
            nx = np.where(an > 1e-6, np.sin(an) / np.maximum(k, 1e-9), ax); nz = (1 - np.cos(an)) / k
            x = np.sign(x) * (nx - z * np.sin(an)); z = nz + z * np.cos(an)
        ts = np.linspace(-0.05, 1.12, 300)
        kap = sh.get("bend0", 0.3) + (sh.get("bend1", 0.6) - sh.get("bend0", 0.3)) * smooth(0, 1, ts)
        kap = kap + sh.get("knee", 0.0) * np.exp(-((ts - sh.get("knee_t", 0.5)) / 0.11) ** 2) / 0.195       # knee: bend (rad) at one place of the blade
        kap = kap + sh.get("bendn", 0.0) * curve_noise(300, 3, np.random.default_rng(sh.get("seed", 0) + 7))
        th = -np.cumsum(kap) * (ts[1] - ts[0]); th -= np.interp(0, ts, th)
        cy = np.cumsum(np.cos(th)) * (ts[1] - ts[0]) * L; cz = np.cumsum(np.sin(th)) * (ts[1] - ts[0]) * L
        cy -= np.interp(0, ts, cy); cz -= np.interp(0, ts, cz)
        t = y / L; T = np.interp(t, ts, th); C = np.stack([np.zeros_like(t), np.interp(t, ts, cy), np.interp(t, ts, cz)], -1)
        tw = sh.get("twist", 0.0) * t
        X = np.stack([np.cos(tw), -np.sin(tw) * np.sin(T) * 0 + 0 * T, np.sin(tw)], -1)
        N = np.stack([-np.sin(tw), -np.sin(T), np.cos(T) * np.cos(tw)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
        return C + X * x[..., None] + N * z[..., None]

    def crumple(self, V, amp, rng):
        """Low-frequency 3D wrinkles for dry leaves."""
        out = np.zeros_like(V)
        for f, a in ((70, 1.0), (150, 0.5), (320, 0.22)):
            k = rng.normal(0, f, (6, 3)); ph = rng.uniform(0, 6.28, (6, 3))
            s = np.sin(V @ k.T)[:, :, None] if False else np.sin((V @ k.T)[:, :, None] + ph[None])
            out += a * s.mean(1)
        return amp * out

    # ---- textures ----------------------------------------------------------------------------------
    def tex_size(self):
        return 1.14 * max(self.L, self.W)

    def fields(self, res):
        """Vein-aligned fields on the texture grid (u right, v up; image row 0 = top)."""
        S = self.tex_size(); lo = 384
        pts, val = [], []
        for sg in (1, -1):
            q = np.linspace(0, 1, 360); r = np.linspace(0, 1.12, 60); Q, R = np.meshgrid(q, r, indexing="ij")
            P = self.flat(sg, Q, np.minimum(R, 1.0), False)
            E = self.flat(sg, Q, np.ones_like(Q), False); M = self.flat(sg, Q, np.zeros_like(Q), False)
            P = P + np.maximum(R - 1, 0)[..., None] * (E - M) * 1.0
            _, psi, spc = self.relief(sg, Q, np.minimum(R, 1))
            _, w, _ = self.tooth(self.sides[sg], Q)
            pts.append(P.reshape(-1, 2)); val.append(np.stack([Q, R, psi, spc, np.linalg.norm(E - M, axis=-1), np.full_like(Q, sg)], -1).reshape(-1, 6))
        pts = np.concatenate(pts); val = np.concatenate(val)
        g = (np.arange(lo) + 0.5) / lo
        X, Y = np.meshgrid((g - 0.5) * S, (g - 0.06) * S)
        out = []
        for sg in (1, -1):                                               # interpolate each half separately, no mixing across the midrib
            s = val[:, 5] == sg
            F = LinearNDInterpolator(pts[s] + 1e-9 * np.random.default_rng(0).normal(size=(s.sum(), 2)), val[s, :5])(X, Y)
            bad = np.isnan(F[..., 0]); tree = cKDTree(pts[s]); _, i = tree.query(np.stack([X[bad], Y[bad]], -1)); F[bad] = val[s][i, :5]
            out.append(np.stack([cv2.resize(F[..., k].astype(np.float32), (res, res), interpolation=cv2.INTER_CUBIC) for k in range(5)], -1))
        g = (np.arange(res) + 0.5) / res; X, Y = np.meshgrid((g - 0.5) * S, (g - 0.06) * S)
        F = np.where((X > 0)[..., None], out[0], out[1])
        return dict(x=X, y=Y, q=F[..., 0], r=F[..., 1], psi=F[..., 2], spc=F[..., 3], vlen=F[..., 4], S=S)

    def seeds_tertiary(self, rng, cell=0.0026):
        out = []
        for sg in (1, -1):
            sd = self.sides[sg]; nv = len(sd["veins"])
            for k in range(-1, nv + 1):
                for fr in (0.2, 0.5, 0.8):
                    for rr in np.arange(0.02, 1.1, 0.045):
                        ps = k + fr + rng.uniform(-0.10, 0.10)
                        qv = np.interp(ps, np.arange(-1, nv + 1), np.concatenate([[-0.25], sd["veins"], [1.0]]))
                        rv = rr + rng.uniform(-0.02, 0.02)
                        if 0 <= qv <= 1:
                            out.append(self.flat(sg, np.array([qv]), np.array([min(rv, 1.08)]), False)[0])
        P = np.array(out); keep = []; tree = cKDTree(P); alive = np.ones(len(P), bool)
        for i in rng.permutation(len(P)):
            if alive[i]:
                keep.append(i); alive[tree.query_ball_point(P[i], cell * rng.uniform(0.7, 1.05))] = False
        return P[keep]


def voronoi(X, Y, seeds):
    d, i = cKDTree(seeds).query(np.stack([X, Y], -1), k=2, workers=8)
    return (d[..., 1] - d[..., 0]) * 0.5, d[..., 0], i[..., 0]


def srgb2lin(c):
    c = np.asarray(c, np.float32) / 255.0; return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin2srgb8(c):
    c = np.clip(c, 0, 1); return (255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) + 0.5).astype(np.uint8)


def mix(a, b, w):
    return a * (1 - w[..., None]) + b * w[..., None]


# colours (sRGB 0-255), sampled by eye and pixel statistics from the farm video
PAL = dict(top_dark=(41, 61, 38), top_mid=(55, 80, 44), top_light=(80, 104, 54), young=(98, 130, 54), vein_top=(138, 156, 94),
           under=(142, 160, 116), under_dark=(120, 142, 96), vein_under=(186, 196, 140), margin=(150, 160, 84), tip=(120, 66, 44),
           yellow=(196, 178, 62), ygreen=(142, 152, 52), red=(128, 48, 42), purple=(96, 50, 58), brown=(112, 74, 42), brown_dk=(66, 44, 30),
           tan=(160, 122, 78))


def textures(leaf: Leaflet, res=2048, age="mature", seed=0, severity=0.5, style="mottle"):
    """dict of images (row 0 = top): top, bottom, normal, rough, trans. age: young | mature | old | dead"""
    rng = np.random.default_rng(seed); f = leaf.fields(res); C = {k: srgb2lin(v) for k, v in PAL.items()}
    x, y, q, r, psi, spc, vlen = (f[k].astype(np.float32) for k in ("x", "y", "q", "r", "psi", "spc", "vlen")); px = f["S"] / res
    N = lambda c, o=3, g=0.55: value_noise((res, res), c, rng, o, g)
    warpx, warpy = N(40, 2) * 0.00012, N(40, 2) * 0.00012
    d_sec = np.abs(psi - np.round(psi)) * spc + 0.00008 * N(60, 2)
    d_mid = np.abs(x + warpx)
    leaf_seeds = leaf.seeds_tertiary(rng); e3, c3, i3 = voronoi(x + warpx * 2.5, y + warpy * 2.5, leaf_seeds)
    span = f["S"]; n4 = int((span / 0.00085) ** 2); s4 = np.stack([rng.uniform(-span / 2, span / 2, n4), rng.uniform(-0.06 * span, 0.94 * span, n4)], 1)
    e4, c4, i4 = voronoi(x + warpx, y + warpy, s4)
    t = np.clip(y / leaf.L, 0, 1); rr = np.clip(r, 0, 1)
    w_mid = 0.00062 * (1 - 0.72 * t); w_sec = 0.00030 * (1 - 0.62 * rr); w3 = 0.000105; w4 = 0.00005
    g = lambda d, w: np.exp(-(d / w) ** 2)
    v1, v2 = g(d_mid, w_mid), g(d_sec, w_sec) * smooth(1.06, 0.98, r); v3, v4 = g(e3, w3), g(e4, w4)
    v3 = v3 * (0.55 + 0.45 * smooth(-0.6, 0.6, N(30, 2)))
    # height (m) seen from the upper side: veins sink in, cells bulge
    dome3 = np.sqrt(np.clip(e3 / 0.0011, 0, 1)); dome4 = np.sqrt(np.clip(e4 / 0.00035, 0, 1))
    h = 0.000120 * dome3 + 0.000026 * dome4 - 0.00016 * v1 - 0.00013 * v2 + 0.00003 * N(220, 2) + 0.00005 * N(18, 3)
    h = h - 0.00010 * g(d_sec, w_sec * 2.6) + 0.00006 * g(d_mid, w_mid * 3)
    # --- upper side
    lowf, midf, fine = N(4, 3), N(16, 3), N(260, 2)
    base = {"young": mix(C["young"] * np.ones((res, res, 3), np.float32), C["top_light"], smooth(-0.8, 0.9, lowf)),
            }.get(age, mix(C["top_dark"] * np.ones((res, res, 3), np.float32), C["top_mid"], smooth(-0.7, 0.8, lowf + 0.35 * midf)))
    top = base * (1 + 0.10 * fine + 0.10 * (dome3 - 0.6) * -1 + 0.05 * (rng.uniform(-1, 1, len(s4)).astype(np.float32)[i4]))[..., None]
    top = mix(top, C["top_light"], 0.30 * smooth(0.2, 1.1, midf))
    top = mix(top, C["vein_top"], np.clip(0.80 * v1 * (1 - 0.4 * t) + 0.46 * v2 * (1 - 0.5 * rr) + 0.10 * v3 + 0.035 * v4, 0, 0.92))
    top = mix(top, C["top_light"], 0.35 * g(d_sec, 0.0007) * (1 - rr * 0.5) + 0.35 * g(d_mid, 0.0014))
    # margin line and tooth tips: distance to the toothed outline
    mask = outline_mask(leaf, res); din = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * px
    edge = smooth(0.0009, 0.0001, din)
    tipd = tip_distance(leaf, x, y)
    top = mix(top, C["margin"], 0.38 * edge); top = mix(top, C["tip"], 0.75 * smooth(0.0011, 0.0003, tipd + 0.0002 * N(90, 2)))
    # --- under side
    bot = mix(C["under_dark"] * np.ones((res, res, 3), np.float32), C["under"], smooth(-0.8, 0.8, lowf + 0.5 * midf)) * (1 + 0.10 * fine)[..., None]
    bot = bot * (0.90 + 0.16 * dome3 * 0 + 0.14 * smooth(0, 0.0006, d_sec))[..., None]
    bot = mix(bot, C["vein_under"], np.clip(0.95 * g(d_mid, w_mid * 1.5) + 0.85 * g(d_sec, w_sec * 1.5) + 0.42 * g(e3, w3 * 1.5) + 0.16 * v4, 0, 0.96))
    bot = mix(bot, C["margin"], 0.3 * edge); bot = mix(bot, C["tip"], 0.6 * smooth(0.0011, 0.0003, tipd))
    rough = 0.47 + 0.05 * midf + 0.05 * fine - 0.05 * dome3 + 0.10 * v2 + 0.1 * v1
    trans = mix(srgb2lin((150, 178, 40)) * np.ones((res, res, 3), np.float32), srgb2lin((120, 158, 34)), smooth(-0.7, 0.7, lowf))
    trans = trans * (1 - 0.55 * np.clip(v1 + 0.7 * v2 + 0.35 * v3 + 0.12 * v4, 0, 1))[..., None] * (1 + 0.08 * fine)[..., None]
    if age in ("old", "dead"):
        cell = rng.normal(0, 1, len(leaf_seeds)).astype(np.float32)[i3]
        top, bot, rough, trans, h = senesce(leaf, f, C, N, rng, top, bot, rough, trans, h, din, d_sec, d_mid, e3, severity, age, cell, style)
    # dust, water marks, tiny scars on every leaf
    dust = smooth(0.35, 1.3, N(7, 4) + 0.5 * N(120, 2)) * 0.10
    top = mix(top, srgb2lin((176, 172, 150)), dust); rough = rough + 0.8 * dust
    top, bot = spots(top, bot, x, y, leaf, rng, C, n=int(rng.poisson(5)), lo=0.0002, hi=0.0007)
    nrm = normal_map(h, px)
    up = lambda im: im[::-1]
    return dict(top=lin2srgb8(up(top)), bottom=lin2srgb8(up(bot)), normal=up(nrm), rough=(255 * np.clip(up(rough), 0.05, 1)).astype(np.uint8),
                trans=lin2srgb8(up(trans)))


def outline(leaf, n=2400):
    a = leaf.flat(1, np.linspace(0, 1, n), np.ones(n)); b = leaf.flat(-1, np.linspace(1, 0, n), np.ones(n)); return np.concatenate([a, b])


def outline_mask(leaf, res):
    S = leaf.tex_size(); P = outline(leaf); uv = np.stack([0.5 + P[:, 0] / S, 0.06 + P[:, 1] / S], 1) * res
    m = np.zeros((res, res), np.uint8); cv2.fillPoly(m, [np.round(uv * 16).astype(np.int32)], 255, shift=4); return m


def tip_distance(leaf, x, y):
    T = [leaf.flat(sg, sd["peak"], np.ones(len(sd["peak"]))) for sg, sd in leaf.sides.items()] + [leaf.flat(1, np.array([1.0]), np.array([1.0]))]
    d, _ = cKDTree(np.concatenate(T)).query(np.stack([x, y], -1), workers=8); return d


def spots(top, bot, x, y, leaf, rng, C, n, lo, hi, col="brown", halo=True):
    for _ in range(n):
        sg = rng.choice([1, -1]); c = leaf.flat(sg, np.array([rng.uniform(0.1, 0.98)]), np.array([rng.uniform(0.15, 0.97)]), False)[0]
        a = rng.uniform(lo, hi); d = np.hypot((x - c[0]) * rng.uniform(0.8, 1.25), y - c[1])
        w = smooth(a * 1.15, a * 0.75, d)
        if halo:
            top = mix(top, C["ygreen"], 0.5 * smooth(a * 2.4, a, d))
        top = mix(top, C[col], 0.85 * w); bot = mix(bot, C[col], 0.6 * w)
    return top, bot


def senesce(leaf, f, C, N, rng, top, bot, rough, trans, h, din, d_sec, d_mid, e3, sev, age, cell, style="mottle"):
    """Old leaf, stages as in refs/strawberry/old_leaf: rim (S1 dull green, brown edge and tip), mottle (S2 yellow between green veins), yellow (S4a, specks, brown rim),
    redbrown (S4c red-purple tissue between green veins), rust (S4d/S5 tan to rust with green midrib); age "dead" = S6 dry and papery."""
    W = leaf.W; S = lambda c: srgb2lin(c); x, y = f["x"], f["y"]; r = np.clip(f["r"], 0, 1); n0, n1, n2, n3, n4 = N(2, 2), N(5, 3), N(16, 3), N(60, 3), N(170, 2)
    edge = np.clip(1 - din / (0.42 * W), 0, 1); a = rng.uniform(0, 6.28); side = (np.cos(a) * x + np.sin(a) * (y - leaf.L * .5)) / (0.5 * W)
    vw = 0.0013 * (1.25 - .7 * r) * (1 + .35 * n1); vein = np.maximum(np.exp(-(d_sec / vw) ** 2) * .85, np.exp(-(d_mid / .0030) ** 2)); vein = np.maximum(vein, .45 * np.exp(-(e3 / .00030) ** 2))
    base = .55 * edge + .30 * side + .28 * n0 + .16 * n1 + .07 * n2 + .05 * cell
    speck = .85 * smooth(.66, .90, N(230, 1) * .66 + .30 * n1 + .16 * edge + .16 * n3)                                     # dark pin points in loose groups
    rimw = (.0006 + .0034 * sev) * np.clip(1 + 1.2 * n1 + .7 * n2, .05, 3.0); rim = smooth(1.35, .55, din / np.maximum(rimw, 1e-5) + .16 * n3)
    ang = rng.uniform(-.9, 2.2) * rng.choice([-1, 1]); pc = np.array([np.sin(ang) * W * .46, leaf.L * (.52 + .44 * np.cos(ang))]); pr = rng.uniform(.10, .24) * W * (1 if style != "mottle" else .7)
    corner = smooth(1.12, .94, np.hypot(x - pc[0], y - pc[1]) / pr + .20 * n1 + .10 * n2 + .04 * n3 + .10 * vein)                    # one dead corner with a crisp dark border
    ylw = mix(S((186, 158, 44)) * np.ones_like(top), S((206, 160, 38)), smooth(-.5, .6, n1 + .3 * n2)); ygr = S((132, 146, 56)); tan = mix(S((150, 116, 70)) * np.ones_like(top), S((112, 76, 42)), smooth(-.5, .6, n2 + .5 * n1)); dk = S((62, 41, 27))
    if age == "dead":
        c = mix(S((158, 128, 88)) * np.ones_like(top), S((118, 82, 48)), smooth(-.45, .55, n1 + .45 * n2)); c = mix(c, S((78, 55, 36)), .8 * smooth(.05, .9, n0 + .5 * n2 + .25 * edge)); c = c * (1 + .14 * n3 + .08 * n4)[..., None]
        c = mix(c, S((96, 68, 42)), .55 * np.clip(vein, 0, 1)); c = mix(c, S((130, 130, 70)), .30 * smooth(.2, .9, -n0 + .4 * np.exp(-(d_mid / .004) ** 2)))
        t2, b2 = c, c * 1.12 + .01; br = np.ones_like(x); ye = br; tr = mix(trans, S((112, 74, 38)), .95 * br); rd = 0 * br
    else:
        if style == "rim":
            ye = .62 * smooth(-.25, 1.0, base + sev * 1.6 - .40 * vein); og = .25 * ye; rd = .10 * smooth(.5, 1.2, base + .5 * n2); keep = .72; rw = rng.uniform(.0016, .0042) * np.clip(.80 + 1.5 * n0 + .45 * n1 + .12 * n2 + 1.2 * smooth(.62, .98, y / leaf.L), .06, 3.2); rim = smooth(1.30, .70, din / np.maximum(rw, 1e-5) + .10 * n3); corner = corner * (rng.random() < .45)
            top = (.62 * top + .38 * top.mean(-1, keepdims=True) * np.array([1.02, 1.10, .62])) * 1.10
        elif style == "mottle":
            ye = smooth(-.35, .95, base + sev * .9 - .55 * vein); og = .35 * ye; rd = np.zeros_like(x); keep = .80
        elif style == "yellow":
            ye = smooth(-.75, .30, base + sev * .9 - .35 * vein); og = smooth(-.4, .5, base + sev * .9 - .1 * vein); rd = .30 * smooth(.35, 1.1, base + .4 * n2); keep = .96
        elif style == "redbrown":
            ye = .55 * smooth(-.4, .7, base + sev * .5 - .4 * vein); og = .5 * ye; rd = smooth(-.55, .55, base + sev * .8 - .95 * vein + .15 * n2); keep = .85
        else:
            ye = smooth(-.7, .3, base + sev - .75 * vein); og = np.ones_like(x); rd = .45 * smooth(-.2, .8, base + sev * .5 - .5 * vein); keep = .92
        t2 = mix(top * (1 - .06 * sev), mix(ygr * np.ones_like(top), ylw, og), keep * ye); t2 = mix(t2, mix(S((118, 60, 40)) * np.ones_like(top), S((92, 46, 46)), smooth(-.2, .7, n2)), .82 * rd)
        if style == "rust":
            ru = smooth(-.55, .45, base + sev * .9 - .60 * vein + .25 * n2); t2 = mix(t2, mix(S((146, 100, 48)) * np.ones_like(top), S((164, 132, 84)), smooth(-.3, .6, n1 - n2)), .86 * ru)
        t2 = t2 * (1 + .10 * n3 + .05 * n4)[..., None]; br = np.clip(np.maximum(rim, corner), 0, 1); bord = np.exp(-((br - .45) / .22) ** 2)
        b2 = mix(bot, ylw * 1.05, .62 * ye); b2 = mix(b2, S((128, 78, 58)), .45 * rd); t2 = mix(t2, dk, (.80 if style in ("yellow", "rust") else .22 if style == "rim" else .45) * speck); b2 = mix(b2, dk, .30 * speck)
        t2 = mix(t2, tan * (1 + .14 * n3)[..., None], .96 * br); b2 = mix(b2, tan * 1.12, .92 * br); t2 = mix(t2, ylw, .55 * smooth(.01, .06, br) * np.exp(-((br - .10) / .08) ** 2)) if style == "rim" else t2; t2 = mix(t2, dk, .55 * bord); b2 = mix(b2, dk, .40 * bord)
        tr = mix(trans, S((206, 172, 62)), .88 * ye); tr = mix(tr, S((140, 62, 32)), .7 * rd); tr = mix(tr, S((116, 74, 36)), .95 * br)
    rough2 = rough + .14 * ye + .26 * br; h2 = h + br * (.00016 * N(45, 3) + .00007 * N(150, 2)) + (.00010 * n3 if age == "dead" else 0)
    return np.clip(t2, 0, 1), np.clip(b2, 0, 1), rough2, tr, h2


def normal_map(h, px, strength=1.0):
    gy, gx = np.gradient(h.astype(np.float32), px); n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True); return (255 * (n * 0.5 + 0.5) + 0.5).astype(np.uint8)
