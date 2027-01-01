"""Strawberry fruit, calyx, flower, bud. Fruit hangs along -Z from the calyx centre (origin). Metres."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .meshkit import Mesh, curve_noise, frame_from_z, grid_faces, hairs, merge, rot, tube, unit, value_noise
from .strawberry_leaf import lin2srgb8, mix, normal_map, smooth, srgb2lin

PROFILES = {
    "conic": [(0, .035), (.2, .005), (.5, .02), (.80, .10), (.97, .25), (1.0, .38), (.92, .56), (.70, .76), (.42, .91), (.18, .98), (0, 1.0)],
    "long": [(0, .03), (.2, .005), (.5, .02), (.80, .09), (.96, .22), (1.0, .36), (.95, .55), (.78, .75), (.50, .91), (.22, .98), (0, 1.0)],
    "wedge": [(0, .05), (.2, .01), (.5, .0), (.84, .08), (1.0, .22), (.99, .38), (.90, .57), (.72, .76), (.48, .91), (.22, .98), (0, 1.0)],
    "round": [(0, .04), (.2, .01), (.5, .03), (.80, .13), (.97, .31), (1.0, .46), (.92, .63), (.73, .79), (.47, .915), (.22, .982), (0, 1.0)],
}
STAGE = {"ripe": 1.0, "deep": 1.12, "turning": 0.66, "pink": 0.50, "white": 0.30, "green": 0.08}


class Fruit:
    def __init__(self, seed, L=0.041, W=0.034, kind="conic", ripeness=1.0, n_achene=None):
        self.rng = np.random.default_rng(seed); rng = self.rng; self.L, self.W, self.rip = L, W, ripeness
        p = np.array(PROFILES[kind], float); p[1:-1, 0] *= rng.uniform(0.96, 1.04, len(p) - 2); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p * [W / 2, L], axis=0).T))]); s /= s[-1]
        v = np.linspace(0, 1, 800); self.v = v
        rr = PchipInterpolator(s, p[:, 0])(v); zz = PchipInterpolator(s, p[:, 1])(v)
        rr = gaussian_filter(np.concatenate([-rr[::-1], rr, -rr[::-1]]), 16)[800:1600]; zz = gaussian_filter(np.concatenate([2 * zz[0] - zz[::-1] * 0 - (zz[::-1] * 0 + zz[0]), zz, zz[::-1]]), 16, mode="nearest")[800:1600] if False else gaussian_filter(np.pad(zz, 800, mode="reflect"), 16)[800:1600]
        self.pr, self.pz = np.maximum(rr, 0) * W / 2, zz * L
        self.k = [(k, rng.normal(0, 0.055 / k), rng.uniform(0, 6.28), rng.uniform(0, 6.28)) for k in (2, 3, 4, 5, 7)]
        self.flat = (1 + rng.uniform(0.0, 0.10), 1 - rng.uniform(0.0, 0.10)); self.bend = rng.normal(0, 0.05, 2) * W
        self.sun = rng.uniform(0, 6.28)
        n = n_achene or int(rng.uniform(190, 260)); self.ach = self._achenes(n)

    def base(self, u, v):
        th = 2 * np.pi * u; r = np.interp(v, self.v, self.pr); z = np.interp(v, self.v, self.pz)
        m = 1 + sum(a * np.cos(k * th + p + 1.3 * np.sin(3 * v + q)) for k, a, p, q in self.k)
        c = self.bend[None] * (np.sin(np.pi * np.clip(v, 0, 1)) ** 2)[..., None]
        return np.stack([r * m * np.cos(th) * self.flat[0] + c[..., 0], r * m * np.sin(th) * self.flat[1] + c[..., 1], -z], -1)

    def _achenes(self, n):
        g = np.linspace(0, 1, 2000); dA = np.interp(g, self.v, self.pr) + 1e-5; cum = np.cumsum(dA); cum /= cum[-1]
        # achenes are denser near the tip: skew the area quantiles
        q = (np.arange(n) + 0.5) / n; q = 0.045 + 0.95 * q; q = q ** 0.93
        v = np.interp(q, cum, g); u = np.mod(np.arange(n) * 0.38196601 + self.rng.normal(0, 0.05 / np.sqrt(n), n), 1)
        v = np.clip(v + self.rng.normal(0, 0.006, n), 0.03, 0.992); return np.stack([u, v], 1)

    def maps(self, res=2048):
        """Displacement and colour maps, u around, row 0 = calyx end."""
        rng = np.random.default_rng(self.rng.integers(1 << 31)); H, Wd = res, res
        u = (np.arange(Wd) + 0.5) / Wd; v = (np.arange(H) + 0.5) / H; U, V = np.meshgrid(u, v); P = self.base(U, V)
        A = self.base(self.ach[:, 0], self.ach[:, 1]); d, i = cKDTree(A).query(P, k=2, workers=8); d1, d2, idx = d[..., 0], d[..., 1], i[..., 0]
        N = lambda c, o=3, g=0.55: value_noise((H, Wd), c, rng, o, g, wrap=True)
        cell = np.median(cKDTree(A).query(A, k=2)[0][:, 1]); self.cell = cell; edge = (d2 - d1) * 0.5
        dep = 0.17 * cell * (0.75 + 0.5 * rng.random(len(A)))[idx] * np.interp(self.rip, [0, 0.4, 1], [0.75, 0.8, 1.0])
        sig = 0.34 * cell
        h = -dep * np.exp(-(d1 / sig) ** 2) - 0.018 * cell * np.exp(-(edge / (0.10 * cell)) ** 2) + 0.05 * cell * np.clip(edge / cell, 0, .4) * -1
        h = h + 0.010 * cell * N(9, 3) * 2 + 0.000004 * N(330, 2)
        su = np.linalg.norm(np.roll(P, -1, 1) - np.roll(P, 1, 1), axis=-1) / 2; sv = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
        # ---- ripeness field -> colour
        th = 2 * np.pi * U; loc = self.rip * 1.0 + (0.30 * (V - 0.45) + 0.10 * np.cos(th - self.sun) + 0.05 * N(4, 3) + 0.03 * N(22, 2)) * np.interp(self.rip, [0, .3, .6, .95, 1.1], [.25, .8, 1.5, .55, .25])
        stops = [0.0, 0.20, 0.36, 0.52, 0.64, 0.80, 0.98, 1.20]
        cols = srgb2lin(np.array([(142, 164, 78), (178, 190, 112), (214, 214, 160), (232, 206, 160), (228, 122, 76), (212, 44, 26), (188, 14, 12), (140, 6, 10)]))
        c = np.stack([np.interp(loc, stops, cols[:, k]) for k in range(3)], -1)
        ripe = smooth(0.62, 0.9, loc)
        halo = np.exp(-(d1 / (0.30 * cell)) ** 2)
        c = mix(c, c * np.array([1.05, 2.6, 1.9]) + np.array([0.02, 0.018, 0.006]), 0.30 * halo * ripe)               # paler skin round each seed
        c = mix(c, c * np.array([0.72, 0.55, 0.6]), 0.35 * ripe * np.exp(-(d1 / (0.17 * cell)) ** 2))
        c = mix(c, srgb2lin((150, 172, 86)), 0.35 * halo * (1 - ripe))
        c = c * (1 + 0.07 * N(70, 3) + 0.05 * N(9, 3))[..., None]
        neck = smooth(0.17, 0.05, V + 0.02 * N(12, 2)); c = mix(c, srgb2lin((226, 178, 120)) if self.rip > 0.6 else srgb2lin((196, 206, 140)), 0.40 * neck)
        # faint vascular streaks running to the tip
        c = c * (1 - 0.04 * smooth(0.2, 1, N(5, 1) + np.sin(th * 28 + 2 * N(6, 2))))[..., None]
        rough = 0.24 + 0.05 * N(40, 3) + 0.07 * halo + 0.12 * (1 - ripe) + 0.05 * N(8, 3)
        hs = gaussian_filter(h, 0.00030 / np.median(sv), mode=("nearest", "wrap")); self.h = hs; dh = h - hs * 1.0
        gx = (np.roll(dh, -1, 1) - np.roll(dh, 1, 1)) / 2 / np.maximum(su, 2e-6); gy = -np.gradient(dh, axis=0) / np.maximum(sv, 1e-7)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1); n[..., :2] = np.clip(n[..., :2], -1.5, 1.5); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        # ---- seeds painted for LOD >= 1 (LOD0 has them as geometry)
        e_ = 1e-3; Tv = unit(self.base(self.ach[:, 0], np.clip(self.ach[:, 1] + e_, 0, 1)) - self.base(self.ach[:, 0], np.clip(self.ach[:, 1] - e_, 0, 1))); D = P - A[idx]; b_ = (D * Tv[idx]).sum(-1); a_ = np.sqrt(np.maximum((D * D).sum(-1) - b_ * b_, 0)); k_ = 0.25 * cell * (0.9 + 0.2 * rng.random(len(A)))[idx]
        el = np.sqrt((a_ / (0.60 * k_ * (1 - 0.22 * np.clip(b_ / k_, -1, 1)))) ** 2 + (b_ / k_) ** 2); sm = smooth(1.12, 0.92, el); tone = (0.82 + 0.36 * rng.random(len(A)))[idx]
        sc = mix(srgb2lin((176, 188, 104)) * np.ones_like(c), np.where((rng.random(len(A)) < 0.25)[idx][..., None], srgb2lin((196, 120, 50)), srgb2lin((222, 184, 92))), ripe) * tone[..., None]; sc = sc * (1 - 0.28 * smooth(0.5, 1.05, el))[..., None]
        cf = mix(c * (1 - 0.30 * np.exp(-((el - 1.25) / 0.22) ** 2))[..., None], sc, sm); h = h + sm * 0.34 * k_ * np.sqrt(np.clip(1 - (el / 1.12) ** 2, 0, 1))
        gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / np.maximum(su, 2e-6); gy = -np.gradient(h, axis=0) / np.maximum(sv, 1e-7); nf = np.stack([-gx, -gy, np.ones_like(gx)], -1); nf[..., :2] = np.clip(nf[..., :2], -1.5, 1.5); nf /= np.linalg.norm(nf, axis=-1, keepdims=True)
        return dict(albedo=lin2srgb8(c), albedof=lin2srgb8(cf), normalf=(255 * (nf * 0.5 + 0.5) + 0.5).astype(np.uint8), normal=(255 * (n * 0.5 + 0.5) + 0.5).astype(np.uint8), rough=(255 * np.clip(rough, 0.08, 1)).astype(np.uint8))

    def mesh(self, key, lod=0):
        """Requires maps() first (displacement)."""
        nu, nv = {0: (320, 220), 1: (108, 76), 2: (44, 32), 3: (26, 18)}[lod]
        u = np.linspace(0, 1, nu + 1); v = np.linspace(0, 1, nv + 1); v = 0.5 * v + 0.5 * (0.5 - 0.5 * np.cos(np.pi * v)); V, U = np.meshgrid(v, u, indexing="ij")
        P = self.base(U, V); e = 1e-3
        Nn = np.cross(self.base(U + e, V) - self.base(U - e, V), self.base(U, np.clip(V + e, 0, 1)) - self.base(U, np.clip(V - e, 0, 1)))
        Nn[0] = [0, 0, 1]; Nn[-1] = [0, 0, -1]; Nn = unit(Nn); c = P.mean((0, 1)); s = np.sign(((P - c) * Nn).sum(-1, keepdims=True)); s[s == 0] = 1; Nn = Nn * s
        hs = cv2.remap(np.concatenate([self.h[:, -4:], self.h, self.h[:, :4]], 1).astype(np.float32), (U * self.h.shape[1] - 0.5 + 4).astype(np.float32), (V * self.h.shape[0] - 0.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        P = P + Nn * hs[..., None] * (1 if lod == 0 else 0); P[0] = P[0].mean(0); P[-1] = P[-1].mean(0)
        f = grid_faces(nv + 1, nu + 1)
        m = Mesh(P.reshape(-1, 3), f, np.stack([U, 1 - V], -1).reshape(-1, 2), "tex:" + key + ("" if lod == 0 else "@f"))
        t = m.tris()[len(m.f) // 2]; fn = np.cross(m.v[t[1]] - m.v[t[0]], m.v[t[2]] - m.v[t[0]])
        if fn.dot(m.v[t[0]] - c) < 0:
            m.flip()
        out = [m]
        if lod < 1:
            out.append(self.achene_mesh(lod))
        return out

    def achene_mesh(self, lod):
        rng = np.random.default_rng(5); u, v = self.ach.T; e = 1e-3; P = self.base(u, v)
        Tv = unit(self.base(u, np.clip(v + e, 0, 1)) - self.base(u, np.clip(v - e, 0, 1))); Tu = self.base(u + e, v) - self.base(u - e, v)
        Nn = unit(np.cross(Tu, Tv)); c = np.array([0, 0, -self.L * 0.45]); Nn *= np.sign(((P - c) * Nn).sum(-1, keepdims=True)); Tu = unit(np.cross(Tv, Nn))
        hs = self.h[np.clip((v * self.h.shape[0]).astype(int), 0, self.h.shape[0] - 1), np.clip((u * self.h.shape[1]).astype(int), 0, self.h.shape[1] - 1)]
        n = len(P); a, b = (10, 7) if lod == 0 else (5, 4); th = np.linspace(0, 2 * np.pi, a, endpoint=False); ph = np.linspace(0, np.pi, b)
        TH, PH = np.meshgrid(th, ph); x = np.sin(PH) * np.cos(TH) * (0.62 + 0.22 * np.cos(PH)); y = np.cos(PH); z = np.sin(PH) * np.sin(TH) * 0.48
        k = 0.235 * self.cell * rng.uniform(0.88, 1.12, n) * np.interp(self.rip, [0, 0.5], [0.9, 1]); jit = rng.normal(0, 0.18, n)
        Yd = unit(Tv * np.cos(jit)[:, None] + Tu * np.sin(jit)[:, None]); Xd = np.cross(Yd, Nn)
        V = P[:, None] + Nn[:, None] * (hs + 0.05 * k)[:, None, None] + k[:, None, None] * (x.reshape(1, -1, 1) * Xd[:, None] + y.reshape(1, -1, 1) * Yd[:, None] + z.reshape(1, -1, 1) * Nn[:, None])
        f = grid_faces(b, a, wrap_v=True); F = (f[None] + (np.arange(n) * a * b)[:, None, None]).reshape(-1, 4)
        uv = np.repeat(np.stack([rng.uniform(0.02, 0.98, n), rng.uniform(0.02, 0.98, n)], 1), a * b, 0)
        return Mesh(V.reshape(-1, 3), F, uv, "tex:achene_" + ("ripe" if self.rip > 0.75 else "mid" if self.rip > 0.45 else "green"))


# ---- calyx, flower --------------------------------------------------------------------------------
def blade(L, W, a=0.7, b=0.8, nl=22, nw=9, teeth=None, curl=(0.4, 1.0), fold=0.3, twist=0.0, wave=0.0, rng=None, base_w=0.35):
    """Small lanceolate blade along +Y, upper side +Z. curl: curvature (rad over length) at base / tip, positive = tip bends up."""
    t = np.linspace(0, 1, nl); w = (t + 0.04) ** a * (1 - t) ** b; w = w / w.max(); w = np.maximum(w, base_w * (1 - t) ** 3)
    if teeth is not None:
        for t0, amp in teeth:
            w = w + amp * np.exp(-((t - t0) / 0.035) ** 2)
    u = np.linspace(-1, 1, nw); T, U = np.meshgrid(t, u, indexing="ij"); x = U * w[:, None] * W / 2
    k = curl[0] + (curl[1] - curl[0]) * t; th = np.cumsum(k) / nl; cy = np.cumsum(np.cos(th)) * L / nl; cz = np.cumsum(np.sin(th)) * L / nl; cy -= cy[0]; cz -= cz[0]
    z = np.abs(x) * np.tan(fold) + (wave * W * np.sin(T * 9 + U * 2) * np.abs(U) if wave else 0)
    tw = twist * T; X = np.cos(tw) * x - np.sin(tw) * z; Z = np.sin(tw) * x + np.cos(tw) * z
    V = np.stack([X, cy[:, None] - Z * np.sin(th)[:, None], cz[:, None] + Z * np.cos(th)[:, None]], -1)
    return Mesh(V.reshape(-1, 3), grid_faces(nl, nw)[:, ::-1], np.stack([0.5 + 0.5 * U * w[:, None], T], -1).reshape(-1, 2), "leaf:sepal")


def calyx(rng, R=0.013, n=None, reflex=0.7, lod=0, hair=True, key="sepal"):
    """Sepals + epicalyx. reflex: 0 = flat on the fruit, 1 = strongly curled up, negative = closed over the fruit."""
    n = n or int(rng.integers(10, 14)); out = []; roots = []
    for i in range(n):
        inner = i % 2 == 0; L = R * rng.uniform(0.85, 1.55) * (1.0 if inner else 0.84); W = min(L, R * 1.1) * rng.uniform(0.38, 0.60) * (1 if inner else 0.66)
        teeth = [(rng.uniform(0.45, 0.8), rng.uniform(0.10, 0.28)) for _ in range(int(rng.integers(0, 3)))] if inner and rng.random() < 0.55 else None
        c0 = rng.uniform(-0.9, 0.1) if reflex > 0 else -1.2; c1 = reflex * rng.uniform(0.6, 3.4) if reflex > 0 else reflex * rng.uniform(1.5, 2.6)
        m = blade(L, W, nl=26 if lod == 0 else 13 if lod == 1 else 6, nw=9 if lod == 0 else 5, teeth=teeth, curl=(c0, c1), fold=rng.uniform(0.1, 0.5), twist=rng.normal(0, 0.45), wave=rng.uniform(0, 0.10), rng=rng)
        m.mat = "leaf:" + key; yaw = 2 * np.pi * (i + rng.normal(0, 0.16)) / n; pitch = rng.uniform(-0.05, 0.25) if reflex > 0 else -0.5
        A = rot([0, 0, 1], yaw) @ rot([1, 0, 0], pitch); m.transform(R=A, t=np.array([0, 0, 0.0004 + 0.0004 * inner]) + A @ np.array([0, 0.0011, 0]))
        out.append(m)
        if hair and lod == 0:
            nn = m.normals(); k = rng.choice(len(m.v), 26); s = rng.choice([1, -1], 26)[:, None]; roots.append((m.v[k], nn[k] * s))
    disc = np.linspace(0, 1, 7); th = np.linspace(0, 2 * np.pi, 19); D, TH = np.meshgrid(disc, th, indexing="ij"); r = 0.0030 * D
    V = np.stack([r * np.cos(TH), r * np.sin(TH), 0.0014 * (1 - D ** 2) + 0.0004], -1); out.append(Mesh(V.reshape(-1, 3), grid_faces(7, 19), None, "peduncle"))
    if roots:
        out.append(hairs(np.concatenate([a for a, _ in roots]), np.concatenate([b for _, b in roots]), 0.0010, 1.5e-5, rng))
    return out


def sepal_textures(seed, res=512, dry=0.0):
    rng = np.random.default_rng(seed); y, x = np.meshgrid(np.linspace(1, 0, res), np.linspace(-1, 1, res), indexing="ij"); N = lambda c, o=3: value_noise((res, res), c, rng, o)
    v = sum(np.exp(-((np.abs(x) - k * (0.25 + 0.75 * np.sin(np.pi * np.clip(y, 0.02, 0.98)) ** 0.6)) / 0.022) ** 2) * a for k, a in ((0, 1.0), (0.32, .6), (0.62, .4)))
    v = v + 0.35 * smooth(0.55, 1.0, np.abs(np.sin((y * 9 + np.abs(x) * 6 + 0.4 * N(5)) * np.pi)) ** 9)
    c = mix(srgb2lin((74, 104, 44)) * np.ones((res, res, 3), np.float32), srgb2lin((104, 134, 58)), smooth(-0.7, 0.8, N(4))); c = mix(c, srgb2lin((160, 176, 96)), 0.45 * np.clip(v, 0, 1))
    c = mix(c, srgb2lin((176, 190, 110)), 0.6 * smooth(0.16, 0.0, y)); c = mix(c, srgb2lin((120, 60, 36)), 0.6 * smooth(0.95, 1.0, y + 0.03 * N(9)))
    if dry:
        c = mix(c, srgb2lin((120, 84, 48)), dry * smooth(0.2, 0.9, y + 0.3 * N(5)))
    b = mix(c, srgb2lin((156, 174, 112)), 0.55 * np.ones((res, res), np.float32)); h = 0.00005 * np.clip(v, 0, 1) + 0.00002 * N(40); tr = c * 1.2 + srgb2lin((90, 110, 20)) * 0.6
    return dict(top=lin2srgb8(c * (1 + 0.08 * N(60))[..., None]), bottom=lin2srgb8(b), normal=normal_map(h[::-1], 0.012 / res)[::-1], rough=(255 * np.clip(0.5 + 0.06 * N(30), 0, 1)).astype(np.uint8), trans=lin2srgb8(tr))


def petal_textures(seed, res=512):
    rng = np.random.default_rng(seed); y, x = np.meshgrid(np.linspace(1, 0, res), np.linspace(-1, 1, res), indexing="ij"); N = lambda c, o=3: value_noise((res, res), c, rng, o)
    fan = np.arctan2(x, y + 0.25); v = np.abs(np.sin((fan * 9 + 0.25 * N(6)) * np.pi)) ** 14 * smooth(0.02, 0.3, y)
    c = srgb2lin((240, 240, 232)) * np.ones((res, res, 3), np.float32) * (1 + 0.02 * N(12))[..., None]; c = mix(c, srgb2lin((222, 224, 200)), 0.35 * v); c = mix(c, srgb2lin((214, 220, 130)), 0.8 * smooth(0.16, 0.0, y))
    h = -0.00003 * v + 0.00002 * N(24)
    return dict(top=lin2srgb8(c), bottom=lin2srgb8(c * 0.97), normal=normal_map(h[::-1], 0.012 / res)[::-1], rough=np.full((res, res), 150, np.uint8), trans=lin2srgb8(c * srgb2lin((240, 238, 215))))


def achene_palette(kind, seed=0):
    rng = np.random.default_rng(seed); cols = {"ripe": [(222, 184, 84), (206, 150, 58), (228, 200, 112), (190, 110, 46)], "mid": [(206, 192, 96), (190, 176, 88), (214, 170, 80)], "green": [(150, 164, 72), (172, 178, 88), (128, 148, 62)]}[kind]
    a = np.array([cols[i] for i in rng.integers(0, len(cols), 1024)], float).reshape(32, 32, 3) * rng.uniform(0.85, 1.12, (32, 32, 1))
    im = cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST); return dict(albedo=im, normal=np.full((8, 8, 3), (128, 128, 255), np.uint8), rough=np.full((8, 8), 100, np.uint8))


def flower(seed, R=0.0135, lod=0, open_=1.0, petals=True, aged=False):
    """Flower facing +Z, pedicel at the origin."""
    rng = np.random.default_rng(seed); out = calyx(rng, R * 0.92, n=10, reflex=0.12, lod=lod)
    n = int(rng.choice([5, 5, 6, 6, 7])); z0 = 0.0016
    for i in range(n if petals else 0):
        if aged and rng.random() < 0.45:
            continue
        L = R * rng.uniform(0.86, 1.02); W = L * rng.uniform(0.92, 1.08)
        m = blade(L, W, a=0.62, b=0.34, nl=22 if lod == 0 else 14 if lod == 1 else 7, nw=15 if lod == 0 else 9 if lod == 1 else 5, curl=(rng.uniform(0.2, 0.9), rng.uniform(-1.2, 0.7)), fold=rng.uniform(-0.12, 0.10), wave=rng.uniform(0.02, 0.07), twist=rng.normal(0, 0.12), rng=rng, base_w=0.16); m.mat = "leaf:petal"
        A = rot([0, 0, 1], 2 * np.pi * (i + rng.normal(0, 0.05)) / n) @ rot([1, 0, 0], np.interp(open_, [0, 1], [1.25, 0.18]) + rng.normal(0, 0.05)); out.append(m.transform(R=A, t=np.array([0, 0, z0 + 0.0003 * (i % 2)]) + A @ np.array([0, 0.0022, 0])))
    # receptacle with pistils
    k = 240 if lod == 0 else 70; g = np.arange(k) + 0.5; ph = np.arccos(1 - g / k * 1.0); th = g * 2.39996; r0 = 0.0033
    D = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph) * 0.95], 1); u = np.linspace(0, 1, 9); w = np.linspace(0, 2 * np.pi, 17); UU, WW = np.meshgrid(u, w, indexing="ij")
    out.append(Mesh((np.stack([np.sin(UU * 1.6) * np.cos(WW), np.sin(UU * 1.6) * np.sin(WW), np.cos(UU * 1.6) * 0.95], -1) * r0).reshape(-1, 3) + [0, 0, z0], grid_faces(9, 17), None, "pistil"))
    out.append(hairs(D * r0 + [0, 0, z0], D, 0.0012, 1.5e-4, rng, "pistil", bend=0.15, sides=5, seg=3))
    # stamens
    ns = int(rng.integers(20, 27))
    for j in range(ns):
        a = 2 * np.pi * (j + rng.normal(0, 0.2)) / ns; d = np.array([np.cos(a), np.sin(a), 0]); l = rng.uniform(0.0028, 0.0045); p0 = d * 0.0036 + [0, 0, z0]; p1 = p0 + d * l * 0.45 + np.array([0, 0, l * 0.9]); mid = (p0 + p1) / 2 + d * 0.0006
        out.append(tube(np.stack([p0, mid, p1]), 0.00013, 5, "filament"))
        A = frame_from_z(unit(d * 0.5 + np.array([0, 0, 1.0]) + rng.normal(0, 0.3, 3))); q = tube(np.array([[0, 0, -.0007], [0, 0, -.0004], [0, 0, 0], [0, 0, .0004], [0, 0, .0007]]), np.array([.0002, .00042, .00048, .00042, .0002]), 7, "anther" if not aged else "anther_dry"); out.append(q.transform(R=A, t=p1))
    return out


def bud(seed, R=0.0045, lod=0):
    """Closed flower bud; the petals show between the sepal tips on one of three only."""
    rng = np.random.default_rng(seed); out = []; white = rng.uniform(.95, 1.12) if rng.random() < .33 else rng.uniform(.62, .78)
    for i in range(10):
        L = R * rng.uniform(2.0, 2.5); m = blade(L, R * 1.35, nl=16 if lod == 0 else 7, nw=7 if lod == 0 else 3, curl=(2.4, 2.0), fold=0.35, rng=rng, base_w=0.6); m.mat = "leaf:sepal"
        A = rot([0, 0, 1], 2 * np.pi * i / 10 + rng.normal(0, 0.08)) @ rot([1, 0, 0], 0.12 + 0.06 * (i % 2)); out.append(m.transform(R=A, t=A @ np.array([0, 0.0008, 0])))
    u = np.linspace(0, np.pi, 9); w = np.linspace(0, 2 * np.pi, 13); UU, WW = np.meshgrid(u, w, indexing="ij")
    out.append(Mesh((np.stack([np.sin(UU) * np.cos(WW) * .8, np.sin(UU) * np.sin(WW) * .8, (1 - np.cos(UU)) * 1.1], -1) * R * (.78 if lod == 0 else .70) * white).reshape(-1, 3), grid_faces(9, 13), None, "petal_solid"))
    return out
