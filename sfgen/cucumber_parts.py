"""Cucumber parts: fruit (2 Korean types, 4 stages), peduncle, flowers, tendril, main stem, growing tip, side shoot, clip, string.

Frames: fruit hangs along -Z from its neck (origin = end of the peduncle). Flowers, tendrils, side shoots and the growing tip grow
along +Z from the origin. Metres. Functions that return an Organ give it in its own local frame, move it with place(organ, R, t).
Material keys: "tex:cuc_fruit_*", "cuc_*" (see look_cucumber), "leaf:cuc_tipleaf" and "hair".
"""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .meshkit import Mesh, bezier, curve_frames, curve_noise, frame_from_z, grid_faces, hairs, merge, rot, tube, unit
from .strawberry_leaf import lin2srgb8, mix, normal_map, smooth, srgb2lin
from .strawberry_plant import Organ

STEM_AGES = 6                       # cuc_stem_a0 (growing tip, light green) ... cuc_stem_a5 (bottom, grey-brown), with steps in between: a0h = halfway from a0 to a1
TILE = 0.12                         # metres of stalk per texture repeat along v (u = once around)
BRISTLE = 4.2e5                     # stiff hairs per m2 on the green stem, petioles and peduncles (LOD0 and LOD1; photos show 4 to 6 per mm of stalk)


# ------------------------------------------------------------------------------------------------ helpers
def anoise(shape, cv_, cu, rng, octaves=1, gain=0.55, wrap=True):
    """Smooth noise in about [-1, 1] with different cell counts along the rows (cv_) and columns (cu). Exactly periodic in u."""
    H, W = shape; out = np.zeros(shape, np.float32); a, tot = 1.0, 0.0
    for o in range(octaves):
        a_v, a_u = max(1, int(round(cv_ * 2 ** o))), max(3, int(round(cu * 2 ** o)))
        g = rng.uniform(-1, 1, (a_v + 4, a_u)).astype(np.float32); g = np.concatenate([g[:, -2:], g, g[:, :2]], 1) if wrap else rng.uniform(-1, 1, (a_v + 4, a_u + 4)).astype(np.float32)
        x = ((np.arange(W) + .5) / W * a_u + 1.5).astype(np.float32); y = ((np.arange(H) + .5) / H * a_v + 1.5).astype(np.float32); X, Y = np.meshgrid(x, y)
        out += a * cv2.remap(g, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); tot += a; a *= gain
    return out / tot * 1.6


def ramp(x, stops):
    """Colour ramp: stops = [(position, (r, g, b) sRGB)], result linear."""
    p = [s[0] for s in stops]; c = srgb2lin(np.array([s[1] for s in stops], float)); return np.stack([np.interp(x, p, c[:, k]) for k in range(3)], -1).astype(np.float32)


def place(o, R=None, t=None):
    """Move an Organ (meshes, attachment point, path, work points) from its local frame."""
    R = np.eye(3) if R is None else np.asarray(R, float); t = np.zeros(3) if t is None else np.asarray(t, float)
    for m in o.meshes:
        m.transform(R=R, t=t)
    o.base = R @ np.asarray(o.base) + t; o.axis = R @ np.asarray(o.axis)
    if o.path is not None:
        o.path = o.path @ R.T + t
    for k in ("detach", "cut", "grasp", "center", "tip"):
        if k in o.work:
            o.work[k] = (R @ np.asarray(o.work[k]) + t).tolist()
    return o


def resample(P, n):
    s = arc(P); u = np.linspace(0, s[-1], n); return np.stack([np.interp(u, s, P[:, k]) for k in range(3)], 1)


def stem_key(age):
    """Material key of the stem for an age of 0 (tip) .. 1 (bottom), in half steps."""
    g = int(np.clip(round(float(age) * 2 * (STEM_AGES - 1)), 0, 2 * (STEM_AGES - 1))); return f"cuc_stem_a{g // 2}" + "h" * (g % 2)


def arc(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def ribs(n=5, amp=0.10, sharp=0.35):
    """Angled cross-section: n ridges (at u = k / n, the same place as in the stalk textures) with furrows between them."""
    return lambda th: 1 + amp * np.cos(n * th) + amp * sharp * np.cos(2 * n * th) - amp * 0.25


def stalk(P, r, mat, n=5, amp=0.09, sides=20, twist=0.0, v0=0.0, tile=TILE, cap=True, bump=None, up=None, frames=None):
    """Ribbed tube along P (amp: depth of the ribs, scalar or one value per point). The ribs, the uv and the frame turn together (twist in rad per metre), so ridges stay on their texture."""
    P = np.asarray(P, float); k = len(P); r = np.broadcast_to(np.asarray(r, float), (k,)); s = arc(P); T, N, B = curve_frames(P, up) if frames is None else frames
    a = twist * s; N, B = np.cos(a)[:, None] * N + np.sin(a)[:, None] * B, -np.sin(a)[:, None] * N + np.cos(a)[:, None] * B
    th = np.linspace(0, 2 * np.pi, sides + 1); prof = np.atleast_2d(ribs(n, np.reshape(amp, (-1, 1)) if np.ndim(amp) else amp)(th)) if n else np.ones((1, sides + 1)); rad = r[:, None] * prof
    if bump is not None:
        rad = rad * bump(th[None], s[:, None])
    V = P[:, None] + rad[..., None] * (np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B[:, None])
    uv = np.stack(np.broadcast_arrays(th[None] / (2 * np.pi), v0 + s[:, None] / tile), -1); v, f, u = [V.reshape(-1, 3)], [Mesh(V, grid_faces(k, sides + 1)).tris()], [uv.reshape(-1, 2)]
    if cap:
        base = k * (sides + 1)
        for row, sg in ((0, -1), (k - 1, 1)):
            v.append((P[row] + T[row] * r[row] * .30 * sg)[None]); u.append(np.array([[.5, v0 + s[row] / tile]])); i = row * (sides + 1) + np.arange(sides); tri = np.stack([i, i + 1, np.full(sides, base)], 1); f.append(tri if sg > 0 else tri[:, ::-1]); base += 1
    return Mesh(np.concatenate(v), np.concatenate(f), np.concatenate(u), mat)


def stalk_hairs(P, r, rng, density, length, radius=1.7e-5, n=5, amp=0.09, twist=0.0, lean=0.25, bend=0.35, seg=2, frames=None, mat="hair", bristle=.42):
    """Stiff white hairs on a ribbed stalk, denser on the ridges. density per m2 of surface (scalar or one value per path point)."""
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)); s = arc(P); den = np.broadcast_to(np.asarray(density, float), (len(P),)); w = den * 2 * np.pi * r; c = np.concatenate([[0], np.cumsum(.5 * (w[1:] + w[:-1]) * np.diff(s))]); m = int(rng.poisson(max(c[-1], 0)))
    if m < 1:
        return []
    u = np.interp(rng.uniform(0, c[-1], m), c, s); th = rng.uniform(0, 2 * np.pi, m); j = rng.random(m) < .45
    if n:
        th[j] = np.round(th[j] * n / (2 * np.pi)) * 2 * np.pi / n + rng.normal(0, .12, j.sum())
    T, N, B = curve_frames(P) if frames is None else frames; at = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1); a = th + twist * u
    D = unit(np.cos(a)[:, None] * at(N) + np.sin(a)[:, None] * at(B)); rr = np.interp(u, s, r) * (ribs(n, amp)(th) if n else 1); X = at(P) + D * rr[:, None] * .97; Y = unit(D + lean * at(T)); b = rng.random(m) < bristle; out = []
    if (~b).any():
        out.append(hairs(X[~b], Y[~b], length * .72, radius * .9, rng, mat, bend=bend, seg=seg))
    if b.any():                                                                                        # stiff conical bristles, what one sees first on a real vine
        out.append(hairs(X[b], Y[b], length * 1.5, radius * 3.0, rng, mat, bend=bend * .35, seg=seg))
    return out


def bristles(P, r, seed, density, lod=1, n=5, amp=0.09, twist=0.0, frames=None, length=(.0014, .0029), radius=1.15e-4, ridge=.70, lean=.18, mat="hair", wear=1.0):
    """The stiff white hairs that one sees first on a cucumber stalk: tapered cones, two thirds of them on the ridges. The same hairs in LOD0 (bent, 9 triangles)
    and LOD1 (2 crossed triangles), none at LOD2. density per m2 of surface (scalar or one value per path point), wear: length factor (the same)"""
    if lod > 1:
        return []
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)); s = arc(P); w = np.broadcast_to(np.asarray(density, float), (len(P),)) * 2 * np.pi * r; c = np.concatenate([[0], np.cumsum(.5 * (w[1:] + w[:-1]) * np.diff(s))]); m = int(round(c[-1]))
    if m < 1:
        return []
    q = np.random.default_rng([int(seed), 91]); X01, G = q.random((m, 5)), np.random.default_rng([int(seed), 92]).normal(size=(m, 5)); u = np.interp(X01[:, 0] * c[-1], c, s); th = 2 * np.pi * X01[:, 1]; j = X01[:, 2] < ridge        # one row of random numbers per hair: same hair in every LOD
    if n:
        th[j] = np.round(th[j] * n / (2 * np.pi)) * 2 * np.pi / n + .11 * G[j, 0]
    T, N, B = curve_frames(P) if frames is None else frames; at = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1); a = th + twist * u; Tu = unit(at(T)); D = unit(np.cos(a)[:, None] * at(N) + np.sin(a)[:, None] * at(B)); S = np.cross(Tu, D)
    X = at(P) + D * (np.interp(u, s, r) * (ribs(n, amp)(th) if n else 1))[:, None] * .97; L = (length[0] + (length[1] - length[0]) * X01[:, 3] ** 1.3) * np.interp(u, s, np.broadcast_to(np.asarray(wear, float), (len(P),))); Y = unit(D + (lean + .20 * G[:, 1])[:, None] * Tu + .20 * G[:, 2][:, None] * S); b = .16 * G[:, 3][:, None] * Tu + .12 * G[:, 4][:, None] * S; e1 = unit(np.cross(Y, Tu + 1e-6)); e2 = np.cross(Y, e1)
    w = radius * (.65 + .75 * X01[:, 4])
    if lod == 0: return [cones(X, Y, b, L, w, e1, e2, 2, mat)]
    V = np.stack([X - w[:, None] * e1, X + w[:, None] * e1, X - w[:, None] * e2, X + w[:, None] * e2, X + L[:, None] * (Y + b)], 1); return [Mesh(V.reshape(-1, 3), (np.array([[0, 1, 4], [2, 3, 4]])[None] + 5 * np.arange(m)[:, None, None]).reshape(-1, 3), None, mat)]


def cones(X, Y, b, L, r, e1, e2, seg, mat, prof=None, sides=3):
    """m tapered spikes with a real tip: root X, direction Y, sideways bend b (in lengths), length L, base radius r. seg = 1: 3 triangles each."""
    m = len(X); t = np.linspace(0, 1, seg + 1); w = (1 - t) ** .8 if prof is None else np.asarray(prof, float); a = np.arange(sides) * 2 * np.pi / sides; C = X[:, None] + L[:, None, None] * (Y[:, None] * t[None, :, None] + b[:, None] * (t ** 2)[None, :, None])
    V = C[:, :-1, None] + (r[:, None] * w[None, :-1])[:, :, None, None] * (np.cos(a)[None, None, :, None] * e1[:, None, None] + np.sin(a)[None, None, :, None] * e2[:, None, None]); V = np.concatenate([V.reshape(m, -1, 3), C[:, -1:]], 1); k = seg * sides + 1; f = []
    for i in range(seg - 1):
        for j in range(sides):
            p, q = i * sides + j, i * sides + (j + 1) % sides; f += [[p, q, q + sides], [p, q + sides, p + sides]]
    f += [[(seg - 1) * sides + j, (seg - 1) * sides + (j + 1) % sides, k - 1] for j in range(sides)]; return Mesh(V.reshape(-1, 3), (np.array(f)[None] + (np.arange(m) * k)[:, None, None]).reshape(-1, 3), None, mat)


def _turn(P, twist, j):
    """Frames of a stalk() with the given twist, cut at point j (the rest of the twist is added by stalk itself)."""
    T, N, B = curve_frames(P, (1.0, 0, 0)); a = twist * arc(P)[j]; return T[j:], np.cos(a) * N[j:] + np.sin(a) * B[j:], -np.sin(a) * N[j:] + np.cos(a) * B[j:]


def ellipsoid(c, ax, F=np.eye(3), nu=9, nv=12, mat="x"):
    a, b = np.meshgrid(np.linspace(0, np.pi, nu), np.linspace(0, 2 * np.pi, nv + 1), indexing="ij"); V = np.stack([np.sin(a) * np.cos(b) * ax[0], np.sin(a) * np.sin(b) * ax[1], np.cos(a) * ax[2]], -1).reshape(-1, 3)
    return Mesh(V @ np.asarray(F).T + np.asarray(c), grid_faces(nu, nv + 1), np.stack([b / 6.2832, a / np.pi], -1).reshape(-1, 2), mat)


# ------------------------------------------------------------------------------------------------ fruit
PROFILE = {   # (radius / max radius, z / length) from the neck to the blossom end
    "baek": [(.0, 0), (.13, .0005), (.22, .004), (.36, .012), (.53, .028), (.70, .060), (.84, .115), (.94, .21), (.99, .36), (1, .52), (.985, .70), (.93, .84), (.82, .925), (.64, .972), (.42, .993), (.22, 1.0), (.10, .9985), (0, .9975)],
    "chwi": [(.0, 0), (.13, .0004), (.21, .003), (.33, .010), (.45, .026), (.55, .060), (.66, .115), (.80, .19), (.92, .29), (.99, .43), (1, .58), (.975, .74), (.91, .86), (.79, .935), (.60, .976), (.38, .994), (.20, 1.0), (.09, .9988), (0, .998)],
    "young": [(.0, 0), (.20, .001), (.30, .008), (.42, .03), (.56, .08), (.74, .17), (.90, .30), (1, .50), (.98, .68), (.88, .84), (.72, .935), (.52, .982), (.34, .998), (.20, 1.0), (0, .9995)],
    "ovary": [(.0, 0), (.34, .001), (.42, .010), (.52, .05), (.74, .16), (.93, .33), (1, .52), (.95, .70), (.80, .85), (.62, .94), (.50, .985), (.40, 1.0), (0, 1.0)]}
SIZE = {   # length range, diameter range (m)
    ("baekdadagi", "ovary"): (.030, .042, .0062, .0078), ("baekdadagi", "young"): (.080, .135, .0145, .0230), ("baekdadagi", "harvest"): (.235, .290, .0385, .0430), ("baekdadagi", "overripe"): (.255, .300, .0520, .0610),
    ("chwicheong", "ovary"): (.036, .050, .0062, .0080), ("chwicheong", "young"): (.095, .145, .0140, .0215), ("chwicheong", "harvest"): (.235, .285, .0335, .0410), ("chwicheong", "overripe"): (.270, .310, .0460, .0550)}
SIZE_RESEARCH = {   # docs/research_cucumber.md 2.4 (measured Korean fruit is thicker, Chwicheong shorter): pass as build_parts_bank(sizes=...)
    ("baekdadagi", "harvest"): (.230, .300, .0410, .0430), ("chwicheong", "harvest"): (.230, .280, .0330, .0450)}
# forces for the work points, docs/research_cucumber.md section 5
FORCE_CUT = dict(value=12.0, unit="N", action="cut the peduncle", status="SOURCED", source="Arima et al. 1996, JARQ 30:233-238")
FORCE_PULL = dict(value=15.0,                                                                         # middle of the range of the means; single values 1 to 56.5 N
                  range=[9.7, 20.3], unit="N", action="pull the fruit off", status="SOURCED", source="Jakob and Geyer 2021, pickling cucumber")
_assumed = lambda v, a: dict(value=v, unit="N", action=a, status="ASSUMED", source=None)
SKIN = {   # base colour along the fruit, 0 = neck, 1 = blossom end
    ("baekdadagi", "ovary"): [(0, (122, 150, 74)), (.2, (92, 124, 58)), (.8, (98, 130, 64)), (1, (138, 162, 88))],
    ("baekdadagi", "young"): [(0, (88, 122, 50)), (.2, (84, 122, 52)), (.55, (112, 146, 72)), (.85, (150, 176, 104)), (1, (176, 192, 124))],
    ("baekdadagi", "harvest"): [(0, (92, 124, 50)), (.08, (84, 120, 48)), (.26, (104, 140, 62)), (.48, (128, 158, 80)), (.72, (156, 179, 106)), (.90, (181, 197, 132)), (1, (194, 203, 143))],
    ("baekdadagi", "overripe"): [(0, (126, 126, 50)), (.2, (152, 140, 52)), (.55, (176, 154, 56)), (.85, (190, 166, 66)), (1, (188, 158, 64))],
    ("chwicheong", "ovary"): [(0, (106, 136, 66)), (.2, (62, 96, 44)), (.8, (68, 102, 48)), (1, (116, 144, 74))],
    ("chwicheong", "young"): [(0, (66, 100, 40)), (.2, (48, 84, 34)), (.6, (54, 92, 38)), (.9, (84, 120, 54)), (1, (124, 150, 78))],
    ("chwicheong", "harvest"): [(0, (64, 96, 40)), (.10, (43, 74, 31)), (.45, (39, 71, 30)), (.75, (46, 80, 33)), (.92, (68, 102, 44)), (1, (106, 132, 64))],
    ("chwicheong", "overripe"): [(0, (92, 104, 42)), (.2, (112, 118, 44)), (.55, (150, 142, 54)), (.85, (182, 160, 64)), (1, (188, 158, 66))]}
STAGES = ("ovary", "young", "harvest", "overripe")


class CucumberFruit:
    """One fruit body. base(u, v) is the smooth skin, maps() builds textures and self.h (relief), mesh() / organ() give geometry."""

    def __init__(self, seed, L=None, D=None, kind="baekdadagi", stage="harvest"):
        rng = self.rng = np.random.default_rng(seed); self.seed, self.kind, self.stage = seed, kind, stage; a = SIZE[kind, stage]
        self.L = L or rng.uniform(a[0], a[1]); self.D = D or rng.uniform(a[2], a[3]); R = self.D / 2; self.key = None
        p = np.array(PROFILE[stage if stage in ("ovary", "young") else "baek" if kind == "baekdadagi" else "chwi"], float)
        if stage == "overripe":
            p[5:-6, 0] **= .82; p[4, 0] **= .9
        j = slice(3, -6); p[j, 0] *= rng.uniform(.965, 1.035, len(p[j])); p[:, 0] /= p[:, 0].max()
        q = p * [R, self.L]; s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))]); s /= s[-1]; v = self.v = np.linspace(0, 1, 1600)
        rr, zz = PchipInterpolator(s, q[:, 0])(v), PchipInterpolator(s, q[:, 1])(v); g = 26 if stage == "overripe" else 9 if stage == "harvest" else 5
        self.pr = np.maximum(gaussian_filter(np.concatenate([-rr[::-1], rr, -rr[::-1]]), g)[1600:3200], 0); self.pz = zz; self.pr[[0, -1]] = 0
        n = 500; t = np.linspace(0, 1, n); self.zt = t * self.L                                       # bent centre line, gravity direction at the neck
        slim = {"ovary": .5, "young": .9, "harvest": 1.0, "overripe": .55}[stage]; tot = slim * (min(abs(rng.normal(0, .22)), .46) + .05) * (1.25 if kind == "chwicheong" else .9)
        az = rng.uniform(0, 6.283); wob = np.stack([curve_noise(n, 2, rng, 1), curve_noise(n, 2, rng, 1)], 1) * .035 * slim; k = smooth(0, .35, t) * (1 + .4 * curve_noise(n, 2, rng, 1)); k /= k.mean()
        th = np.cumsum(k) / n * tot; d = np.stack([np.sin(th) * np.cos(az) + wob[:, 0] * smooth(0, .3, t), np.sin(th) * np.sin(az) + wob[:, 1] * smooth(0, .3, t), -np.cos(th)], 1); d = unit(d)
        self.C = np.concatenate([[[0, 0, 0]], np.cumsum(.5 * (d[1:] + d[:-1]), 0) * self.L / (n - 1)]); self.T, self.N, self.B = curve_frames(self.C, (1.0, 0, 0)); self.B = np.cross(self.N, self.T)
        self.bend = tot; self.p3, self.pt = rng.uniform(0, 6.283), rng.normal(0, .5); self.a3 = rng.uniform(.012, .026) * (1.0 if stage != "ovary" else 1.6); self.a6 = rng.uniform(.002, .007)
        self.kn = [(i, rng.normal(0, .012 / i), rng.uniform(0, 6.283), rng.uniform(0, 6.283)) for i in (1, 2, 4, 5)]; self.thick = curve_noise(n, 5, rng, 2) * .017 * (1.3 if stage != "ovary" else .7)
        self.nw = int(rng.uniform(225, 290) if kind == "baekdadagi" else rng.uniform(210, 280)); self.warts = self._warts(self.nw)
        aw, hw = {"ovary": (.00056, .00058), "young": (.00095, .00060), "harvest": (.00150, .00070), "overripe": (.0021, .00030)}[stage]; k = .85 if kind == "chwicheong" else 1.0
        self.wa = aw * rng.uniform(.75, 1.25, len(self.warts)); self.wh = k * hw * rng.uniform(.45, 1.25, len(self.warts)) * np.interp(self.warts[:, 1], [0, .12, .3, .9, 1], [.3, .55, 1, 1, .5]); self.h = None

    def base(self, u, v):
        th = 2 * np.pi * u; r = np.interp(v, self.v, self.pr); z = np.interp(v, self.v, self.pz); I = lambda A: np.stack([np.interp(z, self.zt, A[:, k]) for k in range(3)], -1)
        t = z / self.L; m = 1 + self.a3 * np.cos(3 * th + self.p3 + self.pt * t) + self.a6 * np.cos(6 * th + 2 * self.p3 + 2 * self.pt * t) + np.interp(z, self.zt, self.thick)
        for i, a, p, q in self.kn:
            m = m + a * np.cos(i * th + p + 1.5 * np.sin(4 * t + q))
        m = m + .05 * smooth(.22, .02, t) * np.cos(5 * th + self.p3) * smooth(0, .004, t)                    # the five ribs of the peduncle run into the neck
        return I(self.C) + (r * m)[..., None] * (np.cos(th)[..., None] * I(self.N) + np.sin(th)[..., None] * I(self.B))

    def _warts(self, n):
        """Blue noise on the skin; the number stays the same from ovary to harvest, so warts are crowded on small fruit."""
        rng = self.rng; w = self.pr * np.interp(self.v, [0, .02, .10, .25, .9, .985, 1], [0, .15, .5, 1, 1.05, .8, 0]); c = np.cumsum(w); c /= c[-1]; M = 7000
        v = np.interp(rng.random(M), c, self.v); u = rng.random(M); P = self.base(u, v); A = 2 * np.pi * self.D / 2 * self.L * .9; dm = .80 * np.sqrt(A / n) / np.interp(v, [0, .1, .3, 1], [.8, .85, 1, 1.03]); K = np.empty((0, 3)); k = []
        for i in range(M):
            if not len(K) or np.min(((K - P[i]) ** 2).sum(1)) > dm[i] ** 2:
                K = np.vstack([K, P[i]]); k.append(i)
                if len(k) >= n:
                    break
        return np.stack([u[k], v[k]], 1)

    def frame(self, u, v, e=5e-4):
        """Point, tangent around, tangent along (towards the blossom end), outward normal."""
        P = self.base(u, v); Tu = self.base(u + e, v) - self.base(u - e, v); Tv = self.base(u, np.clip(v + e, 0, 1)) - self.base(u, np.clip(v - e, 0, 1)); N = np.cross(Tu, Tv); z = np.interp(v, self.v, self.pz); C = np.stack([np.interp(z, self.zt, self.C[:, k]) for k in range(3)], -1)
        s = np.sign(((P - C) * N).sum(-1, keepdims=True)); s[s == 0] = 1; return P, unit(Tu), unit(Tv), unit(N * s)

    def kept(self):
        """Warts that still carry their spine; the others show a small pale scar."""
        return np.random.default_rng([self.seed, 3]).random(len(self.warts)) < {"ovary": 1, "young": .97, "harvest": .70, "overripe": .12}[self.stage]

    def foot(self):
        """Radius of the small steep wart on top of the low swell (m)."""
        return self.wa * {"ovary": .62, "young": .58, "harvest": .52, "overripe": .50}[self.stage]

    # ---- textures ------------------------------------------------------------------------------
    def maps(self, res=2048):
        """albedo, normal (fine detail, for LOD0), normalf (all relief, LOD1 / 2), rough. Rows = length (row 0 = neck), res x res / 2."""
        rng = np.random.default_rng([self.seed, 7]); H, W = res, res // 2; kind, st = self.kind, self.stage; bk = kind == "baekdadagi"; L, circ = self.L, np.pi * self.D; ov, yg, hv, old = (st == k for k in STAGES)
        U, V = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H); P = self.base(U, V); su = np.linalg.norm(np.roll(P, -1, 1) - np.roll(P, 1, 1), axis=-1) / 2; sv = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
        sc = {"ovary": .22, "young": .55, "harvest": 1.0, "overripe": 1.35}[st]                          # pattern size grows with the fruit
        N = lambda mv, mu, o=2: anoise((H, W), L / (mv * 1e-3 * sc), circ / (mu * 1e-3 * sc), rng, o)     # cell size in mm along / around
        zf = np.interp(V, self.v, self.pz) / L; c = ramp(np.clip(zf + (.055 * N(70, 16) + .035 * N(14, 5) + .030 * N(4.5, 1.5, 2)) * (1 if not ov else .6), 0, 1), SKIN[kind, st])
        # ---- light stripes running up from the blossom end
        A = self.base(self.warts[:, 0], self.warts[:, 1]); d, idx = cKDTree(A).query(P, workers=4); d = d.astype(np.float32); n10 = 10; stripe = np.zeros((H, W), np.float32); wander = .010 * N(60, 60, 1)
        groove = np.zeros((H, W), np.float32); edge = .0045 * N(9, 1.5, 2)
        for k in range(n10):                                                                           # pale lines with a feathered edge, each lies in a shallow furrow that breaks the light along the fruit
            u0 = (k + rng.normal(0, .16)) / n10; w = rng.uniform(.011, .025) * (1.25 if bk else .85); v0 = rng.uniform(.06, .46) if bk else rng.uniform(.42, .80); du = np.abs((U + wander - u0 + .5) % 1 - .5) + edge
            on = smooth(v0, min(v0 + .30, 1), zf + .06 * N(30, 2.5)) * rng.uniform(.62, 1); stripe = np.maximum(stripe, smooth(1.0, .45, du / (w * (.60 + .8 * zf))) * on); groove = np.maximum(groove, np.exp(-(du / (.034 if bk else .028)) ** 2) * smooth(.02, .25, zf))
        stripe *= .80 + .30 * N(14, .9, 2)
        light = srgb2lin({"baekdadagi": (212, 220, 164), "chwicheong": (146, 166, 86)}[kind]) if not old else srgb2lin((208, 190, 102) if bk else (206, 186, 92))
        c = mix(c, light, np.clip(stripe, 0, 1) * ((.80 if bk else .66) if hv or yg else .30))
        # ---- flecks, pores, cloudy patches
        warp = lambda im, a: cv2.remap(np.concatenate([im[:, -40:], im, im[:, :40]], 1), (np.arange(W)[None] + 40 + np.clip(N(6, 3.5, 2) * a * 1e-3 * sc / (circ / W), -38, 38)).astype(np.float32), (np.arange(H)[:, None] + N(6, 3.5, 2) * 1.6 * a * 1e-3 * sc / (L / H)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)      # breaks up the lattice of the noise
        fl = warp(N(2.9, 1.0, 2), .38) + .25 * N(7, 2.4, 2); fleck = smooth(.18, .95, fl) * smooth(1.05, .45, zf) * smooth(.02, .16, zf); c = mix(c, light, fleck * (.30 if bk else .13) * (1 if hv or yg else .5)); c = c * (1 - .10 * smooth(.1, .9, -fl) + .045 * N(9, 5, 3))[..., None]
        pore = N(.62, .50, 1); c = mix(c, light, .16 * smooth(.62, 1.1, pore) * (1 if bk else .75))
        sp = smooth(.72, 1.05, N(.30, .26, 1)) * np.clip(.15 + smooth(.1, 1.2, N(26, 12, 3)), 0, 1); c = mix(c, srgb2lin((216, 218, 194)), (.45 if bk else .26) * sp * (1 if hv or old else .4)); c = c * (1 + .055 * N(1.7, 1.0, 2))[..., None]          # fine white dots of dry wax, dense in rubbed patches
        side = np.cos(2 * np.pi * (U - rng.random())); c = mix(c, light, .10 * smooth(.2, 1, side + .25 * N(40, 20)) * smooth(.05, .3, zf))      # shaded side is paler
        # ---- warts: paler cone, darker ring, spine base
        wa, wh = self.wa[idx].astype(np.float32), self.wh[idx].astype(np.float32); x = d / wa; cone = np.exp(-x ** 2); foot = self.foot()[idx].astype(np.float32); q = d * (1 + .16 * N(.9, .7, 1)) / foot; peak = np.clip(1 - np.clip(q, 0, 1) ** 1.7, 0, 1)      # low swell + small cone with a clear foot
        c = mix(c, c * .66, .62 * np.exp(-((q - 1.12) / .26) ** 2) * (1 if not old else .4)); c = mix(c, light, .22 * cone * (1 if not (ov or yg) else 1.3) + peak * ((.34 if bk else .20) if not (ov or yg) else .40))
        kept = self.kept()[idx]; tip = smooth(1.0, .60, d * (1 + .22 * N(.5, .4, 1)) / np.where(kept, .00050 if bk else .00042, .00026 + .00030 * rng.random(self.nw)[idx]).astype(np.float32) / min(1, .30 + .70 * sc)); c = mix(c, srgb2lin((214, 208, 166) if not old else (150, 118, 72)), tip * np.where(kept, .75 if bk else .45, (.85 if bk else .50) * (rng.random(self.nw) < .85)[idx]))      # root of a spine, or the dry pale scar where it broke off
        # ---- relief (m)
        wrkl = anoise((H, W), L / (.030 * sc), 17, rng, 2); wrk = smooth(.42, .04, zf) if not bk else smooth(.16, .02, zf); ridge = anoise((H, W), L / (.05 * sc), 26, rng, 2)
        hh = wh * (.20 * cone + .80 * peak) - .00016 * sc * groove * (.75 + .5 * N(40, 6)) + (.00010 if bk else .00021) * sc * wrk * ridge + ((.00005 if bk else .00011) * N(11, 8, 2) + (.00002 if bk else .00009) * wrkl + 2.0e-5 * N(2.6, 1.6, 2) + 1.0e-5 * N(.62, .55, 1)) * min(1, sc)
        if ov or yg:
            hh = hh + (.00004 if ov else .00006) * anoise((H, W), 4, 22, rng, 2)
        rough = (.35 if bk else .235) + (.14 if ov else .06 if yg else .06 if old else 0) + .035 * N(22, 14, 2) + .02 * N(1.0, 1.0, 1) + .10 * peak
        # ---- wax bloom, rubbed off in places
        bl = np.clip(.55 + .45 * N(38, 22, 3), 0, 1) * smooth(-.55, .15, N(26, 15, 2) + .25) * (1 - .8 * cone) * (.0 if ov else 1) * rng.uniform(.6, 1.15); wax = srgb2lin((188, 202, 186)); c = mix(c, wax, bl * (.13 if bk else .055)); rough = rough + (.13 if bk else .09) * bl
        # ---- scars, rubs and specks, drawn in pixels
        cork = np.zeros((H, W), np.float32); px = L / H; pu = circ / W
        for _ in range(0 if ov else int(rng.poisson({"young": 1.5, "harvest": 4, "overripe": 8}[st]))):
            n = 14; l = rng.gamma(2.0, .0042); a = rng.normal(0, .55) + (np.pi / 2 if rng.random() < .3 else 0); q = np.linspace(-.5, .5, n); y = (rng.uniform(.06, .95) * L + q * l * np.cos(a) + curve_noise(n, 3, rng) * .0004) / px; xx = (rng.uniform(.12, .88) * circ + q * l * np.sin(a) + curve_noise(n, 3, rng) * .0004) / pu
            im = np.zeros((H, W), np.uint8); cv2.polylines(im, [np.round(np.stack([xx, y], 1) * 16).astype(np.int32)], False, 255, max(1, int(round(rng.uniform(.00015, .00065) / pu))), cv2.LINE_AA, 4); cork = np.maximum(cork, cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), .8) * rng.uniform(.4, .95))
        cork *= np.clip(.75 + .55 * N(1.6, 1.1, 2), 0, 1);
        for _ in range(int(rng.poisson(16 if not ov else 3))):
            cy, cx, r = rng.uniform(.03, .98) * H, rng.uniform(.02, .98) * W, rng.uniform(.0001, .00036); im = np.zeros((H, W), np.uint8); cv2.ellipse(im, (int(cx * 16), int(cy * 16)), (int(16 * r / pu), int(16 * r / px * rng.uniform(.8, 1.7))), 0, 0, 360, 255, -1, cv2.LINE_AA, 4); cork = np.maximum(cork, im / 255. * rng.uniform(.2, .6))
        if old:                                                                                       # corky net
            m = 5200 if not bk else 7500; q = rng.random(m); vv = np.interp(q, np.cumsum(self.pr) / self.pr.sum(), self.v); dd, _ = cKDTree(self.base(rng.random(m), vv)).query(P + (N(3, 3, 2) * .0010 + N(1.1, 1.1, 2) * .0005)[..., None], k=2, workers=4); crk = smooth(.00034 if bk else .00026, .00006 if bk else .00005, dd[..., 1] - dd[..., 0]) * smooth(-.9 if bk else -.35, .5 if bk else .7, N(2.6, 1.8, 2)); cork = np.maximum(cork, crk * smooth(.05, 1.2, N(34, 22, 3) + .55 * smooth(.35, .0, zf) + (.55 if bk else .25)) * (.62 if bk else .8) * np.clip(.7 + .5 * N(9, 7, 2), .15, 1))
        c = mix(c, ramp(.5 + .5 * N(5, 3), [(0, (178, 156, 96)), (1, (214, 198, 146))] if old and bk else [(0, (150, 122, 78)), (1, (190, 172, 124))]), cork * .85); hh = hh + 3e-5 * cork; rough = rough + .25 * cork
        # ---- both ends
        rr = np.interp(V, self.v, self.pr); ring = {"ovary": .0008, "young": .0028, "harvest": .0034, "overripe": .0042}[st]; ends = zf > .5; ew = rr + .0005 * sc * N(8, 2.2, 2)
        rad = smooth(5.5 * ring, ring, rr) * ends * (.5 + .5 * np.cos(2 * np.pi * 10 * U + 2 * N(9, 9, 1))); c = mix(c, light, .45 * rad)
        blossom = smooth(ring * 1.05, ring * .75, ew) * ends; c = mix(c, ramp(.5 + .5 * N(2, 1.5, 2), [(0, (92, 66, 40)), (.5, (134, 102, 62)), (1, (172, 146, 98))]), .93 * blossom); rim = np.exp(-((ew - ring) / (.22 * ring)) ** 2) * ends; c = mix(c, srgb2lin((178, 168, 112)), .5 * rim); rough = rough + .35 * blossom; hh = hh + ends * (.00012 * sc * rim - .00025 * sc * blossom + 8e-5 * sc * blossom * N(1.5, 1.2, 2))
        neck = smooth(.016, .002, zf) * ~ends; c = mix(c, srgb2lin((128, 154, 78) if bk or ov else (96, 126, 58)), .85 * neck)
        dust = smooth(.55, 1.5, N(30, 20, 4) + .5 * N(1.2, 1.2, 2)) * (.10 if not ov else 0); c = mix(c, srgb2lin((186, 180, 158)), dust); rough = rough + .4 * dust
        hs = cv2.GaussianBlur(np.concatenate([hh[:, -32:], hh, hh[:, :32]], 1).astype(np.float32), (0, 0), .00034 * (sc ** .5) / np.median(su[H // 4:H * 3 // 4]), sigmaY=.00034 * (sc ** .5) / np.median(sv))[:, 32:-32]; self.h = hs

        def nm(q):
            gx = (np.roll(q, -1, 1) - np.roll(q, 1, 1)) / 2 / np.maximum(su, 4e-6); gy = -np.gradient(q, axis=0) / np.maximum(sv, 1e-7); fade = smooth(.0004, .0012, rr); n = np.stack([-gx * fade, -gy, np.ones_like(gx)], -1); n[..., :2] = np.clip(n[..., :2], -1.4, 1.4); return (255 * (n / np.linalg.norm(n, axis=-1, keepdims=True) * .5 + .5) + .5).astype(np.uint8)
        return dict(albedo=lin2srgb8(c), normal=nm(hh - hs), normalf=nm(hh), rough=(255 * np.clip(rough, .12, 1)).astype(np.uint8))

    # ---- geometry ------------------------------------------------------------------------------
    def height(self, u, v):
        h = self.h; return cv2.remap(np.concatenate([h[:, -4:], h, h[:, :4]], 1).astype(np.float32), np.atleast_2d(u * h.shape[1] - .5 + 4).astype(np.float32), np.atleast_2d(v * h.shape[0] - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def mesh(self, key=None, lod=0, spines=True):
        """Skin + spines in the fruit frame. LOD0: relief as geometry; LOD1 / 2: smooth body with the full normal map ("@f")."""
        key = key or self.key; big = self.stage in ("harvest", "overripe"); nv, nu = {0: ((520 if self.kind == "baekdadagi" else 620), 208) if big else (250, 116) if self.stage == "young" else (170, 80), 1: (96, 48), 2: (36, 20)}[lod]
        s = np.linspace(0, 1, nv + 1); e = .10; v = (s + e / np.pi * .5 * np.sin(2 * np.pi * s) * -1 * .8); V, U = np.meshgrid(v, np.linspace(0, 1, nu + 1), indexing="ij"); P, _, _, Nn = self.frame(U, V)
        if lod == 0:
            P = P + Nn * self.height(U, V)[..., None] * smooth(0, .003, np.minimum(V, 1 - V))[..., None]
        P[0], P[-1] = P[0].mean(0), P[-1].mean(0); m = Mesh(P.reshape(-1, 3), grid_faces(nv + 1, nu + 1), np.stack([U, 1 - V], -1).reshape(-1, 2), "tex:" + key + ("" if lod == 0 else "@f")); i = (nv // 2) * nu + 3; f = m.f[i]; n = np.cross(m.v[f[1]] - m.v[f[0]], m.v[f[2]] - m.v[f[0]])
        if n @ Nn.reshape(-1, 3)[f[0]] < 0:
            m.flip()
        return [m] + (self.spines(lod) if spines and lod < 2 else [])

    def spines(self, lod=0):
        """One short stiff spine per wart (some broken off on big fruit), plus down on the ovary and very young fruit."""
        rng = np.random.default_rng([self.seed, 4]); st = self.stage; keep = self.kept(); u, v = self.warts[keep].T; m = len(u); P, Tu, Tv, N = self.frame(u, v); q = rng.random((m, 2)); G = rng.normal(size=(m, 6))
        h = self.wh[keep] * (1.0 if lod == 0 else .55); l0, l1, r = {"ovary": (.0010, .0021, 1.5e-4), "young": (.0013, .0025, 3.0e-4), "harvest": (.0014, .0026, 4.4e-4), "overripe": (.0008, .0016, 4.0e-4)}[st]; l = l0 + (l1 - l0) * q[:, 0]; r = r * (.62 + .60 * q[:, 1]) * (1 if self.kind == "baekdadagi" else .84)
        D = unit(N + .16 * G[:, :3] + (.22 + .12 * G[:, 3:4]) * Tv); e1 = unit(np.cross(D, Tu)); e2 = np.cross(D, e1); X = P + N * (h * .80)[:, None] - D * (.10 * l)[:, None]          # drop-shaped: cream bulb of 0.7 to 1.1 mm (measured on the photos with the fruit width as scale) with a thin stiff point, most lean to the blossom end
        out = [cones(X, D, .10 * G[:, 4:5] * e1 + .10 * G[:, 5:6] * e2, l * 1.1, r, e1, e2, 4, "cuc_spine", [.80, 1.0, .50, .17, 0], 6) if lod == 0 else cones(X, D, .10 * G[:, 4:5] * e1 + .10 * G[:, 5:6] * e2, l * 1.1, r, e1, e2, 3, "cuc_spine", [.92, .80, .17, 0], 4)]
        if lod == 0 and st in ("ovary", "young"):
            P = None; m = int(np.pi * self.D * self.L * (1.3e6 if st == "ovary" else 1.6e5)); c = np.cumsum(self.pr); q = np.interp(rng.random(m), c / c[-1], self.v); P, _, _, N = self.frame(rng.random(m), np.clip(q, .01, .985)); out.append(hairs(P, N, .0007 if st == "ovary" else .0008, 1.3e-5, rng, "hair", seg=2))
        return out

    def end(self):
        """Blossom end: point and frame whose z axis points away from the fruit (for the flower)."""
        return self.C[-1] + self.T[-1] * 0, frame_from_z(self.T[-1])

    def info(self):
        s = np.linspace(0, 1, 200); r = np.interp(s, self.v, self.pr); z = np.interp(s, self.v, self.pz); vol = float(np.trapezoid(np.pi * r ** 2, z)); return dict(length=float(self.L), width=float(self.D), volume=vol, mass=vol * 960.0, stage=self.stage, kind=self.kind)


# ------------------------------------------------------------------------------------------------ flower
def corolla(rng, R=.018, openness=1.0, lod=0, mat="cuc_petal", crinkle=1.0, wilt=0.0, r0=.0024, wilt_only=False):
    """Five lobes joined in the lower third. Axis +Z, R = length of a lobe. openness 0 = closed bud, 1 = wide open. wilt: twist and shrink."""
    nl, nw = {0: (40, 23), 1: (18, 11), 2: (8, 5)}[lod]; s = np.linspace(0, 1, nl); t = np.linspace(-1, 1, nw); out = []; sj = rng.uniform(.30, .40); W = R * rng.uniform(.38, .50); q = rng.integers(1 << 30)
    ps = np.interp(openness, [0, .5, 1], [.10, .32, .42]) + (np.interp(openness, [0, .5, 1], [-.10, .75, 1.42]) - np.interp(openness, [0, .5, 1], [.10, .32, .42])) * smooth(.05, .62, s) + openness * rng.uniform(-.1, .30) * smooth(.6, 1, s); G = np.random.default_rng(q); kf = G.normal(0, 1, (7, 3)); kp = G.uniform(0, 6.283, 7); wp = G.uniform(0, 6.283)
    for i in range(5):
        j = 1 + .06 * rng.normal(); psi = ps + rng.normal(0, .13) * openness * smooth(sj, 1, s) + rng.normal(0, .25) * openness * smooth(.55, 1, s) * rng.random(); ds = R * j / (nl - 1); rho = r0 + np.concatenate([[0], np.cumsum(.5 * (np.sin(psi[1:]) + np.sin(psi[:-1])) * ds)]); z = np.concatenate([[0], np.cumsum(.5 * (np.cos(psi[1:]) + np.cos(psi[:-1])) * ds)]); 
        if openness < .05 and not wilt_only:                                                            # closed bud: spindle with a pointed, slightly twisted end
            q_ = np.clip(1 - s, 0, 1); rho = r0 * 1.32 * np.clip(q_, 0, 1) ** .62 * (1 - .30 * q_ ** 3) * (1 + .04 * rng.normal()); z = s * R * .92
        rho = np.maximum(rho, .00025 + .0008 * (1 - s))
        lobe = W * rng.uniform(.92, 1.08) * np.clip(1 - np.clip((s - .52) / .48, 0, 1) ** rng.uniform(1.9, 2.5), 0, 1) ** .80; join = rho * np.pi / 5; k = smooth(sj, sj + .30, s); w = join * (1 - k) + np.minimum(lobe, join * 1.12 if openness > .4 else lobe) * k if openness > .4 else np.minimum(lobe, np.maximum(join * 1.35, .0012)) + .0; S, Tt = np.meshgrid(s, t, indexing="ij"); x = Tt * w[:, None]
        wrap = np.maximum(rho, .0009)[:, None]; curve = np.interp(openness, [0, .5, 1], [1.0, .9, .72]); phi = x / wrap * (curve * k[:, None] + (1 - k[:, None])); flat = 1.0; ph0 = 2 * np.pi * (i + rng.normal(0, .025)) / 5
        free = k[:, None] * np.ones_like(Tt); mid = np.exp(-(Tt / .16) ** 2); fold = np.exp(-((np.abs(Tt) - .52) / .20) ** 2); lift = crinkle * R * (.055 * mid * smooth(.1, .4, S) - .045 * fold * smooth(.15, .45, S))                                  # keel and side folds along the main veins
        cr = sum(np.sin(S * (9 + 7 * a[0]) + Tt * (6 * a[1] + 3) + b + 1.7 * i) for a, b in zip(kf, kp)) / 4.0; lift = lift + crinkle * R * (.032 * cr * free * (.45 + .55 * np.abs(Tt)) + .055 * free * np.abs(Tt) ** 3 * np.sin(S * rng.uniform(13, 21) + rng.uniform(0, 6) + 1.5 * np.sign(Tt)) + .016 * free * np.sin(S * 38 + 5 * np.abs(Tt) * 3 + 3 * cr) * smooth(.95, .6, S))
        tw = rng.normal(0, .20) * free * Tt * w[:, None]; cup = rng.uniform(-.10, .22) * R * free * Tt ** 2 * .6; lift = lift + tw + cup; nr, nz = -np.cos(psi)[:, None], np.sin(psi)[:, None]; rr = rho[:, None] + lift * nr; zz = z[:, None] + lift * nz; ang = ph0 + phi
        if wilt:                                                                                      # collapsed, spirally twisted and wrinkled
            y = zz / (R + 1e-9); ang = ang + wilt * 2.0 * y; rr = rr * (1 - .35 * wilt * smooth(.15, .6, S)) * (1 + .33 * wilt * np.sin(ang * 5 + 9 * y + wp)) + wilt * R * .05 * cr * S; zz = zz * (1 - .22 * wilt) + wilt * R * .05 * np.sin(6 * ang + 4 * S)
        V = np.stack([rr * np.cos(ang), rr * np.sin(ang), zz], -1); out.append(Mesh(V.reshape(-1, 3), grid_faces(nl, nw)[:, ::-1], np.stack([.5 + .5 * Tt * .96, .01 + .98 * S], -1).reshape(-1, 2), mat))
    m = merge(out, mat)
    if wilt:
        b = rng.normal(0, .55, 2) * wilt; y = np.clip(m.v[:, 2] / R, 0, None); m.v[:, 0] += b[0] * R * y ** 2 * .6; m.v[:, 1] += b[1] * R * y ** 2 * .6
        for f, a in ((700, .085), (1900, .030)):
            K = rng.normal(0, f, (5, 3)) / (R / .018); p = rng.uniform(0, 6.283, (5, 3)); m.v += wilt * R * a * np.sin((m.v @ K.T)[:, :, None] + p[None]).mean(1) * np.clip(y * 3, 0, 1)[:, None]
    return m


def sepals(rng, L=.006, r=.0024, lod=0, spread=.9, z=0.0, mat="cuc_peduncle", dry=False):
    """Five awl-shaped hairy calyx teeth."""
    out = []; rh = np.random.default_rng(int(rng.integers(1 << 30)))
    for i in range(5):
        a = 2 * np.pi * (i + .5 + rng.normal(0, .08)) / 5; d = np.array([np.cos(a), np.sin(a), 0]); l = L * rng.uniform(.75, 1.25); e = spread * rng.uniform(.75, 1.25); p = d * r * .9 + [0, 0, z]; t = unit(d * np.sin(e) + np.array([0, 0, np.cos(e)])); c = bezier(p, p + (d * .3 + np.array([0, 0, .9])) * l * .3, p + t * l * .7, p + t * l + d * l * rng.uniform(-.1, .35), 9 if lod == 0 else 4)
        q = np.interp(np.linspace(0, 1, len(c)), [0, .3, 1], [1, .85, .15]) * L * .088; out.append(stalk(c, q, mat, 0, 0, 7 if lod == 0 else 4, tile=.06))
        if lod == 0 and not dry:
            out += stalk_hairs(c, q, rh, 4.0e6, .0008, 1.3e-5, 0, 0, seg=2, bristle=.2)
    return out


def flower(seed, sex="female", state="open", R=None, lod=0):
    """Meshes of one flower, base at the origin, facing +Z. sex: female (sits on the ovary), male. state: open, half, bud, withered."""
    rng = np.random.default_rng(seed); R = R or rng.uniform(.0175, .0215) * (1 if sex == "female" else .88); out = []; dry = state == "withered"; r0 = .0025 if sex == "female" else .0021; h = .0035 if sex == "female" else .0060
    cup = np.array([[0, 0, z] for z in np.linspace(0, h, 7)]); rad = r0 * (np.array([.62, .66, .74, .84, .94, .98, .74]) if sex == "female" else np.array([.45, .75, .92, 1, 1.0, .98, .74])); out.append(stalk(cup, rad * (.75 if dry else 1), "cuc_petal_dry" if dry and sex == "female" else "cuc_peduncle", 5, .05, 16 if lod == 0 else 7, tile=.06))
    if lod == 0 and not dry:
        out += stalk_hairs(cup, rad, np.random.default_rng([seed, 93]), 3.2e6, .0013, 1.4e-5, seg=2)
    out += [m.transform(t=[0, 0, h * .8]) for m in sepals(rng, .0078 if sex == "female" else .0068, r0, lod, .95 if state in ("open", "half") else .55, dry=dry)]
    if dry:
        k = rng.uniform(.80, 1.12); m = corolla(rng, R * k, rng.uniform(.10, .38), lod, "cuc_petal_wilt" if rng.random() < .5 else "cuc_petal_dry", 1.2, rng.uniform(.30, .60), r0 * .85, True); return out + [m.transform(t=[0, 0, h])]
    op = {"open": rng.uniform(.82, 1.0), "half": rng.uniform(.38, .55), "bud": 0.0}[state]; k = 1.0 if state != "bud" else rng.uniform(.45, .7); out.append(ellipsoid([0, 0, h * .93], (r0 * .98, r0 * .98, .0005), nu=6, mat="cuc_stigma")); out.append(corolla(rng, R * k, op, lod, "cuc_petal" if state != "bud" else "cuc_petal_bud", 1.0 if state != "bud" else .35, .0 if state != "bud" else .22, r0 * 1.04).transform(t=[0, 0, h * .84]))
    if state == "bud":
        return out
    if sex == "female":                                                                                # three fleshy two-lobed stigmas on a short style
        out.append(tube(np.array([[0, 0, h * .6], [0, 0, h + .002], [0, 0, h + .0035]]), .0009, 9, "cuc_stigma"))
        for i in range(3):
            a = 2 * np.pi * i / 3 + rng.normal(0, .1)
            for sg in (-1, 1):
                d = np.array([np.cos(a + sg * .42), np.sin(a + sg * .42), 0]); out.append(ellipsoid(d * .0013 + [0, 0, h + .0042], (.0009, .00075, .0017), frame_from_z(unit(d * .55 + np.array([0, 0, 1])), d), 9 if lod == 0 else 5, 10 if lod == 0 else 5, "cuc_stigma"))
    else:                                                                                              # connivent anthers with folded pollen sacs
        for i in range(3):
            a = 2 * np.pi * i / 3; d = np.array([np.cos(a), np.sin(a), 0]); z = np.linspace(0, 1, 40 if lod == 0 else 12); e = np.array([-d[1], d[0], 0]); c = d * .0011 + np.outer(np.sin(z * np.pi * 5) * .00085, e) + np.outer(z * .0042 + h + .0005, [0, 0, 1]); out.append(tube(c, .00042 * np.interp(z, [0, .1, .85, 1], [.6, 1, 1, .5]), 7, "cuc_anther"))
        out.append(ellipsoid([0, 0, h + .0030], (.0012, .0012, .0032), mat="cuc_stigma"))
    return out


def male_cluster(seed, n=None, lod=0, base_r=.0016):
    """2 to 5 male flowers, buds and withered ones on thin hairy pedicels from one axil. Organ in its local frame (+Z out of the axil)."""
    rng = np.random.default_rng(seed); n = n or int(rng.integers(2, 6)); ms = []; a0 = rng.uniform(0, 6.283); tips = []; no = 0
    for i in range(n):
        u = i / max(n - 1, 1); st = ("open" if u < .45 and no < 2 else "bud") if rng.random() < .8 else ("withered" if u < .3 else "half" if u < .6 else "bud"); no += st == "open"; l = {"open": rng.uniform(.014, .030), "half": rng.uniform(.012, .022), "withered": rng.uniform(.012, .028), "bud": rng.uniform(.003, .013)}[st]
        a = a0 + i * 2.4; e = rng.uniform(.25, 1.0); d = np.array([np.cos(a) * np.sin(e), np.sin(a) * np.sin(e), np.cos(e)]); p = d * base_r * .6; c = bezier(p, p + np.array([0, 0, 1]) * l * .35, p + d * l * .7, p + d * l + np.array([0, 0, l * .12]), 16 if lod == 0 else 6); r = rng.uniform(.00055, .00080) * (1 if st != "bud" else .75); q = r * np.interp(np.linspace(0, 1, len(c)), [0, .1, .85, 1], [1.4, 1, 1, 1.35])
        ms.append(stalk(c, q, "cuc_peduncle", 5, .06, 10 if lod == 0 else 5, tile=.06)); ms += stalk_hairs(c, q, np.random.default_rng([seed, 93, i]), 9e5, .0009, 1.3e-5, seg=2) if lod == 0 else []; R = None if st != "bud" else rng.uniform(.011, .018); F = frame_from_z(unit(c[-1] - c[-3])); ms += [m.transform(R=F, t=c[-1]) for m in flower(int(rng.integers(1 << 30)), "male", st, R, lod)]; tips.append(c[-1])
    return Organ("male_flowers", "flower", ms, np.zeros(3), np.array([0, 0, 1.0]), True, dict(detach=[0, 0, 0], grasp=np.mean(tips, 0).tolist(), diameter=float(2 * base_r), length=float(max(np.linalg.norm(t) for t in tips) + .02), mass=.0003 * n, force_detach=_assumed(1.5, "pinch off")), None)


# ------------------------------------------------------------------------------------------------ peduncle and complete fruit
def peduncle(p0, d0, seed, length=None, r=None, end_dir=(0, 0, -1), end_r=None, sink=.0, lod=0, hair=True):
    """Five-ribbed stalk from the node (p0, leaving along d0) to the fruit neck; it swells to end_r and dips `sink` metres into the neck.
    Returns (meshes, path, work). The cut point lies 7.7-9.2 mm above the fruit (ASSUMED, research doc: 5-10 mm above the shoulder)."""
    rng = np.random.default_rng(seed); L = length or rng.uniform(.030, .062); r = r or rng.uniform(.0021, .0030); p0, d0, e = np.asarray(p0, float), unit(np.asarray(d0, float)), unit(np.asarray(end_dir, float)); n = 30 if lod == 0 else 10 if lod == 1 else 6; end_r = end_r or r * 1.35
    bis = unit(d0 + e + 1e-3); p3 = p0 + (d0 * .30 + e * .55 + bis * .15) * L * rng.uniform(.96, 1.02); P = bezier(p0 - d0 * r * .8, p0 + d0 * L * .38, p3 - e * L * .42, p3, n); s = arc(P) / arc(P)[-1]
    q = r * np.interp(s, [0, .06, .2, .75, 1], [1.45, 1.25, 1.0, 1.03, 1.0]) + (end_r - r) * smooth(1 - .0075 / L, 1.0, s); X = np.concatenate([P, P[-1] + e * sink * np.array([[.35], [.7], [1.0]])]) if sink else P; ms = [stalk(X, np.concatenate([q, q[-1] * np.array([1.03, 1.02, .9])]) if sink else q, "cuc_peduncle", 5, .10, 20 if lod == 0 else 9 if lod == 1 else 6, twist=(tw := rng.normal(0, 8)), tile=.06, cap=False)]
    if lod < 2 and hair:
        ms += bristles(P, q, seed, BRISTLE * (1.9 if r < .002 else 1.25), lod, amp=.10, twist=tw, length=(.0010, .0021) if r < .002 else (.0013, .0027), radius=7e-5 if r < .002 else 1.0e-4)
        if lod == 0:
            ms += stalk_hairs(P, q, np.random.default_rng([seed, 93]), 3.5e5 * (1.5 if r < .002 else 1), .0009, 1.5e-5, bristle=0)
    D = bezier(p0 - d0 * r * .8, p0 + d0 * L * .38, p3 - e * L * .42, p3, 300); sd = arc(D) / arc(D)[-1]; i = int(np.clip(np.argmin(np.abs(sd * L - max(L - .0095, .30 * L))), 1, 298))          # on a dense curve: same work point in every LOD
    return ms, P, dict(cut=D[i].tolist(), cut_axis=unit(D[i + 1] - D[i - 1]).tolist(), detach=p0.tolist(), cut_diameter=float(2 * np.interp(sd[i], s, q)), diameter=float(2 * r), peduncle_length=float(L))


def fruit_organ(fr, p0, d0, seed, lod=0, length=None, end_dir=None, flower_state="auto", scale=1.0, name="fruit"):
    """Peduncle + fruit + flower or its dry remnant, attached to the node at p0. Returns one Organ with cut point, grasp point and mass.
    The fruit follows the exact end tangent of the peduncle curve, so that its pose is the same in every LOD."""
    rng = np.random.default_rng(seed); st = fr.stage; d0 = unit(np.asarray(d0, float)); out_h = unit(np.array([d0[0], d0[1], 0]) + 1e-9)
    if end_dir is None:                                                                                # flowering ovaries stand out, growing fruit turns down
        end_dir = {"ovary": d0 * .8 + np.array([0, 0, rng.uniform(-.1, .7)]), "young": out_h * rng.uniform(.25, .8) + np.array([0, 0, -1])}.get(st, out_h * rng.uniform(.02, .16) + np.array([0, 0, -1.0])) + rng.normal(0, .05, 3)
    e = unit(np.asarray(end_dir, float)); r = {"ovary": rng.uniform(.0009, .0013), "young": rng.uniform(.0015, .0022)}.get(st, rng.uniform(.0021, .0030)); L = length or (rng.uniform(.010, .026) if st == "ovary" else rng.uniform(.015, .040))
    er = r * (1.25 if st == "ovary" else rng.uniform(1.35, 1.65)); k = np.argmax(fr.pr * scale > er * 1.12); ms, P, w = peduncle(p0, d0, int(rng.integers(1 << 30)), L, r, e, er, float(fr.pz[k] * scale), lod); t = e; F = frame_from_z(-t) @ rot([0, 0, 1], rng.uniform(0, 6.283)); body = fr.mesh(None, lod)
    st_f = flower_state if flower_state != "auto" else {"ovary": "open", "young": "withered" if rng.random() < .85 else None, "harvest": "withered" if rng.random() < .75 else None, "overripe": None}[st]
    if st_f:
        c, E = fr.end(); f = flower(int(rng.integers(1 << 30)), "female", st_f, None, lod); k = 1.0 if st != "harvest" else rng.uniform(.80, 1.10); body += [m.transform(R=E @ rot([1, 0, 0], rng.normal(0, .12)), s=k, t=c - E[:, 2] * (.0006 if st == "ovary" else .0012)) for m in f]
    [m.transform(R=F, s=scale, t=P[-1]) for m in body]; i = fr.info(); g = lambda q: (P[-1] + F @ (scale * np.array([np.interp(q * fr.L, fr.zt, fr.C[:, k]) for k in range(3)]))).tolist()
    hv = st == "harvest"; w.update(force_cut=FORCE_CUT if hv else _assumed(round(float(np.clip(12.0 * (w["cut_diameter"] / .005) ** 2, .5, 18)), 2), "cut the peduncle, 12 N scaled with its section"), force_pull=FORCE_PULL if hv else _assumed(round(float(np.clip(15.0 * (w["cut_diameter"] / .005) ** 2, .5, 22)), 2), "pull the fruit off, scaled with the stalk section"), center=g(.5), grasp=g(.55), tip=g(1.0), length=i["length"] * scale, width=i["width"] * scale, mass=i["mass"] * scale ** 3, stage=st, kind=fr.kind); cls = {"ovary": "flower", "young": "unripe_fruit"}.get(st, "ripe_fruit")
    return Organ(name, cls, ms + body, np.asarray(p0, float), d0, True, w, P)


# ------------------------------------------------------------------------------------------------ tendril
def tendril(seed, length=None, kind="free", lod=0, support=None, dry=None, r=None, hook=True):
    """Unbranched tendril from the origin along +Z. kind: young (straight, hooked tip), free (coil with reversal), wrapped, dry.
    wrapped: support = (point, direction, radius) of the string in the local frame; the end winds round it. A 4th element True keeps the coils at
    `point` (for a petiole, which is only straight near that point)."""
    rng = np.random.default_rng(seed); dry = kind == "dry" if dry is None else dry; L = length or rng.uniform(.13, .26); r = r or rng.uniform(.00075, .00110) * (.72 if dry else 1); spr = lambda n: np.linspace(0, 1, n); mat = "cuc_tendril_dry" if dry else "cuc_tendril"; ppt = 14

    def helix(C, rad, pitch, sgn, ph):                                                                 # coil of radius rad along the axis curve C
        n = max(12, int(arc(C)[-1] / pitch * ppt)); C = resample(C, n); s = arc(C); T, N, B = curve_frames(C); a = np.full(n, sgn * 2 * np.pi / pitch); phi = ph + np.concatenate([[0], np.cumsum(a[1:] * np.diff(s))]); w = rad(s / s[-1]); return C + w[:, None] * (np.cos(phi)[:, None] * N + np.sin(phi)[:, None] * B)
    if kind == "wrapped":
        q, u, rs = (np.asarray(x, float) for x in support[:3]); u = unit(u); rs = float(rs); a = q + u * ((0 - q) @ u); reach = np.linalg.norm(a); up = np.array([0, 0, 1.0]); s0 = a + u * reach * rng.uniform(-.1, .35)
        if len(support) > 3 and support[3]:
            s0, reach, a = q, np.linalg.norm(q), q - u * (q @ u)
        F = frame_from_z(u, unit(-a)); turns = rng.uniform(3, 7.5) * (1 if len(support) < 4 else .6); n = int(turns * 16); t = spr(n); R1 = rs + r * .9; sg = rng.choice([-1, 1]); ph = sg * (2 * np.pi * turns * t); z = np.cumsum(np.interp(t, [0, .2, .8, 1], [2.4, 1.0, 1.0, 1.8]) * (1 + .35 * curve_noise(n, 6, rng))) / n * turns * r * rng.uniform(2.3, 4.0); rad = R1 * (1 + .16 * np.abs(curve_noise(n, 9, rng))) + np.interp(t, [0, .94, 1], [0, 0, .0016])
        W = s0 + (rad * np.cos(ph))[:, None] * F[:, 0] + (rad * np.sin(ph))[:, None] * F[:, 1] + z[:, None] * F[:, 2]; ax = bezier([0, 0, 0], [0, 0, reach * .4], W[0] - unit(W[1] - W[0]) * reach * .22, W[0], 120); T, N, B = curve_frames(ax); s = arc(ax) / arc(ax)[-1]; k = rng.uniform(4, 9) * max(reach / .05, .5); m = .0024 * smooth(.25, .45, s) * smooth(.97, .75, s) * rng.uniform(.0, 1.2) * min(1, reach / .06); g = 2 * np.pi * k * np.where(s < .6, s, 1.2 - s)      # sprung, with a reversal
        P = np.concatenate([ax + m[:, None] * (np.cos(g)[:, None] * N + np.sin(g)[:, None] * B), W[1:]])
    elif kind == "young":
        e = rng.uniform(.2, .9); d = np.array([np.sin(e), 0, np.cos(e)]); a = bezier([0, 0, 0], [0, 0, L * .4], d * L * .55 + [0, 0, L * .15], d * L * .8 + [0, 0, L * .08], 50); t = unit(a[-1] - a[-2]); q = spr(60); w = rng.uniform(1.0, 2.6) * 2 * np.pi; R0 = rng.uniform(.0035, .0065); F = np.stack([t, np.array([0, 1.0, 0]), np.cross(t, [0, 1.0, 0])], 1); th = w * q ** 1.0; rr = R0 * (1 - .62 * q); dv = np.stack([np.cos(th), np.zeros(60) + .06, -np.sin(th)], 1); c = np.cumsum(dv * (rr * w / 60)[:, None], 0) @ F.T; P = np.concatenate([a, a[-1] + c])
    else:
        a = rng.uniform(.28, .48) * L; bend = rng.normal(0, .5, 2); p1 = np.array([bend[0] * a * .5, bend[1] * a * .5, a]); st = bezier([0, 0, 0], [0, 0, a * .4], p1 * [.7, .7, .75], p1, 40); d = unit(p1 * [1, 1, .6] + rng.normal(0, .25, 3) * a); rc = rng.uniform(.0020, .0036) * (.85 if dry else 1); pit = max(rng.uniform(.0024, .0046), 2.6 * r); coil = (L - a) * pit / np.hypot(2 * np.pi * rc, pit); g = np.array([0, 0, -1.0]) * (1 if not dry else 1.6); ax = bezier(p1, p1 + d * coil * .35, p1 + d * coil * .7 + g * coil * .15, p1 + d * coil + g * coil * .5, 60); sg = rng.choice([-1, 1]); cut = rng.uniform(.38, .62); k = max(4, int(60 * cut)); A, B_ = ax[:k + 1], ax[k:]
        jit = [curve_noise(60, 5, rng) * .10 for _ in range(2)]; h1 = helix(A, lambda x: rc * smooth(0, .22, x) * (1 - .86 * smooth(.86, 1, x)) * (1 + np.interp(x, spr(60), jit[0])), pit, sg, 0); h2 = helix(B_, lambda x: rc * smooth(0, .15, x) * np.interp(x, [0, .7, 1], [1, .92, .62]) * (1 + np.interp(x, spr(60), jit[1])), pit * rng.uniform(.85, 1.25), -sg, np.pi)
        lead = bezier(h1[-1], h1[-1] + unit(h1[-1] - h1[-2]) * rc, h2[0] - unit(h2[1] - h2[0]) * rc, h2[0], 12); P = np.concatenate([st[:-1], h1, lead[1:-1], h2]); P[len(st) - 6:len(st) + 6] = cv2.blur(P[len(st) - 12:len(st) + 12].astype(np.float64), (1, 7))[6:18]
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); P = P[np.concatenate([[True], d > 1e-7])]; s = arc(P); T = s / s[-1]
    P = P + np.stack([curve_noise(len(P), 7, rng) for _ in range(3)], 1) * .00022 * smooth(0, .08, T)[:, None]; k = slice(None) if lod == 0 else np.unique(np.r_[np.arange(0, len(P), 2), len(P) - 1])          # work points come from the full curve
    q = r * np.interp(T, [0, .04, .5, .95, 1], [1.55, 1.12, .92, .62, .35]); ms = [stalk(P[k], q[k], mat, 0, 0, 9 if lod == 0 else 5 if lod == 1 else 4, tile=.06)]
    if lod == 0 and not dry:
        ms += stalk_hairs(P, q, rng, np.interp(T, [0, .5, .8, 1], [1.2e6, 7e5, 2.5e5, 5e4]), .0007, 1.2e-5, 0, 0, seg=2)
    return Organ("tendril", "tendril", ms, np.zeros(3), np.array([0, 0, 1.0]), True, dict(detach=[0, 0, 0], grasp=[float(np.interp(.2 * s[-1], s, P[:, k])) for k in range(3)], tip=P[-1].tolist(), diameter=float(2 * r), length=float(s[-1]), mass=float(np.pi * r * r * s[-1] * 800), stage=kind, force_detach=_assumed(1.5, "pinch or cut")), resample(P, 60))


# ------------------------------------------------------------------------------------------------ main stem
@dataclass
class Stem:
    meshes: list
    P: np.ndarray                                     # centre line actually used (with zigzag)
    s: np.ndarray                                     # arc length along P
    r: np.ndarray
    nodes: list = field(default_factory=list)         # dict(s, pos, out, tangent, radius, scar, index)
    top: dict = field(default_factory=dict)           # upper end: R, t for place(apex(...)), and r, v0, key as arguments of apex()
    dense: np.ndarray = None                          # the same centre line and radius at LOD0 density, for clearance tests
    dense_r: np.ndarray = None

    def at(self, x):
        P = np.array([np.interp(x, self.s, self.P[:, k]) for k in range(3)]); e = .002; q = lambda y: np.array([np.interp(np.clip(y, 0, self.s[-1]), self.s, self.P[:, k]) for k in range(3)]); return P, unit(q(x + e) - q(x - e)), float(np.interp(x, self.s, self.r))

    def axil(self, i, up=.8, side=0.0):
        """Frame (R, t) on the skin of the stem in the axil of node i: z axis = growth direction (up: angle from the stem, rad)."""
        n = self.nodes[i]; b = np.cross(n["tangent"], n["out"]); o = unit(n["out"] * np.cos(side) + b * np.sin(side)); z = unit(o * np.sin(up) + n["tangent"] * np.cos(up)); return frame_from_z(z, n["tangent"]), n["pos"] + o * n["radius"] * .86 + n["tangent"] * .0035


    def petiole_path(self, i, length=.12, up=.75, side=0.0, sag=.25, n=40):
        """Centre line of a petiole that grows out of node i: starts inside the stem, runs up along it and turns outwards."""
        d = self.nodes[i]; b = np.cross(d["tangent"], d["out"]); o = unit(d["out"] * np.cos(side) + b * np.sin(side)); T = d["tangent"]; r = d["radius"]; p = d["pos"] + o * r * .30 - T * .0065; e = unit(o * np.sin(up) + T * np.cos(up)); q = d["pos"] + o * r * .95 + T * .0015
        a = bezier(p, p + T * .003 + o * r * .1, q - e * .003, q, 9); h = unit(o * [1, 1, 0] + 1e-9); f = unit(e + h * sag * 1.2 - np.array([0, 0, sag * .9])); return np.concatenate([a[:-1], resample(bezier(q, q + e * length * .38, q + e * length * .72 - f * length * .02, q + (e * .72 + f * .28) * length, 60), n)])


def dry_stub(seed, r, l, lod=0, grav=None, mat="cuc_scar"):
    """What stays of a cut petiole or peduncle after some weeks: shrunken, twisted, bent down, with a dry cut face. Grows along +Z; grav = gravity in the local frame."""
    rng = np.random.default_rng(seed); n = 14; g = np.array([0, 0, -1.0]) if grav is None else unit(np.asarray(grav, float)); k = rng.uniform(.25, 1.1); b = rng.normal(0, .22, 3) * [1, 1, 0]; P = bezier([0, 0, -.0012], [0, 0, l * .38], np.array([0, 0, l * .70]) + (g * k * .22 + b * .5) * l, np.array([0, 0, l * .92]) + (g * k * .48 + b) * l, n); t = np.linspace(0, 1, n)
    q = r * np.interp(t, [0, .10, .35, .8, 1], [1.5, 1.15, rng.uniform(.62, .85), rng.uniform(.52, .75), rng.uniform(.6, .95)]) * (1 + .07 * curve_noise(n, 5, rng)); s = 14 if lod == 0 else 7 if lod == 1 else 5; keep = slice(None) if lod < 2 else slice(None, None, 3); m = stalk(P[keep], q[keep], mat, 5, .20, s, twist=rng.normal(0, 60), tile=.03 if mat == "cuc_scar" else .06, cap=False)
    F = frame_from_z(unit(P[-1] - P[-2])); return [m, ellipsoid(P[-1], (q[-1] * .96, q[-1] * .96, q[-1] * .22), F, 5, s, "cuc_scar_face")]


def leaf_scar(seed, r=.0025, lod=0):
    """Dry beige stub of a cut petiole, growing along +Z from the stem surface."""
    rng = np.random.default_rng(seed); l = rng.gamma(3, .0016) + .0018; n = 9; z = np.linspace(-.0012, l, n); P = np.stack([rng.normal(0, .12) * z ** 2 / l, rng.normal(0, .12) * z ** 2 / l, z], 1); q = r * np.interp(z / l, [-.3, .0, .3, .8, 1], [1.5, 1.28, .98, .86, .92]) * (1 + .05 * rng.normal(size=n)); s = 18 if lod == 0 else 8; m = stalk(P, q, "cuc_scar", 5, .13, s, tile=.03, cap=False); th = np.linspace(0, 2 * np.pi, s + 1)
    out = [m]; F = frame_from_z(unit(P[-1] - P[-3])); prof = ribs(5, .13)(th); V = []; k = (1.0, .93, .72, .45, .2, 0); dz = (0, .00012, -.0004, -.0008, -.0010, -.0011)                                                 # dried, sunken cut face with a raised rim
    for a, b in zip(k, dz):
        V.append(np.stack([q[-1] * a * prof * np.cos(th), q[-1] * a * prof * np.sin(th), np.full(s + 1, b) + .00012 * np.sin(7 * th + 9 * a) * (0 < a < 1)], 1) @ F.T + P[-1])
    V = np.array(V); out.append(Mesh(V.reshape(-1, 3), grid_faces(len(k), s + 1), np.stack([np.broadcast_to(th / 6.2832, V.shape[:2]), np.broadcast_to(np.array(k)[:, None] * .12 + .02, V.shape[:2])], -1).reshape(-1, 2), "cuc_scar_face")); return out


def stem(path, radius, nodes, seed=0, lod=0, age=(1.0, 0.0), zigzag=4.0, phyllo=2.513, az0=None, scars_below=0.0, hair_density=5.0e5, twist=1.2, stub_prob=.5, long_stub=.42, cap=True):
    """Main stem along `path` (bottom to top).
    radius: float, or function of t = 0 (bottom) .. 1 (top). nodes: arc lengths of the nodes (m). age: (bottom, top) or function of t;
    0 = growing tip, light green; 1 = old, grey-brown. zigzag: bend at each node in degrees. scars_below: nodes below this arc length get a
    dry petiole stub instead of a leaf (share long_stub of them 10 to 50 mm long, the rest cut clean). Returns Stem; .nodes give position and outward direction for the organs, also for Stem.axil(i)."""
    rng = np.random.default_rng(seed); path = np.asarray(path, float); L = arc(path)[-1]; nodes = np.sort(np.asarray(nodes, float)); ds = .0016; n = max(8, int(L / ds) + 1); s = np.linspace(0, L, n)          # centre line, nodes and frames are always made at LOD0 density, so that every LOD has the same node positions and directions
    if len(nodes):
        s = np.unique(np.concatenate([s, nodes])); n = len(s)
    P = np.stack([np.interp(s, arc(path), path[:, k]) for k in range(3)], 1)
    for _ in range(3):
        P[1:-1] = .25 * P[:-2] + .5 * P[1:-1] + .25 * P[2:]
    T, N, B = curve_frames(P, (1.0, 0, 0)); t = s / L; az0 = rng.uniform(0, 6.283) if az0 is None else az0; az = az0 + np.arange(len(nodes)) * phyllo + rng.normal(0, .16, len(nodes)); idx = np.searchsorted(s, nodes); O = np.cos(az)[:, None] * N[idx] + np.sin(az)[:, None] * B[idx] if len(nodes) else np.zeros((0, 3))
    if len(nodes) and zigzag:                                                                          # the stem leans towards every leaf base, straight internodes between
        gap = np.gradient(np.concatenate([[0], nodes, [L]]))[1:-1] if len(nodes) > 1 else np.array([L / 2]); A = np.tan(np.radians(zigzag) / 2) * np.minimum(gap, .12) / 2 * rng.uniform(.6, 1.4, len(nodes)); K = np.concatenate([[[0, 0, 0]], O * A[:, None], [[0, 0, 0]]]); off = np.stack([np.interp(s, np.concatenate([[0], nodes, [L]]), K[:, k]) for k in range(3)], 1); sg = max(1.0, .004 / (L / n)); P = P + gaussian_filter(off, (sg, 0), mode="nearest")
    fr = curve_frames(P, (1.0, 0, 0)); dense = P; f = radius if callable(radius) else (lambda x, r0=float(radius): np.full_like(x, r0)); r = f(t) * (1 + .035 * curve_noise(n, max(3, L / .06), rng)); sw = rng.uniform(.16, .30, len(nodes)); lump = curve_noise(n, max(4, L / .02), rng) * .03
    for x, k in zip(nodes, sw):
        r = r * (1 + k * np.exp(-((s - x) / np.where(s < x, .0055, .0040)) ** 2))
    dense_r = r
    if lod:                                                                                            # keep every k-th sample plus the nodes
        m = max(8, int(L / {1: .005, 2: .015}[lod]) + 1); keep = np.unique(np.concatenate([np.round(np.linspace(0, n - 1, m)).astype(int), idx])); idx = np.searchsorted(keep, idx); P, s, t, r, lump = P[keep], s[keep], t[keep], r[keep], lump[keep]; fr = tuple(a[keep] for a in fr); n = len(s)
    ag = age if callable(age) else (lambda x: age[0] + (age[1] - age[0]) * x); sides = {0: 30, 1: 12, 2: 7}[lod]; ms = []; cuts = [0] + [i for i in idx if 1 < i < n - 2] + [n - 1]; a_tw = twist * s; T, N, B = fr; N, B = np.cos(a_tw)[:, None] * N + np.sin(a_tw)[:, None] * B, -np.sin(a_tw)[:, None] * N + np.cos(a_tw)[:, None] * B; fr = (T, N, B); v0 = rng.random(); ph = rng.uniform(0, 6.283)
    rib = np.interp([float(ag(x)) for x in t], [0, 1], [.085, .125])
    for a, b in zip(cuts[:-1], cuts[1:]):                                                              # one texture age per internode; same pattern and rib depth on both sides of the node, only the tone changes a little
        key = stem_key(float(ag(.5 * (t[a] + t[b]))) + rng.normal(0, .01)); lo, hi = max(a - 1, 0), min(b + 1, n - 1); q = r[lo:hi + 1].copy()
        if lo < a:
            q[0] *= .997
        if hi > b:
            q[-1] *= .997
        ms.append(stalk(P[lo:hi + 1], q, key, 5, rib[lo:hi + 1], sides, tile=TILE, v0=v0 + s[lo] / TILE, cap=False, frames=(T[lo:hi + 1], N[lo:hi + 1], B[lo:hi + 1]), bump=lambda th, x, i=slice(lo, hi + 1): 1 + lump[i][:, None] * np.cos(th - ph)))
    if cap:
        for i, sg in ((0, -1), (n - 1, 1)):
            q = np.array([.95, .6, 0.0]); th = np.linspace(0, 2 * np.pi, sides + 1); V = P[i] + (r[i] * q[:, None] * ribs(5, .1)(th)[None])[..., None] * (np.cos(th)[None, :, None] * N[i] + np.sin(th)[None, :, None] * B[i]) + T[i] * (-.0002 if sg < 0 else -.0009); c = Mesh(V.reshape(-1, 3), grid_faces(3, sides + 1), np.full((3 * (sides + 1), 2), .3), "cuc_scar_face"); ms.append(c)
    if lod < 2 and hair_density:                                                                       # own random stream: scars and stubs below stay the same in every LOD
        q = np.linspace(0, 1, 200); a = np.interp(t, q, [float(ag(x)) for x in q]); node = 1 + .9 * np.exp(-(np.abs(s[:, None] - nodes[None]).min(1) / .007) ** 2) if len(nodes) else 1.0; ms += bristles(P, r, seed + 5, BRISTLE * np.interp(a, [0, .3, .5, .7, 1], [1.35, 1.10, .75, .38, .10]) * node, lod, frames=(T, N, B), wear=np.interp(a, [0, .3, .7, 1], [1, 1, .75, .55]))          # rubbed off and shorter on the old lower stem
        if lod == 0:
            ms += stalk_hairs(P, r, np.random.default_rng([seed, 93]), .6 * hair_density * np.interp(a, [0, .3, .7, 1], [1.6, 1.0, .45, .15]), .00115, 1.7e-5, frames=(T, N, B), bristle=0)
    st = Stem(ms, P, arc(P), r); st.dense, st.dense_r = dense, dense_r; st.top = dict(R=np.stack([N[-1], np.cross(T[-1], N[-1]), T[-1]], 1), t=P[-1].copy(), r=float(r[-1]), v0=float(v0 + s[-1] / TILE), key=key)
    for i, (x, k) in enumerate(zip(nodes, idx)):
        o = unit(O[i] - T[k] * O[i].dot(T[k])); nd = dict(index=i, s=float(st.s[k]), pos=P[k].copy(), out=o, tangent=T[k].copy(), radius=float(r[k]), scar=bool(x < scars_below)); st.nodes.append(nd)
        if nd["scar"]:
            e = rng.uniform(.75, 1.25); R = frame_from_z(unit(o * np.sin(e) + T[k] * np.cos(e)), T[k]); q = P[k] + o * r[k] * .90; r_s = rng.uniform(.0022, .0030) * r[k] / .0055; sd_, u_, l_, a_ = int(rng.integers(1 << 30)), rng.random(), rng.random(), rng.random()          # clean scar, short dry stub, or a long one where the knife was held away from the stem
            ms += [m.transform(R=R, t=q) for m in (leaf_scar(sd_, r_s, lod) if u_ > long_stub else dry_stub(sd_, r_s, .010 + .042 * l_ ** 2.2, lod, R.T @ [0, 0, -1.0], "cuc_scar" if a_ < .55 else "cuc_petiole_dead" if a_ < .8 else "cuc_petiole_old"))]
            if rng.random() < stub_prob:                                                               # what is left of a peduncle or a dead tendril
                sd = rng.choice([-1, 1]) * rng.uniform(.5, .9); o2 = unit(o * np.cos(sd) + np.cross(T[k], o) * np.sin(sd)); q = P[k] + o2 * r[k] * .85 + T[k] * .002
                if rng.random() < .55:
                    l = rng.uniform(.005, .026); R2 = frame_from_z(unit(o2 + rng.uniform(-.1, .5) * T[k]), T[k]); ms += [m.transform(R=R2, t=q) for m in dry_stub(int(rng.integers(1 << 30)), rng.uniform(.0013, .0019), l, lod, R2.T @ [0, 0, -1.0])]
                else:
                    o3 = place(tendril(int(rng.integers(1 << 30)), rng.uniform(.03, .09), "dry", lod), frame_from_z(unit(o2 + .4 * T[k])), q); ms += o3.meshes
    return st


def stem_path(seed, length, lean=(0, 0), wander=.006):
    """Convenience: gently wandering vertical path from the origin to +Z."""
    rng = np.random.default_rng(seed); n = max(20, int(length / .01)); z = np.linspace(0, length, n); k = max(2, length / .25); f = np.minimum(z / .1, 1); return np.stack([lean[0] * z + wander * curve_noise(n, k, rng, 1) * f, lean[1] * z + wander * curve_noise(n, k, rng, 1) * f, z], 1)


# ------------------------------------------------------------------------------------------------ small leaves, growing tip, side shoot
VEIN = np.array([0.0, .86, 1.72]); VLEN = np.array([1.0, .76, .54])               # half blade: angle from the midrib, length of the main veins


def tip_outline(phi, rng=None, teeth=True):
    """Radius of a five-lobed young blade at angle phi from the midrib, blade length = 1."""
    a = np.abs(phi); r = PchipInterpolator([0, .16, .43, .72, .86, 1.02, 1.30, 1.58, 1.72, 1.95, 2.35, 2.75, 3.1416], [1.0, .86, .66, .70, .76, .69, .54, .52, .54, .50, .46, .34, .05])(a)
    if teeth:
        w = np.abs(((a * 6.2 + .25) % 1) - .4); r = r * (1 + .075 * np.clip(1 - w * 2.6, 0, 1) ** .8 * smooth(2.9, 2.3, a))
    return r


def small_leaf(seed, L=.02, fold=.5, curl=.5, lod=0, hair=True):
    """Young hairy blade, attachment at the origin, midrib along +Y, upper side +Z. fold 0 = flat, 1 = closed like a book."""
    rng = np.random.default_rng(seed); nphi, nr = {0: (157, 13), 1: (61, 7), 2: (25, 4)}[lod]; phi = np.linspace(-3.02, 3.02, nphi); r = np.linspace(0, 1, nr) ** .85; k = tip_outline(phi) * (1 + .05 * curve_noise(nphi, 7, rng)); F, R = np.meshgrid(phi, r, indexing="ij"); Q = R * k[:, None] * L; x, y = np.sin(F) * Q, np.cos(F) * Q; uv = np.stack([.5 + x / (1.72 * L), .30 + y / (1.72 * L)], -1)
    d = np.min(np.abs(np.abs(F)[..., None] - VEIN), -1); z = L * (.050 + .08 * fold) * smooth(0, .30, d) * R ** .9 + L * .012 * np.sin(Q / L * 26 + np.abs(F) * 3) * smooth(.03, .2, d) * R - L * .16 * smooth(1.9, 3.0, np.abs(F)) * R + L * .05 * R ** 3 * np.sin(F * rng.uniform(4, 6) + rng.uniform(0, 6))
    a = 1.42 * fold * (1 - .25 * y / L); ax = np.abs(x); X = np.sign(x) * (ax * np.cos(a) - z * np.sin(a) * .6); Z = ax * np.sin(a) + z * np.cos(a); c = curl * y / L; Y = np.where(np.abs(curl) > 1e-3, np.sin(c) * (L / curl if abs(curl) > 1e-3 else 1), y) - Z * np.sin(c); Z = Z * np.cos(c) + (1 - np.cos(c)) * (L / curl if abs(curl) > 1e-3 else 0); tw = rng.normal(0, .35) * y / L; X, Z = X * np.cos(tw) - Z * np.sin(tw), X * np.sin(tw) + Z * np.cos(tw)
    m = Mesh(np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(nphi, nr)[:, ::-1], uv.reshape(-1, 2), "leaf:cuc_tipleaf"); n = m.normals(); out = [m]
    if n[len(n) // 2 + 2] @ np.array([0, 0, 1]) < 0:
        m.flip()
    if lod == 0 and hair:
        n = m.normals(); area = 1.1 * L * L; k = int(area * 1.6e6) + 30; i = rng.integers(0, len(m.v), k); e = (np.arange(nphi) * nr + nr - 1); i = np.concatenate([i, rng.choice(e, min(k // 3, 4 * nphi))]); out.append(hairs(m.v[i], n[i] * rng.choice([1, -1], len(i))[:, None], .0009, 1.3e-5, rng, "hair", seg=2))
    return out


def _leaflet_on_petiole(rng, p, d, lp, L, fold, lod, r=.0009, droop=.0, curl=None):
    """Tiny petiole from p along d with a small folded blade at its end."""
    d = unit(np.asarray(d, float)); h = unit(np.array([d[0], d[1], 1e-6])); q = p + d * lp + np.array([0, 0, lp * .18]); c = bezier(p, p + d * lp * .35, q - (d + np.array([0, 0, .4])) * lp * .3, q, 14 if lod == 0 else 5); rr = r * np.interp(np.linspace(0, 1, len(c)), [0, .15, 1], [1.5, 1.05, .85]); ms = [stalk(c, rr, "cuc_petiole", 5, .10, 12 if lod == 0 else 5, tile=.06)]
    hs = int(rng.integers(1 << 30))
    if lod == 0:
        ms += stalk_hairs(c, rr, np.random.default_rng(hs), 1.6e6, .0012, 1.5e-5, seg=2)
    if lod == 1:
        ms += bristles(c, rr, hs, 2.6 * BRISTLE, lod, amp=.10, length=(.0008, .0018), radius=6e-5)
    t = unit(c[-1] - c[-3]); f = unit(h * np.cos(droop) - np.array([0, 0, np.sin(droop)]) + t * .5); u = unit(np.cross(np.cross(f, [0, 0, 1.0]), f)); u = -u if u[2] < 0 else u; F = np.stack([np.cross(f, u), f, u], 1) @ rot([0, 1, 0], rng.normal(0, .3)); return ms + [m.transform(R=F, t=c[-1]) for m in small_leaf(int(rng.integers(1 << 30)), L, fold, rng.uniform(-.4, 1.2) if curl is None else curl, lod)]


def shoot_tip(rng, P0, d, r, lod, size=1.0, n_leaf=5, n_bud=5, n_tendril=2):
    """Crowded end of a shoot: folded leaves round the bud, flower buds and stretching tendrils. P0 = last stem point."""
    F = frame_from_z(d); ms = []; a0 = rng.uniform(0, 6.283); rel = np.linspace(1, 0, n_leaf); loc = lambda a, e: unit(F @ np.array([np.cos(a) * np.sin(e), np.sin(a) * np.sin(e), np.cos(e)]))
    for i in range(n_leaf):                                                                            # outer = oldest, biggest, most open
        k = rel[i]; a = a0 + i * 2.513 + rng.normal(0, .2); L = size * np.interp(k, [0, .3, 1], [.004, .010, .030]) * rng.uniform(.85, 1.15); e = np.interp(k, [0, 1], [.10, .75]) * rng.uniform(.8, 1.25); p = P0 - F[:, 2] * size * .016 * k; ms += _leaflet_on_petiole(rng, p + loc(a, 1.5) * r * .6, loc(a, e), size * np.interp(k, [0, .4, 1], [.002, .008, .026]) * rng.uniform(.8, 1.2), L, np.interp(k, [0, .5, 1], [.98, .80, .40]) * rng.uniform(.85, 1.1), lod, r * np.interp(k, [0, 1], [.28, .55]), droop=np.interp(k, [0, 1], [-1.1, -.15]) + rng.normal(0, .15), curl=np.interp(k, [0, 1], [1.3, .5]))
    for i in range(n_bud):
        a = rng.uniform(0, 6.283); k = rng.random(); p = P0 - F[:, 2] * size * .014 * k + loc(a, 1.5) * r * .7; dd = loc(a, rng.uniform(.3, .9)); l = size * rng.uniform(.002, .006); c = np.stack([p, p + dd * l * .5, p + dd * l]); ms.append(stalk(c, .00055 * size, "cuc_peduncle", 0, 0, 7 if lod == 0 else 4, tile=.06)); B = frame_from_z(dd); b = flower(int(rng.integers(1 << 30)), "male", "bud", size * rng.uniform(.0055, .0105), lod if lod else 1); ms += [m.transform(R=B, s=.62, t=c[-1]) for m in b]
    for i in range(n_tendril):
        a = a0 + i * 2.6 + rng.uniform(.6, 1.2); q = place(tendril(int(rng.integers(1 << 30)), size * rng.uniform(.030, .075), "young", lod, r=.00036 * size ** .5), frame_from_z(loc(a, rng.uniform(.25, .7))), P0 - F[:, 2] * size * .012 * rng.random() + loc(a, 1.5) * r * .6); ms += q.meshes
    ms.append(ellipsoid(P0 + F[:, 2] * r * .3, (r * .7, r * .7, r * 1.3), F, mat="cuc_stem_a0")); return ms


def apex(seed, lod=0, r=.0032, height=.05, size=1.0, v0=0.0, key="cuc_stem_a0"):
    """Growing tip on a short tapering stem piece: joins a main stem of radius r at the origin and grows along +Z.
    On a Stem: place(apex(seed, lod, **{k: st.top[k] for k in ("r", "v0", "key")}), st.top["R"], st.top["t"])."""
    rng = np.random.default_rng(seed); n = 40 if lod == 0 else 14; e = rng.normal(0, .35, 2); P = bezier([0, 0, 0], [0, 0, height * .4], [e[0] * height * .2, e[1] * height * .2, height * .75], [e[0] * height * .5, e[1] * height * .5, height], n); t = np.linspace(0, 1, n); q = r * np.interp(t, [0, .6, 1], [1, .72, .42]); nodes = [.18, .46, .70]
    for x in nodes:
        q = q * (1 + .25 * np.exp(-((t - x) * height / .0028) ** 2))
    j = int(nodes[0] * (n - 1)); ms = [stalk(P[:j + 2], q[:j + 2], key, 5, .09, 30 if lod == 0 else 12, twist=1.2, v0=v0, tile=TILE, cap=False, up=(1.0, 0, 0)), stalk(P[j:], q[j:], "cuc_stem_a0", 5, .09, 30 if lod == 0 else 12, twist=1.2, v0=v0 + nodes[0] * height / TILE, tile=TILE, cap=False, frames=_turn(P, 1.2, j))] + bristles(P, q, seed, 2.0 * BRISTLE, lod, twist=1.2, length=(.0010, .0024), radius=7e-5) + (stalk_hairs(P, q, np.random.default_rng([seed, 93]), 9e5, .0012, 1.5e-5, bristle=0) if lod == 0 else []); a0 = rng.uniform(0, 6.283)
    for i, x in enumerate(nodes):                                                                      # three small leaves that already unfold
        j = int(x * (n - 1)); a = a0 + i * 2.513; k = 1 - i / 3; d = np.array([np.cos(a) * .8, np.sin(a) * .8, .75]); ms += _leaflet_on_petiole(rng, P[j] + unit(d * [1, 1, 0]) * q[j] * .7, d, size * (.022 + .026 * k) * rng.uniform(.85, 1.15), size * (.024 + .022 * k) * rng.uniform(.9, 1.1), (.50 - .22 * k) * rng.uniform(.7, 1.3), lod, .0010 + .0005 * k, droop=rng.uniform(-.1, .45), curl=rng.uniform(-.6, .5)); b = unit(np.array([np.cos(a + 1.1), np.sin(a + 1.1), 1.1])); ms += place(tendril(int(rng.integers(1 << 30)), size * rng.uniform(.05, .10), "young", lod, r=.00042), frame_from_z(b), P[j] + unit(b * [1, 1, 0]) * q[j] * .7).meshes
        for _ in range(2):
            b = unit(np.array([np.cos(a + rng.normal(0, .5)), np.sin(a + rng.normal(0, .5)), 1.0])); p = P[j] + unit(b * [1, 1, 0]) * q[j] * .8; c = np.stack([p, p + b * .002, p + b * .0045]); ms.append(stalk(c, .0005, "cuc_peduncle", 0, 0, 7, tile=.06)); ms += [m.transform(R=frame_from_z(b), s=.7, t=c[-1]) for m in flower(int(rng.integers(1 << 30)), "male", "bud", rng.uniform(.007, .012), lod if lod else 1)]
    ms += shoot_tip(rng, P[-1], unit(P[-1] - P[-3]), q[-1], lod, size); return Organ("apex", "stem", ms, np.zeros(3), np.array([0, 0, 1.0]), False, dict(length=float(height), diameter=float(2 * r)), P)


def side_shoot(seed, length=None, lod=0):
    """Side shoot (1 to 12 cm) from a leaf axil, to be pinched off. Local frame: base at the origin, +Z out of the axil. Removable Organ."""
    rng = np.random.default_rng(seed); L = length or float(np.exp(rng.uniform(np.log(.012), np.log(.12)))); g = np.clip(L / .10, 0, 1.1); r = np.interp(L, [.01, .05, .12], [.0011, .0018, .0026]); n = max(12, int(L / .0018)) if lod == 0 else 10; e = rng.uniform(-.25, .6); P = bezier([0, 0, -.001], [0, 0, L * .35], [L * e * .25, 0, L * .70], [L * e * .5, (e2 := rng.normal(0, .06)) * L, L * .97], n); D = bezier([0, 0, -.001], [0, 0, L * .35], [L * e * .25, 0, L * .70], [L * e * .5, e2 * L, L * .97], 201); t = np.linspace(0, 1, n); q = r * np.interp(t, [0, .04, .5, 1], [1.45, 1.15, .95, .60]); nd = np.arange(.35, .92, max(.22, .020 / L)) if L > .03 else []
    for x in nd:
        q = q * (1 + .22 * np.exp(-((t - x) * L / .003) ** 2))
    ms = [stalk(P, q, "cuc_stem_a0", 5, .10, 20 if lod == 0 else 8, tile=TILE, cap=False)] + bristles(P, q, seed, 2.0 * BRISTLE, lod, amp=.10, length=(.0010, .0023), radius=7e-5) + (stalk_hairs(P, q, np.random.default_rng([seed, 93]), 9e5, .0011, 1.5e-5, bristle=0) if lod == 0 else []); a0 = rng.uniform(0, 6.283)
    for i, x in enumerate(nd):
        j = int(x * (n - 1)); a = a0 + i * 2.513; k = (1 - x) * g; d = unit(np.array([np.cos(a) * .8, np.sin(a) * .8, .8])); ms += _leaflet_on_petiole(rng, P[j] + d * q[j] * .6, d, (.010 + .034 * k) * rng.uniform(.8, 1.2), (.013 + .040 * k) * rng.uniform(.85, 1.15), np.interp(k, [0, .6], [.6, .15]) * rng.uniform(.7, 1.3), lod, .0008 + .0009 * k, droop=rng.uniform(-.1, .5), curl=rng.uniform(-.7, .4))
        if rng.random() < .85:
            b = unit(np.array([np.cos(a + 1.3), np.sin(a + 1.3), .9])); ms += place(tendril(int(rng.integers(1 << 30)), rng.uniform(.03, .10) * (.5 + g), "young" if rng.random() < .75 else "free", lod, r=.00040), frame_from_z(b), P[j] + b * q[j] * .6).meshes
    sz = float(np.interp(L, [.01, .04, .12], [.42, .62, .80])); ms += shoot_tip(rng, P[-1], unit(P[-1] - P[-3]), q[-1], lod, sz, 4 if L < .03 else 5, 2 if L < .03 else 4, 1 if L < .03 else 2)
    return Organ("side_shoot", "side_shoot", ms, np.zeros(3), np.array([0, 0, 1.0]), True, dict(detach=[0, 0, 0], cut=[0, 0, .002], grasp=D[80].tolist(), tip=P[-1].tolist(), diameter=float(2 * r), length=float(L), mass=float(950 * np.pi * r * r * L + .30 * (.013 + .04 * g) ** 2 * max(len(nd), 1) + .0002), force_detach=_assumed(5.0 * float(np.clip(L / .06, .3, 1.6)), "break out of the axil")), D[::4])


def petiole(path, r0=.0031, r1=.0023, seed=0, lod=0, hair_density=6.0e5):
    """Ribbed hairy leaf stalk along a path (stem to blade), key cuc_petiole. For leaf generators that want the same look as the stem.
    The base is thin because the path is expected to start inside the stem (Stem.petiole_path)."""
    rng = np.random.default_rng(seed); P = np.asarray(path, float); t = arc(P) / arc(P)[-1]; x = arc(P); q = np.interp(t, [0, .10, 1], [r0, r0, r1]) * np.interp(x, [0, .0035, .0085, .013, .024], [.30, .85, 1.32, 1.20, 1.0]); ms = [stalk(P, q, "cuc_petiole", 5, .11, 22 if lod == 0 else 9 if lod == 1 else 6, twist=(tw := rng.normal(0, 3)), tile=.06, cap=False)]; return ms + bristles(P, q, seed, BRISTLE, lod, amp=.11, twist=tw) + (stalk_hairs(P, q, rng, .6 * hair_density, .00115, 1.7e-5, bristle=0) if lod == 0 else [])


# ------------------------------------------------------------------------------------------------ clip and string
def _arc_band(prof, R, a0, a1, n, mat):
    """Closed profile [(radial, z)] swept round +Z from angle a0 to a1; every profile edge is its own flat strip (crisp plastic edges)."""
    Q = np.asarray(prof, float); a = np.linspace(a0, a1, n); ar = .5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]); Q = Q if ar > 0 else Q[::-1]; ms = []; per = 0
    for i in range(len(Q)):
        p, q = Q[i], Q[(i + 1) % len(Q)]; rr = R + np.array([p[0], q[0]]); V = np.stack([np.outer(np.cos(a), rr), np.outer(np.sin(a), rr), np.broadcast_to([p[1], q[1]], (n, 2))], -1); l = np.linalg.norm(q - p); uv = np.stack(np.broadcast_arrays((a * R)[:, None] / .02, np.array([per, per + l])[None] / .02), -1); ms.append(Mesh(V.reshape(-1, 3), grid_faces(n, 2), uv.reshape(-1, 2), mat)); per += l
    for k, fl in ((0, False), (n - 1, True)):
        V = np.stack([(R + Q[:, 0]) * np.cos(a[k]), (R + Q[:, 0]) * np.sin(a[k]), Q[:, 1]], 1); c = V.mean(0); f = np.array([[i, (i + 1) % len(Q), len(Q)] for i in range(len(Q))]); ms.append(Mesh(np.vstack([V, c]), f[:, ::-1] if fl else f, None, mat))
    return merge(ms, mat)


def _bar(c, half, F=np.eye(3), bev=.00018, mat="cuc_clip"):
    """Box with small bevels, flat shaded."""
    h = np.asarray(half, float); b = min(bev, .4 * h.min()); ms = []
    x, y = h[0], h[1]; Q = np.array([[-x + b, -y], [x - b, -y], [x, -y + b], [x, y - b], [x - b, y], [-x + b, y], [-x, y - b], [-x, -y + b]]); S = Q * (1 - b / np.maximum(np.abs(Q).max(0), 1e-9)); lv = [(-h[2], S), (-h[2] + b, Q), (h[2] - b, Q), (h[2], S)]
    for (z0, A), (z1, B) in zip(lv[:-1], lv[1:]):
        for i in range(8):
            j = (i + 1) % 8; ms.append(Mesh([[*A[i], z0], [*A[j], z0], [*B[j], z1], [*B[i], z1]], [[0, 1, 2, 3]], [[0, 0], [.1, 0], [.1, .1], [0, .1]], mat))
    for z, fl in ((-h[2], True), (h[2], False)):
        V = np.column_stack([S, np.full(8, z)]); f = np.array([[0, i, i + 1] for i in range(1, 7)]); ms.append(Mesh(V, f[:, ::-1] if fl else f, None, mat))
    return merge(ms, mat).transform(R=np.asarray(F), t=np.asarray(c, float))


def vine_clip(seed=0, color="white", r_in=.0098, lod=0, open_=0.0):
    """Two-part plastic ring clip, about 22 mm outside, axis +Z, centre at the origin; hinge with the string slot at +X, latch at -X.
    Place it so that the string passes at clip point (r_in + 0.0022, 0). color: white, green or a material key (cuc_clip_r0 ... r3).
    open_: one half swung open about the hinge (rad)."""
    rng = np.random.default_rng(seed); mat = color if color.startswith("cuc_") else "cuc_clip" if color == "white" else "cuc_clip_green"; n = {0: 40, 1: 14, 2: 7}[lod]; h, w, f = .0036, .0010, .0019; b = .00022; R = r_in
    I = [(0, -h + b), (b, -h), (f - b, -h), (f, -h + b), (f, -h + .0011), (w, -h + .0014), (w, h - .0014), (f, h - .0011), (f, h - b), (f - b, h), (b, h), (0, h - b)]; g = .13; ms = []   # C section: band with two flanges
    for sg, off in ((1, 0.0), (-1, rng.uniform(.0001, .0004))):
        i0 = len(ms); m = _arc_band(I, R, g, np.pi - .07, n, mat); m.v[:, 2] += off; m.v[:, 1] += .0001
        if sg < 0:
            m.v[:, 1] *= -1; m.flip()
        ms.append(m)
        for a in (.75, 1.57, 2.40):                                                                    # stiffening webs between the flanges
            d = np.array([np.cos(a), sg * np.sin(a), 0]); ms.append(_bar(d * (R + (w + f) / 2 - .0001), ((f - w) / 2 + .0001, .00035, h - .0011), np.stack([d, np.cross([0, 0, 1.0], d), [0, 0, 1.0]], 1), .0001, mat))
        x0 = R * np.cos(g) + .0004; ms.append(_bar([x0 + .0016, sg * .00185, 0], (.0021, .00055, h * .92), mat=mat)); ms.append(_bar([x0 + .0034, sg * .00235, 0], (.0006, .00095, h * .92), mat=mat))      # jaws that hold the string
        ms.append(_bar([-R - .0028, sg * .00095, 0], (.0032, .00050, h * (.80 if sg > 0 else .62)), mat=mat));
        for k in range(3 if lod == 0 else 0):                                                          # grip ribs on the finger tabs
            ms.append(_bar([-R - .0032 - .0010 * k, sg * .00150, 0], (.00020, .00016, h * .55), bev=.00006, mat=mat))
        if sg < 0 and open_:
            p = np.array([R + .0014, -.0012, 0]); [q.transform(t=-p).transform(R=rot([0, 0, 1], open_), t=p) for q in ms[i0:]]
    ms.append(_bar([-R - .0062, .0010 if open_ else 0, 0], (.00045, .0009 if open_ else .0019, h * .5), mat=mat)); ms.append(_bar([R + .0002, 0, 0], (.0002, .0019, h * .75), bev=.0001, mat=mat))
    return Organ("clip", "clip", [merge(ms, mat)], np.zeros(3), np.array([0, 0, 1.0]), False, dict(diameter=float(2 * (R + f)), string_point=[R + .0022, 0, 0]), None)


def clip_on(st, s, string_xy, seed=0, color="white", lod=0):
    """Clip round the stem at arc length s, turned and shifted so that a vertical string at string_xy lies in its slot."""
    rng = np.random.default_rng(seed + 5); P, T, r = st.at(s); o = vine_clip(seed, color, lod=lod); d = np.array([string_xy[0] - P[0], string_xy[1] - P[1], 0]); u = unit(d); R = rot(np.cross([0, 0, 1.0], u), rng.normal(0, .06)) @ np.stack([u, np.cross([0, 0, 1.0], u), [0, 0, 1.0]], 1); return place(o, R, np.array([string_xy[0], string_xy[1], P[2]]) - R @ np.array(o.work["string_point"]))


def twine_path(C, r=.0010, pitch=.011, seed=0, lod=0, mat="cuc_string", fuzz=1.0):
    """Two-strand white PE twine along any path C, with a few loose fibres."""
    rng = np.random.default_rng(seed); L = arc(C)[-1]; k = max(8, int(L / pitch * (12 if lod == 0 else 6))); P = resample(np.asarray(C, float), k); s = arc(P); T, N, B = curve_frames(P); out = []; strands = 2 if lod < 2 else 1; ph = rng.uniform(0, 6.283); tw = 2 * np.pi * s / pitch + ph + .5 * curve_noise(k, max(3, L / .05), rng)
    for i in range(strands):
        a = tw + i * np.pi; q = P + (np.cos(a)[:, None] * N + np.sin(a)[:, None] * B) * r * (.50 if strands == 2 else 0); rr = r * (.60 if strands == 2 else .95) * (1 + .10 * curve_noise(k, max(3, L / .015), rng)); out.append(stalk(q, rr, mat, 4 if lod == 0 else 0, .07, 10 if lod == 0 else 5, twist=2 * np.pi / pitch * 1.3 if lod == 0 else 0, tile=.03, cap=False))
    if lod == 0 and fuzz:
        out += [Mesh(m.v, m.f, None, mat) for m in stalk_hairs(P, r * .9, rng, 2.2e4 * fuzz, .0060, 2.6e-5, 0, 0, lean=1.6, bend=1.2, seg=5, bristle=0)]
    return merge(out, mat)


def string(p0, p1, seed=0, r=.0010, slack=.0, lod=0):
    """Hanging string from p0 to p1 as an Organ of class "string"."""
    rng = np.random.default_rng(seed); p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L = np.linalg.norm(p1 - p0); n = max(12, int(L / .02)); t = np.linspace(0, 1, n)[:, None]; F = frame_from_z(p1 - p0); w = np.sin(np.pi * t[:, 0]); C = p0 * (1 - t) + p1 * t + (curve_noise(n, max(2, L / .3), rng, 1) * w * slack)[:, None] * F[:, 0] + (curve_noise(n, max(2, L / .3), rng, 1) * w * slack)[:, None] * F[:, 1]
    return Organ("string", "string", [twine_path(C, r, seed=seed, lod=lod)], p0, F[:, 2], False, dict(diameter=float(2 * r), length=float(L)), C)


def string_around(st, s0, s1, pitch=.16, seed=0, r=.0010, lod=0):
    """String wound round the stem between arc lengths s0 and s1 (stem twisted round its string, common without clips)."""
    rng = np.random.default_rng(seed); x = np.linspace(s0, s1, max(20, int((s1 - s0) / .006))); T, N, B = curve_frames(st.P, (1.0, 0, 0)); at = lambda A: np.stack([np.interp(x, st.s, A[:, k]) for k in range(3)], 1); a = 2 * np.pi * (x - s0) / pitch + rng.uniform(0, 6.283); R = np.interp(x, st.s, st.r) * 1.06 + r; C = at(st.P) + R[:, None] * (np.cos(a)[:, None] * at(N) + np.sin(a)[:, None] * at(B)); return Organ("string_wound", "string", [twine_path(C, r, seed=seed, lod=lod)], C[0], unit(C[1] - C[0]), False, dict(diameter=float(2 * r)), C)


# ------------------------------------------------------------------------------------------------ textures of the other parts
STALKS = dict(  # ridge, face, furrow (sRGB), roughness, brown patches, hair dots, tile length (m), circumference (m)
    stem_a0=((186, 202, 126), (158, 182, 94), (128, 158, 70), .50, .0, 1.0, TILE, .031), stem_a1=((176, 194, 118), (142, 170, 84), (112, 146, 62), .50, .0, .9, TILE, .031), stem_a2=((166, 184, 112), (128, 158, 78), (100, 134, 58), .52, .06, .8, TILE, .031),
    stem_a3=((160, 176, 110), (122, 148, 78), (96, 124, 58), .55, .18, .6, TILE, .031), stem_a4=((160, 166, 112), (126, 140, 84), (100, 114, 62), .62, .42, .4, TILE, .031), stem_a5=((162, 152, 110), (132, 126, 84), (104, 98, 62), .72, .80, .25, TILE, .031),
    petiole=((180, 196, 124), (146, 172, 88), (114, 146, 64), .50, .0, .9, .06, .017), peduncle=((168, 188, 112), (124, 154, 72), (96, 130, 54), .46, .0, .6, .06, .014), tendril=((204, 212, 140), (186, 200, 116), (164, 184, 94), .42, .0, .1, .06, .004),
    tendril_dry=((186, 166, 126), (156, 134, 96), (112, 92, 62), .78, .5, .0, .06, .003), scar=((204, 188, 148), (176, 154, 110), (128, 104, 70), .86, .5, .0, .03, .016))

STALKS |= {f"stem_a{i}h": tuple(tuple(.5 * (p + q) for p, q in zip(x, y)) if isinstance(x, tuple) else .5 * (x + y) for x, y in zip(STALKS[f"stem_a{i}"], STALKS[f"stem_a{i + 1}"])) for i in range(STEM_AGES - 1)}      # at the end: the order of the others is their seed


def stalk_texture(name, seed=0, res=2048):
    """Five pale ridges at u = k / 5, green furrows with fine vascular lines, hair dots, corky patches, dust. Seamless in u and v."""
    ridge, face, fur, ro, br, dots, tile, circ = STALKS[name]; rng = np.random.default_rng([seed, 0 if name.startswith("stem") else list(STALKS).index(name)]); W = max(128, res // 4); H = res; U, V = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H); ridge, face, fur = (srgb2lin(c) for c in (ridge, face, fur)); mm = 1e-3

    def N(mv, mu, o=2):                                                                                # periodic in both directions
        n = anoise((H, W), tile / (mv * mm), max(3, circ / (mu * mm)), rng, o); m = anoise((H, W), tile / (mv * mm), max(3, circ / (mu * mm)), rng, o); w = smooth(0, 1, np.abs(2 * V - 1)); return (n * np.sqrt(1 - w) + m[np.r_[H // 2:H, 0:H // 2]] * np.sqrt(w))
    k = np.cos(2 * np.pi * 5 * (U + .006 * N(22, 6, 1))); five = name.startswith(("stem", "petiole", "peduncle", "scar")); line = anoise((H, W), 2, circ / (.42 * mm) if circ > .01 else 5, rng, 2) + .45 * N(7, .5, 1)
    c = mix(mix(face * np.ones((H, W, 3), np.float32), fur, smooth(-.05, -.95, k) * .8 if five else .4 * smooth(0, 1, N(9, 2))), ridge, smooth(.45, 1.0, k) * .85 if five else .4 * smooth(0, 1, N(14, 2)))
    c = mix(c, ridge, .26 * smooth(.1, 1, line)); c = c * (1 - .10 * smooth(.1, 1, -line) + .07 * N(18, 6, 3) + .045 * N(.8, .5, 2))[..., None]; h = 2.2e-5 * line + 1.0e-5 * N(1.2, .6, 2); rough = ro + .05 * N(12, 5) + .03 * N(1, .6)
    if dots:                                                                                           # pale swollen bases of the hairs
        n = int(tile * circ / (1.0 * mm) ** 2 * .55); q = np.stack([rng.uniform(0, circ, n), rng.uniform(0, tile, n)], 1); X = np.stack([U * circ, V * tile], -1); d = cKDTree(q, boxsize=(circ, tile)).query(X, workers=4)[0].astype(np.float32); w = np.exp(-(d / (.10 * mm)) ** 2); c = mix(c, srgb2lin((206, 216, 164)), .55 * dots * w); h = h + 4e-5 * w * dots
    if br:                                                                                             # cork, dried epidermis, cracks along the stem
        p = N(17, 5, 4) + .35 * k + .25 * N(2.2, .8, 2); w = smooth(1.15 - 1.35 * br, 1.65 - 1.35 * br, p + .55); cork = ramp(.5 + .5 * N(6, 1.0, 3), [(0, (112, 88, 58)), (.5, (150, 126, 86)), (1, (184, 164, 122))]); c = mix(c, cork, .88 * w); cr = smooth(.50, .95, anoise((H, W), tile / (9 * mm), circ / (.55 * mm), rng, 2)) * w; c = mix(c, srgb2lin((82, 62, 42)), .55 * cr); h = h - 6e-5 * cr + 2.5e-5 * w * N(.9, .5, 2); rough = rough + .20 * w
    dust = smooth(.5, 1.5, N(15, 6, 4) + .5 * N(.6, .5, 2)) * (.10 + .15 * br); c = mix(c, srgb2lin((190, 184, 162)), dust); rough = rough + .3 * dust
    for _ in range(int(rng.poisson(10 + 40 * br)) if circ > .01 else 0):                               # small brown specks
        y, x, r = rng.uniform(0, tile), rng.uniform(0, circ), rng.uniform(.08, .30) * mm; d = np.hypot((np.abs(U * circ - x) + circ / 2) % circ - circ / 2, ((np.abs(V * tile - y) + tile / 2) % tile - tile / 2) * .6); c = mix(c, srgb2lin((112, 82, 50)), .7 * smooth(r, r * .5, d))
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 / (tile / H); gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / (circ / W); n = np.stack([-gx, gy * -1, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); up = slice(None, None, -1)
    return dict(albedo=lin2srgb8(c[up]), normal=(255 * (n[up] * .5 + .5) + .5).astype(np.uint8), rough=(255 * np.clip(rough[up], .1, 1)).astype(np.uint8))


def petal_texture(seed=0, res=1024, dry=False, bud=False, wilt=False):
    """One corolla lobe: u across, v from the base to the tip. Soft yellow, greenish main veins, net of fine veins, crumpled relief."""
    rng = np.random.default_rng([seed, int(dry)]); y, x = np.meshgrid(1 - (np.arange(res) + .5) / res, 2 * (np.arange(res) + .5) / res - 1, indexing="ij"); N = lambda c, o=3: anoise((res, res), c, c, rng, o, wrap=False); wx = x + .03 * N(5, 2); prof = .22 + .95 * np.sin(np.pi * np.clip(y * .82 + .04, 0, 1)) ** .8; g = lambda d, w: np.exp(-(d / w) ** 2); v1 = g(wx, .020 * (1.35 - y)) + sum(a * g(np.abs(wx) - k * prof, .016 * (1.4 - y)) for k, a in ((.42, .9), (.80, .55)))
    pts = np.stack([rng.uniform(-1.05, 1.05, 420), rng.uniform(0, 1.05, 420) * 2.0], 1); d, _ = cKDTree(pts).query(np.stack([x + .02 * N(14), y * 2.0 + .02 * N(14)], -1), k=2, workers=4); e = (d[..., 1] - d[..., 0]).astype(np.float32); v2 = g(e, .012); d3, _ = cKDTree(np.stack([rng.uniform(-1.05, 1.05, 3800), rng.uniform(0, 2.1, 3800)], 1)).query(np.stack([x, y * 2.0], -1), k=2, workers=4); e3 = (d3[..., 1] - d3[..., 0]).astype(np.float32)
    v1 = np.clip(v1, 0, 1); h = -1.4e-4 * v1 + 1.3e-4 * np.sqrt(np.clip(e / .10, 0, 1)) + 4.2e-5 * np.sqrt(np.clip(e3 / .035, 0, 1)) + 1.5e-4 * N(7, 3) + 4.5e-5 * N(34, 2)
    if dry:
        c = ramp(.5 + .55 * N(4, 4) + .10 * (y - .5), [(0, (142, 98, 54)), (.3, (190, 148, 88)), (.65, (220, 188, 126)), (1, (234, 212, 164))] if not wilt else [(0, (196, 104, 26)), (.3, (222, 138, 34)), (.65, (236, 164, 48)), (1, (240, 190, 84))]); c = mix(c, srgb2lin((150, 104, 56)), .50 * np.clip(v1 + .6 * v2, 0, 1)); c = mix(c, srgb2lin((124, 80, 44)), .7 * smooth(.86, 1.0, y + .10 * N(7))); c = c * (1 + .12 * N(60, 2))[..., None]; b, h = c * 1.05, h * 1.3 + 1.5e-4 * N(16, 3); tr = mix(c, srgb2lin((170, 110, 50)), .4 * np.ones((res, res))); ro = .72 + .06 * N(20)
    else:
        c = ramp(y + .08 * N(4, 3), [(0, (176, 194, 84)), (.10, (214, 206, 60)), (.26, (246, 210, 14)), (.6, (251, 215, 12)), (1, (249, 208, 22))]); c = c * (1 + .05 * N(5, 3) + .035 * N(60, 2))[..., None]; c = mix(c, srgb2lin((214, 176, 30)), np.clip(.62 * v1 + .36 * v2 + .10 * np.exp(-(e3 / .006) ** 2), 0, 1)); c = mix(c, srgb2lin((158, 172, 62)), .70 * v1 * smooth(.62, .05, y)); c = mix(c, srgb2lin((214, 178, 60)), .30 * smooth(.985, 1.0, y + .01 * N(20)))
        b = mix(c, srgb2lin((232, 206, 92)), .45 * np.ones((res, res))); b = mix(b, srgb2lin((166, 180, 86)), np.clip(.75 * v1 * smooth(1.0, .2, y) + .12 * v2, 0, 1)); tr = c * srgb2lin((255, 243, 190)) * (1 - .45 * np.clip(v1 + .35 * v2, 0, 1))[..., None]; ro = .58 + .05 * N(30)
        if bud:                                                                                        # still green-yellow outside
            w = smooth(1.35, .55, y + .12 * N(5)); b = mix(b, srgb2lin((146, 174, 78)), .95 * w); b = mix(b, srgb2lin((186, 200, 116)), .5 * v1); c = mix(c, srgb2lin((160, 182, 80)), .8 * w); tr = tr * .7
    px = .020 / res; nrm = lambda q: normal_map(q[::-1], px)[::-1]; return dict(top=lin2srgb8(c), bottom=lin2srgb8(b), trans=lin2srgb8(tr), normal=nrm(h), rough=(255 * np.clip(ro * np.ones((res, res)), 0, 1)).astype(np.uint8))


def tipleaf_texture(seed=0, res=1024):
    """Young blade for small_leaf(): five main veins with branches, puckered pale green between them, dense down."""
    rng = np.random.default_rng(seed); g = (np.arange(res) + .5) / res; X, Y = np.meshgrid((g - .5) * 1.72, (g - .30) * 1.72); N = lambda c, o=3: anoise((res, res), c, c, rng, o, wrap=False); px = 1.72 / res; to = lambda p: np.round(np.stack([p[..., 0] / 1.72 + .5, p[..., 1] / 1.72 + .30], -1) * res * 16).astype(np.int32); v1 = np.zeros((res, res), np.uint8); v2 = v1.copy()
    for a, l in [(s * a, l) for a, l in zip(VEIN, VLEN) for s in ((1, -1) if a else (1,))]:
        t = np.linspace(0, 1, 40)[:, None]; d = np.array([np.sin(a), np.cos(a)]); q = d * t * l * .97 + np.array([d[1], -d[0]]) * np.sin(np.pi * t) * .02 * np.sign(a)
        for i in range(39):
            cv2.polylines(v1, [to(q[i:i + 2])], False, 255, max(1, int(res / 1024 * 9 * (1 - .75 * t[i, 0]))), cv2.LINE_AA, 4)
        for k in np.arange(.14, .95, .12):
            for sg in (1, -1):
                b = a + sg * rng.uniform(.70, .95); p = d * k * l; m = l * (1 - k) * .62 + .06; u = np.linspace(0, 1, 12)[:, None]; e = np.array([np.sin(b), np.cos(b)]); w = p + e * u * m + d * u ** 2 * m * .35; cv2.polylines(v2, [to(w)], False, 255, max(1, int(res / 1024 * 3)), cv2.LINE_AA, 4)
    b = lambda im, s: cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), s * res / 1024); v1s, v2s = b(v1, 1.5), b(v2, 1.2); P = rng.uniform(-.9, .9, (2600, 2)) + [0, .35]; d, _ = cKDTree(P).query(np.stack([X + .006 * N(30), Y + .006 * N(30)], -1), k=2, workers=4); e = (d[..., 1] - d[..., 0]).astype(np.float32); v3 = np.exp(-(e / .0035) ** 2); cell = np.sqrt(np.clip(e / .03, 0, 1))
    c = ramp(.5 + .45 * N(4, 3) + .18 * N(22, 2), [(0, (84, 122, 44)), (.5, (104, 142, 54)), (1, (130, 164, 70))]); c = mix(c, srgb2lin((172, 192, 112)), np.clip(.80 * v1s + .50 * v2s + .14 * v3, 0, 1)); c = c * (1 + .08 * (cell - .6) + .05 * N(110, 2))[..., None]; R = np.hypot(X, Y); down = smooth(.45, 1.0, N(170, 1)); c = mix(c, srgb2lin((206, 214, 176)), .16 * down); bt = mix(c, srgb2lin((156, 180, 118)), .5 * np.ones((res, res))); bt = mix(bt, srgb2lin((204, 214, 156)), np.clip(.7 * b(v1, 2.5) + .5 * v2s, 0, 1)); tr = c * srgb2lin((226, 240, 130)) * (1 - .5 * np.clip(v1s + .6 * v2s + .25 * v3, 0, 1))[..., None]; h = .02 * (1.2e-2 * cell - 2.0e-2 * v2s - 2.6e-2 * v1s + 4e-3 * N(120, 2)); L = .03; nrm = normal_map(h, px * L)
    f = slice(None, None, -1); return dict(top=lin2srgb8(c[f]), bottom=lin2srgb8(bt[f]), normal=nrm[f], rough=(255 * np.clip(.56 + .05 * N(24), 0, 1)).astype(np.uint8)[f], trans=lin2srgb8(tr[f]))


def small_textures(res=512):
    """String, clip, cut face."""
    rng = np.random.default_rng(77); one = np.ones((res, res), np.float32); U, V = np.meshgrid((np.arange(res) + .5) / res, (np.arange(res) + .5) / res); N = lambda cv_, cu, o=2: anoise((res, res), cv_, cu, rng, o); out = {}; n8 = lambda h, p: normal_map(h[::-1], p)[::-1]
    f = N(3, 46, 2) + .4 * N(12, 70, 1); c = ramp(.5 + .4 * f, [(0, (178, 180, 172)), (.5, (214, 215, 208)), (1, (236, 236, 230))]); c = mix(c, srgb2lin((150, 142, 112)), .45 * smooth(.35, 1.4, N(4, 3, 4))); c = mix(c, srgb2lin((116, 128, 84)), .30 * smooth(.6, 1.5, N(3, 2, 3))); out["cuc_string"] = dict(albedo=lin2srgb8(c), normal=n8(2.2e-5 * f, .006 / res), rough=(255 * np.clip(.46 + .08 * f, 0, 1)).astype(np.uint8))
    for k, a, b in (("cuc_clip", (214, 215, 209), (228, 229, 224)), ("cuc_clip_green", (150, 186, 122), (170, 204, 142))):
        c = mix(srgb2lin(a) * one[..., None], srgb2lin(b), smooth(-.8, .8, N(3, 3, 3))); sc = np.zeros((res, res), np.uint8)
        for _ in range(26):
            p = rng.uniform(0, res, 2); a_ = rng.uniform(0, 3.14); l = rng.uniform(10, 90); cv2.line(sc, tuple(int(v) for v in p), (int(p[0] + l * np.cos(a_)), int(p[1] + l * np.sin(a_))), int(rng.integers(60, 200)), 1, cv2.LINE_AA)
        dirt = smooth(.25, 1.4, N(4, 4, 4) + .5 * N(40, 40, 2)); c = mix(c, srgb2lin((148, 138, 108)), .42 * dirt); c = mix(c, srgb2lin((120, 116, 96)), .35 * sc / 255.); out[k] = dict(albedo=lin2srgb8(c), normal=n8(4e-6 * N(60, 60, 2) - 6e-6 * sc / 255., .02 / res), rough=(255 * np.clip(.36 + .06 * N(6, 6) + .3 * dirt + .15 * sc / 255., 0, 1)).astype(np.uint8))
    rs = rng; rng = np.random.default_rng(78)                                                            # red clips: fresh, darker, faded by the sun, dirty (with algae and dust in the corners)
    for k, a, b, dirty, ro in (("cuc_clip_r0", (170, 34, 34), (184, 44, 40), .30, .50), ("cuc_clip_r1", (124, 20, 27), (142, 28, 32), .40, .52), ("cuc_clip_r2", (178, 84, 72), (196, 112, 98), .45, .60), ("cuc_clip_r3", (112, 34, 32), (136, 48, 42), 1.0, .60)):
        c = mix(srgb2lin(a) * one[..., None], srgb2lin(b), smooth(-.8, .8, N(3, 3, 3) + .4 * N(26, 26, 2))); sc = np.zeros((res, res), np.uint8)
        for _ in range(40):
            p = rng.uniform(0, res, 2); a_ = rng.normal(0, .5); l = rng.uniform(8, 80); cv2.line(sc, tuple(int(v) for v in p), (int(p[0] + l * np.cos(a_)), int(p[1] + l * np.sin(a_))), int(rng.integers(50, 220)), 1, cv2.LINE_AA)
        dirt = smooth(.85 - .55 * dirty, 1.5 - .45 * dirty, N(5, 5, 4) + .6 * N(38, 38, 2)); c = mix(c, srgb2lin((222, 150, 138)), .40 * sc / 255.); c = mix(c, mix(srgb2lin((156, 142, 112)) * one[..., None], srgb2lin((86, 84, 58)), smooth(-.4, .8, N(6, 6, 3))), .78 * dirt); out[k] = dict(albedo=lin2srgb8(c), normal=n8(5e-6 * N(60, 60, 2) - 7e-6 * sc / 255. + 1.0e-5 * dirt * N(90, 90, 1), .02 / res), rough=(255 * np.clip(ro + .05 * N(7, 7) + .28 * dirt + .10 * sc / 255., 0, 1)).astype(np.uint8))
    rng = rs; d, _ = cKDTree(rng.random((260, 2)), ).query(np.stack([U, V], -1), k=2); e = (d[..., 1] - d[..., 0]).astype(np.float32); c = ramp(.5 + .5 * N(5, 5, 4), [(0, (134, 106, 68)), (.5, (176, 152, 108)), (1, (206, 190, 150))]); c = mix(c, srgb2lin((96, 74, 48)), .5 * np.exp(-(e / .012) ** 2)); out["cuc_scar_face"] = dict(albedo=lin2srgb8(c), normal=n8(4e-5 * N(30, 30, 3), .012 / res), rough=np.full((res, res), 225, np.uint8)); return out


# ------------------------------------------------------------------------------------------------ bank
def save_tex(d, key, T):
    for k, v in T.items():
        f = f"{d}/{key}_{k}." + ("png" if k.startswith("normal") else "jpg"); cv2.imwrite(f, v[..., ::-1] if v.ndim == 3 else v, [cv2.IMWRITE_JPEG_QUALITY, 95] if f.endswith("jpg") else [cv2.IMWRITE_PNG_COMPRESSION, 3])


BANK = {("baekdadagi", "ovary"): 3, ("baekdadagi", "young"): 3, ("baekdadagi", "harvest"): 6, ("baekdadagi", "overripe"): 2, ("chwicheong", "ovary"): 2, ("chwicheong", "young"): 3, ("chwicheong", "harvest"): 5, ("chwicheong", "overripe"): 2}


def _job(a):
    cv2.setNumThreads(2); what, d, res = a[:3]
    if what == "fruit":
        kind, st, i, z = a[3:]; seed = 9000 + 1000 * (kind == "chwicheong") + 100 * STAGES.index(st) + i; q = np.random.default_rng([seed, 1]).random(2); L, D = (None, None) if z is None else (z[0] + q[0] * (z[1] - z[0]), z[2] + q[1] * (z[3] - z[2])); fr = CucumberFruit(seed, L, D, kind, st); fr.key = f"cuc_fruit_{kind[:4]}_{st}{i}"; save_tex(d, fr.key, fr.maps(res if st != "ovary" else min(res, 1024))); n = min(res, 1536); fr.h = cv2.resize(fr.h.astype(np.float32), (n // 2, n), interpolation=cv2.INTER_AREA); fr.v, fr.pr, fr.pz = (x.astype(np.float64) for x in (fr.v, fr.pr, fr.pz)); return (kind, st), fr
    if what == "stalk":
        T = stalk_texture(a[3], 0, res if a[3].startswith("stem") else min(res, 1024)); save_tex(d, "cuc_" + a[3], T)
    if what == "petal":
        save_tex(d, "cuc_petal" + a[3], petal_texture(0, min(res, 1024), a[3] in ("_dry", "_wilt"), a[3] == "_bud", a[3] == "_wilt"))
    if what == "tipleaf":
        save_tex(d, "cuc_tipleaf", tipleaf_texture(0, min(res, 1024)))
    if what == "small":
        for k, T in small_textures(512).items():
            save_tex(d, k, T)
    return None, None


def build_parts_bank(dir="out/cucumber/textures", res=2048, counts=None, workers=5, sizes=None):
    """Write all textures of the parts and return dict (kind, stage) -> [CucumberFruit with .key and relief]. Cached in parts_bank.pkl.
    sizes: optional {(kind, stage): (Lmin, Lmax, Dmin, Dmax)} in metres, for example SIZE_RESEARCH."""
    os.makedirs(dir, exist_ok=True); counts = counts or BANK; jobs = [("fruit", dir, res, k, s, i, (sizes or {}).get((k, s))) for (k, s), n in counts.items() for i in range(n)] + [("stalk", dir, res, k) for k in STALKS] + [("petal", dir, res, x) for x in ("", "_dry", "_bud", "_wilt")] + [("tipleaf", dir, res), ("small", dir, res)]; bank = {}
    with ProcessPoolExecutor(min(workers, 5)) as ex:
        for k, f in ex.map(_job, jobs):
            if k:
                bank.setdefault(k, []).append(f)
    pickle.dump(bank, open(f"{dir}/parts_bank.pkl", "wb")); return bank


def load_parts_bank(dir="out/cucumber/textures"):
    return pickle.load(open(f"{dir}/parts_bank.pkl", "rb"))


# ------------------------------------------------------------------------------------------------ materials
TEXTURED = {"cuc_" + k for k in STALKS} | {"cuc_string", "cuc_clip", "cuc_clip_green", "cuc_scar_face"} | {f"cuc_clip_r{i}" for i in range(4)}
ALIAS = {"cuc_stem": "cuc_stem_a2"}                                                  # plain key for users that do not care about the age
FLAT = dict(cuc_spine=((.70, .66, .47), .45), cuc_stigma=((.60, .50, .07), .5), cuc_anther=((.66, .47, .05), .65), hair=((.68, .71, .60), .5))   # linear colour, roughness


def tex_name(key):
    """Texture base name of a material key, or None for flat colours."""
    key = ALIAS.get(key, key); return key.split(":", 1)[1].split("@")[0] if ":" in key else key if key in TEXTURED or key.startswith("cuc_petal") else None


def look_cucumber(stage, root, key, texdir, fruit_sss=False):
    """Material for a mesh key of this module (created once under <root>/Looks). Unknown keys go to usd_plant.look."""
    from . import usd_materials as UM, usd_plant as UP
    key = ALIAS.get(key, key); path = f"{root}/Looks/" + key.replace(":", "_").replace(".", "_").replace("@", "_")
    if stage.GetPrimAtPath(path):
        return UM.UsdShade.Material(stage.GetPrimAtPath(path))
    t = lambda k, s: os.path.join(texdir, f"{k}_{s}." + ("png" if s.startswith("normal") else "jpg"))
    if key.startswith("tex:cuc_fruit"):
        k = key[4:].split("@")[0]; dark = "chwi" in k; small = "ovary" in k or "young" in k; n = t(k, "normalf" if "@f" in key else "normal"); kw = dict(skin_roughness=.75, coat_roughness=.48 if small else .36 if dark else .32, coat_weight=.75 if small else 1.0)
        if fruit_sss:
            return UM.fruit_material(stage, path, t(k, "albedo"), n, t(k, "rough"), sss=True, sss_radius_m=.0012, sss_radius_color=(.55, 1.0, .25), sss_weight=.6, **kw)
        m = UM.mdl_material(stage, path, "SfFruit.mdl", "SfFruit", colors=dict(albedo_tint=(.90, .92, .88), bleed_color=(.004, .010, .002) if dark else (.012, .020, .005)), floats=dict(ior=1.48, normal_strength=1.0, grazing=.30, diffuse_normal_factor=.85, **kw), textures=dict(albedo_tex=(t(k, "albedo"), "sRGB"), normal_tex=(n, "raw"), roughness_tex=(t(k, "rough"), "raw")))   # low grazing reflectivity: no dark rim against dark crops
        return UM.add_preview(stage, m, t(k, "albedo"), .4, normal=n)
    if key.startswith("cuc_petal"):
        dry = key.endswith(("dry", "wilt")); return UM.leaf_material(stage, path, t(key, "top"), t(key, "bottom"), t(key, "normal"), t(key, "rough"), t(key, "trans"), transmission_tint=(.24, .21, .17) if dry else (.40, .38, .38), roughness_top=.7 if dry else .60, roughness_bottom=.8 if dry else .66, specular_top=.15 if dry else .16, specular_bottom=.12)
    if key.startswith("leaf:cuc_"):
        k = key[5:]; return UM.leaf_material(stage, path, t(k, "top"), t(k, "bottom"), t(k, "normal"), t(k, "rough"), t(k, "trans"), transmission_tint=(.34, .37, .34), roughness_top=.50, roughness_bottom=.66, specular_top=.55)
    if key in ("cuc_petiole_old", "cuc_petiole_dead"):
        k = "stem_" + key; return UM.pbr(stage, path, t(k, "albedo"), t(k, "rough"), normal=t(k, "normal"), specular=.35)
    if key in TEXTURED:
        return UM.pbr(stage, path, t(key, "albedo"), t(key, "rough"), normal=t(key, "normal"), specular=.35 if "dry" in key or "scar" in key else .5)
    if key == "hair":                                                                                  # clear, stiff hairs: they glow in back light
        return UM.leaf_material(stage, path, (.54, .56, .48), (.54, .56, .48), transmission_tint=(.40, .42, .34), roughness_top=.42, roughness_bottom=.42, specular_top=.8, specular_bottom=.8)
    if key in FLAT:
        c, r = FLAT[key]; return UM.pbr(stage, path, c, r)
    return UP.look(stage, root, key, texdir, fruit_sss)


def label_cucumber(organ, key):
    """Class label of one mesh inside an organ."""
    if organ.cls in ("ripe_fruit", "unripe_fruit") and key in ("cuc_peduncle", "hair"):
        return "peduncle"
    if key.startswith("cuc_tendril") and organ.cls == "stem":
        return "tendril"
    return "petiole" if key == "cuc_petiole" and organ.cls in ("leaf", "stem") else organ.cls


def write_organs(path, organs, texdir, root="/plant", hair=True, sss=False):
    """Like usd_plant.write_plant, with the cucumber materials and labels: one Xform per organ at its attachment point + JSON of work points."""
    import json
    from pxr import Gf, Usd, UsdGeom
    from . import usd_plant as UP
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); stage = Usd.Stage.Open(path) if os.path.exists(path) else Usd.Stage.CreateNew(path); stage.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0); r = UsdGeom.Xform.Define(stage, root); stage.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(stage, root + "/Looks"); info = []; used = {}
    for o in organs:
        used[o.name] = used.get(o.name, 0) + 1; name = o.name if used[o.name] == 1 else f"{o.name}_{used[o.name]}"; x = UsdGeom.Xform.Define(stage, f"{root}/{name}"); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, o.base))); by = {}
        for m in o.meshes:
            if hair or m.mat != "hair":
                by.setdefault(m.mat, []).append(m)
        for key, ms in by.items():
            m = merge(ms, key); m.v = m.v - o.base; UP.add_mesh(stage, f"{root}/{name}/" + key.replace(":", "_").replace(".", "_").replace("@", "_"), m, look_cucumber(stage, root, key, texdir, sss), label_cucumber(o, key))
        x.GetPrim().SetCustomDataByKey("organ", o.cls); info.append(dict(name=name, cls=o.cls, prim=name, removable=bool(o.removable), base=list(map(float, o.base)), axis=list(map(float, o.axis)), path=None if o.path is None else np.round(o.path, 5).tolist(), **o.work))
    stage.GetRootLayer().Save(); json.dump(info, open(os.path.splitext(path)[0] + ".json", "w")); return info


if __name__ == "__main__":
    from sfgen import cucumber_parts as M                                                                # else the pickle would refer to __main__.CucumberFruit
    M.build_parts_bank(sys.argv[1] if len(sys.argv) > 1 else "out/cucumber/textures", int(sys.argv[2]) if len(sys.argv) > 2 else 2048)
