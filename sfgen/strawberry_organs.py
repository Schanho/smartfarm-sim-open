"""Strawberry organs assembled from leaflets, tubes and fruit bodies. All in metres, attachment point at the origin."""
from __future__ import annotations

import numpy as np

from .meshkit import Mesh, bezier, curve_noise, frame_from_z, hairs, merge, rot, tube, unit


def ribbed(rng, depth=0.05, ribs=5):
    ph = rng.uniform(0, 6.28); return lambda th, s: 1 + depth * np.cos(ribs * th + ph) + 0.025 * np.sin(s * 230 + ph) * np.cos(th - ph)


def tube_hairs(P, radius, rng, density=45000, length=0.0011, mat="hair"):
    """Hairs standing on a tube: density per m2 of surface."""
    P = np.asarray(P); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    r = np.broadcast_to(radius, len(P)); area = 2 * np.pi * r.mean() * s[-1]; n = int(area * density)
    from .meshkit import curve_frames
    T, N, B = curve_frames(P); u = rng.uniform(0, s[-1], n); th = rng.uniform(0, 2 * np.pi, n)
    at = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1)
    D = unit(np.cos(th)[:, None] * at(N) + np.sin(th)[:, None] * at(B)); rr = np.interp(u, s, r)
    return hairs(at(P) + D * rr[:, None] * 0.95, unit(D + 0.25 * at(T)), length, 1.6e-5, rng, mat)


def leaf(bank, seed, age="mature", petiole=0.12, tilt=None, lean=0.5, scale=1.0, lod=0, hair=True, dead_hang=False, path=None, roll=0.22):
    """Trifoliate leaf. bank: dict(terminal=[Leaflet...], lateral=[...]) with .key set. Petiole starts at the origin, +Z."""
    rng = np.random.default_rng(seed); out = []
    r0 = rng.uniform(0.00125, 0.0018) * (0.8 + 0.2 * scale); lean = lean * rng.uniform(0.8, 1.2)
    side = rng.normal(0, 0.10) * petiole
    tip = np.array([side, np.sin(lean) * petiole, np.cos(lean) * petiole])
    P = bezier([0, 0, 0], [0, 0.10 * petiole, 0.40 * petiole], tip - np.array([0, 0.36, 0.22]) * petiole * (0.8 if not dead_hang else 0.2), tip, 34 if lod == 0 else 14)
    if path is not None:
        P = np.asarray(path, float)
    P[1:-1] += np.stack([curve_noise(len(P), 2, rng), curve_noise(len(P), 2, rng), np.zeros(len(P))], 1)[1:-1] * 0.0012 * np.sin(np.linspace(0, np.pi, len(P)))[1:-1, None]
    rad = r0 * np.interp(np.linspace(0, 1, len(P)), [0, 0.04, 0.12, 1], [1.9, 1.5, 1.12, 0.92])
    pm = {"mature": "petiole", "young": "petiole", "old": "petiole_old", "dead": "petiole_dead"}[age]
    out.append(tube(P, rad, 14 if lod == 0 else 7, pm, ribbed(rng, 0.055, 3)))
    if hair and lod == 0 and age != "dead":
        out.append(tube_hairs(P, rad, np.random.default_rng([seed, 7]), 42000))
    d = unit(P[-1] - P[-4]); horiz = unit(np.array([d[0], d[1] + 1e-6, 0]))
    tilt = rng.uniform(-0.15, 0.45) if tilt is None else tilt                       # blade plane pitch below the horizontal
    fwd = unit(horiz * np.cos(tilt) + np.array([0, 0, -np.sin(tilt)])); up = unit(np.cross(np.cross(fwd, [0, 0, 1.0]), fwd))
    if up[2] < 0:
        up = -up
    right = np.cross(fwd, up)
    F = np.stack([right, fwd, up], 1) @ rot([0, 1, 0], rng.normal(0, roll))
    aged = age in ("old", "dead")
    for kind, yaw, pl in (("terminal", rng.normal(0, 0.06), rng.uniform(0.003, 0.008)), ("right", -rng.uniform(1.15, 1.5), rng.uniform(0.001, 0.003)), ("left", rng.uniform(1.15, 1.5), rng.uniform(0.001, 0.003))):
        lf = bank["terminal" if kind == "terminal" else kind][rng.integers(len(bank["terminal" if kind == "terminal" else kind]))]
        k = scale * rng.uniform(0.94, 1.06) * (1.0 if kind == "terminal" else rng.uniform(0.86, 0.97))
        sh = dict(seed=int(rng.integers(1 << 30)), fold=rng.uniform(0.10, 0.42), cup=rng.uniform(1.0, 6.0), bend0=rng.uniform(-0.1, 0.5), bend1=rng.uniform(0.3, 1.3),
                  bendn=0.22, twist=rng.normal(0, 0.28), wave=rng.uniform(0.02, 0.055), wave_n=int(rng.integers(3, 6)), pleat=rng.uniform(0.7, 1.25))
        if age == "mature" and rng.random() < 0.20:                                       # partly folded along the midrib
            sh["fold"] = rng.uniform(0.5, 1.05)
        if age == "young":
            sh.update(fold=rng.uniform(0.5, 1.0), bend1=rng.uniform(-0.2, 0.4), pleat=1.9)
        if age == "old":
            sh.update(roll=rng.uniform(0.0, 0.5), bend1=rng.uniform(0.8, 1.9), wave=rng.uniform(0.04, 0.09), fold=rng.uniform(0.0, 0.3), crumple=0.0012)
        if age == "dead":
            sh.update(roll=rng.uniform(1.6, 3.0), bend0=rng.uniform(0.2, 1.0), bend1=rng.uniform(0.8, 2.4), bendn=0.9, twist=rng.normal(0, 0.9), wave=0.12, fold=0.1, crumple=rng.uniform(0.0035, 0.006), pleat=2.4)
        m = lf.mesh(sh, lod); m.mat = "leaf:" + lf.key
        droop = rng.uniform(0.0, 0.35) + (0.5 if age == "old" else 1.0 if age == "dead" else 0)
        R = F @ rot([0, 0, 1], yaw) @ rot([1, 0, 0], -droop) @ rot([0, 1, 0], rng.normal(0, 0.12))
        a = P[-1]; b = a + F @ rot([0, 0, 1], yaw) @ np.array([0, pl, 0]) * 1.0
        out.append(tube(bezier(a - d * 0.001, a + (b - a) * 0.3, a + (b - a) * 0.7, b + R @ np.array([0, 0.002, 0]), 6), r0 * 0.62, 8, pm, None))
        out.append(m.transform(R=R, s=k, t=b))
    return out
