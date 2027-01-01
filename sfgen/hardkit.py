"""Hard-surface helpers: profile extrusions with sharp edges, pipes, boxes, cables. uv in metres (u around, v along)."""
from __future__ import annotations

import numpy as np

from .meshkit import Mesh, bezier, curve_frames, curve_noise, frame_from_z, grid_faces, merge, rot, tube, unit


def extrude(profile, p0, p1, up=(0, 0, 1), closed=True, split=35.0, caps=True, mat="x", wobble=0.0, segs=1, rng=None):
    """Extrude a 2D profile (a, b) from p0 to p1. a = side axis, b = `up` axis. Edges sharper than `split` degrees stay hard."""
    Q = np.asarray(profile, float); n = len(Q); p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L
    u = np.asarray(up, float); u = unit(u - d * u.dot(d)); s = np.cross(d, u); idx = np.arange(n + (1 if closed else 0)) % n; pts, us, faces, per = [], [], [], 0.0
    seg_dir = unit(Q[(np.arange(n) + 1) % n] - Q); t = np.linspace(0, 1, segs + 1); off = 0; cols = []
    for i in range(len(idx) - 1):                                                         # every edge owns its two columns, smooth edges share
        a, b = idx[i], idx[i + 1]; prev = (a - 1) % n; soft = (closed or i > 0) and np.degrees(np.arccos(np.clip(seg_dir[prev] @ seg_dir[a], -1, 1))) < split
        if not cols or not soft or i == 0:
            cols.append((a, per)); start = len(cols) - 1
        else:
            start = len(cols) - 1
        per += np.linalg.norm(Q[b] - Q[a]); cols.append((b, per)); faces.append((start, len(cols) - 1))
    C = np.array([Q[a] for a, _ in cols]); U = np.array([w for _, w in cols]); k = len(cols); w = np.zeros((segs + 1, 2)) if not wobble or rng is None else np.stack([curve_noise(segs + 1, 3, rng), curve_noise(segs + 1, 3, rng)], 1) * wobble
    V = (p0 + d * (t[:, None] * L))[:, None] + (C[None, :, 0] + w[:, None, 0])[..., None] * s + (C[None, :, 1] + w[:, None, 1])[..., None] * u
    uv = np.stack(np.broadcast_arrays(U[None], (t * L)[:, None]), -1); F = np.array([[r * k + a, r * k + b, (r + 1) * k + b, (r + 1) * k + a] for r in range(segs) for a, b in faces])
    ms = [Mesh(V.reshape(-1, 3), F, uv.reshape(-1, 2), mat)]
    if caps and closed:
        for row, fl in ((0, False), (segs, True)):
            q = np.array([p0 + d * t[row] * L + a * s + b * u for a, b in Q]); c = q.mean(0); f = np.array([[i, (i + 1) % n, n] for i in range(n)]); m = Mesh(np.vstack([q, c]), f if fl else f[:, ::-1], np.vstack([Q, Q.mean(0)]), mat); ms.append(m)
    m = merge(ms, mat); ar = 0.5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1])
    return m if ar < 0 or not closed else m.flip()


def rrect(w, h, r=0.004, n=3):
    c = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            c.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return c


def beam(p0, p1, w, h, r=0.004, up=(0, 0, 1), mat="galv"):
    return extrude(rrect(w, h, r), p0, p1, up, mat=mat)


def pipe(p0, p1, r, sides=16, mat="galv", segs=1, sag=0.0):
    t = np.linspace(0, 1, segs + 1)[:, None]; P = np.asarray(p0, float) * (1 - t) + np.asarray(p1, float) * t; P[:, 2] -= sag * 4 * t[:, 0] * (1 - t[:, 0])
    if segs == 1:
        P = np.stack([P[0], P[0] * .5 + P[1] * .5, P[1]])
    return tube(P, r, sides, mat, uv_scale=(2 * np.pi * r, 1.0))


def box(lo, hi, r=0.003, mat="x"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); c = (lo + hi) / 2; s = hi - lo
    return extrude(rrect(s[0], s[1], min(r, .45 * min(s[:2]))), [c[0], c[1], lo[2]], [c[0], c[1], hi[2]], (0, 1, 0), mat=mat)


def sheet(o, du, dv, nu=1, nv=1, mat="x", height=None, uv0=(0, 0)):
    """Rectangle o + a*du + b*dv, uv in metres. height(x, y) adds z."""
    o, du, dv = (np.asarray(a, float) for a in (o, du, dv)); a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij"); V = o + a[..., None] * du + b[..., None] * dv
    if height is not None:
        V[..., 2] += height(V[..., 0], V[..., 1])
    uv = np.stack([uv0[0] + a * np.linalg.norm(du), uv0[1] + b * np.linalg.norm(dv)], -1); return Mesh(V.reshape(-1, 3), grid_faces(nu + 1, nv + 1)[:, ::-1] if np.cross(du, dv)[2] >= 0 else grid_faces(nu + 1, nv + 1), uv.reshape(-1, 2), mat)


def twine(p0, p1, r=0.0011, mat="twine", sag=0.0, n=60, pitch=0.012, rng=None):
    """Two-strand twisted string."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L = np.linalg.norm(p1 - p0); k = max(8, int(L / pitch * 6)); t = np.linspace(0, 1, k)[:, None]; C = p0 * (1 - t) + p1 * t; C[:, 2] -= sag * 4 * t[:, 0] * (1 - t[:, 0])
    if rng is not None:
        C[1:-1, 1:] += np.stack([curve_noise(k, 5, rng), curve_noise(k, 5, rng)], 1)[1:-1] * .0012
    F = frame_from_z(p1 - p0); out = []
    for s in (0, np.pi):
        a = 2 * np.pi * t[:, 0] * L / pitch + s; out.append(tube(C + (np.cos(a)[:, None] * F[:, 0] + np.sin(a)[:, None] * F[:, 1]) * r * .55, r * .62, 6, mat, cap=False))
    return merge(out, mat)
