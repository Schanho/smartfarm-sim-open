"""Small mesh toolkit: numpy meshes, tubes along curves, noise, npz/USD-free helpers. Metres, Z up."""
from __future__ import annotations

import numpy as np


class Mesh:
    """Indexed triangle/quad mesh with per-vertex uv. `mat` is a material key."""

    def __init__(self, v, f, uv=None, mat="default"):
        self.v = np.asarray(v, np.float64).reshape(-1, 3)
        self.f = np.asarray(f, np.int64)                     # (n, 3) or (n, 4)
        self.uv = np.zeros((len(self.v), 2)) if uv is None else np.asarray(uv, np.float64).reshape(-1, 2)
        self.mat = mat

    def copy(self):
        return Mesh(self.v.copy(), self.f.copy(), self.uv.copy(), self.mat)

    def transform(self, R=None, t=None, s=None):
        if s is not None:
            self.v = self.v * s
        if R is not None:
            self.v = self.v @ np.asarray(R).T
        if t is not None:
            self.v = self.v + np.asarray(t)
        return self

    def flip(self):
        self.f = self.f[:, ::-1]
        return self

    def tris(self):
        if self.f.shape[1] == 3:
            return self.f
        return np.concatenate([self.f[:, [0, 1, 2]], self.f[:, [0, 2, 3]]])

    def normals(self):
        t = self.tris()
        n = np.cross(self.v[t[:, 1]] - self.v[t[:, 0]], self.v[t[:, 2]] - self.v[t[:, 0]])
        out = np.zeros_like(self.v)
        for k in range(3):
            np.add.at(out, t[:, k], n)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def merge(meshes, mat=None):
    """Join meshes that share a material into one triangle mesh."""
    vs, fs, us, n = [], [], [], 0
    for m in meshes:
        vs.append(m.v); fs.append(m.tris() + n); us.append(m.uv); n += len(m.v)
    return Mesh(np.concatenate(vs), np.concatenate(fs), np.concatenate(us), mat or meshes[0].mat)


def grid_faces(nu, nv, wrap_v=False, offset=0):
    """Quads of a (nu, nv) vertex grid stored row-major (u rows, v columns)."""
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv if wrap_v else nv - 1), indexing="ij")
    j2 = (j + 1) % nv
    a = i * nv + j; b = i * nv + j2; c = (i + 1) * nv + j2; d = (i + 1) * nv + j
    return np.stack([a, b, c, d], -1).reshape(-1, 4) + offset


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def rot(axis, ang):
    """Rotation matrix (Rodrigues)."""
    a = unit(np.asarray(axis, float)); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def frame_from_z(z, x_hint=(1, 0, 0)):
    z = unit(np.asarray(z, float)); x = np.asarray(x_hint, float); x = x - z * x.dot(z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 1.0, 0]) - z * z[1]
    x = unit(x)
    return np.stack([x, np.cross(z, x), z], 1)


def curve_frames(P, up=None):
    """Rotation-minimising frames along polyline P (n, 3): returns T, N, B."""
    P = np.asarray(P, float); T = unit(np.gradient(P, axis=0))
    n0 = np.asarray(up if up is not None else (0, 0, 1.0), float); n0 = n0 - T[0] * n0.dot(T[0])
    if np.linalg.norm(n0) < 1e-5:
        n0 = np.array([1.0, 0, 0]) - T[0] * T[0][0]
    N = np.zeros_like(P); N[0] = unit(n0)
    for i in range(1, len(P)):
        n = N[i - 1] - T[i] * N[i - 1].dot(T[i]); N[i] = unit(n)
    return T, N, np.cross(T, N)


def tube(P, radius, sides=12, mat="stem", profile=None, cap=True, uv_scale=(1.0, 40.0), up=None):
    """Tube along P. radius: scalar or (n,) ; profile(theta, s) -> radius multiplier. uv: u around, v metres * scale."""
    P = np.asarray(P, float); n = len(P); r = np.broadcast_to(np.asarray(radius, float), (n,))
    T, N, B = curve_frames(P, up)
    th = np.linspace(0, 2 * np.pi, sides + 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = np.ones((n, sides + 1)) if profile is None else profile(th[None, :], s[:, None])
    k = np.broadcast_to(k, (n, sides + 1))
    V = P[:, None] + (r[:, None] * k)[..., None] * (np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B[:, None])
    uv = np.stack(np.broadcast_arrays(th[None, :] / (2 * np.pi) * uv_scale[0], s[:, None] * uv_scale[1]), -1)
    f = grid_faces(n, sides + 1)
    m = Mesh(V.reshape(-1, 3), f, uv.reshape(-1, 2), mat)
    if cap:
        v, F, u = [m.v], [m.tris()], [m.uv]; base = len(m.v)
        for row, sgn, tip in ((0, -1, -0.35), (n - 1, 1, 0.35)):
            c = P[row] + T[row] * r[row] * tip
            v.append(c[None]); u.append(np.array([[0.5, s[row] * uv_scale[1]]]))
            idx = row * (sides + 1) + np.arange(sides)
            tri = np.stack([idx, idx + 1, np.full(sides, base)], 1)
            F.append(tri if sgn > 0 else tri[:, ::-1]); base += 1
        m = Mesh(np.concatenate(v), np.concatenate(F), np.concatenate(u), mat)
    return m


def bezier(p0, p1, p2, p3, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def hairs(P, N, length, radius, rng, mat="hair", bend=0.4, sides=3, seg=3):
    """Fine 3-sided tapered hairs at points P with directions N."""
    n = len(P); L = np.asarray(length) * rng.uniform(0.6, 1.25, n); N = unit(N + rng.normal(0, 0.25, N.shape))
    side = unit(np.cross(N, rng.normal(size=N.shape))); up2 = np.cross(N, side); drift = rng.normal(0, bend, (n, 1)) * side
    t = np.linspace(0, 1, seg + 1)[None, :, None]
    C = P[:, None] + L[:, None, None] * (N[:, None] * t + drift[:, None] * t ** 2)
    th = np.arange(sides) * 2 * np.pi / sides
    r = radius * (1 - 0.92 * t)
    V = C[:, :, None] + r[..., None] * (np.cos(th)[None, None, :, None] * side[:, None, None] + np.sin(th)[None, None, :, None] * up2[:, None, None])
    f1 = grid_faces(seg + 1, sides, wrap_v=True)
    F = (f1[None] + (np.arange(n) * (seg + 1) * sides)[:, None, None]).reshape(-1, 4)
    return Mesh(V.reshape(-1, 3), F, None, mat)


# ---- noise --------------------------------------------------------------------------------------
def value_noise(shape, cells, rng, octaves=1, gain=0.5, wrap=False):
    """Smooth 2D noise image in about [-1, 1]; `cells` = number of cells across the image."""
    import cv2
    out = np.zeros(shape, np.float32); a = 1.0; tot = 0.0
    for o in range(octaves):
        c = max(2, int(round(cells * 2 ** o))); g = rng.uniform(-1, 1, (c + 3, c + 3)).astype(np.float32)
        if wrap:
            g[-3:, :] = g[:3, :]; g[:, -3:] = g[:, :3]
        big = cv2.resize(g, (int(shape[1] * (c + 3) / c), int(shape[0] * (c + 3) / c)), interpolation=cv2.INTER_CUBIC)
        oy, ox = int(shape[0] * 1.5 / c), int(shape[1] * 1.5 / c)
        out += a * big[oy:oy + shape[0], ox:ox + shape[1]]; tot += a; a *= gain
    return out / tot * 1.6


def curve_noise(n, cells, rng, octaves=2):
    x = np.linspace(0, 1, n); out = np.zeros(n); a = 1.0
    for o in range(octaves):
        c = max(2, int(cells * 2 ** o)); k = rng.normal(size=c + 4)
        from scipy.interpolate import CubicSpline
        out += a * CubicSpline(np.arange(-1.5, c + 2.5) / c, k)(x); a *= 0.5
    return out


def save_npz(path, meshes):
    np.savez_compressed(path, n=len(meshes), **{f"v{i}": m.v.astype(np.float32) for i, m in enumerate(meshes)},
                        **{f"f{i}": m.tris().astype(np.int32) for i, m in enumerate(meshes)},
                        **{f"uv{i}": m.uv.astype(np.float32) for i, m in enumerate(meshes)},
                        **{f"mat{i}": m.mat for i, m in enumerate(meshes)})
