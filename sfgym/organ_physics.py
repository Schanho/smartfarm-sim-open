"""Plant USD + JSON -> articulated plant USD. Plain usd-core and numpy, no Isaac needed.

Every active organ becomes one articulation:

  base (fixed to the world) - dx - dy - dz (3 prismatic) - ball joint (3 DOF) - s0 - s1 ... (2 DOF bending joints) - blades / fruit
                              \\______ detach group ______/

The drives of the detach group are the attachment: drive deflection times stiffness is the force and moment that the plant feels.
organ_view.py switches them to zero when the organ comes off, the organ is then a free body (six free DOFs, no force on the plant).
A fruit truss carries one more detach group per fruit, at the calyx. Link frames: X along the stalk, away from the plant.

  build_plant(json, usd, out_dir, active, crop) -> PlantAsset     (cached by content hash)
  python -m sfgym.organ_physics out/strawberry/plants/plant_05_lod1.json [old_leaf_50 truss_0 ...]          organs to simulate, default: all but the fruits (they belong to their truss)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import eigvalsh
from scipy.spatial import cKDTree

from .organ_params import CROPS, TISSUE, TISSUES, OrganParams, Tissue

VERSION = 25                                       # raise when the output changes, cached files are then rebuilt
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")
G = 9.81
FRUIT = ("ripe_fruit", "turning_fruit", "unripe_fruit")
STALK_WORDS = ("petiole", "peduncle", "runner", "stem", "hair", "shoot", "tendril")


# ---- small geometry helpers --------------------------------------------------------------------------
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame_x(x, y_hint):
    """Right-handed frame with the given X axis, Y as close as possible to y_hint."""
    x = unit(np.asarray(x, float)); y = np.asarray(y_hint, float); y = y - x * y.dot(x)
    if np.linalg.norm(y) < 1e-6:
        y = np.eye(3)[np.argmin(np.abs(x))]; y = y - x * y.dot(x)
    y = unit(y); return np.stack([x, y, np.cross(x, y)], 1)


def quat(R):
    """(w, x, y, z) of a rotation matrix."""
    q = Gf.Matrix3d(*[float(v) for v in np.asarray(R).T.reshape(-1)]).ExtractRotation().GetQuat(); v = np.array([q.GetReal(), *q.GetImaginary()]); return v / np.linalg.norm(v) * (1 if v[0] >= 0 else -1)


class Curve:
    """Polyline with arc length."""

    def __init__(self, P):
        P = np.asarray(P, float); keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]; self.P = P[keep]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]; self.L = float(self.s[-1])

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.P[:, k]) for k in range(3)], -1)

    def tangent(self, s, h=0.004):
        return unit(self.at(np.minimum(np.asarray(s) + h, self.L)) - self.at(np.maximum(np.asarray(s) - h, 0)))

    def project(self, V):
        """Arc length of the closest point and the distance to it."""
        a, d = self.P[:-1], np.diff(self.P, axis=0); l2 = (d * d).sum(1); best = np.full(len(V), np.inf); s = np.zeros(len(V))
        for i in range(len(a)):
            t = np.clip((V - a[i]) @ d[i] / l2[i], 0, 1); r = np.linalg.norm(V - a[i] - t[:, None] * d[i], axis=1); m = r < best; best[m] = r[m]; s[m] = self.s[i] + t[m] * np.sqrt(l2[i])
        return s, best


@dataclass
class Geo:
    """Triangle mesh in the plant frame with its look."""

    key: str; label: str; v: np.ndarray; f: np.ndarray; uv: np.ndarray; n: np.ndarray

    def take(self, faces):
        idx, inv = np.unique(self.f[faces].reshape(-1), return_inverse=True); return Geo(self.key, self.label, self.v[idx], inv.reshape(-1, 3), self.uv[idx], self.n[idx])

    def components(self):
        f = self.f; g = coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(len(self.v),) * 2); k, l = connected_components(g, directed=False); fl = l[f[:, 0]]
        return [self.take(np.where(fl == i)[0]) for i in range(k) if (fl == i).any()]

    def area_points(self):
        """Triangle centres and areas (mass distribution of a thin body)."""
        a, b, c = (self.v[self.f[:, k]] for k in range(3)); return (a + b + c) / 3, .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def merge(gs):
    n = np.cumsum([0] + [len(g.v) for g in gs]); return Geo(gs[0].key, gs[0].label, np.concatenate([g.v for g in gs]), np.concatenate([g.f + o for g, o in zip(gs, n)]), np.concatenate([g.uv for g in gs]), np.concatenate([g.n for g in gs]))


def clip(g: Geo, s, lo, hi):
    """Part of the mesh with lo <= s <= hi (s per vertex, linear on the triangles)."""
    X = np.concatenate([g.v, g.uv, g.n, s[:, None]], 1); F = g.f
    for sg, lim in ((1.0, lo), (-1.0, hi)):
        if not np.isfinite(lim):
            continue
        d = sg * (X[:, -1] - lim); ins = d[F] >= 0; k = ins.sum(1); out = [F[k == 3]]
        for cnt in (1, 2):
            T, I = F[k == cnt], ins[k == cnt]
            if not len(T):
                continue
            p = np.argmax(I if cnt == 1 else ~I, 1); r = np.arange(len(T)); a, b, c = T[r, p], T[r, (p + 1) % 3], T[r, (p + 2) % 3]
            cut = lambda i, j: X[i] + (X[j] - X[i]) * (d[i] / (d[i] - d[j]))[:, None]
            n0 = len(X); X = np.concatenate([X, cut(a, b), cut(a, c)]); d = np.r_[d, np.zeros(2 * len(T))]; ab, ac = n0 + r, n0 + len(T) + r
            out += [np.stack([a, ab, ac], 1)] if cnt == 1 else [np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)]
        F = np.concatenate(out)
    if not len(F):
        return None
    return Geo(g.key, g.label, X[:, :3], F, X[:, 3:5], unit(X[:, 5:8])).take(np.arange(len(F)))


def ball(g: Geo, c, R, r, uv0, dv, nu=10, nv=7):
    """Sphere that closes the wedge at a joint; same look as the stalk mesh g."""
    th = np.linspace(0, 2 * np.pi, nu + 1); ph = np.linspace(0, np.pi, nv); T, P = np.meshgrid(th, ph); n = np.stack([-np.cos(P), np.sin(P) * np.cos(T), np.sin(P) * np.sin(T)], -1).reshape(-1, 3) @ R.T
    uv = np.stack([T / (2 * np.pi), uv0 - np.cos(P) * r * dv], -1).reshape(-1, 2); k = nu + 1; i, j = np.meshgrid(np.arange(nv - 1), np.arange(nu), indexing="ij"); a = (i * k + j).reshape(-1)
    return Geo(g.key, g.label, c + r * n, np.concatenate([np.stack([a, a + 1, a + k + 1], 1), np.stack([a, a + k + 1, a + k], 1)])[:, ::-1], uv, n)


# ---- articulation description ------------------------------------------------------------------------
@dataclass
class Body:
    name: str; parent: int; joint: str; p: np.ndarray; R: np.ndarray      # joint: fixed | px | py | pz | ball | bend ; frame origin = joint
    role: str = "stalk"                                                   # base | dummy | stalk | blade | pedicel | fruit | flower
    k: float = 0.0; beta: float = 0.03; organ: str = ""; cls: str = ""
    mass: float = 0.0; com: np.ndarray = field(default_factory=lambda: np.zeros(3)); I: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))   # com, I in the plant frame
    vis: list = field(default_factory=list); col: list = field(default_factory=list); s: tuple = (0.0, 0.0); r: float = 0.0; len: float = 0.0   # len: straight stalk piece along local X
    c_root: float = 0.0                                                   # rad/(N m), part of 1/k that belongs to the attachment, not to the stalk
    shell: np.ndarray | None = None; surf: list | None = None             # leaflet: stand-in for visibility tests (link frame); old leaf: [points, normals] of its surface


@dataclass
class Unit:
    """Something that can come off: one detach group."""

    name: str; cls: str; first: int; child: int; diameter: float; removable: bool; s: float = 0.0; tip: list = field(default_factory=list); work: dict = field(default_factory=dict)


@dataclass
class Art:
    name: str; cls: str; bodies: list = field(default_factory=list); units: list = field(default_factory=list); self_collide: bool = False; area: float = 0.0

    def add(self, b):
        self.bodies.append(b); return len(self.bodies) - 1


SHELL_NX, SHELL_NY, N_SURF = 5, 3, 64                                             # thin stand-in of a leaflet for visibility tests; surface points of an old leaf
SHELL_F = np.array([[i * 3 + j, (i + 1) * 3 + j, (i + 1) * 3 + j + 1] for i in range(SHELL_NX) for j in range(2)] + [[i * 3 + j, (i + 1) * 3 + j + 1, i * 3 + j + 1] for i in range(SHELL_NX) for j in range(2)])


def shell(q):
    """Leaflet vertices in a frame with x along the midrib, z = normal -> (NX+1) x 3 points: left edge, middle, right edge at NX+1 stations. Outline and curl of
    the leaflet with 20 triangles (SHELL_F)."""
    lo, hi = np.percentile(q[:, 0], [.5, 99.5]); xs = np.linspace(lo, hi, SHELL_NX + 1); h = .5 * (xs[1] - xs[0]); out = []
    for x in xs:
        d = np.abs(q[:, 0] - x); m = d < max(.35 * h, np.partition(d, min(12, len(d) - 1))[min(12, len(d) - 1)]); p = q[m]; a, b = np.percentile(p[:, 1], [3, 97]); mid = .5 * (a + b); w = max(.2 * (b - a), 5e-4); z = lambda y: float(np.median(p[np.argsort(np.abs(p[:, 1] - y))[:max(3, len(p) // 8)], 2]))
        out += [[x, a, z(a)], [x, mid, z(mid)], [x, b, z(b)]]
    return np.array(out)


def surface_points(gs, n):
    """n points spread evenly over the area of the meshes, their normals and the total area."""
    c, w = zip(*[g.area_points() for g in gs]); nn = [np.cross(g.v[g.f[:, 1]] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]]) for g in gs]; own = np.concatenate([np.full(len(x), i) for i, x in enumerate(w)]); c, w, nn = np.concatenate(c), np.concatenate(w), np.concatenate(nn); cs = np.cumsum(w); i = np.searchsorted(cs, (np.arange(n) + .5) / n * cs[-1]); return c[i], unit(nn[i]), own[i], float(cs[-1])


def set_mass(b: Body, pts, w, m, tissue):
    """Mass m spread over weighted points of the plant frame."""
    m = max(m, tissue.min_link_mass); w = w / w.sum(); c = (pts * w[:, None]).sum(0); d = pts - c; b.mass, b.com = m, c
    b.I = m * ((d * d).sum(1) * w).sum() * np.eye(3) - m * np.einsum("i,ij,ik->jk", w, d, d) + tissue.min_inertia * np.eye(3)


def detach_group(a: Art, parent, p, R, k_rot, u: dict, tissue, organ, cls, beta):
    """Three carrier links; returns (index of the last carrier, first body index). The ball joint belongs to the child body."""
    first = len(a.bodies)
    for ax in "xyz":
        b = Body(f"{organ}_d{ax}", parent, "p" + ax, p, R, "dummy", tissue.k_detach_lin, tissue.beta_lin, organ, cls); b.mass, b.com, b.I = tissue.dummy_mass, p, np.eye(3) * tissue.dummy_inertia; parent = a.add(b)
    return parent, first


class Plant:
    """Source plant: organs with meshes in the plant frame."""

    def __init__(self, js, usd):
        self.info = {o["name"]: o for o in json.load(open(js))}; self.stage = st = Usd.Stage.Open(usd); self.root = st.GetDefaultPrim(); self.geo = {}; tc = UsdGeom.XformCache()
        for o in self.info.values():
            out = []; prim = self.root.GetChild(o["prim"])
            for q in Usd.PrimRange(prim):
                if not q.IsA(UsdGeom.Mesh):
                    continue
                g = UsdGeom.Mesh(q); M = np.array(tc.ComputeRelativeTransform(q, self.root)[0]); v = np.array(g.GetPointsAttr().Get(), float) @ M[:3, :3] + M[3, :3]; cnt = np.array(g.GetFaceVertexCountsAttr().Get()); idx = np.array(g.GetFaceVertexIndicesAttr().Get()); assert (cnt == 3).all(), q.GetPath()
                n = np.array(g.GetNormalsAttr().Get(), float) @ M[:3, :3]; uv = np.array(UsdGeom.PrimvarsAPI(g).GetPrimvar("st").Get(), float); lab = q.GetAttribute("semantics:labels:class").Get(); mat = UsdShade.MaterialBindingAPI(q).GetDirectBindingRel().GetTargets()[0].name
                out.append(Geo(mat, lab[0] if lab else o["cls"], v, idx.reshape(-1, 3), uv, unit(n)))
            self.geo[o["name"]] = out


# ---- organ builders ----------------------------------------------------------------------------------
def is_stalk_key(k):
    return any(w in k for w in STALK_WORDS)


def split_components(geos, curve, tol=0.004):
    """-> (components that run along the curve, the others)."""
    run, rest = [], []
    for g in geos:
        for c in (g.components() if is_stalk_key(g.key) else [g]):
            s, d = curve.project(c.v); (run if is_stalk_key(c.key) and np.ptp(s) > .5 * curve.L and np.percentile(d, 90) < tol + .003 else rest).append(c)
    return run, rest


def refine(curve, comps):
    """Move the centre line onto the axis of the tube mesh; returns the curve and the radius function."""
    V = np.concatenate([c.v for c in comps]); s, d = curve.project(V); P = curve.at(s); g = np.linspace(0, curve.L, 40); h = max(curve.L / 14, .004)
    W = np.exp(-.5 * ((g[:, None] - s[None]) / h) ** 2) + 1e-9; off = (W @ (V - P)) / W.sum(1, keepdims=True); new = Curve(curve.at(g) + off); s, d = new.project(V); inner = (s > .002) & (s < new.L - .002)
    s, d = (s[inner], d[inner]) if inner.sum() > 20 else (s, d); W = np.exp(-.5 * ((g[:, None] - s[None]) / h) ** 2) + 1e-9; r = (W @ d) / W.sum(1); u = g / g[-1] * new.L; return new, lambda x: np.interp(x, u, r)


def compliance(rad, E, a, b):
    """Integral of ds / EI between a and b."""
    x = np.linspace(a, b, 9); return np.trapezoid(1 / (E * np.pi / 4 * rad(x) ** 4), x) if hasattr(np, "trapezoid") else np.trapz(1 / (E * np.pi / 4 * rad(x) ** 4), x)


def chain(a: Art, parent, first_joint, curve, rad, s0, n, comps, prm, tissue, organ, cls, tag="s", root_c=0.0, overlap=.0012):
    """n stalk links from arc length s0 to the end; the first one hangs on `parent` with joint type first_joint."""
    b = np.linspace(s0, curve.L, n + 1); P = curve.at(b); y = np.array([0, 0, 1.0]); ids = []; proj = [(c, curve.project(c.v)[0]) for c in comps]; uvfit = None
    if comps:
        c0, sc = max(proj, key=lambda t: len(t[0].v)); uvfit = np.polyfit(sc, c0.uv[:, 1], 1)
    for i in range(n):
        R = frame_x(P[i + 1] - P[i], y); y = R[:, 1]; mid = .5 * (b[i] + b[i + 1])
        c = compliance(rad, prm.E, b[i], mid) + (compliance(rad, prm.E, .5 * (b[i - 1] + b[i]), b[i]) if i else root_c)
        q = Body(f"{organ}_{tag}{i}", parent, first_joint if i == 0 else "bend", P[i], R, "stalk", 1 / c, prm.beta, organ, cls, s=(float(b[i]), float(b[i + 1])), r=float(rad(mid)), len=float(np.linalg.norm(P[i + 1] - P[i])))
        q.c_root = 0.0 if i else root_c; x = np.linspace(b[i], b[i + 1], 9); r = rad(x); w = r ** 2 + 1e-12; set_mass(q, curve.at(x), w, tissue.density * np.pi * float(np.mean(r ** 2)) * (b[i + 1] - b[i]), tissue)
        m = max(1, int(np.ceil((b[i + 1] - b[i]) / .022))); e = curve.at(np.linspace(b[i], b[i + 1], m + 1)); q.col += [("capsule", e[j], e[j + 1], float(rad(mid))) for j in range(m)]
        for c1, sc in proj:
            g = clip(c1, sc, -np.inf if i == 0 and s0 <= 1e-6 else b[i] - overlap, np.inf if i == n - 1 else b[i + 1] + overlap)
            if g is not None:
                q.vis.append(g)
        if i > 0 and comps:
            q.vis.append(ball(c0, P[i], R, float(rad(b[i])) * .985, uvfit[1] + uvfit[0] * b[i], uvfit[0]))
        parent = a.add(q); ids.append(parent)
    return ids


def attach_rest(rest, anchors, tol=.0035):
    """Assign loose components (bracts, daughter plants, petiolules) to bodies by contact. anchors: list of (points, body). Returns body per component."""
    own = [-1] * len(rest); trees = [cKDTree(c.v) for c in rest]; A = [(cKDTree(p), b) for p, b in anchors]
    dist = np.array([[t.query(c.v)[0].min() for t, _ in A] for c in rest]) if rest else np.zeros((0, 0)); lab = np.array([b for _, b in A])
    front = []
    for i in range(len(rest)):
        if dist[i].min() < tol:
            own[i] = int(lab[dist[i].argmin()]); front.append(i)
    while True:                                                                  # grow from the components that touch the stalk
        new = []
        for i in range(len(rest)):
            if own[i] < 0:
                cand = [(trees[j].query(rest[i].v)[0].min(), j) for j in front if np.all(rest[j].v.min(0) - tol < rest[i].v.max(0)) and np.all(rest[i].v.min(0) - tol < rest[j].v.max(0))]
                if cand and min(cand)[0] < tol:
                    own[i] = own[min(cand)[1]]; new.append(i)
        if not new:
            break
        front = new
    return [int(lab[dist[i].argmin()]) if o < 0 else o for i, o in enumerate(own)]


def lump(b: Body, geos, m, tissue):
    """Add meshes with total mass m to a body that may already have a mass."""
    pts, w = (np.concatenate(z) for z in zip(*[g.area_points() for g in geos])); w = np.maximum(w, 1e-14); b.vis += geos; m0, c0, I0 = b.mass, b.com.copy(), b.I.copy(); t = Body("t", -1, "", b.p, b.R); set_mass(t, pts, w, m, tissue)
    if m0 <= 0:
        b.mass, b.com, b.I = t.mass, t.com, t.I; return
    M = m0 + t.mass; c = (m0 * c0 + t.mass * t.com) / M; sh = lambda mm, d: mm * (d @ d * np.eye(3) - np.outer(d, d)); b.I = I0 + sh(m0, c0 - c) + t.I - tissue.min_inertia * np.eye(3) + sh(t.mass, t.com - c); b.mass, b.com = M, c


def blade_frame(V, tip):
    """Hinge point and frame (x along the midrib, z = normal) of a leaflet."""
    d = np.linalg.norm(V - tip, axis=1); p = V[d < d.min() + .003].mean(0); c = V.mean(0); n = np.linalg.svd(V - c, full_matrices=False)[2][2]; x = unit(c - p); return p, frame_x(x, np.cross(n, x))


def blade_body(a, parent, tip, geos, m, tissue, organ, cls, tag, beta):
    """Leaflet: rigid blade on a soft hinge at its base, thin box as collider. Heavy blades (cucumber) get a hinge that sags 0.3 rad at most."""
    V = np.concatenate([g.v for g in geos]); p, R = blade_frame(V, tip)
    b = Body(f"{organ}_{tag}", parent, "bend", p, R, "blade", tissue.k_blade, beta, organ, cls); lump(b, geos, m, tissue); b.k = max(b.k, G * b.mass * float(np.linalg.norm(b.com - p)) / .3); q = (V - p) @ R; lo, hi = np.percentile(q, 4, axis=0), np.percentile(q, 96, axis=0); lo[0] = max(lo[0], .006); zc = np.median(q[:, 2]); hz = np.clip(.5 * (hi[2] - lo[2]), .0015, .002)
    b.col.append(("box", p + R @ np.array([.5 * (lo[0] + hi[0]), .5 * (lo[1] + hi[1]), zc]), .5 * np.array([hi[0] - lo[0], hi[1] - lo[1], 2 * hz]))); b.r = float(.5 * (hi[1] - lo[1])); b.s = (0.0, float(hi[0])); b.shell = shell(q); return a.add(b)


def fruit_hull(V, p, x):
    """Turned convex body around the fruit axis: ring points for a convex hull."""
    s = (V - p) @ x; ax = p + np.outer(s, x); r = np.linalg.norm(V - ax, axis=1); L = np.percentile(s, 99.5); R = frame_x(x, [1, 0, 0]); out = []
    for f in (.02, .15, .35, .55, .75, .9, .985):
        m = np.abs(s - f * L) < .06 * L; rr = np.percentile(r[m], 70) if m.sum() > 5 else .001; c = np.mean(V[m], 0) if m.sum() > 5 else p + x * f * L; c = p + x * f * L + (c - p - x * ((c - p) @ x)); t = np.arange(8) * np.pi / 4; out.append(c + rr * (np.outer(np.cos(t), R[:, 1]) + np.outer(np.sin(t), R[:, 2])))
    return np.concatenate(out), float(L), float(np.percentile(r, 97))


def _base(a, p, R, organ, cls, tissue):
    b = Body(f"{organ}_base", -1, "fixed", p, R, "base", organ=organ, cls=cls); b.mass, b.com, b.I = 1e-3, p, np.eye(3) * 1e-6; return a.add(b)


def stalk_organ(pl: Plant, name, prm: OrganParams, tissue, n) -> Art:
    """Leaf, runner, side shoot, or a single fruit on its own stalk: chain along `path`, end bodies behind it."""
    o = pl.info[name]; cls = o["cls"]; a = Art(name, cls); run, rest = split_components(pl.geo[name], Curve(o["path"])); assert run, f"{name}: no stalk mesh along the path"
    curve, rad = refine(Curve(o["path"]), run); isfruit = cls in FRUIT; at = prm.detach_at; s0 = 0.0 if at == "base" else min(curve.project(np.array([o["cut"]]))[0][0], curve.L * .9) if at == "cut" and "cut" in o else 0.0
    R0 = frame_x(curve.at(min(s0 + curve.L / n, curve.L)) - curve.at(s0), [0, 0, 1.0]); p0 = curve.at(s0); base = _base(a, p0, R0, name, cls, tissue)
    if s0 > 1e-6:                                                                # stub that stays on the plant
        for c in run:
            g = clip(c, curve.project(c.v)[0], -np.inf, s0 + .0005)
            if g is not None:
                a.bodies[base].vis.append(g)
    last, first = detach_group(a, base, p0, R0, prm.k_root, {}, tissue, name, cls, prm.beta); ids = chain(a, last, "ball", curve, rad, s0, n, run, prm, tissue, name, cls, root_c=1 / prm.k_root)
    ms = sum(a.bodies[i].mass for i in ids); total = float(o.get("mass", ms * 1.5)); tip = curve.at(curve.L); end = []
    if ms > .6 * total:                                                          # thin dry stalks: keep the mass of the JSON
        for i in ids:
            f = max(.6 * total / ms, tissue.min_link_mass / a.bodies[i].mass); a.bodies[i].mass *= f; a.bodies[i].I = (a.bodies[i].I - tissue.min_inertia * np.eye(3)) * f + tissue.min_inertia * np.eye(3)
        ms = sum(a.bodies[i].mass for i in ids)
    left = max(total - ms, 3 * tissue.min_link_mass)
    if cls in ("leaf", "old_leaf"):
        big = [g for g in rest if not is_stalk_key(g.key)]; small = [g for g in rest if is_stalk_key(g.key)]; ar = np.array([g.area_points()[1].sum() for g in big])
        end = [blade_body(a, ids[-1], tip, [g], left * w, tissue, name, cls, f"b{i}", prm.beta) for i, (g, w) in enumerate(zip(big, ar / ar.sum()))]
        if cls == "old_leaf":                                                    # points that a camera has to see
            c, nn, own, area = surface_points(big, N_SURF)
            for i, k in enumerate(end):
                b = a.bodies[k]; b.surf = [((c[own == i] - b.p) @ b.R).tolist(), (nn[own == i] @ b.R).tolist()]
            a.area = area
        for g in small:                                                          # petiolules stay with the stalk tip
            a.bodies[ids[-1]].vis.append(g)
    elif isfruit:
        T = curve.tangent(curve.L); V = np.concatenate([g.v for g in rest]); b = Body(f"{name}_fruit", ids[-1], "bend", tip, frame_x(T, [1, 0, 0]), "fruit", .5 * a.bodies[ids[-1]].k, prm.beta, name, cls); lump(b, rest, left, tissue); pts, L, r = fruit_hull(V, tip, unit(b.com - tip)); b.col.append(("hull", pts)); b.r, b.s = r, (0.0, L); end = [a.add(b)]
    elif rest:
        comps = [c for g in rest for c in g.components()]; own = attach_rest(comps, [(curve.at(np.linspace(*a.bodies[i].s, 12)), i) for i in ids]); ar = np.array([c.area_points()[1].sum() for c in comps]); ar = ar / ar.sum()
        for i in ids:
            g = [j for j in range(len(comps)) if own[j] == i]
            if g:
                V = np.concatenate([comps[j].v for j in g]); lump(a.bodies[i], [comps[j] for j in g], left * float(ar[g].sum()), tissue)
                if left * ar[g].sum() > 4e-4:                                    # daughter plant: a ball is enough for contact
                    c = V.mean(0); a.bodies[i].col.append(("sphere", c, float(np.clip(np.percentile(np.linalg.norm(V - c, axis=1), 50), .006, .02))))
    w = {k: o[k] for k in ("grasp", "cut", "center", "stage", "place", "visible", "covered_by") if k in o}; g = curve.project(np.array([o.get("grasp", curve.at(min(.035, .4 * curve.L)).tolist())]))[0][0]; gi = next((i for i in ids if a.bodies[i].s[0] <= g <= a.bodies[i].s[1]), ids[0])
    w.update(grasp_body=gi, grasp=curve.at(g).tolist(), s_grasp=float(g), length=float(curve.L - s0)); a.units.append(Unit(name, cls, first, ids[0], float(o.get("diameter", 2 * rad(curve.L * .3))), bool(o.get("removable", True)), float(s0), ids + end, w)); return a


def truss_organ(pl: Plant, name, fruits, prm_of, tissue, n) -> Art:
    """Peduncle chain with side branches; every fruit has its own detach group at the calyx, flowers and buds are rigid on their pedicel."""
    o = pl.info[name]; cls = o["cls"]; prm = prm_of(cls); a = Art(name, cls, self_collide=True); main = Curve(o["path"]); fr = {f: Curve(pl.info[f]["path"]) for f in fruits}; node = main.P[-1]; sec = []                 # sec: start points of the side branches
    for c in fr.values():
        if np.linalg.norm(c.P[0] - node) > .003 and main.project(c.P[:1])[1][0] > .003 and all(np.linalg.norm(c.P[0] - q) > .003 for q in sec):
            sec.append(c.P[0])
    lines = [main] + [Curve(np.stack([node, .5 * (node + q) + [0, 0, .004], q])) for q in sec] + list(fr.values()); parts = [[] for _ in lines]; rest = []
    for g in pl.geo[name]:
        for c in g.components():
            if not is_stalk_key(c.key) or "sepal" in c.key:
                rest.append(c); continue
            sc = []
            for l in lines:
                s, d = l.project(c.v); e = np.linalg.norm(c.v[:, None] - np.stack([l.P[0], l.P[-1]])[None], axis=2).min(0); sc.append(d.mean() + .5 * e.sum() + .3 * abs(np.ptp(s) - l.L))
            parts[int(np.argmin(sc))].append(c)
    curve, rad = refine(main, parts[0]); R0 = frame_x(curve.at(curve.L / n) - curve.at(0), [0, 0, 1.0]); base = _base(a, curve.at(0), R0, name, cls, tissue); last, first = detach_group(a, base, curve.at(0), R0, prm.k_root, {}, tissue, name, cls, prm.beta)
    ids = chain(a, last, "ball", curve, rad, 0.0, n, parts[0], prm, tissue, name, cls, root_c=1 / prm.k_root); anchors = [(curve.at(np.linspace(*a.bodies[i].s, 10)), i) for i in ids]; r_end = float(rad(curve.L)); sid = []
    for i, q in enumerate(sec):
        L = float(np.linalg.norm(q - node)); r = r_end * .8; x = unit(q - node); b = Body(f"{name}_n{i}", ids[-1], "bend", node, frame_x(x, [0, 0, 1.0]), "stalk", prm.E * np.pi / 4 * r ** 4 / (.5 * L), prm.beta, name, cls, r=r, s=(curve.L, curve.L + L), len=L)
        lp = lines[1 + i].at(np.linspace(0, lines[1 + i].L, 6)); set_mass(b, lp, np.ones(6), tissue.density * np.pi * r * r * L, tissue); b.vis += parts[1 + i]; b.col.append(("capsule", node, q, r)); sid.append(a.add(b)); anchors.append((lp, sid[-1]))
    main_unit = Unit(name, cls, first, ids[0], float(o["diameter"]), bool(o.get("removable", False)), 0.0, list(ids), dict(grasp_body=ids[1], grasp=curve.at(.3 * curve.L).tolist(), s_grasp=.3 * curve.L, length=curve.L)); a.units.append(main_unit)
    for j, (f, c) in enumerate(fr.items()):
        fo = pl.info[f]; fcls = fo["cls"]; ds = [np.linalg.norm(c.P[0] - q) for q in sec]
        if ds and min(ds) < .003:
            par = sid[int(np.argmin(ds))]
        else:
            s = main.project(c.P[:1])[0][0]; par = next((i for i in ids if a.bodies[i].s[1] >= s - 1e-3), ids[-1])
        p, q = c.P[0], c.P[-1]; r = .5 * float(fo["diameter"]); fp = prm_of(fcls); EI = fp.E * np.pi / 4 * r ** 4; T = c.tangent(c.L); kj = EI / (.5 * c.L)
        b = Body(f"{f}_ped", par, "bend", p, frame_x(q - p, [0, 0, 1.0]), "pedicel", kj, fp.beta, f, fcls, r=r, s=(0.0, c.L), len=float(np.linalg.norm(q - p))); x = c.at(np.linspace(0, c.L, 8)); set_mass(b, x, np.ones(8), tissue.density * np.pi * r * r * c.L, tissue); b.vis += parts[1 + len(sec) + j]
        e = c.at(np.linspace(0, c.L, 4)); b.col += [("capsule", e[i], e[i + 1], r) for i in range(3)]; bi = a.add(b); geos = pl.geo[f]
        if fcls not in FRUIT:
            lump(b, geos, float(fo["mass"]), tissue); b.role = "flower"; continue
        F = frame_x(T, [1, 0, 0]); lastd, ff = detach_group(a, bi, q, F, kj, {}, tissue, f, fcls, fp.beta); b = Body(f"{f}_fruit", lastd, "ball", q, F, "fruit", kj, fp.beta, f, fcls); lump(b, geos, float(fo["mass"]), tissue); V = np.concatenate([g.v for g in geos if "sepal" not in g.key and not is_stalk_key(g.key)])
        pts, L, rr = fruit_hull(V, q, unit(V.mean(0) - q)); b.col.append(("hull", pts)); b.r, b.s = rr, (0.0, L); fi = a.add(b); cen = V.mean(0)
        a.units.append(Unit(f, fcls, ff, fi, float(fo["diameter"]), True, float(c.L), [fi], dict(grasp_body=fi, grasp=cen.tolist(), pedicel=bi, length=L, width=2 * rr, stage=fo.get("stage", ""))))
    for c, i in zip(rest, attach_rest(rest, anchors, .004)):
        a.bodies[i].vis.append(c)
    return a


# ---- USD output --------------------------------------------------------------------------------------
def _api(prim, name, **attrs):
    """Apply a PhysX schema by name (usd-core has no PhysxSchema)."""
    prim.AddAppliedSchema(name); ns = {"PhysxArticulationAPI": "physxArticulation", "PhysxRigidBodyAPI": "physxRigidBody", "PhysxCollisionAPI": "physxCollision", "PhysxMaterialAPI": "physxMaterial"}[name]; T = Sdf.ValueTypeNames
    for k, v in attrs.items():
        prim.CreateAttribute(f"{ns}:{k}", T.Bool if isinstance(v, bool) else T.Int if isinstance(v, int) else T.Token if isinstance(v, str) else T.Float).Set(v)


def _xf(prim, p, R=None):
    x = UsdGeom.Xformable(prim); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    q = quat(R) if R is not None else (1, 0, 0, 0); x.AddOrientOp().Set(Gf.Quatf(*map(float, q))); return x


def _copy_look(src: Usd.Prim, stage, path, folder):
    """Copy a material with its shaders; file paths become relative to `folder`."""
    st = src.GetStage(); lay = src.GetPrimStack()[0].layer; Sdf.CopySpec(lay, src.GetPrimStack()[0].path, stage.GetRootLayer(), path)
    for q in Usd.PrimRange(stage.GetPrimAtPath(path)):
        s = st.GetPrimAtPath(src.GetPath().AppendPath(q.GetPath().MakeRelativePath(path))) if q.GetPath() != Sdf.Path(path) else src
        for at in q.GetAttributes():
            v = at.Get()
            if isinstance(v, Sdf.AssetPath) and v.path and v.path.startswith("."):
                at.Set(Sdf.AssetPath(os.path.relpath(os.path.normpath(os.path.join(os.path.dirname(lay.realPath), v.path)), folder)))


def _write_mesh(stage, path, g: Geo, p, R):
    m = UsdGeom.Mesh.Define(stage, path); v = ((g.v - p) @ R).astype(np.float32); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v)); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(g.f), 3, np.int32))); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(g.f.astype(np.int32).reshape(-1).copy())); m.CreateSubdivisionSchemeAttr("none")
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((g.n @ R).astype(np.float32))); m.SetNormalsInterpolation("vertex"); m.CreateDoubleSidedAttr(True); UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(g.uv.astype(np.float32))); m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0), v.max(0)])))
    q = m.GetPrim(); q.AddAppliedSchema("SemanticsLabelsAPI:class"); q.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray([g.label])); return m


def _write_vis(stage, pl, path, geos, p, R, folder, done):
    """One prototype: meshes merged per (look, label) and the looks inside, so that it can be instanced."""
    UsdGeom.Xform.Define(stage, path); UsdGeom.Scope.Define(stage, path + "/Looks"); by = {}
    for g in geos:
        by.setdefault((g.key, g.label), []).append(g)
    for i, ((key, lab), gs) in enumerate(sorted(by.items())):
        m = _write_mesh(stage, f"{path}/m{i}_{key}", merge(gs), p, R); lp = f"{path}/Looks/{key}"
        if not stage.GetPrimAtPath(lp):
            _copy_look(pl.root.GetPrimAtPath("Looks/" + key), stage, lp, folder)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(lp)))


def _collider(stage, path, c, b: Body, mat):
    if c[0] == "capsule":
        d = c[2] - c[1]; g = UsdGeom.Capsule.Define(stage, path); g.CreateRadiusAttr(float(c[3])); g.CreateHeightAttr(float(np.linalg.norm(d))); g.CreateAxisAttr("X"); _xf(g, (.5 * (c[1] + c[2]) - b.p) @ b.R, b.R.T @ frame_x(d, b.R[:, 1])); r, h = c[3], .5 * np.linalg.norm(d) + c[3]; g.CreateExtentAttr([(-h, -r, -r), (h, r, r)])
    elif c[0] == "sphere":
        g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(float(c[2])); _xf(g, (c[1] - b.p) @ b.R); g.CreateExtentAttr([(-c[2],) * 3, (c[2],) * 3])
    elif c[0] == "box":
        g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(2.0); _xf(g, (c[1] - b.p) @ b.R).AddScaleOp().Set(Gf.Vec3f(*map(float, c[2]))); g.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
    else:
        v = ((c[1] - b.p) @ b.R).astype(np.float32); g = UsdGeom.Mesh.Define(stage, path); k = len(v) // 8; f = [[i * 8 + j, i * 8 + (j + 1) % 8, (i + 1) * 8 + (j + 1) % 8, (i + 1) * 8 + j] for i in range(k - 1) for j in range(8)]; f = np.array(f + [[0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 7], [(k - 1) * 8 + j for j in (3, 2, 1, 0)], [(k - 1) * 8 + j for j in (5, 4, 3, 0)], [(k - 1) * 8 + j for j in (7, 6, 5, 0)]])
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v)); g.CreateFaceVertexCountsAttr([4] * len(f)); g.CreateFaceVertexIndicesAttr(f.reshape(-1).tolist()); g.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0), v.max(0)]))); UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
    q = g.GetPrim(); UsdGeom.Imageable(g).CreatePurposeAttr("guide"); UsdPhysics.CollisionAPI.Apply(q); _api(q, "PhysxCollisionAPI", contactOffset=.0015, restOffset=0.0); UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, materialPurpose="physics")


JOINT_R = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])            # joint axes in link coordinates: joint x, y = bending (link y, z), joint z = twist (link x)


def _joint(stage, path, b: Body, bodies, prims, twist=False):
    a = bodies[b.parent] if b.parent >= 0 else None
    if b.joint == "fixed":
        j = UsdPhysics.FixedJoint.Define(stage, path); j.CreateBody1Rel().SetTargets([prims[bodies.index(b)]]); return
    j = UsdPhysics.PrismaticJoint.Define(stage, path) if b.joint[0] == "p" else UsdPhysics.Joint.Define(stage, path); q = j.GetPrim(); j.CreateBody0Rel().SetTargets([prims[b.parent]]); j.CreateBody1Rel().SetTargets([prims[bodies.index(b)]])
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, (b.p - a.p) @ a.R))); J = np.eye(3) if b.joint[0] == "p" else JOINT_R; j.CreateLocalRot0Attr(Gf.Quatf(*map(float, quat(a.R.T @ b.R @ J)))); j.CreateLocalPos1Attr(Gf.Vec3f(0)); j.CreateLocalRot1Attr(Gf.Quatf(*map(float, quat(J))))
    if b.joint[0] == "p":
        j.CreateAxisAttr(b.joint[1].upper()); d = UsdPhysics.DriveAPI.Apply(q, "linear"); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(b.k); d.CreateDampingAttr(b.k * b.beta); d.CreateTargetPositionAttr(0.0); return
    for t in ("transX", "transY", "transZ") + (("rotZ",) if b.joint == "bend" and not twist else ()):
        l = UsdPhysics.LimitAPI.Apply(q, t); l.CreateLowAttr(1.0); l.CreateHighAttr(-1.0)
    for t in ("rotX", "rotY", "rotZ") if b.joint == "ball" or twist else ("rotX", "rotY"):
        if b.joint == "bend":
            l = UsdPhysics.LimitAPI.Apply(q, t); l.CreateLowAttr(-100.0); l.CreateHighAttr(100.0)
        k = b.k * np.pi / 180; d = UsdPhysics.DriveAPI.Apply(q, t); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(k); d.CreateDampingAttr(k * b.beta); d.CreateTargetPositionAttr(0.0)


def gravity_load(a: Art):
    """Generalised gravity load per joint axis at rest, in the joint frame: force for the prismatic, moment for the others."""
    n = len(a.bodies); sub = [{i} for i in range(n)]; out = []
    for i in range(n - 1, 0, -1):
        sub[a.bodies[i].parent] |= sub[i]
    for i, b in enumerate(a.bodies):
        m = np.array([a.bodies[j].mass for j in sub[i]]); c = np.array([a.bodies[j].com for j in sub[i]]); f = np.array([0, 0, -G]) * m.sum(); t = np.cross(c - b.p, np.outer(m, [0, 0, -G])).sum(0); out.append((b.R.T @ f if b.joint[0] == "p" else (b.R @ JOINT_R).T @ t).tolist())
    return out


def stiffen(a: Art, margin=.5):
    """A chain hanging in its drawn shape is only in stable equilibrium when its joint stiffness beats the overturning effect of gravity
    (second derivative of the potential energy). Thin runners and heavy trusses that are drawn as free arcs do not reach that with the bending
    stiffness of the tissue: a real one rests on the bed lip. Their stiffness is raised by the returned factor (1 = tissue value)."""
    n = len(a.bodies); sub = [{i} for i in range(n)]; D = []
    for i in range(n - 1, 0, -1):
        sub[a.bodies[i].parent] |= sub[i]
    for i, b in enumerate(a.bodies):
        J = b.R @ JOINT_R; D += [(i, J[:, x]) for x in range({"ball": 3, "bend": 2}.get(b.joint, 0))]
    H = np.zeros((len(D),) * 2); m = np.array([b.mass for b in a.bodies]); c = np.array([b.com for b in a.bodies])
    for x, (i, u) in enumerate(D):
        for y, (j, v) in enumerate(D):
            if j in sub[i]:
                k = list(sub[j]); H[x, y] = H[y, x] = G * np.cross(u, np.cross(v, (m[k, None] * (c[k] - a.bodies[j].p)).sum(0)))[2]
    new = lambda b, f: 1 / ((1 / b.k - b.c_root) / f + b.c_root) if b.role == "stalk" else b.k; f = 1.0

    def low(f):
        K = np.diag([new(a.bodies[i], f) for i, _ in D]); return eigvalsh(H + K, K)[0]

    while low(f) < margin and f < 40:
        f *= 1.05
    for b in a.bodies:
        b.k = new(b, f)
    return round(f, 2)


@dataclass
class PlantAsset:
    usd: str; meta: dict

    @property
    def organs(self):
        return self.meta["arts"]


UP_FROM = 0.055                                    # m from the crown: petioles beyond this distance touch each other, below it they are packed and overlap


def free_stalks(arts, gap=.0015):
    """Which petiole capsules may collide with the petioles of other leaves: far enough from the crown and not already touching one in the drawn shape.
    Returns {(art, body, collider)}."""
    C = [(i, b.name, j, c[1], c[2], c[3], b.s[0] + (b.s[1] - b.s[0]) * j / len(b.col)) for i, a in enumerate(arts) if a.cls in ("leaf", "old_leaf") for b in a.bodies if b.role == "stalk" for j, c in enumerate(b.col) if c[0] == "capsule"]; C = [c for c in C if c[6] >= UP_FROM]
    if not C:
        return set()
    t = np.linspace(0, 1, 9)[:, None]; P = np.stack([c[3] + (c[4] - c[3]) * t for c in C]); own = np.array([c[0] for c in C]); r = np.array([c[5] for c in C]); d = np.linalg.norm(P[:, None, :, None] - P[None, :, None], axis=-1).min((2, 3)) - r[:, None] - r[None]; bad = (d < gap) & (own[:, None] != own[None]); alive = np.ones(len(C), bool)
    while (bad & alive[:, None] & alive[None]).any():                            # drop the piece with the most neighbours first
        alive[int(np.argmax((bad & alive[:, None] & alive[None]).sum(1)))] = False
    return {C[k][:3] for k in np.nonzero(alive)[0]}


def static_shells(pl, names):
    """Visibility stand-ins (plant frame) of the leaves that are not simulated."""
    out = []
    for n in names:
        o = pl.info[n]
        if o["cls"] in ("leaf", "old_leaf"):
            tip = np.array(o["path"][-1])
            for g in pl.geo[n]:
                if not is_stalk_key(g.key):
                    p, R = blade_frame(g.v, tip); out.append((p + shell((g.v - p) @ R) @ R.T).tolist())
    return out


def _digest(js, usd, extra):
    h = hashlib.sha1()
    for f in (js, usd):
        h.update(open(f, "rb").read())
    h.update(json.dumps(extra, sort_keys=True, default=str).encode()); return h.hexdigest()[:10]


def build_plant(js, usd=None, out_dir=CACHE, active=None, crop="strawberry", tissue: Tissue = TISSUE, links=None, iterations=(12, 1), force=False) -> PlantAsset:
    """js / usd: plant sidecar and plant file. active: names of the organs that get physics (None = all removable ones and the trusses, which carry their fruits); the rest of the
    plant becomes one rigid visual body. links: stalk links per class, default leaf 5, runner 9, peduncle 5, other 6."""
    usd = usd or os.path.splitext(js)[0] + ".usdc"; links = {**dict(leaf=5, old_leaf=5, runner=9, peduncle=5, side_shoot=6), **(links or {})}; info = json.load(open(js))
    if isinstance(info, dict):
        raise SystemExit(f"{js}: cucumber plants have only their work points in the sidecar, no articulated version yet")
    info = {o["name"]: o for o in info}
    prm_of = lambda c: CROPS[crop].get(c) or CROPS[crop]["leaf"]; hung = any(o["cls"] == "peduncle" for o in info.values()); active = [n for n, o in info.items() if o["cls"] == "peduncle" or o.get("removable") and not (hung and o["cls"] in FRUIT + ("flower", "bud"))] if active is None else list(active); fruits = [n for n, o in info.items() if o.get("path") is not None and o["cls"] in FRUIT + ("flower", "bud")]
    pars = {c: repr(prm_of(c)) for c in {o["cls"] for o in info.values()}}; stem = os.path.splitext(os.path.basename(usd))[0]; key = _digest(js, usd, [VERSION, active, crop, repr(tissue), links, iterations, pars]); d = os.path.join(out_dir, crop, f"{stem}_{key}"); fu, fm = os.path.join(d, "plant.usda"), os.path.join(d, "plant.json")
    if os.path.exists(fm) and not force:
        return PlantAsset(fu, json.load(open(fm)))
    os.makedirs(d, exist_ok=True); pl = Plant(js, usd); trusses = [n for n in active if info[n]["cls"] == "peduncle"]; own = {t: [] for t in info if info[t]["cls"] == "peduncle"}
    if own:                                                                      # which truss carries which fruit: nearest stalk vertices
        trees = {t: cKDTree(np.concatenate([g.v for g in pl.geo[t] if is_stalk_key(g.key)])) for t in own}
        for f in fruits:
            own[min(trees, key=lambda t: trees[t].query(info[f]["path"][0])[0])].append(f)
    arts = []; used = set()
    for n in active:
        if info[n]["cls"] == "peduncle" and own.get(n) is not None:
            a = truss_organ(pl, n, own[n], prm_of, tissue, links["peduncle"]); used |= {n, *own[n]}
        elif any(n in own[t] for t in trusses):
            continue
        else:
            a = stalk_organ(pl, n, prm_of(info[n]["cls"]), tissue, links.get(info[n]["cls"], 6)); used.add(n)
        arts.append(a)
    # visual prototypes
    fv = os.path.join(d, "vis.usdc"); vs = Usd.Stage.Open(fv) if os.path.exists(fv) else Usd.Stage.CreateNew(fv); vs.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(vs, "Z"); UsdGeom.SetStageMetersPerUnit(vs, 1.0); vs.SetDefaultPrim(UsdGeom.Xform.Define(vs, "/vis").GetPrim())
    _write_vis(vs, pl, "/vis/rest", [g for n in info if n not in used for g in pl.geo[n]], np.zeros(3), np.eye(3), d, {})
    st = Usd.Stage.Open(fu) if os.path.exists(fu) else Usd.Stage.CreateNew(fu); st.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdPhysics.SetStageKilogramsPerUnit(st, 1.0); st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/plant").GetPrim())
    mat = UsdShade.Material.Define(st, "/plant/PhysMat"); pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim()); pm.CreateStaticFrictionAttr(tissue.friction[0]); pm.CreateDynamicFrictionAttr(tissue.friction[1]); pm.CreateRestitutionAttr(0.0)

    def inst(path, proto):
        x = UsdGeom.Xform.Define(st, path).GetPrim(); x.GetReferences().AddReference("./vis.usdc", proto); x.SetInstanceable(True)

    rest = UsdGeom.Xform.Define(st, "/plant/rest"); _xf(rest, (0, 0, 0)); q = rest.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(q).CreateKinematicEnabledAttr(True); q.AddAppliedSchema("PhysxContactReportAPI"); q.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0); inst("/plant/rest/vis", "/vis/rest"); cr = Body("crown", -1, "", np.zeros(3), np.eye(3)); h = max([p[2] for p in [o["base"] for o in info.values()]] + [.012])
    _collider(st, "/plant/rest/c0", ("capsule", np.array([0, 0, -.004]), np.array([.002, -.002, h * .8]), .0085), cr, mat); groups = dict(stalk=[], petiole=[], blade=[], fruit=[], rest=["rest/c0"]); meta_a = []; free = free_stalks(arts)
    for ia, a in enumerate(arts):
        sf = stiffen(a); root = f"/plant/{a.name}"; o0 = a.bodies[0].p; x = UsdGeom.Xform.Define(st, root); _xf(x, o0); rp = x.GetPrim(); UsdPhysics.ArticulationRootAPI.Apply(rp); _api(rp, "PhysxArticulationAPI", articulationEnabled=True, enabledSelfCollisions=a.self_collide, solverPositionIterationCount=int(iterations[0]), solverVelocityIterationCount=int(iterations[1]), sleepThreshold=0.0, stabilizationThreshold=0.0)
        prims = [f"{root}/{b.name}" for b in a.bodies]
        for b, p in zip(a.bodies, prims):
            x = UsdGeom.Xform.Define(st, p); _xf(x, b.p - o0, b.R); q = x.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(q); _api(q, "PhysxRigidBodyAPI", linearDamping=tissue.drag if b.role == "blade" else 0.0, angularDamping=tissue.drag if b.role == "blade" else 0.02, maxLinearVelocity=6.0, maxDepenetrationVelocity=1.0, sleepThreshold=0.0, stabilizationThreshold=0.0)          # 6 m/s: a runner of a few grams that tears at 16 N would leave at 8 to 14 m/s, air drag is not simulated
            if b.role in ("stalk", "blade") and a.cls == "leaf":
                q.AddAppliedSchema("PhysxContactReportAPI"); q.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
            w, E = np.linalg.eigh(b.R.T @ b.I @ b.R); E = E * np.sign(np.linalg.det(E)); m = UsdPhysics.MassAPI.Apply(q); m.CreateMassAttr(float(b.mass)); m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, (b.com - b.p) @ b.R))); m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w))); m.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, quat(E))))
            if b.vis:
                vp = f"/vis/{b.name}"; _write_vis(vs, pl, vp, b.vis, b.p, b.R, d, {}); inst(p + "/vis", vp)
            for i, c in enumerate(b.col):
                _collider(st, f"{p}/c{i}", c, b, mat); groups["fruit" if b.role == "fruit" else "blade" if b.role == "blade" else "petiole" if (ia, b.name, i) in free else "stalk"].append(f"{a.name}/{b.name}/c{i}")
        UsdGeom.Scope.Define(st, root + "/joints")
        for b in a.bodies:
            _joint(st, f"{root}/joints/j_{b.name}", b, a.bodies, prims, tissue.twist)
        gl = gravity_load(a)
        meta_a.append(dict(name=a.name, cls=a.cls, stiffened=sf, area=a.area, base=o0.tolist(), bodies=[dict(name=b.name, parent=b.parent, joint=b.joint, role=b.role, k=float(b.k), beta=b.beta, mass=float(b.mass), organ=b.organ, cls=b.cls, p=b.p.tolist(), q=quat(b.R).tolist(), s=list(b.s), r=b.r, len=b.len, com=((b.com - b.p) @ b.R).tolist(), grav=g, **({} if b.shell is None else dict(shell=np.round(b.shell, 5).tolist())), **({} if b.surf is None else dict(surf=[np.round(x, 5).tolist() for x in b.surf]))) for b, g in zip(a.bodies, gl)],
                           units=[dict(name=u.name, cls=u.cls, first=u.first, child=u.child, diameter=u.diameter, removable=u.removable, s=u.s, tip=u.tip, work=u.work) for u in a.units]))
    vs.GetRootLayer().Save(); st.GetRootLayer().Save(); meta = dict(source=os.path.abspath(usd), crop=crop, twist=tissue.twist, k_detach_lin=tissue.k_detach_lin, active=active, arts=meta_a, groups=groups, static=[np.round(x, 5).tolist() for x in static_shells(pl, [n for n in info if n not in used])], version=VERSION); json.dump(meta, open(fm, "w")); return PlantAsset(fu, meta)


def visual_plant(js, usd=None, out_dir=CACHE, crop="strawberry") -> str:
    """Whole plant without physics, one mesh per (look, label) instead of one or more per organ (160 -> about 25 meshes). For neighbours: the
    renderer handles at most about 65,000 mesh instances when semantic images are on."""
    usd = usd or os.path.splitext(js)[0] + ".usdc"; d = os.path.join(out_dir, crop, "visual"); f = os.path.join(d, f"{os.path.splitext(os.path.basename(usd))[0]}_{_digest(js, usd, [VERSION])}.usdc")
    if not os.path.exists(f):
        os.makedirs(d, exist_ok=True); pl = Plant(js, usd); st = Usd.Stage.CreateNew(f); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); _write_vis(st, pl, "/plant", [g for o in pl.geo.values() for g in o], np.zeros(3), np.eye(3), d, {}); st.SetDefaultPrim(st.GetPrimAtPath("/plant")); st.GetRootLayer().Save()
    return f


def visual_shells(js, usd=None, out_dir=CACHE, crop="strawberry"):
    """Visibility stand-ins of all leaves of a visual_plant (plant frame), kept in a file next to it."""
    f = visual_plant(js, usd, out_dir, crop)[:-5] + "_shells.json"
    if not os.path.exists(f):
        pl = Plant(js, usd or os.path.splitext(js)[0] + ".usdc"); json.dump([np.round(x, 5).tolist() for x in static_shells(pl, list(pl.info))], open(f, "w"))
    return json.load(open(f))


def blob(V, F, cell=5e-4):
    """Ellipsoid that covers the same area as the mesh seen along each of its three main axes: centre and the three half axes as rows (4, 3). Stand-in of a fruit, a flower, a calyx."""
    a, b, c = (V[F[:, k]] for k in range(3)); ar = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1); d = np.sqrt(max(ar.sum(), 1e-9) / 40000); n = np.maximum(1, np.ceil(ar / d ** 2)).astype(int); i = np.repeat(np.arange(len(F)), n); g = np.random.default_rng(0); r = g.random((len(i), 2)); r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r); P = a[i] + r[:, :1] * (b - a)[i] + r[:, 1:] * (c - a)[i]
    m = .5 * (np.percentile(P, .5, axis=0) + np.percentile(P, 99.5, axis=0)); R = np.linalg.svd((P - P.mean(0))[:: max(1, len(P) // 4000)], full_matrices=False)[2]; q = (P - m) @ R.T; q -= (off := .5 * (np.percentile(q, .5, axis=0) + np.percentile(q, 99.5, axis=0))); m = m + off @ R; S = [max(len(np.unique(np.floor(np.delete(q, k, 1) / cell).astype(int), axis=0)), 1) * cell ** 2 for k in range(3)]
    h = [np.sqrt(S[(k + 1) % 3] * S[(k + 2) % 3] / (S[k] * np.pi)) for k in range(3)]; return np.concatenate([m[None], R * np.array(h)[:, None]])


def plant_parts(js, usd=None, out_dir=CACHE, crop="strawberry"):
    """Simple stand-ins of everything on a plant that is not a leaf blade, per organ and in the plant frame: {organ: dict(cls, segs = [[x y z, x y z, radius], ...] of its stalk,
    blobs = [[centre, 3 half axes], ...] of fruit body, calyx, flower, bud, crown)}. The first blob of a fruit is its body. Kept in a file next to the visual_plant; used for the visible share and for hands that touch a fruit."""
    f = visual_plant(js, usd, out_dir, crop)[:-5] + "_parts1.json"
    if not os.path.exists(f):
        pl = Plant(js, usd or os.path.splitext(js)[0] + ".usdc"); out = {}; join = lambda gs: (np.concatenate([g.v for g in gs]), np.concatenate([g.f + o for g, o in zip(gs, np.cumsum([0] + [len(g.v) for g in gs]))]))
        for n, o in pl.info.items():
            segs, blobs, G = [], [], pl.geo[n]; fruit = o["cls"] in FRUIT; body = [g for g in G if "sepal" not in g.key and not is_stalk_key(g.key)]
            if o.get("path") is not None and o.get("diameter") and any(is_stalk_key(g.key) for g in G) or o["cls"] in FRUIT + ("flower", "bud") and o.get("path") is not None:
                c = Curve(o["path"]); k = int(np.clip(np.ceil(c.L / .025), 2, 8)); P = c.at(np.linspace(0, c.L, k + 1)); segs = [[*P[i], *P[i + 1], .5 * float(o.get("diameter") or .002)] for i in range(k)]
            if o["cls"] == "peduncle":                                           # side branches between the node of the truss and the pedicels
                T = Curve(o["path"]); own = [q for q in pl.info.values() if q["cls"] in FRUIT + ("flower", "bud") and q.get("path") is not None]; st = cKDTree(np.concatenate([g.v for g in G if is_stalk_key(g.key)]))
                for q in own:
                    p = np.array(q["path"][0])
                    if T.project(p[None])[1][0] > .003 and st.query(p)[0] < .004 and all(np.linalg.norm(p - s[3:6]) > .003 for s in segs):
                        segs.append([*T.P[-1], *p, .4 * float(o["diameter"])])
            if fruit:
                blobs = [blob(*join(gs)) for gs in (body, [g for g in G if "sepal" in g.key]) if gs]
            elif o["cls"] in ("flower", "bud", "crown", "petiole_stub"):
                blobs = [blob(*join(gs)) for gs in ([g for g in G if not (o["cls"] in ("flower", "bud") and is_stalk_key(g.key))],) if gs]
            if segs or blobs:
                out[n] = dict(cls=o["cls"], segs=np.round(segs, 5).tolist(), blobs=[np.round(b, 6).tolist() for b in blobs])
        json.dump(out, open(f, "w"))
    return json.load(open(f))


HIDDEN = ("middle", "between", "under", "high", "inner")                       # JSON key "place" of old leaves among or under the fresh ones; the other one is "lip", in front of the gutter
HIDDEN_VISIBLE = 0.6                                                            # an old leaf of these places counts as hidden while at most this share of its blade is visible from the aisle


def seen_share(visible):
    """Share of the blade seen from the better one of the two working directions, straight from the aisle and obliquely from above (own plant only)."""
    return max(visible.get("aisle", 0.0), visible.get("high", 0.0))


def is_hidden(o, limit=HIDDEN_VISIBLE):
    """Old leaf in the middle of the plant that cannot simply be seen and taken: place in HIDDEN and not more than `limit` of the blade visible (JSON keys "place", "visible").
    Leaves "under" the plant on the aisle side are often half visible, some completely: those are ordinary targets of the task "old_leaf"."""
    return o["cls"] == "old_leaf" and o.get("place") in HIDDEN and seen_share(o.get("visible", {})) <= limit


def pick_active(js, target="old_leaf", n_target=3, n_healthy=4, n_runner=1, n_truss=1):
    """Names of the organs worth simulating for a task: all targets, plus the healthy leaves whose stalks are closest to them.
    target "hidden_old_leaf": see pick_hidden (n_healthy = covering leaves per plant)."""
    if target == "hidden_old_leaf":
        return pick_hidden([js], n_target=n_target, n_cover=n_healthy, n_runner=n_runner, n_truss=n_truss)[0]
    info = json.load(open(js)); by = lambda c: [o for o in info if o["cls"] == c]; tc = {"fruit": "peduncle"}.get(target, target); T = sorted(by(tc), key=lambda o: (is_hidden(o), o.get("place", "lip") != "lip"))[:n_target]                  # old leaves in front of the gutter come first
    if not T:
        raise ValueError(f"{js}: no organ of class {tc}")
    P = np.concatenate([np.array(o["path"])[:25] for o in T]); L = sorted(by("leaf"), key=lambda o: cKDTree(P).query(np.array(o["path"])[8:30])[0].mean())[:n_healthy]; out = [o["name"] for o in T]
    out += [o["name"] for o in by("runner")[:n_runner] if target != "runner"] + [o["name"] for o in by("peduncle")[:n_truss] if target != "fruit"] + [o["name"] for o in L]; return out


def is_target(want, plant, organ):
    """want: "" (every hidden leaf), "old_leaf_51" or, when several plants have one, "plant_05_lod1/old_leaf_51". plant: name or sidecar path."""
    p, _, o = want.rpartition("/"); return o in ("", organ) and p in ("", os.path.basename(plant).removesuffix(".json"))


def pick_hidden(jss, at=None, n_target=3, n_cover=10, n_runner=0, n_truss=0, n_lip=0, target="", limit=HIDDEN_VISIBLE):
    """Active organs for removing old leaves from the middle of the plant, one list per plant. jss: sidecars of the 1 or 2 plants, at: their (x, y, yaw deg).
    Order of the fresh leaves: first those that cover a target (JSON "covered_by"), then the leaves of all plants whose stalk or blade comes closest to one.
    target: only this organ is a target, see is_target(), however much of it is visible; otherwise those with a visible share up to `limit`, least visible first.
    n_lip: other old leaves (in front of the gutter or well visible) that are simulated as well."""
    limit = 1.0 if target else limit
    at = at or [(0.0, 0.0, 0.0)] * len(jss); info = [json.load(open(j)) for j in jss]; T = [sorted([o for o in d if is_hidden(o, limit) and is_target(target, j, o["name"])], key=lambda o: seen_share(o.get("visible", {})))[:n_target] for j, d in zip(jss, info)]

    def world(o, i):
        """Stalk and the space of the blade behind its end."""
        x, y, a = at[i]; P = np.array(o["path"]); t = unit(P[-1] - P[-4]); P = np.concatenate([P[6:], P[-1] + np.outer([.03, .06], [t[0], t[1], min(t[2], 0)])]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + [x, y, 0]

    if not any(T):
        raise ValueError(f"no hidden old leaf in {[os.path.basename(j) for j in jss]}")
    tree = cKDTree(np.concatenate([world(o, i) for i, t in enumerate(T) for o in t])); out = []
    for i, d in enumerate(info):
        by = lambda c: [o for o in d if o["cls"] == c]; cover = {}
        for o in T[i]:
            for n in o.get("covered_by", []):
                cover[n] = cover.get(n, 0) + 1
        near = lambda o: float(np.sort(tree.query(world(o, i))[0])[:12].mean()); L = sorted(by("leaf"), key=lambda o: (-min(cover.get(o["name"], 0), 1), near(o)))[:n_cover]; lip = [o for o in by("old_leaf") if not is_hidden(o, limit)][:n_lip]
        out.append([o["name"] for o in T[i] + lip + by("runner")[:n_runner] + by("peduncle")[:n_truss] + L])
    return out


def trusses(js):
    """Names of all fruit trusses of a plant."""
    return [o["name"] for o in json.load(open(js)) if o["cls"] == "peduncle"]


def hidden_targets(folder, lod=1, limit=HIDDEN_VISIBLE):
    """All hidden old leaves of a plant folder: list of (plant, organ, place, visible)."""
    out = []
    for f in sorted(os.listdir(folder)):
        if f.endswith(f"_lod{lod}.json"):
            out += [(f[:-5], o["name"], o["place"], o.get("visible", {})) for o in json.load(open(os.path.join(folder, f))) if is_hidden(o, limit)]
    return out


def first_plant(folder, *want, lod=1):
    """First plant of the folder that has all wanted things: organ classes, or "hidden" / "lip" for an old leaf in this place."""
    for f in sorted(os.listdir(folder)):
        if f.endswith(f"_lod{lod}.json"):
            O = json.load(open(os.path.join(folder, f))); have = {o["cls"] for o in O} | {"hidden" for o in O if is_hidden(o)} | {"lip" for o in O if o["cls"] == "old_leaf" and o.get("place", "lip") == "lip"}
            if have >= set(want):
                return f[:-5]
    raise FileNotFoundError(f"no plant with {', '.join(want)} in {folder}")


if __name__ == "__main__":
    js = sys.argv[1]; crop = next((c for c in ("cucumber", "lab") if f"/{c}/" in os.path.abspath(js)), "strawberry"); A = build_plant(js, active=sys.argv[2:] or None, crop=crop, tissue=TISSUES.get(crop, TISSUE), force=True)
    print(A.usd)
    for a in A.organs:
        dof = sum({"p": 1, "f": 0}.get(b["joint"][0], 3 if b["joint"] == "ball" else 2) for b in a["bodies"]); print(f"{a['name']:14s} links {len(a['bodies']):3d} dofs {dof:3d} mass {1e3*sum(b['mass'] for b in a['bodies'][4:]):6.2f} g  units {[u['name'] for u in a['units']]}  k {[round(b['k'],4) for b in a['bodies'][4:12]]}")
