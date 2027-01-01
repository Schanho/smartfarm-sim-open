"""How much of an old leaf can the wrist camera see? Geometric answer on the GPU, no renderer needed.

  vis = BladeVisibility(plants, tools)            tools = [(isaaclab Articulation, {body: [(centre, half size), ...]}), ...]: hands that can block the view
  share, pixels, full = vis(cam_pos, cam_quat, units, tan_h, tan_v)

64 points are spread evenly over the blade of every old leaf. A point is seen when it lies in the image and nothing else is in front of it:
  leaflets          20 triangles each, they follow the simulated blades
  stalks, twine     ribbons turned to the camera: petioles, runners, trusses with their side branches and pedicels
  fruit, calyx, flower, bud, crown    one ellipsoid each with the outline area of the mesh (organ_physics.blob), intersected exactly: cheaper than triangles
  hands, gutter, substrate            triangles
Simulated organs move with their links, the other organs of the plant and the nearest ones of the neighbour plants (`side`, `side_parts`, cfg.neighbours, also without pictures) stand still.
All tables are per environment, because the plant variants differ. Points are weighted with the image area that they stand for (that of the stand-in, without folds), so that `share` is the
visible part of the pixels that the bare blade would have, `pixels` / `full` are these areas in units of (focal length)^2 (times (width / 2 tan_h)^2 = pixels).
The three leaflets hide each other (such points do not count, neither as visible nor in the bare blade). Ignored: folds inside one leaflet, holes and teeth, parts closer
than the near clipping plane.
Against the instance image (40 views each, 3 neighbours, pixels / pixels of the bare blade rendered alone): mean absolute difference .021 / .040, largest .21 / .22, correlation .985 / .907 on
plant_08 / plant_05. The large differences come from leaves that are seen edge-on: their flat stand-ins are too thin there.
Checked again on seven other plants (01, 02, 04, 12, 13, 14, 20; random shapes, 273 views, fresh poses): mean absolute difference .046, largest .27, correlation .975, on average .02 too high.
At the camera poses of the stored plans, after the leaves have been moved, it is .06 too high on average (56 views): those poses were chosen because the measure is high there. Seven more views in which a leaf or a finger
seems to touch the lens (closer than the near clipping plane of the renderer, checked for four of them) are left out: the measure says hidden, the picture shows the blade.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .organ_physics import N_SURF, SHELL_F, plant_parts
from .organ_view import quat_rot

BOX_F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]


def asset_parts(pa):
    """Stand-ins (organ_physics.plant_parts) of all organs of a PlantAsset."""
    return plant_parts(os.path.splitext(pa.meta["source"])[0] + ".json", pa.meta["source"], crop=pa.meta["crop"])


def outline(b):
    """Normal and area that each surface point of a leaflet stands for, taken from its smooth stand-in: every piece of the stand-in belongs to the nearest point. With the normals and the area of the
    mesh, a crumpled part or a leaflet that is seen edge-on would count several times, because its folds lie behind each other in the image."""
    v = grow(b["shell"])[SHELL_F]; n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); a = np.linalg.norm(n, axis=1); w = np.array([[1 + 3 * i, 1 + 3 * j, 13 - 3 * i - 3 * j] for i in range(5) for j in range(5 - i)]) / 15; q = np.einsum("pk,tkc->tpc", w, v).reshape(-1, 3); d = np.linalg.norm(np.array(b["surf"][0])[:, None] - q, axis=-1)
    return torch.tensor((n / a[:, None].clip(1e-12))[d.argmin(1) // len(w)]), torch.tensor(np.bincount(d.argmin(0), np.repeat(.5 * a / len(w), len(w)), len(d)))


def grow(s, k=1.04):
    """The stand-ins (organ_physics.shell) end inside the teeth of the leaflet and have 7 % less outline area than the mesh (median of 231 leaflets): make up for it."""
    s = np.asarray(s, float); m = s.mean(-2, keepdims=True); return m + k * (s - m)


def remember(f):
    """Remember the result per body: all environments with the same plant share the description."""
    mem = {}; return lambda b: mem[id(b)] if id(b) in mem else mem.setdefault(id(b), f(b))


class BladeVisibility:
    def __init__(self, plants, tools=(), quads=(), origins=None, side=(), side_parts=None, tol=0.003, chunk=64):
        P = plants; self.P, self.tools, self.tol, self.chunk = P, list(tools), tol, chunk; dev, E = P.device, P.E; L = P.view.max_links; self.nX = P.A * L; self.nR = P.rest.count; names = {}; link = {}
        for a, path in enumerate(P.view.prim_paths):
            e, p, n = P.env_re.match(path).groups(); names[int(e), int(p), n] = a; key = (P.asset_of[int(e)], int(p), n)
            if key not in link:
                link[key] = list(P.view.get_metatype(a).link_names)
        rest = {(int(e), int(p)): i for i, (e, p) in enumerate(zip(P.r_env.tolist(), P.r_plant.tolist()))}; uid = {(e, int(P.unit_plant[e, u]), P.unit_names[e][u]): u for e in range(E) for u in range(P.U) if P.unit_names[e][u]}
        sh, st, bl, self.has = [], [], [], torch.zeros(E, P.U, dtype=torch.bool); self.pl = torch.zeros(E, P.U, N_SURF, dtype=torch.long); self.pp = torch.zeros(E, P.U, N_SURF, 3); self.pn = torch.zeros(E, P.U, N_SURF, 3); self.area = torch.zeros(E, P.U, N_SURF); smooth = remember(outline)
        for e in range(E):
            a_, b_, c_ = [], [], []
            for p, pa in enumerate(P.variants[P.asset_of[e]]):
                r0 = self.nX + rest[e, p]; a_ += [(r0, -1, grow(s)) for s in pa.meta["static"]]; parts = asset_parts(pa); moving = {b["organ"] for art in pa.organs for b in art["bodies"]}
                b_ += [(r0, -1, s) for n, x in parts.items() if n not in moving for s in x["segs"]]; c_ += [(r0, np.array(s)) for n, x in parts.items() if n not in moving for s in x["blobs"]]
                for art in pa.organs:
                    a = names[e, p, art["name"]]; ln = link[P.asset_of[e], p, art["name"]]; u = uid[e, p, art["name"]]; k = 0
                    for b in art["bodies"]:
                        row = a * L + ln.index(b["name"])
                        if "shell" in b:
                            a_.append((row, u, grow(b["shell"])))
                        if b["role"] in ("stalk", "pedicel", "flower") and b["len"] > 0:
                            b_.append((row, u, [0, 0, 0, b["len"], 0, 0, b["r"]]))
                        if b["role"] in ("fruit", "flower") and b["organ"] in parts:         # plant frame -> frame of the link
                            Q = Rotation.from_quat([*b["q"][1:], b["q"][0]]).as_matrix(); c_ += [(row, (np.array(s) - [b["p"], *[[0, 0, 0]] * 3]) @ Q) for s in parts[b["organ"]]["blobs"]]
                        if "surf" in b and b["surf"][0]:
                            m = len(b["surf"][0]); self.pl[e, u, k:k + m] = row; self.pp[e, u, k:k + m] = torch.tensor(b["surf"][0]); self.pn[e, u, k:k + m], self.area[e, u, k:k + m] = smooth(b); k += m; self.has[e, u] = True
            sh.append(a_); st.append(b_); bl.append(c_)
        nS, nT = max(map(len, sh)), max(map(len, st)); V = len(sh[0][0][2]); self.sl, self.so, self.sv = torch.zeros(E, nS, dtype=torch.long), torch.full((E, nS), -2), torch.zeros(E, nS, V, 3); self.tl, self.to, self.tr = torch.zeros(E, nT, dtype=torch.long), torch.full((E, nT), -2), torch.zeros(E, nT, 7)
        self.el = torch.zeros(E, max(1, *map(len, bl)), dtype=torch.long); self.ev = torch.zeros(*self.el.shape, 4, 3); self.ev[:, :, 0, 2] = -100; self.ev[:, :, 1:] = 1e-3 * torch.eye(3)       # empty places: a crumb far below
        for e in range(E):
            for i, (r, s) in enumerate(bl[e]):
                self.el[e, i], self.ev[e, i] = r, torch.tensor(s)
            for i, (r, u, s) in enumerate(sh[e]):
                self.sl[e, i], self.so[e, i], self.sv[e, i] = r, u, torch.tensor(s)
            for i, (r, u, s) in enumerate(st[e]):
                self.tl[e, i], self.to[e, i], self.tr[e, i] = r, u, torch.tensor(s)
        for k in ("has", "pl", "pp", "pn", "area", "sl", "so", "sv", "tl", "to", "tr", "el", "ev"):
            setattr(self, k, getattr(self, k).to(dev))
        self.F = torch.tensor(SHELL_F, device=dev); self.BF = torch.tensor(BOX_F, device=dev); self.boxes = []; sg = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32)
        self.quads = torch.tensor(quads, dtype=torch.float32, device=dev)[None] + origins[:, None, None] if len(quads) else None       # fixed surfaces (E, Q, 4, 3), world
        self.side = torch.tensor(grow(np.concatenate(side)), dtype=torch.float32, device=dev)[:, self.F].flatten(0, 1)[None] + origins[:, None, None] if len(side) else None        # leaves of the neighbour plants (E, S, 3, 3), world
        segs, blobs = side_parts if side_parts is not None else ((), ()); at = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)      # stalks (S, 7) and ellipsoids (B, 4, 3) of the neighbour plants, environment frame
        self.ss = (at(segs)[None, :, :6].unflatten(-1, (2, 3)) + origins[:, None, None], at(segs)[None, :, 6:].expand(E, -1, -1)) if len(segs) else None; self.sb = (at(blobs)[None, :, 0] + origins[:, None], at(blobs)[None, :, 1:].expand(E, -1, -1, -1)) if len(blobs) else None
        for art, bx in self.tools:
            for body, l in bx.items():
                i = art.find_bodies(body)[0][0]; self.boxes.append((art, i, torch.stack([torch.tensor(c) + sg * torch.tensor(h) for c, h in l]).to(dev)))

    def _tris(self, cam_p, cam_q, unit, tools):
        """All occluding triangles in the camera frame (E, T, 3, 3), their owners (E, T; -1 = something fixed or a hand) and their links."""
        P = self.P; R = torch.cat([P.X.reshape(-1, 7), P.rest.get_transforms()]); self.R = R; inv = torch.cat([-cam_q[:, :3], cam_q[:, 3:]], -1); E = len(cam_p); row = torch.arange(E, device=cam_p.device)[:, None]
        def cam(x, point=True):                                                  # world -> camera, any shape (E, ..., 3); point=False: a direction
            q = inv.view(E, *[1] * (x.dim() - 2), 4).expand(*x.shape[:-1], 4); return quat_rot(q, x - cam_p.view(E, *[1] * (x.dim() - 2), 3) if point else x)
        T = R[self.sl]; v = cam(T[:, :, None, :3] + quat_rot(T[:, :, None, 3:].expand(-1, -1, self.sv.shape[2], -1), self.sv)); tri = [v[:, :, self.F].flatten(1, 2)]; own = [self.so[:, :, None].expand(-1, -1, len(self.F)).flatten(1)]; lk = [self.sl[:, :, None].expand(-1, -1, len(self.F)).flatten(1)]
        T = R[self.tl]; a, b = (cam(T[..., :3] + quat_rot(T[..., 3:], self.tr[..., k:k + 3])) for k in (0, 3)); r = self.tr[..., 6:]; o = self.to; l = self.tl
        if self.ss is not None:
            v = cam(self.ss[0]); a, b, r = torch.cat([a, v[:, :, 0]], 1), torch.cat([b, v[:, :, 1]], 1), torch.cat([r, self.ss[1]], 1); fix = torch.full((E, v.shape[1]), -1, device=cam_p.device); o, l = torch.cat([o, fix], 1), torch.cat([l, fix], 1)
        s = torch.cross(b - a, .5 * (a + b), dim=-1); s = s / s.norm(dim=-1, keepdim=True).clamp(min=1e-9) * r; tri.append(torch.stack([torch.stack([a - s, b - s, b + s], 2), torch.stack([a - s, b + s, a + s], 2)], 2).flatten(1, 2)); own.append(o[:, :, None].expand(-1, -1, 2).flatten(1)); lk.append(l[:, :, None].expand(-1, -1, 2).flatten(1))
        if self.quads is not None:
            v = cam(self.quads); tri.append(torch.stack([v[:, :, [0, 1, 2]], v[:, :, [0, 2, 3]]], 2).flatten(1, 2)); own.append(torch.full((E, 2 * v.shape[1]), -1, device=cam_p.device))
        if self.side is not None:
            tri.append(cam(self.side)); own.append(torch.full(self.side.shape[:2], -1, device=cam_p.device))
        for art, i, c in self.boxes if tools else ():
            p, q = art.data.body_pos_w[:, i], art.data.body_quat_w[:, i][:, [1, 2, 3, 0]]; v = cam(p[:, None, None] + quat_rot(q[:, None, None].expand(-1, *c.shape[:2], -1), c[None].expand(E, -1, -1, -1))); tri.append(v[:, :, self.BF].flatten(1, 2)); own.append(torch.full((E, len(c) * len(self.BF)), -1, device=cam_p.device))
        lk = torch.cat(lk, 1); own = torch.cat(own, 1); return cam, torch.cat(tri, 1), own, torch.cat([lk, torch.full((E, own.shape[1] - lk.shape[1]), -1, device=lk.device)], 1)

    def _balls(self, cam):
        """Ellipsoids in the camera frame: centres (E, B, 3) and half axes (E, B, 3, 3)."""
        T = self.R[self.el]; c = cam(T[..., :3] + quat_rot(T[..., 3:], self.ev[:, :, 0])); A = cam(quat_rot(T[:, :, None, 3:].expand(-1, -1, 3, -1), self.ev[:, :, 1:]), False)
        return (c, A) if self.sb is None else (torch.cat([c, cam(self.sb[0])], 1), torch.cat([A, cam(self.sb[1], False)], 1))

    def blockers(self, cam_p, cam_q, unit, tan_h, tan_v):
        """Share of the blade that each unit alone hides (E, U); hands, fixed leaves, fruits and flowers are left out."""
        out = torch.zeros(len(unit), self.P.U, device=unit.device); T = self._tris(cam_p, cam_q, unit, False); keep = T[2]
        for u in range(self.P.U):
            sel = (keep == u).any(0)
            if sel.any():
                out[:, u] = 1 - self._see((T[0], T[1][:, sel], torch.where(keep[:, sel] == u, u, -2), T[3][:, sel]), cam_q, unit, tan_h, tan_v, cull=False)[3][1].float().mean(1)
        return out

    def __call__(self, cam_p, cam_q, unit, tan_h, tan_v, tools=True, points=False):
        """cam_q: (x y z w) of a frame with X forward and Z up. unit: (E,) index of an old leaf. Returns share, visible area, full area (E,)."""
        T = self._tris(cam_p, cam_q, unit, tools); out = self._see(T, cam_q, unit, tan_h, tan_v, self._balls(T[0])); return out if points else out[:3]

    @staticmethod
    def _pick(mask):
        """Numbers of the marked triangles, as many columns as the environment with the most of them needs (the others are filled up with unmarked ones)."""
        return mask.to(torch.uint8).topk(max(int(mask.sum(1).max()), 1), 1, sorted=False).indices

    @staticmethod
    def _before(tri, p, seen):
        """Triangles that can hide a point which lies in the image: their outline overlaps the rectangle around these points, and they are not behind all of them. Leaves about 6 % of them (plant_08, at most 10 %)."""
        uv = p[..., 1:] / p[..., :1].clamp(min=.01); lo, hi = torch.where(seen[..., None], uv, 1e3).amin(1), torch.where(seen[..., None], uv, -1e3).amax(1); far = torch.where(seen, p[..., 0], 0.0).amax(1); x = tri[..., 0]; q = tri[..., 1:] / x[..., None].clamp(min=1e-3)
        return (((q.amax(2) >= lo[:, None]) & (q.amin(2) <= hi[:, None])).all(-1) | (x.amin(-1) < 2e-3)) & (x.amax(-1) > 0) & (x.amin(-1) < far[:, None])

    @staticmethod
    def _hit(tri, k, p, front, ok):
        """Which of the triangles k (E, K) of tri lie in front of which points (E, K, N); ok (E, T): triangles that count."""
        v0, v1, v2 = tri.gather(1, k[..., None, None].expand(-1, -1, 3, 3)).unbind(2); M = torch.stack([torch.cross(v1, v2, dim=-1), torch.cross(v2, v0, dim=-1), torch.cross(v0, v1, dim=-1)], 2); det = (v0 * M[:, :, 0]).sum(-1); good = (det.abs() > 1e-12) & ok.gather(1, k); b = torch.einsum("etkc,enc->etkn", M / torch.where(good, det, 1.0)[..., None, None], p); return (b.amin(2) >= -1e-5) & (b.sum(2) > front[:, None]) & good[..., None]

    def _see(self, tris, cam_q, unit, tan_h, tan_v, balls=None, cull=True):
        cam, tri, own, lk = tris; E = len(unit); r = torch.arange(E, device=unit.device); T = self.R[self.pl[r, unit]]; p = cam(T[..., :3] + quat_rot(T[..., 3:], self.pp[r, unit])); inv = torch.cat([-cam_q[:, :3], cam_q[:, 3:]], -1); n = quat_rot(inv[:, None].expand(-1, N_SURF, -1), quat_rot(T[..., 3:], self.pn[r, unit])); dist = p.norm(dim=-1); z = p[..., 0]
        w = (n * p).sum(-1).abs() / dist * (dist / z.clamp(min=.01)) ** 3 / dist ** 2 * self.area[r, unit]; w = torch.where(z > .01, w, 0.0); seen = (z > .01) & (p[..., 1].abs() < tan_h * z) & (p[..., 2].abs() < tan_v * z)
        front = 1 / (1 - self.tol / dist.clamp(min=2 * self.tol)); pl = self.pl[r, unit]; me = own == unit[:, None]; k = self._pick(me); bare = ~(self._hit(tri, k, p, front, me) & (lk.gather(1, k)[..., None] != pl[:, None])).any(1); other = (own != -2) & ~me; k = self._pick(self._before(tri, p, seen) & other if cull else other)
        free = torch.cat([~self._hit(tri[j], k[j], p[j], front[j], other[j]).any(1) for j in (slice(i, i + self.chunk) for i in range(0, E, self.chunk))])
        if balls is not None:                                                    # view ray t * p, t = 0 .. 1, against |A (t p - c)| = 1
            c, A = balls; A = A / (A * A).sum(-1, keepdim=True); o = -torch.einsum("ebkc,ebc->ebk", A, c); d = torch.einsum("ebkc,enc->ebnk", A, p); a = (d * d).sum(-1); b = torch.einsum("ebnk,ebk->ebn", d, o); D = b * b - a * ((o * o).sum(-1) - 1)[..., None]; q = D.clamp(min=0).sqrt(); free &= ~((D > 0) & (q > b) & ((-b - q) * front[:, None] < a)).any(1)
        w = w * bare; full = w.sum(-1).clamp(min=1e-9); vis = (w * (seen & free)).sum(-1); return vis / full, vis, full, (seen, free, p)
