"""Does a hand reach into a fruit that is only a picture? Geometric answer on the GPU, no contact needed.

  touch = FruitTouch(plants, hands, side, origins, cls)      hands = [(isaaclab Articulation, {body: [(centre, half size), ...]}, [(body, centre, radius, length), ...]), ...]: boxes, and cylinders along X (wrist)
  depth = touch()                                            (E, F, H) in m: how far fruit F would have to move to get clear of hand H, 0 = no overlap

Fruits are ellipsoids (organ_physics.plant_parts, 98 % of the mesh points within 2.3 mm, all within 3.6 mm). Those of the plants stand first, in the order of `names[e]`, then the ones of the neighbour plants
(`side`, (n, 4, 3), environment frame). Simulated fruits are left out: PhysX keeps the hand outside of them and pulling them off is counted by their attachment.
Depth of two convex bodies = smallest overlap of their shadows over all directions. Tested here: the axes of the box, the direction from its nearest point to the middle of the fruit and the normal
of the ellipsoid there. That can only be too large, on random poses by .08 mm on average and 2.7 mm at most (tests/test_reward.py, part touch).
"""
from __future__ import annotations

import numpy as np
import torch

from .organ_view import quat_rot
from .visibility import asset_parts


def overlap(c, A, h, r):
    """c (..., 3), A (..., 3, 3): centre and half axes (rows) of ellipsoids in the frame of the part; h (..., 3) half size, r (...) radius: box (r = 0), or cylinder along X (h = length / 2, 0, 0). Depth, negative = gap."""
    q = c.clamp(-h, h); e = (c - q)[..., 1:]; q = torch.cat([q[..., :1], q[..., 1:] + e * (r[..., None] / e.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)], -1); d = q - c; a2 = (A * A).sum(-1)
    g = torch.einsum("...k,...kc->...c", torch.einsum("...kc,...c->...k", A, d) / a2 ** 2, A); n = torch.stack([d, g], -2); ln = n.norm(dim=-1, keepdim=True); n = torch.where(ln > 1e-9, n / ln.clamp(min=1e-9), torch.eye(3, device=c.device)[0]); n = torch.cat([n, torch.eye(3, device=c.device).expand(*c.shape[:-1], 3, 3)], -2)
    return (torch.einsum("...kc,...nc->...nk", A, n).norm(dim=-1) + torch.einsum("...nc,...c->...n", n.abs(), h) + r[..., None] * n[..., 1:].norm(dim=-1) - torch.einsum("...nc,...c->...n", n, c).abs()).amin(-1)


class FruitTouch:
    def __init__(self, plants, hands, side=(), origins=None, cls=("ripe_fruit", "turning_fruit", "unripe_fruit")):
        P = plants; dev, E = P.device, P.E; self.P, self.H = P, len(hands); rest = {(int(e), int(p)): i for i, (e, p) in enumerate(zip(P.r_env.tolist(), P.r_plant.tolist()))}; own = []
        for v in P.variants:
            own.append([(p, f"plant_{p}/{n}", x["blobs"][0]) for p, pa in enumerate(v) for moving in [{b["organ"] for a in pa.organs for b in a["bodies"]}] for n, x in asset_parts(pa).items() if x["cls"] in cls and n not in moving])
        M, S = max(map(len, own)), len(side); self.names = [[o[1] for o in own[k]] + [""] * (M - len(own[k])) + [f"neighbour_{i}" for i in range(S)] for k in P.asset_of]; self.row = torch.zeros(E, M, dtype=torch.long, device=dev); V = torch.zeros(E, M, 4, 3); V[:, :, 0, 2] = -100; V[:, :, 1:] = 1e-3 * torch.eye(3)       # empty places: a crumb far below
        for e, k in enumerate(P.asset_of):
            for i, (p, _, b) in enumerate(own[k]):
                self.row[e, i], V[e, i] = rest[e, p], torch.tensor(b)
        self.V = V.to(dev); s = torch.tensor(np.asarray(side).reshape(-1, 4, 3), dtype=torch.float32, device=dev); self.fixed = (s[None, :, 0] + (origins[:, None] if origins is not None else 0), s[None, :, 1:].expand(E, -1, -1, -1)); self.F = M + S; self.bodies, Q = [], []
        for k, (art, boxes, rods) in enumerate(hands):
            names = list(dict.fromkeys([*boxes, *(r[0] for r in rods)])); n = sum(map(len, self.bodies and [b[1] for b in self.bodies])); self.bodies.append((art, [art.find_bodies(b)[0][0] for b in names]))
            for i, body in enumerate(names):
                Q += [(n + i, k, c, h, 0.0) for c, h in boxes.get(body, ())] + [(n + i, k, c, (ln / 2, 0, 0), rad) for b, c, rad, ln in rods if b == body]
        t = lambda i, d=torch.float32: torch.tensor([q[i] for q in Q], dtype=d, device=dev); self.body, self.hand, self.m, self.h, self.r = t(0, torch.long), t(1, torch.long), t(2).view(-1, 3), t(3).view(-1, 3), t(4)       # one row per box or cylinder

    def fruits(self):
        """Ellipsoids in the world: centres (E, F, 3), half axes (E, F, 3, 3)."""
        T = self.P.rest.get_transforms()[self.row]; c = T[..., :3] + quat_rot(T[..., 3:], self.V[:, :, 0]); A = quat_rot(T[:, :, None, 3:].expand(-1, -1, 3, -1), self.V[:, :, 1:]); return torch.cat([c, self.fixed[0]], 1), torch.cat([A, self.fixed[1]], 1)

    def __call__(self):
        E, F, N = self.P.E, self.F, len(self.r); out = torch.zeros(E, F, self.H, device=self.P.device)
        if not F * N:
            return out
        c, A = self.fruits(); p, q = (torch.cat([x(a.data)[:, i] for a, i in self.bodies], 1) for x in (lambda d: d.body_pos_w, lambda d: d.body_quat_w)); q = q[:, None, :, [1, 2, 3, 0]].expand(-1, F, -1, -1) * torch.tensor([-1., -1, -1, 1], device=c.device)
        x = quat_rot(q, c[:, :, None] - p[:, None]); B = quat_rot(q[:, :, :, None].expand(-1, -1, -1, 3, -1), A[:, :, None].expand(-1, -1, q.shape[2], -1, -1))         # everything in the frames of the bodies
        return out.scatter_reduce(2, self.hand.expand(E, F, N), overlap(x[:, :, self.body] - self.m, B[:, :, self.body], self.h.expand(E, F, N, 3), self.r.expand(E, F, N)), "amax")
