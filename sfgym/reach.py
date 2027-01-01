"""Which way into the plant is free for a hand? Geometry only, no simulation step. Used by plan_hidden.py.

  C = cloud(scene, e)                    everything around the hands in environment e as small balls: simulated petioles, blades, and what is only a picture (trusses, fruits, neighbour plants)
  c = path_cost(kind, gaps, poses, C)    how much of it the solid parts of a hand meet on the way through these poses
  L = reaches(scene, e, ...)             ways to the target petiole: closed on the way in, open just before it, close, bend it off, back out. The whole way is in the cost
  S = StalkTouch(env)                    is a hand inside the stalk of a fruit truss (or another petiole) that is only a picture?

Why the whole way: before 2026-12-26 only the hand at the petiole and up to 8 cm behind it was checked, and it went there with open fingers. In a dense crown the open fingers straddled the upright petioles
on the way in and tore them off (plant_13/old_leaf_50: first damage there in 51 of 64 tries), and the planner's cost said nothing about the result (plant_20: .2 for those that failed, .8 for those that worked).
"""
from __future__ import annotations

import numpy as np
import torch

from . import floating_gripper as FG
from .organ_view import quat_rot
from .organ_params import PARAMS
from .organ_physics import SHELL_F
from .visibility import asset_parts

BED_H, ROW = 0.98, 0.10                            # as in removal_env.py (not imported: that file needs a running simulator)
SOFT, HARD, BLADE, SIDE = 0, 1, 2, 3               # kinds of obstacles: petioles that give way, things that must not be touched (trusses, fruits, runners, crown), leaf blades, neighbour plants
FAR = .20                                          # m: a hand this far behind its place at the petiole is outside of the plant


def solid(kind, gap):
    """Solid parts of a hand in its tool frame (origin 103 mm in front of the palm), fingers `gap` apart: centres and half sizes (B, 3). The wrist cylinders count as square rods."""
    c, h = [], []
    for body, _, m, s, *_ in FG.boxes(kind):
        c.append([m[0] - FG.TOOL, m[1] + {"finger_l": gap / 2, "finger_r": -gap / 2}.get(body, 0), m[2]]); h.append(s)
    for _, m, r, ln in FG.WRIST:
        c.append([m[0] - FG.TOOL, m[1], m[2]]); h.append((ln / 2, .89 * r, .89 * r))
    return torch.tensor(c, dtype=torch.float32), torch.tensor(np.array(h), dtype=torch.float32)


def inside(X, c, h):
    """Depth of points X (..., 3) in the nearest of the boxes c, h (B, 3): positive inside, negative = distance outside."""
    q = (X[..., None, :] - c).abs() - h; return -(q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)).amin(-1)


def pictures(env, step=.005):
    """What the simulated plants have besides the simulated organs, plant frame, per plant variant: rows (plant, x, y, z, radius, class, arc length) and the names of the organs. Class 0: stalk of a truss or a fruit,
    1: petiole of a leaf, 2: runner, 3: fruit body (balls along its longest axis), 4: crown and stubs, 5: flower, bud, calyx."""
    out = []
    for v in env.plants.variants:
        rows, names = [], []
        for p, pa in enumerate(v):
            moving = {b["organ"] for a in pa.organs for b in a["bodies"]}
            for n, x in asset_parts(pa).items():
                if n in moving:
                    continue
                k = 0 if x["cls"] == "peduncle" or "fruit" in x["cls"] else 2 if x["cls"] in ("runner", "daughter_plant") else 1 if "leaf" in x["cls"] or "petiole" in x["cls"] and x["segs"] else 5 if x["cls"] in ("flower", "bud") else 4; s = 0.0
                for g in x["segs"]:
                    a, b = np.array(g[:3]), np.array(g[3:6]); L = np.linalg.norm(b - a); m = max(2, int(np.ceil(L / step)) + 1)
                    for w in np.linspace(0, 1, m):
                        rows.append([p, *(a + w * (b - a)), g[6], k, s + w * L]); names.append(n)
                    s += L
                for i, b in enumerate(x["blobs"]):
                    b = np.array(b); r = np.linalg.norm(b[1:], axis=1); j = int(r.argmax()); q = float(np.sort(r)[1]) if "fruit" in x["cls"] and i == 0 else float(r.min())
                    for w in (-1, 0, 1):
                        rows.append([p, *(b[0] + w * b[1 + j] / r[j] * max(r[j] - q, 0)), q, 3 if "fruit" in x["cls"] and i == 0 else 4 if k == 4 else 5, 0.0]); names.append(n)
        out.append((np.array(rows, dtype=np.float32).reshape(-1, 7), names))
    return out


class Cloud:
    """Balls (M, 3) with radius, kind, number of the organ, and how much it minds a push there: petioles share of their strength per m of push (see strain_of()), other things a fixed number in the same unit."""

    def __init__(self, x, r, kind, organ, stiff):
        self.x, self.r, self.kind, self.organ, self.stiff = x, r, kind, organ, stiff

    def near(self, c, d):
        k = (self.x - c).norm(dim=-1) < d; return Cloud(self.x[k], self.r[k], self.kind[k], self.organ[k], self.stiff[k])

    def only(self, *kinds):
        k = sum(self.kind == q for q in kinds) > 0; return Cloud(self.x[k], self.r[k], self.kind[k], self.organ[k], self.stiff[k])


def strain_of(s, r):
    """Load ratio at the attachment of a fresh petiole of radius r (m) per m of push at the distance s from it: beam, moment 3 E I / s^2 * push, against the strength of .060 N m of an average attachment (organ_params.py).
    2 cm from the crown 4 mm are too much, 5 cm from it 30 mm are fine. With a fixed cost for every petiole (2026-12-26, first version) the fingers opened between the petioles at the crown: plant_20/old_leaf_50 came
    off in 249 of 256 tries, and in 187 of them a fresh leaf was hurt by them."""
    return 3 * PARAMS["leaf"].E * np.pi / 4 * r ** 4 / ((s + .004) ** 2 + 3 * PARAMS["leaf"].E * np.pi / 4 * r ** 4 * s / PARAMS["leaf"].k_root) / PARAMS["leaf"].m_peel.nom


RISK = dict(base=-4.01, met_in=1.83, met_swing=1.81, load_in=3.37, load_swing=4.52)
CHANCE = dict(off=(3.47, .61), unhurt=(3.1, .39, 5.23), side=.3, pads=1.0, hard=15.0)      # logistic: the leaf comes off = off[0] - off[1] * own leaflets; no fresh leaf hurt = unhurt[0] - unhurt[1] * risk + unhurt[2] * sin(pitch)
WAY_IN, SWING = range(0, 8), range(8, 11)          # poses of way(): up to the closed grasp, bending the leaf off


def risk(d_in, d_swing, C, k):
    """-log of the chance that the hand hurts none of the petioles C[k] (N,). d (N, M): how deep every ball is in the hand on the way in and during the swing. Logistic regression (RISK) on what really happened to every
    fresh leaf in 256 runs each on plant_20 and plant_13 (old_leaf_50, 2026-12-26; 7600 leaves, 900 hurt by the robot): is the petiole met (within 4 mm), and which share of its strength would the push take. Fitted on one
    plant and tried on the other it ranks the ways with an area under the curve of .81 and .90. The cost by feeling that was here before had .70 and .26, worse than chance: it counted the blades, which do not matter."""
    o, s = C.organ[k], C.stiff[k]; met = lambda d: per_organ(((d[:, k] + .004) / .004).clamp(0, 1), o); load = lambda d: per_organ((d[:, k].clamp(min=0) * s).clamp(max=.5), o); f = torch.nn.functional.softplus; b = RISK["base"]
    return (f(b + RISK["met_in"] * met(d_in) + RISK["met_swing"] * met(d_swing) + RISK["load_in"] * load(d_in) + RISK["load_swing"] * load(d_swing)) - f(torch.tensor(b))).sum(-1)


def push_cost(w, C, k):
    """Cost of pushes w (N, M) in m against the balls C[k] that give way: a little for meeting an organ at all, more where it comes near its strength (N,)."""
    a, b = per_organ((w[:, k] / .010).clamp(max=1), C.organ[k]), per_organ(w[:, k] * C.stiff[k], C.organ[k]); return (.15 * a + 1.5 * (b - .15).clamp(0, 1.4)).sum(-1)


def cloud(sc, e, step=.005, target=False):
    """Surroundings of the hands in environment e, environment frame. target: with the target petiole (it is left out for the hand that takes it)."""
    env = sc.env; P, dev, o = env.plants, env.device, env.scene.env_origins[e]; X, R, K, O, S = [], [], [], [], []

    def add(x, r, kind, organ, stiff):
        n = len(x); f = lambda v, t=torch.float32: v.to(dev, t) if torch.is_tensor(v) else torch.full((n,), v, dtype=t, device=dev); X.append(x.to(dev, torch.float32)); R.append(f(r)); K.append(f(kind, torch.long)); O.append(f(organ, torch.long)); S.append(f(stiff))

    for u in range(P.U):
        ok = sc.ok[e, u]
        if not ok.any() or (u == int(sc.t[e]) and not target):
            continue
        a, b = sc.a[e, u][ok], sc.b[e, u][ok]; ln = (b - a).norm(dim=-1); m = max(2, int(torch.ceil(ln.max() / step)) + 1); w = torch.linspace(0, 1, m, device=dev); s0 = torch.cumsum(ln, 0) - ln; s = (s0[:, None] + ln[:, None] * w).flatten(); k = SOFT if P.unit_cls[e][u] in ("leaf", "old_leaf") else HARD; add((a[:, None] + (b - a)[:, None] * w[:, None]).flatten(0, 1), sc.r[e, u][ok][:, None].expand(-1, m).flatten(), k, u, strain_of(s, sc.r[e, u][ok][:, None].expand(-1, m).flatten()) if k == SOFT else 1.0)
    if not hasattr(env, "_pictures"):
        env._pictures = [(torch.tensor(x), n) for x, n in pictures(env)]
    x, names = env._pictures[P.asset_of[e]]; T = P.rest.get_transforms().cpu(); uid = {n: i for i, n in enumerate(dict.fromkeys(names))}; ids = torch.tensor([uid[n] for n in names]) if names else torch.zeros(0, dtype=torch.long)
    for i, (q, p) in enumerate(zip(P.r_env.tolist(), P.r_plant.tolist())):
        if q == e and len(x):
            k = (x[:, 0] == p) & (x[:, 5] < 5); y = x[k]; c = y[:, 5]; add(T[i, :3] + quat_rot(T[i, 3:].expand(len(y), 4), y[:, 1:4]) - o.cpu(), y[:, 4], torch.where(c == 1, SOFT, HARD), 1000 + 1000 * p + ids[k], torch.where(c == 1, strain_of(y[:, 6], y[:, 4]), 1.0))
    s, b = env.side_parts                                                        # neighbour plants: stalks and flowers, then their fruits
    if len(s):
        s = torch.tensor(np.asarray(s), dtype=torch.float32); w = torch.linspace(0, 1, 6)[:, None]; y = (s[:, None, :3] + (s[:, 3:6] - s[:, :3])[:, None] * w); add(y.flatten(0, 1), s[:, 6:].expand(-1, 6).flatten(), SIDE, 5000 + torch.arange(len(s))[:, None].expand(-1, 6).flatten(), 40.0)
    if len(env.side_fruit):
        f = torch.tensor(np.asarray(env.side_fruit), dtype=torch.float32); add(f[:, 0], f[:, 1:].norm(dim=-1).amin(1) * 1.1, HARD, 7000 + torch.arange(len(f)), 1.0)
    V = sc.leaf.shape[2]; own = sc.leaf_own[e]; k = own != int(sc.t[e]); y = sc.leaf[e][k]; add(y.flatten(0, 1), .002, BLADE, 9000 + torch.arange(len(y))[:, None].expand(-1, V).flatten(), 8.0)
    return Cloud(*map(torch.cat, (X, R, K, O, S)))


def own_leaf(sc, e, step=.004):
    """The target itself, petiole and the whole surface of its leaflets: a hand that runs into it before it closes pushes it away. That was the usual reason for an empty hand on plant_13/old_leaf_50: 13 of 14 lost grasps
    were within 2.5 cm of the blade, whose side leaflets reach back along the petiole."""
    t, dev = int(sc.t[e]), sc.env.device; ok = sc.ok[e, t]; a, b = sc.a[e, t][ok], sc.b[e, t][ok]; m = max(2, int((b - a).norm(dim=-1).max() / step) + 1); w = torch.linspace(0, 1, m, device=dev)[:, None]; x = [(a[:, None] + (b - a)[:, None] * w).flatten(0, 1)]; k = torch.nonzero(sc.leaf_own[e] == t)[:, 0]; T = sc.leaf[e][k][:, torch.tensor(SHELL_F, device=dev)]        # leaflets, triangles, corners
    w = torch.tensor([[i, j, 6 - i - j] for i in range(7) for j in range(7 - i)], device=dev) / 6; x.append(torch.einsum("pk,ltkc->ltpc", w, T).flatten(0, 2)); n = [len(v) for v in x]; f = lambda p, q, d=torch.float32: torch.cat([torch.full((n[0],), p, dtype=d, device=dev), torch.full((n[1],), q, dtype=d, device=dev)]); organ = f(0, 1, torch.long); organ[n[0]:] += torch.arange(len(k), device=dev).repeat_interleave(n[1] // max(len(k), 1)); return Cloud(torch.cat(x), f(.0015, .004), f(HARD, HARD, torch.long), organ, f(1.0, 1.0))


def per_organ(d, organ):
    """Largest value of each organ: d (..., M) -> (..., organs)."""
    _, i = torch.unique(organ, return_inverse=True); n = int(i.max()) + 1 if len(i) else 1; return torch.zeros(*d.shape[:-1], n, device=d.device).scatter_reduce(-1, i.expand_as(d), d, "amax")


def bed_depth(p):
    """Depth of points (..., 3) inside the substrate, the gutter lip or the wall."""
    y, z = p[..., 1], p[..., 2]; soil = torch.where(y.abs() < ROW + .044, BED_H + .003 - z, -1.0); lip = torch.where((y.abs() - ROW - .0525).abs() < .013, BED_H + .026 - z, -1.0); return torch.maximum(soil, lip).clamp(min=0)


def corners(kind, gap):
    """Corners of the solid parts (for the bed)."""
    c, h = solid(kind, gap); s = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32); return (c[:, None] + s * h[:, None]).flatten(0, 1)


def tool_cost(kind, gaps, off, X, C, weight, soft=1.0):
    """X (N, M, 3): the balls of cloud C in the tool frame of N grasps; off (N, K, 3): the hand is there relative to the grasp, in the same frame, with the fingers gaps[k] apart.
    Returns risk() of the petioles (N,) and the cost of the rest (N,): every organ counts once, with the pose where the hand is deepest in it."""
    N, K = off.shape[:2]; cost, petioles = torch.zeros(N, device=X.device), torch.zeros(N, device=X.device); part = [torch.full((N, X.shape[1]), -1.0, device=X.device) for _ in range(2)]; parts = {g: tuple(v.to(X.device) for v in solid(kind, g)) for g in set(gaps)}; worst = torch.full((N, X.shape[1]), -1.0, device=X.device)
    for k in range(K):
        d = inside(X - off[:, k, None], *parts[gaps[k]]) + C.r; worst = torch.maximum(worst, torch.where(d > -.004, (d + .004) * weight[k], -1.0))
        if k in WAY_IN or k in SWING:
            i = int(k in SWING); part[i] = torch.maximum(part[i], d)
    w = worst.clamp(min=0); s = C.kind == SIDE; h = C.kind == HARD; p = C.kind == SOFT
    if p.any():
        petioles += risk(*part, C, p)
    if s.any():
        cost += soft * push_cost(w, C, s)
    if h.any():
        cost += CHANCE["hard"] * per_organ(((w[:, h] - .003) / .006).clamp(0, 1.5), C.organ[h]).sum(-1)
    return petioles, cost


def path_cost(kind, gaps, p, R, C, weight=None, soft=0.0, chunk=256):
    """The same for free paths: p (N, K, 3), R (N, K, 3, 3), gaps[k]. soft = 0: petioles and blades do not count (a holder is meant to push them). Bed included."""
    out = []; w = weight or [1.0] * p.shape[1]; bed = {g: corners(kind, g).to(p.device) for g in set(gaps)}
    for i in range(0, len(p), chunk):
        a, Q = p[i:i + chunk], R[i:i + chunk]; c = torch.zeros(len(a), device=p.device); worst = torch.full((len(a), len(C.x)), -1.0, device=p.device)
        for k in range(p.shape[1]):
            x = torch.einsum("nmi,nij->nmj", C.x[None] - a[:, k, None], Q[:, k]); d = inside(x, *(v.to(p.device) for v in solid(kind, gaps[k]))) + C.r; worst = torch.maximum(worst, torch.where(d > -.004, (d + .004) * w[k], -1.0)); c += 60 * w[k] * bed_depth(a[:, k, None] + torch.einsum("nij,mj->nmi", Q[:, k], bed[gaps[k]])).amax(-1) / .01
        q = worst.clamp(min=0); h = C.kind == HARD; s = ~h
        if h.any():
            c += 4 * per_organ(((q[:, h] - .003) / .006).clamp(0, 1.5), C.organ[h]).sum(-1)
        if soft and s.any():
            c += soft * push_cost(q, C, s)
        out.append(c)
    return torch.cat(out)


def arc(c, u, angle, k, short=.05):
    """Way of the hand while it bends the leaf off, relative to where it closed: on a circle around the attachment. c (..., 3): from the attachment to the petiole in the hand, u: direction of the bend, k: 0..1 of `angle`.
    On a straight line the petiole would be stretched: it slides through the fingers (they hold about 6 N, a straight pull needs 8 N) before the bending moment is high enough. Held at both ends the moment at the base is
    6 E I / s^2 * way; with E = 297 MPa, 2.6 mm and .022 to .050 N m (organ_params.py) the angle has to be 5 to 18 times s in m, if the petiole can turn in the hand twice as much. The radius shrinks a little, because the
    bent petiole is shorter."""
    xp = np if isinstance(c, np.ndarray) else torch; n = lambda v: v / xp.sqrt((v * v).sum(-1, keepdims=True) + 1e-12); e = n(c); u = n(u - e * (u * e).sum(-1, keepdims=True)); t = angle[..., None] * k; r = xp.sqrt((c * c).sum(-1, keepdims=True)) * (1 - short * k); return (e * xp.cos(t) + u * xp.sin(t)) * r - c


def way(r, swing):
    """The hand on its way, relative to the grasp and in the tool frame: offsets, opening ("c" closed, "o" open), weight in the cost. r: dict of tensors (N,). swing: three offsets of arc() in the tool frame, each (N, 3)."""
    z = torch.zeros_like(r["oy"]); v = lambda x, y=z, t=z: torch.stack([z + x, z + y, z + t], -1); oy, oz, b = (r[k] for k in ("oy", "oz", "back")); back = lambda x: swing[-1] + v(-x)
    off = [v(-.17, oy, oz), v(-.13, oy, oz), v(-.09, oy, oz), v(-b - .02, .5 * oy, .5 * oz), v(-b), v(-b), v(-.5 * b), v(0), *swing, back(.06), back(.12)]
    return torch.stack(off, 1), ["c"] * 5 + ["o"] * 3 + ["c"] * 5, [.35, .5, .7, 1.0, 1.0, 1.0, 1.1, 1.2, 1.0, .9, .8, .6, .4]


def reaches(sc, e, n=3000, seed=0, holder=None, kind="slim", s=(.022, .10), keep=12, C=None, better=2):
    """Ways to the target petiole of environment e, best first, all different: list of dicts with floats and lists in the environment frame. holder: points (M, 3) on the other hand. n random ones, then the best are
    varied `better` times. The cost is -log of the chance of success as far as geometry tells (CHANCE), plus what must not be: bed, holder, trusses, fruits, a second petiole between the pads. CHANCE comes from 256 runs each
    on five leaves (plants 13, 20, 1, 8, 7; 2026-12-26), fitted on four and tried on the fifth: "comes off" area under the curve .77 .99 .50 .82 .89, "unhurt" .85 .83 .61 .94 .77. .50 and .61 are plant_01/old_leaf_51 under
    the crown, where the geometry says little. A hand that comes in flat hurts far less than one from above, which has to pass the whole crown of petioles; whether it meets blades does not matter."""
    env, dev = sc.env, sc.env.device; g = torch.Generator(device=dev).manual_seed(seed); C = C or cloud(sc, e); L = float((sc.b - sc.a)[e, sc.t[e]].norm(dim=-1)[sc.ok[e, sc.t[e]]].sum()); top = max(min(s[1], L - .015), s[0] + .004); near = C.near(_on_target(sc, e, torch.tensor([.05], device=dev))[0][0], .33); me = own_leaf(sc, e); soft = near.kind == SOFT; base = sc.crown[e, sc.t[e]]; cl = corners(kind, 0.0).to(dev); levels = [.16, .23, .32, .45]
    lim = dict(s=(s[0], top), yaw=(-1.55, 1.55), pitch=(-1.45, .35), oy=(-.045, .045), oz=(-.03, .045), back=(.020, .048), open=(-.49, 3.49), turn=(-np.pi, np.pi), swing=(9, 26), ins=(-.008, .006)); U = lambda m: {k: a + (b - a) * torch.rand(m, device=dev, generator=g) for k, (a, b) in lim.items()}

    def judge(v):
        """Cost of the ways v (dict of N numbers each) and what belongs to them."""
        n = len(v["s"]); q, d = _on_target(sc, e, v["s"]); d = d * torch.where(d[..., 2:] < 0, -1.0, 1.0); cp = torch.cos(v["pitch"]); x = torch.stack([-torch.sin(v["yaw"]) * cp, torch.cos(v["yaw"]) * cp, torch.sin(v["pitch"])], -1); x = x - d * (x * d).sum(-1, keepdim=True); ln = x.norm(dim=-1); x = x / ln[:, None].clamp(min=1e-6); y = torch.cross(d, x, dim=-1); R = torch.stack([x, y, d], -1); lv = v["open"].round().long()
        r = dict(s=v["s"], oy=v["oy"], oz=v["oz"], back=v["back"], open=torch.tensor(levels, device=dev)[lv], side_x=-torch.cos(v["turn"]).abs(), side_y=torch.sin(v["turn"]), angle=(v["s"] * v["swing"]).clamp(.3, 1.8), ins=v["ins"]); p = q + x * v["ins"][:, None]; u = x * r["side_x"][:, None] + y * r["side_y"][:, None]; off, st, w = way(r, [torch.einsum("ni,nij->nj", arc(q - base, u, r["angle"], k), R) for k in (.33, .67, 1.0)])
        cost = aisle_side(p, x) + 2 * (.5 - ln).clamp(min=0)                     # turned out of the plane at right angles to the petiole: a bad guess
        for i, l in enumerate(levels):                                           # four openings, so that the hand can be put together once for each
            gap = 2 * FG.OPEN * l; gaps = [0.0 if q_ == "c" else gap for q_ in st]
            for j in torch.nonzero(lv == i)[:, 0].split(160):
                T = lambda c: torch.einsum("nmi,nij->nmj", c[None] - p[j, None], R[j]); X = T(near.x); a, c = tool_cost(kind, gaps, off[j], X, near, w, CHANCE["side"]); own = tool_cost(kind, gaps[:8], off[j, :8], T(me.x), me, w[:8])[1]; z = X[:, soft]; f, (o0, o1), (u0, u1, u2) = torch.nn.functional.softplus, CHANCE["off"], CHANCE["unhurt"]
                cost[j] += c + .4 * (-.002 - v["ins"][j]).clamp(min=0) / .001 + f(o1 * own.clamp(max=12) - o0) + f(u1 * a.clamp(max=12) - u0 - u2 * x[j, 2])            # -log of the chance that it comes off, and that nothing is hurt
                cost[j] += CHANCE["pads"] * per_organ(((z[..., 1].abs() < gap / 2 + .002) & (z[..., 2].abs() < .008) & (z[..., 0] > -.10) & (z[..., 0] < .017)).float(), near.organ[soft]).sum(-1)      # another petiole between the pads, or caught between them and the palm
                for k in range(off.shape[1]):
                    cost[j] += 60 * w[k] * bed_depth(p[j, None] + torch.einsum("nij,nmj->nmi", R[j], cl[None] + off[j, k, None])).amax(-1).sub(.003).clamp(min=0) / .01 + 15 * w[k] * bed_depth(p[j, None] + torch.einsum("nij,nmj->nmi", R[j], cl[None] + off[j, k, None])).amax(-1).clamp(max=.003) / .01      # finger tips may touch the loose substrate
                if holder is not None:
                    H = T(holder); worst = torch.stack([inside(H - off[j, k, None], *(q_.to(dev) for q_ in solid(kind, gaps[k]))).amax(-1) for k in range(off.shape[1])], 1).amax(1); cost[j] += 25 * (worst + .014).clamp(0, .02) / .014
        return cost, dict(r, x=x, p=p, R=R, q=q, d=d, base=base.expand(n, 3))

    v = U(n); cost, r = judge(v)
    for k in range(better):
        i = cost.topk(60, largest=False).indices.repeat(16); t = {q: (a[i] + (.10 if q != "open" else .15) / (k + 1) * (lim[q][1] - lim[q][0]) * torch.randn(len(i), device=dev, generator=g)) for q, a in v.items()}; t = {q: a.clamp(*lim[q]) if q != "turn" else a for q, a in t.items()}; c2, r2 = judge(t); cost = torch.cat([cost, c2]); v = {q: torch.cat([a, t[q]]) for q, a in v.items()}; r = {q: torch.cat([a, r2[q]]) for q, a in r.items()}
    out, i = [], cost.argsort()[:600]; F = {q: a[i].cpu().numpy().astype(float) for q, a in r.items()}; cost = cost[i].cpu().numpy()
    for k in range(len(i)):
        if len(out) < keep and all(F["x"][k] @ F["x"][o] < .97 or abs(F["s"][k] - F["s"][o]) > .010 or F["side_y"][k] * F["side_y"][o] < 0 for o in out):
            out.append(k)
    return [{**{q: float(a[k]) if a.ndim == 1 else a[k] for q, a in F.items() if q != "x"}, "cost": float(cost[k])} for k in out]


def aisle_side(p, x):
    """How far the wrist, 30 cm behind the tool point p (N, 3) of a hand that looks along x, is from where an arm in the aisle can have it: in front of the plants or above them (N,)."""
    w = p - x * .30; return 30 * (w[:, 1] - .02).clamp(min=0) + 6 * ((w[:, 1] > -.17) & (w[:, 2] < BED_H + .20)).float()


def _on_target(sc, e, s):
    """Point and direction of the target petiole of environment e at arc lengths s (N,)."""
    t = int(sc.t[e]); ok = sc.ok[e, t]; a, b = sc.a[e, t][ok], sc.b[e, t][ok]; ln = (b - a).norm(dim=-1); c = torch.cumsum(ln, 0); i = torch.searchsorted(c, s.contiguous()).clamp(max=len(ln) - 1); d = (b - a) / ln[:, None]; return a[i] + d[i] * (s - (c - ln)[i])[:, None], d[i]


class StalkTouch:
    """Depth of the middle line of pictured stalks inside the solid parts of the hands (E, M, H) in m, 0 = outside. A stalk that is only touched from the side gives way and does not count; one whose middle line is inside a
    finger, the palm or the wrist cannot exist. M: points 5 mm apart on the trusses and fruit stalks (`truss`) and on the petioles that are not simulated (`leaf`) of the simulated plants; names[e][m] = organ."""

    def __init__(self, env):
        P = env.plants; self.P, dev = P, env.device; tab = pictures(env); keep = [np.isin(x[:, 5], (0, 1)) for x, _ in tab]; M = max(1, max(int(k.sum()) for k in keep)); self.x = torch.zeros(P.E, M, 3); self.x[..., 2] = -100; row = torch.zeros(P.E, M, dtype=torch.long); self.truss = torch.zeros(P.E, M, dtype=torch.bool); self.names = [["" for _ in range(M)] for _ in range(P.E)]; rest = {(int(e), int(p)): i for i, (e, p) in enumerate(zip(P.r_env.tolist(), P.r_plant.tolist()))}
        for e in range(P.E):
            x, n = tab[P.asset_of[e]]; k = keep[P.asset_of[e]]; y = x[k]; m = len(y)
            if m:
                self.x[e, :m] = torch.tensor(y[:, 1:4]); row[e, :m] = torch.tensor([rest[e, int(p)] for p in y[:, 0]]); self.truss[e, :m] = torch.tensor(y[:, 5] == 0); self.names[e][:m] = [a for a, b in zip(n, k) if b]
        self.x, self.row, self.truss = self.x.to(dev), row.to(dev), self.truss.to(dev); self.parts = []
        for h, (art, boxes, rods) in enumerate(env.hands):
            for body in dict.fromkeys([*boxes, *(r[0] for r in rods)]):
                b = list(boxes.get(body, ())) + [(c, (ln / 2, .89 * r, .89 * r)) for q, c, r, ln in rods if q == body]; self.parts.append((h, art, art.find_bodies(body)[0][0], *(torch.tensor(np.array([z[i] for z in b]), dtype=torch.float32, device=dev) for i in (0, 1))))
        self.H = len(env.hands)

    def __call__(self):
        T = self.P.rest.get_transforms()[self.row]; w = T[..., :3] + quat_rot(T[..., 3:], self.x); out = torch.zeros(*w.shape[:2], self.H, device=w.device)
        for h, art, i, c, s in self.parts:
            p, q = art.data.body_pos_w[:, i], art.data.body_quat_w[:, i][:, [1, 2, 3, 0]] * torch.tensor([-1., -1, -1, 1], device=w.device); out[..., h] = torch.maximum(out[..., h], inside(quat_rot(q[:, None].expand(-1, w.shape[1], -1), w - p[:, None]), c, s))
        return out
