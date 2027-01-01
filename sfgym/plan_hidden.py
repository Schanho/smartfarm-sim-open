"""Scripted way to an old leaf in the middle of the plant: part or gather the fresh leaves, look, grasp, peel, let go. Used by tests/test_hidden.py and
demo_hidden.py. It reads the exact state of the simulation (privileged), so it is a teacher and a feasibility check, not something a robot can run.

  Teacher.search(mode)      finds a motion (plan) for one leaf: many ways of moving the fresh leaves, ways to the petiole for the best of them (reach.py), the whole job, then the best ones are varied
                            and judged on randomised plants
  Teacher.replay(plans)     runs plans after a reset and scores them
Modes: part = the closed wide hand pushes leaves aside, bunch = it takes 3 to 6 petioles and holds them aside, one = one hand alone, closed on its way in.
A plan holds key frames in the frame of the plant that carries the target. It is adapted to the plant in front of it: the holder is moved by the mean distance between the petioles it works on (`anchors`) and the places
where they were when the plan was made, the grasp follows the target petiole (place and direction). When the leaf is still on after the first pull, a second attempt follows from another direction (`again`).
All positions are in the environment frame. Tool position = point 103 mm in front of the palm (scripted.TOOL).
"""
from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from . import floating_gripper as FG, reach as RE
from .organ_view import quat_rot
from .hidden_list import all_targets, beside, sig, stored  # noqa: F401 (used by the scripts as plan_hidden.sig ...)
from .organ_physics import hidden_targets, seen_share
from .removal_env import BED_H, ROOT, ROW

TOOL = FG.TOOL


def rot_x(yaw, pitch, roll=0.0):
    """Tool frame that looks along +Y (to the bed) turned by yaw (left +), pitch (up +) and roll about its own axis. Angles in rad, tensors or floats."""
    dev = next((v.device for v in (yaw, pitch, roll) if torch.is_tensor(v)), "cpu"); yaw, pitch, roll = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (yaw, pitch, roll)); yaw, pitch, roll = torch.broadcast_tensors(yaw, pitch, roll); cp = torch.cos(pitch); x = torch.stack([-torch.sin(yaw) * cp, torch.cos(yaw) * cp, torch.sin(pitch)], -1); y = torch.stack([-torch.cos(yaw), -torch.sin(yaw), 0 * yaw], -1); z = torch.cross(x, y, dim=-1); c, s = torch.cos(roll)[..., None], torch.sin(roll)[..., None]; return torch.stack([x, y * c + z * s, z * c - y * s], -1)


def mat_quat(R):
    """(x y z w) of rotation matrices."""
    from isaaclab.utils.math import quat_from_matrix
    return quat_from_matrix(R)[..., [1, 2, 3, 0]]


def quat_mat(q):
    e = torch.eye(3, device=q.device); return torch.stack([quat_rot(q, e[i].expand(*q.shape[:-1], 3)) for i in range(3)], -1)


def hand_points(kind, gap, step=.007):
    """Points on the solid parts of a hand in its tool frame (origin 103 mm in front of the palm), fingers `gap` apart."""
    out = []
    for body, name, c, h, *_ in FG.boxes(kind):
        c = np.array(c, float); c[1] += {"finger_l": gap / 2, "finger_r": -gap / 2}.get(body, 0); g = [np.linspace(-x, x, max(2, int(np.ceil(2 * x / step)) + 1)) for x in h]; P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3); out.append((c + P[(np.abs(np.abs(P) - h) < 1e-9).any(1)]) - [TOOL, 0, 0])
    return torch.tensor(np.concatenate(out), dtype=torch.float32)


class Scene:
    """State of all stalks and blades, environment frame."""

    def __init__(self, env):
        P = env.plants; o = env.scene.env_origins; L = P.links(P.sl); d = torch.zeros_like(L[..., :3]); d[..., 0] = P.sv[..., 0]; self.env, self.E = env, env.num_envs; self.a = L[..., :3] - o[:, None, None]; self.b = self.a + quat_rot(L[..., 3:], d); self.r = P.sv[..., 1]; self.ok = P.sm & P.valid[..., None] & ~P.is_fruit[..., None] & ~P.detached[..., None]; self.crown = P.anchor_pos - o[:, None]; self.tip = P.tip_pos - o[:, None]; self.row, self.t = env.row, env.target.clone(); self.fresh = env.plants.class_mask("leaf"); self.fruit = P.grasp_pose[..., :3] - o[:, None]; self.fruit_ok = P.is_fruit & P.valid & ~P.detached; self.fruit_r = P.width / 2 * P.is_fruit if P.is_fruit.any() else None
        if not env.cfg.hidden:                                                   # other tasks: stalks only, enough for grasp()
            return
        V = env.vis; R = torch.cat([P.X.reshape(-1, 7), P.rest.get_transforms()]); T = R[V.pl[self.row, self.t]]; self.blade = T[..., :3] + quat_rot(T[..., 3:], V.pp[self.row, self.t]) - o[:, None]; T = R[V.sl]; self.leaf = T[:, :, None, :3] + quat_rot(T[:, :, None, 3:].expand(-1, -1, V.sv.shape[2], -1), V.sv) - o[:, None, None]; self.leaf_own = V.so

    def on_target(self, s, u=None):
        """Point and direction (away from the crown) of the target petiole, or of the stalks u (E,), at arc length s (E, K)."""
        P = self.env.plants; r, t = self.row, self.t if u is None else u; ln = P.sv[r, t, :, 0] * P.sm[r, t]; c = torch.cumsum(ln, 1); c0 = c - ln; i = torch.minimum((s[..., None] > c[:, None]).sum(-1), P.sm[r, t].sum(1, keepdim=True) - 1); a, b = self.a[r, t].gather(1, i[..., None].expand(-1, -1, 3)), self.b[r, t].gather(1, i[..., None].expand(-1, -1, 3)); d = (b - a) / (b - a).norm(dim=-1, keepdim=True).clamp(min=1e-6); return a + d * (s - c0.gather(1, i))[..., None], d

    def stalk_dist(self, pts, u_skip=None):
        """Smallest distance of points (E, K, M, 3) to every stalk (E, K, U); the target is left out."""
        out = []
        for e in range(self.E):
            a, d = self.a[e].reshape(-1, 3), (self.b[e] - self.a[e]).reshape(-1, 3); ok = self.ok[e].reshape(-1); l2 = (d * d).sum(-1).clamp(min=1e-10); D = pts[e].reshape(-1, 3)[:, None] - a; t = ((D * d).sum(-1) / l2).clamp(0, 1); x = (D - t[..., None] * d).norm(dim=-1) - self.r[e].reshape(-1); x = torch.where(ok, x, 1.0).view(*pts[e].shape[:2], *self.ok[e].shape).amin((1, 3)); x[:, self.t[e]] = 1.0; out.append(x)
        return torch.stack(out)


def bed_hit(p):
    """Depth of points (..., 3) inside the substrate, the gutter lip or the wall."""
    y, z = p[..., 1], p[..., 2]; soil = torch.where(y.abs() < ROW + .044, BED_H + .003 - z, -1.0); lip = torch.where((y.abs() - ROW - .0525).abs() < .013, BED_H + .026 - z, -1.0); return torch.maximum(soil, lip).clamp(min=0)


def _near(a, b, k=8192):
    """Distance of every point of a (N, 3) to the nearest point of b (M, 3), in pieces that need little memory."""
    return torch.cat([torch.cdist(x[None], b[None])[0].amin(1) for x in a.split(k)])


def camera_tool(cam_p, cam_R):
    """Pose of the tool point for a pose of the wrist camera."""
    a = math.radians(FG.CAM_PITCH); A = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]], device=cam_p.device); R = cam_R @ A.T; off = torch.tensor([TOOL - FG.CAM_POS[0], 0, -FG.CAM_POS[2]], device=cam_p.device); return cam_p + R @ off, R


def look(env, sc, n=64, holder=None, dist=(.20, .42), away=.03, seed=0, poses=None):
    """Best camera pose per environment: (tool position, tool rotation, share, all poses, all shares). holder: hand points of the other hand to keep away from."""
    g = torch.Generator(device=env.device).manual_seed(seed); E, dev = env.num_envs, env.device; U = lambda a, b, *s: a + (b - a) * torch.rand(*s, device=dev, generator=g); best = None; o = env.scene.env_origins
    if poses is None:
        c = sc.blade.mean(1); yaw, el, d = U(-.6, .6, n), U(.05, 1.0, n), U(*dist, n); poses = []
        for i in range(n):
            R = rot_x(yaw[i].cpu(), -el[i].cpu()).to(dev).expand(E, 3, 3); poses.append((c - R[:, :, 0] * d[i], R))
    S = []
    for cp, cR in poses:
        sh = env.vis(cp + o, mat_quat(cR), env.target, env.tan_h, env.tan_v, holder is not None)[0]; p, R = camera_tool(cp, cR); f = torch.tensor([[0, 0, 0], [-.05, 0, 0], [-.10, .04, 0], [-.10, -.04, 0], [-.10, 0, .07], [-.2, 0, 0]], device=dev); w = p[:, None] + (R[:, None] @ f[..., None])[..., 0]; bad = (w[..., 1] > -.20).any(1) | (bed_hit(w) > 0).any(1)
        if holder is not None:
            bad |= torch.cdist(w, holder).amin((1, 2)) < away + .02
        S.append(torch.where(bad, sh * 0 - .01, sh))
    S = torch.stack(S, 1); v, i = S.max(1); P = torch.stack([camera_tool(*p)[0] for p in poses], 1); Rs = torch.stack([camera_tool(*p)[1] for p in poses], 1); r = torch.arange(E, device=dev); return P[r, i], Rs[r, i], v, poses, S


def grasp(env, sc, holder=None, n=512, opening=.28, seed=0, s=(.035, .085), away=True):
    """Candidates sorted by quality (E, n): dict(p, R, s, side, cost). side: direction of the peeling motion in the plane of
    approach and closing axis (both at right angles to the petiole) with the most room, straight back if possible (away=False: rather sideways, which bends the attachment
    more than it pulls: old leaves in front of the gutter, runners)."""
    dev, E = env.device, env.num_envs; g = torch.Generator(device=dev).manual_seed(seed); U = lambda a, b: a + (b - a) * torch.rand(E, n, device=dev, generator=g); sg = U(*s); q, d = sc.on_target(sg); d = d * torch.where(d[..., 2:] < 0, -1.0, 1.0); x = rot_x(U(-1.3, 1.3), U(-1.25, .35))[..., 0]; x = x - d * (x * d).sum(-1, keepdim=True); ln = x.norm(dim=-1); x = x / ln[..., None].clamp(min=1e-6); y = torch.cross(d, x, dim=-1); R = torch.stack([x, y, d], -1); p = q + x * .003; kind = env.cfg.robot_kind or "slim"
    pts = hand_points(kind, opening * 2 * FG.OPEN).to(dev); cost = torch.zeros(E, n, device=dev); at = lambda off, pt: (p + off)[:, :, None] + torch.einsum("ekij,mj->ekmi", R, pt)
    for back, w in ((0.0, 1.0), (.035, .5), (.08, .25)):
        P = at(-x * back, pts); cost += w * ((.004 - sc.stalk_dist(P)).clamp(min=0, max=.012) / .004).sum(-1) + 60 * w * bed_hit(P).amax(-1) / .01
        if sc.fruit_r is not None:                                               # simulated fruits are in the way as well
            cost += w * torch.stack([((.004 + sc.fruit_r[:, u, None, None] - (P - sc.fruit[:, u, None, None]).norm(dim=-1)).clamp(min=0, max=.02) / .004).sum(-1) * (sc.fruit_ok[:, u] & (sc.t != u))[:, None] for u in range(sc.fruit.shape[1])]).sum(0)
        if holder is not None:
            for e in range(E):
                cost[e] += 20 * ((.012 - _near(P[e].reshape(-1, 3), holder[e]).view(n, -1).amin(1)).clamp(min=0) / .012)
    zone = torch.stack(torch.meshgrid(torch.linspace(-.016, .016, 4), torch.linspace(-.5, .5, 5) * opening * 2 * FG.OPEN, torch.linspace(-.006, .006, 3), indexing="ij"), -1).view(-1, 3).to(dev); cost += 3 * (sc.stalk_dist(at(0, zone)) < .004).sum(-1)                  # another petiole between the pads
    deep = torch.stack(torch.meshgrid(torch.linspace(-.085, -.02, 9), torch.linspace(-.5, .5, 5) * opening * 2 * FG.OPEN, torch.linspace(-.006, .006, 3), indexing="ij"), -1).view(-1, 3).to(dev); cost += 2 * (sc.stalk_dist(at(0, deep)) < .003).sum(-1)                 # caught between target and palm: it would be torn off as well
    dirs = torch.tensor([[-1.0, 0], [-.8, .6], [-.8, -.6], [-.4, .92], [-.4, -.92]] if away else [[-.3, .95], [-.3, -.95], [-.7, .7], [-.7, -.7], [-1.0, 0]], device=dev); room = torch.stack([((.006 - sc.stalk_dist(at((x * a + y * b) * .035, pts))).clamp(min=0, max=.02) / .006).sum(-1) + .1 * i for i, (a, b) in enumerate(dirs.tolist())], -1); room, k = room.min(-1); side = dirs[k]; cost += .5 * room + 2 * (.55 - ln).clamp(min=0) + 4 * (sg - .05).abs(); cost += 2 * (p[..., 1] - x[..., 1] * .2 > -.12).float()        # the wrist has to stay on the aisle side
    i = cost.argsort(1); G = lambda v: v.gather(1, i.view(E, n, *[1] * (v.dim() - 2)).expand_as(v)); return dict(p=G(p), R=G(R), s=G(sg), side=G(side), cost=G(cost))


def peel(p, R, side, start=None, t0=0.0, opening=.28, travel=1.2, sweep=.055):
    """Key frames: (camera pose ->) in front of the petiole -> around it -> close -> bend it off the crown at right angles to the petiole -> back to the aisle."""
    x, y = R[:, 0], R[:, 1]; w = opening; f = [(t0, *start, w), (t0 + travel, p - x * .09, R, w)] if start is not None else [(t0, p - x * .09, R, w)]; t = f[-1][0]; q = p + (x * side[0] + y * side[1]) * sweep; return f + [(t + .9, p, R, w), (t + 1.0, p, R, 0), (t + 1.4, p, R, 0), (t + 2.2, q, R, 0), (t + 3.4, q - x * .16 + np.array([0, -.10, .03]), R, 0)]


# ---- ways of moving the fresh leaves -------------------------------------------------------------------
def part_frames(m, t0=0.0):
    """Closed wide hand: in beside the target, then a push with a turn. m: start (tool point), move, yaw, pitch, roll, turn. Returns the key frames, the last one holds the leaves."""
    R0, R1 = (rot_x(m["yaw"] + k * m["turn"], m["pitch"], m["roll"]).numpy().astype(float) for k in (0, 1)); s = np.array(m["start"]); e = s + np.array(m["move"])
    return [(t0, s - R0[:, 0] * .22, R0, 0), (t0 + .3, s - R0[:, 0] * .16, R0, 0), (t0 + 1.2, s, R0, 0), (t0 + 2.4, e, R1, 0), (t0 + 2.9, e, R1, 0)]


def bunch_frames(m, t0=0.0):
    """Open wide hand around some petioles, closed as far as `wrap`, then a move with a tilt. m: pose, R, move, roll, tilt, wrap."""
    from scipy.spatial.transform import Rotation as Ro
    R0 = _ortho(np.array(m["R"], float)); k = TOOL - FG.KINDS["bunch"]["tool"]; p = np.array(m["pose"]); c = p - R0[:, 0] * k; R1 = R0 @ Ro.from_euler("xy", [m["roll"], m["tilt"]]).as_matrix(); e = c + np.array(m["move"]) + R1[:, 0] * k; w = m["wrap"]
    return [(t0, p - R0[:, 0] * .20, R0, 1), (t0 + .3, p - R0[:, 0] * .16, R0, 1), (t0 + 1.3, p, R0, 1), (t0 + 2.0, p, R0, w), (t0 + 3.2, e, R1, w), (t0 + 3.6, e, R1, w)]


def move_frames(m, t0=0.0):
    return (part_frames if m["kind"] == "part" else bunch_frames)(m, t0)


def release(f):
    """The holder goes back the way it came (f = its key frames) and lets go."""
    T = f[-1][0]; return [((T - t) * .8, p, R, w) for t, p, R, w in reversed(f)]


def path_of(moves, dev):
    """Poses of the holder on its way (N, 5, 3), (N, 5, 3, 3) for many moves of the same kind, without the key frames: 14 and 7 cm before the place, at the place, half of the move, end."""
    from scipy.spatial.transform import Rotation as Ro
    P, Q = [], []
    for m in moves:
        f = move_frames(m); p0, R0, p1, R1 = (f[2][1], f[2][2], f[-1][1], f[-1][2]); v = Ro.from_matrix(R0.T @ R1).as_rotvec(); P.append([p0 - R0[:, 0] * .14, p0 - R0[:, 0] * .07, p0, .5 * (p0 + p1), p1]); Q.append([R0, R0, R0, R0 @ Ro.from_rotvec(.5 * v).as_matrix(), R1])
    return torch.tensor(np.array(P), dtype=torch.float32, device=dev), torch.tensor(np.array(Q), dtype=torch.float32, device=dev)


def part_moves(sc, n, blockers, C, rng, tries=4000):
    """n sweeps for the plant in environment 0: from either side, above or below the leaves, sideways, up, out to the aisle. The best ones of many tries: the hand meets petioles that hide the blade (blockers (U,)),
    but no truss, no fruit, not the bed and not the target."""
    dev = sc.env.device; B, K, T = sc.blade[0].mean(0).cpu().numpy(), sc.crown[0, sc.t[0]].cpu().numpy(), sc.tip[0, sc.t[0]].cpu().numpy(); out = []
    for _ in range(tries):
        w = rng.uniform(0, 1); q = K + (T - K) * rng.uniform(.4, 1.0); q = q * (1 - .6 * w) + B * .6 * w; lat = rng.choice([-1.0, 1.0]); a = rng.uniform(-.3, 1.5); L = rng.uniform(.05, .14); s = q + [lat * rng.uniform(-.04, .02), rng.uniform(-.04, .02), rng.uniform(-.01, .06)]; s[2] = max(s[2], BED_H + .035)
        out.append(dict(kind="part", start=s.tolist(), move=(L * np.array([lat * math.cos(a), rng.uniform(-.5, .5), math.sin(a)])).tolist(), yaw=float(rng.uniform(-1.3, 1.3)), pitch=float(rng.uniform(-1.3, .25)), roll=float(rng.uniform(-.6, .6) + rng.choice([0, math.pi / 2])), turn=float(rng.uniform(-.45, .45))))
    P, R = path_of(out, dev); hard = RE.path_cost("bunch", [0.0] * 5, P, R, C.only(RE.HARD)) + RE.aisle_side(P[:, 2], R[:, 2, :, 0]); u = C_units(C, len(blockers)); k = u >= 0; meet = torch.zeros(len(out), len(blockers), device=dev).index_add_(1, u[k], _meets(P, R, RE.Cloud(*(v[k] for v in (C.x, C.r, C.kind, C.organ, C.stiff))), 0.0)) > 0; gain = (meet * blockers).sum(1) / blockers.sum().clamp(min=.05); t = RE.path_cost("bunch", [0.0] * 5, P, R, _only_target(sc), soft=1.0)
    return _draw(out, 2 * gain - hard - t - _beside(sc, C, P, R, [0.0] * 5), n, rng)


def bunch_moves(sc, n, blockers, C, rng, tries=16000, most=6):
    """n gathering moves for the plant in environment 0: pose of the open wide hand with 3 to `most` fresh petioles, not the target, in its mouth, then a move to either side, up or out, with a gentle tilt."""
    dev = sc.env.device; g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30))); U = lambda a, b: a + (b - a) * torch.rand(tries, device=dev, generator=g); k = TOOL - FG.KINDS["bunch"]["tool"]; f = torch.nonzero(sc.fresh[0])[:, 0]; w = blockers[f] + .05; u = f[torch.multinomial(w, tries, True, generator=g)]; P = sc.env.plants; i = (torch.rand(tries, device=dev, generator=g) * (P.sm[0, u].sum(1) - 1)).long() + 1; c = sc.a[0, u, i] + (sc.b[0, u, i] - sc.a[0, u, i]) * U(0, 1)[:, None] + .02 * torch.randn(tries, 3, device=dev, generator=g); R = rot_x(U(-1.4, 1.4), U(-1.4, .5), U(-1.2, 1.2)); p = c + R[..., 0] * k
    S = C.only(RE.SOFT); X = torch.einsum("nmi,nij->nmj", S.x[None] - p[:, None], R) if tries * len(S.x) < 4e7 else torch.cat([torch.einsum("nmi,nij->nmj", S.x[None] - p[j, None], R[j]) for j in torch.arange(tries, device=dev).split(2000)]); organ = C_units(S, len(blockers)); mouth = (X[..., 0] > -k - .032) & (X[..., 0] < -k + .032) & (X[..., 1].abs() < .036) & (X[..., 2].abs() < .009); m = organ >= 0; ins = torch.zeros(tries, len(blockers), device=dev).index_add_(1, organ[m], mouth[:, m].float()) > 0; del X
    cnt = ins.sum(1); pre = (ins * blockers).sum(1) * 2 / blockers.sum().clamp(min=.05) + .1 * cnt.clamp(max=5) - 3 * ((cnt < 3) | (cnt > most)).float() - RE.aisle_side(p, R[..., 0]); j = pre.topk(min(2500, tries)).indices; lat = rng.choice([-1.0, 1.0], len(j)); out = [dict(kind="bunch", pose=p[a].tolist(), R=R[a].tolist(), n=int(cnt[a]), move=[float(l * rng.uniform(-.01, .10)), float(rng.uniform(-.05, .06)), float(rng.uniform(-.02, .07))], roll=float(rng.uniform(-.5, .5)), tilt=float(rng.uniform(-.4, .4)), wrap=float(rng.uniform(0, .35))) for a, l in zip(j.tolist(), lat)]
    P_, R_ = path_of(out, dev); gaps = [.08, .08, .08, .02, .02]; return _draw(out, pre[j] - RE.path_cost("bunch", gaps, P_, R_, C.only(RE.HARD)) - RE.path_cost("bunch", gaps[:3], P_[:, :3], R_[:, :3], C.only(RE.SOFT), soft=.35) - 2 * RE.path_cost("bunch", gaps, P_, R_, _only_target(sc), soft=1.0) - _beside(sc, C, P_, R_, gaps), n, rng)


def C_units(C, U):
    """Unit number of every ball of a cloud, -1 for pictures."""
    return torch.where(C.organ < U, C.organ, -1)


def _beside(sc, C, P, R, gaps):
    """What the holder does to the petioles of simulated neighbour plants on its way (N,): its own plant has to give way, the neighbours should not. In the measurement with neighbours of 2026-12-27 a hurt neighbour was the most
    frequent reason of a failure (44 % of the sweeps, 51 % of the bunches)."""
    p = sc.env.plants.unit_plant[0]; u = C_units(C, len(p)); k = (u >= 0) & (C.kind == RE.SOFT) & (p[u.clamp(min=0)] != p[sc.t[0]]); return RE.path_cost("bunch", gaps, P, R, RE.Cloud(C.x[k], C.r[k], C.kind[k], C.organ[k], C.stiff[k]), soft=.8) if k.any() else 0.0


def _only_target(sc):
    """The target petiole of environment 0 as a cloud."""
    C = RE.cloud(sc, 0, target=True); k = C.organ == int(sc.t[0]); return RE.Cloud(C.x[k], C.r[k], C.kind[k], C.organ[k], C.stiff[k])


def _meets(P, R, C, gap, chunk=500):
    """Which balls of a cloud the hand meets during the move itself, that is after it has reached its place (N, M)."""
    c, h = (v.to(P.device) for v in RE.solid("bunch", gap)); return torch.cat([torch.stack([RE.inside(torch.einsum("nmi,nij->nmj", C.x[None] - P[i:i + chunk, k, None], R[i:i + chunk, k]), c, h) + C.r > 0 for k in (2, 3, 4)]).any(0) for i in range(0, len(P), chunk)]).float() if len(C.x) else torch.zeros(len(P), 0, device=P.device)


def _draw(items, score, n, rng, noise=.25):
    """n of the items: the best ones with some luck, so that they differ."""
    s = score.cpu().numpy() + noise * rng.gumbel(size=len(items)); return [items[i] for i in np.argsort(-s)[:n]]


def vary_move(m, rng, k=1.0):
    """A move that is a little different."""
    g = lambda s, *n: k * s * rng.normal(size=n or None); m = {**m, "move": (np.array(m["move"]) + g(.012, 3)).tolist()}
    if m["kind"] == "part":
        m.update(start=(np.array(m["start"]) + g(.008, 3)).tolist(), **{q: float(m[q] + g(.12)) for q in ("yaw", "pitch", "roll", "turn")})
    else:
        from scipy.spatial.transform import Rotation as Ro
        m.update(pose=(np.array(m["pose"]) + g(.007, 3)).tolist(), R=(Ro.from_rotvec(g(.09, 3)).as_matrix() @ np.array(m["R"])).tolist(), roll=float(m["roll"] + g(.1)), tilt=float(m["tilt"] + g(.1)), wrap=float(np.clip(m["wrap"] + g(.08), 0, .5)))
    return m


# ---- the way of the other hand to the petiole (found by reach.py) ---------------------------------------
LEAVE = 2.45                                       # s after its start at which the hand opens in front of the petiole


def reach_frames(r, start):
    """Key frames from the camera pose `start` around the plant to the line of approach, closed on the way in, open just before the petiole, close, bend the leaf off on a circle around its attachment, back out."""
    from scipy.spatial.transform import Rotation as Ro
    p, R = np.array(r["p"], float), _ortho(np.array(r["R"], float)); x, y, z = R.T; at = lambda a, b=0.0, c=0.0: p + x * a + y * b + z * c; oy, oz, b, w = r["oy"], r["oz"], r["back"], r["open"]; a = at(-RE.FAR, oy, oz); s, S = np.array(start[0], float), _ortho(np.array(start[1], float)); u = -(S[:, 0] + x); u = u / max(np.linalg.norm(u), .3)
    c = np.array(r["q"], float) - np.array(r["base"], float); side = x * r["side_x"] + y * r["side_y"]; ax = np.cross(c, side); ax /= max(np.linalg.norm(ax), 1e-9); swing = [(LEAVE + 1.3 + .3 * i, p + RE.arc(c, side, np.array(r["angle"]), i / 3), Ro.from_rotvec(ax * r["angle"] * r.get("along", 0.0) * i / 3).as_matrix() @ R, 0) for i in (1, 2, 3)]; q, Q = swing[-1][1:3]
    return [(0.0, s, S, 0), (.6, .5 * (s + a) + .06 * u, S @ Ro.from_rotvec(.5 * Ro.from_matrix(S.T @ R).as_rotvec()).as_matrix(), 0), (1.2, a, R, 0), (LEAVE - .5, at(-b - .045, .8 * oy, .8 * oz), R, 0), (LEAVE, at(-b), R, 0), (LEAVE + .1, at(-b), R, w), (LEAVE + .4, at(-b), R, w), (LEAVE + .85, p, R, w), (LEAVE + .95, p, R, 0), (LEAVE + 1.3, p, R, 0), *swing, (LEAVE + 3.1, q - Q[:, 0] * .17 + np.array([0, -.03, .02]), Q, 0)]


def vary_reach(r, rng, k=1.0):
    """A way to the petiole that is a little different: place on the petiole, direction, detour, opening, pull."""
    from scipy.spatial.transform import Rotation as Ro
    g = lambda s, *n: k * s * rng.normal(size=n or None); d = np.array(r["d"]); ds = float(np.clip(g(.008), .020 - r["s"], .11 - r["s"])); t = float(g(.16)); Q = Ro.from_rotvec(d * t).as_matrix() @ np.array(r["R"]); Q = Ro.from_rotvec(g(.05, 3)).as_matrix() @ Q; q = np.array(r["q"]) + d * ds; ins = float(np.clip(r["ins"] + g(.003), -.009, .010)); a = math.atan2(r["side_y"], r["side_x"]) + g(.35)
    return {**r, "s": r["s"] + ds, "q": q, "R": _ortho(Q), "p": q + Q[:, 0] * ins, "ins": ins, "oy": float(r["oy"] + g(.010)), "oz": float(r["oz"] + g(.010)), "back": float(np.clip(r["back"] + g(.006), .012, .055)), "open": float(np.clip(r["open"] + g(.05), .13, .7)), "side_x": math.cos(a), "side_y": math.sin(a), "angle": float(np.clip(r["angle"] * math.exp(g(.2)) * (r["s"] + ds) / r["s"], .25, 2.0)), "along": float(np.clip(r.get("along", 0.0) + g(.2), -.5, 1.0))}


def turn_to(a, b, most=.6):
    """Smallest rotation that turns the direction a into b, at most `most` rad."""
    from scipy.spatial.transform import Rotation as Ro
    v = np.cross(a, b); n = np.linalg.norm(v); w = math.atan2(n, float(np.dot(a, b))); return Ro.from_rotvec(v / n * min(w, most)).as_matrix() if n > 1e-9 else np.eye(3)


def lead(pose, f, dt=.9):
    """Key frames f with a way to the first one from the present pose."""
    return [(0, *pose, f[0][3])] + [(a + dt, p, R, w) for a, p, R, w in f]


def in_frame(f, R, t):
    """Key frames f moved by the rotation R and the translation t."""
    return [(a, (R @ np.asarray(p) + t), R @ np.asarray(Q), w) for a, p, Q, w in f]


def plant_folder(root=None):
    """Folder with the newest plants whose old leaves know their place."""
    root = root or os.path.join(ROOT, "out/strawberry")
    for d in ("plants", "plants_next"):
        if os.path.isdir(os.path.join(root, d)) and hidden_targets(os.path.join(root, d)):
            return os.path.join(root, d)
    raise FileNotFoundError("no plants with hidden old leaves (JSON key place) in " + root)


def auto_targets(folder, n=3):
    """The most hidden leaves of different plants, one per place first: list of dict(plants, organ, plant). "between": two plants, the second one stands on the side of the target.
    "middle": leaves on the aisle side of the crown first. Those on the far side (plant_07_lod1/old_leaf_52, 2026-12-26) come off as well, but no tested move brings them into the view."""
    info = {t[0]: {x["name"]: x for x in json.load(open(os.path.join(folder, t[0] + ".json")))} for t in hidden_targets(folder)}; far = lambda t: t[2] == "middle" and info[t[0]][t[1]]["path"][-1][1] > info[t[0]][t[1]]["path"][0][1]
    vis = lambda v: seen_share(v) + .3 * v.get("top", 0); T = sorted(hidden_targets(folder), key=lambda t: (far(t), vis(t[3]))); out, used, names = [], set(), sorted(f[:-5] for f in os.listdir(folder) if f.endswith("_lod1.json"))
    for place in ["middle", "between", "inner", "under", "high"] + [""] * n:
        t = next((t for t in T if place in ("", t[2]) and t[0] not in used), None)
        if t and len(out) < n:
            used.add(t[0]); pl = (t[0],)
            if t[2] == "between":
                o = info[t[0]][t[1]]; q = next(x for x in names if x not in used); pl = (t[0], q) if o["path"][-1][0] > 0 else (q, t[0])
            out.append(dict(plants=pl, plant=t[0], organ=f"{t[0]}/{t[1]}" if len(pl) > 1 else t[1], place=t[2], visible=t[3]))
    return out


class Teacher:
    """Searches, replays and scores the motions. All environments work on the same target (one plant variant)."""

    def __init__(self, env, log=print, contrast=.8):
        """contrast: weight of "covered before" against "visible after" when moves, camera poses and plans are chosen: 0 = any good view,
        1 = only what the holder uncovers counts."""
        self.env, self.log, self.contrast = env, log, contrast; self.trace = {}; self.mode = ""; self.stalks = RE.StalkTouch(env) if env.cfg.hidden else None; self.stalk_peak = torch.zeros(*self.stalks.x.shape[:2], len(env.hands), device=env.device) if env.cfg.hidden else None; P = env.plants; self.uid = [{(int(P.unit_plant[e, u]), n): u for u, n in enumerate(P.unit_names[e]) if n} for e in range(env.num_envs)]

    def steps(self, seconds, cb=None):
        env = self.env
        for i in range(int(round(seconds / env.step_dt))):
            env.step(env.q_target)
            if self.stalks:
                torch.maximum(self.stalk_peak, self.stalks(), out=self.stalk_peak)
            if cb:
                cb(i * env.step_dt)

    def play(self, robot, holder=None, extra=.1, cb=None, smooth=.12):
        from .scripted import Script
        E = self.env.num_envs; s = Script(self.env, robot or [[]] * E, holder if self.env.cfg.two_hands else None, smooth); self.steps(s.T + extra, cb); self.env.scripted = None; return s

    def start(self, randomize=False, seed=0):
        """Reset, hands away from the plant, everything at rest."""
        env = self.env; env.plants.cfg.randomize = randomize; torch.manual_seed(seed); env.scripted = None; env.reset(); self.steps(.4); self.zero(); return Scene(env)

    def zero(self):
        for x in self.env.fresh_peak.values():
            x[:] = 0
        self.env.plants.max_util[:] = 0; self.env.crown_peak[:] = 0; self.env.fruit_peak[:] = 0
        if self.stalks:
            self.stalk_peak[:] = 0

    def pose(self, which="robot"):
        """Present tool pose (position of the 103 mm point, rotation matrix) per environment."""
        env = self.env; T, b = (env.holder, env.htool_id) if which == "holder" else (env.robot, env.tool_id); p, q = T.data.body_pos_w[:, b] - env.scene.env_origins, T.data.body_quat_w[:, b][:, [1, 2, 3, 0]]; R = quat_mat(q); p = p + R[:, :, 0] * TOOL; return [(p[e].cpu().numpy().astype(float), _ortho(R[e])) for e in range(env.num_envs)]

    def fresh_load(self):
        """Highest load of any fresh leaf since zero(): share of the strength of its base, strain of the petiole, contact force (E,)."""
        k = self.env.fresh_peak; return {n: v.amax(1) for n, v in k.items()}

    def in_holder(self):
        """Fresh petioles inside the holder (E, U)."""
        return self.env.stalk_in_hand(self.env.holder_pose, (.035, .04, .012)) & self.env.fresh

    def hold_force(self):
        """Contact force on all fresh leaves together at this moment (E,), N."""
        return (self.env.plants.leaf_contact() * self.env.fresh).sum(1)

    # ---- plans: key frames in the frame of the plant that carries the target ---------------------------
    def plant_pose(self):
        """Rotation and translation of the target's plant in the environment frame, as it stands now (the reset moves it a little)."""
        P = self.env.plants; T = torch.zeros(self.env.num_envs, P.P, 7, device=self.env.device); T[P.r_env, P.r_plant] = P.rest.get_transforms(); T = T[self.env.row, P.unit_plant[self.env.row, self.env.target]]; R = quat_mat(T[:, 3:]).cpu().numpy().astype(float); return [(_ortho(R[e]), (T[e, :3] - self.env.scene.env_origins[e]).cpu().numpy().astype(float)) for e in range(self.env.num_envs)]

    def shift(self, sc, plans, T):
        """How far the petioles that the holder works on (`anchors` of the plan) are from where they were when the plan was made: mean over them (E, 3), at most 3 cm."""
        E = self.env.num_envs; n = max(len(p.get("anchors", ())) for p in plans); out = np.zeros((E, 3)); cnt = np.zeros(E)
        for i in range(n):
            a = [p["anchors"][i] if i < len(p.get("anchors", ())) else None for p in plans]; u = [self.uid[e].get((int(x[0]), x[1]), -1) if x else -1 for e, x in enumerate(a)]; q = sc.on_target(torch.tensor([[x[2] if x else 0.0] for x in a], device=self.env.device, dtype=torch.float32), torch.tensor([max(v, 0) for v in u], device=self.env.device))[0][:, 0].cpu().numpy()
            for e, x in enumerate(a):
                if u[e] >= 0:
                    out[e] += q[e] - (T[e][0] @ np.array(x[3]) + T[e][1]); cnt[e] += 1
        out /= np.maximum(cnt, 1)[:, None]; return out * np.minimum(1, .03 / np.maximum(np.linalg.norm(out, axis=1), 1e-9))[:, None]

    @staticmethod
    def follow(sc, grasps):
        """Turn and move every way to the petiole so that it fits the present direction and place of its point on the petiole."""
        s = torch.tensor([[g["s"]] for g in grasps], device=sc.a.device, dtype=torch.float32); q, d = (v[:, 0].cpu().numpy().astype(float) for v in sc.on_target(s)); out = []
        for e, g in enumerate(grasps):
            v = d[e] * (1 if np.dot(d[e], g["d"]) > 0 else -1); Q = turn_to(np.array(g["d"], float), v); out.append({**g, "p": q[e] + Q @ (np.asarray(g["p"]) - np.asarray(g["q"])), "base": q[e] + Q @ (np.asarray(g["base"]) - np.asarray(g["q"])), "q": q[e], "R": Q @ np.asarray(g["R"]), "d": v})
        return out

    # ---- the job --------------------------------------------------------------------------------------------
    def _end(self, tip0):
        """Bookkeeping after the hands have gone: what came off, what was hurt, how far the fresh leaves are from where they were."""
        env = self.env; P, r, c, f = env.plants, env.row, env.cfg, self.fresh_load(); oth = P.valid & ~P.detached & env.fresh; back = ((P.tip_pos - tip0).norm(dim=-1) * oth).amax(1); w = P.detached.clone(); w[r, env.target] = False; hurt = (P.max_util * env.healthy).amax(1) > c.damage_util; hurt = hurt | (f["util"] > c.damage_util) | (f["strain"] > c.kink_strain) | (f["force"] > c.squeeze_force); crown = env.crown_peak > c.crown_force; off = P.detached[r, env.target]; away = (P.base_pose[r, env.target, :3] - P.anchor_pos[r, env.target]).norm(dim=-1); x = self.stalk_peak.amax(2) > .001
        self.trace.update(final=f, back=back, lost=w.sum(1), lost_names=[[P.unit_names[e][u] for u in torch.nonzero(w[e])[:, 0].tolist()] for e in range(env.num_envs)], hurt=hurt, crown=crown, fruit=env.fruit_peak.clone(), fruit_hits=(env.fruit_peak > c.fruit_depth).sum(1), crossed=(x & self.stalks.truss).any(1), crossed_leaf=(x & ~self.stalks.truss).any(1), crossed_names=[sorted({self.stalks.names[e][m] for m in torch.nonzero(x[e] & self.stalks.truss[e])[:, 0].tolist()}) for e in range(env.num_envs)], detached=off, away=away, load=(P.peak_force[r, env.target].norm(dim=-1), P.peak_moment[r, env.target, 1:].norm(dim=-1)), success=off & (away > c.clear_distance) & ~w.any(1) & ~hurt & ~crown & (back < .015)); return self.trace

    def _watch(self, cb):
        """Callback that remembers whether the target was grasped and the largest visible share."""
        env, tr = self.env, self.trace; tr["grasped"] = tr.get("grasped", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)); tr["seen"] = env.visible_share().clone()

        def f(t):
            tr["grasped"] |= env.terms["grasped"]; tr["seen"] = torch.maximum(tr["seen"], env.visible)
            if cb:
                cb(t)
        return f

    def _take(self, ways, again, attempts, cb, mark):
        """The robot goes to the petiole and pulls, and once more from another direction where the leaf is still on."""
        env, tr, E = self.env, self.trace, self.env.num_envs; P, r = env.plants, env.row; ways = self.follow(Scene(env), ways); tr["grasps"] = ways; now = self.pose(); self.play([reach_frames(g, now[e]) for e, g in enumerate(ways)], cb=cb); tr["first"] = P.detached[r, env.target].clone(); tr["attempts"] = torch.ones(E, device=env.device)
        for _ in range(attempts - 1):
            on = ~P.detached[r, env.target]
            if not on.any():
                break
            tr["attempts"] += on; ways = self.follow(Scene(env), [again[e] or ways[e] for e in range(E)]); now = self.pose(); self.play([reach_frames(g, now[e]) if on[e] else [] for e, g in enumerate(ways)], cb=cb)
        mark("removed")

    def views(self, poses, T, holder=True):
        """Visible share from many camera poses (K, 3), (K, 3, 3) in the plant frame, with the closed robot hand at each of them in the picture (its fingers hide the lower middle of the image) (E, K);
        -1 where the holder is in the way of that hand."""
        env = self.env; dev, o, V, E = env.device, env.scene.env_origins, env.vis, env.num_envs; R = torch.tensor(np.array([t[0] for t in T]), device=dev, dtype=torch.float32); t = torch.tensor(np.array([t[1] for t in T]), device=dev, dtype=torch.float32); two = holder and env.cfg.two_hands; H = self.holder_points() if two else None; c, h = (v.to(dev) for v in RE.solid(env.cfg.robot_kind or "slim", 0.0)); S = []
        hand = SimpleNamespace(data=SimpleNamespace(body_pos_w=None, body_quat_w=None)); sg = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32, device=dev); boxes = V.boxes; V.boxes = [b for b in boxes if two and b[0] is env.holder] + [(hand, 0, c[:, None] + sg * h[:, None])]
        for p, Q in zip(*poses):
            cp, cR = t + R @ p, R @ Q; tp, tR = camera_tool(cp, cR); hand.data.body_pos_w, hand.data.body_quat_w = (tp + o)[:, None], mat_quat(tR)[:, None][..., [3, 0, 1, 2]]; s = env.vis(cp + o, mat_quat(cR), env.target, env.tan_h, env.tan_v)[0]
            if two:
                s = torch.where(RE.inside(torch.einsum("emi,eij->emj", H - tp[:, None], tR), c, h).amax(1) > -.03, -1.0, s)
            S.append(s)
        V.boxes = boxes; return torch.stack(S, 1)

    def holder_points(self):
        """Points in the solid parts of the holder with its wrist, environment frame (E, M, 3)."""
        env = self.env; gap = float(env.holder.data.joint_pos[:, -2:].abs().sum(1).mean()); c, h = RE.solid("bunch", gap); x = torch.cat([a + torch.stack(torch.meshgrid(*[torch.linspace(-float(v), float(v), max(2, int(2 * float(v) / .016) + 1)) for v in b], indexing="ij"), -1).view(-1, 3) for a, b in zip(c, h)]).to(env.device); b = env.htool_id; p, q = env.holder.data.body_pos_w[:, b] - env.scene.env_origins, env.holder.data.body_quat_w[:, b][:, [1, 2, 3, 0]]; x = x + torch.tensor([TOOL, 0, 0], device=env.device); return p[:, None] + quat_rot(q[:, None].expand(-1, len(x), -1), x.expand(env.num_envs, -1, -1))

    def job(self, plans, T, cb=None, mark=lambda name: None, attempts=2, settle=2.5, poses=None):
        """Two hands: look, part or gather, look again, grasp, peel, let go. plans: see replay(), T: pose of the plant per environment."""
        env = self.env; P, E = env.plants, env.num_envs; self.trace = tr = {}; tip0 = P.tip_pos.clone(); home = self.pose(); views = [_out(T[e], *p["view"]) for e, p in enumerate(plans)]
        if poses is not None:
            tr["S0"] = self.views(poses, T, False)
        self.play([[(0, *home[e], 0), (1.0, *views[e], 0)] for e in range(E)], None, cb=cb); tr["before"] = env.visible_share().clone(); mark("before"); hh = self.pose("holder"); sc = Scene(env); d = self.shift(sc, plans, T); tr["adapted"] = d; hold = [[(a, x + d[e], R, w) for a, x, R, w in in_frame(p["holder"], *T[e])] for e, p in enumerate(plans)]
        self.play(None, [lead(hh[e], f) for e, f in enumerate(hold)], cb=cb); tr["after"] = env.visible_share().clone(); tr["held"] = self.fresh_load(); tr["hold_force"] = self.hold_force(); tr["petioles"] = self.in_holder().sum(1); m = (P.tip_pos - tip0).norm(dim=-1) * (env.fresh & ~P.detached); tr["moved"], tr["shift"] = (m > .010).sum(1), m.amax(1); mark("after")
        if poses is not None:
            tr["S1"] = self.views(poses, T)
        self._take([_way(p["grasp"], T[e]) for e, p in enumerate(plans)], [_way(p.get("again"), T[e]) for e, p in enumerate(plans)], attempts, self._watch(cb), mark); self.play(None, [release(f) for f in hold], cb=cb, extra=.2); self.steps(settle, cb); mark("released"); return self._end(tip0)

    def job_one(self, plans, T, cb=None, mark=lambda name: None, attempts=2, settle=2.5):
        """One hand: look, go in closed and push the leaves aside with it, open, grasp, peel. `after` = largest share that the wrist camera sees on the way in, until the hand opens."""
        env = self.env; E = env.num_envs; self.trace = tr = {}; tip0 = env.plants.tip_pos.clone(); home = self.pose(); self.play([[(0, *home[e], 0), (1.0, *_out(T[e], *p["view"]), 0)] for e, p in enumerate(plans)], cb=cb); tr["before"] = env.visible_share().clone(); mark("before"); tr["after"] = torch.zeros(E, device=env.device); w = self._watch(cb); n = [0]

        def on_way(t):
            n[0] += 1; w(t)
            if n[0] * env.step_dt <= LEAVE + .3 and t > 1.0:
                torch.maximum(tr["after"], env.visible, out=tr["after"])
            if abs(n[0] * env.step_dt - LEAVE) < .5 * env.step_dt:
                mark("open")

        self._take([_way(p["grasp"], T[e]) for e, p in enumerate(plans)], [_way(p.get("again"), T[e]) for e, p in enumerate(plans)], attempts, on_way, mark); self.steps(settle, cb); mark("released"); tr["held"] = self.fresh_load(); tr["hold_force"] = self.hold_force(); return self._end(tip0)

    def replay(self, plans, randomize=False, seed=0, cb=None, mark=lambda name: None, **kw):
        """Run plans[e] (all with the same number of hands) after a reset. Further options: attempts, settle, poses (see job)."""
        c = self.env.cfg; assert c.action_mode == "absolute" and not c.terminate, "a replay needs cfg.action_mode = 'absolute' and cfg.terminate = False"
        self.start(randomize, seed); return (self.job_one if plans[0]["mode"] == "one" else self.job)(plans, self.plant_pose(), cb=cb, mark=mark, **kw)

    # ---- search ------------------------------------------------------------------------------------------
    def fine(self, tr):
        """Success in the sense of the demonstration: two hands must really have moved fresh leaves, a bunch has at least 3 petioles."""
        ok = tr["success"].clone()
        if "moved" in tr:
            ok &= tr["moved"] > 0
            if self.mode == "bunch":
                ok &= tr["petioles"] >= 3
        return ok

    def clean(self, tr):
        """fine(), and no hand was inside a pictured fruit (more than cfg.fruit_depth) or in the stalk of a pictured truss."""
        return self.fine(tr) & (tr["fruit_hits"] == 0) & ~tr["crossed"]

    def sight(self, before, after):
        """What a run is worth for the leaves that it moved out of the view. With two hands a gain of a tenth of the blade counts extra: that is what they are for."""
        v = (after - self.contrast * before).clamp(-.2, .5); return 1.5 * v if self.mode == "one" else 5 * v + 1.5 * ((after - before) / .12).clamp(0, 1)

    def value(self, tr):
        """Quality of every single run: done and clean first, more so when two hands have really uncovered the blade, then what was uncovered, and for the others how far they came."""
        f = lambda v: v.float(); h = tr["final"]; shown = 0 if self.mode == "one" else ((tr["after"] - tr["before"]) / .12).clamp(0, 1); return (6 + 2 * shown) * f(self.clean(tr)) + 2 * f(self.fine(tr)) + f(tr["grasped"]) + 1.5 * f(tr["detached"]) - 1.5 * f(tr["hurt"]) - 1.5 * f(tr["lost"]).clamp(max=2) - f(tr["fruit_hits"] > 0) - f(tr["crossed"]) - f(tr["back"] > .015) + self.sight(tr["before"], tr["after"]) - .3 * h["util"].clamp(max=2) - 2 * h["strain"].clamp(max=.1) - .02 * h["force"].clamp(max=20)

    def camera_poses(self, sc, C, n=96, seed=0):
        """Camera poses around the blade in environment 0 at which the hand and its wrist touch nothing: from the aisle, obliquely and from above. Position (n, 3) and rotation (n, 3, 3) in the plant frame."""
        dev = self.env.device; g = torch.Generator(device=dev).manual_seed(seed); m = 3000; U = lambda a, b: a + (b - a) * torch.rand(m, device=dev, generator=g); R = rot_x(U(-1.0, 1.0), -U(.0, 1.4)); p = sc.blade[0].mean(0) - R[..., 0] * U(.18, .42)[:, None] - R[..., 1] * U(-.03, .03)[:, None] - R[..., 2] * U(-.01, .06)[:, None]; tp = torch.stack([camera_tool(a, b)[0] for a, b in zip(p, R)]); tR = torch.stack([camera_tool(a, b)[1] for a, b in zip(p, R)]); c, h = (v.to(dev) for v in RE.solid(self.env.cfg.robot_kind or "slim", 0.0)); x = torch.cat([C.x, sc.blade[0]]); r = torch.cat([C.r, torch.zeros(len(sc.blade[0]), device=dev)]); gap = torch.cat([(RE.inside(torch.einsum("mi,nij->nmj", x, b) - torch.einsum("ni,nij->nj", a, b)[:, None], c, h) + r).amax(1) for a, b in zip(tp.split(100), tR.split(100))]); bad = 60 * RE.bed_depth(tp[:, None] + torch.einsum("nij,mj->nmi", tR, RE.corners("slim", 0.0).to(dev))).amax(1) + RE.aisle_side(tp, tR[..., 0]) + (gap + .012).clamp(min=0) * 100; i = (bad + 1e-3 * torch.rand(m, device=dev, generator=g)).argsort()[:n]; self.free_views = int((bad[i] <= 0).sum()); R0, t0 = (torch.tensor(v, device=dev, dtype=torch.float32) for v in self.plant_pose()[0]); return (p[i] - t0) @ R0, R0.T @ R[i]

    def pack(self, mode, m, view, r, anchors=(), again=None, **kw):
        """Plan (plant frame, plain numbers) from a move of the holder, a camera pose and a way to the petiole in the frame of environment 0 on the nominal plant."""
        R, t = self.T0; loc = lambda x: [round(float(v), 5) for v in R.T @ (np.asarray(x, float) - t)]; tur = lambda Q: [[round(float(v), 6) for v in q] for q in R.T @ np.asarray(Q)]; vec = lambda x: [round(float(v), 6) for v in R.T @ np.asarray(x, float)]; way = lambda g: g and {**{k: round(float(v), 5) for k, v in g.items() if np.ndim(v) == 0}, "p": loc(g["p"]), "q": loc(g["q"]), "base": loc(g["base"]), "d": vec(g["d"]), "R": tur(g["R"])}
        return dict(mode=mode, holder=[[round(float(a), 3), loc(p), tur(Q), round(float(w), 4)] for a, p, Q, w in move_frames(m)] if m else None, anchors=[[int(a[0]), a[1], round(float(a[2]), 4), loc(a[3])] for a in anchors], view=[[round(float(v), 5) for v in view[0]], [[round(float(v), 6) for v in q] for q in view[1]]], grasp=way(r), again=way(again), **kw)

    def _anchors(self, sc, e, m, used):
        """The petioles a move works on (numbers of units in environment e), each with the place that is nearest to the hand: (plant, name, arc length, point), from the untouched plant."""
        P = self.env.plants; f = move_frames(m); p = [x[1] - x[2][:, 0] * ((TOOL - FG.KINDS["bunch"]["tool"]) if m["kind"] == "bunch" else .01) for x in f[2:]]; out = []
        for u in used[:6]:
            L = float((sc.b - sc.a)[e, u].norm(dim=-1)[sc.ok[e, u]].sum()); s = torch.linspace(.02, max(L, .03), 24, device=self.env.device); q = sc.on_target(s.expand(self.env.num_envs, -1), torch.full((self.env.num_envs,), u, device=self.env.device))[0][e].cpu().numpy(); d = np.min([np.linalg.norm(q - x, axis=1) for x in p[:1 if m["kind"] == "bunch" else None]], 0); i = int(d.argmin()); out.append((int(P.unit_plant[e, u]), P.unit_names[e][u], float(s[i]), q[i]))
        return out

    def _shown(self, v0, v1):
        """What a move of the leaves is worth for the view: visible share before and after."""
        v0, v1 = v0.clamp(min=0), v1.clamp(min=0); return 2 * (v1 - self.contrast * v0) + .6 * ((v1 - v0) / .15).clamp(0, 1)

    def _cost_of_move(self, tip0):
        """What the leaves suffer while the holder has them: penalty (E,), hurt (E,), petioles inside the holder (E, U), how far every fresh leaf has moved (E, U)."""
        env = self.env; P, c, L = env.plants, env.cfg, self.fresh_load(); lost = P.detached.any(1).float(); held = self.in_holder(); far = (P.tip_pos - tip0).norm(dim=-1) * env.fresh; x = self.stalk_peak.amax(2) > .001; harm = (L["util"] > .9 * c.damage_util) | (L["strain"] > .9 * c.kink_strain) | (L["force"] > .9 * c.squeeze_force) | (lost > 0)
        pen = 2 * (L["util"] - .35).clamp(min=0, max=2) + 8 * (L["strain"] - .04).clamp(min=0) + .1 * (L["force"] - 4).clamp(min=0, max=15) + (P.max_util[env.row, env.target] - .6).clamp(min=0, max=1) + 2 * lost + (env.fruit_peak > c.fruit_depth).any(1).float() + (x & self.stalks.truss).any(1).float() + ((held.sum(1) < 3) if self.mode == "bunch" else ((far > .01).sum(1) < 1)).float() + 2 * harm.float(); return pen, harm, held, far

    def _robust(self, pool, mode, seed, rng, rounds=3):
        """The best moves once more, each on several random plants and with letting go: what uncovers the blade of the nominal plant by a hair does not do it on the next one, and on plant_07 the holder hurt a leaf in 3 of 10
        runs on its way in and in 2 of 10 on its way back. Second round: the best ones varied; third: the best of all again. The camera pose is chosen from all runs of a move."""
        env = self.env; E, P, c = env.num_envs, env.plants, env.cfg; L = [dict(m=m, v=v, G=G, a=a, D=[], g=[], q=[], harm=[]) for _, m, v, G, a in pool]

        def judge(t):
            t["j"] = int(torch.cat(t["D"]).mean(0).argmax()); q = self._shown(*[torch.cat([x[i][:, t["j"]] for x in t["g"]]) for i in (0, 1)]) - torch.cat(t["q"]); n = len(q); t["gain"] = float(torch.cat([x[1][:, t["j"]] - x[0][:, t["j"]].clamp(min=0) for x in t["g"]]).mean()); t["bad"] = float(torch.cat(t["harm"]).float().mean()); return (float(q.sum()) + 3 * n * (1 - t["bad"]) * math.exp(-t["G"][0]["cost"])) / (n + 2)

        for k in range(rounds):
            if k:
                L = sorted((t for t in L if t["D"]), key=lambda t: -t["est"]); new = L[:12]; L = new + [dict(t, m=vary_move(t["m"], rng, .6), D=[], g=[], q=[], harm=[]) for t in new for _ in range(max(1, E // 6 // len(new) - 1))] + L[12:] if k % 2 else L
            run = L[:E // 6 if k % 2 else E // 8]; n = len(run); plans = [self.pack(mode, t["m"], t["v"], t["G"][0], t["a"]) for t in run]; plans = [plans[e % n] for e in range(E)]; sc = self.start(True, 1000 * seed + 7 + k); T = self.plant_pose(); S0 = self.views(self.poses, T, False); h, d, tip0 = self.pose("holder"), self.shift(sc, plans, T), P.tip_pos.clone(); hold = [[(a, x + d[e], R, w) for a, x, R, w in in_frame(p["holder"], *T[e])] for e, p in enumerate(plans)]
            self.play(None, [lead(h[e], f) for e, f in enumerate(hold)]); S1 = self.views(self.poses, T); pen, harm, *_ = self._cost_of_move(tip0); self.play(None, [release(f) for f in hold], extra=.2); self.steps(1.5); l = self.fresh_load(); late = (l["util"] > .95 * c.damage_util) | (l["strain"] > .95 * c.kink_strain) | (l["force"] > .95 * c.squeeze_force) | P.detached.any(1) | (((P.tip_pos - tip0).norm(dim=-1) * env.fresh).amax(1) > .015); pen = pen + 2 * (late & ~harm).float()
            for i, t in enumerate(run):
                o = torch.arange(i, E, n, device=env.device); t["D"].append(S1[o] - self.contrast * S0[o].clamp(min=0) - 9 * (S1[o] < 0).float()); t["g"].append((S0[o], S1[o])); t["q"].append(pen[o]); t["harm"].append((harm | late)[o]); t["est"] = judge(t)
        L = sorted((t for t in L if t["D"]), key=lambda t: -t["est"]); self.log(f"{mode}: {len(L)} moves on random plants, {rounds} rounds of {E}; the best ones uncover {[round(t['gain'], 2) for t in L[:8]]}, hurt a leaf in {[round(t['bad'], 2) for t in L[:8]]} of {[sum(map(len, t['q'])) for t in L[:8]]} runs"); return [(t["est"], t["m"], (self.poses[0][t["j"]].tolist(), self.poses[1][t["j"]].tolist()), t["G"], t["a"]) for t in L]

    def moves(self, mode, rounds, seed, rng, keep=16, ways=16):
        """Ways of moving the fresh leaves, tried on the nominal plant, with ways to the petiole for the best ones: list of (score, move, camera pose, ways, anchors), best first."""
        env = self.env; E, P, r = env.num_envs, env.plants, env.row; pool = []
        for k in range(rounds):
            sc = self.start(); T = self.plant_pose(); self.T0 = T[0]; C = RE.cloud(sc, 0)
            if not k:
                self.poses = self.camera_poses(sc, C, seed=seed); S0 = self.views(self.poses, T, False); o = env.scene.env_origins; i = range(0, len(self.poses[0]), 5); R0, t0 = (torch.tensor(v, device=env.device, dtype=torch.float32) for v in self.T0); bl = sum(env.vis.blockers(t0 + R0 @ self.poses[0][j] + o, mat_quat((R0 @ self.poses[1][j]).expand(E, 3, 3)), env.target, env.tan_h, env.tan_v)[0] for j in i) / len(i); self.best_before, self.mean_before = float(S0[0].max()), float(S0[0].clamp(min=0).mean()); self.log(f"{mode}: {self.free_views} of {len(self.poses[0])} camera poses touch nothing; without touching the best one sees {self.best_before:.2f} of the blade, the mean one {self.mean_before:.2f}; hidden by {sorted(((round(float(bl[u]), 2), P.unit_names[0][u]) for u in range(P.U) if bl[u] > .03), reverse=True)[:6]}")
            new = (part_moves if mode == "part" else bunch_moves)(sc, E if not pool else E // 2, bl, C, rng); new += [vary_move(pool[i % min(len(pool), keep)][1], rng) for i in range(E - len(new))]; h = self.pose("holder"); tip0 = P.tip_pos.clone(); self.play(None, [lead(h[e], move_frames(m)) for e, m in enumerate(new)]); S1 = self.views(self.poses, T); pen, harm, held, far = self._cost_of_move(tip0); j = (S1 - self.contrast * S0.clamp(min=0) - 9 * (S1 < 0).float()).argmax(1); score = self._shown(S0[r, j], S1[r, j]) - pen; sc1 = Scene(env); hp = self.holder_points(); top = score.topk(min(20, E)).indices.tolist()
            for e in top:
                if P.detached[e, env.target[e]]:                             # the holder has torn the target itself off
                    continue
                G = RE.reaches(sc1, e, n=2000, seed=seed + 100 * k + e, holder=hp[e], keep=ways)
                if not G:
                    continue
                G = [g for g in G if g["cost"] < G[0]["cost"] + 4]
                used = torch.nonzero(held[e])[:, 0].tolist() if mode == "bunch" else far[e].topk(min(4, P.U)).indices.tolist(); used = [u for u in used if float(far[e, u]) > .005 or mode == "bunch"]; j_ = int(j[e]); pool.append((float(score[e]) + (0 if harm[e] else 3) * math.exp(-G[0]["cost"]) - .05 * min(G[0]["cost"], 20), new[e], (self.poses[0][j_].tolist(), self.poses[1][j_].tolist()), G, self._anchors(sc, e, new[e], used)))
            pool = sorted(pool, key=lambda t: -t[0])[:2 * keep]
        pool = self._robust(pool, mode, seed, rng) if pool else pool
        self.log(f"{mode}: scores of the moves kept {[round(t[0], 2) for t in pool[:keep]]}, cost of the best way to the petiole {[round(t[3][0]['cost'], 1) for t in pool[:keep]]}"); return pool[:min(6, keep)] + [t for t in pool[min(6, keep):keep] if t[0] > pool[0][0] - 1]      # moves that hurt the plant by themselves are not worth a try with the whole job

    def gene(self, p, family):
        """A stored plan as a starting point of a search: its move is brought from the frame of the environment in which it was made to environment 0 of this scene (other neighbours = another place of the plant)."""
        T = self.T0; m = None
        if p["mode"] != "one":
            m = dict(p["move"]); f, h = move_frames(m)[2], p["holder"][2]; R = f[2] @ _ortho(np.array(h[2], float)).T; assert np.abs(R - T[0]).max() < .02, "the plant of the plan is turned"; d = T[1] - (f[1] - R @ np.array(h[1], float)); k = "start" if m["kind"] == "part" else "pose"; m[k] = (np.array(m[k], float) + d).tolist()
        return dict(m=m, view=(p["view"][0], p["view"][1]), r=_way(p["grasp"], T), again=_way(p.get("again"), T), anchors=[(int(a[0]), a[1], a[2], T[0] @ np.array(a[3], float) + T[1]) for a in p.get("anchors", ())], family=family, start=True)

    def search(self, mode, rounds=3, keep=16, seed=0, refine=3, start=()):
        """Best plan for mode "part", "bunch" or "one" as a list with one dict that replay() can run. rounds: rounds of leaf moves, keep: moves (one: ways) that are varied, refine: rounds of variation.
        start: stored plans of the same mode for the same leaf (anchors with the plant numbers of this scene). They and variations of them take a quarter of the first round, and they take part in the last choice."""
        env = self.env; E = env.num_envs; self.mode = mode; rng = np.random.default_rng(seed); keep = min(keep, E // 4); assert len(env.variants) == 1, "one plant variant per search"; self.archive = []; say = self.log
        if mode == "one":
            sc = self.start(); T = self.plant_pose(); self.T0 = T[0]; C = RE.cloud(sc, 0); self.poses = self.camera_poses(sc, C, seed=seed); S0 = self.views(self.poses, T, False)[0]; self.best_before, self.mean_before = float(S0.max()), float(S0.clamp(min=0).mean()); j = int(S0.argmax()); view = (self.poses[0][j].tolist(), self.poses[1][j].tolist()); G = RE.reaches(sc, 0, n=9000, seed=seed, keep=E, C=C); say(f"one: best view without touching {self.best_before:.2f}; {len(G)} ways to the petiole, cost {G[0]['cost']:.1f} to {G[-1]['cost']:.1f}"); first = [dict(m=None, view=view, r=g, anchors=[], family=f) for f, g in enumerate(G)]
        else:
            pool = self.moves(mode, rounds, seed, rng, keep); first = sorted((dict(m=m, view=v, r=g, anchors=a, family=f, c=g["cost"] - G[0]["cost"] + .05 * f + 2.5 * max(0, i - 7)) for f, (_, m, v, G, a) in enumerate(pool) for i, g in enumerate(G)), key=lambda t: t["c"])
            if not first and not start:
                say(f"{mode}: no way of moving the leaves found"); return [dict(mode=mode, success=False)]
        plan = lambda g, **kw: self.pack(mode, g["m"], g["view"], g["r"], g["anchors"], g.get("again"), **kw)

        def run(genes, what, randomize, s, **kw):
            """One round: value of every environment, counted for its plan (genes = one per environment)."""
            tr = self.replay([plan(g) for g in genes], randomize, s, **kw, **({} if mode == "one" else dict(poses=self.poses))); v, w = self.value(tr).tolist(), self.sight(tr["before"], tr["after"]).tolist(); ok, cl = self.fine(tr).tolist(), self.clean(tr).tolist()
            for e, g in enumerate(genes):
                g.setdefault("runs", []).append(dict(v=v[e], ok=ok[e], clean=cl[e], sight=w[e], gain=float(tr["after"][e] - tr["before"][e]), rnd=randomize))
                if "S1" in tr:
                    g.setdefault("S", []).append((tr["S0"][e].cpu(), tr["S1"][e].cpu()))
            n = lambda q: int(q.sum()); say(f"{mode}, {what}: {sum(ok)} of {E} work, {sum(cl)} of them without touching a fruit or a truss; grasped {n(tr['grasped'])}, off {n(tr['detached'])} ({n(tr['first'])} at the first pull), hurt {n(tr['hurt'])}, torn {n(tr['lost'] > 0)}, not back {n(tr['back'] > .015)}, fruit hit {n(tr['fruit_hits'] > 0)}, truss crossed {n(tr['crossed'])}; median gain in sight {float((tr['after'] - tr['before']).median()):.2f}"); return tr

        def rank(gs, k, spread=True):
            """The k best plans by the mean value of their runs, drawn towards the mean of their family while there are few of them."""
            fam = {}; [fam.setdefault(g["family"], []).extend(r["v"] for r in g["runs"]) for g in gs]; est = lambda g: (sum(r["v"] for r in g["runs"]) + 2 * float(np.mean(fam[g["family"]]))) / (len(g["runs"]) + 2); gs = sorted(gs, key=lambda g: -est(g)); out, n = [], {}
            for g in gs:
                if n.get(g["family"], 0) < (max(2, k // 4) if spread else k):
                    n[g["family"]] = n.get(g["family"], 0) + 1; out.append(g)
            return out[:k]

        olds = [self.gene(p, 1000 + i) for i, p in enumerate(start)]; first = [g for i in range(E // 4 // len(olds)) for o in olds for g in [o if not i else dict({q: o[q] for q in ("view", "anchors", "family")}, m=o["m"] and vary_move(o["m"], rng, .5), r=vary_reach(o["r"], rng, .5))]] + first if olds else first
        genes = [(first[i] if first[i].get("start") else dict(first[i])) if i < len(first) else dict(first[i % len(first)], r=vary_reach(first[i % len(first)]["r"], rng, .8)) for i in range(E)]; run(genes, "first try, nominal plant", False, seed, attempts=1, settle=1.5); alive = list(genes)
        for k in range(refine):                                                 # odd rounds vary the best plans, even ones only repeat many of them: with one run each, luck decides who is "best"
            if k % 2:
                top = rank(alive, max(4, E // 6)); run((top * (E // len(top) + 1))[:E], f"check of {len(top)} plans, random plants", True, 1000 * seed + 11 + k, attempts=1, settle=1.5); sure = [np.mean([r["clean"] and (mode == "one" or r["gain"] > .1) for r in g["runs"] if r["rnd"]]) for g in rank([g for g in alive if len(g["runs"]) > 5], 4)]
                if len(sure) > 3 and np.mean(sure) > .93:
                    break
                continue
            top = rank(alive, keep if k == 0 else max(6, keep * 5 // 8)); n = E // len(top); step = (.6, .4, .25)[min(k // 2, 2)]; kids = []
            for g in top:
                kids += [g, g] + [dict({q: g[q] for q in ("view", "anchors", "family")}, m=g["m"] and vary_move(g["m"], rng, step), r=vary_reach(g["r"], rng, step if i % 3 else 2 * step)) for i in range(n - 2)]
            if mode != "one" and k == 0:                                         # other ways to the petiole for the moves that work best
                kids = [dict(g, r=pool[g["family"]][3][int(rng.integers(len(pool[g["family"]][3])))]) if i % n == n - 1 and "runs" not in g and g["family"] < len(pool) else g for i, g in enumerate(kids)]
            kids = (kids + top * n)[:E]; run(kids, f"variation {k // 2 + 1}, random plants", True, 1000 * seed + 11 + k, attempts=1, settle=1.5); alive = list({id(g): g for g in alive + kids}.values()); alive = [g for g in alive if any(r["rnd"] for r in g["runs"])]
        for n, what in ((max(8, keep // 2), "choice"), (4, "last choice")):
            top = rank(alive, n, n > 4); more = []; top += [g for g in olds if not any(g is q for q in top)]
            for i, g in enumerate(top):                                          # the second attempt: the best way from another direction that did not fail
                o = [q for q in rank(alive, len(alive), False) if float(np.dot(np.array(q["r"]["R"])[:, 0], np.array(g["r"]["R"])[:, 0])) < .9 and any(r["ok"] for r in q["runs"])]; g["again"] = g.get("again") or (sorted(o, key=lambda q: q["family"] != g["family"])[0]["r"] if o else g["r"])
                if g.get("S") and not g.get("start") and (new := self.best_view(g)) != g["view"]:      # another camera pose is another start for the hand: at the end both are tried
                    h = dict(g, view=new, runs=[dict(r, v=r["v"] - r["sight"] + g["expect"], sight=g["expect"]) for r in g["runs"]], S=list(g["S"])); more.append(h)
                    if n > 4:
                        top[i] = h
            top += more if n == 4 else []; [g.setdefault("again", g["r"]) or g.update(again=g["r"]) for g in top if not g.get("again")]
            for g in top:
                g["last"] = []
            each = [top[i % len(top)] for i in range(E)]; k0 = {id(g): len(g["runs"]) for g in top}; run(each, f"{what}, {len(top)} plans, random plants", True, 1000 * seed + 101 + n)
            for g in top:
                g["last"] = g["runs"][k0[id(g)]:]
            alive = top; mean = lambda g, q: float(np.mean([r[q] for r in g["last"]])); say(f"{mode}: clean {[round(mean(g, 'clean'), 2) for g in top]}, work {[round(mean(g, 'ok'), 2) for g in top]}, gain in sight {[round(mean(g, 'gain'), 2) for g in top]}")
        g = max(top, key=lambda g: np.mean([r["v"] for r in g["last"]])); extra = {} if mode == "one" else dict(best_before=round(self.best_before, 3), mean_before=round(self.mean_before, 3)); return [plan(g, success=any(r["ok"] for r in g["last"]), gain=round(mean(g, "gain"), 2), robust=round(mean(g, "ok"), 2), clean=round(mean(g, "clean"), 2), robust_gain=round(float(np.mean([min(max(r["gain"], 0), .5) for r in g["last"]])), 2), runs=len(g["last"]), move=g["m"], **(dict(kept=bool(g.get("start"))) if start else {}), **extra)]

    def best_view(self, g):
        """Camera pose that shows best, on all plants on which the plan g has run, what the holder uncovers."""
        a, b = (torch.stack([s[i] for s in g["S"]]) for i in (0, 1)); v = (b - self.contrast * a.clamp(min=0)).mean(0) - 2 * (b < 0).float().mean(0); j = int(v.argmax()); g["expect"] = float(self.sight(a[:, j].clamp(min=0), b[:, j].clamp(min=0)).mean()); return self.poses[0][j].tolist(), self.poses[1][j].tolist()

    def report(self, tr, e):
        """One line about environment e."""
        f, h = tr["final"], tr["held"]; x = lambda v: float(v[e]); return f"{'success' if tr['success'][e] else 'FAILED'}: visible {x(tr['before']):.2f} -> {x(tr['after']):.2f}, " + (f"{int(tr['moved'][e])} fresh leaves held aside by up to {100 * x(tr['shift']):.1f} cm, {int(tr['petioles'][e])} petioles in the holder, " if "petioles" in tr else "") + f"grasped {bool(tr['grasped'][e])}, off {bool(tr['detached'][e])} at pull {int(tr['attempts'][e])} with {float(tr['load'][0][e]):.1f} N / {1e3 * float(tr['load'][1][e]):.0f} mN m; fresh leaves: load ratio {x(h['util']):.2f} while held, {x(f['util']):.2f} at the end, strain {100 * x(f['strain']):.1f} %, contact at most {x(f['force']):.1f} N, {x(tr['hold_force']):.2f} N while held, {1e3 * x(tr['back']):.1f} mm from the old pose after release" + (f", torn off: {tr['lost_names'][e]}" if tr["lost_names"][e] else "") + (f", {int(tr['fruit_hits'][e])} pictured fruits hit, up to {1e3 * float(tr['fruit'][e].max()):.0f} mm deep" if tr["fruit_hits"][e] else ", no fruit hit") + (f", hand inside the stalk of {tr['crossed_names'][e]}" if tr["crossed_names"][e] else "")


def _out(T, p, R):
    """Camera pose of a plan (position and rotation of the camera in the plant frame) as a tool pose in the environment frame. T = pose of the plant."""
    p, R = T[0] @ np.asarray(p, float) + T[1], T[0] @ np.asarray(R, float); q, Q = camera_tool(torch.tensor(p, dtype=torch.float32)[None], torch.tensor(R, dtype=torch.float32)[None]); return q[0].numpy().astype(float), _ortho(Q[0])


def _way(g, T):
    """A way to the petiole of a plan in the environment frame."""
    return g and {**g, "p": T[0] @ np.asarray(g["p"], float) + T[1], "q": T[0] @ np.asarray(g["q"], float) + T[1], "base": T[0] @ np.asarray(g["base"], float) + T[1], "R": T[0] @ np.asarray(g["R"], float), "d": T[0] @ np.asarray(g["d"], float)}


def _ortho(R):
    u, _, v = np.linalg.svd(np.asarray(R.cpu() if hasattr(R, "cpu") else R, float)); return u @ v
