"""Scripted motions of the floating grippers: key frames per environment, evaluated at every physics step. Used by the tests and the demos.
Positions are those of the point TOOL = 103 mm in front of the palm, for both hands."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .floating_gripper import OPEN, TOOL


def frame(z, approach):
    """Tool frame that holds a stalk with direction z between the pads, approaching along `approach`."""
    z = np.asarray(z, float); z = z / np.linalg.norm(z); x = np.asarray(approach, float); x = x - z * x.dot(z); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z], 1)


class Script:
    """frames[e] = list of (t, position, rotation matrix, opening 0..1) in the environment frame; the pose is interpolated, the gripper switches.
    holder: the same for the second hand (cfg.two_hands), its opening is interpolated too. An empty list leaves a hand where it was told to be.
    smooth: seconds of moving average over the joint targets (rounds the corners of the path)."""

    def __init__(self, env, frames, holder=None, smooth=0.0):
        self.env, self.t, self.E, self.dt = env, 0.0, env.num_envs, env.physics_dt; hands = [(env.robot, env.jid, frames, False)] + ([(env.holder, env.hid, holder, True)] if holder else []); self.T = max((f[-1][0] for h in hands for f in h[2] if f), default=0.0); n = int(np.ceil(self.T / self.dt)) + 2; q0 = env.q_target.cpu().numpy(); Q = np.repeat(q0[:, None], n, 1); ts = np.arange(n) * self.dt; o = 0; w = int(round(smooth / self.dt)) | 1
        for art, ids, fr, ramp in hands:
            rs = art.data.default_root_state[0].cpu().numpy(); bp, bR = rs[:3], Rotation.from_quat(rs[[4, 5, 6, 3]]).as_matrix(); half = float(art.data.default_joint_pos[0, ids[6]])
            for e, f in enumerate(fr):
                if f:
                    J = track(f, ts, bp, bR, half, ramp); Q[e, :, o:o + 8] = J
                    if w > 1:
                        k = np.pad(J[:, :6], ((w // 2, w // 2), (0, 0)), mode="edge"); c = np.cumsum(np.r_[np.zeros((1, 6)), k], 0); Q[e, :, o:o + 6] = (c[w:] - c[:-w]) / w
            o += len(ids)
        self.Q = torch.tensor(Q, dtype=torch.float32, device=env.device); env.scripted = self.apply

    def apply(self):
        self.env.q_target = self.Q[:, min(int(round(self.t / self.dt)), self.Q.shape[1] - 1)].clone(); self.t += self.dt


def track(f, ts, bp, bR, half, ramp):
    """Joint positions (time, 8) of a floating gripper with base pose bp, bR for the key frames f."""
    T = np.array([x[0] for x in f], float); T = T + 1e-6 * np.arange(len(T)); P = np.array([x[1] for x in f], float); G = np.array([x[3] for x in f], float); t = np.clip(ts, T[0], T[-1]); p = np.stack([np.interp(t, T, P[:, i]) for i in range(3)], 1); R = Slerp(T, Rotation.from_matrix(np.array([x[2] for x in f])))(t).as_matrix() if len(f) > 1 else np.repeat(np.asarray(f[0][2])[None], len(ts), 0)
    g = np.interp(t, T, G) if ramp else G[np.maximum(np.searchsorted(T, t + 1e-9, "right") - 1, 0)]; a = np.unwrap(Rotation.from_matrix(bR.T @ R).as_euler("ZYX"), axis=0); x = (p - R[:, :, 0] * TOOL - bp) @ bR; return np.concatenate([x, a, g[:, None] * half, -g[:, None] * half], 1)


def stalk_point(env, e, u, s):
    """Position and direction (environment frame) of the stalk of unit u at arc length s from the attachment."""
    P = env.plants; o = env.scene.env_origins[e].cpu().numpy(); L = P.links(P.sl)[e, u].cpu().numpy(); sv = P.sv[e, u].cpu().numpy(); n = int(P.sm[e, u].sum()); acc = 0.0
    for i in range(n):
        ln = sv[i, 0]; d = Rotation.from_quat(L[i, 3:]).as_matrix()[:, 0]
        if s <= acc + ln or i == n - 1:
            return L[i, :3] - o + d * min(s - acc, ln), d
        acc += ln


def grasp_stalk(env, e, u, s, approach=(0, 1, 0), insert=.002, back=.08, t0=0.0, opening=.3):
    """Key frames: wait in front, go in open, close. Returns frames, closing pose, rotation and the end time."""
    p, d = stalk_point(env, e, u, s); R = frame(d if d[2] > 0 else -d, approach); p = p + R[:, 0] * insert; q = p - R[:, 0] * back; w = opening; return [(t0, q, R, w), (t0 + .5, q, R, w), (t0 + 1.2, p, R, w), (t0 + 1.3, p, R, 0), (t0 + 1.7, p, R, 0)], p, R, t0 + 1.7


def peel_direction(env, e, u, s):
    """Sideways, a little out and up: bends the attachment instead of pulling along the stalk, away from the middle of the plant."""
    p, _ = stalk_point(env, e, u, s); a = env.plants.anchor_pos[e, u].cpu().numpy() - env.scene.env_origins[e].cpu().numpy(); return np.array([1.0 if p[0] > a[0] else -1.0, -.4, .5])


def pull(env, e, u, s, direction, dist=.15, speed=.08, **kw):
    """Grasp the stalk at s and pull it away in a straight line."""
    f, p, R, t = grasp_stalk(env, e, u, s, **kw); d = np.asarray(direction, float); d /= np.linalg.norm(d); return f + [(t + dist / speed, p + d * dist, R, 0)]


def width(env, e, u):
    """Largest diameter of a fruit unit in metres."""
    return float(env.plants.width[e, u])


def pick_fruit(env, e, u, roll=1.4, dist=.12, bend_first=True, back=.10, approach=(0, 1, 0)):
    """Hold the fruit body from the aisle; roll it about the tool axis around the calyx (bend), then draw it down."""
    P = env.plants; o = env.scene.env_origins[e].cpu().numpy(); w = min(1.0, (.5 * width(env, e, u) + .006) / OPEN); c = P.base_pose[e, u, :3].cpu().numpy() - o; g = P.grasp_pose[e, u, :3].cpu().numpy() - o; ax = g - c; ax /= np.linalg.norm(ax); R = frame(-ax, approach); x = R[:, 0]; p = g + x * .003 - ax * .007; q = p - x * back
    f = [(0, q, R, w), (.5, q, R, w), (1.3, p, R, w), (1.4, p, R, 0), (1.9, p, R, 0)]; t = 1.9
    if bend_first:
        for i in range(1, 9):
            Q = Rotation.from_rotvec(x * roll * i / 8).as_matrix(); f.append((t + .1 * i, c + Q @ (p - c), Q @ R, 0))
        t += .8; p, R = f[-1][1], f[-1][2]
    d = -x * .5 + np.array([0, 0, -1.0]) if bend_first else ax; d /= np.linalg.norm(d); return f + [(t + dist / .08, p + d * dist, R, 0)]
