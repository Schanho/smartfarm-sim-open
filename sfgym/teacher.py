"""A scripted hand picks ripe fruits and shows a policy how it is done (used by train.py --teach). With cfg.policy_obs "real" it follows only what the policy sees (only the way of picking, one per fruit, see settle(), is looked up by the number of the fruit), otherwise the exact state.

PPO alone needs far more samples than this scene gives (1,000 to 3,000 control steps per second): in 100 iterations its hand did not even come near a fruit. So the policy first copies a scripted hand and PPO improves
the copy afterwards.

  T = PickTeacher(env); record(T, n, explore=1, keep=False)      tries every way of picking (OPTIONS: direction of approach x roll of the wrist) on every ripe fruit
  record(T, 1, explore=2, keep=False); T.settle()                  tries the three best ones per fruit more often, then keeps the best one
  data = record(T, rounds, noise=..., policy=...)  observations and the actions the teacher would take there; the hand is pushed off its way or led by a policy meanwhile, the teacher always shows the way back
  clone(actor, data)                               least squares fit of the policy network

The motion is the one of scripted.pick_fruit: open hand in front of the fruit, forward, close, roll the fruit about its calyx (that takes most of the holding force away), draw it down. The teacher follows the fruit until the
fingers close. A hand that closed on nothing goes back and tries again."""
from __future__ import annotations

import math

import torch

from .floating_gripper import OPEN, TOOL
from .organ_view import quat_rot

OPTIONS = [(yaw, roll, back) for back in (0.0,) for yaw in (-.45, 0.0, .45) for roll in (-1.4, -.8, .8, 1.4)]            # rad, rad, m; yaw > 0: the hand comes from the left and looks to the right; back: the finger tips stay so much further in front, for a fruit with another one close behind it
OVER = .6                                         # the pull begins when this share of the roll is done: with a sharp change from roll to pull the copy stopped in between
CALYX = .0185                                     # m from the middle of a ripe fruit up to its calyx, about which the hand rolls (a camera does not tell it, so one number for all in policy_obs "real")
EARLY, NEAR = 4, 2.5                              # the fingers close so many control steps before the end of the way in, if the hand stands closer to it than NEAR (in units of the largest action)
BACK, IN, PULL, SPEED, GAP, TURN = .10, 1.8, .12, .10, .006, 1.6       # m in front of the fruit, s to go in (slowly: at .5 s the fingers pushed the fruits of a cluster aside and closed on nothing), m to draw down, m/s, m of room between the open fingers and the fruit on each side, rad/s of the roll


def _mat(ax, a):
    """Rotation matrices about the unit vectors ax (N, 3) by the angles a (N,)."""
    x, y, z = ax.unbind(-1); O = torch.zeros_like(x); K = torch.stack([O, -z, y, z, O, -x, -y, x, O], -1).view(-1, 3, 3); s, c = a.sin()[:, None, None], a.cos()[:, None, None]; return torch.eye(3, device=ax.device) + s * K + (1 - c) * (K @ K)


class PickTeacher:
    def __init__(self, env):
        c = env.cfg; assert c.task == "fruit" and c.action_mode == "delta" and not c.two_hands and c.robot_kind == "std", "the teacher drives the floating gripper in the fruit task, action_mode delta"
        self.env, self.dev, self.E = env, env.device, env.num_envs; r = env.robot.data.default_root_state[:, :7]; self.bp = r[:, :3]; q = r[:, [4, 5, 6, 3]]; self.bR = torch.stack([quat_rot(q, torch.eye(3, device=self.dev)[i].expand(self.E, 3)) for i in range(3)], -1); self.dt = env.step_dt; self.opt = torch.tensor(OPTIONS, device=self.dev); self.asset = torch.tensor(env.plants.asset_of, device=self.dev)
        self.won, self.tried = (torch.zeros(len(env.variants), env.plants.U, len(OPTIONS), device=self.dev) for _ in range(2)); self.way = None; self.s = torch.zeros(self.E, device=self.dev); self.over = torch.zeros(self.E, device=self.dev); self.hold, self.wrong = (torch.zeros(self.E, dtype=torch.bool, device=self.dev) for _ in range(2)); self.k = torch.zeros(self.E, dtype=torch.long, device=self.dev); self.shape = [torch.zeros(self.E, 3, device=self.dev), torch.zeros(self.E, 3, device=self.dev), torch.zeros(self.E, 3, 3, device=self.dev)]

    def best(self):
        """Option with the best share of successes for every (plant variant, fruit); few trials pull the share towards 0.3."""
        return ((self.won + .6) / (self.tried + 2)).argmax(-1)

    def settle(self, less=.08):
        """From now on one way per fruit: a policy cannot copy a hand that does it differently every time. It sees where the fruit is but not which one of a cluster, so neighbours should be picked alike: one way for all fruits
        if that costs less than `less` of the successes, otherwise the same roll for all (with a roll of its own for every fruit the copy stopped half way, at the smaller one), otherwise its sense, otherwise the best way of every fruit."""
        p = (self.won + .6) / (self.tried + 2); m = self.tried.sum(-1) > 0; K = len(OPTIONS); R = [o[1] for o in OPTIONS]; free = float(p.amax(-1)[m].mean())
        for sets in ([[k] for k in range(K)], [[k for k in range(K) if R[k] == g] for g in sorted(set(R))], [[k for k in range(K) if (R[k] > 0) == g] for g in (True, False)], [list(range(K))]):
            v = [float(p[..., g].amax(-1)[m].mean()) for g in sets]; b = max(range(len(sets)), key=v.__getitem__)
            if v[b] >= free - less:
                g = torch.tensor(sets[b], device=self.dev); self.way = g[p[..., g].argmax(-1)]; return self.way

    def begin(self, ids, explore=0):
        """New episode in the environments ids. explore 1: the option that was tried least, 2: the same among the three best ones of the fruit, 0: the best one."""
        a, t = self.asset[ids], self.env.target[ids]; self.s[ids] = 0; self.over[ids] = 0; self.hold[ids] = self.wrong[ids] = False
        if explore:
            n = self.tried[a, t] + torch.rand(len(ids), len(OPTIONS), device=self.dev) * 3
            if explore == 2:
                p = (self.won[a, t] + .6) / (self.tried[a, t] + 2); n = torch.where(p >= p.topk(3, -1).values[:, -1:], n, 1e9)
            self.k[ids] = n.argmin(-1)
        else:
            self.k[ids] = (self.way if self.way is not None else self.best())[a, t]

    def score(self, ids, win):
        self.tried.index_put_((self.asset[ids], self.env.target[ids], self.k[ids]), torch.ones(len(ids), device=self.dev), accumulate=True); self.won.index_put_((self.asset[ids], self.env.target[ids], self.k[ids]), win.float(), accumulate=True)

    def path(self, s):
        """Tool point (E, 3) and rotation (E, 3, 3), relative to the environment, at the time s (E,) of the path: 0 to IN on the way in, then the roll about the calyx and the pull."""
        c, g, R = self.shape; roll, back = self.opt[self.k][:, 1], self.opt[self.k][:, 2]; x, z = R[..., 0], R[..., 2]; p = g + (.003 - back)[:, None] * x + .007 * z; rt = roll.abs() / TURN; ang = roll * ((s - IN) / rt).clamp(0, 1); Q = _mat(x, ang); d = -.5 * x - torch.tensor([0, 0, 1.0], device=self.dev); d = d / d.norm(dim=-1, keepdim=True)
        p = p - x * BACK * (1 - s / IN).clamp(0, 1)[:, None]; return c + (Q @ (p - c)[..., None])[..., 0] + d * (SPEED * (s - IN - OVER * rt)).clamp(0, PULL)[:, None], Q @ R

    def joints(self, s):
        """Joint targets of the hand (E, 6) for path(s)."""
        p, R = self.path(s); M = self.bR.transpose(1, 2) @ R; t = (self.bR.transpose(1, 2) @ (p - TOOL * R[..., 0] - self.bp)[..., None])[..., 0]; return torch.cat([t, torch.stack([torch.atan2(M[:, 1, 0], M[:, 0, 0]), torch.asin((-M[:, 2, 0]).clamp(-1, 1)), torch.atan2(M[:, 2, 1], M[:, 2, 2])], -1)], -1)

    def look(self):
        """Where the fruit is and how the hand would stand in front of it. With policy_obs "real" only from what the policy can see (E.seen: the measured place with its error, as it was before the fingers closed; the fruit
        hangs straight down): decisions taken from the true place and tilt could not be copied, the copy stopped in front of the fruit and did not know when to close."""
        E, P = self.env, self.env.plants; yaw = self.opt[self.k][:, 0]; c, g = E.of_target(P.base_pose)[:, :3], E.of_target(P.grasp_pose)[:, :3]; ax = g - c; n = ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if E.cfg.policy_obs == "real":
            g = E.seen; z = torch.zeros_like(ax); z[:, 2] = 1; c = g + CALYX * z
        else:
            z = -ax / n; free = (~self.hold)[:, None]; g, c = torch.where(free, g, self.shape[1] + E.scene.env_origins), torch.where(free, c, self.shape[0] + E.scene.env_origins); z = torch.where(free, z, self.shape[2][..., 2])
        x = torch.stack([yaw.sin(), yaw.cos(), 0 * yaw], -1); x = x - z * (x * z).sum(-1, keepdim=True); x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6); o = E.scene.env_origins; self.shape = [c - o, g - o, torch.stack([x, torch.linalg.cross(z, x), z], -1)]; return (g - E.tool_pose[:, :3]).norm(dim=-1)

    def place(self, rt):
        """How far the hand is (E,), as the time s of the path in joints(). On the way in: how far it is from the end of it, along the approach. With the fruit in the hand: the angle that it has rolled, after the roll the way it
        has pulled. Not the nearest point of the path: a hand that rolled faster than it moved was then told to roll back, and the copy stood still in between."""
        c, g, R = self.shape; q = self.env.q_target; o = torch.zeros_like(q[:, 0]); e = lambda a, n: _mat(torch.stack([o + (i == n) for i in range(3)], -1), a); M = self.bR @ e(q[:, 3], 2) @ e(q[:, 4], 1) @ e(q[:, 5], 0); p = self.bp + (self.bR @ q[:, :3, None])[..., 0] + TOOL * M[..., 0]
        end = lambda s: self.path(s)[0]; a = IN + ((p - end(o + IN)) * R[..., 0]).sum(-1) * IN / BACK; y = M[..., 1]; turned = torch.atan2((y * R[..., 2]).sum(-1), (y * R[..., 1]).sum(-1)) * self.opt[self.k][:, 1].sign(); r = turned / TURN; d = self.path(o + IN + rt + 1)[0] - self.path(o + IN + rt)[0]
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6); s0 = IN + torch.maximum(rt, OVER * rt); pull = s0 + ((p - end(s0)) * d).sum(-1) / SPEED; b = IN + torch.where(r > rt - .05 / TURN, torch.maximum(r, pull - IN), r); return torch.where(self.hold, b.clamp(min=IN), a.clamp(0, IN))

    def act(self):
        """Actions (E, 8) in [-1, 1]. What the hand does next follows from what is there now (pose, fingers, fruit), never from a clock: a policy cannot see a clock, and copying a hand with one taught it opposite things for the
        same situation. The two marks that last longer (hold, wrong) can be told from the present picture in nearly all cases.
          open                                  onto the way in and along it; close at its end
          closed, as wide as the fruit          roll and pull
          closed on nothing                     back, closed, until the fruits are out of reach, open there and try again
          closed on something else              open
        All limits lie well away from the values that the hand really takes: with "closed" below half a millimetre the finger command of the copy drifted over the limit, and it was told to begin again.
        Whether the fingers stand still is not asked: one picture does not show it, and the engine reports .3 m/s for fingers that press and do not move."""
        E = self.env; dt = self.dt; w = E.seen_width() if E.cfg.policy_obs == "real" else E.of_target(E.fruit_width); wide = (.5 * w + GAP).clamp(max=OPEN); f = E.q_target[:, 6:8].abs().mean(1); gap = E.robot.data.joint_pos[:, E.fid].abs().sum(1)
        shut = f < .25 * w; full = shut & (gap > .45 * w) & (gap < 1.3 * w); had = self.hold; d = self.look(); self.hold = full & (had | (d < .025)); self.wrong = (self.wrong | full & ~self.hold) & (f < .85 * wide); near = d < .07; closed = f < .7 * wide; none = shut & (gap < .45 * w)
        rt = self.opt[self.k][:, 1].abs() / TURN; end = IN + torch.maximum(rt, OVER * rt + PULL / SPEED); hi = torch.where(self.hold, end, IN); s = self.s = self.place(rt); best = ((self.joints(s) - E.q_target[:, :6]) / E.scale[:6]).norm(dim=-1)
        back = none & ~self.wrong & near; closing = closed & near & ~self.hold & ~self.wrong & ~none; ready = f > .85 * wide; go = (self.hold | ready & ~closed) * (1.5 - .5 * best).clamp(.3, 1) * dt; there = ~closed & (s >= hi - EARLY * dt) & (best < NEAR) & ~self.hold
        q = self.joints(torch.where(back, 0.0, torch.where(closing, hi, torch.minimum(s + go, hi)))); grip = torch.where(self.hold | back | closing | there, 0.0, wide); self.over = torch.where(self.hold & (s >= end - dt), self.over + dt, 0.0)
        return ((torch.cat([q, grip[:, None], -grip[:, None]], -1) - E.q_target) / E.scale).clamp(-1, 1)


def record(T, rounds, noise=0.0, policy=None, share=0.5, explore=0, keep=True, say=print):
    """`rounds` episodes per environment. noise: pushes on the actions (0 to 1, another strength in every environment); policy: leads the hand in this share of the environments, the actions stored are those of the teacher.
    Returns (dict of observations (N, .), actions (N, 8)) of all steps up to the end of the episode. Without a policy only successful episodes are kept (target in the hand, nothing hurt, no other ripe fruit off)."""
    E = T.env; dev = E.device; n = E.num_envs; obs = E.reset()[0]; ids = torch.arange(n, device=dev); T.begin(ids, explore); O, A, I = [], [], []; ep = ids.clone(); top = n; good = torch.zeros(n * rounds, dtype=torch.bool, device=dev); left = torch.full((n,), rounds, device=dev); lead = torch.rand(n, device=dev) < share if policy is not None else torch.zeros(n, dtype=torch.bool, device=dev); amp = noise * torch.rand(n, 1, device=dev); push = torch.zeros(n, E.cfg.action_space, device=dev); tot = win = 0; bad = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(rounds * E.max_episode_length + 5):
        a = T.act(); live = left > 0
        if keep:
            O.append({k: v.clone() for k, v in obs.items()}); A.append(a.clone()); I.append(torch.where(live, ep, -1))
        push = .9 * push + amp * torch.randn_like(push); go = a + push                                 # pushes that last about ten steps
        if policy is not None:
            go = torch.where(lead[:, None], policy(obs) + .3 * push, go)
        E.episode_length_buf[T.over > .5] = E.max_episode_length                    # do not wait for the end of a hopeless episode
        t = E.target.clone(); obs, _, done, late, _ = E.step(go); end = torch.nonzero((done | late))[:, 0]
        for k in ("other_ripe", "bumped", "fruit_hit"):                          # at any time of the episode, as in train.py play()
            if k in E.terms:
                bad = bad | E.terms[k]
        if len(end):
            ok = E.terms["success"][end] & ~bad[end]; m = live[end]; new = E.target[end].clone(); E.target[end] = t[end]
            if explore and m.any():
                T.score(end[m], ok[m])
            E.target[end] = new; good[ep[end[m]]] = ok[m]; tot += int(m.sum()); win += int((ok & m).sum()); left[end] -= 1; more = end[left[end] > 0]; ep[more] = torch.arange(top, top + len(more), device=dev); top += len(more); T.begin(end, explore); push[end] = 0; bad[end] = False
            if policy is not None:
                lead[end] = torch.rand(len(end), device=dev) < share
        if not (left > 0).any():
            break
    say(f"{tot} episodes, {win / max(tot, 1):.0%} successful" + (f", {share:.0%} led by the policy" if policy is not None else f", pushes up to {noise}" if noise else ""))
    if not keep:
        return None
    I = torch.cat(I); m = I >= 0
    if policy is None:
        m &= good[I.clamp(min=0)]
    return {k: torch.cat([o[k] for o in O])[m] for k in O[0]}, torch.cat(A)[m]


def clone(actor, data, steps=6000, batch=8192, lr=1e-3, std=.12, say=print):
    """Fit the actor (rsl_rl MLPModel) to the recorded actions. The normaliser of the inputs is taken from the data and kept."""
    from tensordict import TensorDict
    O = {k: torch.cat([d[0][k] for d in data]) for k in actor.obs_groups}; Y = torch.cat([d[1] for d in data]); X = torch.cat(list(O.values()), -1); n = len(Y); N = actor.obs_normalizer; N._mean.copy_(X.mean(0, keepdim=True)); N._var.copy_(X.var(0, keepdim=True)); N._std.copy_(X.std(0, keepdim=True)); N.count.fill_(n); N.until = n; opt = torch.optim.Adam(actor.mlp.parameters(), lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr * .05); avg = 0.0
    for i in range(steps):
        j = torch.randint(0, n, (batch,), device=Y.device); loss = torch.nn.functional.smooth_l1_loss(actor(TensorDict({k: v[j] for k, v in O.items()}, batch_size=[batch])), Y[j], beta=.3); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); avg = .99 * avg + .01 * float(loss) if i else float(loss)
        if (i + 1) % (steps // 3) == 0:
            say(f"copying: step {i + 1}, {n} examples, loss {avg:.4f}")
    with torch.no_grad():
        (getattr(actor.distribution, "std_param", None) if hasattr(actor.distribution, "std_param") else actor.distribution.log_std_param).fill_(std if hasattr(actor.distribution, "std_param") else math.log(std))
