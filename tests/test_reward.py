"""Tests of the reward and of the measure "a hand is inside a fruit", for all four tasks of removal_env.py.

  bash scripts/gpu_run.sh -m 5500 -w 900 bash run.sh py tests/test_reward.py --task hidden_old_leaf --plants plant_08_lod1 --organ old_leaf_51 > log 2>&1; grep -a "^\\[reward\\]" log
  --task old_leaf | hidden_old_leaf | runner | fruit      --mode part | bunch | one (hidden task: which plan of tests/hidden_plans.json; one = one hand)      --only finish,nothing,accident,reset,ends,touch
finish     a scripted job that works is replayed in all environments; in four groups of them the hands stop for the rest of the episode: hovering before the leaf, fresh leaves held aside, target grasped,
           target off but still near. Finishing must be worth more than stopping, counted from the moment of the stop, with discount 1 and .99
nothing    hands never move: return about zero       accident   leaf torn off, leaf overloaded, crown rammed, fruit pierced: worse than doing nothing
reset      progress is zero in the first step after a reset of some environments, accidents are paid once per episode, a state that is not finite is an accident as well
ends       cfg.fruit_ends_episode and the end by time, with cfg.terminate
touch      depth inside a fruit against a search over all directions, and with the finger tips driven at a fruit by known distances
"""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--task", default="hidden_old_leaf"); ap.add_argument("--plants", default=""); ap.add_argument("--organ", default=""); ap.add_argument("--mode", default="part"); ap.add_argument("--only", default="finish,nothing,accident,reset,ends,touch"); ap.add_argument("--envs", type=int, default=30); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--db", default=os.path.join(ROOT, "tests/hidden_plans.json")); ap.add_argument("--trace", action="store_true", help="print the potential along the job"); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=False).app
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfgym import fruit_touch as FT, plan_hidden as H, scripted as S  # noqa: E402
from sfgym.organ_view import quat_rot  # noqa: E402
from sfgym.removal_env import RemovalEnv, RemovalEnvCfg  # noqa: E402

RES = []; HOLD = ["hovering before the target", "fresh leaves held aside", "target grasped", "target off but near"]


def say(*a):
    print("[reward]", *a, flush=True)


def check(name, ok, info=""):
    RES.append(bool(ok)); say("PASS" if ok else "FAIL", name, "|", info)


class Record:
    """Rewards and events of every control step since the last reset of all environments, and hands that can be stopped one environment at a time."""

    def __init__(self, env):
        self.env = env; self.clear(); f, r, a = env._get_rewards, env.reset, S.Script.apply; me = self

        def rewards():
            x = f(); me.R.append(x.clone()); me.T.append({k: v.clone() for k, v in env.terms.items()}); me.P.append({k: v.clone() for k, v in env.rew_parts.items()}); me.phi.append(env.phi.clone()); me.vis.append((env.visible if env.cfg.hidden else x * 0).clone()); return x

        def reset(*q, **k):
            out = r(*q, **k); me.clear(); return out

        def apply(script):
            a(script); env.q_target = torch.where(me.stop[:, None], me.q, env.q_target)

        env._get_rewards, env.reset, S.Script.apply = rewards, reset, apply

    def clear(self):
        E, dev = self.env.num_envs, self.env.device; self.R, self.T, self.P, self.phi, self.vis = [], [], [], [], []; self.stop = torch.zeros(E, dtype=torch.bool, device=dev); self.q = self.env.q_target.clone(); self.at = torch.full((E,), -1, dtype=torch.long, device=dev)

    def freeze(self, mask):
        """The hands of these environments stay where they are now, the fingers keep pressing."""
        env, new = self.env, mask & ~self.stop; n = len(env.jid); q = env.q_target.clone(); q[:, :6] = env.robot.data.joint_pos[:, env.jid[:6]]
        if env.cfg.two_hands:
            q[:, n:n + 6] = env.holder.data.joint_pos[:, env.hid[:6]]
        self.q = torch.where(new[:, None], q, self.q); self.stop |= new; self.at[new] = len(self.R)

    def table(self):
        """Rewards (steps, envs) up to the end of the episode (event or time), the step of the end and whether it is a success."""
        T = int(self.env.max_episode_length); R = torch.stack(self.R[:T]); end = torch.stack([t["success"] | t["wrong_organ"] | t["healthy_damaged"] | t["crown_pushed"] | t["invalid"] for t in self.T[:T]]); last = torch.where(end.any(0), end.int().argmax(0), len(R) - 1); w = torch.arange(len(R), device=R.device)[:, None] <= last; ok = torch.stack([t["success"] for t in self.T[:T]]) & w; return R * w, last, ok.any(0)


def ret(R, g, start=None):
    """Discounted sum per environment, counted from step `start` (E,)."""
    t = torch.arange(len(R), device=R.device)[:, None] - (0 if start is None else start[None]); return (R * torch.where(t >= 0, g ** t.clamp(min=0).double(), 0.0)).sum(0)


def replay(env, T, rec, holds):
    """Runs the job that works. holds: (E,) number of the hold point in HOLD, -1 = finish. Returns the step of every hold point in the environments that go on."""
    E, dev = env.num_envs, env.device; at = torch.full((4, E), -1, dtype=torch.long, device=dev); n = torch.zeros(E, dtype=torch.long, device=dev); phase = [""]

    def hit(k, mask):
        new = mask & (at[k] < 0); at[k][new] = len(rec.R); rec.freeze(new & (holds == k))

    def cb(t):
        off = env.terms["detached"]
        if phase[0] in ("after", "go", "open"):
            g = env.grasped if env.cfg.task != "fruit" else (env.q_target[:, 6] < 1e-4) & ((env.of_target(env.plants.grasp_pose)[:, :3] - env.tool_pose[:, :3]).norm(dim=-1) < .02); n[:] = torch.where(g & ~off, n + 1, 0); hit(2, n >= 8)      # a fruit is held by its body, "grasped" is about stalks
        hit(3, off)

    def mark(name):
        phase[0] = name
        if name in ("before", "after"):
            hit(dict(before=0, after=1)[name], torch.ones(E, dtype=torch.bool, device=dev))

    T.play = (lambda old: lambda *a, **k: old(*a, **{**k, "cb": (lambda c: lambda t: (cb(t), c(t) if c else None))(k.get("cb"))}))(H.Teacher.play.__get__(T)); env.play_plan(mark); del T.play
    while len(rec.R) < env.max_episode_length:                                   # the hands stay until the time is over
        q = torch.where(rec.stop[:, None], rec.q, env.q_target); env.step(q); cb(0)
    return at


def job(env, T):
    """A plan that works: env.play_plan(mark) replays it in all environments. Hidden task: from the file; other tasks: the best of one try per environment."""
    c, E = env.cfg, env.num_envs
    if c.hidden:
        k = f"{','.join(c.plants)}/{c.target_organ}/{A.mode}"; p = json.load(open(A.db)).get(k); assert p and p["sig"] == H.sig(c.plant_dir, c.plants), f"no valid plan {k}"; env.play_plan = lambda mark: T.replay([p] * E, mark=mark); return k
    P = env.plants; C = [P.unit_names[0].index(A.organ)] if A.organ else [u for u in range(P.U) if env.is_target_cls[0, u]]; us = torch.tensor([C[e % len(C)] for e in range(E)], device=env.device); T.zero = lambda: [x.zero_() for x in (P.max_util, env.crown_peak, env.fruit_peak)]; T.start(); env.target[:] = us; h = T.pose()
    if c.task == "fruit":
        F = [S.pick_fruit(env, e, int(us[e]), roll=float(np.random.default_rng([A.seed, e]).uniform(.6, 1.5)) * (1 if e // len(C) % 2 else -1)) for e in range(E)]
    else:
        sc = H.Scene(env); G = H.grasp(env, sc, s=(.05, .115), opening=.3, away=False, seed=A.seed); F = []
        for e in range(E):
            i = e // len(C); p, R = G["p"][e, i].cpu().numpy().astype(float), H._ortho(G["R"][e, i]); f = H.peel(p, R, G["side"][e, i].tolist(), opening=.3)
            if c.task == "runner":                                               # folded back over its base, as in tests/test_removal.py
                d = (P.tip_pos[e, us[e]] - P.anchor_pos[e, us[e]]).cpu().numpy(); d = np.array([-np.sign(d[0]) * .7, -.25, .7]); f = f[:4] + [(f[3][0] + .4 + 2.5, p + .30 * d / np.linalg.norm(d), R, 0)]
            F.append(f)
    go = lambda f, e: [(0, *h[e], f[0][3])] + [(t + 1.2, *x) for t, *x in f]

    def run(frames, mark, us):
        T.start(); env.target[:] = us; S0 = [go(f, e)[:2] for e, f in enumerate(frames)]; T.play(S0); mark("before"); mark("go"); T.play(frames, extra=.6)

    run(F, lambda name: None, us); R, last, ok = Record.now.table(); w = env.terms; say(f"     one grasp per environment: {int(ok.sum())} of {E} succeed, target off in {int(w['detached'].sum())}, wrong organ off in {int(w['wrong_organ'].sum())}, damage {int(w['healthy_damaged'].sum())}")
    assert ok.any(), "no scripted grasp works"; e = int(torch.where(ok, -env.fruit_peak.amax(1) * 1e3 - .001 * last, -1e9).argmax()); env.play_plan = lambda mark: run([F[e]] * E, mark, us[e]); return f"{c.task} {P.unit_names[0][int(us[e])]}, grasp {e}"


def t_finish(env, T, rec):
    E, dev = env.num_envs, env.device; name = job(env, T); points = [0, 1, 2, 3] if env.cfg.hidden and env.cfg.two_hands else [0, 2, 3]; holds = torch.tensor([([-1, -1] + points)[e % (len(points) + 2)] for e in range(E)], device=dev); at = replay(env, T, rec, holds); R, last, ok = rec.table(); go = holds < 0; fin = go & ok; tot = ret(R, 1.0); say(f"     {name}: {int(fin.sum())} of {int(go.sum())} finish, after {float(last[fin].float().median()) * env.step_dt:.1f} s; whole episode: finishing {float(tot[fin].median()):+.2f} (discounted {float(ret(R, .99)[fin].median()):+.2f}); parts of environment {int(fin.int().argmax())}: " + ", ".join(f"{k} {float(sum(p[k] for p in rec.P[:int(last[fin.int().argmax()]) + 1])[fin.int().argmax()]):+.2f}" for k in rec.P[0]))
    check("the scripted job works", int(fin.sum()) > .5 * int(go.sum()), f"{int(fin.sum())} of {int(go.sum())}; pictured fruits hit in {int((env.fruit_peak[fin] > env.cfg.fruit_depth).any(1).sum())}: " + ", ".join(f"{env.touch.names[0][i]} {1e3 * float(env.fruit_peak[int(fin.int().argmax()), i]):.0f} mm" for i in range(env.touch.F) if env.fruit_peak[int(fin.int().argmax()), i] > env.cfg.fruit_depth))
    if A.trace:
        e = int(fin.int().argmax()); say("     time:potential/visible share", " ".join(f"{i * env.step_dt:.1f}:{float(rec.phi[i][e]):.2f}/{float(rec.vis[i][e]):.2f}" for i in range(0, int(last[e]) + 1, 8)))
    s = sum(p["progress"] for p in rec.P); d = float((s - (rec.phi[-1] - rec.phi[0])).abs().max()); check("progress adds up to the change of the potential", d < 1e-3, f"largest difference {d:.1e} over {len(rec.P)} steps, potential at the start {float(rec.phi[0].median()):.2f}")
    fruit = torch.stack([p["fruit"] for p in rec.P[:len(R)]]) * (torch.arange(len(R), device=dev)[:, None] <= last)
    for k in points:
        me = holds == k; stopped = me & (at[k] >= 0); early = stopped & ok; stay = stopped & ~early
        if early.any() and not stay.any():
            say(f"     {HOLD[k]}: nobody can wait here, all {int(early.sum())} environments that stopped had success at once (the stalk springs back when the target comes off)"); continue
        if not stay.any():
            check(f"finishing beats stopping: {HOLD[k]}", False, "no environment reached this point"); continue
        info, good = [], True
        for g in (1.0, .99):
            i = fin & (at[k] >= 0); a, b, f = ret(R, g, at[k])[i], ret(R, g, at[k])[stay], ret(fruit, g, at[k])[i]; good &= bool(a.min() > b.max() + .2); info.append(f"discount {g}: finishing {float(a.min()):+.2f} to {float(a.max()):+.2f}" + (f" (this job pierces a fruit on the way, without that {float((a - f).min()):+.2f})" if f.min() < 0 else "") + f", stopping {float(b.min()):+.2f} to {float(b.max()):+.2f}")
        acc = stay & (torch.stack([p["accident"] + p["fruit"] for p in rec.P]).sum(0) < 0); check(f"finishing beats stopping: {HOLD[k]}", good, "; ".join(info) + f" ({int(stay.sum())} environments stopped at {float(at[k][stay].float().median()) * env.step_dt:.1f} s" + (f", {int(early.sum())} more succeeded although stopped" if early.any() else "") + (f", accident in {int(acc.sum())}" if acc.any() else "") + ")")


def t_nothing(env, T, rec):
    env.plants.cfg.randomize = True; torch.manual_seed(A.seed); env.scripted = None; env.reset(); T.steps(env.cfg.episode_length_s); R, last, ok = rec.table(); a, b = ret(R, 1.0), ret(R, .99); rec.none = a, b; check("doing nothing is worth about zero", float(a.abs().max()) < .5 and float(b.abs().max()) < .5 and len(R) == env.max_episode_length, f"{len(R)} steps, random plants: {float(a.min()):+.3f} to {float(a.max()):+.3f}, with discount .99 {float(b.min()):+.3f} to {float(b.max()):+.3f}")


def t_accident(env, T, rec):
    """Synthetic accidents (a leaf let go, a load written into the state) and real ones (closed hand rammed into the crown, hand driven through a fruit)."""
    c, P, E, dev, o = env.cfg, env.plants, env.num_envs, env.device, env.scene.env_origins; P.cfg.randomize = False; env.scripted = None; env.reset(); T.steps(.6); kind = torch.arange(E, device=dev) % 5; leaf = torch.tensor([P.find("leaf", e)[0] for e in range(E)], device=dev); m = torch.zeros_like(P.valid); m[env.row, leaf] = kind == 0; P.release(m); P.max_util[env.row, leaf] = torch.where(kind == 1, 2.0, P.max_util[env.row, leaf]); h = T.pose(); C = ((P.anchor_pos[env.row, leaf] if c.task == "fruit" else env.of_target(P.anchor_pos)) - o).cpu().numpy().astype(float); g = np.random.default_rng(A.seed); ce, ax = env.touch.fruits(); F = []
    own = [i for i, n in enumerate(env.touch.names[0]) if n.startswith("plant_")]                       # C: where the leaves are fixed to the crown (a fruit is fixed to its truss)
    for e in range(E):
        k = int(kind[e])
        if k == 2:
            R = H.rot_x(float(g.uniform(-.5, .5)), float(g.uniform(-1.2, -.3)), 0.).numpy().astype(float); q = C[e] + R[:, 0] * .03 + [0, 0, .02]; F.append([(0, *h[e], 0), (1.0, q - R[:, 0] * .33, R, 0), (1.17, q, R, 0), (1.5, q, R, 0)])
        elif k == 3 and own:
            q = (ce[e, own[(e // 5) % len(own)]] - o[e]).cpu().numpy().astype(float); R = H.rot_x(0., 0.).numpy().astype(float); F.append([(0, *h[e], 0), (1.0, q - R[:, 0] * .2, R, 0), (2.0, q, R, 0), (3.0, q, R, 0)])
        else:
            F.append([])
    T.play(F); T.steps(c.episode_length_s - len(rec.R) * env.step_dt); R, last, _ = rec.table(); a, b = ret(R, 1.0), ret(R, .99); acc = torch.stack([t["wrong_organ"] | t["healthy_damaged"] | t["crown_pushed"] | t["fruit_hit"] for t in rec.T]).any(0); n0, n1 = rec.none if hasattr(rec, "none") else (a[kind == 4], b[kind == 4])
    for k, n in enumerate(["healthy leaf torn off", "healthy leaf overloaded", "crown rammed", "fruit pierced"]):
        i = (kind == k) & acc
        if k == 3 and not own:
            say("     no pictured fruit on this plant"); continue
        check(f"accident is worse than doing nothing: {n}", int(i.sum()) >= .5 * int((kind == k).sum()) and float(a[i].max()) < float(n0.min()) - 1 and float(b[i].max()) < float(n1.min()) - 1, f"{int(i.sum())} of {int((kind == k).sum())} environments; return {float(a[i].min()):+.2f} to {float(a[i].max()):+.2f}, discounted {float(b[i].min()):+.2f} to {float(b[i].max()):+.2f}; doing nothing {float(n0.min()):+.2f} / {float(n1.min()):+.2f}" if i.any() else "did not happen")
    pay = torch.stack([p["accident"] for p in rec.P]).sum(0); check("an accident is paid once", float(pay.min()) >= -c.rew_accident - 1e-3 and float(pay[kind == 0].max()) <= -c.rew_accident + 1e-3, f"{len(rec.P)} steps without an end of the episode: sum {float(pay.min()):.1f}"); save = c.episode_length_s / env.step_dt * (c.rew_time + c.rew_action + c.rew_overload); top = c.rew_reach + c.rew_load + c.rew_detach + c.rew_clear + (c.rew_visible + c.rew_grasp if c.hidden else 0); check("ending early by an accident saves less than it costs", min(c.rew_accident, c.rew_fruit) > max(save, top), f"accident {c.rew_accident}, fruit {c.rew_fruit}, largest sum of all costs of an episode {save:.1f}, whole potential {top:.1f}")


def t_reset(env, T, rec):
    """Partial reset in the middle of a job: no payment for the jump back, everything finite, others untouched, accidents count again."""
    E, dev = env.num_envs, env.device; P = env.plants; P.cfg.randomize = True; env.scripted = None; env.reset(); mode = env.cfg.action_mode; env.cfg.action_mode = "delta"; torch.manual_seed(A.seed); act = torch.zeros(E, env.cfg.action_space, device=dev); act[:, 1] = -1 if env.robot.data.default_root_state[0, 1] > 0 else 1; act[:, 0] = 0; bad, first, other, top = 0, 0.0, 0.0, 0.0; again = 0
    for i in range(90):
        x = act + .3 * torch.randn_like(act); env.step(x); p = env.rew_parts; bad += int((~torch.isfinite(rec.R[-1])).sum())
        if i % 15 == 14:
            ids = torch.nonzero(torch.rand(E, device=dev) < .4)[:, 0]; keep = torch.ones(E, dtype=torch.bool, device=dev); keep[ids] = False; phi = env.phi.clone(); m = torch.zeros_like(P.valid); m[ids, 0] = False; env._reset_idx(ids); env.step(x * 0); first = max(first, float(env.rew_parts["progress"][ids].abs().max()) if len(ids) else 0); other = max(other, float((env.phi - phi)[keep].abs().max())); top = max(top, float(phi.max()))
    check("rewards finite with random motions and partial resets", bad == 0, f"{bad} of {90 * E} not finite, potential up to {top:.2f}"); check("first step after a partial reset pays no progress", first == 0 and other < .5, f"largest {first:.1e}; the other environments go on, their potential changed by {other:.2f} at most in that step"); u = torch.tensor([P.find("leaf", e)[0] for e in range(E)], device=dev); s = []
    for k in range(2):
        env.reset(); T.steps(.2); m = torch.zeros_like(P.valid); m[env.row, u] = True; P.release(m); [env.step(act * 0) for _ in range(5)]; s.append(sum(q["accident"] for q in rec.P))
    env.reset(); env.step(act * 0); X = P.X.clone(); X[P.a_env == 1, 0, 0] = float("nan"); P.X = X; env.cfg.terminate = True; done = env._get_dones()[0]; env.cfg.terminate = False; r = env._get_rewards(); env.reset(); check("a state that is not finite ends the episode and is paid as an accident", bool(done[1]) and int(done.sum()) == 1 and bool(torch.isfinite(r).all()) and abs(float(r[1]) + env.cfg.rew_accident) < .1 and float(r[torch.arange(E, device=dev) != 1].abs().max()) < .1, f"reward {float(r[1]):+.2f}, the others {float(r[2:].min()):+.2f} to {float(r[2:].max()):+.2f}")
    env.cfg.action_mode = mode; check("an accident counts again in the next episode", all(float((x + env.cfg.rew_accident).abs().max()) < 1e-4 for x in s), f"{[round(float(x.mean()), 1) for x in s]}")


def t_ends(env, T, rec):
    """Episodes that really end (cfg.terminate): a pierced fruit does it only with cfg.fruit_ends_episode, time always; afterwards the next episode starts clean."""
    c, E, dev = env.cfg, env.num_envs, env.device; own = [i for i, n in enumerate(env.touch.names[0]) if n.startswith("plant_")]; k = (own or [0])[0]; out = []
    for ends in (False, True):
        env.plants.cfg.randomize = False; env.scripted = None; env.reset(); T.steps(.2); h = T.pose(); q = (env.touch.fruits()[0][:, k] - env.scene.env_origins).cpu().numpy().astype(float); R = H.rot_x(0., 0.).numpy().astype(float); c.terminate, c.fruit_ends_episode = True, ends; hit = torch.zeros(E, dtype=torch.bool, device=dev); stop, win = hit.clone(), hit.clone()

        def cb(t):
            f = env.terms["fruit_hit"]; other = env.terms["wrong_organ"] | env.terms["healthy_damaged"] | env.terms["crown_pushed"] | env.terms["invalid"]; hit.logical_or_(f & ~other); stop.logical_or_(env.reset_terminated & f & ~other); win.logical_or_(env.terms["success"])

        T.play([[(0, *h[e], 0), (1.0, q[e] - R[:, 0] * .15, R, 0), (1.6, q[e], R, 0)] for e in range(E)], cb=cb); out.append((int(hit.sum()), int(stop.sum()), int(win.sum()))); c.terminate, c.fruit_ends_episode = False, False
    check("a pierced fruit ends the episode only when it should", out[0][0] == E and out[0][1] == 0 and out[1][0] == E and out[1][1] == E and out[1][2] == 0, f"switch off: {out[0][0]} of {E} hits, {out[0][1]} ends; switch on: {out[1][0]} hits, {out[1][1]} ends")
    c.terminate, c.action_mode = True, "delta"; env.scripted = None; env.reset(); n = torch.zeros(E, device=dev); bad = 0
    for i in range(env.max_episode_length + 30):
        r, d, late = env.step(torch.zeros(E, c.action_space, device=dev))[1:4]; n += late; bad += int((~torch.isfinite(r)).sum()) + int((d & ~late).sum())
    c.terminate, c.action_mode = False, "absolute"; check("time ends an episode, the next one starts by itself", bool((n == 1).all()) and bad == 0 and int(env.episode_length_buf.max()) < 40, f"{env.max_episode_length} steps, {int(n.sum())} ends in {E} environments, {bad} other ends or rewards not finite")


def t_touch(env, T, rec):
    torch.manual_seed(A.seed); N = 4000; dev = env.device; G = torch.randn(20000, 3, device=dev); G = G / G.norm(dim=-1, keepdim=True); sector = (G @ G[:64].T).argmax(1); err = []
    for h, r in (((.021, .0016, .005), 0.), ((.022, .042, .022), 0.), ((.095, 0, 0), .031)):
        h = torch.tensor(h, device=dev); M = torch.linalg.qr(torch.randn(N, 3, 3, device=dev))[0] * (torch.tensor([.017, .014, .013], device=dev) + .005 * torch.rand(N, 3, device=dev))[..., None]; c = (2 * torch.rand(N, 3, device=dev) - 1) * (h + torch.tensor([0, r, r], device=dev) + .02); d = FT.overlap(c, M, h.expand(N, 3), torch.full((N,), r, device=dev)); f = lambda n, i: torch.einsum("bkc,bnc->bnk", M[i], n).norm(dim=-1) + (n.abs() * h).sum(-1) + r * n[..., 1:].norm(dim=-1) - torch.einsum("bnc,bc->bn", n, c[i]).abs(); t = []
        for i in range(0, N, 500):
            i = slice(i, i + 500); v = torch.full((500, 64), 9., device=dev).scatter_reduce(1, sector.expand(500, -1), f(G.expand(500, -1, -1), i), "amin"); best = v.amin(1)
            for a in v.topk(6, 1, largest=False).indices.T:                      # closer around the best direction of each of the 6 best sectors
                g = torch.where(sector == a[:, None], f(G.expand(500, -1, -1), i), 9.).argmin(1); n = G[g]
                for w in (.02, .006, .002, .0006):
                    q = n[:, None] + w * torch.randn(500, 400, 3, device=dev); q[:, 0] = n; q = q / q.norm(dim=-1, keepdim=True); v, k = f(q, i).min(1); n = q[torch.arange(500, device=dev), k]
                best = torch.minimum(best, v)
            t.append(best)
        t = torch.cat(t); err.append(((d - t) * 1e3)[(t > -.002) & (t < .010)])
    e = torch.cat(err); check("depth of a box or cylinder in an ellipsoid", float(e.abs().mean()) < .3 and float(e.max()) < 3 and float(e.min()) > -.05, f"{len(e)} random poses from 2 mm apart to 10 mm deep: mean error {float(e.abs().mean()):.2f} mm, {float(e.min()):.2f} to {float(e.max()):.2f} mm")
    env.scripted = None; env.plants.cfg.randomize = False; env.reset(); T.steps(.2); o = env.scene.env_origins; far = float(env.touch().max()); c, M = env.touch.fruits(); own = [i for i, n in enumerate(env.touch.names[0]) if n.startswith("plant_")]
    if not own:
        say("     no pictured fruit on this plant"); return
    turn = lambda t, v: quat_rot(torch.cat([-t[:, 3:6], t[:, 6:]], -1)[(slice(None),) + (None,) * (v.dim() - 2)].expand(*v.shape[:-1], 4), v); h = T.pose(); k = own[0]; R = H.rot_x(0., 0.).numpy().astype(float); q = (c[:, k] - o).cpu().numpy().astype(float); front = float((M[0, k].cpu() @ torch.tensor(R[:, 0], dtype=torch.float32)).norm()); in_ = np.linspace(-.004, .010, env.num_envs); f = [q[e] - R[:, 0] * (front + .117 - H.TOOL - in_[e]) for e in range(env.num_envs)]
    T.play([[(0, *h[e], 0), (1.0, f[e], R, 0), (1.5, f[e], R, 0)] for e in range(env.num_envs)], extra=.3); D = env.touch(); d = D[:, k, 0]; t = env.tool_pose; x = turn(t, c[:, k] - t[:, :3]); want = (.117 - H.TOOL + turn(t, M[:, k])[..., 0].norm(dim=-1) - x[:, 0]).clamp(min=0)           # tips end 117 mm in front of the palm
    say(f"     tips past the front of the fruit {[round(1e3 * float(v), 1) for v in want[::5]]} mm, measured {[round(1e3 * float(v), 1) for v in d[::5]]} mm"); check("finger tips driven at a fruit", far == 0 and float((d - want).abs().max()) < .001 and float(d.max()) > .008, f"no overlap at the start, largest difference {1e3 * float((d - want).abs().max()):.2f} mm at depths up to {1e3 * float(d.max()):.1f} mm"); hit = (D > env.cfg.fruit_depth).any(2).any(1); check("fruit_hit follows the depth limit", bool((env.terms["fruit_hit"] == hit).all()) and 0 < int(hit.sum()) and not env.terms["success"].any(), f"reported in {int(env.terms['fruit_hit'].sum())} of {env.num_envs}, this fruit deeper than {1e3 * env.cfg.fruit_depth:.0f} mm in {int((d > env.cfg.fruit_depth).sum())}, some fruit in {int(hit.sum())}")


def main():
    c = RemovalEnvCfg(); c.task = A.task; c.scene.num_envs = A.envs; c.plants = tuple(p for p in A.plants.split(",") if p); c.target_organ = A.organ if A.task == "hidden_old_leaf" else ""; c.two_hands = A.task == "hidden_old_leaf" and A.mode != "one"; c.visuals = False; c.terminate = False; c.action_mode = "absolute"; env = RemovalEnv(c); T = H.Teacher(env, say); rec = Record.now = Record(env); say("task", c.task, "plants", c.plants, f"{env.plants.A // A.envs} organs, {len([n for n in env.touch.names[0] if n.startswith('plant_')])} pictured fruits on the plant and {len(env.side_fruit)} of the neighbours; terms", sorted(env.terms))
    for k in A.only.split(","):
        try:
            globals()["t_" + k](env, T, rec)
        except Exception:
            traceback.print_exc(); check(k, False, "exception, see the log")
    say(f"{sum(RES)} of {len(RES)} checks passed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED to run")
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if RES and all(RES) else 1)
