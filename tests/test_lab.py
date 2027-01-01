"""Tests of the lab mock-up environment (sfgym/lab_env.py): one Isaac launch, no camera.

  bash scripts/gpu_run.sh -m 5000 -w 900 bash run.sh py tests/test_lab.py > /tmp/test_lab.log 2>&1; grep -a "^\\[test\\]" /tmp/test_lab.log
  options: --layout b|a   --envs 84   --only hang,pull,pick,rules,idle,reset   --seed 0
hang   every spray keeps the shape of the photo and nothing comes off by itself
pull   a known force takes a fruit off at the configured threshold
pick   the scripted hand of teacher.py takes a third of the ripe fruits or more without hurting the plant or losing another ripe fruit, and every one of them at least once; prints how often each one works
idle   waiting earns nothing, random actions do not blow the scene up
rules  a fruit that falls down is no harvest, the hand of a policy stays in its work space, what a real robot can measure is finite and close to the truth
reset  everything is back in place after a reset
--camera [folder]  instead of all these: 4 environments with the wrist camera and a fixed camera, lamps of random brightness; writes the pictures there (default /tmp/sfs/lab/cam). Needs -m 6000
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--layout", default="b"); ap.add_argument("--envs", type=int, default=84); ap.add_argument("--only", default="hang,pull,pick,rules,idle,reset"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--json", default=""); ap.add_argument("--camera", nargs="?", const="/tmp/sfs/lab/cam", default=""); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=bool(A.camera)).app
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfgym import scripted as S  # noqa: E402
from sfgym.lab_env import LabEnv, LabEnvCfg  # noqa: E402
from sfgym.organ_view import quat_rot  # noqa: E402
from sfgym.teacher import OPTIONS, PickTeacher, record  # noqa: E402

RES, OUT = [], {}


def say(*a):
    print("[test]", *a, flush=True)


def check(name, ok, info=""):
    RES.append(bool(ok)); say("PASS" if ok else "FAIL", name, "|", info)


def run(env, seconds, cb=None):
    for i in range(int(round(seconds / env.step_dt))):
        env.step(env.q_target if env.cfg.action_mode == "absolute" else torch.zeros_like(env.actions))
        if cb:
            cb((i + 1) * env.step_dt)


def idle(env):
    env.scripted = None; env.reset()


def t_hang(env):
    P = env.plants; P.cfg.randomize = False; idle(env); X0 = P.X[..., :3].clone(); d = []; run(env, 4.0, lambda t: d.append(((P.X[0, :, :3] - X0[0]).norm(dim=-1).max()).item())); X1 = P.X[..., :3].clone(); m = (X1 - X0).norm(dim=-1).amax(1) * 1e3; run(env, 1.0); dr = float((P.X[..., :3] - X1).norm(dim=-1).max()) * 1e3; k = P.a_env == 0; worst = sorted(((float(v), P.view.prim_paths[i].split("envs/env_0/")[1]) for i, v in enumerate(m.tolist()) if k[i]), reverse=True)[:4]; nm = [f"{env.cfg.plants[int(n.split('/')[0].split('_')[1])]} {v:.1f}" for v, n in worst]
    check("hangs in the shape of the photo (nominal)", float(m.max()) < 5 and dr < .3 and not P.detached.any(), f"largest move of a link after 4 s in mm: {', '.join(nm)}; drift in the fifth second {dr:.2f} mm; off: {sorted({env.fruit_name(0, u) for u in range(P.U) if P.detached[0, u]})}; highest load ratio {float(P.max_util.max()):.2f}")
    P.cfg.randomize = True; torch.manual_seed(A.seed); idle(env); run(env, 5.0); f = P.grasp_pose[..., :3] - env.scene.env_origins[:, None]; f0 = f[:, :].median(0).values; sp = (f - f0).norm(dim=-1)[P.is_fruit]; check("nothing comes off by itself (random shapes)", not P.detached.any(), f"{int(P.detached.sum())} of {int(P.valid.sum())} organs off after 5 s, fruits stand {1e3 * float(sp.median()):.0f} mm (median) from the middle position, at most {1e3 * float(sp.max()):.0f} mm")


def t_pull(env):
    """Slowly rising force on one ripe fruit per environment, in the direction that its wire has at the start (fixed in space: a force that turns with the fruit whips it round)."""
    P = env.plants; P.cfg.randomize = False; idle(env); run(env, 1.0); us = P.find("ripe_fruit"); us = [us[e % len(us)] for e in range(env.num_envs)]; F = torch.zeros(P.A, P.view.max_links, 3, device=env.device); t = [0.0]; at = {}
    dz = [list(P.view.get_metatype(int(P.ua[e, u])).link_names).index(P.unit_names[e][u] + "_dz") for e, u in enumerate(us)]; D = torch.stack([quat_rot(P.X[P.ua[e, u], dz[e]][None, 3:], torch.tensor([[1.0, 0, 0]], device=env.device))[0] for e, u in enumerate(us)]); lim0 = {k: P.par[k].clone() for k in ("f_pull", "bend_ratio")}; bend = torch.zeros(env.num_envs)

    def hook():
        t[0] += env.physics_dt; F[:] = 0
        for e, u in enumerate(us):
            if P.detached[e, u]:
                at.setdefault(e, 4.0 * t[0]); continue
            F[P.ua[e, u], P.ul[e, u]] = D[e] * 4.0 * t[0]; bend[e] = float(P.bend[e, u] / P.bend_full[e, u])
        P.view.apply_forces_and_torques_at_position(F, torch.zeros_like(F), None, P.all, True)

    env.scripted = hook; run(env, 4.5); env.scripted = None; want = [float(lim0["f_pull"][e, u] * (1 - (1 - lim0["bend_ratio"][e, u]) * min(float(bend[e]), 1))) for e, u in enumerate(us)]; bad = [(env.fruit_name(e, u), round(at.get(e, 0), 1), round(want[e], 1)) for e, u in enumerate(us) if e not in at or abs(at[e] / want[e] - 1) > .2]; v = list(at.values())
    check("a fruit comes off at the configured force", not bad, f"{len(at)} of {len(us)} off at {np.mean(v) if v else 0:.1f} N applied (threshold {float(lim0['f_pull'][0, us[0]]):.1f} N straight, {np.mean(want):.1f} N on average with the bend at that moment)" + (f"; wrong (fruit, applied, threshold): {sorted(set(bad))[:4]}" if bad else "")); o = P.detached.clone(); o[torch.arange(env.num_envs), torch.tensor(us)] = False; check("only this fruit comes off", not o.any(), str([(e, env.fruit_name(e, u)) for e, u in torch.nonzero(o)[:4].tolist()]))


def t_pick(env):
    """Every ripe fruit in the 12 ways of teacher.py (direction of approach, roll of the wrist), random thresholds, stiffness and shapes; the hand follows the fruit until the fingers close."""
    P, c = env.plants, env.cfg; old = c.action_mode, c.terminate; c.action_mode, c.terminate = "delta", True; P.cfg.randomize = True; torch.manual_seed(A.seed + 1); env.scripted = None; T = PickTeacher(env); ends = {}; get = env._get_dones; top = [0.0]

    def dones():
        d, late = get(); n = d | late; top[0] = max(top[0], float(env.bump_max.max()))
        for k, v in env.terms.items():
            ends[k] = ends.get(k, 0) + int((v & n).sum())
        return d, late

    env._get_dones = dones; record(T, 2, explore=1, keep=False, say=lambda *a: None); env._get_dones = get; us = P.find("ripe_fruit"); W, N = T.won[0], T.tried[0]; res = {env.fruit_name(0, u): [int(W[u].sum()), int(N[u].sum()), OPTIONS[int(T.best()[0, u])]] for u in us}; OUT["pick"] = res; never = [k for k, v in res.items() if not v[0]]; n = int(N.sum()); w = int(W.sum())
    check("the scripted hand picks every ripe fruit at least once", w / n > .3 and not never, (f"never: {never}; " if never else "") + f"{w} of {n} picked without hurting anything or losing another ripe fruit; last steps of all episodes: " + ", ".join(f"{k} {v}" for k, v in ends.items() if v) + f"; largest force on a link of the hand {top[0]:.0f} N; per fruit (of all 12 ways, best way yaw and roll): " + ", ".join(f"{k} {a}/{b} {o}" for k, (a, b, o) in res.items())); c.action_mode, c.terminate = old; env.reset()
    check("no NaN, no explosion", bool(torch.isfinite(P.X).all()), "")


def t_rules(env):
    P, c = env.plants, env.cfg; P.cfg.randomize = True; torch.manual_seed(A.seed); idle(env); run(env, .6); m = torch.zeros_like(P.valid); m[env.row, env.target] = True; phi = env.phi.clone(); P.release(m); win = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device); lost = win.clone(); pay = torch.zeros(env.num_envs, device=env.device)
    for _ in range(30):
        r = env.step(env.q_target)[1]; win |= env.terms["success"]; lost |= env.terms["dropped"]; pay += r
    check("a fruit that falls is no harvest", not win.any() and bool(lost.all()) and float(pay.max()) <= 0 and float(env.away.min()) > c.clear_distance, f"success {int(win.sum())}, dropped {int(lost.sum())} of {env.num_envs}, reward {float(pay.min()):.2f} to {float(pay.max()):.2f} (potential before {float(phi.mean()):.2f})")
    mode = c.action_mode; c.action_mode = "delta"; idle(env); home = env._default_q(); far = 0.0; box = torch.tensor(c.action_box, device=env.device)[:6]
    for i in range(260):
        a = torch.where(torch.arange(env.num_envs, device=env.device)[:, None] % 2 == 0, 1.0, -1.0).expand(-1, c.action_space).clone(); a[:, 0] = -a[:, 0].abs(); env.step(a)          # away from the rack, to one corner or the other
    d = (env.robot.data.joint_pos[:, env.jid] - home)[:, :6]; over = torch.maximum(box[:, 0] - d, d - box[:, 1]).max(); check("the hand stays in its work space", float(over) < .03, f"largest way past a limit {float(over):.4f} (m or rad); reached {[round(float(v), 2) for v in d.abs().amax(0)]}"); c.action_mode = mode
    idle(env); run(env, .3); x = env._measured(); n = len(env.jid); e = (x[:, 3 * n + 7:3 * n + 10] - (env.of_target(P.grasp_pose)[:, :3] - env.tool_pose[:, :3])).norm(dim=-1); ew = (x[:, 3 * n + 11] / 10 - env.of_target(env.fruit_width)).abs(); check("what a real robot measures", x.shape[1] == 3 * n + 14 and bool(torch.isfinite(x).all()) and float(e.max()) < .03 and 5e-4 < float(ew.mean()) < 3e-3, f"{x.shape[1]} numbers, error of the fruit position {1e3 * float(e.mean()):.1f} mm on average, {1e3 * float(e.max()):.1f} mm at most, of its diameter {1e3 * float(ew.mean()):.1f} mm on average")


def t_idle(env):
    """Reward while nothing happens, and random actions for one episode."""
    env.scripted = None; mode, term = env.cfg.action_mode, env.cfg.terminate; env.cfg.action_mode = "delta"; env.cfg.terminate = True; env.reset(); R = torch.zeros(env.num_envs, device=env.device)
    for _ in range(90):
        R += env.step(torch.zeros_like(env.actions))[1]
    check("waiting earns nothing", float(R.abs().max()) < .5, f"sum of the reward in 3 s: {float(R.mean()):.3f}, at most {float(R.max()):.3f}"); g = torch.Generator(device=env.device); g.manual_seed(A.seed); n = 0
    for _ in range(300):
        o, r, d, l, _ = env.step(2 * torch.rand(env.actions.shape, device=env.device, generator=g) - 1); n += int(d.sum())
    check("random actions: finite", bool(torch.isfinite(o["policy"]).all()) and bool(torch.isfinite(r).all()), f"{n} episodes ended by success or accident"); env.cfg.action_mode, env.cfg.terminate = mode, term; env.reset()


def t_reset(env):
    P = env.plants; P.cfg.randomize = False; idle(env); X = P.X.clone(); P.release(P.valid & ~P.detached); run(env, .5); idle(env); d = float((P.X - X).abs().max()); check("a reset brings everything back", d < 1e-5 and not P.detached.any(), f"largest difference {1e3 * d:.4f} mm")


def camera():
    """Pictures as a policy would get them: 3 lamp settings per environment, hand at the start pose and in front of a fruit."""
    from PIL import Image
    c = LabEnvCfg(); c.layout = A.layout; c.scene.num_envs = 4; c.camera = True; c.scene_camera = ((-.55, -1.15, 1.55), (.0, .05, 1.10), 60.0, 640, 480); c.lamp_range = (.6, 1.5); c.action_mode = "absolute"; c.terminate = False; os.makedirs(A.camera, exist_ok=True); env = LabEnv(c); env.reset(); P = env.plants; mean = []
    for k in range(3):
        env.reset(); u = int(env.target[0]); fr = [S.pick_fruit(env, e, int(env.target[e]))[:2] for e in range(4)]
        for e, f in enumerate(fr):                                               # 13 cm before the fruit
            f.append((1.2, f[0][1] - f[0][2][:, 0] * .03, f[0][2], f[0][3]))
        SC = S.Script(env, fr); env.scripted = SC.apply; run(env, 1.6); env.scripted = None; o = env.camera_obs(); w, h = o["rgb"].cpu().numpy(), env.scene_cam.data.output["rgb"][..., :3].cpu().numpy(); mean.append(h.reshape(4, -1).mean(1)); Image.fromarray(np.concatenate(list(w), 1)).save(f"{A.camera}/{A.layout}_wrist_{k}.png"); Image.fromarray(np.concatenate(list(h[:3]), 1)).save(f"{A.camera}/{A.layout}_scene_{k}.png")
    m = np.array(mean); d = o["depth"]; lab = o["labels"] or {}; names = {str(v) for v in lab.values()}; check("pictures are lit", 40 < m.min() and m.max() < 200, f"mean grey value {m.min():.0f} to {m.max():.0f}"); check("lamps differ between environments and episodes", m.std(0).min() > 1 or m.std(1).min() > 1, f"spread {m.std():.1f}"); check("depth and labels", float((d > 0).float().mean()) > .1 and any("fruit" in n for n in names), f"{100 * float((d > 0).float().mean()):.0f} % of the wrist picture within 7 to 50 cm; labels {sorted(names)[:14]}"); say("pictures in", A.camera)


def main():
    if A.camera:
        camera(); say(f"{sum(RES)} of {len(RES)} checks passed"); return
    c = LabEnvCfg(); c.layout = A.layout; c.scene.num_envs = A.envs; c.visuals = False; c.action_mode = "absolute"; c.terminate = False; t = time.time(); env = LabEnv(c); n = env.num_envs; say(f"layout {A.layout}: {n} environments ready in {time.time() - t:.0f} s; simulated {c.plants}, pictures {tuple(c.pictures)}; ripe fruits {env.fruit_names()}")
    t = time.time(); run(env, 2.0); say(f"{60 * n / (time.time() - t):.0f} control steps per second")
    for k in A.only.split(","):
        try:
            globals()["t_" + k](env)
        except Exception:
            traceback.print_exc(); check(k, False, "exception, see the log")
    say(f"{sum(RES)} of {len(RES)} checks passed")
    if A.json:
        json.dump(OUT, open(A.json, "w"), indent=1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED to run")
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if RES and all(RES) else 1)
