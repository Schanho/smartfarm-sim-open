"""Tests of the organ removal physics (one Isaac launch, 36 environments, GPU PhysX).

  bash scripts/gpu_run.sh -m 5000 -w 900 bash run.sh py tests/test_removal.py > /tmp/test_removal.log 2>&1; grep -a "^\\[test\\]" /tmp/test_removal.log
  options: --plant plant_12_lod1 --dir FOLDER   --only hang,ramps,fall,gripper,blade,rough,reset
Every check prints PASS or FAIL with the measured numbers; the last line gives the total. The plant needs an old leaf in front of the gutter, a runner and a ripe fruit.
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--plant", default="", help="default: the first plant that has all three"); ap.add_argument("--dir", default="", help="plant folder"); ap.add_argument("--only", default="hang,ramps,fall,gripper,blade,rough,reset"); ap.add_argument("--hz", type=int, default=120, help="physics rate"); ap.add_argument("--iters", type=int, default=12); ap.add_argument("--envs", type=int, default=36); ap.add_argument("--seeds", type=int, default=3, help="repeat the gripper jobs with other thresholds and stalk stiffness"); ap.add_argument("--seed", type=int, default=0, help="other random plants, grasps and forces"); ap.add_argument("--verbose", action="store_true", help="also print the failed grasps"); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=False).app
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfgym import plan_hidden as H, scripted as S  # noqa: E402
from sfgym.organ_physics import first_plant  # noqa: E402
from sfgym.organ_view import quat_rot  # noqa: E402
from sfgym.removal_env import RemovalEnv, RemovalEnvCfg  # noqa: E402

RES = []


def say(*a):
    print("[test]", *a, flush=True)


def check(name, ok, info=""):
    RES.append(bool(ok)); say("PASS" if ok else "FAIL", name, "|", info)


def run(env, seconds, every=None, cb=None):
    """Step through env.step() so that the tests use the same path as a policy."""
    for i in range(int(round(seconds / env.step_dt))):
        env.step(env.q_target)
        if cb and i % (every or 1) == 0:
            cb((i + 1) * env.step_dt)


def lpos(P):
    return P.X[..., :3]


POOL = {}                                                                        # results of the gripper jobs over all repetitions
FAR = 6.0                                                                        # m: a loose part at the speed limit of organ_physics.py (6 m/s) flies at most 4.9 m from 1.4 m above the floor, and it starts up to 1 m from the middle


def far(env):
    """Largest distance of any organ link from the middle of its environment."""
    P = env.plants; return float((P.X[..., :3] - env.scene.env_origins[P.a_env][:, None])[P.real].abs().max())


def idle(env):
    env.scripted = None; env.reset()


def names(env, e, mask):
    return [env.plants.unit_names[e][u] for u in range(env.plants.U) if mask[e, u]]


def t_hang(env):
    """Hangs still for 5 s."""
    P = env.plants; P.cfg.randomize = False; idle(env); X0 = lpos(P).clone(); d = []; run(env, 4.0, 15, lambda t: d.append(float((lpos(P) - X0).norm(dim=-1).max()) * 1e3)); X1 = lpos(P).clone(); run(env, 1.0); drift = float((lpos(P) - X1).norm(dim=-1).max()) * 1e3
    check("hangs still 5 s (nominal)", max(d) < 2.0 and drift < .1 and not P.detached.any(), f"largest move of any link {max(d):.2f} mm, drift in the last second {drift:.3f} mm, highest load ratio {float(P.max_util.max()):.2f}")
    w = [u for u in range(P.U) if P.unit_cls[0][u] == "old_leaf"][0]; say("     attachment force at rest", np.round(P.force[0, w].cpu().numpy(), 4), "N")
    P.cfg.randomize = True; idle(env); run(env, 4.0); X1 = lpos(P).clone(); run(env, 1.0); D = (lpos(P) - X1).norm(dim=-1).amax(1) * 1e3; i = int(D.argmax()); far_ = int((D > 2).sum()); run(env, 3.0); X1 = lpos(P).clone(); run(env, 1.0); D2 = (lpos(P) - X1).norm(dim=-1).amax(1) * 1e3
    check("hangs still (randomised)", float(D.median()) < .1 and float(D2.max()) < 2 and not P.detached.any(), f"drift in the fifth second: median {float(D.median()):.3f} mm, {far_} of {P.A} organs more than 2 mm, worst {P.view.prim_paths[i].split('envs/')[1]} {float(D[i]):.2f} mm (a heavy truss sinks slowly to the rest position of its random stiffness); in the ninth second at most {float(D2.max()):.2f} mm; highest load ratio {float(P.max_util.max()):.2f}")


def t_ramps(env):
    """Known external force, slowly rising, no gripper: does the organ come off at the configured threshold?"""
    P = env.plants; P.cfg.randomize = False; idle(env); f = lambda c: P.find(c)[0]; ol, lf, rn, fr = f("old_leaf"), f("leaf"), f("runner"), f("ripe_fruit"); X, Y = [1., 0, 0], [0, 1., 0]
    # unit, mode, rate N/s, link: s1 = joint after the first stalk piece
    J = [("old leaf, pulled along the stalk", ol, "axial", 3.0), ("old leaf, peeled sideways", ol, "side", 1.0), ("healthy leaf, pulled along the stalk", lf, "axial", 8.0), ("healthy leaf, peeled sideways", lf, "side", 1.0), ("healthy leaf, pushed to the crown", lf, "push", .4), ("runner, pulled along the stalk", rn, "axial", 5.0), ("fruit, straight pull", fr, "axial", 4.0), ("fruit, bent 45 deg and pulled", fr, .785, 2.5), ("fruit, bent 90 deg and pulled", fr, 1.571, 1.5)]
    F = torch.zeros(P.A, P.view.max_links, 3, device=env.device); T, pos = F.clone(), F.clone(); t = [0.0]; out = {}; ex = lambda v: torch.tensor([v], device=env.device); hold = {}

    dz = [list(P.view.get_metatype(int(P.ua[e, u])).link_names).index(P.unit_names[e][u] + "_dz") for e, (_, u, _, _) in enumerate(J)]      # carrier link: frame of the attachment
    B0 = [P.X[P.ua[e, u], dz[e]][None, 3:].clone() for e, (_, u, _, _) in enumerate(J)]                # the pull keeps its direction in space

    def hook():
        t[0] += env.physics_dt; F[:] = 0; T[:] = 0; pos[:] = lpos(P)
        for e, (n, u, mode, rate) in enumerate(J):
            if P.detached[e, u]:
                out.setdefault(e, (rate * t[0], float(P.peak_force[e, u].norm()), float(P.peak_moment[e, u, 1:].norm()), hold.get(e, 0))); continue
            hold[e] = float(P.bend[e, u])
            a = P.ua[e, u]; B = B0[e]; v = rate * t[0]
            if isinstance(mode, float):                                          # fruit held at an angle: torque servo on the bend, pull along the pedicel
                l = P.ug[e, u]; v = rate * max(0.0, t[0] - 1.5); th = float(P.q[a, P.ud[e, u, 4]]); w = float(P.view.get_dof_velocities()[a, P.ud[e, u, 4]]); tq = max(-.05, min(.05, .02 * (mode * min(t[0], 1.0) - th) - .0008 * w + float(P.Kd[a, P.ud[e, u, 4]]) * mode)); T[a, l] = quat_rot(P.X[a, dz[e]][None, 3:], ex([0, 0, 1.0]))[0] * tq; pos[a, l] = P.X[a, P.ul[e, u], :3]; F[a, l] = quat_rot(B, ex(X))[0] * v; out[-1 - e] = v
            else:
                l = P.sl[e, u, 1] if u != fr else P.ug[e, u]; F[a, l] = quat_rot(B, ex(X if mode == "axial" else [-1., 0, 0] if mode == "push" else Y))[0] * v
                if u == fr:
                    pos[a, l] = P.X[a, P.ul[e, u], :3]
        P.view.apply_forces_and_torques_at_position(F, T, pos, P.all, True)

    env.scripted = hook; run(env, 6.0); env.scripted = None; pf, pm, br = P.par["f_pull"], P.par["m_peel"], P.par["bend_ratio"]
    for e, (n, u, mode, rate) in enumerate(J):
        lever = float(P.sv[e, u, 0, 0]); lim, mm = float(pf[e, u]), float(pm[e, u])
        if mode == "push":
            check(n + " stays on", not P.detached[e, u], f"pushed with up to {rate*t[0]:.1f} N, highest load ratio {float(P.max_util[e, u]):.2f}"); continue
        if e not in out:
            check(n, False, f"not detached, last load ratio {float(P.util[e, u]):.2f}, bend {float(P.bend[e, u]):.2f}"); continue
        va, fa, ma, th = out[e]; va = out.get(-1 - e, va)
        if mode == "axial":
            exp = lim * (1 - (1 - float(br[e, u])) * min(th / 1.571, 1)) if u == fr else lim
        elif mode == "side":
            exp = mm / lever
        else:
            exp = lim * (1 - (1 - float(br[e, u])) * min(th / 1.571, 1))
        check(n, abs(ma / mm - 1) < .1 if mode == "side" else abs(fa / exp - 1) < .12, f"came off at {va:.2f} N applied (expected about {exp:.2f} N), attachment force {fa:.2f} N, moment {ma*1e3:.1f} mN m" + (f", lever {lever*1e3:.0f} mm, bend threshold {mm*1e3:.0f} mN m" if mode == "side" else "") + (f", bent {np.degrees(th):.0f} deg" if u == fr else ""))
    others = [(e, names(env, e, P.detached)) for e in range(env.num_envs) if int(P.detached[e].sum()) > (1 if e < len(J) else 0)]; check("only the loaded organ comes off", not others, str(others))


def t_fall(env):
    """A released organ falls freely: nothing holds it any more."""
    P = env.plants; P.cfg.randomize = False; idle(env); run(env, .3); E, U = env.num_envs, P.U; us = [P.find("old_leaf")[0], P.find("runner")[0], P.find("ripe_fruit")[0], P.find("peduncle")[0]]; m = torch.zeros(E, U, dtype=torch.bool, device=env.device)
    for e, u in enumerate(us):
        m[e, u] = True
    M = P.view.get_masses().to(env.device).clone(); M[:, 0] = 0; com = lambda: torch.stack([(P.view.get_link_transforms()[P.ua[e, u]][:, 2] * M[P.ua[e, u]]).sum() / M[P.ua[e, u]].sum() if u != us[2] else P.base_pose[e, u, 2] for e, u in enumerate(us)]); P.release(m); z0 = com(); run(env, .1); z1 = com(); drop = (z0 - z1).cpu().numpy(); ex = .5 * 9.81 * .1 * (.1 + env.physics_dt)
    check("free fall after release (fruit)", abs(drop[2] / ex - 1) < .12, f"fell {1e3*drop[2]:.1f} mm in 0.1 s, free fall is {1e3*ex:.1f} mm; leaf {1e3*drop[0]:.1f}, runner {1e3*drop[1]:.1f}, truss {1e3*drop[3]:.1f} mm (these touch the bed)"); run(env, 1.5); z = [float(P.base_pose[e, u, 2]) for e, u in enumerate(us)]; check("released organs reach the floor or the bed", z[2] < .15 and max(z) < 1.05, "height of the attachment ends after 1.6 s: " + ", ".join(f"{v:.2f}" for v in z) + " m")


def t_gripper(env, seed=1, last=True):
    """The scripted two-finger gripper does the jobs. Every job is tried with several grasps (one environment each): places on the stalk with free room around them, found by
    plan_hidden.grasp in the state of the plant, so that the test does not depend on the shape of one plant."""
    P = env.plants; P.cfg.randomize = True; torch.manual_seed(seed); idle(env); run(env, .5); E = env.num_envs; f = lambda c, i=0: P.find(c)[min(i, len(P.find(c)) - 1)]; ol, ol2, rn = f("old_leaf"), f("old_leaf", 1), f("runner"); front = max(P.find("leaf"), key=lambda u: -float(P.tip_pos[0, u, 1])); fr_ = [[] for _ in range(E)]; job = {}; n = max(1, (E - 6) // 6)
    c = lambda u: P.grasp_pose[0, u, :3].cpu().numpy(); fa = [u for u in range(P.U) if P.is_fruit[0, u]]; fruits = sorted(P.find("ripe_fruit"), key=lambda u: -min([np.linalg.norm(c(u) - c(v)) for v in fa if v != u] + [1.0]))[:2]; mid = np.mean([c(u)[0] for u in range(P.U) if P.is_fruit[0, u]]); out = lambda u: 1 if c(u)[0] < mid else -1          # the two ripe fruits with the most room, first bent away from the others
    JOBS = [("pull old leaf sideways (peel)", ol, True, (.06, .115)), ("pull the second old leaf sideways", ol2, True, (.06, .115)), ("tear runner sideways", rn, True, (.045, .12)), ("pick fruit by bending 85 deg", None, True, 1.5), ("pick fruit by bending 50 deg", None, True, .87), ("fruit, straight pull (slips or tears)", None, None, 0.0)]; rank = {}
    for e in range(E - 6):
        k = min(e // n, 5); v = e - k * n; a, u, want, x = JOBS[k]; u = fruits[(v // 2) % len(fruits)] if u is None else u; env.target[e] = u; job[e] = (a, u, want); rank[e] = (v, x)
    env.target[E - 6:] = ol; sc = H.Scene(env); G = {x: H.grasp(env, sc, s=x, opening=.3, away=False) for x in {j[3] for j in JOBS if isinstance(j[3], tuple)}}
    for e, (v, x) in rank.items():
        u = job[e][1]
        if isinstance(x, tuple):
            g = G[x]; i = v * 3; p, R = g["p"][e, i].cpu().numpy().astype(float), H._ortho(g["R"][e, i]); fr_[e] = H.peel(p, R, g["side"][e, i].tolist(), opening=.3)
            if u == rn:                                                          # a runner is folded back over its base: that bends the attachment, pulling along it needs 16 N
                d = (P.tip_pos[e, u] - P.anchor_pos[e, u]).cpu().numpy(); d = np.array([-np.sign(d[0]) * .7, -.25, .7]); f_ = fr_[e][:4]; fr_[e] = f_ + [(f_[-1][0] + .4 + .30 / .12, p + .30 * d / np.linalg.norm(d), R, 0)]
        else:
            fr_[e] = S.pick_fruit(env, e, u, roll=x * out(u) * (1 if v % 2 == 0 else -1)) if x else S.pick_fruit(env, e, u, bend_first=False)
    ct, hl = E - 6, E - 5; job[ct] = ("cut runner", rn, True); p, d = S.stalk_point(env, hl, front, .09); fr_[hl] = S.pull(env, hl, front, .09, d, dist=.012, speed=.02, approach=(0, 1, -.5)); job[hl] = ("healthy leaf, pulled along its stalk below the limit", front, False)
    o = env.scene.env_origins[ct]; p4, d4 = S.stalk_point(env, ct, rn, .10); side = np.cross(d4, [0, 1.0, 0]); side /= np.linalg.norm(side); blade = [None]; cutlog = []

    def hook2():
        SC.apply(); y = -.10 + .10 * min(SC.t / 3.0, 1.0); a = torch.zeros(E, 3, device=env.device) - 100; b = a.clone(); c = torch.tensor(p4 + np.array([0, 1.0, 0]) * y, device=env.device, dtype=torch.float32) + o; s = torch.tensor(side * .015, device=env.device, dtype=torch.float32); a[ct], b[ct] = c - s, c + s
        if blade[0] is not None and SC.t < 3.2:
            hit = P.cut(blade[0][0], blade[0][1], a, b, force=env.cfg.cut_force)
            if hit.any():
                cutlog.append((SC.t, names(env, ct, hit), float(P.cut_s[ct, rn])))
        blade[0] = (a, b)

    SC = S.Script(env, fr_); env.scripted = hook2; peak = torch.zeros(E, P.U, device=env.device); grip = []

    fast = {}

    def watch(t):
        peak.copy_(torch.maximum(peak, P.force.norm(dim=-1))); v = P.view.get_link_velocities()[..., :3].norm(dim=-1).amax(1)
        for a in torch.nonzero(~(v < 6))[:, 0].tolist():
            fast.setdefault(P.view.prim_paths[a].replace("/World/envs/", ""), f"{t:.2f} s {float(v[a]):.1f} m/s")

    run(env, SC.T + .3, 1, watch); env.scripted = None; tool = env.tool_pose
    res = {}
    for e, (n, u, want) in job.items():
        off = bool(P.detached[e, u]); d = float((P.grasp_pose[e, u, :3] - tool[e, :3]).norm()); pk = P.peak_force[e, u]; m = float(P.peak_moment[e, u, 1:].norm()); lost = [x for x in names(env, e, P.detached) if x != P.unit_names[e][u]]
        info = f"{P.unit_names[e][u]} off={off}, " + (f"at {float(pk.norm()):.2f} N and {1e3*m:.1f} mN m, " if off else f"highest force {float(peak[e, u]):.2f} N, ") + f"limits {float(P.par['f_pull'][e, u]):.1f} N / {1e3*float(P.par['m_peel'][e, u]):.0f} mN m, highest load ratio {float(P.max_util[e, u]):.2f}, tool to organ {d*100:.1f} cm" + (f", also off: {lost}" if lost else ""); res.setdefault(n, []).append((off == want and not lost, want, info))
    for n, r in res.items():
        POOL.setdefault("pick fruit by bending 50 or 85 deg" if "bending" in n else n, []).extend(r)
    for n, r in POOL.items() if last else ():                                    # all repetitions together, five grasps alone say little. Tearing a runner needs 16 to 22 N, about what the fingers can hold, and fruits slip or take a neighbour along: there it only has to be possible
        ok = [x for x in r if x[0]]; best = (ok or r)[0]
        if best[1] is None:
            say("INFO", n, "|", best[2])
        else:
            check(n, len(ok) >= (.05 if n.startswith("tear runner") else .1 if "fruit" in n else .4) * len(r), f"{len(ok)} of {len(r)} grasps do it; " + ("first: " if ok else "first failure: ") + best[2])
            for x in r:
                if A.verbose and not x[0]:
                    say("       failed:", x[2])
    if cutlog:
        say("     cut at t = %.2f s, %s, %.0f mm from the crown" % (cutlog[0][0], cutlog[0][1], 1e3 * cutlog[0][2]))
    check("idle environments untouched", not P.detached[hl + 1:].any(), f"highest load ratio {float(P.max_util[hl + 1:].max()):.2f}"); check("no NaN, no explosion", bool(torch.isfinite(P.X).all()) and far(env) < FAR, "largest coordinate %.2f m" % far(env))
    say("     fast organs", fast)
    ob = env._get_observations()["policy"]; check("observations finite", bool(torch.isfinite(ob).all()), f"shape {tuple(ob.shape)}")


def t_blade(env):
    """Blade mounted on the tool (cfg.blade): moving the open gripper over a hanging stalk cuts it."""
    P = env.plants; P.cfg.randomize = True; torch.manual_seed(5 + A.seed); idle(env); run(env, .3); u = [P.find("runner")[0], P.find("old_leaf")[0]]; s = [.20, .115]; F = [S.grasp_stalk(env, e, u[e], s[e], insert=.02, opening=.5)[0][:3] if e < 2 else [] for e in range(env.num_envs)]
    env.cfg.blade = ((0.0, -.012, 0.0), (0.0, .012, 0.0)); SC = S.Script(env, F); run(env, SC.T + .3); env.scripted = None; env.cfg.blade = ()
    for e in range(2):
        check(f"blade on the tool cuts the {P.unit_cls[e][u[e]]}", bool(P.was_cut[e, u[e]]) and names(env, e, P.detached) == [P.unit_names[e][u[e]]], f"off {names(env, e, P.detached)}, {1e3*float(P.cut_s[e, u[e]]):.0f} mm from the crown, aimed at {1e3*s[e]:.0f} mm")
    check("blade away from the plants cuts nothing", not P.detached[2:].any())


def t_rough(env):
    """Rough handling: random forces on random links (up to 2 N on fruits and stalks, 0.35 N on a leaflet), a new one every 0.2 s; things may tear off, nothing may explode."""
    P = env.plants; P.cfg.randomize = True; torch.manual_seed(3 + A.seed); idle(env); g = torch.Generator(device=env.device); g.manual_seed(3 + A.seed); n = P.view.max_links; F = torch.zeros(P.A, n, 3, device=env.device); k = [0]; L = torch.tensor([P.view.get_metatype(a).link_count for a in range(P.A)], device=env.device); top = [0.0, 0.0]; lim = (200 * P.view.get_masses().to(env.device) + .3).clamp(max=2.0)

    def hook():
        if k[0] % 24 == 0:
            F[:] = 0; i = 4 + (torch.rand(P.A, device=env.device, generator=g) * (L - 4)).long(); F[P.all, i] = lim[P.all, i][:, None] * (2 * torch.rand(P.A, 3, device=env.device, generator=g) - 1)
        k[0] += 1; f = torch.where(P.detached.any(1)[P.a_env][:, None, None], 0.0, F); P.view.apply_forces_and_torques_at_position(f, torch.zeros_like(f), None, P.all, True)

    def watch(t):
        top[0] = max(top[0], far(env)); top[1] = max(top[1], float(P.q.abs().max()))

    env.scripted = hook; run(env, 5.0, 1, watch); env.scripted = None; check("rough handling: no NaN, no explosion", bool(torch.isfinite(P.X).all()) and bool(torch.isfinite(P.q).all()) and top[0] < FAR, f"largest coordinate {top[0]:.2f} m, organs torn off {int(P.detached.sum())} of {int(P.valid.sum())}")


def t_reset(env):
    """Three resets after everything was torn off give the same plant again."""
    P = env.plants; P.cfg.randomize = False; out = []
    for k in range(3):
        P.release(P.valid & ~P.detached); run(env, .5); idle(env); K = P.view.get_dof_stiffnesses().clone(); X = P.X.clone(); n = int(P.detached.sum()); run(env, 1.0); out.append((X, P.X.clone(), K, n))
    d0 = max(float((out[0][0] - o[0]).abs().max()) for o in out[1:]); d1 = max(float((out[0][1] - o[1]).abs().max()) for o in out[1:]); dk = max(float((out[0][2] - o[2]).abs().max()) for o in out[1:]); check("reset x3 identical", d0 < 1e-5 and d1 < 1e-4 and dk == 0 and out[-1][3] == 0, f"start {1e3*d0:.4f} mm, after 1 s {1e3*d1:.4f} mm, stiffness {dk:.1e}")
    env.reset(); some = torch.arange(0, env.num_envs, 2, device=env.device); P.release(P.valid); run(env, .3); before = P.detached.clone(); env._reset_idx(some); ok = not P.detached[some].any() and bool(P.detached[some + 1][P.valid[some + 1]].all()); check("partial reset leaves the others alone", ok, f"{int(before.sum())} organs off before")
    idle(env); m = torch.zeros_like(P.valid); m[:, P.find("peduncle")[0]] = True; P.release(m); run(env, .1); P.release(P.is_fruit & P.valid & ~P.detached); d = P.detached; off = torch.zeros(P.A, P.D, dtype=torch.long, device=env.device).index_add_(0, P.ua[d], P.sub[d].long()) > 0; top = float((P.effort * off).abs().max()); check("no effort acts on loose organs", bool(off.any()) and top == 0, f"largest constant effort on a truss that lost its fruits after it came off {1e3*top:.2f} mN m")


def main():
    c = RemovalEnvCfg(); c.scene.num_envs = A.envs; c.sim.dt = 1 / A.hz; c.decimation = A.hz // 30; c.iterations = (A.iters, 1); c.visuals = False; c.action_mode = "absolute"; c.terminate = False; c.plant_dir = A.dir or c.plant_dir; c.plants = (A.plant or first_plant(c.plant_dir, "lip", "runner", "ripe_fruit"),); t0 = time.time(); env = RemovalEnv(c); say(f"environment ready in {time.time()-t0:.1f} s, units per environment: {env.plants.unit_names[0]}")
    for k in A.only.split(","):
        try:
            for i in range(A.seeds if k == "gripper" else 1):
                globals()["t_" + k](env, **(dict(seed=1 + i + A.seed, last=i == A.seeds - 1) if k == "gripper" else {}))
        except Exception:
            traceback.print_exc(); check(k, False, "exception, see the log")
    say(f"{sum(RES)} of {len(RES)} checks passed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED to run")
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if RES and all(RES) else 1)
