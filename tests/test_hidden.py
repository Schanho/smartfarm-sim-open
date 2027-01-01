"""Tests of the task "hidden_old_leaf": fresh leaves that bend and spring back, visible share, two hands, one hand.

  bash scripts/gpu_run.sh -m 5500 -w 900 bash run.sh py tests/test_hidden.py --target 0 > log 2>&1; grep -a "^\\[test\\]" log
  --target k         k-th leaf of plan_hidden.auto_targets(folder)      --plants a[,b] --organ old_leaf_51   a certain one
  --variants a,b,c --only mixed     different plants side by side, targets drawn at every reset
  --only bend,obs,abuse,plans      which tests (default all)                  --hands 1      one hand only (cfg.two_hands = False), plans of mode "one"; --modes part,bunch: which plans with two hands
  --camera           compares the visible share with the instance image of the wrist camera (needs --hands 1 or 2, about 6 GB)
The scripted demonstrations are plans of sfgym/search_hidden.py in tests/hidden_plans.json; without a valid plan for the plant files the test searches one (3 min).
"""
import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--target", type=int, default=0); ap.add_argument("--plants", default=""); ap.add_argument("--organ", default=""); ap.add_argument("--only", default="bend,obs,abuse,plans"); ap.add_argument("--hands", type=int, default=2); ap.add_argument("--envs", type=int, default=24); ap.add_argument("--dir", default=""); ap.add_argument("--links", type=int, default=5); ap.add_argument("--n_cover", type=int, default=20); ap.add_argument("--camera", action="store_true"); ap.add_argument("--db", default=os.path.join(ROOT, "tests/hidden_plans.json")); ap.add_argument("--save", default=""); ap.add_argument("--variants", default=""); ap.add_argument("--modes", default="part,bunch"); ap.add_argument("--seed", type=int, default=7, help="random plants of the plans, searches and rough handling"); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=A.camera).app
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfgym import plan_hidden as H  # noqa: E402
from sfgym.organ_params import PARAMS  # noqa: E402
from sfgym.organ_view import quat_rot, seg_seg  # noqa: E402
from sfgym.removal_env import RemovalEnv, RemovalEnvCfg, d405  # noqa: E402

RES = []


def say(*a):
    print("[test]", *a, flush=True)


def check(name, ok, info=""):
    RES.append(bool(ok)); say("PASS" if ok else "FAIL", name, "|", info)


def t_bend(env, T):
    """A slowly growing horizontal force at the end of the petiole, at right angles to it: deflection against beam theory, then let go."""
    P = env.plants; T.start(); fresh = [u for u in range(P.U) if P.unit_cls[0][u] == "leaf"]; E = env.num_envs; us = [fresh[e % len(fresh)] for e in range(E)]; F = torch.zeros(P.A, P.view.max_links, 3, device=env.device); pos = F.clone(); row = torch.arange(E, device=env.device); u = torch.tensor(us, device=env.device); a = P.ua[row, u]; n = P.sm[row, u].sum(-1) - 1; last = P.sl[row, u, n]; tip0 = P.tip_pos[row, u].clone(); anchor = P.anchor_pos[row, u]; d = tip0 - anchor; f = torch.stack([-d[:, 1], d[:, 0], 0 * d[:, 0]], -1); f = f / f.norm(dim=-1, keepdim=True); fmax, t = .5, [0.0]; log = []; Emod = PARAMS["leaf"].E

    def hook():
        t[0] += env.physics_dt; v = fmax * min(t[0] / 9.0, 1.0) ** 2; F[:] = 0; pos[:] = P.X[..., :3]; F[a, last] = f * v; pos[a, last] = P.tip_pos[row, u]; P.view.apply_forces_and_torques_at_position(F, torch.zeros_like(F), pos, P.all, True)

    env.scripted = hook
    for i in range(270):
        env.step(env.q_target); log.append((fmax * min(t[0] / 9.0, 1.0) ** 2, (P.tip_pos[row, u] - tip0).norm(dim=-1).clone(), P.util[row, u].clone(), P.strain[row, u].clone()))
    env.scripted = None; off = P.detached[row, u].clone(); T.steps(2.5); back = (P.tip_pos[row, u] - tip0).norm(dim=-1); lean = P.leaf_contact()[row, u] > 1e-4; fs = np.array([l[0] for l in log]); D = torch.stack([l[1] for l in log]).cpu().numpy(); U = torch.stack([l[2] for l in log]).cpu().numpy(); S = torch.stack([l[3] for l in log]).cpu().numpy(); err = []
    for e in range(min(E, len(fresh))):
        art = next(x for p in env.variants[0] for x in p.organs if x["name"] == P.unit_names[0][us[e]]); B = [b for b in art["bodies"] if b["role"] == "stalk"]; k = 0.0; fv = f[e].cpu().numpy(); tp = tip0[e].cpu().numpy(); L = P.links(P.sl)[0, us[e], :len(B)]; p0 = (L[:, :3]).cpu().numpy(); dr = quat_rot(L[:, 3:], torch.tensor([[1.0, 0, 0]], device=env.device).expand(len(B), 3)).cpu().numpy(); shift = env.scene.env_origins[e] - env.scene.env_origins[0]; p0 = p0 + shift.cpu().numpy()
        for i, b in enumerate(B):                                                # compliance of the drawn shape: integral of (bending arm)^2 / EI, E of the tissue
            for w in (np.arange(10) + .5) / 10:
                m = np.cross(tp - (p0[i] + dr[i] * b["len"] * w), fv); m = m - dr[i] * m.dot(dr[i]); k += m.dot(m) * b["len"] / 10 / (Emod * np.pi / 4 * b["r"] ** 4)
        m = np.cross(tp - p0[0], fv); m = m - dr[0] * m.dot(dr[0]); k += m.dot(m) / PARAMS["leaf"].k_root; i = int(np.argmax(D[:, e] > .015)); sim = fs[i] / D[i, e]; err.append(sim * k); at = lambda x: float(np.interp(x, D[:, e], fs)) if D[:, e].max() > x else float("nan"); f5 = at(.05); j = int(np.argmax(D[:, e] > .05))
        say(f"     {P.unit_names[0][us[e]]}: petiole {100*sum(b['len'] for b in B):.1f} cm x {2e3*np.mean([b['r'] for b in B]):.1f} mm, raised {art['stiffened']:.2f}x, stiffness at the end {sim:.2f} N/m (beam theory {1/k:.2f}); 2 cm need {at(.02):.3f} N, 5 cm {f5:.3f} N, 10 cm {at(.10):.3f} N; at 5 cm load ratio {U[j, e]:.2f}, strain {100*S[j, e]:.1f} %; after release {1e3*float(back[e]):.1f} mm off" + (", leans on another petiole" if lean[e] else "") + (f"; came off at {fs[int(np.argmax(U[:, e] >= 1))]:.2f} N" if off[e] else ""))
    n = min(E, len(fresh)); ok = ~off[:n]; check("fresh petioles bend like the measured tissue", .75 < np.median(err) and np.median(err) < 1.35 and max(err) < 3, f"simulated stiffness / beam theory with E = {Emod/1e6:.0f} MPa: median {np.median(err):.2f}, range {min(err):.2f} to {max(err):.2f} ({A.links} links)"); free = ok & ~lean[:n]; check("fresh leaves spring back", float(back[:n][free].max()) < .004 and int(free.sum()) >= .7 * int(ok.sum()), f"largest rest error {1e3*float(back[:n][free].max()):.2f} mm 2.5 s after the release ({int(ok.sum())} of {n} leaves were still on, {int((ok & lean[:n]).sum())} got caught behind another petiole)")


def t_obs(env, T):
    """Shapes, covers and terms of the new mode."""
    P = env.plants; T.start(True, 3); ob = env._get_observations()["policy"]; names = [P.unit_names[0][int(i)] for i in env.covers[0]]; t = P.unit_names[0][int(env.target[0])]; art = next(x for p in env.variants[0] for x in p.organs if x["name"] == t); w = art["units"][0]["work"]; act = [a["name"] for p in env.variants[0] for a in p.organs]; miss = [c for c in w["covered_by"] if c not in act]
    check("observation", ob.shape[1] == env.cfg.observation_space and bool(torch.isfinite(ob).all()), f"shape {tuple(ob.shape)}, target {t} ({w['place']}), visible per direction {w['visible']}, neighbours in the observation {names}"); check("covering leaves are simulated", len(miss) <= max(0, len(w["covered_by"]) - A.n_cover), f"covered by {w['covered_by']}, {sum(a.startswith('leaf') for a in act)} fresh leaves active, missing {miss}"); need = {"revealed", "grasped", "detached", "healthy_damaged", "wrong_organ", "success"}; check("terms", need <= set(env.terms), sorted(env.terms))
    P.cfg.randomize = False; X = []
    for k in range(3):
        P.release(P.valid & ~P.detached); T.steps(.3); env.reset(); T.steps(.5); X.append(P.X.clone())
    d = max(float((x - X[0]).abs().max()) for x in X[1:]); check("reset x3 identical", d < 1e-4 and not P.detached.any(), f"largest difference {1e3*d:.4f} mm after everything had been torn off")


def t_abuse(env, T):
    """What must not count as a job done: fingers closed in the air, the wrong petiole squeezed and torn off, a hand rammed into the plant. Nothing may stay behind after a reset of some environments."""
    P, E, row, dev = env.plants, env.num_envs, env.row, env.device; o = env.scene.env_origins; T.start(); h = T.pose(); aside = [[(0, np.array([-.45, -.5, 1.4]), H.rot_x(0., 0.).numpy().astype(float), 1)]] * E if env.cfg.two_hands else None
    T.play([[(0, *h[e], 1), (.2, *h[e], 0), (.8, *h[e], 0)] for e in range(E)], aside); check("closing on nothing is no grasp", not env.terms["grasped"].any() and not env.terms["success"].any() and not P.detached.any())
    T.start(); tgt = env.target.clone(); fr = [P.find("leaf", e) for e in range(E)]; us = torch.tensor([x[e % len(x)] for e, x in enumerate(fr)], device=dev); env.target[:] = us; sc = H.Scene(env); G = H.grasp(env, sc, s=(.05, .10), opening=.5, seed=A.seed); env.target[:] = tgt; f = [H.peel(G["p"][e, 0].cpu().numpy().astype(float), H._ortho(G["R"][e, 0]), G["side"][e, 0].tolist(), opening=.5) for e in range(E)]; T.play([x[:4] for x in f], aside, extra=.3)
    t = env.tool_pose; now = H.Scene(env); x = quat_rot(t[:, 3:], torch.tensor([[.0155, 0, 0]], device=dev).expand(E, 3)); p = (t[:, :3] - o)[:, None].expand_as(now.a[row, tgt]); both = torch.where(P.sm[row, tgt], seg_seg(p - x[:, None], p + x[:, None], now.a[row, tgt], now.b[row, tgt])[0], 1.0).amin(1) < .5 * env.robot.data.joint_pos[:, env.fid].abs().sum(1) + .004
    held = env.stalk_in_hand(t)[row, us]; drive = 3000 * env.robot.data.joint_pos[:, env.fid].abs().mean(1); seen = P.leaf_contact()[row, us]; m = lambda v: float(v[held].median()); check("squeezing a fresh petiole is measured", int(held.sum()) >= .3 * E and m(seen) > .4 * m(drive) and not (env.terms["grasped"] & held & ~both).any(), f"{int(held.sum())} of {E} hands hold one: fingers press with {m(drive):.2f} N, measured {m(seen):.2f} N (median); the target petiole is between the pads as well in {int((held & both).sum())}, reported as grasped in {int((env.terms['grasped'] & held).sum())}")
    T.play([[(t - x[3][0], *z) for t, *z in x[3:]] for x in f], None, extra=.5); off = P.detached[row, us]; w = env.terms; check("a fresh leaf torn off is an accident, no success", bool(off.any()) and bool(w["wrong_organ"][off].all()) and not w["success"][off].any(), f"torn off in {int(off.sum())} of {int(held.sum())}, wrong_organ {int(w['wrong_organ'].sum())}")
    T.start(); c = (P.anchor_pos[row, env.target] - o).cpu().numpy().astype(float); h = T.pose(); g = np.random.default_rng(A.seed); f = []; bad = torch.zeros(E, dtype=torch.bool, device=dev); top = [0.0]
    for e in range(E):
        R = H.rot_x(float(g.uniform(-.7, .7)), float(g.uniform(-1.2, 0)), float(g.uniform(-1.5, 1.5))).numpy().astype(float); q = c[e] + g.normal(0, .02, 3) + R[:, 0] * .03 + [0, 0, .02]; f.append([(0, *h[e], 0), (1.0, q - R[:, 0] * .33, R, 0), (1.17, q, R, 0), (1.5, q, R, 0), (1.67, q - R[:, 0] * .33, R, 0)])

    def cb(t):
        bad.logical_or_(env.terms["healthy_damaged"] | env.terms["crown_pushed"] | env.terms["wrong_organ"]); top[0] = max(top[0], float((P.X[..., :3] - o[P.a_env][:, None])[P.real].abs().max()))

    T.play(f, aside, extra=1.0, cb=cb, smooth=.02); hurt = (P.detached & env.fresh).any(1); check("hand rammed into the crown at 2 m/s", bool(torch.isfinite(P.X).all()) and top[0] < 4 and int(bad.sum()) >= .3 * E and bool(bad[hurt].all()), f"damage reported in {int(bad.sum())} of {E}, fresh leaves torn off in {int(hurt.sum())}, crown force up to {float(env.crown_peak.max()):.0f} N, largest coordinate {top[0]:.2f} m")
    T.start(); a = P.ua[row, env.target]; F = torch.zeros(P.A, P.view.max_links, 3, device=dev); F[a, P.sl[row, env.target, 1], 0] = .6; env.scripted = lambda: P.view.apply_forces_and_torques_at_position(F, torch.zeros_like(F), None, P.all, True); T.steps(1.0); env.scripted = None; b = float(P.bend[row, env.target].min()); env._reset_idx(torch.arange(0, E, 2, device=dev)); s = {k: float(getattr(P, k)[::2].abs().max()) for k in ("force", "moment", "bend", "util", "max_util", "peak_force", "peak_moment")}; s.update(crown=float(env.crown_peak[::2].max()), **{"fresh " + k: float(v[::2].max()) for k, v in env.fresh_peak.items()}); check("nothing stays behind after a partial reset", b > .02 and max(s.values()) == 0 and float(P.bend[1::2].amax(1).min()) > .02, f"left over: {[k for k, v in s.items() if v]}")


def t_mixed(env, T):
    """Different plants side by side: environments with the same plant and target must see the same thing, and an accident or a reset in one environment must stay there."""
    P, E = env.plants, env.num_envs; env.cfg.action_mode = "delta"; P.cfg.randomize = False; env.reset(); lo = env.robot.data.soft_joint_pos_limits[0, env.jid]; act = torch.zeros(E, env.cfg.action_space, device=env.device); act[:, 1] = .35; act[:, 8 + 1 if env.cfg.two_hands else 1] = .25
    for i in range(40):
        ob = env.step(act)[0]["policy"]
    names = [(P.asset_of[e], P.unit_names[e][int(env.target[e])]) for e in range(E)]; same = {}; [same.setdefault(n, []).append(e) for e, n in enumerate(names)]; d = max(float((ob[g] - ob[g[0]]).abs().max()) for g in same.values()); own = all(P.unit_cls[e][int(u)] == "leaf" for e in range(E) for u, k in zip(env.covers[e], env.cover_ok[e]) if k); hid = all(P.unit_cls[e][int(env.target[e])] == "old_leaf" and bool(env.is_target_cls[e, env.target[e]]) for e in range(E))
    check("mixed plants: same plant and target, same observation", d < .02 and len(same) >= 3, f"{len(same)} different plant and target pairs {sorted(same)} in {E} environments, largest difference {d:.4f}"); check("mixed plants: targets are hidden old leaves, neighbours are fresh leaves", own and hid)
    a, b = 1, E - 2; m = torch.zeros_like(P.valid); m[a, int(env.covers[a, 0])] = True; P.release(m); before = P.X.clone(); env.step(act * 0); w = env.terms["wrong_organ"]; check("mixed plants: an accident stays in its environment", bool(w[a]) and int(w.sum()) == 1, f"wrong_organ in {torch.nonzero(w).flatten().tolist()}, leaf torn off in {a}"); root = P.anchor_pos.clone(); keep = torch.tensor([e != a for e in range(E)], device=env.device); X = P.tip_pos.clone(); env._reset_idx(torch.tensor([a], device=env.device)); P.update(); moved = float((P.tip_pos - X)[keep].abs().max()); check("mixed plants: reset of one environment", not P.detached[a].any() and moved < 1e-4, f"others moved {1e3 * moved:.3f} mm")
    vis = env.visible_share(); X = P.X[:, 0, :3]; o = env.scene.env_origins; f = float((P.anchor_pos - o[:, None])[P.valid].norm(dim=-1).max()); check("mixed plants: all organs near their own origin", f < 1.6, f"largest distance {f:.2f} m, visible share {vis.min():.2f} to {vis.max():.2f}")
    env.reset(); env.step(act * 0); T.zero(); quiet = not env.terms["healthy_damaged"].any()
    for e in range(E):
        P.max_util[e, P.find("leaf", e)[0]] = 2.0
    env._get_dones(); rew = env._get_rewards(); n = sorted({int(x) for x in P.valid.sum(1)}); check("mixed plants: rewards finite, an overloaded leaf is reported everywhere", quiet and bool(env.terms["healthy_damaged"].all()) and bool(torch.isfinite(rew).all()) and bool(torch.isfinite(P.util).all()), f"plants with {n} organs, reported in {int(env.terms['healthy_damaged'].sum())} of {E}, {int((~torch.isfinite(rew)).sum())} rewards not finite")
    env.reset(); bad, jump = 0, 0.0; torch.manual_seed(A.seed)
    for i in range(40):                                                          # rewards while some environments start again now and then
        rew = env.step(act)[1]; bad += int((~torch.isfinite(rew)).sum())
        if i % 8 == 7:
            ids = torch.nonzero(torch.rand(E, device=env.device) < .4)[:, 0]; env._reset_idx(ids); rew = env.step(act * 0)[1]; bad += int((~torch.isfinite(rew)).sum()); jump = max([jump] + env.rew_parts["progress"][ids].abs().tolist())
    check("mixed plants: rewards after partial resets", bad == 0 and jump == 0, f"{bad} not finite, largest payment for the jump of a reset {jump:.1e}")
    P.cfg.randomize = True; n, w = 0, {}
    for i in range(40):                                                          # petioles of a random shape can overlap: they push each other apart in the first step, nobody has touched them (plant_02: 10 to 15 N in 1 of 40 resets)
        env.reset(); env.step(act * 0); x = env.terms; b = x["wrong_organ"] | x["healthy_damaged"] | x["crown_pushed"] | x["fruit_hit"] | x["invalid"]; n += int(b.sum()); [w.update({P.asset_of[e]: w.get(P.asset_of[e], 0) + 1}) for e in torch.nonzero(b)[:, 0].tolist()]
    P.cfg.randomize = False; check("mixed plants: a reset alone is no accident", n == 0, f"{n} accidents in the first step of {40 * E} random plants, per variant {w}")
    for k in range(3):
        env.reset(); ob = env.step(act)[0]["policy"]
    check("mixed plants: finite after resets", bool(torch.isfinite(ob).all()) and len({(P.asset_of[e], int(env.target[e])) for e in range(E)}) >= 3)


def t_camera(env, T):
    """Visible share of the geometric measure against the instance image, for camera poses all around the target, with all fresh leaves and with fewer. Bare blade = the same picture with everything else hidden."""
    from pxr import UsdGeom
    E = env.num_envs; P = env.plants; st = env.scene.stage; sc = T.start(); poses = H.look(env, sc, n=48, dist=(.20, .30), seed=5)[3]; rows = []; pick = np.random.default_rng(0).permutation(48)[:3 * E].reshape(3, E); t = [(int(P.unit_plant[e, env.target[e]]), P.unit_names[e][int(env.target[e])]) for e in range(E)]; f2 = (env.cfg.wrist_camera.width / 2 / env.tan_h) ** 2

    def pixels():
        for _ in range(4):
            env.sim.render()
        env.scene.update(0.0); im = env.camera.data.output["instance_id_segmentation_fast"][..., 0].cpu().numpy(); inf = env.camera.data.info; inf = inf[0] if isinstance(inf, list) else inf; lab = inf["instance_id_segmentation_fast"]["idToLabels"]; out = []
        for e in range(E):
            ids = [int(k) for k, v in lab.items() if f"/env_{e}/plant_{t[e][0]}/{t[e][1]}/{t[e][1]}_b" in str(v)]; out.append(np.isin(im[e], ids))
        return np.array(out), im, {int(k): "/".join(str(v).split("/")[4:6] if "/rest/" not in str(v) else ["rest", str(v).split("/")[-1]]) for k, v in lab.items()}

    keep = [f"/World/envs/env_{e}/plant_{t[e][0]}/{t[e][1]}" for e in range(E)]; hide = []
    for e in range(E):
        root = f"/World/envs/env_{e}"; hide += [q for q in st.GetPrimAtPath(root).GetChildren() if not q.GetName().startswith("plant_")]
        for q in st.GetPrimAtPath(root).GetChildren():
            if q.GetName().startswith("plant_"):
                hide += [x for x in q.GetChildren() if str(x.GetPath()) not in keep and x.IsA(UsdGeom.Imageable) and x.GetTypeName() == "Xform"]
    g = torch.Generator(device=env.device).manual_seed(1); tris, hid = [], []

    def go(k):
        now = T.pose(); fr = []
        for e in range(E):
            p, R = H.camera_tool(*[x[e] for x in poses[pick[k, e]]]); fr.append([(0, *now[e], .28), (.9, p.cpu().numpy().astype(float), H._ortho(R), .28)])
        T.play(fr, extra=.5); env.robot.update(0.0)

    for k in range(3):                                                           # fewer and fewer fresh leaves, so that shares from 0 to 1 occur
        P.release(env.fresh & ~P.detached & (torch.rand(P.valid.shape, device=env.device, generator=g) < (0, .5, .8)[k])); T.steps(1.2); go(k); sh, vis, full = env.vis(*env.cam_pose_w, env.target, env.tan_h, env.tan_v); tris.append((sh, vis, full, *pixels(), env.vis.blockers(*env.cam_pose_w, env.target, env.tan_h, env.tan_v)))
        if A.save:
            from PIL import Image
            Image.fromarray(np.concatenate(list(env.camera.data.output["rgb"][:4, ..., :3].cpu().numpy()), 1).astype(np.uint8)).save(A.save.replace(".png", f"_{k}.png"))
    for q in hide:                                                               # bare blade: the same poses again with everything else hidden (once and at the end: hiding and showing again resets moved prims in the picture)
        UsdGeom.Imageable(q).MakeInvisible()
    for k in range(3):
        go(k); b = pixels()[0]; sh, vis, full, a, im, lab, bl = tris[k]
        for e in range(E):
            m = b[e] & ~a[e]; ids, n = np.unique(im[e][m], return_counts=True); by = {}; j = bl[e].argsort(descending=True)[:3].tolist()
            for i, x in zip(ids.tolist(), n.tolist()):
                by[lab.get(i, "?")] = by.get(lab.get(i, "?"), 0) + x / b[e].sum()
            rows.append((float(sh[e]), a[e].sum() / max(b[e].sum(), 1), int(a[e].sum()), int(b[e].sum()), float(vis[e]) * f2, float(full[e]) * f2)); hid.append((k, e, ", ".join(f"{q} {x:.2f}" for q, x in sorted(by.items(), key=lambda q: -q[1])[:3]), ", ".join(f"plant_{int(P.unit_plant[e, u])}/{P.unit_names[e][u]} {float(bl[e, u]):.2f}" for u in j)))
    for r, h in zip(rows, hid):
        say(f"     {h[0]}/{h[1]} geometric share {r[0]:.2f}, image {r[1]:.2f} | pixels seen {r[2]} (geometric {r[4]:.0f}), bare {r[3]} (geometric {r[5]:.0f}) | hidden in the image by {h[2]}; geometric by {h[3]}")
    R = np.array([r for r in rows if r[3] > 200]); d = R[:, 0] - R[:, 1]; check("visible share agrees with the camera", len(R) >= .6 * len(rows) and np.abs(d).mean() < .10, f"{len(R)} views: mean difference {d.mean():+.3f}, mean absolute {np.abs(d).mean():.3f}, largest {np.abs(d).max():.2f}, correlation {np.corrcoef(R[:, 0], R[:, 1])[0, 1]:.3f}; {int((R[:, 1] > .3).sum())} views with more than 30 % visible; bare blade in the image / geometric {np.median([r[3] / r[5] for r in R]):.2f}")


def t_plans(env, T):
    """The scripted demonstrations: nominal plants (numbers = median of the environments), then random thresholds, stiffness, shapes and plant poses."""
    c = env.cfg; d = c.plant_dir; modes = ["one"] if A.hands == 1 else A.modes.split(","); db = json.load(open(A.db)) if os.path.exists(A.db) else {}
    for m in modes:
        k = f"{','.join(c.plants)}/{c.target_organ}/{m}"; p = db.get(k)
        if not p or p["sig"] != H.sig(d, c.plants):
            say(f"     no plan for {k} with these plant files, searching"); p = T.search(m, seed=A.seed - 7)[0]
            if not p["success"]:
                check(f"{m}: plan found", False); continue
        T.mode = m; P = env.plants; E = env.num_envs; tr = T.replay([p] * E); n = int(tr["success"].sum()); say("    ", m, "nominal,", T.report(tr, 0)); x = lambda v: float(v.float().median()); info = f"{n} of {E} identical environments work"
        if m != "one":
            info += f", visible share {x(tr['before']):.2f} -> {x(tr['after']):.2f}" + (f" (best of 96 views without touching: {p['best_before']:.2f}, mean {p['mean_before']:.2f})" if "best_before" in p else "")
        check(f"{ {'part': 'two hands, part the leaves', 'bunch': 'two hands, gather a bunch', 'one': 'one hand, push aside and reach under'}[m]}: {c.target_organ} of {', '.join(c.plants)}", n > .5 * E, info)
        if m != "one":
            check(f"{m}: fresh leaves held aside", x(tr["moved"]) > 0, f"{x(tr['moved']):.0f} leaves moved by more than 1 cm, the farthest {100*x(tr['shift']):.1f} cm, contact {x(tr['hold_force']):.2f} N"); first = x(tr["before"]), x(tr["after"])
        if m == "bunch":
            check("bunch: petioles in the holder", x(tr["petioles"]) >= 3, f"{x(tr['petioles']):.0f} fresh petioles, holding force {x(tr['hold_force']):.2f} N")
        if m != "one":
            check(f"{m}: fresh leaves back in place, unhurt", int(tr["hurt"].sum()) < .5 * E and x(tr["back"]) < .015, f"{1e3*x(tr['back']):.1f} mm, load ratio {x(tr['final']['util']):.2f}, strain {100*x(tr['final']['strain']):.1f} %, contact {x(tr['final']['force']):.1f} N")
        tr = T.replay([p] * E, randomize=True, seed=A.seed); ok = tr["success"]; f = tr["final"]; q = lambda v: "/".join(f"{float(z):.2f}" for z in torch.quantile(v.float(), torch.tensor([.1, .5, .9], device=v.device))); say(f"     {m} randomised (thresholds, stiffness x0.7 to 1.4, shape, plant pose): {int(ok.sum())} of {E} succeed; grasped {int(tr['grasped'].sum())}, off {int(tr['detached'].sum())}, fresh leaf torn {int((tr['lost'] > 0).sum())}, hurt {int(tr['hurt'].sum())}, crown pushed {int(tr['crown'].sum())}, not back {int((tr['back'] > .015).sum())}, pictured fruit hit {int((tr['fruit_hits'] > 0).sum())}, hand in a pictured truss stalk {int(tr['crossed'].sum())}; 10/50/90 %: visible before {q(tr['before'])} after {q(tr['after'])}, load ratio {q(f['util'])}, contact {q(f['force'])} N, back within {q(1e3*tr['back'])} mm"); check(f"{m}: works on randomised plants", int(ok.sum()) >= .3 * E, f"{int(ok.sum())} of {E}")
        if m != "one":                                                            # a leaf can fall to one side or the other of the holder, so that the nominal plant alone says little
            g = x(tr["after"] - tr["before"]); check(f"{m}: the blade comes into view", max(first[1] - first[0], g) > .10, f"visible share {first[0]:.2f} -> {first[1]:.2f} on the nominal plant, median gain {g:.2f} on randomised ones, {int((tr['after'] - tr['before'] > .1).sum())} of {E} uncover more than 0.10")


def main():
    d = A.dir or H.plant_folder(); t = dict(plants=tuple(A.plants.split(",")), organ=A.organ) if A.plants else H.auto_targets(d, 6)[A.target]; say("plants from", d, t); c = RemovalEnvCfg(); c.task = "hidden_old_leaf"; c.scene.num_envs = A.envs; c.plant_dir = d; c.plants = tuple(t["plants"]); c.target_organ = "" if A.variants else t["organ"]; c.plant_variants = tuple((v,) for v in A.variants.split(",")) if A.variants else c.plant_variants; c.n_cover = A.n_cover; c.cover_links = A.links; c.two_hands = A.hands == 2; c.visuals = A.camera; c.terminate = False; c.action_mode = "absolute"; c.camera = A.camera
    if A.camera:
        c.wrist_camera = d405(c.wrist_camera.prim_path, 640, 360, ("rgb", "instance_id_segmentation_fast")); c.wrist_camera.colorize_instance_id_segmentation = False; c.neighbours = (0, 0)
    t0 = time.time(); env = RemovalEnv(c); T = H.Teacher(env, say); say(f"environment ready in {time.time()-t0:.1f} s, {env.plants.A // A.envs} organs, {int((env.plants.K0 > 0).sum()) // A.envs} joints per environment")
    for k in (["camera"] if A.camera else A.only.split(",")):
        try:
            globals()["t_" + k](env, T)
        except Exception:
            traceback.print_exc(); check(k, False, "exception, see the log")
    say(f"{sum(RES)} of {len(RES)} checks passed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED to run")
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if RES and all(RES) else 1)
