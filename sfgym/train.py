"""PPO on the removal and harvest tasks with rsl_rl, and playing back what was learned.

  bash scripts/gpu_run.sh -m 9000 -w 7200 bash run.sh py sfgym/train.py --env lab --teach 3 --envs 512 --iters 300 --set policy_obs='"real"' --out runs/lab1       -> runs/lab1/model_*.pt, config.json and tensorboard files. The same command again goes on where a stopped job was
  bash scripts/gpu_run.sh -m 6000 bash run.sh py sfgym/train.py --play runs/lab1                          share of successful episodes with the newest model and the settings of that run
  ... --play runs/<folder> --film /tmp/film --episodes 3 --set target_fruit='"b_s6/r1"'                                 the same policy at work as pictures
  --teach N  (fruit) first copies the scripted hand of teacher.py, N episodes per environment and kind of recording, then PPO makes the copy better. Without it PPO starts from nothing and does not find the fruits in 100 iterations
  --env strawberry --task old_leaf | hidden_old_leaf | runner | fruit       --env lab (task fruit)       --set sprays='("b_s4",)' target_fruit='"b_s4/r1"'  any field of the env cfg

Default: the policy sees the state of the simulator (removal_env.py), which a real robot does not have: a teacher, or a check that the task can be learned. With
  --set policy_obs='"real"'
it sees only joints, tool pose and the position and diameter of the fruit with camera-like errors, and only the critic (thrown away after training) gets the state: such a policy can be tried on the real rack as soon as a
camera finds the fruit and the arm follows the tool pose that the gantry joints describe. A policy on images: train a student on env.camera_obs() with either of them as the teacher.
"""
import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--env", default="lab", choices=["lab", "strawberry"]); ap.add_argument("--task", default="fruit"); ap.add_argument("--envs", type=int, default=256); ap.add_argument("--iters", type=int, default=500, help="iterations, counted from the start of the run: to train a resumed run longer in the same --out folder give a larger number"); ap.add_argument("--steps", type=int, default=32, help="control steps per iteration and environment"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="", help="folder of the run"); ap.add_argument("--play", default="", help="checkpoint (or folder of a run: its newest one) to evaluate instead of training"); ap.add_argument("--resume", default="", help="checkpoint (or folder of a run) to go on from"); ap.add_argument("--teach", type=int, default=0, help="copy the scripted hand first: episodes per environment and recording"); ap.add_argument("--warm", type=int, default=15, help="with --teach: first iterations in which only the critic learns"); ap.add_argument("--net", default="256,256,128", help="sizes of the hidden layers"); ap.add_argument("--focus", type=float, default=0.0, help="0 to 1: draw the fruits that fail often more often during training (0 = all alike; an evaluation always draws all alike)"); ap.add_argument("--episodes", type=int, default=2, help="with --play: episodes per environment"); ap.add_argument("--film", default="", help="with --play: folder for pictures of what the policy does (one environment, --episodes episodes, every 4th control step), needs -m 7000"); ap.add_argument("--json", default="", help="write the result of the evaluation there"); ap.add_argument("--set", nargs="*", default=[], action="extend", help="name=python value"); A = ap.parse_args()
HAND = hashlib.md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "teacher.py"), "rb").read()).hexdigest()[:8]          # recordings of another version of the scripted hand must not be mixed
newest = lambda f: max(glob.glob(os.path.join(f, "model_*.pt")) or [os.path.join(f, "copy.pt")], key=lambda p: (0 if any(os.path.exists(os.path.join(f, x)) for x in ("warm.done", "start.txt")) else int(os.path.getmtime(p)), int((re.findall(r"\d+", os.path.basename(p)) or [0])[-1]))) if os.path.isdir(f) else f; A.play, A.resume = newest(A.play), newest(A.resume); AGAIN = bool(A.teach and A.out and not A.play and not A.resume and os.path.exists(os.path.join(A.out, "warm.done")))          # the same command once more after the job was stopped: go on where it was
if A.teach and A.out and not A.play and not A.resume and glob.glob(os.path.join(A.out, "teach_*.pt")) and os.path.exists(os.path.join(A.out, "config.json")):          # recordings and models of other settings are not a job to go on with
    _c = json.load(open(os.path.join(A.out, "config.json"))); _d = lambda s: dict(x.split("=", 1) for x in s)
    if _c.get("hand") != HAND:
        sys.exit(f"{A.out} holds recordings of another version of teacher.py. Take another --out")
    if (_c["env"], _c["seed"], _c["teach"], _d(_c["set"])) != (A.env, A.seed, A.teach, _d(A.set)):
        sys.exit(f"{A.out} holds a run with other settings ({_c['env']}, seed {_c['seed']}, --teach {_c['teach']}, --set {' '.join(_c['set'])}). Take another --out, or go on from that run with --resume {A.out} --out <new folder>")
if A.resume and A.out and glob.glob(os.path.join(A.out, "model_*.pt")):          # the same with --resume: from the newest model of the new folder
    A.resume = newest(A.out)
FROM = A.play or A.resume or (newest(A.out) if AGAIN else ""); OLD = os.path.join(os.path.dirname(os.path.abspath(FROM)), "config.json") if FROM else ""
if OLD and os.path.exists(OLD):                                                  # the settings of the run that made the checkpoint; --set on the command line comes after them and wins
    _c = json.load(open(OLD)); A.env, A.task = _c["env"], _c["task"]; A.set = _c["set"] + A.set; A.teach = A.teach or _c.get("teach", 0); A.net = _c.get("net", "256,256,128")
from importlib.metadata import version  # noqa: E402

if int(version("rsl-rl-lib").split(".")[0]) < 5:
    sys.exit(f"rsl-rl-lib {version('rsl-rl-lib')} is too old, 5.4.0 is needed. In the folder of this project: <Isaac python> -m pip install --no-deps --target .sim_packages rsl-rl-lib==5.4.0")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=bool(A.film)).app
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from sfgym.removal_env import ROOT, RemovalEnv, RemovalEnvCfg  # noqa: E402

say = lambda *a: print("[train]", *a, flush=True)
EVENTS = ("fruit_hit", "bumped", "other_ripe")                                   # may happen in the middle of an episode without ending it
WHY = ("healthy_damaged", "crown_pushed", "wrong_organ", "other_ripe", "bumped", "fruit_hit", "dropped", "time_out", "invalid")          # reason that is counted when several are true: the first one


class VecEnv:
    """The few things rsl_rl wants from an environment."""

    def __init__(self, env):
        self.env = env; self.unwrapped = env; self.num_envs, self.num_actions, self.device, self.max_episode_length, self.cfg = env.num_envs, env.cfg.action_space, env.device, env.max_episode_length, env.cfg; self.obs = env.reset()[0]; env.episode_length_buf = torch.randint_like(env.episode_length_buf, int(env.max_episode_length)) if not A.play else env.episode_length_buf; self.ever, self.last = {}, {}          # episodes do not all end together
        self.asset = torch.tensor(env.plants.asset_of, device=env.device); self.was = env.target.clone(); self.tried, self.won = (torch.zeros(len(env.variants), env.plants.U, device=env.device) for _ in range(2))

    episode_length_buf = property(lambda s: s.env.episode_length_buf, lambda s, v: setattr(s.env, "episode_length_buf", v))

    def get_observations(self):
        return TensorDict(self.obs, batch_size=[self.num_envs])

    def reset(self):
        self.obs = self.env.reset()[0]; self.ever = {}; return self.get_observations(), {}

    def step(self, a):
        """rsl_rl step. The log gets the shares of the episodes that end now (episode/...) and the means over all environments (step/...)."""
        self.obs, r, done, late, info = self.env.step(a); end = done | late; T = {k: v.clone() for k, v in self.env.terms.items()}
        for k in EVENTS:
            if k in T:
                self.ever[k] = self.ever.get(k, torch.zeros_like(end)) | T[k]; T[k] = self.ever[k].clone(); self.ever[k] = self.ever[k] & ~end
        T["time_out"] = late & ~done; self.last = T; n = end.sum(); log = {f"step/{k}": v for k, v in info.get("log", {}).items()}
        if n and A.focus and not A.play:
            i = torch.nonzero(end)[:, 0]; V = self.env; at = (self.asset[i], self.was[i]); self.tried.index_put_(at, torch.ones(len(i), device=end.device), accumulate=True); self.won.index_put_(at, (T["success"] & ~T.get("other_ripe", torch.zeros_like(end)))[i].float(), accumulate=True); V.target_weight[:] = (1 - A.focus + A.focus * (1 - (self.won + 1) / (self.tried + 2)))[self.asset]
            if self.tried.sum() > 4000:                                          # forget slowly
                self.tried *= .5; self.won *= .5
        self.was = self.env.target.clone()
        if n:
            log.update({f"episode/{k}": (v & end).sum() / n for k, v in T.items()})
        return self.get_observations(), r, end.long(), {"time_outs": T["time_out"], "log": log}


def agent(critic):
    net = lambda dist: {"class_name": "sfgym.policy_net:ClippedMLP", "hidden_dims": [int(x) for x in A.net.split(",")], "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": .5, "std_type": "scalar"} if dist else None}
    return dict(seed=A.seed, num_steps_per_env=A.steps, save_interval=50, obs_groups={"actor": ["policy"], "critic": [critic]}, actor=net(True), critic=net(False), logger="tensorboard", experiment_name=f"{A.env}_{A.task}", run_name="",
                algorithm=dict(class_name="PPO", rnd_cfg=None, symmetry_cfg=None, num_learning_epochs=5, num_mini_batches=8, learning_rate=3e-4, schedule="adaptive", gamma=.995, lam=.95, entropy_coef=0.0 if A.teach or A.resume else .002, desired_kl=.01, max_grad_norm=1.0, value_loss_coef=1.0, use_clipped_value_loss=not A.teach, clip_param=.2))


def teach(env, R, out):
    """Copy the scripted hand (teacher.py): find the best way for every fruit, record it with pushes, copy it, let the copy lead while the teacher corrects, copy again. Then only the critic learns for --warm iterations."""
    from sfgym import teacher as TE
    E, actor = env.env, R.alg.actor; T = TE.PickTeacher(E); policy = lambda o: actor(TensorDict(o, batch_size=[env.num_envs])); fresh = lambda d: ({k: v.clone() for k, v in d[0].items()}, d[1].clone()); name = getattr(E, "fruit_name", lambda e, u: E.plants.unit_names[e][u]); n = max(1, math.ceil(48 * len(TE.OPTIONS) * int(E.is_target_cls[0].sum()) / env.num_envs))

    def part(k, make):
        """Recording k: from the folder of the run when it was made before (the job may have been stopped and started again), else new."""
        f = os.path.join(out, f"teach_{k}.pt")
        if os.path.exists(f):
            d = torch.load(f, map_location=env.device); T.won, T.tried = d["won"], d["tried"]; say(f"recording {k} taken from {f}"); return d["data"]
        with torch.inference_mode():
            d = make()
        d = None if d is None else fresh(d); torch.save(dict(won=T.won.clone(), tried=T.tried.clone(), data=d), f + ".new"); os.replace(f + ".new", f); return d

    part("ways", lambda: TE.record(T, n, explore=1, keep=False, say=lambda *a: say("trying every way to pick:", *a))); part("best3", lambda: TE.record(T, 3, explore=2, keep=False, say=lambda *a: say("the three best ways again:", *a))); b = T.settle()
    for v in range(b.shape[0]):
        e = T.asset.tolist().index(v); say("way per fruit (yaw, roll, share of its trials):", {name(e, u): (*TE.OPTIONS[int(b[v, u])], round(float(T.won[v, u, b[v, u]] / T.tried[v, u, b[v, u]].clamp(min=1)), 2)) for u in torch.nonzero(E.is_target_cls[e])[:, 0].tolist()})
    data = [part("clean", lambda: TE.record(T, A.teach, say=lambda *a: say("teacher:", *a))), part("pushed", lambda: TE.record(T, A.teach, noise=.5, say=lambda *a: say("teacher, disturbed:", *a)))]
    done = os.path.join(out, "copy.pt")
    for i in range(5):
        if not os.path.exists(os.path.join(out, f"teach_copy{i}.pt")):
            TE.clone(actor, data, say=say)
        data.append(part(f"copy{i}", lambda: TE.record(T, A.teach, policy=policy, share=.8, say=lambda *a: say(f"copy {i} with corrections:", *a))))
    if os.path.exists(done):
        R.load(done); actor.obs_normalizer.until = int(actor.obs_normalizer.count)
    else:
        TE.clone(actor, data, steps=12000, say=say); R.save(done); say("copy alone:")
        with torch.inference_mode():
            play(env, policy); env.reset()
    P = R.alg; P.schedule = "fixed"; P.learning_rate = 1e-3
    for g in P.optimizer.param_groups:
        g["lr"] = 1e-3
    for p in actor.parameters():
        p.requires_grad_(False)
    R.learn(num_learning_iterations=A.warm, init_at_random_ep_len=False); R.current_learning_iteration += 1; P.schedule = "adaptive"; P.learning_rate = 1e-4
    for p in actor.parameters():
        p.requires_grad_(True)
    open(os.path.join(out, "warm.done"), "w").close()


def moment(V, base, f):
    """The environment as it is now, as a small layer f over the exported stage `base`: scripts/render_isaac.py makes path traced pictures of it."""
    from pxr import Gf, Usd, UsdGeom
    stage = V.scene.stage; P = V.plants
    if not hasattr(V, "film_links"):                                             # view.link_paths of the plants does not come back, so by name
        from pxr import UsdPhysics
        bodies = lambda p: {q.GetName(): str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath(p)) if q.HasAPI(UsdPhysics.RigidBodyAPI)}; V.film_links = [[bodies(re.match(r".*/plant_\d+/[^/]+", p).group(0)).get(n) for n in P.view.get_metatype(a).link_names] for a, p in enumerate(P.view.prim_paths)]
    if not os.path.exists(base):
        stage.GetRootLayer().Export(base)
    t = P.view.get_link_transforms().cpu().tolist(); L = [x for a, ps in enumerate(V.film_links) for x in zip(ps, t[a])] + list(zip(P.rest.prim_paths, P.rest.get_transforms().cpu().tolist()))
    for hand in (V.robot, V.holder) if V.cfg.two_hands else (V.robot,):
        v = hand.root_physx_view; L += zip(v.link_paths[0], v.get_link_transforms()[0].cpu().tolist())
    if os.path.exists(f):
        os.remove(f)
    st = Usd.Stage.CreateNew(f); st.GetRootLayer().subLayerPaths.append(os.path.basename(base)); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); size = {}; C = UsdGeom.XformCache(); L = [(p, x) for p, x in L if p and st.GetPrimAtPath(p)]
    for p, _ in L:
        size[p] = [Gf.Vec3d(r[0], r[1], r[2]).GetLength() for r in list(C.GetLocalToWorldTransform(st.GetPrimAtPath(p)))[:3]]
    for p, (x, y, z, *q) in L:
        m = Gf.Matrix4d().SetRotate(Gf.Quatd(q[3], *q[:3]).GetNormalized()); m.SetTranslateOnly(Gf.Vec3d(x, y, z)); X = UsdGeom.Xformable(st.OverridePrim(p)); X.ClearXformOpOrder(); X.AddTransformOp(opSuffix="film").Set(Gf.Matrix4d().SetScale(Gf.Vec3d(*size[p])) * m); X.SetResetXformStack(True)
    st.GetRootLayer().Save()


def film(env, policy):
    """Pictures of single episodes, seen from the right of the target fruit. Next to every picture lies the same moment as a .usda, for a path traced picture:
      bash run.sh render --usd <folder>/<name>.usda --cams <folder>/cams.json --cam <episode>_<fruit>_left --keep-lights --exposure 8.2 --mode pt --out <folder>/pt"""
    import numpy as np
    from PIL import Image
    F = os.path.join(A.film, "cams.json"); cams = json.load(open(F)) if os.path.exists(F) else {}
    V = env.env; name = getattr(V, "fruit_name", lambda e, u: V.plants.unit_names[e][u]); os.makedirs(A.film, exist_ok=True)
    for k in range(A.episodes):
        env.reset(); who = name(0, int(V.target[0])).replace("/", "_"); f = V.of_target(V.plants.grasp_pose)[:, :3].clone(); to = f + f.new_tensor([[0, -.02, 0]]); i = 0
        for side, d in (("left", (-.32, -.17, .05)), ("right", (.30, -.24, .10)), ("below", (-.22, -.27, -.17))):
            cams[f"{k}_{who}_{side}"] = dict(eye=(f + f.new_tensor([d]))[0].tolist(), target=to[0].tolist(), hfov=50, res=[1920, 1440])
        V.scene_cam.set_world_poses_from_view(f + f.new_tensor([[.30, -.24, .10]]), to); json.dump(cams, open(F, "w"), indent=1); base = os.path.join(A.film, f"stage_{k}_{who}.usdc")
        if os.path.exists(base):                                                 # of an earlier film in this folder
            os.remove(base)
        for _ in range(3):
            V.sim.render()
        while i < env.max_episode_length:
            V.scene.update(0.0); im = V.scene_cam.data.output["rgb"][0, ..., :3].cpu().numpy() if i % 4 == 0 else None
            if im is not None:
                moment(V, base, os.path.join(A.film, f"{k}_{who}_{i:03d}.usda"))
            _, _, done, _ = env.step(policy(env.get_observations())); i += 1
            if im is not None:
                Image.fromarray(np.asarray(im)).save(os.path.join(A.film, f"{k}_{who}_{i - 1:03d}.png"))
            if bool(done[0]):
                break
        say(f"film {k}: {who}, {i} steps, ended with", [x for x, v in env.last.items() if bool(v[0])])


def play(env, policy):
    """Counts how the first --episodes episodes of every environment end, all together and per target. clean = success and, in the whole episode, no other ripe fruit off, no hit on the rack and no hand inside a pictured fruit."""
    if A.film:
        return film(env, policy)
    focus, A.focus = A.focus, 0.0; env.env.target_weight[:] = 1.0                # all fruits alike, as with --play
    n = torch.zeros(env.num_envs, dtype=torch.long, device=env.device); end = {}; tot = 0; obs = env.reset()[0]; steps = 0; who = {}; V = env.env; name = getattr(V, "fruit_name", lambda e, u: V.plants.unit_names[e][u])
    with torch.inference_mode():
        while (n < A.episodes).any() and steps < A.episodes * env.max_episode_length + 5:
            t = V.target.clone(); obs, _, done, _ = env.step(policy(obs)); steps += 1; d = done.bool() & (n < A.episodes)
            if d.any():
                L = env.last; L["clean"] = L["success"] & ~torch.stack([L[k] for k in EVENTS if k in L]).any(0)
                for k, v in L.items():
                    end[k] = end.get(k, 0) + int((v & d).sum())
                for e in torch.nonzero(d)[:, 0].tolist():
                    w = who.setdefault(name(e, int(t[e])), {}); k = "clean" if L["clean"][e] else next((k for k in WHY if k in L and L[k][e]), "other"); w[k] = w.get(k, 0) + 1
                tot += int(d.sum()); n += d.long()
    say(f"policy sees: {V.cfg.policy_obs}; {tot} episodes, CLEAN {end.get('clean', 0) / max(tot, 1):.1%}:", ", ".join(f"{k} {v / max(tot, 1):.0%}" for k, v in end.items())); say("clean of all, per target:", ", ".join(f"{k} {w.get('clean', 0)}/{sum(w.values())}" for k, w in sorted(who.items())))
    for k, w in sorted(who.items()):
        say(f"  {k}: not clean because of", ", ".join(f"{r} {v}" for r, v in sorted(w.items(), key=lambda x: -x[1]) if r != "clean") or "-")
    A.focus = focus
    if A.json:
        json.dump(dict(checkpoint=FROM, set=A.set, seed=A.seed, episodes=tot, ends=end, targets=who), open(A.json, "w"), indent=1)


def _start(out, n):
    """Iteration at which a resumed run began, kept in its folder: the same command again does not add iterations, a larger --iters does."""
    f = os.path.join(out, "start.txt")
    if not os.path.exists(f):
        open(f, "w").write(str(n))
    return int(open(f).read())


def main():
    global FROM
    if A.env == "lab":
        from sfgym.lab_env import LabEnv, LabEnvCfg; C, V = LabEnvCfg(), LabEnv
    else:
        C, V = RemovalEnvCfg(), RemovalEnv; C.task = A.task
    C.scene.num_envs = 1 if A.film else A.envs; C.visuals = bool(A.film); C.scene_camera = ((-.45, -.75, 1.6), (0, 0, 1.4), 48.0, 1280, 960) if A.film else (); C.seed = A.seed; torch.manual_seed(A.seed)
    for s in A.set:
        k, v = s.split("=", 1); assert hasattr(C, k), f"no setting {k}"; setattr(C, k, ast.literal_eval(v))
    t = time.time(); env = VecEnv(V(C)); say(f"{A.env}, {C.task}: {A.envs} environments ready in {time.time() - t:.0f} s, observations {({k: v.shape[1] for k, v in env.obs.items()})}, {env.num_actions} actions"); out = A.out or os.path.join(ROOT, "runs", f"{A.env}_{C.task}_{time.strftime('%m%d_%H%M%S')}")
    if not A.play:
        os.makedirs(out, exist_ok=True); json.dump(dict(env=A.env, task=C.task, set=A.set, seed=A.seed, envs=A.envs, steps=A.steps, teach=A.teach, net=A.net, hand=HAND, warm=A.warm, resumed=A.resume), open(os.path.join(out, "config.json"), "w"), indent=1)
    R = OnPolicyRunner(env, agent("critic" if "critic" in env.obs else "policy"), log_dir=None if A.play else out, device=env.device)
    if FROM:
        R.load(FROM); R.alg.learning_rate = R.alg.optimizer.param_groups[0]["lr"]; say("loaded", FROM, time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(FROM))))
    if A.teach and not FROM:
        teach(env, R, out)
    goal = A.warm + A.iters if AGAIN else _start(out, R.current_learning_iteration) + A.iters if A.resume else R.current_learning_iteration + A.iters; left = max(1, goal - R.current_learning_iteration)
    if A.teach and FROM and not A.play:
        assert os.path.basename(FROM) != "copy.pt", "a copy has no trained critic yet: give the command of that run once more, with --teach and --out <its folder>"
        N = R.alg.actor.obs_normalizer; N.until = int(N.count); R.alg.learning_rate = min(R.alg.learning_rate, 1e-4); say(f"going on from {FROM}, {left} iterations left")
    if not A.play:
        t = time.time(); R.learn(num_learning_iterations=left, init_at_random_ep_len=False); say(f"{left} iterations in {time.time() - t:.0f} s, {left * A.steps * A.envs / (time.time() - t):.0f} control steps per second"); f = os.path.join(out, f"model_{R.current_learning_iteration}.pt"); R.save(f); say("saved", f); FROM = f
    with torch.inference_mode():                                                 # rsl_rl steps the environment in inference mode, its tensors may only be changed there
        play(env, R.get_inference_policy(device=env.device))


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED"); code = 1
    sys.stdout.flush(); sys.stderr.flush(); os._exit(code)
