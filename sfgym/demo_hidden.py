"""Picture sequences of the task hidden_old_leaf, first half: run a scripted plan and record the pose of everything at six moments.

  bash scripts/gpu_run.sh -m 5500 -w 900 bash run.sh py sfgym/demo_hidden.py --plants plant_03_lod1,plant_05_lod1,plant_02_lod1 --organ plant_05_lod1/old_leaf_51 \\
       --modes part,bunch --n_cover 24 --envs 32 --out /tmp/sfs/hidden/seq > log 2>&1
  bash scripts/gpu_run.sh -m 7000 -w 900 bash run.sh py sfgym/render_frames.py --rec /tmp/sfs/hidden/seq/part.npz --out docs/img/removal > log2 2>&1        (second half: path tracing in the greenhouse)
All leaves of the three plants are simulated; the plants behind them belong to the greenhouse scene and are not counted in the visible share. Without a plan in --db for these plants one is searched first; better: sfgym/search_hidden.py with the same --plants and --organ and 128 or more environments. Moments: hands wait, holder at the leaves, leaves
held, petiole grasped, old leaf off, fresh leaves released.
"""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--plants", required=True); ap.add_argument("--organ", required=True); ap.add_argument("--modes", default="part,bunch"); ap.add_argument("--n_cover", type=int, default=24); ap.add_argument("--envs", type=int, default=32); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--keep", type=int, default=16, help="number of leaf moves that are tried with the whole job"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dir", default=""); ap.add_argument("--db", default=os.path.join(ROOT, "tests/hidden_plans.json")); ap.add_argument("--out", default="/tmp/sfs/hidden/seq"); ap.add_argument("--contrast", type=float, default=.8, help="weight of covered before against visible after, see plan_hidden.Teacher"); ap.add_argument("--search", action="store_true", help="search again even if there is a plan"); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=False).app
import numpy as np  # noqa: E402

from sfgym import plan_hidden as H  # noqa: E402
from sfgym.removal_env import RemovalEnv, RemovalEnvCfg  # noqa: E402

say = lambda *a: print("[demo]", *a, flush=True)


class Recorder:
    """Poses of all bodies of environment e, relative to the environment origin."""

    def __init__(self, env, e=0):
        self.env, self.e, self.shots, self.info = env, e, [], []; P = env.plants; self.arts = [(i, *map(str, P.env_re.match(p).groups()[1:])) for i, p in enumerate(P.view.prim_paths) if int(P.env_re.match(p).group(1)) == e]; self.links = {i: list(P.view.get_metatype(i).link_names) for i, *_ in self.arts}; self.rest = [(i, int(p)) for i, (q, p) in enumerate(zip(P.r_env.tolist(), P.r_plant.tolist())) if q == e]

    def shot(self, name, **info):
        env, P, o = self.env, self.env.plants, self.env.scene.env_origins[self.e]; X = P.X; pose = {}
        for i, p, n in self.arts:
            for k, l in enumerate(self.links[i]):
                pose[f"plant_{p}/{l}"] = X[i, k]
        R = P.rest.get_transforms()
        for i, p in self.rest:
            pose[f"plant_{p}/rest"] = R[i]
        import torch
        for h, art in [("robot", env.robot)] + ([("holder", env.holder)] if env.cfg.two_hands else []):
            for k, b in enumerate(art.body_names):
                pose[f"{h}/{b}"] = torch.cat([art.data.body_pos_w[self.e, k], art.data.body_quat_w[self.e, k][[1, 2, 3, 0]]])
        c = torch.cat([v[self.e] for v in env.cam_pose_w]); pose["camera"] = c; self.shots.append({k: (v - torch.cat([o, o.new_zeros(4)])).cpu().numpy() for k, v in pose.items()}); self.info.append(dict(name=name, visible=float(env.visible_share()[self.e]), **info)); say(f"  shot {len(self.shots)}: {name}, visible {self.info[-1]['visible']:.2f}")

    def save(self, f, **meta):
        k = sorted(self.shots[0]); meta.update(info=self.info, keys=k, assets=[a.usd for a in self.env.variants[0]], robot=self.env.cfg.robot.spawn.usd_path, holder=self.env.cfg.holder.spawn.usd_path if self.env.cfg.two_hands else "", tan_h=self.env.tan_h); np.savez(f, poses=np.stack([[s[q] for q in k] for s in self.shots]), meta=json.dumps(meta))


def main():
    d = A.dir or H.plant_folder(); os.makedirs(A.out, exist_ok=True); modes = A.modes.split(","); c = RemovalEnvCfg(); c.task = "hidden_old_leaf"; c.scene.num_envs = A.envs; c.plant_dir = d; c.plants = tuple(A.plants.split(",")); c.target_organ = A.organ; c.n_cover = A.n_cover; c.two_hands = modes != ["one"]; c.neighbours = None; c.visuals = False; c.terminate = False; c.action_mode = "absolute"; env = RemovalEnv(c); T = H.Teacher(env, say, A.contrast); say("ready", env.plants.A // A.envs, "organs per environment")
    for m in modes:
        key = f"{A.plants}/{A.organ}/{m}"; db = json.load(open(A.db)) if os.path.exists(A.db) else {}; p = db.get(key); T.mode = m
        if A.search or not p or p["sig"] != H.sig(d, c.plants):
            p = T.search(m, A.rounds, A.keep, seed=A.seed)[0]; db = json.load(open(A.db)) if os.path.exists(A.db) else {}
            if not p["success"]:
                say(m, "nothing found"); continue
            db[key] = dict(plants=c.plants, organ=A.organ, sig=H.sig(d, c.plants), n_cover=A.n_cover, **p); json.dump(db, open(A.db, "w"))
        P = env.plants; rec = None; st = dict(phase="")

        def mark(name):
            nonlocal rec
            rec = rec or Recorder(env); st["phase"] = name; st["t"] = 0.0
            if name in ("before", "after", "released", "open") or (name == "removed" and not st.get("off")):
                rec.shot(name)

        def cb(t):
            if rec is None:
                return
            st["t"] = st.get("t", 0) + env.step_dt; off = bool(P.detached[0, env.target[0]]); H_ = m != "one"
            if H_ and st["phase"] == "before" and not st.get("in") and st["t"] > .9 + .55 * (p["holder"][-1][0] - .4):
                st["in"] = True; rec.shot("holder at the leaves")
            if not st.get("grasp") and bool(env.terms["grasped"][0]) and st["phase"] in ("after", "open") and not off:
                st["g"] = st.get("g", 0) + 1
                if st["g"] == 6:
                    st["grasp"] = True; rec.shot("grasped")
            if off and not st.get("off"):
                st["n"] = st.get("n", 0) + 1
                if st["n"] == 26:
                    st["off"] = True; rec.shot("old leaf off")

        tr = T.replay([p] * A.envs, cb=cb, mark=mark); say(m, T.report(tr, 0)); say(m, f"{int(tr['success'].sum())} of {A.envs} identical environments work, {int(T.clean(tr).sum())} without touching a pictured fruit or truss stalk"); rec.save(os.path.join(A.out, m + ".npz"), mode=m, organ=A.organ, target=[int(P.unit_plant[0, env.target[0]]), P.unit_names[0][int(env.target[0])]], report=T.report(tr, 0))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED")
    sys.stdout.flush(); os._exit(0)
