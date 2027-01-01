"""Find scripted motions for hidden old leaves and save them as plans (key frames relative to the plant).

  bash scripts/gpu_run.sh -m 5500 -w 900 bash run.sh py sfgym/search_hidden.py --target 0 --modes part,bunch > log 2>&1; grep -a "^\\[search\\]" log
  --leaf k         k-th leaf of plan_hidden.all_targets(folder), all 25; or --target k: of plan_hidden.auto_targets(folder); or give --plants a[,b] --organ old_leaf_51
  --modes          part, bunch (two hands) or one (one hand, separate launch because the scene has no holder)
  --n_cover        fresh leaves that are simulated per plant, default 20 = all of them: with fewer the hands can pass through the others without damage
  --out            json file, better plans are added under "<plants>/<organ>/<mode>" (default tests/hidden_plans.json)
One mode takes 8 to 11 minutes with two hands and 2 to 5 minutes with one hand (256 environments). The plan is judged on randomised plants; the numbers stored with it (robust = share that works, clean = works and touches no
pictured fruit or truss stalk) are those of the last choice between a few plans, so they are a little too good. The honest numbers come from tests/table_hidden.py with other seeds.
  --beside a,b     plants a and b stand simulated on both sides of the plant with the leaf (otherwise they are pictures, through which a hand passes without harm); --envs 128 --n_cover 24 then need 6 GB
  --start file     begin with the plans that this file has for the same leaf and mode, whatever the neighbours were. They take part in the last choice, "kept" in the result says that one of them won
With --seed above 0 a plan that is already in the file is only replaced by a better one.
"""
import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--leaf", type=int, default=-1); ap.add_argument("--target", type=int, default=0); ap.add_argument("--plants", default=""); ap.add_argument("--organ", default=""); ap.add_argument("--modes", default="part,bunch"); ap.add_argument("--envs", type=int, default=256); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--refine", type=int, default=5); ap.add_argument("--keep", type=int, default=16); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dir", default=""); ap.add_argument("--n_cover", type=int, default=20); ap.add_argument("--beside", default=""); ap.add_argument("--start", default=""); ap.add_argument("--out", default=os.path.join(ROOT, "tests/hidden_plans.json")); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=False).app
from sfgym import plan_hidden as H  # noqa: E402
from sfgym.removal_env import RemovalEnv, RemovalEnvCfg  # noqa: E402

T0 = time.time(); say = lambda *a: print(f"[search] {time.time() - T0:4.0f} s", *a, flush=True)


def worth(p):
    """What decides between two plans for the same job."""
    return p.get("clean", 0) + .3 * p.get("robust", 0) + (0 if p["mode"] == "one" else 1) * min(p.get("robust_gain", 0), .3)


def main():
    d = A.dir or H.plant_folder(); t = dict(plant=(A.organ.split("/")[0] if "/" in A.organ else A.plants), plants=tuple(A.plants.split(",")), organ=A.organ) if A.plants else H.all_targets(d)[A.leaf] if A.leaf >= 0 else H.auto_targets(d, 6)[A.target]; modes = A.modes.split(","); t = H.beside(t, *A.beside.split(",")) if A.beside else t; say("target", t); c = RemovalEnvCfg(); c.task = "hidden_old_leaf"; c.scene.num_envs = A.envs; c.plant_dir = d; c.plants = tuple(t["plants"]); c.target_organ = t["organ"]; c.n_cover = A.n_cover; c.two_hands = modes != ["one"]; c.visuals = False; c.terminate = False; c.action_mode = "absolute"; env = RemovalEnv(c); T = H.Teacher(env, say); say(f"{env.plants.A // A.envs} organs per environment")
    for m in modes:
        t0 = time.time(); start = H.stored(A.start, d, t, m) if A.start else []; say(f"{len(start)} stored plans to begin with"); p = T.search(m, A.rounds, A.keep, A.seed, A.refine, start)[0]; say(m, "success" if p["success"] else "nothing found", f"{time.time() - t0:.0f} s", {k: v for k, v in p.items() if k not in ("holder", "view", "grasp", "again", "anchors")})
        db = json.load(open(A.out)) if os.path.exists(A.out) else {}; k = f"{','.join(c.plants)}/{c.target_organ}/{m}"; old = db.get(k); old = old if old and old["sig"] == H.sig(d, c.plants) else None
        if old and A.seed:                                                       # remembers that a second search was made
            old["searches"] = 2; json.dump(db, open(A.out, "w"))
        if p["success"]:
            new = dict(plants=c.plants, organ=c.target_organ, sig=H.sig(d, c.plants), n_cover=A.n_cover, seed=A.seed, searches=2 if old and A.seed else 0, **p)
            if old and worth(old) > worth(new):
                say(m, f"the plan in the file is better ({worth(old):.2f} against {worth(new):.2f}) and stays"); continue
            db[k] = new; json.dump(db, open(A.out, "w"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED")
    sys.stdout.flush(); os._exit(0)
