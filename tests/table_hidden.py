"""One table for all hidden old leaves: how well do the stored scripted motions work? Same procedure for every leaf.

  bash scripts/hidden_leaf.sh table                 everything: searches the plans that are missing, measures every leaf, writes docs/hidden_leaf_results.md and tests/hidden_results.json
  one leaf by hand:
  bash scripts/gpu_run.sh -m 5500 -w 900 bash run.sh py tests/table_hidden.py --leaf 3 --hands 2 > log 2>&1; grep -a "^\\[table\\]" log
  .venv/bin/python tests/table_hidden.py --list     the leaves with their numbers, and which plans are missing (no simulator)
  .venv/bin/python tests/table_hidden.py --write    puts the measured parts (--parts folder) together into the two result files
Measured per leaf and mode: 24 identical nominal plants, then 24 plants with random strength of all attachments, stiffness, shape and pose (--seed, never used by the search). All fresh leaves of the plant are simulated,
fruit trusses are pictures whose fruits and stalks are watched. --trusses: the random plants once more with simulated trusses, which can be torn off.
--beside plant_16_lod1,plant_17_lod1: with a simulated plant on each side (otherwise the neighbours are pictures, through which the hands pass without harm; only leaves "between" have one simulated neighbour).
Motions that were searched with these two neighbours are used where there are any, --alone takes the ones that were searched without them.
"""
import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--leaf", type=int, default=0); ap.add_argument("--hands", type=int, default=2); ap.add_argument("--envs", type=int, default=24); ap.add_argument("--seed", type=int, default=20270); ap.add_argument("--n_cover", type=int, default=20); ap.add_argument("--trusses", action="store_true"); ap.add_argument("--alone", action="store_true", help="with --beside: only plans that were searched without these neighbours"); ap.add_argument("--db", default=os.path.join(ROOT, "tests/hidden_plans.json")); ap.add_argument("--beside", default="", help="left,right: plants that stand simulated beside the plant with the target"); ap.add_argument("--parts", default="/tmp/sfs/hidden/table"); ap.add_argument("--list", action="store_true"); ap.add_argument("--missing", default="", help="print the numbers of the leaves without a plan for one of these modes"); ap.add_argument("--has", default="", help="exit code 0 if there is a valid plan with this name: <plants>/<organ>/<mode>"); ap.add_argument("--weak", type=float, default=0, help="with --missing: also the leaves whose plan was clean in less than this share of its last test runs and that were searched only with seed 0"); ap.add_argument("--write", action="store_true"); ap.add_argument("--dir", default=os.path.join(ROOT, "out/strawberry/plants")); A = ap.parse_args()
if A.beside and A.parts == ap.get_default("parts"):
    A.parts += "_beside" + "_alone" * A.alone                                                         # never mixed with the main table
MODES = ("part", "bunch", "one"); key = lambda t, m: f"{','.join(t['plants'])}/{t['organ']}/{m}"


def plans():
    """Stored plans that belong to the present plant files."""
    from sfgym.hidden_list import sig
    db = json.load(open(A.db)) if os.path.exists(A.db) else {}; return {k: p for k, p in db.items() if p["sig"] == sig(A.dir, p["plants"]) and p.get("success")}


def with_neighbours(t, p):
    """Target and plan for the row left neighbour, plant, right neighbour. A neighbour that the plan already has stays. The motion is the same, only the plant numbers of the anchors change."""
    from sfgym.hidden_list import beside, renumber
    n = beside(t, *A.beside.split(",")); return n, p and renumber(p, t["plants"], n["plants"])


def plan_for(db, t, m):
    """The row that is measured and its plan: with --beside a plan that was searched with these neighbours if there is one (not with --alone), otherwise the one that was searched without them."""
    p = db.get(key(t, m))
    if not A.beside:
        return t, p
    n, p = with_neighbours(t, p); return n, (None if A.alone else db.get(key(n, m))) or p


def whose(env):
    """Who suffered since the last zero(): fresh organ over a damage limit or any other organ than the target off, on the own plant and on a neighbour, (E,) each."""
    P, c, k = env.plants, env.cfg, env.fresh_peak; bad = (P.max_util * env.healthy > c.damage_util) | (k["util"] > c.damage_util) | (k["strain"] > c.kink_strain) | (k["force"] > c.squeeze_force); w = P.detached.clone(); w[env.row, env.target] = False; bad = bad | w; own = P.unit_plant == P.unit_plant[env.row, env.target][:, None]; return (bad & own).any(1), (bad & ~own).any(1)


def measure():
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=False).app                   # noqa: F841 (keeps the simulator alive)
    import torch

    from sfgym import plan_hidden as H
    from sfgym.removal_env import RemovalEnv, RemovalEnvCfg
    say = lambda *a: print("[table]", *a, flush=True); t = H.all_targets(A.dir)[A.leaf]; db = plans(); os.makedirs(A.parts, exist_ok=True); modes = [m for m in (MODES[:2] if A.hands == 2 else MODES[2:])]; say(A.leaf, t); env = T = None; t0 = t
    for m in modes:
        t, p = plan_for(db, t0, m)
        part = dict(leaf=A.leaf, plant=t["plant"], organ=t["organ"].split("/")[-1], plants=list(t["plants"]), place=t["place"], visible=t["visible"], counted=t["hidden"], mode=m, envs=A.envs, seed=A.seed, n_cover=A.n_cover, trusses=A.trusses, date=time.strftime("%Y-%m-%d %H:%M"), plan=bool(p), searched_with=p and p["plants"]); f = os.path.join(A.parts, f"{t['plant']}_{part['organ']}_{m}{'_trusses' if A.trusses else ''}.json")
        if not p:
            say(m, "no plan"); json.dump(part, open(f, "w")); continue
        if env is None:
            c = RemovalEnvCfg(); c.task = "hidden_old_leaf"; c.scene.num_envs = A.envs; c.plant_dir = A.dir; c.plants = tuple(t["plants"]); c.target_organ = t["organ"]; c.n_cover = A.n_cover; c.sim_trusses = A.trusses; c.two_hands = A.hands == 2; c.visuals = False; c.terminate = False; c.action_mode = "absolute"; env = RemovalEnv(c); T = H.Teacher(env, say)
        T.mode = m; part.update(plan_seed=p.get("seed"), sig=p["sig"], search=dict(robust=p.get("robust"), clean=p.get("clean"), gain=p.get("gain")), best_before=p.get("best_before"))
        for name, rnd in (("same", False), ("random", True))[A.trusses:]:
            tr = T.replay([p] * A.envs, rnd, A.seed); n = lambda v: int(v.sum()); q = lambda v: [round(float(x), 3) for x in torch.quantile(v.float(), torch.tensor([.1, .5, .9], device=v.device))]; two = "petioles" in tr; ok = T.fine(tr)
            part[name] = dict(success=n(ok), clean=n(T.clean(tr)), uncovered=n(T.clean(tr) & (tr["after"] - tr["before"] > .1)), env_success=n(tr["success"]), first_pull=n(ok & tr["first"]), grasped=n(tr["grasped"]), off=n(tr["detached"]), torn=n(tr["lost"] > 0), hurt=n(tr["hurt"]), crown=n(tr["crown"]), not_back=n(tr["back"] > .015), fruit=n(tr["fruit_hits"] > 0), fruit_mm=round(1e3 * float(tr["fruit"].amax(1).median()), 1) if tr["fruit"].shape[1] else 0.0, truss=n(tr["crossed"]), truss_names=sorted({x for r in tr["crossed_names"] for x in r}), before=q(tr["before"]), after=q(tr["after"]), gain=q(tr["after"] - tr["before"]), load=q(tr["final"]["util"]), contact=q(tr["final"]["force"]), back_mm=q(1e3 * tr["back"]), **(dict(moved=q(tr["moved"]), shift_cm=q(100 * tr["shift"]), petioles=q(tr["petioles"])) if two else {}), lost_names=sorted({x for r in tr["lost_names"] for x in r}))
            if A.beside:
                a, b = whose(env); part[name].update(hurt_own=n(a), hurt_beside=n(b))
            s = part[name]; say(f"{part['plant']} {part['organ']} {m} {name}: works {s['success']} of {A.envs} (clean {s['clean']}, at the first pull {s['first_pull']}, uncovered by more than .1 in {s['uncovered']}), sight {s['before'][1]:.2f} -> {s['after'][1]:.2f}, grasped {s['grasped']}, off {s['off']}, torn {s['torn']} {s['lost_names']}, hurt {s['hurt']}, not back {s['not_back']}, crown {s['crown']}, fruit hit {s['fruit']}, in a truss stalk {s['truss']} {s['truss_names']}")
        if A.beside:
            if m == modes[0]:                                                    # control: nobody touches the plants
                T.start(True, A.seed); T.steps(12); a, b = whose(env); part["untouched"] = dict(hurt_own=int(a.sum()), hurt_beside=int(b.sum()), target_off=int(env.plants.detached[env.row, env.target].sum())); say("nobody touches the plants for 12 s:", part["untouched"])
        json.dump(part, open(f, "w"))


if __name__ == "__main__":
    if A.has:
        sys.exit(0 if A.has in plans() else 1)
    if A.list or A.missing or A.write:
        from sfgym import hidden_list as L
        if A.write:
            L.write(A.parts, A.dir, ROOT)
        else:
            db = plans(); T = L.all_targets(A.dir)
            if A.missing:
                print(*[k for k, t in enumerate(T) if any(key(t, m) not in db or db[key(t, m)]["clean"] < A.weak and not db[key(t, m)].get("searches", 0) for m in A.missing.split(","))])
            for k, t in enumerate(T if A.list else []):
                print(k, ",".join(t["plants"]), t["organ"], t["place"], t["visible"], "" if t["hidden"] else "(not in hidden_targets)", {m: db[key(t, m)].get("clean") if key(t, m) in db else "-" for m in MODES})
        sys.exit(0)
    try:
        measure()
    except Exception:
        traceback.print_exc(); print("[table] FAILED", flush=True)
    sys.stdout.flush(); os._exit(0)
