"""Picture sequences: the scripted gripper takes organs off, seen from the aisle and from its wrist camera.

  bash run.sh py sfgym/demo_pull.py --out /tmp/sfs/sfgym/seq --jobs "old_leaf_50 .115 1,-.4,.5; ripe_fruit_002 1.5" [--plant plant_05_lod1] [--res 1280x720]
One job = organ name, grasp point on the stalk (m from the crown) and pull direction (or auto = peel sideways); for a fruit the bend angle (rad). Optional: approach direction and pull length. Every job starts from a reset and
writes <out>/<organ>/frame_0.png ... frame_5.png, wrist_0.png ... , sheet.png (6 pictures) and wrist.png.
"""
import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/sfs/sfgym/seq"); ap.add_argument("--jobs", default="old_leaf_50 .115 1,-.4,.5"); ap.add_argument("--plant", default="plant_05_lod1"); ap.add_argument("--task", default="old_leaf"); ap.add_argument("--res", default="1280x720"); ap.add_argument("--eye", default="-.34,-.66,.13", help="camera, relative to the bed surface"); ap.add_argument("--look", default=".02,-.16,-.05"); ap.add_argument("--hfov", type=float, default=42.0); ap.add_argument("--neighbour_lod", type=int, default=1); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=True).app
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from sfgym import scripted as S  # noqa: E402
from sfgym.removal_env import BED_H, RemovalEnv, RemovalEnvCfg, d405  # noqa: E402

say = lambda *a: print("[demo]", *a, flush=True)
vec = lambda s: np.array(list(map(float, s.split(","))))


def job(env, spec):
    f = spec.split(); name = f[0]; out = os.path.join(A.out, name); os.makedirs(out, exist_ok=True); P = env.plants; env.scripted = None; env.reset(); u = P.unit_names[0].index(name); env.target[:] = u; every = env.step_dt
    for _ in range(5):
        env.step(env.q_target)
    fr = S.pick_fruit(env, 0, u, roll=float(f[1])) if P.is_fruit[0, u] else S.pull(env, 0, u, float(f[1]), (S.peel_direction(env, 0, u, float(f[1])) if f[2] == "auto" else vec(f[2])), dist=float(f[4]) if len(f) > 4 else .22, speed=.10, approach=tuple(vec(f[3])) if len(f) > 3 else (0, 1, 0)); SC = S.Script(env, [fr]); close = fr[-2][0] if not P.is_fruit[0, u] else 1.9; pics = []; off = None; k = 0

    def shot():
        for _ in range(8):                                                       # let the renderer converge on the still picture
            env.sim.render()
        env.scene.update(0.0); i = len(pics); a = env.scene_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8); b = env.camera.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8); Image.fromarray(a).save(f"{out}/frame_{i}.png"); Image.fromarray(b).save(f"{out}/wrist_{i}.png"); pics.append((a, b)); say(f"  frame {i}: t={k*every:.2f} s load ratio {float(P.util[0, u]):.2f}, {float(P.force[0, u].norm()):.2f} N, {1e3*float(P.moment[0, u, 1:].norm()):.1f} mN m, off={bool(P.detached[0, u])}")

    shot(); n = int(SC.T / every) + 30
    while k < n and len(pics) < 6:
        env.step(env.q_target); k += 1; ut = float(P.util[0, u]); det = bool(P.detached[0, u]); i = len(pics)
        if det and off is None:
            off = k; say(f"  came off at t={k*every:.2f} s, {float(P.peak_force[0, u].norm()):.2f} N, {1e3*float(P.peak_moment[0, u, 1:].norm()):.1f} mN m")
        if (i == 1 and k * every >= close) or (i == 2 and (ut > .5 or det)) or (i == 3 and det) or (i > 3 and off and k - off >= 9 * (i - 3)):
            shot()
    while len(pics) < 6:
        shot()
    say(name, "off:", bool(P.detached[0, u]), "| others off:", [P.unit_names[0][i] for i in range(P.U) if P.detached[0, i] and i != u], {k: bool(v[0]) for k, v in env.terms.items()})
    for j, n in ((0, "sheet"), (1, "wrist")):
        a = [p[j] for p in pics]; s = np.concatenate([np.concatenate(a[:3], 1), np.concatenate(a[3:6], 1)], 0); Image.fromarray(s).resize((2400, int(2400 * s.shape[0] / s.shape[1])), Image.LANCZOS).save(f"{out}/{n}.png")


def main():
    w, h = map(int, A.res.split("x")); c = RemovalEnvCfg(); c.scene.num_envs = 1; c.task = A.task; c.action_mode = "absolute"; c.terminate = False; c.plants = (A.plant,); c.camera = True; c.neighbour_lod = A.neighbour_lod; c.wrist_camera = d405(c.wrist_camera.prim_path, 640, 360); up = np.array([0, 0, BED_H]); c.scene_camera = (tuple(vec(A.eye) + up), tuple(vec(A.look) + up), A.hfov, w, h); env = RemovalEnv(c); env.plants.cfg.randomize = False; say("units", env.plants.unit_names[0])
    for s in A.jobs.split(";"):
        try:
            job(env, s)
        except Exception:
            traceback.print_exc(); say("job failed", s)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); say("FAILED")
    sys.stdout.flush(); os._exit(0)
