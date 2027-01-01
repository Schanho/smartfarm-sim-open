"""Speed and memory of the removal environment for one number of environments (one process per setting).

  bash run.sh py sfgym/bench.py --envs 64 --task old_leaf [--camera --width 320 --height 180] [--plain]
  bash run.sh py sfgym/bench.py --envs 64 --task hidden_old_leaf --cover 10 --links 4 --two_hands [--camera]
Prints one line "[bench] {json}": physics steps/s (one step = all environments), environment steps/s (30 Hz control steps x environments), camera
frames/s (images of all environments), and the GPU memory of this process.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--envs", type=int, default=16); ap.add_argument("--task", default="old_leaf"); ap.add_argument("--camera", action="store_true"); ap.add_argument("--width", type=int, default=320); ap.add_argument("--height", type=int, default=180); ap.add_argument("--plain", action="store_true", help="no bed, floor and neighbours"); ap.add_argument("--steps", type=int, default=60); ap.add_argument("--plants", default="", help="a,b (default: the first suitable plant)"); ap.add_argument("--variants", default="", help="a,b,c: different plants per environment"); ap.add_argument("--save", default=""); ap.add_argument("--hz", type=int, default=120); ap.add_argument("--iters", type=int, default=12); ap.add_argument("--cover", type=int, default=10, help="fresh leaves per plant (hidden_old_leaf)"); ap.add_argument("--links", type=int, default=5, help="petiole links of a fresh leaf (hidden_old_leaf)"); ap.add_argument("--two_hands", action="store_true"); ap.add_argument("--trusses", action="store_true", help="hidden_old_leaf: simulate the fruit trusses (cfg.sim_trusses)"); ap.add_argument("--dir", default=""); ap.add_argument("--types", default="rgb,distance_to_image_plane,semantic_segmentation"); A = ap.parse_args()
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher(headless=True, enable_cameras=A.camera).app
import torch  # noqa: E402


def mem():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout; return sum(int(l.split(",")[1]) for l in o.splitlines() if l.split(",")[0].strip() == str(os.getpid()))


def load():
    """Use of the GPU by everybody before this job starts to compute, in percent (the card is shared)."""
    return int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def main():
    from sfgym.removal_env import RemovalEnv, RemovalEnvCfg, d405
    c = RemovalEnvCfg(); c.scene.num_envs = A.envs; c.sim.dt = 1 / A.hz; c.decimation = A.hz // 30; c.iterations = (A.iters, 1); c.task = A.task; c.camera = A.camera; c.visuals = A.camera and not A.plain; c.plants = tuple(p for p in A.plants.split(",") if p); c.n_cover = A.cover; c.cover_links = A.links; c.two_hands = A.two_hands; c.sim_trusses = A.trusses; c.plant_dir = A.dir or c.plant_dir
    if A.variants:
        c.plant_variants = tuple((v,) for v in A.variants.split(","))
    if A.camera:
        c.wrist_camera = d405(c.wrist_camera.prim_path, A.width, A.height, A.types.split(","))
    util = load(); t = time.time(); env = RemovalEnv(c); env.reset(); up = time.time() - t; act = torch.zeros(A.envs, c.action_space, device=env.device); torch.manual_seed(0)

    def go(n):
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n):
            env.step(act.uniform_(-.3, .3))
            if A.camera:
                env.camera_obs()
        torch.cuda.synchronize(); return time.time() - t

    go(8); m0 = mem(); dt = go(A.steps); r = dict(envs=A.envs, hz=A.hz, iters=A.iters, task=A.task, camera=f"{A.width}x{A.height}" if A.camera else "", organs=env.plants.A // A.envs, dofs=int((env.plants.K0 > 0).sum()) // A.envs, start_s=round(up, 1), env_steps_s=round(A.envs * A.steps / dt, 1), physics_steps_s=round(A.steps * c.decimation / dt, 1), camera_fps=round(A.envs * A.steps / dt, 1) if A.camera else 0, gpu_mib=max(m0, mem()), finite=bool(torch.isfinite(env.plants.X).all()))
    if not A.camera:                                                             # share of the plant code in the step time
        P = env.plants; torch.cuda.synchronize(); t = time.time()
        for _ in range(50):
            P.pre_step(); P.update()
        torch.cuda.synchronize(); r["plant_code_ms"] = round((time.time() - t) / 50 * 1e3, 2); t = time.time()
        for _ in range(50):
            env.sim.step(render=False)
        torch.cuda.synchronize(); r["physx_ms"] = round((time.time() - t) / 50 * 1e3, 2)
        if A.task == "hidden_old_leaf":
            t = time.time()
            for _ in range(20):
                env.visible_share()
            torch.cuda.synchronize(); r["visible_ms"] = round((time.time() - t) / 20 * 1e3, 2); t = time.time()
            for _ in range(20):
                env.touch()
            torch.cuda.synchronize(); r["touch_ms"] = round((time.time() - t) / 20 * 1e3, 2); r["trusses"] = A.trusses; r["organs"], r["hands"] = P.A // A.envs, 1 + A.two_hands
    r["gpu_util_others"] = util
    print("[bench]", json.dumps(r), flush=True)
    if A.save and A.camera:
        import numpy as np
        from PIL import Image
        o = env.camera_obs(); n = min(4, A.envs); rgb = o["rgb"][:n].cpu().numpy(); z = (o["depth"][:n, ..., 0].cpu().numpy() * 500).clip(0, 255).astype(np.uint8); s = o["semantic"][:n, ..., 0].cpu().numpy().astype(int); pal = np.random.default_rng(3).integers(40, 255, (256, 3)).astype(np.uint8); pal[0] = 0
        Image.fromarray(np.concatenate([np.concatenate(list(rgb), 1), np.concatenate([np.repeat(k[..., None], 3, 2) for k in z], 1), np.concatenate([pal[k % 256] for k in s], 1)], 0)).save(A.save); print("[bench] labels", o["labels"], "ids", np.unique(s).tolist(), flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc(); print("[bench] FAILED", flush=True)
    sys.stdout.flush(); os._exit(0)
