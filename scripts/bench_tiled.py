"""Isaac Lab TiledCamera benchmark and label check: FPS and GPU memory for N environments at 640x480.
  bash run.sh py scripts/bench_tiled.py --usd out/render_test/bed.usda --num_envs 4 --mode rt --out /tmp/sfs/render/o
Prints lines with the prefix [bench]. This is also the reference for the render settings of training environments."""
import argparse, math, os, sys, time
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--usd", required=True); ap.add_argument("--num_envs", type=int, default=4); ap.add_argument("--mode", default="rt", choices=["rt", "rtl"])
ap.add_argument("--width", type=int, default=640); ap.add_argument("--height", type=int, default=480); ap.add_argument("--frames", type=int, default=60); ap.add_argument("--out", default="/tmp/sfs/bench")
ap.add_argument("--no-instance", action="store_true"); ap.add_argument("--rgb-only", action="store_true"); ap.add_argument("--ev", type=float, default=12.9); AppLauncher.add_app_launcher_args(ap); A = ap.parse_args()
A.headless = True; A.enable_cameras = True
A.kit_args = (A.kit_args or "") + " --/rtx/rendermode=" + {"rt": "RealTimePathTracing", "rtl": "RaytracedLighting"}[A.mode] + " --/persistent/rtx/modes/rt2/enabled=true"
app = AppLauncher(A).app
import json, numpy as np, torch, carb, omni.usd, isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from pxr import Gf, Usd, UsdGeom, UsdLux
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
from sfgen import camera_post as CP


def say(*a): print("[bench]", *a, flush=True)


# render settings for training, explained in docs/render_recipe.md
RENDER = sim_utils.RenderCfg(rendering_mode="quality", carb_settings={
    "/rtx/rendermode": {"rt": "RealTimePathTracing", "rtl": "RaytracedLighting"}[A.mode], "/rtx/sceneDb/ambientLightIntensity": 0.0,
    "/rtx/post/tonemap/op": 1, "/rtx/post/tonemap/exposureTime": 0.02, "/rtx/post/tonemap/filmIso": 100.0, "/rtx/post/tonemap/fNumber": math.sqrt(0.02 * 2 ** (A.ev + 0.4)),
    "/rtx/pathtracing/fractionalCutoutOpacity": True, "/rtx/raytracing/subsurface/enabled": True, "/rtx/rtpt/maxBounces": 4, "/rtx/rtpt/maxSpecularAndTransmissionBounces": 6})


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, render=RENDER)); stage = omni.usd.get_context().get_stage(); S = carb.settings.get_settings(); n = A.num_envs
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun"); sun.CreateAngleAttr(.53); sun.CreateIntensityAttr(75000 / math.pi); sun.CreateColorAttr(Gf.Vec3f(1, .945, .87)); x = UsdGeom.Xformable(sun); x.AddRotateZOp().Set(30.); x.AddRotateXOp().Set(42.)
    hd = os.path.join(REPO, "assets_src/hdri/kloofendal_48d_partly_cloudy_puresky/kloofendal_48d_partly_cloudy_puresky_4k_nosun.hdr"); sky = UsdLux.DomeLight.Define(stage, "/World/Sky"); sky.CreateTextureFileAttr(hd); sky.CreateTextureFormatAttr("latlong"); sky.CreateIntensityAttr(13118.); UsdGeom.Xformable(sky).AddRotateZOp().Set(154.2)
    k = math.ceil(math.sqrt(n)); UsdGeom.Xform.Define(stage, "/World/envs")
    for i in range(n):
        e = UsdGeom.Xform.Define(stage, f"/World/envs/env_{i}"); e.AddTranslateOp().Set(Gf.Vec3d(16. * (i % k), 16. * (i // k), 0)); p = stage.DefinePrim(f"/World/envs/env_{i}/Farm", "Xform"); p.GetReferences().AddReference(os.path.abspath(A.usd)); p.SetInstanceable(not A.no_instance)
    types = ["rgb"] if A.rgb_only else ["rgb", "distance_to_image_plane", "semantic_segmentation", "instance_segmentation_fast"]
    # the pose is given at spawn time: set_world_poses_from_view() after reset had no effect on the rendered image here
    q = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.05, -.62, 1.12), Gf.Vec3d(.05, -.12, .93), Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat(); rot = (q.GetReal(), *q.GetImaginary())
    cam = TiledCamera(TiledCameraCfg(prim_path="/World/envs/env_.*/Cam", offset=TiledCameraCfg.OffsetCfg(pos=(.05, -.62, 1.12), rot=rot, convention="opengl"), data_types=types, width=A.width, height=A.height, update_period=0,
        colorize_semantic_segmentation=False, colorize_instance_segmentation=False, spawn=sim_utils.PinholeCameraCfg(focal_length=18 / math.tan(math.radians(24)), horizontal_aperture=36.0, clipping_range=(.005, 100.))))
    t = time.time(); sim.reset()
    for _ in range(40): sim.step(render=True); cam.update(1 / 60, force_recompute=True)
    say("rendermode", S.get("/rtx/rendermode"), "dlss", S.get("/rtx/post/dlss/execMode"), "aa", S.get("/rtx/post/aa/op"), "ray reconstruction", S.get("/rtx-transient/dldenoiser/enabled"), f"start {time.time() - t:.1f} s")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(A.frames): sim.step(render=True); cam.update(1 / 60, force_recompute=True); cam.data.output["rgb"].float().mean().item()
    dt = (time.time() - t) / A.frames; rgb = cam.data.output["rgb"].cpu().numpy()[..., :3]
    import subprocess; mem = [l for l in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines() if l.startswith(str(os.getpid()))]
    say(f"envs {n} {A.width}x{A.height} {A.mode} {'rgb' if A.rgb_only else 'rgb+depth+sem+inst'}: {dt * 1000:.1f} ms per step, {1 / dt:.1f} steps/s, {n / dt:.0f} images/s, gpu mem", mem)
    os.makedirs(A.out, exist_ok=True); m = min(n, 4)
    CP.write_png(f"{A.out}/tiled_{A.mode}_{n}.png", np.hstack(rgb[:m]))
    if not A.rgb_only:
        for key in ("semantic_segmentation", "instance_segmentation_fast"):
            d = cam.data.output[key].cpu().numpy(); CP.write_png(f"{A.out}/tiled_{A.mode}_{n}_{key[:3]}.png", np.hstack([CP.id_colors(d[i, ..., 0].astype(np.uint32)) for i in range(m)])); inf = cam.data.info[key]; say(key, d.shape, d.dtype, "ids in image 0:", len(np.unique(d[0])), {a: inf[a] if len(inf[a]) < 14 else f"{len(inf[a])} entries, first {list(inf[a].items())[:3]}" for a in inf})


main(); sys.stdout.flush(); os._exit(0)
