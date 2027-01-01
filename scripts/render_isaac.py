"""Render any USD in Isaac Sim 5.1 headless: all cameras in one launch, PNG out, clean exit.

  bash run.sh render --usd out/scenes/x.usd --cams front,close --mode pt --spp 256 --res 1920x1080 --out docs/img/x
  --cams   JSON file {name: {eye, target, hfov | focal_mm, roll, aperture_mm, focus, res}}, or names of presets (see PRESETS),
           or "usd" for all cameras found in the stage, or "auto" (three views around the bounding box). Default: <usd>_cams.json or auto
           Optional keys for a camera fitted to a photo: matrix (camera to world, row vectors, USD axes), f_px, c_px (principal point), with res;
           optional keys that replace the options of the same name for one camera: ev, wb, wb_mul, grade, toe, sat, white (exposed value that burns out, 3.2), bleach (how far burnt-out colours turn white, .45)
  --cam    only these cameras of the file (comma separated)
  --mode   pt (RTX Interactive path tracing), rt (RTX Real-Time 2.0), rtl (legacy ray traced lighting)
  --hdri   path of a lat-long .hdr. If <name>_nosun.hdr and <name>_sky.json exist (python -m sfgen.sky) the sun becomes a DistantLight
  --sun    auto | off | "elevation,azimuth[,lux]"   direct normal illuminance in lux, azimuth from +X counter clockwise
  --sky-lux  horizontal illuminance of the sky without the sun
  --exposure EV100 of the camera (bright greenhouse 12.5 - 13.5, overcast 11.5 - 12.5) or "auto" (grey-world metering from a test frame)
  --tone   photo (own camera response from the HDR image) | rtx (tone mapper of the renderer, same settings as training, "auto" = EV 12.9)
  --labels also write class / instance segmentation (colour PNG + json legend)
  --post   0..1 strength of the camera imperfections (sfgen/camera_post.py)
"""
import argparse, json, math, os, sys, time

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--usd", required=True); ap.add_argument("--cams", default=None); ap.add_argument("--cam", default=None); ap.add_argument("--out", default=None)
ap.add_argument("--mode", default="pt", choices=["pt", "rt", "rtl"]); ap.add_argument("--spp", type=int, default=256)
ap.add_argument("--res", default="1920x1080"); ap.add_argument("--hdri", default="kloofendal_48d_partly_cloudy_puresky")
ap.add_argument("--sun", default="auto"); ap.add_argument("--sky-lux", type=float, default=18000.0); ap.add_argument("--sky-rot", type=float, default=0.0)
ap.add_argument("--exposure", default="auto"); ap.add_argument("--tone", default="photo", choices=["photo", "rtx"]); ap.add_argument("--post", type=float, default=0.0)
ap.add_argument("--wb", default="auto", help="auto or r,g,b gains")
ap.add_argument("--grade", type=float, default=0.0, help="contrast of the camera profile, 0 = neutral, 0.22 = phone video")
ap.add_argument("--wb-mul", default="1,1,1", help="gains on top of --wb, e.g. 1.05,1,0.9 for a warmer picture"); ap.add_argument("--toe", type=float, default=0.010)
ap.add_argument("--labels", action="store_true"); ap.add_argument("--no-denoise", action="store_true"); ap.add_argument("--denoise-blend", type=float, default=0.0, help="share of the raw image kept, for fine texture"); ap.add_argument("--bounces", default="6,12")
ap.add_argument("--rt-frames", type=int, default=64); ap.add_argument("--keep-lights", action="store_true", help="use the lights of the stage, add none")
ap.add_argument("--set", action="append", default=[], help="extra carb setting, e.g. /rtx/pathtracing/maxBounces=8"); ap.add_argument("--save-hdr", action="store_true")
ap.add_argument("--tag", default="", help="suffix of the file names"); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
T0 = time.time()


def say(*a): print("[render]", *a, flush=True)


MODE = {"pt": "PathTracing", "rt": "RealTimePathTracing", "rtl": "RaytracedLighting"}[A.mode]
W, H = (int(v) for v in A.res.lower().split("x"))
from isaacsim import SimulationApp
extra = ["--/persistent/rtx/modes/rt2/enabled=true", "--/persistent/rtx/modes/pt/enabled=true", "--/persistent/rtx/modes/rt/enabled=true",
         "--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false", "--/rtx/materialDb/syncLoads=true",
         "--/rtx/hydra/materialSyncLoads=true", "--/omni.kit.plugin/syncUsdLoads=true"]
extra += ["--/rtx-transient/resourcemanager/enableTextureStreaming=true", "--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=" + os.environ.get("SF_TEXBUDGET", "0.06")] + ["--" + kv for kv in A.set if kv.startswith("/rtx-transient")]      # GPU is shared: cap the texture pool
app = SimulationApp({"headless": True, "renderer": MODE, "width": 640, "height": 360, "multi_gpu": False, "extra_args": extra})
import numpy as np, carb
import omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf
S = carb.settings.get_settings()


def setting(k, v): S.set(k, v)


def gpu_mb():
    import subprocess
    try: return next((int(l.split(",")[1]) for l in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines() if int(l.split(",")[0]) == os.getpid()), 0)
    except Exception: return 0


PRESETS = {   # bed row along X at height about 1 m, aisle on the -Y side
    "front": dict(eye=[.05, -.62, 1.12], target=[.05, -.12, .93], hfov=48), "close": dict(eye=[-.12, -.36, .90], target=[-.10, -.16, .88], hfov=55),
    "under": dict(eye=[-.1, -.34, .80], target=[-.05, -.05, 1.06], hfov=60), "aisle": dict(eye=[-2.0, -.75, 1.25], target=[1.5, -.35, 1.0], hfov=65),
    "wide": dict(eye=[-3.5, -1.0, 1.7], target=[2.0, 0, 1.1], hfov=72), "wrist": dict(eye=[0, -.38, .95], target=[0, -.12, .92], hfov=87)}


def load_cams(stage):
    c = A.cams
    if c is None:
        j = os.path.splitext(A.usd)[0] + "_cams.json"; c = j if os.path.exists(j) else "auto"
    if c == "usd": return {p.GetName(): {"prim": str(p.GetPath())} for p in stage.Traverse() if p.IsA(UsdGeom.Camera) and not str(p.GetPath()).startswith("/Omniverse")}
    if c == "auto":
        b = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
        m = np.array(b.GetMidpoint()); r = .5 * np.linalg.norm(np.array(b.GetSize())); d = r / math.tan(math.radians(20)) * 1.05
        return {k: dict(eye=(m + d * np.array(v) / np.linalg.norm(v)).tolist(), target=m.tolist(), hfov=50) for k, v in
                dict(front=(0, -1, .15), three_quarter=(-.7, -1, .6), below=(.3, -1, -.5)).items()}
    if c.endswith(".json"):
        j = json.load(open(c)); return {k: j[k] for k in A.cam.split(",")} if A.cam else j
    j = os.path.splitext(A.usd)[0] + "_cams.json"; own = json.load(open(j)) if os.path.exists(j) else {}          # names: first those of the scene, then the presets
    return {k: own[k] if k in own else PRESETS[k] for k in c.split(",")}


def add_camera(stage, name, c):
    p = "/SfRender/cam_" + "".join(ch if ch.isalnum() else "_" for ch in name); cam = UsdGeom.Camera.Define(stage, p); eye, tgt = Gf.Vec3d(*c["eye"]), Gf.Vec3d(*c["target"]); up = Gf.Vec3d(0, 0, 1)
    if abs((tgt - eye).GetNormalized() * up) > .995: up = Gf.Vec3d(0, 1, 0)
    m = Gf.Matrix4d().SetLookAt(eye, tgt, up).GetInverse()
    if c.get("roll"): m = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(c["roll"]))) * m
    if "matrix" in c: m = Gf.Matrix4d(*[float(v) for r in c["matrix"] for v in r])
    UsdGeom.Xformable(cam).AddTransformOp().Set(m); w, h = c.get("res", (W, H)); ap_mm = 36.0; f = c.get("focal_mm") or ap_mm / 2 / math.tan(math.radians(c.get("hfov", 60)) / 2)
    if "f_px" in c: f = ap_mm * c["f_px"] / w
    if "c_px" in c: cam.CreateHorizontalApertureOffsetAttr(ap_mm * (.5 - c["c_px"][0] / w)); cam.CreateVerticalApertureOffsetAttr(ap_mm * h / w * (c["c_px"][1] / h - .5))          # principal point off the centre of the picture
    cam.CreateHorizontalApertureAttr(ap_mm); cam.CreateVerticalApertureAttr(ap_mm * h / w); cam.CreateFocalLengthAttr(f); cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 1000))
    # Depth of field: give the real lens opening "aperture_mm" (phone 2.2, RealSense D405 about 1, full frame 50 mm f/4 12.5).
    # USD focal length is in tenths of a scene unit (36 -> 3.6 m in a metre stage), so fStop = focal / opening gets a big number.
    dist = float((tgt - eye).GetLength()); mpu = UsdGeom.GetStageMetersPerUnit(stage); cam.CreateFocusDistanceAttr(float(c.get("focus", dist)))
    n = float(f / 10.0 * mpu / (c["aperture_mm"] / 1000.0)) if c.get("aperture_mm") else float(c.get("fstop", 0.0))          # "fstop" = raw USD value for path tracing
    cam.CreateFStopAttr(n if A.mode == "pt" else n / 10.0)          # Real-Time 2.0 needs a ten times smaller number for the same blur (measured)
    return p


def hdri_path(h):
    if h in ("none", "off"): return None
    if os.path.exists(h): return os.path.abspath(h)
    d = os.path.join(REPO, "assets_src", "hdri", h); f = [x for x in sorted(os.listdir(d)) if x.endswith((".hdr", ".exr")) and "_nosun" not in x]; return os.path.join(d, f[0])


def add_lights(stage):
    """Sky (DomeLight) + sun (DistantLight) in photometric units: nits for the sky, lux for the sun."""
    p = hdri_path(A.hdri); info = {}; tex = p
    if p:
        b = os.path.splitext(p)[0]
        if os.path.exists(b + "_sky.json"):
            info = json.load(open(b + "_sky.json"))
            if info["has_sun"] and os.path.exists(b + "_nosun.hdr"): tex = b + "_nosun.hdr"
        Eu = float(np.dot(info.get("E_sky_per_unit", [math.pi] * 3), [.2126, .7152, .0722]))
        d = UsdLux.DomeLight.Define(stage, "/SfRender/Sky"); d.CreateTextureFileAttr(tex); d.CreateTextureFormatAttr("latlong"); d.CreateIntensityAttr(A.sky_lux / Eu)
        UsdGeom.Xformable(d).AddRotateZOp().Set(A.sky_rot)
        say(f"sky {os.path.basename(tex)} intensity {A.sky_lux / Eu:.0f} -> {A.sky_lux:.0f} lx horizontal")
    if A.sun == "off" or (A.sun == "auto" and not info.get("has_sun")): return None
    if A.sun == "auto": el, az, lux = info["sun_elevation_deg"], tex_az(info["sun_azimuth_tex_deg"]) + A.sky_rot, 75000.0
    else: v = [float(x) for x in A.sun.split(",")]; el, az = v[:2]; lux = v[2] if len(v) > 2 else 75000.0
    s = UsdLux.DistantLight.Define(stage, "/SfRender/Sun"); s.CreateAngleAttr(0.53); s.CreateNormalizeAttr(True); s.CreateIntensityAttr(lux / math.pi);      # RTX: illuminance = pi * intensity, whatever angle / normalize say
    s.CreateColorAttr(Gf.Vec3f(1.0, .945, .87))
    x = UsdGeom.Xformable(s); x.AddRotateZOp().Set(az + 90.0); x.AddRotateXOp().Set(90.0 - el)      # light shines along local -Z
    say(f"sun elevation {el:.1f} azimuth {az:.1f} {lux:.0f} lx direct normal"); return el, az


def tex_az(a): return AZ_SIGN * a + AZ_OFF


AZ_SIGN, AZ_OFF = -1.0, 0.0          # calibrated: column u of a lat-long texture lies at azimuth -360 u degrees from +X


def wait_loaded(n=8):
    ctx = omni.usd.get_context()
    for _ in range(4000):
        app.update(); _, f, t = ctx.get_stage_loading_status()
        if f >= t or t == 0: break
    for _ in range(n): app.update()


def main():
    usd = os.path.abspath(A.usd); out = os.path.abspath(A.out or os.path.join(REPO, "docs/img/render_tests")); os.makedirs(out, exist_ok=True); ctx = omni.usd.get_context()
    if not ctx.open_stage(usd): say("cannot open", usd); return 2
    stage = ctx.get_stage(); stage.SetEditTarget(stage.GetSessionLayer()); UsdGeom.Xform.Define(stage, "/SfRender")
    cams = load_cams(stage)
    for k, c in cams.items():
        if "prim" not in c: c["prim"] = add_camera(stage, k, c)
    if not A.keep_lights: add_lights(stage)
    setting("/rtx/rendermode", MODE); setting("/rtx/sceneDb/ambientLightIntensity", 0.0); setting("/rtx/post/motionblur/enabled", False); setting("/rtx/domeLight/upperLowerStrategy", 0)
    per = min(A.spp, int(os.environ.get("SF_PER", "32"))); b, bs = (int(v) for v in A.bounces.split(","))
    for k, v in {"spp": per, "totalSpp": A.spp, "clampSpp": 0, "maxBounces": b, "maxSpecularAndTransmissionBounces": bs, "maxVolumeBounces": 64, "fractionalCutoutOpacity": True,
                 "optixDenoiser/enabled": not A.no_denoise, "optixDenoiser/blendFactor": A.denoise_blend}.items(): setting("/rtx/pathtracing/" + k, v)
    for k, v in {"maxBounces": b, "maxSpecularAndTransmissionBounces": bs}.items(): setting("/rtx/rtpt/" + k, v)
    setting("/rtx/raytracing/subsurface/enabled", True)          # otherwise SfFruitSSS / OmniSurface subsurface is black in Real-Time 2.0
    setting("/rtx/post/dlss/execMode", 2); setting("/rtx/post/aa/op", 3 if A.mode != "pt" else 0); setting("/rtx/post/dof/overrideEnabled", False)
    from sfgen import camera_post as CP
    fno = 5.0
    if A.tone == "rtx":          # one exposure for all cameras, linear operator: closest to --tone photo (docs/render_recipe.md), same as scripts/bench_tiled.py
        fno = math.sqrt(.02 * 2.0 ** ((12.9 if A.exposure == "auto" else float(A.exposure)) + .4)); setting("/rtx/post/tonemap/op", 1)
    setting("/rtx/post/tonemap/fNumber", fno); setting("/rtx/post/tonemap/exposureTime", .02); setting("/rtx/post/tonemap/filmIso", 100.0); setting("/rtx/post/tonemap/cm2Factor", 1.0)
    NITS = 0.907 * fno ** 2 / .02        # HdrColor is already multiplied with the exposure of the tone mapper; this brings it back to cd/m2
    for kv in A.set:
        k, v = kv.split("=", 1); lo = v.lower(); num = lo.replace(".", "").replace("-", "").replace("e", "").isdigit()
        setting(k, lo == "true" if lo in ("true", "false") else (float(v) if "." in v or "e" in lo else int(v)) if num else v)
    rps = {}
    for k, c in cams.items():
        rp = rep.create.render_product(c["prim"], tuple(c.get("res", (W, H))), name="rp_" + c["prim"].rsplit("/", 1)[-1]); an = {}
        for nm, a in {"ldr": "LdrColor", "hdr": "HdrColor", **({"sem": "semantic_segmentation", "inst": "instance_segmentation_fast"} if A.labels else {})}.items():
            an[nm] = rep.AnnotatorRegistry.get_annotator(a, init_params={"colorize": False} if nm in ("sem", "inst") else None); an[nm].attach(rp)
        rp.hydra_texture.set_updates_enabled(False); rps[k] = (rp, an)
    wait_loaded(); say(f"mode {MODE}, stage loaded after {time.time() - T0:.1f} s, cameras {list(cams)}, gpu {gpu_mb()} MiB")
    ev = None if A.exposure == "auto" else float(A.exposure)
    missing = []
    for k, (rp, an) in rps.items():
        for key, on in (("hide", False), ("show", True)):          # optional lists of prim paths in the camera file, e.g. two states of one plant
            for q in cams[k].get(key, []):
                p = stage.GetPrimAtPath(q)
                if not p: say(f"camera {k}: no prim {q} to {key}"); continue
                im = UsdGeom.Imageable(p); im.MakeVisible() if on else im.MakeInvisible()
        rp.hydra_texture.set_updates_enabled(True); t = time.time()
        n = (math.ceil(A.spp / per) + 3) if A.mode == "pt" else A.rt_frames
        if A.mode == "pt":
            setting("/rtx/pathtracing/totalSpp", 1); setting("/rtx/pathtracing/maxBounces", max(1, b - 1))
            for _ in range(int(os.environ.get("SF_WARM", "6"))): app.update()          # texture streaming; a changed bounce count then restarts the accumulation
            wait_loaded(1); setting("/rtx/pathtracing/maxBounces", b); app.update(); setting("/rtx/pathtracing/totalSpp", A.spp)
        t1 = time.time()
        for _ in range(n): app.update()
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)          # delivers the annotator data
        for q in range(12):   # the annotator is sometimes empty for a few frames after a camera change
            if np.asarray(an["hdr"].get_data()).size: break
            say(k, "no image data, retry", q); app.update(); rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        else: say(k, "no image data, camera skipped"); missing.append(k); rp.hydra_texture.set_updates_enabled(False); continue
        dt = time.time() - t1; hdr = np.asarray(an["hdr"].get_data(), dtype=np.float32)[..., :3] * NITS; ldr = np.asarray(an["ldr"].get_data())[..., :3]
        say(f"gpu {gpu_mb()} MiB"); say(f"{k}: {n} frames {dt:.2f} s (+{t1 - t:.1f} s warm up), nits mean {hdr.mean():.4g} median {np.median(hdr):.4g} p99 {np.percentile(hdr, 99):.4g} max {hdr.max():.4g}, ldr mean {ldr.mean():.1f}")
        base = os.path.join(out, f"{os.path.splitext(os.path.basename(usd))[0]}_{k}_{A.mode}{A.tag}")
        if A.save_hdr: np.save(base + "_hdr.npy", hdr.astype(np.float32))
        if A.tone == "photo":
            e = float(cams[k]["ev"]) if "ev" in cams[k] else ev if ev is not None else CP.meter_ev100(hdr); img = CP.develop(hdr, e, strength=A.post, seed=A.seed, wb=cams[k].get("wb") or ("auto" if A.wb == "auto" else [float(v) for v in A.wb.split(",")]), toe=cams[k].get("toe", A.toe), white=cams[k].get("white", 3.2), contrast=cams[k].get("grade", A.grade), wb_mul=cams[k].get("wb_mul") or [float(v) for v in A.wb_mul.split(",")], sat=cams[k].get("sat", 1.0), bleach=cams[k].get("bleach", .45)); say(f"{k}: EV100 {e:.2f}")
        else: img = CP.imperfections(ldr, A.post, A.seed) if A.post > 0 else ldr
        CP.write_png(base + ".png", img)
        if A.labels:
            for nm in ("sem", "inst"):
                d = an[nm].get_data(); ids = np.asarray(d["data"]).astype(np.uint32); ids = ids.reshape(ids.shape[:2]); info = d["info"]
                CP.write_png(base + f"_{nm}.png", CP.id_colors(ids)); json.dump({"idToLabels": {str(a): b for a, b in info.get("idToLabels", {}).items()}, "idToSemantics": {str(a): b for a, b in info.get("idToSemantics", {}).items()},
                          "pixels": {str(a): int(b) for a, b in zip(*np.unique(ids, return_counts=True))}}, open(base + f"_{nm}.json", "w"), indent=1)
            say(f"{k}: labels {json.load(open(base + '_sem.json'))['idToLabels']}")
        say("wrote", base + ".png"); rp.hydra_texture.set_updates_enabled(False)
    import subprocess
    try: say("gpu", subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.replace("\n", " ; "), "own pid", os.getpid())
    except Exception: pass
    return 3 if missing else 0


try: rc = main()
except Exception:
    import traceback; traceback.print_exc(); rc = 1
if rc == 0: say(f"finished in {time.time() - T0:.1f} s")
sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
