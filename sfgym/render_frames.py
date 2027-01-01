"""Picture sequences of the task hidden_old_leaf, second half: path traced pictures of recorded poses (demo_hidden.py) inside the greenhouse scene.

  bash scripts/gpu_run.sh -m 7000 -w 900 bash run.sh py sfgym/render_frames.py --rec /tmp/sfs/hidden/seq/part.npz --out docs/img/removal --spp 192 > log 2>&1
Writes <out>/<mode>_<i>_outside.png and <mode>_<i>_wrist.png, <mode>_outside_sheet.png, <mode>_wrist_sheet.png (with captions and a
thin outline of the whole target leaf, also where it is covered; the single pictures have none). Light, exposure and camera response as in
scripts/render_isaac.py. The recorded plants replace those of the scene at x = --x of the front bed; the twine of this bed is left out (the hands would cross it).
  --cam eye;target;hfov    outside camera, metres relative to the crown of the middle plant       --frames 0,2,5   only some moments      --quick   small and noisy
        several cameras "a|b|c" to compare them: outside, outside1, outside2
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--rec", required=True); ap.add_argument("--out", default=os.path.join(ROOT, "docs/img/removal")); ap.add_argument("--scene", default=os.path.join(ROOT, "out/scenes/strawberry_lite.usda")); ap.add_argument("--x", type=float, default=16.089); ap.add_argument("--cam", default=".34,-.58,.32;.02,-.05,.035;42"); ap.add_argument("--res", default="1280x720"); ap.add_argument("--spp", type=int, default=192); ap.add_argument("--ev", default="11.9,11.5", help="exposure outside, wrist"); ap.add_argument("--hdri", default="kloofendal_48d_partly_cloudy_puresky"); ap.add_argument("--sky_lux", type=float, default=18000.0); ap.add_argument("--frames", default=""); ap.add_argument("--views", default="outside,wrist"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--fstop", type=float, default=0.0); A = ap.parse_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": 640, "height": 360, "multi_gpu": False, "extra_args": ["--/persistent/rtx/modes/pt/enabled=true", "--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false", "--/rtx/materialDb/syncLoads=true", "--/rtx/hydra/materialSyncLoads=true", "--/omni.kit.plugin/syncUsdLoads=true", "--/rtx-transient/resourcemanager/enableTextureStreaming=true", "--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=" + os.environ.get("SF_TEXBUDGET", "0.06")]})
import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

from sfgen import camera_post as CP  # noqa: E402

say = lambda *a: print("[frames]", *a, flush=True)
BED_Y, ROW, BED_H = 1.333 * 4.5, 0.10, 0.98


def lights(st):
    """Sky and sun in photometric units, see scripts/render_isaac.py."""
    d = os.path.join(ROOT, "assets_src/hdri", A.hdri); f = sorted(os.listdir(d)); b = os.path.join(d, next(x for x in f if x.endswith(".hdr") and "_nosun" not in x))[:-4]; info = json.load(open(b + "_sky.json")); tex = b + "_nosun.hdr" if os.path.exists(b + "_nosun.hdr") else b + ".hdr"; s = UsdLux.DomeLight.Define(st, "/SfRender/Sky"); s.CreateTextureFileAttr(tex); s.CreateTextureFormatAttr("latlong"); s.CreateIntensityAttr(A.sky_lux / float(np.dot(info["E_sky_per_unit"], [.2126, .7152, .0722])))
    if info.get("has_sun"):
        s = UsdLux.DistantLight.Define(st, "/SfRender/Sun"); s.CreateAngleAttr(.53); s.CreateNormalizeAttr(True); s.CreateIntensityAttr(75000 / math.pi); s.CreateColorAttr(Gf.Vec3f(1.0, .945, .87)); x = UsdGeom.Xformable(s); x.AddRotateZOp().Set(90.0 - info["sun_azimuth_tex_deg"]); x.AddRotateXOp().Set(90.0 - info["sun_elevation_deg"])


def camera(st, path, hfov, w, h, fstop=0.0, focus=.5):
    c = UsdGeom.Camera.Define(st, path); c.CreateHorizontalApertureAttr(36.0); c.CreateVerticalApertureAttr(36.0 * h / w); c.CreateFocalLengthAttr(18 / math.tan(math.radians(hfov) / 2)); c.CreateClippingRangeAttr(Gf.Vec2f(.005, 1000)); c.CreateFStopAttr(fstop); c.CreateFocusDistanceAttr(focus); return UsdGeom.Xformable(c).AddTransformOp()


def matrix(p, off):
    """x y z qx qy qz qw -> matrix"""
    m = Gf.Matrix4d(); m.SetRotate(Gf.Quatd(float(p[6]), *[float(v) for v in p[3:6]]).GetNormalized()); m.SetTranslateOnly(Gf.Vec3d(*[float(a + b) for a, b in zip(p[:3], off)])); return m


def main():
    z = np.load(A.rec, allow_pickle=False); meta = json.loads(str(z["meta"])); P = z["poses"]; keys = meta["keys"]; t0 = time.time(); ctx = omni.usd.get_context(); ctx.open_stage(A.scene); st = ctx.get_stage(); st.SetEditTarget(st.GetSessionLayer()); UsdGeom.Xform.Define(st, "/SfRender"); lights(st); off = np.array([A.x, BED_Y, 0.0]); n = len(meta["assets"]); W, H = map(int, A.res.split("x")); W, H = (W // 2, H // 2) if A.quick else (W, H); spp = 32 if A.quick else A.spp
    for p in st.GetPrimAtPath("/World/plants_04").GetChildren():                 # make room for the simulated plants
        t = UsdGeom.Xformable(p).GetLocalTransformation().ExtractTranslation()
        if t[1] < BED_Y and abs(t[0] - A.x) < (n / 2) * .175 and p.GetName().startswith("p"):
            p.SetActive(False)
    for k in range(7):
        q = st.GetPrimAtPath(f"/World/bench/b04_{k}")
        if q and abs(2 + 4 * k + 2 - A.x) < 2.6:
            q.SetInstanceable(False)
            for m in q.GetChildren():
                if m.GetName().startswith("string"):
                    m.SetActive(False)
    ops = {}
    for i, a in enumerate(meta["assets"]):
        vis = os.path.join(os.path.dirname(a), "vis.usdc"); sv = Usd.Stage.Open(vis); have = {str(p.GetName()) for p in sv.GetPrimAtPath("/vis").GetChildren()}
        for k in keys:
            pl, _, b = k.partition("/")
            if pl == f"plant_{i}" and b in have:
                x = UsdGeom.Xform.Define(st, f"/World/sim/{pl}/{b}"); x.GetPrim().GetReferences().AddReference(vis, Sdf.Path(f"/vis/{b}")); ops[k] = x.AddTransformOp()
    for h in ("robot", "holder"):
        if meta[h]:
            g = UsdGeom.Xform.Define(st, f"/World/sim/{h}"); g.GetPrim().GetReferences().AddReference(meta[h])
            for k in keys:
                if k.startswith(h + "/"):
                    x = UsdGeom.Xformable(st.GetPrimAtPath(f"/World/sim/{k}")); x.ClearXformOpOrder(); ops[k] = x.AddTransformOp()
    tp, tn = meta["target"]; skin = {}                                          # meshes of the target leaf, for the outline on the contact sheets
    for k in ops:
        if k.startswith(f"plant_{tp}/{tn}_"):
            for q in Usd.PrimRange(st.GetPrimAtPath(f"/World/sim/{k}"), Usd.TraverseInstanceProxies()):
                if q.IsA(UsdGeom.Mesh):
                    m = UsdGeom.Mesh(q); v = np.array(m.GetPointsAttr().Get(), dtype=float); c = np.array(m.GetFaceVertexCountsAttr().Get()); j = np.array(m.GetFaceVertexIndicesAttr().Get()); a = np.cumsum(c) - c; rel = np.array(UsdGeom.XformCache().ComputeRelativeTransform(q, st.GetPrimAtPath(f"/World/sim/{k}"))[0]); skin.setdefault(k, []).append((v @ rel[:3, :3] + rel[3, :3], [j[x:x + y] for x, y in zip(a, c)]))
    crown = np.array([A.x, BED_Y - ROW, BED_H]); cams = A.cam.split("|"); fov = {"wrist": 2 * math.degrees(math.atan(meta["tan_h"]))}
    for i, c in enumerate(cams):
        e, t, f = c.split(";"); eye, tgt = crown + list(map(float, e.split(","))), crown + list(map(float, t.split(","))); fov["outside" + (str(i) if i else "")] = float(f); camera(st, "/SfRender/outside" + (str(i) if i else ""), float(f), W, H, A.fstop, float(np.linalg.norm(eye - tgt))).Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse())
    wrist = camera(st, "/SfRender/wrist", 2 * math.degrees(math.atan(meta["tan_h"])), W, H); turn = Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 1)          # camera looks along -Z, up +Y -> X forward, Z up

    def place(i):
        with Sdf.ChangeBlock():
            for k, o in ops.items():
                o.Set(matrix(P[i, keys.index(k)], off))
        wrist.Set(turn * matrix(P[i, keys.index("camera")], off))

    def tile(img, v, i):
        """Picture for the contact sheet: thin outline of the whole target leaf, also where other leaves cover it, and a caption."""
        import cv2
        from PIL import Image, ImageDraw, ImageFont
        cam = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath("/SfRender/" + v)).GetInverse()); fx = W / 2 / math.tan(math.radians(fov[v]) / 2); mask = np.zeros((H, W), np.uint8)
        for k, ms in skin.items():
            to = np.array(matrix(P[i, keys.index(k)], off)) @ cam
            for vtx, faces in ms:
                c = vtx @ to[:3, :3] + to[3, :3]; z = -c[:, 2]; uv = np.stack([W / 2 + fx * c[:, 0] / np.maximum(z, .01), H / 2 - fx * c[:, 1] / np.maximum(z, .01)], 1); ok = z > .02; uv = np.clip(uv, -9999, 9999).round().astype(np.int32)
                for q in faces:
                    if ok[q].all():
                        cv2.fillConvexPoly(mask, uv[q], 255)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); im = img.copy(); w = max(1, W // 640); cv2.drawContours(im, cs, -1, (30, 30, 30), 2 * w + 1, cv2.LINE_AA); cv2.drawContours(im, cs, -1, (255, 255, 255), w, cv2.LINE_AA)
        bar = int(H * .085); out = Image.new("RGB", (W, H + bar), (18, 18, 18)); out.paste(Image.fromarray(im), (0, 0)); x = meta["info"][i]; names = {"before": "hands wait", "after": "fresh leaves held aside", "grasped": "old leaf grasped at its stalk", "released": "fresh leaves released", "removed": "old leaf pulled"}; ImageDraw.Draw(out).text((int(H * .02), H + bar // 2), f"{i + 1}  {names.get(x['name'], x['name'])}" + (f", {100 * x['visible']:.0f} % of the old leaf visible to the wrist camera" if i < 4 else ""), fill=(235, 235, 235), anchor="lm", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", int(bar * .52))); return np.asarray(out)

    S = carb.settings.get_settings(); per = min(spp, 32); b = 6
    for k, v in {"/rtx/rendermode": "PathTracing", "/rtx/sceneDb/ambientLightIntensity": 0.0, "/rtx/post/motionblur/enabled": False, "/rtx/domeLight/upperLowerStrategy": 0, "/rtx/pathtracing/spp": per, "/rtx/pathtracing/totalSpp": spp, "/rtx/pathtracing/clampSpp": 0, "/rtx/pathtracing/maxBounces": b, "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 12, "/rtx/pathtracing/maxVolumeBounces": 64, "/rtx/pathtracing/fractionalCutoutOpacity": True, "/rtx/pathtracing/optixDenoiser/enabled": True, "/rtx/pathtracing/optixDenoiser/blendFactor": 0.0, "/rtx/raytracing/subsurface/enabled": True, "/rtx/post/dlss/execMode": 2, "/rtx/post/aa/op": 0, "/rtx/post/dof/overrideEnabled": False, "/rtx/post/tonemap/fNumber": 5.0, "/rtx/post/tonemap/exposureTime": .02, "/rtx/post/tonemap/filmIso": 100.0, "/rtx/post/tonemap/cm2Factor": 1.0}.items():
        S.set(k, v)
    NITS = .907 * 25 / .02; views = {}
    for v in A.views.split(",") + [f"outside{i}" for i in range(1, len(cams))]:
        rp = rep.create.render_product(f"/SfRender/{v}", (W, H), name="rp_" + v); an = rep.AnnotatorRegistry.get_annotator("HdrColor"); an.attach(rp); rp.hydra_texture.set_updates_enabled(False); views[v] = (rp, an)

    def wait(n):
        for _ in range(4000):
            app.update(); _, a, c = ctx.get_stage_loading_status()
            if a >= c or c == 0:
                break
        for _ in range(n):
            app.update()

    idx = list(map(int, A.frames.split(","))) if A.frames else list(range(len(P))); place(idx[0]); wait(8); say(f"stage ready after {time.time()-t0:.0f} s, moments {[x['name'] for x in meta['info']]}"); ev = dict(zip(("outside", "wrist"), map(float, A.ev.split(",")))); ev.update({v: ev["outside"] for v in views if v not in ev}); os.makedirs(A.out, exist_ok=True); pics = {v: [] for v in views}
    for v, (rp, an) in views.items():
        rp.hydra_texture.set_updates_enabled(True); wb = None
        for i in idx:
            t1 = time.time(); place(i); S.set("/rtx/pathtracing/totalSpp", 1); S.set("/rtx/pathtracing/maxBounces", b - 1); [app.update() for _ in range(6 if i == idx[0] else 3)]; wait(1); S.set("/rtx/pathtracing/maxBounces", b); app.update(); S.set("/rtx/pathtracing/totalSpp", spp); [app.update() for _ in range(math.ceil(spp / per) + 3)]; rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True); hdr = np.asarray(an.get_data(), dtype=np.float32)[..., :3] * NITS; wb = CP.auto_wb(hdr) if wb is None else wb; img = CP.develop(hdr, ev[v], strength=.5, seed=i, wb=wb); f = os.path.join(A.out, f"{meta['mode']}_{i}_{v}.png"); CP.write_png(f, img); pics[v].append(tile(img, v, i)); say(f"{f} {time.time()-t1:.1f} s, median {np.median(hdr):.0f} nits, metered EV {CP.meter_ev100(hdr):.1f}, {meta['info'][i]}")
        rp.hydra_texture.set_updates_enabled(False)
        if len(pics[v]) == 6 or A.quick:
            import cv2
            a = np.concatenate([np.concatenate(pics[v][:3], 1)] + ([np.concatenate(pics[v][3:], 1)] if len(pics[v]) == 6 else []), 0); CP.write_png(os.path.join(A.out, f"{meta['mode']}_{v}_sheet.png"), cv2.resize(a, (3840, 3840 * a.shape[0] // a.shape[1]), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    import traceback
    try:
        main(); say("finished")
    except Exception:
        traceback.print_exc(); say("FAILED")
    sys.stdout.flush(); os._exit(0)
