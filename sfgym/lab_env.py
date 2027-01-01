"""Lab mock-up as a learning environment: artificial strawberries on the steel rack of the lab, one rack per environment.

Same task code, observations, rewards and robot slot as removal_env.py (task "fruit": take a ripe fruit off without hurting the rest), other scene: rack, foam, room and lamps of out/lab/rack.usdc, sprays and leaves
of out/lab/plants at the places read from the photos (sfgen/lab_spec.py). What was learned here can be tried on the real rack.

  cfg = LabEnvCfg(); cfg.scene.num_envs = 64; cfg.camera = True; env = LabEnv(cfg)
  cfg.layout = "b" (present state, 7 sprays) | "a" (older arrangement with the black box, 5 sprays)
  cfg.sprays = ("b_s4", "b_s5")     only these are articulated, the others are pictures (faster); () = all of the layout
  cfg.target_fruit = "b_s4/ripe_fruit_r1"   (short: "b_s4/r1") only this fruit is the target, the other ripe ones have to stay on; a tuple allows several. "" = drawn at every reset from all ripe ones
  cfg.n_leaves = 6                  leaves that bend when they are touched: those nearest to the ripe fruits
  cfg.fruit_pull = (4.0, 5.0, 6.0)  N, force that takes a fruit off its wire (low, nominal, high): put the measured one here, organ_params.LAB is only assumed
  cfg.policy_obs = "real"           the policy sees only what the real rack gives as well: joints, tool pose, fruit position and diameter with errors

Environment frame: x = 0 in the middle of the rack, y = 0 its front plane (the robot stands on the -y side), z = 0 the floor, shelf board at z = SHELF = 1.10 m (rack 80 cm wide, both as at the real rack).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from sfgen.lab_spec import RACK_W, G as RACK

from . import floating_gripper, organ_params as OPM
from .organ_physics import CACHE, FRUIT, _api, _xf, plant_parts, visual_plant
from .removal_env import ROOT, RemovalEnv, RemovalEnvCfg

LAB = os.path.join(ROOT, "out/lab"); SHELF = RACK["shelf_h"]; _LAB0 = dict(OPM.LAB)


def layout(name, folder=os.path.join(LAB, "plants")):
    """{file name: (x, y, z, yaw deg)} of the sprays and leaves, environment frame."""
    out = {}
    for x in json.load(open(os.path.join(folder, f"layout_{name}.json")))["plants"]:
        p, (w, i, j, k) = x["pos"], x["quat"]; assert abs(i) + abs(j) < 1e-6, "only turned about the vertical axis"; out[x["name"]] = (p[0] - RACK_W / 2, p[1], p[2] + SHELF, math.degrees(2 * math.atan2(k, w)))
    return out


def _rack(name):
    """rack.usdc opened with the arrangement `name`; the choice is written into the session layer only."""
    from pxr import Usd
    src = os.path.join(LAB, "rack.usdc"); full = Usd.Stage.Open(src); full.SetEditTarget(full.GetSessionLayer()); full.GetDefaultPrim().GetVariantSet("layout").SetVariantSelection(name); return src, full


def scene_usd(name):
    """rack.usdc without its lamps, as one block that all environments share (lamps inside of an instance do not shine), and the list of the lamps."""
    from pxr import Sdf, Usd, UsdLux
    os.makedirs(os.path.join(CACHE, "lab"), exist_ok=True); src, full = _rack(name); f = os.path.join(CACHE, "lab", f"rack_{name}_{int(os.path.getmtime(src))}.usda"); lamps = [str(p.GetPath()) for p in full.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    if not os.path.exists(f):
        st = Usd.Stage.CreateInMemory(); st.GetRootLayer().subLayerPaths = [os.path.relpath(src, os.path.dirname(f))]; st.GetRootLayer().Export(f); st = Usd.Stage.Open(f); r = st.GetPrimAtPath(full.GetDefaultPrim().GetPath()); st.SetDefaultPrim(r); r.GetVariantSet("layout").SetVariantSelection(name)
        for p in lamps + [f"{r.GetPath()}/lamp/near_shape"]:                     # near_shape: something black right in front of the phone camera of photo b
            if st.GetPrimAtPath(p):
                st.OverridePrim(p).SetActive(False)
        st.GetRootLayer().Save()
    return f, src, lamps


@configclass
class LabEnvCfg(RemovalEnvCfg):
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=16, env_spacing=6.0, replicate_physics=True)
    task: str = "fruit"
    crop: str = "lab"
    plant_dir: str = os.path.join(LAB, "plants")
    layout: str = "b"
    sprays: tuple = ()
    target_fruit: str | tuple = ""
    n_leaves: int = 6
    fruit_pull: tuple = ()
    fruit_bend_ratio: tuple = ()                   # share of the pull force that is left when the fruit is bent by 90 degrees (low, nominal, high)
    bump_force: float = 30.0                       # N on the palm or a finger = hit the rack, the foam or the box (ASSUMED; the grip has 10 N, a fruit comes off at 5 to 17 N)
    string: bool = False
    ev: float = 7.4                                # exposure of the cameras in the lab light: only the lit panel and shelf burn out, as in the photos
    lamp_range: tuple = (1.0, 1.0)                 # brightness of the lamps drawn at every reset, each lamp for itself, e.g. (0.6, 1.5) for training with images

    def finish(self):
        OPM.LAB.update(_LAB0); P = layout(self.layout, self.plant_dir); info = {n: json.load(open(os.path.join(self.plant_dir, n + ".json"))) for n in P}; has = lambda n, *c: any(o["cls"] in c for o in info[n]); bad = [n for n in self.sprays if n not in P]; assert not bad, f"not in layout {self.layout}: {bad}, there are {sorted(P)}"
        S = [n for n in (self.sprays or sorted(P)) if has(n, "peduncle")]; import numpy as np
        ripe = np.array([np.array(o["base"]) + P[n][:3] for n in S for o in info[n] if o["cls"] == "ripe_fruit"]).reshape(-1, 3); far = lambda n: min((float(np.linalg.norm(np.array(o["path"][-1]) + P[n][:3] - ripe, axis=1).min()) for o in info[n] if o["cls"] == "leaf"), default=9.0) if len(ripe) else 9.0
        L = sorted((n for n in P if n not in S and has(n, "leaf") and not has(n, "peduncle")), key=far)[:self.n_leaves]; self.plants = tuple(S + L); self.poses = [P[n] for n in self.plants]; self.pictures = {n: p for n, p in P.items() if n not in self.plants}
        if self.robot is None:
            self.robot = floating_gripper.cfg(kind="std", pos=(0.0, -.62, SHELF + .30)); self.robot_kind = "std"
        if self.two_hands and self.holder is None:
            self.holder = floating_gripper.cfg("{ENV_REGEX_NS}/Holder", pos=(-.34, -.62, SHELF + .30), kind="bunch")
        for k, v in (("f_pull", self.fruit_pull), ("bend_ratio", self.fruit_bend_ratio)):
            if v:
                for c in FRUIT:
                    OPM.LAB[c] = dataclasses.replace(OPM.LAB[c], **{k: OPM.R(*map(float, v), "MEASURED", "LabEnvCfg")})
        return super().finish()


class LabEnv(RemovalEnv):
    cfg: LabEnvCfg

    def __init__(self, cfg: LabEnvCfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw); want = (cfg.target_fruit,) if isinstance(cfg.target_fruit, str) else tuple(cfg.target_fruit)
        if any(want):
            P = self.plants; long = {w if "ripe_fruit" in w else w.replace("/", "/ripe_fruit_") for w in want if w}; ok = [[n is not None and self.fruit_name(e, u) in long for u, n in enumerate(row)] for e, row in enumerate(P.unit_names)]; import torch
            none = long - set(self.fruit_names()); assert not none, f"no ripe fruit {sorted(none)}, there are {self.fruit_names()}"; other = self.is_target_cls; self.is_target_cls = other & torch.tensor(ok, device=self.device); self.harmless = self.is_target_cls; self.healthy = self.healthy | (other & ~self.is_target_cls)

    def fruit_name(self, e, u):
        """"spray/fruit" of unit u in environment e, the form of cfg.target_fruit."""
        return f"{self.cfg.plants[int(self.plants.unit_plant[e, u])]}/{self.plants.unit_names[e][u]}"

    def fruit_names(self, e=0, cls=("ripe_fruit",)):
        return [self.fruit_name(e, u) for u in self.plants.find(cls[0], e)] if len(cls) == 1 else [x for c in cls for x in self.fruit_names(e, (c,))]

    # ---- hooks of RemovalEnv
    def _active(self, js):
        return [o["name"] for o in json.load(open(js)) if o["cls"] in ("peduncle", "leaf")]

    def _poses(self, n):
        return self.cfg.poses

    @staticmethod
    def _xs(n):
        return [0.0] * n

    def _meshes(self):
        """Mesh instances of one environment (upper estimate)."""
        from pxr import Usd, UsdGeom
        def n(f):
            st = Usd.Stage.Open(f); return sum(p.IsA(UsdGeom.Gprim) for p in st.Traverse(Usd.TraverseInstanceProxies()))          # st: the stage has to live as long as the loop

        return n(scene_usd(self.cfg.layout)[0]) + sum(n(a.usd) for a in self.variants[0]) + sum(n(visual_plant(js, crop=self.cfg.crop)) for js, *_ in self._side(())) + 35

    def _setup_scene(self):
        c = self.cfg
        if c.camera and c.visuals and "semantic_segmentation" in c.wrist_camera.data_types:                                        # see RemovalEnv._fit: illegal memory access above 65,536 numbered meshes
            n = self._meshes(); assert n * self.num_envs < 64000, f"{self.num_envs} environments x {n} meshes are too many for semantic images: at most {63999 // n} environments, or cfg.wrist_camera.data_types without semantic_segmentation"
        super()._setup_scene()

    def _side(self, xs):
        return [(os.path.join(self.cfg.plant_dir, n + ".json"), p[:3], p[3], 1) for n, p in self.cfg.pictures.items()]

    def _side_parts(self, xs, **kw):
        """Fruit bodies of the sprays that are pictures: a hand inside one counts as fruit_hit."""
        import numpy as np
        F = [np.zeros((0, 4, 3))]
        for js, t, yaw, _ in self._side(xs):
            a = math.radians(yaw); R = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]); F.append(np.array([o["blobs"][0] for o in plant_parts(js, crop=self.cfg.crop).values() if o["cls"] in self.cfg.fruit_cls and o["blobs"]]).reshape(-1, 4, 3) @ R + [t, *[[0, 0, 0]] * 3])
        return np.zeros((0, 7)), np.zeros((0, 4, 3)), np.concatenate(F)

    def _bed(self, st, env):
        """Colliders of the rack, the foam and the box from out/lab/colliders.json. The top of the foam lies 4 mm lower than it looks, so that the stalks do not start inside of it."""
        from pxr import Gf, UsdGeom, UsdPhysics
        import numpy as np
        UsdGeom.Xform.Define(st, env + "/bed"); out = []
        for i, b in enumerate(json.load(open(os.path.join(LAB, "colliders.json")))):
            if b.get("layout", self.cfg.layout) != self.cfg.layout or ("box" in b["name"] and "layout" not in b and self.cfg.layout != "a"):
                continue
            c, h = list(map(float, b["centre"])), list(map(float, b["half_size"]))
            if "foam" in b["name"]:
                c[2] -= .002; h[2] -= .002
            p = f"{env}/bed/c{i}_" + "".join(k if k.isalnum() else "_" for k in b["name"]); g = UsdGeom.Cube.Define(st, p); g.CreateSizeAttr(2.0); a = float(b.get("yaw", 0.0)); _xf(g, (c[0] - RACK_W / 2, c[1], c[2] + SHELF), np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])).AddScaleOp().Set(Gf.Vec3f(*h)); g.CreatePurposeAttr("guide"); UsdPhysics.CollisionAPI.Apply(g.GetPrim()); _api(g.GetPrim(), "PhysxCollisionAPI", contactOffset=.002, restOffset=0.0); out.append(p)
        return out

    def _dress(self, st, env, xs):
        """Rack, foam, room and pictured plants, shared by all environments."""
        from pxr import Gf, UsdGeom

        def ref(path, usd, t, yaw=0.0, prim=None, inst=True):
            x = UsdGeom.Xform.Define(st, path); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t))); x.AddRotateZOp().Set(float(yaw)); r = x.GetPrim().GetReferences(); r.AddReference(usd, prim) if prim else r.AddReference(usd); x.GetPrim().SetInstanceable(inst)

        f = scene_usd(self.cfg.layout)[0]; at = (-RACK_W / 2, 0, SHELF); UsdGeom.Xform.Define(st, env + "/view"); ref(env + "/view/rack", f, at)
        for i, (js, t, yaw, _) in enumerate(self._side(xs)):
            ref(f"{env}/view/p{i}", visual_plant(js, crop=self.cfg.crop), t, yaw)

    def _lamps(self, st, env):
        """The lamps of the room, one set per environment, with the values of the chosen layout (a reference to a single lamp would bring those of the default layout)."""
        from pxr import Gf, UsdGeom
        lamps = scene_usd(self.cfg.layout)[2]; src, full = _rack(self.cfg.layout); X = UsdGeom.Xform.Define(st, env + "/lamps"); X.AddTranslateOp().Set(Gf.Vec3d(-RACK_W / 2, 0, SHELF)); self.lamps = []
        for p in lamps:
            if not full.GetPrimAtPath(p).GetAttribute("inputs:intensity").Get():
                continue
            n = p.rsplit("/", 1)[1]; q = st.DefinePrim(f"{env}/lamps/{n}", full.GetPrimAtPath(p).GetTypeName()); q.GetReferences().AddReference(src, p); x = UsdGeom.Xformable(q); x.ClearXformOpOrder(); x.AddTransformOp(opSuffix="lab").Set(UsdGeom.XformCache().ComputeRelativeTransform(full.GetPrimAtPath(p), full.GetDefaultPrim())[0]); self.lamps.append((n, full.GetPrimAtPath(p).GetAttribute("inputs:intensity").Get()))
            for a in full.GetPrimAtPath(p).GetAttributes():
                if a.GetName().startswith("inputs:") and a.HasAuthoredValue():
                    q.CreateAttribute(a.GetName(), a.GetTypeName()).Set(a.Get())

    def _lights(self, st):
        """No sky and no sun here: the lamps of the room are part of every environment."""

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids); lo, hi = self.cfg.lamp_range
        if (lo, hi) != (1.0, 1.0) and getattr(self, "lamps", None):
            import torch
            st = self.scene.stage; ids = torch.as_tensor(env_ids).tolist(); f = (torch.rand(len(ids), len(self.lamps)) * (math.log(hi) - math.log(lo)) + math.log(lo)).exp().tolist()
            for e, row in zip(ids, f):
                for (n, v), k in zip(self.lamps, row):
                    st.GetPrimAtPath(f"{self.scene.env_prim_paths[e]}/lamps/{n}").GetAttribute("inputs:intensity").Set(v * k)
