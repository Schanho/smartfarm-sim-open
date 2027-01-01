"""Two-finger grippers on a six-axis gantry (3 prismatic, 3 revolute). They need no IK: joint targets are the tool pose.

Default `robot` (and, with cfg.two_hands, `holder`) of removal_env.py and the scripted tool of the tests. Tool frame `tool`: X = approach,
the fingers close along Y, origin in the middle between the finger pads. A D405-like camera mount sits above the palm (`cam_mount`).
Joints: tx ty tz (m, world axes at the base), rz ry rx (rad, yaw, pitch, roll), finger_l finger_r (m, 0 = closed).

  kind "std"    robust fingers, 13 mm thick each, 64 mm opening                              old leaves in front of the gutter, runners, fruit
  kind "slim"   5 mm thick fingers that slip between the petioles, 64 mm opening             old leaves inside the plant
  kind "bunch"  80 mm opening; the closed fingers form a 28 x 62 mm pocket with a lip at the end: 3 to 6 petioles are caged, not clamped
"""
from __future__ import annotations

import os

import numpy as np

from .organ_physics import CACHE, _api, _xf

JOINTS = ("tx", "ty", "tz", "rz", "ry", "rx")
KINDS = {"std": dict(opening=.064, tool=.103), "slim": dict(opening=.064, tool=.103), "bunch": dict(opening=.080, tool=.072)}
OPEN = KINDS["std"]["opening"] / 2                 # m, travel of one finger
TOOL = KINDS["std"]["tool"]                        # m, tool point (middle of the pads) in front of the palm
CAM_POS, CAM_PITCH = (.012, 0.0, .052), 22.0       # wrist camera in the palm frame
WRIST = [("palm", (-.052, 0, 0), .026, .036), ("palm", (-.16, 0, 0), .031, .19)]          # flange and wrist behind the palm: body, centre, radius, length along X. Only pictures, without collider


def boxes(kind="std", opening=None):
    """(body, name, centre, half size, look, collides, pad) of all box shaped parts."""
    o = opening or KINDS[kind]["opening"]; w = max(.046, o / 2 + .014); B = [("palm", "body", (-.012, 0, 0), (.022, min(.042, w), .022), "dark" if kind == "bunch" else "alu", True, False), ("palm", "rail", (.014, 0, 0), (.006, w, .012), "black", True, False), ("palm", "cam", (-.002, 0, .052), (.0115, .021, .021), "alu", False, False), ("palm", "bracket", (-.010, 0, .028), (.006, .015, .008), "black", False, False)]
    F = dict(std=[("arm", (.052, .0125, 0), (.034, .004, .008), "alu", True, False), ("tip", (.099, .0085, 0), (.018, .0040, .0075), "black", True, False), ("pad", (.101, .0025, 0), (.0155, .0025, .0070), "rubber", True, True), ("slider", (.020, .010, 0), (.007, .008, .009), "black", False, False)],
             slim=[("arm", (.046, .0085, 0), (.029, .0030, .0070), "alu", True, False), ("tip", (.096, .0040, 0), (.021, .0016, .0050), "alu", True, False), ("web", (.074, .0065, 0), (.004, .0040, .0060), "alu", True, False), ("pad", (.101, .0012, 0), (.0155, .0012, .0050), "rubber", True, True), ("slider", (.020, .010, 0), (.007, .008, .009), "black", False, False)],
             bunch=[("arm", (.062, .0165, 0), (.044, .0025, .0080), "alu", True, False), ("lip", (.1085, .0095, 0), (.0025, .0095, .0080), "alu", True, False), ("pad", (.071, .0130, 0), (.035, .0010, .0075), "rubber", True, True), ("slider", (.020, .012, 0), (.007, .009, .009), "black", False, False)])[kind]
    return B + [(f"finger_{n}", m, (c[0], s * c[1], c[2]), h, *r) for n, s in (("l", 1), ("r", -1)) for m, c, h, *r in F]


def rounded_box(h, r, n=3):
    """Box with rounded edges as a mesh: points, normals, faces."""
    h = np.asarray(h, float); r = min(r, .95 * h.min()); a = np.linspace(-1, 0, n + 1); g = np.r_[a, -a[::-1]]; P, N, F = [], [], []; k = len(g)       # g: position on the rounding (-1 .. 0) or (0 .. 1), flat part in between
    for ax in range(3):
        for s in (-1, 1):
            i, j = (ax + 1) % 3, (ax + 2) % 3; A, B = np.meshgrid(g, g, indexing="ij"); d = np.zeros((k * k, 3)); d[:, ax] = s; d[:, i], d[:, j] = np.tan(A.ravel() * np.pi / 4), np.tan(B.ravel() * np.pi / 4); d /= np.linalg.norm(d, axis=1, keepdims=True); c = np.zeros_like(d); c[:, ax] = s * (h[ax] - r); si = np.r_[-np.ones(n + 1), np.ones(n + 1)]; S1, S2 = np.meshgrid(si, si, indexing="ij"); c[:, i], c[:, j] = S1.ravel() * (h[i] - r), S2.ravel() * (h[j] - r); o = len(P) * k * k; P.append(c + r * d); N.append(d); a0 = (np.arange(k - 1)[:, None] * k + np.arange(k - 1)[None]).ravel(); q = np.stack([a0, a0 + k, a0 + k + 1, a0 + 1], 1); F.append((q if s > 0 else q[:, ::-1]) + o)
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)


def build(kind="std", opening=None, path=None):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    o = opening or KINDS[kind]["opening"]; half = o / 2; path = path or os.path.join(CACHE, "floating_gripper.usda" if (kind, o) == ("std", .064) else f"floating_gripper_{kind}_{1e3*o:.0f}.usda")
    os.makedirs(os.path.dirname(path), exist_ok=True); st = Usd.Stage.Open(path) if os.path.exists(path) else Usd.Stage.CreateNew(path); st.GetRootLayer().Clear(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); r = UsdGeom.Xform.Define(st, "/gripper"); st.SetDefaultPrim(r.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(r.GetPrim()); _api(r.GetPrim(), "PhysxArticulationAPI", enabledSelfCollisions=False, solverPositionIterationCount=12, solverVelocityIterationCount=1, sleepThreshold=0.0, stabilizationThreshold=0.0)

    def look(name, col, rough, metal=0.0):
        m = UsdShade.Material.Define(st, f"/gripper/Looks/{name}"); s = UsdShade.Shader.Define(st, f"/gripper/Looks/{name}/S"); s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col)); s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough); s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal); m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token)); return m

    L = dict(alu=look("alu", (.42, .43, .44), .42, 1.0), black=look("black", (.02, .02, .022), .45), rubber=look("rubber", (.035, .035, .035), .85), dark=look("dark", (.050, .054, .062), .38), white=look("white", (.62, .63, .63), .33), lens=look("lens", (.006, .006, .010), .06), steel=look("steel", (.30, .30, .31), .30, 1.0)); pm = UsdShade.Material.Define(st, "/gripper/PadMat"); a = UsdPhysics.MaterialAPI.Apply(pm.GetPrim()); a.CreateStaticFrictionAttr(1.1); a.CreateDynamicFrictionAttr(.9); a.CreateRestitutionAttr(0.0)

    def link(n, p, mass, I):
        x = UsdGeom.Xform.Define(st, f"/gripper/{n}"); _xf(x, p); q = x.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(q); m = UsdPhysics.MassAPI.Apply(q); m.CreateMassAttr(mass); m.CreateDiagonalInertiaAttr(Gf.Vec3f(I)); m.CreateCenterOfMassAttr(Gf.Vec3f(0)); m.CreatePrincipalAxesAttr(Gf.Quatf(1)); _api(q, "PhysxRigidBodyAPI", disableGravity=True, sleepThreshold=0.0, maxDepenetrationVelocity=2.0)

    def box(n, c, h, mat, collide=True, pad=False):
        """Rounded box to look at, sharp box to touch."""
        P, N, F = rounded_box(h, .0012 if min(h) < .006 else .0022); g = UsdGeom.Mesh.Define(st, f"/gripper/{n}"); _xf(g, c); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype(np.float32))); g.SetNormalsInterpolation("vertex"); g.CreateFaceVertexCountsAttr([4] * len(F)); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.astype(np.int32).ravel())); g.CreateSubdivisionSchemeAttr("none"); g.CreateExtentAttr([tuple(-float(v) for v in h), tuple(float(v) for v in h)]); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(L[mat])
        if collide:
            q = UsdGeom.Cube.Define(st, f"/gripper/{n}_col"); q.CreateSizeAttr(2.0); _xf(q, c).AddScaleOp().Set(Gf.Vec3f(*h)); q.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)]); q.CreatePurposeAttr("guide"); UsdPhysics.CollisionAPI.Apply(q.GetPrim()); _api(q.GetPrim(), "PhysxCollisionAPI", contactOffset=.002, restOffset=0.0)
            if pad:
                UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(pm, materialPurpose="physics")

    def cyl(n, c, rad, h, ax, mat):
        g = UsdGeom.Cylinder.Define(st, f"/gripper/{n}"); g.CreateRadiusAttr(rad); g.CreateHeightAttr(h); g.CreateAxisAttr(ax); _xf(g, c); g.GetPrim().CreateAttribute("refinementEnableOverride", Sdf.ValueTypeNames.Bool).Set(True); g.GetPrim().CreateAttribute("refinementLevel", Sdf.ValueTypeNames.Int).Set(3); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(L[mat])

    link("base", (0, 0, 0), 1.0, 1e-2)
    for n in JOINTS[:-1]:
        link("l_" + n, (0, 0, 0), .1, 2e-4)
    link("palm", (0, 0, 0), .35, 6e-4); cyl("palm/flange", *WRIST[0][1:], "X", "black"); cyl("palm/wrist", *WRIST[1][1:], "X", "white"); cyl("palm/ring", (-.074, 0, 0), .0318, .004, "X", "black"); pw = min(.042, max(.046, half + .014))
    cyl("palm/lens_l", (.0094, .0095, .055), .0052, .0008, "X", "lens"); cyl("palm/lens_r", (.0094, -.0095, .055), .0052, .0008, "X", "lens"); cyl("palm/lens_m", (.0094, 0, .043), .0022, .0008, "X", "lens")
    for i, (x, y) in enumerate([(-.028, pw - .008), (.004, pw - .008), (-.028, -pw + .008), (.004, -pw + .008)]):          # screws on top and bottom
        cyl(f"palm/screw_{i}", (x, y, 0), .0028, .0456, "Z", "steel")
    m = UsdGeom.Xform.Define(st, "/gripper/palm/cam_mount"); _xf(m, CAM_POS); t = UsdGeom.Xform.Define(st, "/gripper/palm/tool"); _xf(t, (KINDS[kind]["tool"], 0, 0))
    for n in ("finger_l", "finger_r"):
        link(n, (0, 0, 0), .06, 3e-5)
    for b, n, c, h, mat, col, pad in boxes(kind, o):
        box(f"{b}/{n}", c, h, mat, col, pad)

    def joint(n, a, b, kind, ax, k, d, lo=None, hi=None, fmax=None):
        j = (UsdPhysics.PrismaticJoint if kind == "linear" else UsdPhysics.RevoluteJoint).Define(st, f"/gripper/joints/{n}"); j.CreateBody0Rel().SetTargets([f"/gripper/{a}"]); j.CreateBody1Rel().SetTargets([f"/gripper/{b}"]); j.CreateAxisAttr(ax); u = 1.0 if kind == "linear" else np.pi / 180
        if lo is not None:
            j.CreateLowerLimitAttr(lo); j.CreateUpperLimitAttr(hi)
        q = UsdPhysics.DriveAPI.Apply(j.GetPrim(), kind); q.CreateTypeAttr("force"); q.CreateStiffnessAttr(k * u); q.CreateDampingAttr(d * u); q.CreateTargetPositionAttr(0.0)
        if fmax:
            q.CreateMaxForceAttr(fmax)
        for t in ("LocalPos0", "LocalPos1"):
            getattr(j, f"Create{t}Attr")(Gf.Vec3f(0))
        for t in ("LocalRot0", "LocalRot1"):
            getattr(j, f"Create{t}Attr")(Gf.Quatf(1))

    j = UsdPhysics.FixedJoint.Define(st, "/gripper/joints/root"); j.CreateBody1Rel().SetTargets(["/gripper/base"]); prev = "base"
    for n, kd, ax in zip(JOINTS, ["linear"] * 3 + ["angular"] * 3, "XYZZYX"):
        cur = "palm" if n == "rx" else "l_" + n; joint(n, prev, cur, kd, ax, *((1.5e4, 700.0) if kd == "linear" else (300.0, 12.0))); prev = cur
    for n, s in (("finger_l", 1), ("finger_r", -1)):
        joint(n, "palm", n, "linear", "Y", 3000.0, 60.0, -half if s < 0 else 0.0, 0.0 if s < 0 else half, 6.0)
    st.GetRootLayer().Save(); return path


def cfg(prim_path="{ENV_REGEX_NS}/Robot", pos=(0.0, -0.62, 1.05), rot=(0.70710678, 0.0, 0.0, 0.70710678), grip_force=10.0, contact_sensors=False, kind="std", opening=None):
    """ArticulationCfg. The default base looks along +Y, from the aisle at the bed. opening: largest distance between the fingers in m (default 0.064, bunch 0.080)."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    half = (opening or KINDS[kind]["opening"]) / 2
    return ArticulationCfg(prim_path=prim_path, spawn=sim_utils.UsdFileCfg(usd_path=build(kind, opening), activate_contact_sensors=contact_sensors), init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=rot, joint_pos={"t[xyz]": 0.0, "r[xyz]": 0.0, "finger_l": half, "finger_r": -half}),
                           actuators={"lin": ImplicitActuatorCfg(joint_names_expr=["t[xyz]"], stiffness=1.5e4, damping=700.0, effort_limit_sim=400.0, velocity_limit_sim=5.0, armature=1.0), "rot": ImplicitActuatorCfg(joint_names_expr=["r[xyz]"], stiffness=300.0, damping=12.0, effort_limit_sim=60.0, velocity_limit_sim=20.0, armature=.02),
                                      "grip": ImplicitActuatorCfg(joint_names_expr=["finger_[lr]"], stiffness=3000.0, damping=60.0, effort_limit_sim=grip_force, velocity_limit_sim=.5, armature=.1)})


if __name__ == "__main__":
    for k in KINDS:
        print(build(k))
