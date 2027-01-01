"""Removal tasks at one bed segment: take off an old leaf, a runner or a fruit without hurting the rest of the plant.

Isaac Lab DirectRLEnv, any robot. World per environment: bed along X (centre y = 0, substrate surface z = 0.98 m), front row at y = -0.10,
aisle and robot on the -Y side. 1 or 2 plants are active (articulated organs, organ_view.py), the neighbours are instanced visuals.

  cfg = RemovalEnvCfg(); cfg.task = "old_leaf" | "hidden_old_leaf" | "runner" | "fruit"; cfg.scene.num_envs = 64; cfg.camera = True; env = RemovalEnv(cfg)
  other robot: cfg.robot = MY_ARTICULATION_CFG; cfg.robot_joints = [...]; cfg.tool_body = "..."; cfg.tool_offset = (x, y, z); cfg.action_space = n;
               cfg.action_scale = one step per joint; cfg.finger_joints = its finger joints (m, 0 = closed), () = without fingers: then only the distance to the tool point counts as "in the hand"
  second hand: cfg.two_hands = True (default holder = wide gripper on its own gantry; cfg.holder, holder_joints, holder_tool_body as for the robot)

Task "hidden_old_leaf": the target is an old leaf in the middle of the plant, under fresh leaves (JSON "place" = middle, between,
under, high or inner, and at most cfg.hidden_limit of the blade visible from the aisle). The fresh
leaves that cover it are articulated, get pushed aside by the tool, spring back, and count as damaged when they are overloaded. For "between" give two
plants: cfg.plants = ("plant_01_lod1", "plant_02_lod1").

Action (cfg.action_mode): "delta" joint targets += scale * a (policy, a in [-1, 1]), kept inside cfg.action_box around the start pose (the gantry itself has no stops); "absolute" joint
targets = a (scripts). Order: robot joints, then the joints of the holder (two_hands).
Observation (state): robot joints, tool pose, target organ (anchor, attachment end, grasp point and direction, tip, stalk points), attachment
force and moment, load ratio, detached flag, load of the worst other organ, force on the crown. Camera images: env.camera_obs().
Hidden task, appended in this order (all state, meant for a teacher or a critic; a real robot has none of it except the holder joints):
  3      share of the target blade that the wrist camera sees (0..1), revealed flag, grasped flag
  8 x 8  the obs_covers = 8 fresh leaves next to the target, in fixed order: point on the petiole 3.5 cm from the crown (3), end of the petiole (3), load ratio
         at the crown, contact force / 10 N
  24     only with two_hands: holder joint positions (8), velocities x 0.1 (8), holder tool pose (7), share of the cover petioles inside the holder
With two_hands in the other tasks: holder joint positions (8), velocities x 0.1 (8), holder tool pose (7).
Fruit task, appended: held flag, largest diameter of the fruit x 10. All tasks, at the very end: joint targets minus joint positions (the grip force shows here), of both hands.
cfg.policy_obs = "real": the policy gets only what can be measured at a real robot (see _measured()), the state above goes to the critic (group "critic").
End of an episode: success = target off, moved clear, nothing else hurt; a fruit also has to be in the hand (held for hold_steps control steps), knocking it down is no harvest.
Failure = wrong organ off | healthy organ loaded over `damage_util` | crown pushed harder than `crown_force` | fruit dropped. Read the reasons in env.terms and env.extras["log"]:
  success, detached, wrong_organ (anything off that is not an old leaf), healthy_damaged, crown_pushed, invalid,
  fruit_hit (a finger, the palm, the camera or the wrist of a hand is more than fruit_depth inside a fruit that is only a picture; env.fruit_peak = deepest so far per fruit (E, F),
  names in env.touch.names). Reported and paid as an accident, ends the episode only with fruit_ends_episode = True.
  fruit task also: held (fruit between the fingers, fingers pressing on it), dropped (off, but not in the hand for hold_steps steps; ends the episode with drop_ends_episode), other_ripe (ripe fruits
  that are not the target came off as well: paid once (rew_ripe), no end of the episode, unless they count as healthy, see LabEnvCfg.target_fruit)
  bumped (only with bump_force > 0): a link of the hand presses on the bed, the rack or anything else harder than bump_force. Paid once, ends the episode only with bump_ends_episode
  hidden task also: revealed (visible share >= reveal_share), grasped (target petiole between the fingers and the fingers closed on it);
  healthy_damaged = load at the crown > damage_util | petiole bent to more than kink_strain | pressed harder than squeeze_force; nothing of this counts in the first organs.settle = .5 s after a reset
Reward (weights rew_* in the cfg, parts in env.rew_parts and env.extras["log"]): waiting never pays, only progress does.
  progress    phi(now) - phi(last step), zero in the first step after a reset. phi = reach + load on the target + (hidden task) visible share + (hidden task, fruit) grasped. When the target
              is off: the largest value of all these + rew_detach + rew_clear * distance / clear_distance; a fruit that is off and not in the hand: 0. The sum over an episode is phi(end) - phi(start), however long it takes, and what is
              lost by going back is what was gained before. With a discount g it is worth the same as (1 - g) phi per step for ever, also after the end, so finishing keeps it
  success     once
  accidents   once per episode: one of wrong_organ, healthy_damaged, crown_pushed, invalid (state not finite: it ends the episode, so it must not be a free way out); and fruit_hit. More than all costs of a whole episode together, so ending early by an accident never pays
  costs       time, actions (only action_mode "delta"), load on healthy organs above overload_from (holding fresh leaves aside loads them to .25 to .62, that is free)
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from . import floating_gripper
from .organ_params import TISSUE, TISSUES
from .organ_physics import CACHE, HIDDEN_VISIBLE, build_plant, first_plant, is_hidden, is_target, pick_active, pick_hidden, plant_parts, trusses, visual_plant, visual_shells
from .fruit_touch import FruitTouch
from .organ_view import OrganSimCfg, PlantOrgans, quat_mul, quat_rot, spawn_plants
from .visibility import BladeVisibility

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BED_H, ROW, PITCH = 0.98, 0.10, 0.175              # as in sfgen/greenhouse.py and sfgen/strawberry_scene.py
# work space of the floating grippers for policies: forward, sideways (+ = left), up (m), yaw, pitch (+ = down), roll (rad) from the start pose; fingers: their own stops
GANTRY_BOX = ((-.10, .65), (-.40, .40), (-.25, .20), (-.7, .7), (-.7, .7), (-1.6, 1.6), (-1., 1.), (-1., 1.))
HIDDEN_BOX = ((-.10, .70), (-.40, .40), (-.25, .25), (-2.2, 2.2), (-.6, 1.5), (-1.6, 1.6), (-1., 1.), (-1., 1.))       # hidden_old_leaf: 76 of 77 grasps of the stored motions lie inside
HOLDER_BOX = ((-.10, .70), (-.70, .40), (-.25, .25), (-1.5, 1.5), (-.6, 1.5), (-1.6, 1.6), (-1., 1.), (-1., 1.))       # second hand: 51 of 52 stored motions
TASK_CLS = {"old_leaf": ("old_leaf",), "hidden_old_leaf": ("old_leaf",), "runner": ("runner",), "fruit": ("ripe_fruit",)}
BED_L = 1.6


def d405(prim_path: str, width=320, height=180, data_types=("rgb", "distance_to_image_plane", "semantic_segmentation"), pitch_deg=22.0, period=0.0) -> TiledCameraCfg:
    """D405-like wrist camera: 87 deg horizontal field of view, looks along the tool X axis, tilted down to the finger tips."""
    a = math.radians(pitch_deg) / 2
    return TiledCameraCfg(prim_path=prim_path, offset=TiledCameraCfg.OffsetCfg(pos=(0, 0, 0), rot=(math.cos(a), 0.0, math.sin(a), 0.0), convention="world"), data_types=list(data_types), width=width, height=height, update_period=period, colorize_semantic_segmentation=False, colorize_instance_id_segmentation=False, semantic_filter="class:*",
                         spawn=sim_utils.PinholeCameraCfg(focal_length=19.3, horizontal_aperture=2 * 19.3 * math.tan(math.radians(43.5)), focus_distance=0.3, f_stop=0.0, clipping_range=(0.01, 30.0)))


@configclass
class RemovalEnvCfg(DirectRLEnvCfg):
    # ---- Isaac Lab
    decimation = 4                                 # 30 Hz control
    terminate: bool = True                         # False: episodes never end (scripts, tests)
    episode_length_s = 12.0
    action_space = 8
    observation_space = 0                          # filled in by finish()
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=4, physx=PhysxCfg(solver_type=1, enable_stabilization=False, bounce_threshold_velocity=0.2, friction_correlation_distance=0.002, gpu_max_rigid_contact_count=2**21, gpu_max_rigid_patch_count=2**18, gpu_found_lost_pairs_capacity=2**20, gpu_found_lost_aggregate_pairs_capacity=2**22, gpu_total_aggregate_pairs_capacity=2**20, gpu_collision_stack_size=2**26, gpu_heap_capacity=2**25, gpu_temp_buffer_capacity=2**23))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=16, env_spacing=2.6, replicate_physics=True)
    seed = 0
    # ---- task
    task: str = "old_leaf"
    crop: str = "strawberry"
    plant_dir: str = os.path.join(ROOT, "out/strawberry/plants")
    plants: tuple = ()                             # active plants of one environment, left to right (1 to 3), e.g. ("plant_05_lod1",); () = the first one of the folder with a target for the task
    plant_variants: tuple = ()                     # e.g. (("plant_05_lod1",), ("plant_07_lod1",)): environments use them in turn, no physics replication (slow start)
    plant_yaw: tuple = (0.0, 0.0, 0.0)
    iterations: tuple = (12, 1)                    # solver iterations (position, velocity) of plants and default robot
    n_target: int = 3                              # articulated organs per plant
    n_healthy: int = 4
    n_runner: int = 1
    n_truss: int = 1
    organs: OrganSimCfg = OrganSimCfg()
    # ---- task hidden_old_leaf
    target_organ: str | tuple = ""                 # only this old leaf is the target, e.g. "old_leaf_51" ("" = all hidden ones, drawn at reset), "plant_05_lod1/old_leaf_51" when several plants have one; tuple: one per plant variant
    hidden_limit: float = HIDDEN_VISIBLE           # an old leaf counts as hidden while at most this share of its blade is visible from the aisle in the drawn plant (JSON "visible")
    n_cover: int = 10                              # fresh leaves simulated per plant: the covering ones first, then the nearest
    cover_links: int = 5                           # petiole links of a fresh leaf (3 to 5 give the same tip stiffness, see tests/test_hidden.py)
    hidden_extra: tuple = (0, 0, 0)                # runners, trusses and lip old leaves that are simulated per plant as well
    reveal_share: float = 0.5                      # visible share of the blade that counts as revealed
    kink_strain: float = 0.08                      # bending strain of the outer fibre at which a petiole kinks (ASSUMED; 3.2 mm petiole at 20 mm bend radius)
    squeeze_force: float = 10.0                    # N with which one finger, the palm or anything else presses on one fresh leaf = crushed (value of [18] for peduncles). The default grippers press with 2 to 5 N on one petiole, 10 N at most
    obs_covers: int = 8
    # ---- second hand
    two_hands: bool = False
    holder: ArticulationCfg | None = None          # default: floating gripper "bunch" (80 mm) on its own gantry, base left of the robot
    holder_joints: list = list(floating_gripper.JOINTS) + ["finger_l", "finger_r"]
    holder_tool_body: str = "palm"
    holder_tool_offset: tuple = (floating_gripper.KINDS["bunch"]["tool"], 0.0, 0.0)
    holder_action_scale: tuple = (0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.01, 0.01)
    clear_distance: float = 0.04                   # m, the detached target has to move this far from the plant
    damage_util: float = 0.85                      # healthy organ loaded to this share of its strength = damage (ASSUMED)
    crown_force: float = 8.0                       # N on the crown = damage (ASSUMED)
    fruit_cls: tuple = ("ripe_fruit", "turning_fruit", "unripe_fruit")       # organs that count for fruit_hit while they are pictures (own and neighbour plants); "flower" and "bud" are possible as well
    fruit_depth: float = 0.005                     # m: a hand that is deeper in a fruit has hit it. A hanging fruit gives way, a light touch is no damage (ASSUMED)
    fruit_ends_episode: bool = False               # True: fruit_hit ends the episode and excludes success, like the other accidents
    hold_steps: int = 5                            # fruit task: control steps in a row that a picked fruit has to be in the hand (success) or out of it (dropped)
    hold_distance: float = 0.025                   # m, middle of the fruit to the tool point
    drop_ends_episode: bool = True
    bump_force: float = 0.0                        # N, net contact force on one link of the robot that counts as hitting the bed or the rack; 0 = not looked at. Has to be above the grip force (10 N) and the pull on a fruit
    bump_ends_episode: bool = False
    sim_trusses: bool = False                      # hidden task: the trusses of the plants with a target are articulated (fruits hang, swing, tear off and count as healthy organs) instead of pictures. About 1.4 times slower (plant_08, 64 environments: bench.py --trusses). The stored plans were searched without it; what they do with it is in docs/hidden_leaf_results.md
    cut_force: float = 15.0                        # N, what the blade of the tool can do (design value of [18])
    # ---- reward: potential (sum of the first four = value of a grasped, visible, loaded leaf), then events, then costs per step
    rew_reach: float = 0.5                         # tool point at the grasp point: half of it 1 - tanh(8 * distance in m), half 1 - tanh(1.5 * distance), which still has a slope half a metre away
    rew_load: float = 0.5                          # load ratio of the target's attachment, up to 1 = comes off
    rew_visible: float = 0.5                       # hidden task: visible share of the blade, full while the petiole is grasped (the hand at the petiole cannot see the blade)
    rew_grasp: float = 0.5                         # hidden task: petiole between the closed fingers; fruit task: fruit held
    rew_detach: float = 1.0                        # target off
    rew_clear: float = 1.0                         # target off and moved by clear_distance, in proportion
    rew_success: float = 10.0                      # once
    rew_accident: float = 10.0                     # once: wrong organ off, healthy organ damaged, crown pushed, state not finite. Has to stay above the largest sum of the costs below, 360 * (.001 + .001 + .01) = 4.3
    rew_fruit: float = 5.0                         # once: first fruit_hit of the episode. Also above these costs, but half of rew_success: with discount .99 a job that is finished after it hit a fruit is still worth more than giving up
    rew_ripe: float = 5.0                          # once, fruit task: another ripe fruit came off as well (it falls down and is lost)
    rew_bump: float = 2.0                          # once: first hit on the bed or rack (bump_force)
    rew_overload: float = 0.01                     # per step at the damage limit, falling to 0 at overload_from
    overload_from: float = 0.65                    # load ratio of the worst healthy organ up to which holding is free (measured while leaves are held aside: .25 to .62)
    rew_time: float = 0.001                        # per step
    rew_action: float = 0.001                      # per step at full speed of all joints
    # ---- robot slot
    robot: ArticulationCfg | None = None           # default: floating gripper, "slim" for hidden_old_leaf, otherwise "std"
    robot_joints: list = list(floating_gripper.JOINTS) + ["finger_l", "finger_r"]
    tool_body: str = "palm"
    tool_offset: tuple = (floating_gripper.TOOL, 0.0, 0.0)
    finger_joints: tuple | None = None             # 0 = closed; used for "grasped" and "held" (empty: only the distance to the tool point counts); None = finger_l and finger_r if the robot has them
    hand_boxes: dict | None = None                 # {body: [(centre, half size), ...]} of the hand as seen by its camera, None = boxes of the built-in hand; an own robot has to give them, otherwise fruit_hit stays 0 and the hand does not block the view
    cam_pose: tuple = (floating_gripper.CAM_POS, floating_gripper.CAM_PITCH)      # wrist camera in the frame of tool_body, for the visible share
    blade: tuple = ()                              # cutting tool: the two ends of the edge in the tool frame, e.g. ((0, -.012, 0), (0, .012, 0)); it always cuts
    action_mode: str = "delta"
    action_scale: tuple = (0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.01, 0.01)
    action_box: tuple | None = None                # "delta": (low, high) per joint around the start pose, inside the joint limits; None = the boxes at the head of the file for the floating grippers, joint limits only for another robot
    holder_action_box: tuple | None = None
    policy_obs: str = "state"                      # "state": everything the simulator knows | "real": joints, tool pose, fruit position and diameter with errors, see _measured()
    obs_bias: float = 0.004                        # m, "real": error of the seen position, the same for a whole episode (camera calibration, middle of the fruit; ASSUMED) ...
    obs_noise: float = 0.001                       # m, ... and from step to step
    obs_width: float = 0.0015                      # m, "real": error of the seen fruit diameter, the same for a whole episode (ASSUMED). Without it the diameter is a name tag: every fruit of the rack has its own
    # ---- looks and sensors
    camera: bool = False
    wrist_camera: TiledCameraCfg = d405("/World/envs/env_.*/Robot/palm/cam_mount/camera")
    scene_camera: tuple = ()                       # (eye xyz, target xyz, hfov, width, height) in the environment frame: extra camera for pictures
    string: bool = True                            # twine that holds the leaves back above the lip (only a picture, the hands pass through it)
    visuals: bool = True                           # bed, floor and neighbour plants (not needed for state-based training)
    neighbours: tuple | None = (3, 3)              # plants left and right of the active ones, in both rows (pictures, but their leaves count for the visible share); None: no other plants at all
    neighbour_lod: int = 2
    sky: str = "abandoned_greenhouse"              # folder of assets_src/hdri: light and background
    sky_lux: float = 24000.0                       # lx from the sky (horizontal) and from the sun behind diffusing film (ASSUMED, bright day)
    sun_lux: float = 14000.0
    sun: tuple = (48.0, -125.0, 7.0)               # elevation, azimuth, angular size (deg); 7 deg = soft shadows of a diffusing film
    ev: float = 12.3                               # exposure of the cameras (EV100)

    def finish(self):
        self.hidden = self.task == "hidden_old_leaf"; n = len(self.robot_joints); self.robot_kind = getattr(self, "robot_kind", "") if self.robot is not None else "slim" if self.hidden else "std"      # may be called twice
        if self.robot is None:
            self.robot = floating_gripper.cfg(kind=self.robot_kind)
        if self.two_hands and self.holder is None:
            self.holder = floating_gripper.cfg("{ENV_REGEX_NS}/Holder", pos=(-.34, -.62, 1.17), kind="bunch")
        if self.two_hands and self.action_space == n:
            self.action_space = n + len(self.holder_joints)
        h = len(self.holder_joints) if self.two_hands else 0; assert self.hold_steps >= 1, "hold_steps counts control steps, 1 = no waiting"; self.observation_space = 3 * n + 53 + h + (2 if self.task == "fruit" else 0) + (2 * h + 7 if h and not self.hidden else 0) + (3 + 8 * self.obs_covers + (2 * len(self.holder_joints) + 8 if self.two_hands else 0) if self.hidden else 0); self.sim.render_interval = self.decimation; self.scene.replicate_physics = len(self.plant_variants) < 2
        self.critic_space = self.observation_space; box = (HIDDEN_BOX if self.hidden else GANTRY_BOX) if self.robot_kind else None; self.action_box = self.action_box if self.action_box is not None else box; self.holder_action_box = self.holder_action_box if self.holder_action_box is not None else HOLDER_BOX if self.two_hands and tuple(self.holder_joints[:6]) == floating_gripper.JOINTS else None
        if self.policy_obs == "real":
            self.observation_space = 3 * n + 14 + (3 * h + 7 if h else 0)
        if self.camera or self.scene_camera:
            self.sim.render = sim_utils.RenderCfg(rendering_mode="quality", carb_settings={"/rtx/rendermode": "RealTimePathTracing", "/rtx/sceneDb/ambientLightIntensity": 0.0, "/rtx/post/tonemap/op": 1, "/rtx/post/tonemap/exposureTime": .02, "/rtx/post/tonemap/filmIso": 100.0, "/rtx/post/tonemap/fNumber": math.sqrt(.02 * 2 ** (self.ev + .4)), "/rtx/pathtracing/fractionalCutoutOpacity": True, "/rtx/raytracing/subsurface/enabled": True, "/rtx/rtpt/maxBounces": 4, "/rtx/rtpt/maxSpecularAndTransmissionBounces": 6})     # settings of docs/render_recipe.md
        return self


def bed_visual(string=True):
    """Bed segment and floor sheet as USD, made once with the project generators (plain venv python). string=False: without the twine along the lip."""
    f = os.path.join(CACHE, "bed_v2.usdc"); g = os.path.join(CACHE, "floor_v2.usdc")
    if not (os.path.exists(f) and os.path.exists(g)):
        code = f"import numpy as np; from sfgen import greenhouse as G, hardkit as H; G.bench({f!r}, L={BED_L}); P = G.Part({g!r}); P.add(H.sheet([-1.35, -1.35, 0], [2.7, 0, 0], [0, 2.7, 0], mat='cloth1'), 'floor'); P.save()"
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD")}; subprocess.run([os.path.join(ROOT, ".venv/bin/python"), "-c", code], cwd=ROOT, env=env, check=True)
    if not string:
        from pxr import Usd
        h = os.path.join(CACHE, "bed_v2_nostring.usdc")
        if not os.path.exists(h):
            st = Usd.Stage.Open(f); st.RemovePrim(st.GetDefaultPrim().GetPath().AppendChild("string_twine")); st.GetRootLayer().Export(h)
        f = h
    return f, g


def string_line(step=.08):
    """The twine of bed_visual() as straight pieces (n, 7): two ends in the environment frame and the radius."""
    import numpy as np
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(bed_visual()[0]); v = np.array(UsdGeom.Mesh(st.GetDefaultPrim().GetChild("string_twine")).GetPointsAttr().Get(), float) - [BED_L / 2, 0, 0]; out = []
    for s in (-1, 1):
        q = v[s * v[:, 1] > 0]; c = np.array([.5 * (p.min(0) + p.max(0)) for x in np.arange(-.6, .61, step) for p in [q[np.abs(q[:, 0] - x) < .004]] if len(p)]); out.append(np.concatenate([c[:-1], c[1:], np.full((len(c) - 1, 1), .0015)], 1))
    return np.concatenate(out)


class RemovalEnv(DirectRLEnv):
    cfg: RemovalEnvCfg

    def __init__(self, cfg: RemovalEnvCfg, render_mode=None, **kw):
        self.cfg = cfg; cfg.finish(); self.variants = []; cfg.plants = tuple(cfg.plants) or (first_plant(cfg.plant_dir, dict(old_leaf="lip", hidden_old_leaf="hidden", runner="runner", fruit="ripe_fruit")[cfg.task]),); organ = lambda v: cfg.target_organ if isinstance(cfg.target_organ, str) else cfg.target_organ[v]; self._organ = organ
        for v, names in enumerate(cfg.plant_variants or (cfg.plants,)):
            js = [os.path.join(cfg.plant_dir, n + ".json") for n in names]
            if cfg.hidden:
                act = pick_hidden(js, [(x, 0.0, cfg.plant_yaw[i % len(cfg.plant_yaw)]) for i, x in enumerate(self._xs(len(js)))], cfg.n_target, cfg.n_cover, *cfg.hidden_extra, target=organ(v), limit=cfg.hidden_limit)
                if cfg.sim_trusses:
                    act = [a + [t for t in trusses(j) if t not in a] if any(n.startswith("old_leaf") for n in a) else a for j, a in zip(js, act)]
            else:
                act = [self._active(j) for j in js]
            self.variants.append([build_plant(j, active=a, crop=cfg.crop, tissue=TISSUES.get(cfg.crop, TISSUE), iterations=tuple(cfg.iterations), links=dict(leaf=cfg.cover_links) if cfg.hidden else None) for j, a in zip(js, act)])
        super().__init__(cfg, render_mode, **kw); E, dev = self.num_envs, self.device
        self.plants = PlantOrgans(self.variants, E, dev, self.physics_dt, cfg.organs, asset_of=[e % len(self.variants) for e in range(E)]); self.jid = self.robot.find_joints(cfg.robot_joints, preserve_order=True)[0]; self.tool_id = self.robot.find_bodies(cfg.tool_body)[0][0]
        self.hid = self.holder.find_joints(cfg.holder_joints, preserve_order=True)[0] if cfg.two_hands else []; self.htool_id = self.holder.find_bodies(cfg.holder_tool_body)[0][0] if cfg.two_hands else 0
        self.scale = torch.tensor(tuple(cfg.action_scale) + (tuple(cfg.holder_action_scale) if cfg.two_hands else ()), device=dev); self.q_target = self._default_q(); self.is_ripe = self.plants.class_mask("ripe_fruit"); self.harmless = self.is_target_cls = self.plants.class_mask(*TASK_CLS[cfg.task]); self.healthy = self.plants.class_mask("leaf", "peduncle", "unripe_fruit", "turning_fruit", *(["ripe_fruit"] if cfg.hidden else [])); assert self.is_target_cls.any(1).all(), f"an environment has no {cfg.task}"
        self.target = torch.zeros(E, dtype=torch.long, device=dev); self.row = torch.arange(E, device=dev); self.crown_view = self.plants.sim_view.create_rigid_contact_view("/World/envs/env_*/plant_*/rest"); self.crown_env = torch.tensor([int(p.split("env_")[1].split("/")[0]) for p in self.crown_view.sensor_paths], device=dev); self.crown_max = torch.zeros(E, device=dev); self.crown_peak = torch.zeros(E, device=dev); self.terms = {}; self._stale = False; self.edge = None; self.edge_ok = torch.zeros(E, dtype=torch.bool, device=dev); self.scripted = None
        self.phi, self.away = torch.zeros(E, device=dev), torch.zeros(E, device=dev); self.phi_ok = torch.zeros(E, dtype=torch.bool, device=dev); self.paid = {k: torch.zeros(E, dtype=torch.bool, device=dev) for k in ("success", "accident", "fruit", "bump", "ripe")}; self.rew_parts = {}; self.actions = torch.zeros(E, cfg.action_space, device=dev)
        bx = lambda kind: {b: [(x[2], x[3]) for x in floating_gripper.boxes(kind) if x[0] == b] for b in ("palm", "finger_l", "finger_r")}; own = "finger_l" in self.holder.body_names if cfg.two_hands else False; self.hands = [(self.robot, cfg.hand_boxes if cfg.hand_boxes is not None else bx(cfg.robot_kind) if cfg.robot_kind else {}, floating_gripper.WRIST if cfg.robot_kind and cfg.hand_boxes is None else [])] + ([(self.holder, bx("bunch") if own else {}, floating_gripper.WRIST if own else [])] if cfg.two_hands else [])
        if cfg.hand_boxes is None and not cfg.robot_kind:
            print("[removal_env] cfg.hand_boxes is not given for this robot: hits on pictured fruits are not seen (fruit_hit stays 0)", flush=True)
        *self.side_parts, self.side_fruit = self._side_parts(self._xs(len(self.variants[0]))); self.touch = FruitTouch(self.plants, self.hands, self.side_fruit, self.scene.env_origins, cfg.fruit_cls); self.fruit_peak = torch.zeros(E, self.touch.F, device=dev)
        want = cfg.finger_joints if cfg.finger_joints is not None else [j for j in ("finger_l", "finger_r") if j in self.robot.joint_names]; self.fid = self.robot.find_joints(list(want), preserve_order=True)[0] if want else []; self.fcmd = [i for i in self.fid if i in self.jid]; self.fcol = [self.jid.index(i) for i in self.fcmd]        # fcmd: the fingers that the actions move, the others follow (mimic)
        self.in_hand, self.lost = torch.zeros(E, dtype=torch.long, device=dev), torch.zeros(E, dtype=torch.long, device=dev); self.obs_err = torch.zeros(E, 3, device=dev); self.width_err = torch.zeros(E, device=dev); self.seen = torch.zeros(E, 3, device=dev); self.bump_max = torch.zeros(E, device=dev)
        self.fruit_width = self.plants.width; self.target_weight = torch.ones(E, self.plants.U, device=dev)          # how often each organ is drawn as the target, against the others (train.py --focus)
        lim = self.robot.data.soft_joint_pos_limits[:, self.jid]; lim = (torch.cat([lim, self.holder.data.soft_joint_pos_limits[:, self.hid]], 1) if cfg.two_hands else lim).clone(); k = 0
        for box, n in ((cfg.action_box, len(self.jid)), (cfg.holder_action_box, len(self.hid))):
            if box and n:
                b = torch.tensor(box, device=dev, dtype=torch.float32) + self._default_q()[:, k:k + n, None]; lim[:, k:k + n, 0] = torch.maximum(lim[:, k:k + n, 0], b[..., 0]); lim[:, k:k + n, 1] = torch.minimum(lim[:, k:k + n, 1], b[..., 1])
            k += n
        self.q_lim = lim; self.bump_view = None
        if cfg.bump_force > 0:
            self.bump_view = self.plants.sim_view.create_rigid_contact_view([re.sub(r"/env_\d+/", "/env_*/", p) for p in self.robot.root_physx_view.link_paths[0][self.tool_id:]]); self.bump_env = torch.tensor([int(p.split("env_")[1].split("/")[0]) for p in self.bump_view.sensor_paths], device=dev)
        if cfg.hidden:
            self._init_hidden()

    def _active(self, js):
        """Names of the organs of a plant (sidecar) that are simulated."""
        c = self.cfg; return pick_active(js, c.task, c.n_target, c.n_healthy, c.n_runner, c.n_truss)

    def _poses(self, n):
        """(x, y, z, yaw deg) of the n active plants, environment frame."""
        return [(x, -ROW, BED_H + .001, self.cfg.plant_yaw[i % len(self.cfg.plant_yaw)]) for i, x in enumerate(self._xs(n))]

    @staticmethod
    def _xs(n):
        return [(i - (n - 1) / 2) * PITCH for i in range(n)]

    def _default_q(self):
        q = self.robot.data.default_joint_pos[:, self.jid]; return torch.cat([q, self.holder.data.default_joint_pos[:, self.hid]], 1) if self.cfg.two_hands else q.clone()

    def _init_hidden(self):
        """Targets, neighbours of every target, contact and visibility measures of the task hidden_old_leaf."""
        c, P, E, dev = self.cfg, self.plants, self.num_envs, self.device; ok = torch.zeros_like(P.valid); info = {}
        for e in range(E):
            for u, n in enumerate(P.unit_names[e]):
                if n and P.unit_cls[e][u] == "old_leaf":
                    p = int(P.unit_plant[e, u]); k = (P.asset_of[e], p, n)
                    if k not in info:
                        want = self._organ(k[0]); info[k] = next(is_hidden(dict(x["work"], cls="old_leaf"), 1.0 if want else c.hidden_limit) for a in self.variants[k[0]][p].organs if a["name"] == n for x in a["units"])
                    ok[e, u] = info[k] and is_target(self._organ(k[0]), (c.plant_variants or (c.plants,))[k[0]][p], n)
        self.is_target_cls = ok; assert ok.any(1).all(), "an environment has no hidden old leaf"; self.fresh = P.class_mask("leaf"); self.fresh_force = torch.zeros(E, P.U, device=dev); self.fresh_strain = torch.zeros(E, P.U, device=dev); self.fresh_peak = dict(util=torch.zeros(E, P.U, device=dev), strain=torch.zeros(E, P.U, device=dev), force=torch.zeros(E, P.U, device=dev)); self.covers = torch.zeros(E, c.obs_covers, dtype=torch.long, device=dev); self.cover_ok = torch.zeros(E, c.obs_covers, dtype=torch.bool, device=dev)
        hands = [(art, {b: l + [(m, (ln / 2, .8 * r, .8 * r)) for b2, m, r, ln in rods if b2 == b] for b, l in boxes.items()}) for art, boxes, rods in self.hands]; y0, y1, z0, z1, h = ROW + .0607, ROW + .0443, BED_H - .137, BED_H + .0217, BED_L / 2
        P.watch_contacts([re.sub(r"/env_\d+/", "/env_*/", art.root_physx_view.link_paths[0][i]) for art, b, tool in zip((self.robot, self.holder) if c.two_hands else (self.robot,), (x[1] for x in hands), (self.tool_id, self.htool_id)) for i in (map(art.body_names.index, b) if b else range(tool, art.num_bodies))])
        quads = [[(-h, -y1, BED_H - .001), (h, -y1, BED_H - .001), (h, y1, BED_H - .001), (-h, y1, BED_H - .001)]] + [[(-h, y, z0), (h, y, z0), (h, y, z1), (-h, y, z1)] for y in (-y0, -y1, y1, y0)] + [[(-h, s * y0, z1), (h, s * y0, z1), (h, s * y1, z1), (-h, s * y1, z1)] for s in (-1, 1)]       # substrate, gutter walls, lips
        self.vis = BladeVisibility(P, hands, quads, self.scene.env_origins, self._side_leaves(self._xs(len(self.variants[0]))), self.side_parts)
        a = c.wrist_camera; s = a.spawn; self.tan_h = .5 * s.horizontal_aperture / s.focal_length; self.tan_v = self.tan_h * a.height / a.width; h = math.radians(c.cam_pose[1]) / 2; self.cam_off = torch.tensor(c.cam_pose[0], device=dev, dtype=torch.float32).expand(E, 3), torch.tensor([0, math.sin(h), 0, math.cos(h)], device=dev, dtype=torch.float32).expand(E, 4); self.visible = torch.zeros(E, device=dev); self._fresh_reset = True; self._ids_key = None

    @property
    def cam_pose_w(self):
        """Wrist camera, world: position and (x y z w) of a frame with X forward, Z up."""
        p, q = self.robot.data.body_pos_w[:, self.tool_id], self.robot.data.body_quat_w[:, self.tool_id][:, [1, 2, 3, 0]]; return p + quat_rot(q, self.cam_off[0]), quat_mul(q, self.cam_off[1])

    def visible_share(self, cam_p=None, cam_q=None, tools=True):
        """Share of the target blade that the wrist camera (or a camera at cam_p, cam_q) sees now (E,)."""
        if cam_p is None:
            cam_p, cam_q = self.cam_pose_w
        return self.vis(cam_p, cam_q, self.target, self.tan_h, self.tan_v, tools)[0]

    def stalk_in_hand(self, tool, half=(.018, .010, .014)):
        """Which units have their stalk inside a box around the tool point (E, U). half: half size along the tool axes, one for all or one per environment (E, 3)."""
        P = self.plants; L = P.links(P.sl); a = L[..., :3]; d = torch.zeros_like(a); d[..., 0] = P.sv[..., 0]; b = a + quat_rot(L[..., 3:], d); q = torch.cat([-tool[:, 3:6], tool[:, 6:]], -1)[:, None, None, None].expand(*a.shape[:3], 7, 4); w = torch.linspace(0, 1, 7, device=self.device)[:, None]; x = quat_rot(q, a[..., None, :] + (b - a)[..., None, :] * w - tool[:, None, None, None, :3]); h = torch.as_tensor(half, dtype=torch.float32, device=self.device).view(-1, 1, 1, 1, 3); return ((x.abs() < h).all(-1) & P.sm[..., None]).flatten(2).any(-1) & P.valid

    @property
    def grasped(self):
        """Target petiole between the finger pads and the fingers closed on it."""
        if not self.fid:
            return self.of_target(self.stalk_in_hand(self.tool_pose))
        gap = self.robot.data.joint_pos[:, self.fid].abs().sum(1); d = self.of_target(self.plants.diameter); half = torch.stack([gap * 0 + .018, .5 * gap + .003, gap * 0 + .006], 1)       # between the pads, not beside a finger that holds something else
        return self.of_target(self.stalk_in_hand(self.tool_pose, half)) & (gap > .3 * d) & (gap < 2.2 * d + .001)

    @property
    def held(self):
        """Fruit task: the target fruit is in the hand (E,): at the tool point, the gap between the fingers fits its width, and the fingers press."""
        near = (self.of_target(self.plants.grasp_pose)[:, :3] - self.tool_pose[:, :3]).norm(dim=-1) < self.cfg.hold_distance
        if not self.fid:
            return near
        gap = self.robot.data.joint_pos[:, self.fid].abs().sum(1); w = self.of_target(self.fruit_width); return near & (gap > .45 * w) & (gap < 1.1 * w + .002) & self.pressing

    @property
    def pressing(self):
        """The fingers are stopped by something before they reach their target (E,)."""
        return self.robot.data.joint_pos[:, self.fcmd].abs().sum(1) - self.q_target[:, self.fcol].abs().sum(1) > .002 if self.fcmd else torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    # ---- scene -----------------------------------------------------------------------------------------
    def _setup_scene(self):
        cfg, st = self.cfg, self.scene.stage; E0 = self.scene.env_prim_paths[0]; n = len(self.variants[0]); xs = self._xs(n); poses = self._poses(n); rob = cfg.robot.replace(prim_path=cfg.robot.prim_path.format(ENV_REGEX_NS=self.scene.env_regex_ns)); rob = rob.replace(spawn=rob.spawn.replace(activate_contact_sensors=True)) if cfg.bump_force > 0 else rob; self.robot = Articulation(rob); self.scene.articulations["robot"] = self.robot
        if cfg.two_hands:
            self.holder = Articulation(cfg.holder.replace(prim_path=cfg.holder.prim_path.format(ENV_REGEX_NS=self.scene.env_regex_ns))); self.scene.articulations["holder"] = self.holder
        envs = [E0] if self.cfg.scene.replicate_physics else list(self.scene.env_prim_paths)
        for e, p in enumerate(envs):
            spawn_plants(st, p, self.variants[e % len(self.variants)], poses, self._bed(st, p))
            if cfg.camera or cfg.scene_camera:
                self._lamps(st, p)
            if cfg.visuals:
                self._dress(st, p, xs)
        gp = sim_utils.GroundPlaneCfg(size=(200, 200), color=(.6, .6, .58), visible=not cfg.visuals); gp.func("/World/ground", gp)
        if cfg.camera:
            self.camera = TiledCamera(cfg.wrist_camera); self.scene.sensors["wrist"] = self.camera
        if cfg.scene_camera:
            eye, tgt, hf, w, h = cfg.scene_camera; c = TiledCameraCfg(prim_path="/World/envs/env_.*/scene_camera", data_types=["rgb"], width=w, height=h, spawn=sim_utils.PinholeCameraCfg(focal_length=24, horizontal_aperture=48 * math.tan(math.radians(hf) / 2), clipping_range=(0.02, 50.0), f_stop=0.0), offset=TiledCameraCfg.OffsetCfg(pos=eye, rot=_look(eye, tgt), convention="world")); self.scene_cam = TiledCamera(c); self.scene.sensors["scene"] = self.scene_cam
        if self.cfg.scene.replicate_physics:
            self.scene.clone_environments(copy_from_source=False)
            if self.device == "cpu":
                self.scene.filter_collisions(["/World/ground"])
        if cfg.camera or cfg.scene_camera:
            self._lights(st)

    def _lamps(self, st, env):
        """Lamps that belong to every single environment (lab_env.py)."""

    def _lights(self, st):
        """Sky picture and sun in photometric units, as in scripts/render_isaac.py."""
        from pxr import Gf, UsdGeom, UsdLux
        c = self.cfg; d = os.path.join(ROOT, "assets_src/hdri", c.sky); f = [os.path.join(d, x) for x in sorted(os.listdir(d))] if os.path.isdir(d) else []; tex = next((x for x in f if x.endswith("_nosun.hdr")), next((x for x in f if x.endswith(".hdr")), "")); js = next((x for x in f if x.endswith("_sky.json")), ""); E = json.load(open(js))["E_sky_per_unit"] if js else [math.pi] * 3; dome = UsdLux.DomeLight.Define(st, "/World/Sky"); dome.CreateIntensityAttr(c.sky_lux / (.2126 * E[0] + .7152 * E[1] + .0722 * E[2]))
        if tex:
            dome.CreateTextureFileAttr(tex); dome.CreateTextureFormatAttr("latlong"); UsdGeom.Xformable(dome).AddRotateZOp().Set(90.0)
        el, az, ang = c.sun; s = UsdLux.DistantLight.Define(st, "/World/Sun"); s.CreateAngleAttr(ang); s.CreateNormalizeAttr(True); s.CreateIntensityAttr(c.sun_lux / math.pi); s.CreateColorAttr(Gf.Vec3f(1.0, .945, .87)); x = UsdGeom.Xformable(s); x.AddRotateZOp().Set(az + 90.0); x.AddRotateXOp().Set(90.0 - el)

    def _bed(self, st, env):
        """Colliders of the bed: lip and wall on both sides, substrate surface. Profile from sfgen/greenhouse.gutter_profile. Returns their paths."""
        from pxr import UsdGeom, UsdPhysics

        from .organ_physics import _api, _xf
        UsdGeom.Xform.Define(st, env + "/bed")

        def add(n, prim, p, dims=None):
            g = prim.Define(st, f"{env}/bed/{n}"); x = _xf(g, p)
            if dims:
                from pxr import Gf
                g.CreateSizeAttr(2.0); x.AddScaleOp().Set(Gf.Vec3f(*dims))
            else:
                g.CreateRadiusAttr(.0082); g.CreateHeightAttr(BED_L); g.CreateAxisAttr("X")
            g.CreatePurposeAttr("guide"); q = g.GetPrim(); UsdPhysics.CollisionAPI.Apply(q); _api(q, "PhysxCollisionAPI", contactOffset=.002, restOffset=0.0)

        for n, s in (("f", -1), ("b", 1)):
            add("lip_" + n, UsdGeom.Capsule, (0, s * (ROW + .0525), BED_H + .0135)); add("wall_" + n, UsdGeom.Cube, (0, s * (ROW + .053), BED_H - .062), (BED_L / 2, .0095, .075))
        add("soil", UsdGeom.Cube, (0, 0, BED_H - .055), (BED_L / 2, ROW + .044, .054))
        return [f"{env}/bed/{c}" for c in ("lip_f", "lip_b", "wall_f", "wall_b", "soil")]

    def _fit(self, want, limit=64000):
        """Fewer neighbours when the scene would have more mesh instances than the semantic images can number (illegal memory access above 65,536)."""
        from pxr import Usd, UsdGeom
        st = [[Usd.Stage.Open(a.usd) for a in row] for row in self.variants]; n = lambda x: sum(p.IsA(UsdGeom.Mesh) for p in x.Traverse(Usd.TraverseInstanceProxies())); act = max(sum(n(x) for x in row) for row in st) + 35; room = (limit // self.num_envs - act) // 48 if self.cfg.camera and "semantic_segmentation" in self.cfg.wrist_camera.data_types else 999; k = max(0, (room - len(self.variants[0])) // 4); out = tuple(min(w, k) for w in want)
        if out != tuple(want) and not getattr(self, "_told", False):
            self._told = True; print(f"[sfgym] neighbours reduced from {tuple(want)} to {out} for {self.num_envs} environments with semantic images")
        return out

    def _side(self, xs):
        """Neighbour plants (the same in all environments): sidecar, position, yaw, mirror. Their leaves are pictures only, but they hide the target as well."""
        import random
        if not self.cfg.neighbours:
            return []
        rnd = random.Random(7); d = self.cfg.plant_dir; pool = sorted(f[:-5] for f in os.listdir(d) if f.endswith(f"_lod{self.cfg.neighbour_lod}.usdc") and f.startswith("plant_") and os.path.exists(os.path.join(d, f[:-5] + ".json"))); left, right = self._fit(self.cfg.neighbours); out = []
        slots = [(xs[0] - (i + 1) * PITCH, -1) for i in range(left)] + [(xs[-1] + (i + 1) * PITCH, -1) for i in range(right)] + [(xs[0] + (i - left) * PITCH, 1) for i in range(left + right + len(xs))]
        for x, s in slots:
            if abs(x) < BED_L / 2 - .05:
                out.append((os.path.join(d, rnd.choice(pool) + ".json"), (x + rnd.gauss(0, .006), s * ROW, BED_H + .001), (180 if s > 0 else 0) + rnd.gauss(0, 8), rnd.choice((-1, 1))))
        return out

    def _side_leaves(self, xs, most=90):
        """Leaflet stand-ins (n, V, 3) of the neighbours, environment frame, for the visible share: the `most` ones that reach closest to the active plants."""
        import numpy as np
        out = []
        for js, t, yaw, m in self._side(xs):
            if min(abs(t[0] - q) for q in xs) < 1.5 * PITCH:
                a = np.radians(yaw); v = np.array(visual_shells(js, crop=self.cfg.crop)) * [m, 1, 1]; out.append(np.stack([v[..., 0] * np.cos(a) - v[..., 1] * np.sin(a), v[..., 0] * np.sin(a) + v[..., 1] * np.cos(a), v[..., 2]], -1) + t)
        if not out:
            return []
        out = np.concatenate(out); c = out.mean(1); d = np.min([np.linalg.norm(c - [x, -ROW, BED_H + .08], axis=1) for x in xs], 0); return [out[np.argsort(d)[:most * len(xs)]]]

    def _side_parts(self, xs, stalks=150, blobs=40, fruits=40):
        """The same for their stalks, fruits and flowers (plant_parts in organ_physics.py) and the twine: pieces of stalk (n, 7) = two ends and radius, ellipsoids (n, 4, 3) = centre and three
        half axes, and the fruit bodies that a hand can reach (n, 4, 3): those of two plants on each side in the front row."""
        import numpy as np
        S, B, F = [np.zeros((0, 7))], [np.zeros((0, 4, 3))], [np.zeros((0, 4, 3))]
        for js, t, yaw, m in self._side(xs):
            d = min(abs(t[0] - q) for q in xs) / PITCH
            if d < 2.5:
                a = np.radians(yaw); R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]); R[0] *= m; O = plant_parts(js, crop=self.cfg.crop).values(); at = lambda b: np.array(b).reshape(-1, 4, 3) @ R + [t, *[[0, 0, 0]] * 3]
                if t[1] < 0:
                    F.append(at([o["blobs"][0] for o in O if o["cls"] in self.cfg.fruit_cls and o["blobs"]]))
                if d < 1.5:
                    s = np.array([x for o in O for x in o["segs"]]); S.append(np.concatenate([s[:, :3] @ R + t, s[:, 3:6] @ R + t, s[:, 6:]], 1)); B.append(at([x for o in O for x in o["blobs"]]))
        if self.cfg.string:
            S.append(string_line())
        S, B, F = map(np.concatenate, (S, B, F)); near = lambda x, c, n: x[np.argsort(np.min([np.linalg.norm(c - [q, -ROW, BED_H + .08], axis=1) for q in xs], 0))[:n * len(xs)]]; return near(S, .5 * (S[:, :3] + S[:, 3:6]), stalks), near(B, B[:, 0], blobs), near(F, F[:, 0], fruits)

    def _dress(self, st, env, xs):
        """Bed, floor and neighbour plants, instanced so that all environments share the geometry."""
        from pxr import Gf, UsdGeom
        bed, floor = bed_visual(self.cfg.string)

        def ref(name, usd, t, yaw=0.0, sx=1):
            x = UsdGeom.Xform.Define(st, f"{env}/view/{name}"); x.AddTranslateOp().Set(Gf.Vec3d(*t)); x.AddRotateZOp().Set(yaw); x.AddScaleOp().Set(Gf.Vec3f(sx, 1, 1)); x.GetPrim().GetReferences().AddReference(usd); x.GetPrim().SetInstanceable(True)

        UsdGeom.Xform.Define(st, env + "/view"); ref("bed", bed, (-BED_L / 2, 0, 0)); ref("floor", floor, (0, 0, .002))
        for i, (js, t, yaw, m) in enumerate(self._side(xs)):
            ref(f"p{i}", visual_plant(js, crop=self.cfg.crop), t, yaw, m)

    # ---- stepping --------------------------------------------------------------------------------------
    def _pre_physics_step(self, actions):
        if self.cfg.action_mode == "absolute":
            self.q_target = actions.clone()
        else:
            self.q_target = torch.clamp(self.q_target + self.scale * actions.clamp(-1, 1), self.q_lim[..., 0], self.q_lim[..., 1])
        self.actions = actions; self.crown_max[:] = 0; self.bump_max[:] = 0
        if self.cfg.hidden:
            self.fresh_force[:] = 0; self.fresh_strain[:] = 0

    def _sync(self):
        """Loads and detaching for the physics step that was just simulated (once per step)."""
        if self._stale:
            self.plants.update(); f = self.crown_view.get_net_contact_forces(self.physics_dt).norm(dim=-1); self.crown_max = torch.maximum(self.crown_max, torch.zeros_like(self.crown_max).scatter_reduce(0, self.crown_env, f, "amax")); self.crown_peak = torch.maximum(self.crown_peak, self.crown_max); self._stale = False
            if self.bump_view is not None:
                self.bump_max = self.bump_max.scatter_reduce(0, self.bump_env, self.bump_view.get_net_contact_forces(self.physics_dt).norm(dim=-1), "amax")
            if self.cfg.hidden:
                P = self.plants; calm = (P.age > P.cfg.settle / P.dt)[:, None]; self.fresh_force = torch.maximum(self.fresh_force, P.leaf_contact() * calm); self.fresh_strain = torch.maximum(self.fresh_strain, P.strain * self.fresh * calm)       # not while a random shape settles: petioles that overlap push each other apart with 10 to 15 N in the first step (1 of 400 resets)
                for k, x in (("util", P.util * self.fresh), ("strain", self.fresh_strain), ("force", self.fresh_force)):
                    self.fresh_peak[k] = torch.maximum(self.fresh_peak[k], x)

    def _apply_action(self):
        self._sync()
        if self.scripted is not None:
            self.scripted()                                                      # hook of the tests: runs at every physics step
        if self.cfg.blade:
            T = self.tool_pose; new = [T[:, :3] + quat_rot(T[:, 3:], torch.tensor(p, device=self.device, dtype=torch.float32).expand(self.num_envs, 3)) for p in self.cfg.blade]; old = [torch.where(self.edge_ok[:, None], o, n) for o, n in zip(self.edge or new, new)]; self.plants.cut(*old, *new, force=self.cfg.cut_force); self.edge = new; self.edge_ok[:] = True
        n = len(self.jid); self.robot.set_joint_position_target(self.q_target[:, :n], joint_ids=self.jid); self.plants.pre_step(); self._stale = True
        if self.cfg.two_hands:
            self.holder.set_joint_position_target(self.q_target[:, n:], joint_ids=self.hid)

    def _tool(self, art, body, offset):
        p, q = art.data.body_pos_w[:, body], art.data.body_quat_w[:, body][:, [1, 2, 3, 0]]; o = torch.tensor(offset, device=self.device).expand_as(p); return torch.cat([p + quat_rot(q, o), q], -1)

    @property
    def tool_pose(self):
        """Tool point (x y z) and orientation (x y z w), world."""
        return self._tool(self.robot, self.tool_id, self.cfg.tool_offset)

    @property
    def holder_pose(self):
        """Tool point and orientation of the second hand, world."""
        return self._tool(self.holder, self.htool_id, self.cfg.holder_tool_offset)

    def of_target(self, x):
        return x[self.row, self.target]

    def _get_dones(self):
        self._sync(); P, r, t = self.plants, self.row, self.target; tm = torch.zeros_like(P.valid); tm[r, t] = True; other = P.valid & ~tm; wrong = (P.detached & other & ~self.harmless).any(1); hurt = (P.max_util * (other & self.healthy)).amax(1) > self.cfg.damage_util; crown = self.crown_max > self.cfg.crown_force
        if self.cfg.hidden:
            hurt = hurt | (self.fresh_strain.amax(1) > self.cfg.kink_strain) | (self.fresh_force.amax(1) > self.cfg.squeeze_force)
        off = self.of_target(P.detached); dist = (self.of_target(P.base_pose)[:, :3] - self.of_target(P.anchor_pos)).norm(dim=-1); success = off & (dist > self.cfg.clear_distance) & ~wrong & ~hurt & ~crown; more = {}
        if self.cfg.task == "fruit":
            held = self.held; self.in_hand = torch.where(held, self.in_hand + 1, 0); self.lost = torch.where(off & ~held, self.lost + 1, 0); success = success & (self.in_hand >= self.cfg.hold_steps); more = dict(held=held, dropped=self.lost >= self.cfg.hold_steps, other_ripe=(P.detached & other & self.is_ripe).any(1))
        if self.bump_view is not None:
            more["bumped"] = self.bump_max > self.cfg.bump_force
        bad = (~torch.isfinite(P.X).all(-1) & P.real).any(-1); nan = torch.zeros(self.num_envs, device=self.device).index_add_(0, P.a_env, bad.float()) > 0
        deep = self.touch().amax(-1); self.fruit_peak = torch.maximum(self.fruit_peak, deep); fruit = (deep > self.cfg.fruit_depth).any(1); self.away = dist
        if self.cfg.fruit_ends_episode:
            success = success & ~fruit
        self.terms = dict(success=success, detached=off, wrong_organ=wrong, healthy_damaged=hurt, crown_pushed=crown, invalid=nan, fruit_hit=fruit, **more)
        if self.cfg.hidden:
            self.visible = self.visible_share(); self.terms.update(revealed=self.visible >= self.cfg.reveal_share, grasped=self.grasped & ~off)
        self.extras["log"] = {k: v.float().mean() for k, v in self.terms.items()}
        done, late = success | wrong | hurt | crown | nan | (fruit & self.cfg.fruit_ends_episode), self.episode_length_buf >= self.max_episode_length - 1
        if "dropped" in more and self.cfg.drop_ends_episode:
            done = done | more["dropped"]
        if "bumped" in more and self.cfg.bump_ends_episode:
            done = done | more["bumped"]
        return (done, late) if self.cfg.terminate else (done & False, late & False)

    def potential(self):
        """How far the job has come (E,), 0 to the sum of the weights rew_reach ... rew_clear."""
        c, T, f = self.cfg, self.terms, self.of_target; g = (f(self.plants.grasp_pose)[:, :3] - self.tool_pose[:, :3]).norm(dim=-1); phi = c.rew_reach * (1 - .5 * torch.tanh(8 * g) - .5 * torch.tanh(1.5 * g)) + c.rew_load * f(self.plants.util).clamp(max=1); top = c.rew_reach + c.rew_load
        if c.hidden:
            held = T["grasped"].float(); phi = phi + c.rew_visible * torch.maximum(self.visible, held) + c.rew_grasp * held; top += c.rew_visible + c.rew_grasp
        end = top + c.rew_detach + c.rew_clear * (self.away / c.clear_distance).clamp(max=1)
        if c.task == "fruit":                                                    # only what is in the hand counts: a fruit that is knocked off and falls has lost everything
            held = T["held"].float(); phi = phi + c.rew_grasp * held; end = (end + c.rew_grasp) * held
        return torch.where(T["detached"], end, phi)

    def _once(self, key, event):
        """1 in the first step of the episode in which the event is true."""
        new = event & ~self.paid[key]; self.paid[key] |= event; return new.float()

    def _get_rewards(self):
        """See the head of the file."""
        c, P, T = self.cfg, self.plants, self.terms; phi = self.potential(); phi = torch.where(torch.isfinite(phi), phi, self.phi); step = torch.where(self.phi_ok, phi - self.phi, 0.0); self.phi = phi; self.phi_ok[:] = True
        load = torch.nan_to_num(P.util * self.healthy).amax(1) * (P.age > P.cfg.settle / P.dt); over = ((load - c.overload_from) / (c.damage_util - c.overload_from)).clamp(0, 1); act = self.actions.clamp(-1, 1).square().mean(-1) if c.action_mode == "delta" else torch.zeros_like(phi)
        self.rew_parts = dict(progress=step, success=c.rew_success * self._once("success", T["success"]), accident=-c.rew_accident * self._once("accident", T["wrong_organ"] | T["healthy_damaged"] | T["crown_pushed"] | T["invalid"]), fruit=-c.rew_fruit * self._once("fruit", T["fruit_hit"]), **(dict(bump=-c.rew_bump * self._once("bump", T["bumped"])) if "bumped" in T else {}), **(dict(ripe=-c.rew_ripe * self._once("ripe", T["other_ripe"])) if "other_ripe" in T else {}), overload=-c.rew_overload * over, time=torch.full_like(phi, -c.rew_time), action=-c.rew_action * torch.nan_to_num(act))
        self.extras["log"].update({"rew_" + k: v.mean() for k, v in self.rew_parts.items()}); return sum(self.rew_parts.values())

    def _get_observations(self):
        P, o = self.plants, self.scene.env_origins; f = self.of_target; tool = self.tool_pose; rel = lambda x: x - o; G = f(P.grasp_pose); sl = P.links(P.sl)[self.row, self.target][:, :5, :3]; pts = torch.zeros(self.num_envs, 5, 3, device=self.device); pts[:, :sl.shape[1]] = (sl - o[:, None]) * P.sm[self.row, self.target][:, :5, None]; other = P.valid.clone(); other[self.row, self.target] = False
        obs = [self.robot.data.joint_pos[:, self.jid], self.robot.data.joint_vel[:, self.jid] * .1, rel(tool[:, :3]), tool[:, 3:], rel(f(P.anchor_pos)), rel(f(P.base_pose)[:, :3]), rel(G[:, :3]), G[:, 3:], rel(f(P.tip_pos)), f(P.force) * .1, f(P.moment) * 10, f(P.util)[:, None].clamp(max=2), f(P.bend)[:, None], f(P.detached)[:, None].float(), G[:, :3] - tool[:, :3], (P.util * other).amax(1, keepdim=True).clamp(max=2), (P.detached & other).any(1, keepdim=True).float(), self.crown_max[:, None] * .1, pts.flatten(1)]
        if self.cfg.hidden:
            if self._fresh_reset:
                self.visible = self.visible_share(); self._fresh_reset = False
            cv = lambda x: x.gather(1, self.covers.view(self.num_envs, -1, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])); m = self.cover_ok[..., None]; obs += [self.visible[:, None], (self.visible >= self.cfg.reveal_share)[:, None].float(), self.grasped[:, None].float(), (torch.cat([cv(P.grasp_pose)[..., :3] - o[:, None], cv(P.tip_pos) - o[:, None], cv(P.util)[..., None].clamp(max=2), cv(self.fresh_force)[..., None] * .1], -1) * m).flatten(1)]
            if self.cfg.two_hands:
                h = self.holder_pose; inside = self.stalk_in_hand(h, (.035, .04, .012)) & self.fresh; obs += [self.holder.data.joint_pos[:, self.hid], self.holder.data.joint_vel[:, self.hid] * .1, rel(h[:, :3]), h[:, 3:], (cv(inside.float()) * self.cover_ok).sum(1, keepdim=True) / self.cover_ok.sum(1, keepdim=True).clamp(min=1)]
        elif self.cfg.two_hands:
            h = self.holder_pose; obs += [self.holder.data.joint_pos[:, self.hid], self.holder.data.joint_vel[:, self.hid] * .1, rel(h[:, :3]), h[:, 3:]]
        if self.cfg.task == "fruit":
            obs += [self.held[:, None].float(), f(self.fruit_width)[:, None] * 10]
        q = torch.cat([self.robot.data.joint_pos[:, self.jid]] + ([self.holder.data.joint_pos[:, self.hid]] if self.cfg.two_hands else []), 1); obs.append(self.q_target - q); state = torch.nan_to_num(torch.cat(obs, -1), nan=0.0).clamp(-20, 20)
        return {"policy": self._measured(), "critic": state} if self.cfg.policy_obs == "real" else {"policy": state}

    def _measured(self):
        """What a real robot can know. Per hand (3 n + 7), n = its joints: joint positions, velocities x 0.1 (0 for fingers that press), targets minus positions, tool point x y z in the environment frame (lab: x = 0 middle of the rack, y = 0 its front
        plane with the robot on the -y side, z = 0 floor) and its orientation (x y z w). Then, once: vector from the tool point to the middle of the fruit as a camera finds it, along the axes of the environment, not of the
        tool (3), height of the fruit above z = BED_H = 0.98 m (1), its diameter with the error obs_width (drawn once per episode) x 10 (1), pressing on something (fingers stopped before their target, 1), gap between the fingers x 10 (1). The seen position has an error
        (obs_bias for a whole episode, obs_noise from step to step), and it stays where it was last seen while the fingers press on something: they and the hand hide the fruit then."""
        o, tool, n = self.scene.env_origins, self.tool_pose, len(self.jid); press = self.pressing & bool(self.fcmd); new = self.of_target(self.plants.grasp_pose)[:, :3] + self.obs_err + self.cfg.obs_noise * torch.randn_like(self.obs_err); self.seen = p = torch.where((press & (self.episode_length_buf > 0))[:, None], self.seen, new); gap = self.robot.data.joint_pos[:, self.fid].abs().sum(1, keepdim=True); out = []
        for art, ids, T, k in [(self.robot, self.jid, tool, 0)] + ([(self.holder, self.hid, self.holder_pose, n)] if self.cfg.two_hands else []):
            q, v = art.data.joint_pos[:, ids], art.data.joint_vel[:, ids] * .1
            if not k and self.fcol:                                              # the engine reports .1 to .3 m/s for fingers that press on something and stand still; no real gripper does
                v = v.clone(); v[:, self.fcol] = torch.where(press[:, None], 0.0, v[:, self.fcol])
            out += [q, v, self.q_target[:, k:k + len(ids)] - q, T[:, :3] - o, T[:, 3:]]
        return torch.nan_to_num(torch.cat(out + [p - tool[:, :3], (p - o)[:, 2:] - BED_H, self.seen_width()[:, None] * 10, press[:, None].float(), gap * 10], -1), nan=0.0).clamp(-20, 20)

    def seen_width(self):
        """Diameter of the target fruit as a camera finds it (m), per environment."""
        return (self.of_target(self.fruit_width) + self.width_err).clamp(min=.012)

    def camera_obs(self):
        """rgb (E, H, W, 3) uint8, depth in metres (0 outside the D405 range of 0.07 to 0.5 m), semantic ids and their labels.
        Only rgb and depth exist on a real robot; semantic, labels and visible_px are ground truth of the simulator."""
        d = self.camera.data.output; out = dict(rgb=d["rgb"][..., :3])
        if "distance_to_image_plane" in d:
            z = d["distance_to_image_plane"]; out["depth"] = torch.where((z > .07) & (z < .5), z, 0.0)
        if "semantic_segmentation" in d:
            i = self.camera.data.info; i = i[0] if isinstance(i, list) else i; out.update(semantic=d["semantic_segmentation"], labels=(i.get("semantic_segmentation") or {}).get("idToLabels"))
        if self.cfg.hidden and "instance_id_segmentation_fast" in d:
            out["visible_px"] = self.pixel_share()
        return out

    def pixel_share(self):
        """Visible share of the target blade counted in the image of the wrist camera (E,): its pixels in "instance_id_segmentation_fast" (put it into the
        data types of cfg.wrist_camera, with colorize_instance_id_segmentation = False) / pixels that the bare blade would have (geometric: median 1.02 and 1.06 times too few on plant_08 and
        plant_05, for a single view up to 20 % off, because folds, teeth and holes are not in it)."""
        im = self.camera.data.output["instance_id_segmentation_fast"][..., 0].long(); i = self.camera.data.info; i = i[0] if isinstance(i, list) else i; lab = i["instance_id_segmentation_fast"]["idToLabels"]; key = hash(tuple(map(str, lab.items()))); P = self.plants
        if key != self._ids_key:                                                 # number in the image -> environment and unit
            uid = {(e, int(P.unit_plant[e, u]), n): e * P.U + u for e in range(self.num_envs) for u, n in enumerate(P.unit_names[e]) if n}; lut = torch.full((max(map(int, lab), default=0) + 2,), -1, dtype=torch.long)
            for k, v in lab.items():
                m = re.search(r"/env_(\d+)/plant_(\d+)/([^/]+)/\3_b", str(v))
                if m:
                    lut[int(k)] = uid.get((int(m[1]), int(m[2]), m[3]), -1)
            self._ids, self._ids_key = lut.to(self.device), key
        n = (self._ids[im.clamp(max=len(self._ids) - 1)] == (self.row * P.U + self.target)[:, None, None]).sum((1, 2)); full = self.vis(*self.cam_pose_w, self.target, self.tan_h, self.tan_v)[2] * (self.cfg.wrist_camera.width / 2 / self.tan_h) ** 2; return (n / full).clamp(max=1)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids); ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long); self.q_target[ids] = self._default_q()[ids]
        for r in (self.robot, self.holder) if self.cfg.two_hands else (self.robot,):
            root = r.data.default_root_state[ids].clone(); root[:, :3] += self.scene.env_origins[ids]; r.write_root_state_to_sim(root, ids); q = r.data.default_joint_pos[ids]; r.write_joint_state_to_sim(q, torch.zeros_like(q), None, ids); r.set_joint_position_target(q, env_ids=ids)
        self.plants.reset(ids); w = self.is_target_cls[ids].float() * self.target_weight[ids]; self.target[ids] = torch.multinomial(w, 1)[:, 0]; self.crown_max[ids] = 0; self.crown_peak[ids] = 0; self.edge_ok[ids] = False; self.phi_ok[ids] = False; self.fruit_peak[ids] = 0; self.in_hand[ids] = 0; self.lost[ids] = 0; self.bump_max[ids] = 0; self.obs_err[ids] = self.cfg.obs_bias * torch.randn(len(ids), 3, device=self.device); self.width_err[ids] = self.cfg.obs_width * torch.randn(len(ids), device=self.device); self._stale = False; self.sim.forward(); self.plants.X = self.plants.view.get_link_transforms()
        for x in self.paid.values():
            x[ids] = False
        if self.cfg.hidden:
            self._neighbours(ids)
            for x in (self.fresh_force, self.fresh_strain, *self.fresh_peak.values()):
                x[ids] = 0
            self._fresh_reset = True

    def _neighbours(self, ids):
        """The fresh leaves next to the target, nearest first (order of the observation)."""
        P = self.plants; mid = .5 * (P.tip_pos + P.anchor_pos); d = torch.where(self.fresh, (mid - .5 * (self.of_target(P.tip_pos) + self.of_target(P.anchor_pos))[:, None]).norm(dim=-1), 1e3); k = min(self.cfg.obs_covers, P.U); v, i = d.topk(k, 1, largest=False); self.covers[ids, :k] = i[ids]; self.cover_ok[ids, :k] = v[ids] < 1e2


def _look(eye, tgt):
    """Quaternion (w x y z) of a camera frame with X forward, Z up."""
    import numpy as np

    from .organ_physics import quat
    f = np.array(tgt, float) - eye; f /= np.linalg.norm(f); l = np.cross([0, 0, 1.0], f); l /= np.linalg.norm(l); return tuple(float(v) for v in quat(np.stack([f, l, np.cross(f, l)], 1)))
