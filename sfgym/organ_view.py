"""Runtime of the articulated plants: batched state, attachment load, detaching, cutting, reset. Isaac Sim 5.1, GPU or CPU PhysX.

  spawn_plants(stage, env_path, assets, poses, bed_colliders)     put the plants of one environment on the stage (before cloning)
  view = PlantOrgans(assets, num_envs, device, dt, cfg)           after sim.reset()
  every physics step:  view.pre_step(); sim.step(); view.update()
  view.cut(a0, b0, a1, b1, force)                                  blade edge a-b swept from the last to the current step
  view.reset(env_ids)                                              restores attachments, shapes and thresholds without rebuilding

Unit = anything that can come off (leaf, runner, truss, single fruit). All unit tensors have the shape (envs, units, ...).

Numerics that matter (measured, see tests/test_removal.py):
- Implicit joint drives of a light chain (0.1 g links) converge badly in PhysX: a 5-link stalk sagged 8 times too much and the attachment
  spring read 100 times the true force. An armature of alpha * K * dt^2 per DOF (alpha = 3) removes this for straight stalks (remaining error 3 to 6 %).
  A thin wire or fruit stalk that is bent far still moved within every step, and its spring read up to 60 % too much. The load is therefore taken from
  the joint reaction of the engine, which agrees with a known pull within 2 % (all ripe fruits of both lab layouts, 4 directions, 3 and 6 N), behind a
  low pass of 20 ms (cfg.load_tau). The PGS solver has no such error, but the fingers lose the fruits with it.
- Position targets of ball joints reach the wrong axis in omni.physics.tensors 107.3 (index i moves axis i+1). Targets therefore stay 0,
  the rest shape is held with constant joint efforts instead. They are switched off for everything that has come off: constant efforts on
  a tumbling chain pump energy into it (a truss reached 50 m/s in free fall), without them the free fall is exact to 0.2 %.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch

from . import organ_params as OPM
from .organ_physics import JOINT_R, G, PlantAsset


HOLD = (1.3, 1.5, 2.5)                             # a wire that holds its drawn shape bears at least its own weight: least yield moment of a joint / weight moment on it (low, nominal, high)


@dataclass
class OrganSimCfg:
    alpha: float = 3.0                             # armature = alpha * K * dt^2
    zeta: float = 0.7                              # damping ratio of the attachment springs
    randomize: bool = True                         # draw thresholds, stiffness and shape at reset, else nominal values
    stiffness_range: tuple = (0.7, 1.4)            # factor on the stalk stiffness per organ (ASSUMED)
    shape_jitter: float = 0.05                     # rad, random rest angle per stalk joint
    plant_jitter: tuple = (0.006, 0.10)            # m, rad: position and yaw of the whole plant
    hold_steps: int = OPM.HOLD_STEPS
    load_tau: float = 0.02                         # s, low pass on the load of the attachments: one step of the solver can hold a jolt of several N that no stalk would feel (ASSUMED; the damping of the attachment has the same time)
    settle: float = 0.5                            # s after a reset in which loads do not count: fruits of a dense truss can overlap in a random shape and push each other apart
    vel_limit: tuple = (8.0, 40.0)                 # m/s, rad/s: joint speed limit, stops light links from being shot away by a hard contact
    springback: float = 0.3                        # share of the elastic recoil that a stalk shows when its fruit has gone (0 = keeps its shape; ASSUMED)
    reserve: float = 2.5                           # an attachment is at least this much stronger than the weight it carries at rest (ASSUMED)


def spawn_plants(stage, env_path: str, assets: list[PlantAsset], poses: list[tuple], bed_colliders: list[str] = ()):
    """assets[i] goes to <env_path>/plant_i at poses[i] = (x, y, z, yaw_deg). Collision groups: organs do not push each other (stalks of one
    plant overlap at the crown), with two exceptions: fruits, and petioles more than UP_FROM away from the crown (group "petiole", so that a gathered
    bunch packs and pushes); leaf blades pass each other and the bed (they overlap and rest against it in the drawn shape)."""
    from pxr import Gf, UsdGeom, UsdPhysics
    inc = dict(stalk=[], petiole=[], blade=[], fruit=[], rest=[], bed=list(bed_colliders))
    for i, (a, p) in enumerate(zip(assets, poses)):
        path = f"{env_path}/plant_{i}"; x = UsdGeom.Xform.Define(stage, path); x.GetPrim().GetReferences().AddReference(a.usd); x.ClearXformOpOrder(); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, p[:3]))); x.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(p[3])).GetQuat()))
        for g, l in a.meta["groups"].items():
            inc[g] += [f"{path}/{q}" for q in l]
    root = "/World/organ_groups"; UsdGeom.Scope.Define(stage, root); G = {}                   # outside of the environments: the cloned shapes inherit the group of their source
    for g, l in inc.items():
        G[g] = UsdPhysics.CollisionGroup.Define(stage, f"{root}/{g}"); r = G[g].GetCollidersCollectionAPI().CreateIncludesRel()
        for q in l:
            r.AddTarget(q)
    for g, l in dict(stalk=("stalk", "petiole", "blade", "fruit", "rest"), petiole=("blade", "fruit", "rest"), blade=("blade", "fruit", "rest", "bed"), fruit=("rest",)).items():
        G[g].CreateFilteredGroupsRel().SetTargets([f"{root}/{k}" for k in l])


def seg_seg(p1, q1, p2, q2):
    """Closest distance between segments p1q1 and p2q2 (..., 3); returns distance and the parameter on the second one."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2; a = (d1 * d1).sum(-1).clamp(min=1e-12); e = (d2 * d2).sum(-1).clamp(min=1e-12); f = (d2 * r).sum(-1); c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1); den = a * e - b * b
    s = torch.where(den > 1e-12, ((b * f - c * e) / den.clamp(min=1e-12)).clamp(0, 1), torch.zeros_like(a)); t = (b * s + f) / e; tc = t.clamp(0, 1); s = torch.where(t != tc, ((b * tc - c) / a).clamp(0, 1), s); return (p1 + d1 * s[..., None] - p2 - d2 * tc[..., None]).norm(dim=-1), tc


def quat_rot(q, v):
    """Rotate v by q = (x, y, z, w), the order of the physics tensors."""
    u, w = q[..., :3], q[..., 3:]; t = 2 * torch.cross(u, v, dim=-1); return v + w * t + torch.cross(u, t, dim=-1)


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1); bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


class PlantOrgans:
    def __init__(self, assets, num_envs: int, device: str, dt: float, cfg: OrganSimCfg | None = None, env_ns: str = "/World/envs/env_{}", asset_of=None):
        """assets: list of variants, each a list with the PlantAsset of plant_0, plant_1 ... asset_of: variant per environment (default all 0).
        All variants need the same number of plants; the number of units may differ (see `valid`)."""
        from isaacsim.core.simulation_manager import SimulationManager
        self.env_ns = env_ns
        self.variants = assets if isinstance(assets[0], (list, tuple)) else [assets]; self.E, self.device, self.dt, self.cfg = num_envs, device, dt, cfg or OrganSimCfg(); self.asset_of = [0] * num_envs if asset_of is None else list(asset_of)
        self.sim_view = SimulationManager.get_physics_sim_view(); star = env_ns.format("*"); names = sorted({(i, a["name"]) for v in self.variants for i, p in enumerate(v) for a in p.organs})
        # the tensor plugin prints 'Incorrect DofIdx ... Joint state data will be incorrect' here for trusses; checked on every joint of plant_12: names, order, read back and link poses are right (error < 1e-6 rad)
        self.view = self.sim_view.create_articulation_view([f"{star}/plant_{i}/{n}" for i, n in names]); self.rest = self.sim_view.create_rigid_body_view(f"{star}/plant_*/rest"); self.env_re = re.compile(re.escape(env_ns).replace(r"\{\}", r"(\d+)") + r"/plant_(\d+)(?:/([^/]+))?"); self._tables()

    # ---- index tables ------------------------------------------------------------------------------
    def _tables(self):
        v, E, dev = self.view, self.E, self.device; A, D = v.count, v.max_dofs; self.A, self.D = A, D; z = lambda *s: torch.zeros(*s); self.K0, self.grav, self.jit = z(A, D), z(A, D), z(A, D); self.beta = z(A, D); self.a_env = torch.zeros(A, dtype=torch.long); self.a_plant = torch.zeros(A, dtype=torch.long); meta = {}; where = {}
        for a, path in enumerate(v.prim_paths):
            e, p, n = self.env_re.match(path).groups(); e, p = int(e), int(p); self.a_env[a], self.a_plant[a] = e, p; where[e, p, n] = a; key = (self.asset_of[e], p, n)
            if key not in meta:
                art = next(o for o in self.variants[key[0]][p].organs if o["name"] == n); mt = v.get_metatype(a); dn, ln = list(mt.dof_names), list(mt.link_names); k, g, j, b_, dof = z(D), z(D), z(D), z(D), []
                for b in art["bodies"]:
                    nm = "j_" + b["name"]; ids = [dn.index(nm)] if b["joint"][0] == "p" else [] if b["joint"] == "fixed" else [dn.index(f"{nm}:{i}") for i in range(3) if f"{nm}:{i}" in dn]; dof.append(ids)
                    for i, d in enumerate(ids):
                        k[d] = b["k"]; b_[d] = b["beta"]; g[d] = b["grav"]["xyz".index(b["joint"][1])] if b["joint"][0] == "p" else b["grav"][i]; j[d] = 1.0 if b["joint"] == "bend" and b["role"] in ("stalk", "blade") else 0.0
                meta[key] = (art, dof, [ln.index(b["name"]) for b in art["bodies"]], k, g, j, b_)
            self.K0[a], self.grav[a], self.jit[a], self.beta[a] = meta[key][3:]
        self.U = max(sum(len(a["units"]) for p in var for a in p.organs) for var in self.variants); U = self.U; li = lambda *s: torch.zeros(E, U, *s, dtype=torch.long); self.ua, self.ud, self.ul, self.uz, self.up, self.ug = li(), li(6), li(), li(), li(), li(); self.valid = torch.zeros(E, U, dtype=torch.bool); self.diameter, self.width, self.goff, self.poff = z(E, U), z(E, U), z(E, U, 3), z(E, U, 3)          # diameter: stalk; width: fruit body
        segs = [[[] for _ in range(U)] for _ in range(E)]; self.unit_names = [[None] * U for _ in range(E)]; self.unit_cls = [[""] * U for _ in range(E)]; self.unit_plant = li(); self.is_fruit = torch.zeros(E, U, dtype=torch.bool); self.removable = torch.zeros(E, U, dtype=torch.bool); lim = {k: torch.ones(E, U, 3) for k in ("f_pull", "m_peel", "bend_ratio", "f_cut")}      # 1 for the empty places of environments with fewer units: 0 / 0 would spread through every maximum over the units
        self.bend_full = torch.ones(E, U); self.sub = torch.zeros(E, U, D, dtype=torch.bool); self.rest_load = z(E, U, 2); self.recoil = z(E, U, D)
        for e in range(E):
            u = 0
            for p, pa in enumerate(self.variants[self.asset_of[e]]):
                prm = OPM.CROPS[pa.meta["crop"]]
                for art in pa.organs:
                    a = where[e, p, art["name"]]; _, dof, lk, *_ = meta[self.asset_of[e], p, art["name"]]; bs = art["bodies"]
                    for un in art["units"]:
                        f = un["first"]; q = prm.get(un["cls"]) or prm["leaf"]; self.valid[e, u] = True; self.ua[e, u] = a; self.ud[e, u] = torch.tensor(dof[f] + dof[f + 1] + dof[f + 2] + dof[un["child"]]); self.ul[e, u] = lk[un["child"]]; self.uz[e, u] = lk[f + 2]; pb = bs[f]["parent"]; self.up[e, u] = lk[pb]; self.poff[e, u] = torch.tensor(self._local(bs[pb], bs[f]["p"])); self.unit_plant[e, u] = p
                        w = un["work"]; g = w["grasp_body"]; b = bs[g]; self.ug[e, u] = lk[g]; self.goff[e, u] = torch.tensor(self._local(b, w["grasp"])); self.diameter[e, u] = un["diameter"]; self.width[e, u] = w.get("width", 0.0); self.unit_names[e][u] = un["name"]; self.unit_cls[e][u] = un["cls"]; self.is_fruit[e, u] = "fruit" in un["cls"]; self.removable[e, u] = un["removable"]; self.bend_full[e, u] = q.bend_full
                        for k in lim:
                            r = getattr(q, k); sc = un["diameter"] / q.d_ref if q.d_ref and k in ("f_pull", "f_cut") else 1.0; lim[k][e, u] = torch.tensor([r.lo, r.nom, r.hi]) * sc
                        inside = {f}
                        for i in range(f + 1, len(bs)):
                            if bs[i]["parent"] in inside:
                                inside.add(i)
                        self.sub[e, u, [d for i in inside for d in dof[i]]] = True; self._recoil(e, u, bs, dof, f, inside); g3 = [bs[f + i]["grav"][i] for i in range(3)]; self.rest_load[e, u] = torch.tensor([(max(-g3[0], 0) ** 2 + g3[1] ** 2 + g3[2] ** 2) ** .5, (bs[un["child"]]["grav"][0] ** 2 + bs[un["child"]]["grav"][1] ** 2) ** .5])
                        ped = w.get("pedicel"); segs[e][u] = [(lk[i], bs[i]["len"], bs[i]["r"], bs[i]["s"][0], -1.0 if ped is not None else 1.0) for i in ([ped] if ped is not None else un["tip"]) if bs[i]["len"] > 0]; u += 1
        self._strain_table(where, meta)
        S = max(len(s) for r in segs for s in r); self.sl = torch.zeros(E, U, S, dtype=torch.long); self.sv = z(E, U, S, 4); self.sm = torch.zeros(E, U, S, dtype=torch.bool)
        for e in range(E):
            for u in range(U):
                for i, s in enumerate(segs[e][u]):
                    self.sl[e, u, i] = s[0]; self.sv[e, u, i] = torch.tensor(s[1:]); self.sm[e, u, i] = True
        self.lim = {k: x.to(dev) for k, x in lim.items()}
        for k in ("ua", "ud", "ul", "uz", "up", "ug", "valid", "diameter", "width", "goff", "poff", "unit_plant", "is_fruit", "removable", "bend_full", "sub", "recoil", "rest_load", "sl", "sv", "sm", "a_env", "a_plant", "grav", "jit"):
            setattr(self, k, getattr(self, k).to(dev))
        det = torch.zeros(A, D, dtype=torch.bool); ok = self.valid.cpu(); det[self.ua.cpu()[ok][:, None], self.ud.cpu()[ok]] = True; self.det = det;  lin = torch.zeros(A, D, dtype=torch.bool); lin[self.ua.cpu()[ok][:, None], self.ud.cpu()[ok][:, :3]] = True; self.lin = lin.to(dev); self.all = torch.arange(A, device=dev); v.set_dof_max_velocities(torch.where(lin, *self.cfg.vel_limit), torch.arange(A)); self.root0 = v.get_root_transforms().clone(); self.rest0 = self.rest.get_transforms().clone()
        rp = [self.env_re.match(p).groups() for p in self.rest.prim_paths]; self.r_env = torch.tensor([int(r[0]) for r in rp], device=dev); self.r_plant = torch.tensor([int(r[1]) for r in rp], device=dev); P = len(self.variants[0]); self.P = P; self.origin0 = torch.zeros(E, P, 3, device=dev); self.origin0[self.r_env, self.r_plant] = self.rest0[:, :3]
        f = lambda *s: torch.zeros(E, U, *s, device=dev); self.load = f(6); self.force, self.moment, self.bend, self.util, self.max_util, self.cut_s = f(3), f(3), f(), f(), f(), f() - 1; self.detached = torch.zeros(E, U, dtype=torch.bool, device=dev); self.rest_util = f(); self.was_cut = self.detached.clone(); self.just = self.detached.clone(); self.cnt = f().long(); self.age = torch.zeros(E, dtype=torch.long, device=dev); self.peak_force, self.peak_moment = f(3), f(3); self.par = {k: x[..., 1].clone() for k, x in self.lim.items()}
        my = torch.full((A, D, 3), float("inf")); ends = [(a, d, prm_y) for a, d, prm_y in self._yields(meta)]                       # moment above which a joint stays bent: only for organs with OrganParams.m_yield
        for a, d, r in ends:
            my[a, d] = torch.tensor([r.lo, r.nom, r.hi])
        jf = torch.arange(D).repeat(A, 1)                                        # first DOF of the joint that a DOF belongs to: a round wire yields on the size of the moment, not axis by axis
        for a, d, _ in ends:
            jf[a, d] = d[0]
        self.jf = jf.to(dev); self.qd = torch.zeros(A, D, device=dev); self.my_lim = my.to(dev) if ends else None; self.my = self.my_lim[..., 1].clone() if ends else None; self.K = self.K0.clone(); self.C = self.beta * self.K; self.Ar = self.cfg.alpha * self.K * self.dt ** 2; self.effort = torch.zeros(A, D, device=dev); self.q = torch.zeros(A, D, device=dev); self.q0 = self.q.clone(); self.X = v.get_link_transforms().clone(); self.real = (torch.arange(v.max_links)[None] < torch.tensor([v.get_metatype(a).link_count for a in range(A)])[:, None]).to(dev); self.Kd = self.K.to(dev)

    def _yields(self, meta):
        """(articulation, joint indices, range) of the stalk joints that bend for good."""
        for a, path in enumerate(self.view.prim_paths):
            e, p, n = self.env_re.match(path).groups(); art, dof, *_ = meta[self.asset_of[int(e)], int(p), n]; prm = OPM.CROPS[self.variants[self.asset_of[int(e)]][int(p)].meta["crop"]]
            for b, ids in zip(art["bodies"], dof):
                r = getattr(prm.get(b["cls"]) or prm["ripe_fruit" if b["role"] == "flower" else "leaf"], "m_yield", None)
                if r and ids and (b["role"] in ("stalk", "pedicel", "flower") or b["role"] == "fruit" and b["joint"] != "fixed"):      # calyx joint and foot of a branch are the two halves of the same wire
                    yield a, ids, r

    def _recoil(self, e, u, bs, dof, f, inside):
        """Load that the weight of the unit puts on the joints between it and the crown; it is taken off them when the unit has gone."""
        from scipy.spatial.transform import Rotation as Ro
        R = lambda b: Ro.from_quat([*b["q"][1:], b["q"][0]]).as_matrix(); m = np.array([bs[i]["mass"] for i in inside]); c = np.array([np.array(bs[i]["p"]) + R(bs[i]) @ bs[i]["com"] for i in inside]); j = bs[f]["parent"]
        while j > 0:
            if bs[j]["joint"] in ("ball", "bend"):
                t = (R(bs[j]) @ JOINT_R).T @ np.cross(c - bs[j]["p"], np.outer(m, [0, 0, -G])).sum(0)
                for i, d in enumerate(dof[j]):
                    self.recoil[e, u, d] = float(t[i])
            j = bs[j]["parent"]

    def _strain_table(self, where, meta):
        """Bending joints of every stalk with radius / (length that the joint stands for): joint angle times this = strain of the outer fibre."""
        T = {}
        for (e, p, n), a in where.items():
            art, dof, *_ = meta[self.asset_of[e], p, n]
            if (self.asset_of[e], p, n) not in T:
                st = [i for i, b in enumerate(art["bodies"]) if b["role"] == "stalk"]; T[self.asset_of[e], p, n] = [(dof[i][:2], art["bodies"][i]["r"] / max(.5 * art["bodies"][i]["len"] + (.5 * art["bodies"][j]["len"] if j >= 0 and art["bodies"][j]["role"] == "stalk" else 0), .004)) for i in st for j in [art["bodies"][i]["parent"]]]
        n = max(len(v) for v in T.values()); self.fd = torch.zeros(self.A, n, 2, dtype=torch.long); self.fc = torch.zeros(self.A, n)
        for (e, p, nm), a in where.items():
            for i, (d, c) in enumerate(T[self.asset_of[e], p, nm]):
                self.fd[a, i] = torch.tensor(d); self.fc[a, i] = c
        self.fd, self.fc = self.fd.to(self.device), self.fc.to(self.device)

    @property
    def strain(self):
        """Largest bending strain of the outer fibre along the stalk of each unit (E, U), relative to the drawn shape."""
        return self._strain(self.q - self.qd)

    @property
    def set_strain(self):
        """The part of `strain` that stays when everything is let go (wires that were bent for good), (E, U)."""
        return self._strain(self.q0 - self.qd)

    def _strain(self, q):
        s = (q[self.all[:, None, None], self.fd].norm(dim=-1) * self.fc).amax(1); return s[self.ua] * self.valid

    def watch_contacts(self, hands=()):
        """Contact forces on the fresh leaves (tool, other petioles, bed). Call once after creation; read them with leaf_contact(). hands: patterns of the hand
        bodies (one per environment, e.g. "/World/envs/env_*/Robot/finger_l"), whose forces are measured one by one: the net force on a petiole between two fingers is zero."""
        mixed = len(self.variants) > 1; n = {}
        for e, v in enumerate(self.asset_of if mixed else ["*"]):                # every hand pattern has to match as many bodies as the leaf pattern: with different plants one entry per environment
            for i, p in enumerate(self.variants[v if mixed else 0]):
                n.update({f"{self.env_ns.format(e if mixed else '*')}/plant_{i}/{a['name']}/{b['name']}": [h.replace("env_*", f"env_{e}") if mixed else h for h in hands] for a in p.organs if a["cls"] == "leaf" for b in a["bodies"] if b["role"] in ("stalk", "blade")})
        self.cview = self.sim_view.create_rigid_contact_view(list(n), list(n.values())) if hands else self.sim_view.create_rigid_contact_view(list(n)); self.pairs = len(hands); u = {}
        for e in range(self.E):
            for k, nm in enumerate(self.unit_names[e]):
                if nm:
                    u[e, int(self.unit_plant[e, k]), nm] = k
        r = [self.env_re.match(p).groups() for p in self.cview.sensor_paths]; self.cidx = torch.tensor([int(e) * self.U + u[int(e), int(p), n] for e, p, n in r], device=self.device)

    def leaf_contact(self):
        """Contact force on each fresh leaf (E, U) in N, over the last physics step: the largest net force on one of its links or, if larger, the force with which a
        single hand body presses on the leaf (all links together, because a pad often lies across a joint of the petiole)."""
        n = self.E * self.U; f = self.cview.get_net_contact_forces(self.dt).norm(dim=-1); out = torch.zeros(n, device=self.device).scatter_reduce(0, self.cidx, f, "amax")
        if self.pairs:
            m = self.cview.get_contact_force_matrix(self.dt).view(len(f), self.pairs, 3); out = torch.maximum(out, torch.zeros(n, self.pairs, 3, device=self.device).index_add_(0, self.cidx, m).norm(dim=-1).amax(1))
        return out.view(self.E, self.U)

    @staticmethod
    def _local(b, p):
        from pxr import Gf
        q = Gf.Rotation(Gf.Quatd(*b["q"])).GetInverse(); return list(q.TransformDir(Gf.Vec3d(*[float(x - y) for x, y in zip(p, b["p"])])))

    # ---- simulation ----------------------------------------------------------------------------------
    def _push_props(self, arts):
        """Stiffness, damping and armature go through the CPU; only called at a reset or when something comes off."""
        i = arts.cpu(); self.view.set_dof_stiffnesses(self.K, i); self.view.set_dof_dampings(self.C, i); self.view.set_dof_armatures(self.Ar, i); self.Kd = self.K.to(self.device)

    def pre_step(self):
        """Rest shape: constant joint efforts (gravity load of the drawn shape plus the shape of this episode)."""
        self.view.set_dof_actuation_forces(self.effort, self.all)

    def update(self):
        """Read the state, compute the attachment loads, let go of everything over its limit. Call once after every physics step."""
        self.q = self.view.get_dof_positions(); self._X = None; q = self.q[self.ua[..., None], self.ud]; self.load = self.load + (self.view.get_link_incoming_joint_force()[self.ua, self.uz] - self.load) * self.dt / (self.cfg.load_tau + self.dt); load = self.load          # what the plant does to the organ (force, moment), frame of the attachment (x = along the stalk)
        live = self.valid & ~self.detached; self.force = load[..., :3] * live[..., None]; self.moment = load[..., 3:] * live[..., None]; self.bend = q[..., 3:5].norm(dim=-1) * live
        F = torch.sqrt((-self.force[..., 0]).clamp(min=0) ** 2 + (self.force[..., 1:] ** 2).sum(-1)); M = self.moment[..., 1:].norm(dim=-1); p = self.par; lim = p["f_pull"] * (1 - (1 - p["bend_ratio"]) * (self.bend / self.bend_full).clamp(max=1)); self.util = torch.sqrt((F / lim) ** 2 + (M / p["m_peel"]) ** 2)
        if self.my is not None:                                                  # wire: what goes beyond the yield moment moves the rest angle, not for organs that have come off (their efforts are off)
            x = self.Kd * self.q - self.effort; o = x * (1 - self.my / self._size(x).clamp(min=1e-9)).clamp(min=0) * (self.age > .1 / self.dt)[self.a_env, None]; gone = torch.zeros(self.A, self.D, dtype=torch.long, device=self.device).index_add_(0, self.ua[self.detached], self.sub[self.detached].long()) > 0; o = torch.where(gone | (self.Kd <= 0), 0.0, o); self.effort = self.effort + o; self.q0 = self.q0 + o / self.Kd.clamp(min=1e-9)
        self.age += 1; left = self.cfg.settle / self.dt - self.age; calm = (left < 0)[:, None]; self.rest_util = torch.where((left[:, None] >= 0) & (left[:, None] < .2 / self.dt), torch.maximum(self.rest_util, self.util), self.rest_util); now = (left < 0) & (left >= -1)
        if now.any():                                                           # what hangs there after settling holds: fruits that push each other apart in this random shape would come off without being touched
            f = torch.where(now[:, None], (self.cfg.reserve * self.rest_util).clamp(min=1), 1.0); self.util = self.util / f
            for k in ("f_pull", "m_peel"):
                self.par[k] = self.par[k] * f
        self.max_util = torch.maximum(self.max_util, self.util * calm); self.cnt = torch.where((self.util >= 1) & calm, self.cnt + 1, 0); hit = live & (self.cnt >= self.cfg.hold_steps); self.just = hit
        if hit.any():
            self.release(hit)

    def _size(self, x):
        """Norm of x (articulations, DOFs) over the DOFs of each joint."""
        return torch.zeros_like(x).scatter_add_(1, self.jf, x * x).sqrt().gather(1, self.jf)

    def release(self, mask):
        """Switch the attachment of the marked units (E, U) off: they are free bodies from the next step on. No constant effort acts on anything that is off, also
        not when a fruit leaves a truss that came off before it."""
        self.peak_force[mask], self.peak_moment[mask] = self.force[mask], self.moment[mask]; self.detached |= mask; a, d = self.ua[mask], self.ud[mask]; ac, dc = a.cpu()[:, None], d.cpu(); self.K[ac, dc] = 0; self.C[ac, dc] = 0; self.Ar[ac, dc] = 0; off = self.detached; gone = torch.zeros(self.A, self.D, dtype=torch.long, device=self.device).index_add_(0, self.ua[off], self.sub[off].long()); self.effort = torch.where(gone > 0, 0.0, self.effort + torch.zeros_like(self.effort).index_add_(0, a, self.recoil[mask]) * (1 - self.cfg.springback)); self._push_props(torch.unique(a))

    def cut(self, a0, b0, a1, b1, force=15.0, tol=0.001, min_angle=0.35):
        """Blade edge a-b (E, 3) in world coordinates at the last and at the current step. Every stalk that the swept edge touches is cut when
        `force` (N, float or (E,)) reaches its cutting force and the edge is not parallel to it. Returns the units cut now (E, U)."""
        L = self.links(self.sl); p = L[..., :3]; q = p + quat_rot(L[..., 3:], torch.stack([self.sv[..., 0], *[torch.zeros_like(self.sv[..., 0])] * 2], -1)); best = torch.full_like(p[..., 0], 1e9); par = torch.zeros_like(best)
        for w in torch.linspace(0, 1, 6).tolist():
            a, b = (a0 + (a1 - a0) * w)[:, None, None], (b0 + (b1 - b0) * w)[:, None, None]; d, t = seg_seg(a.expand_as(p), b.expand_as(p), p, q); par = torch.where(d < best, t, par); best = torch.minimum(best, d)
        n = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-9); ang = torch.cross(n(b1 - a1)[:, None, None].expand_as(p), n(q - p), dim=-1).norm(dim=-1); hit = self.sm & (best < self.sv[..., 1] + tol) & (ang > min_angle); f = torch.as_tensor(force, device=self.device).expand(self.E)[:, None]; mask = hit.any(-1) & self.valid & ~self.detached & (f >= self.par["f_cut"])
        if mask.any():
            s = self.sv[..., 2] + par * self.sv[..., 0]; s = torch.where(hit, s, 1e9).min(-1).values; self.cut_s = torch.where(mask, s, self.cut_s); self.was_cut |= mask; self.release(mask)
        return mask

    # ---- state -----------------------------------------------------------------------------------------
    @property
    def X(self):
        """Link poses (articulations, links, x y z qx qy qz qw), read from the simulator on demand once per step."""
        if self._X is None:
            self._X = self.view.get_link_transforms()
        return self._X

    @X.setter
    def X(self, v):
        self._X = v

    def links(self, idx):
        """World poses (x y z, qx qy qz qw) of link indices with leading shape (E, U)."""
        a = self.ua.reshape(self.E, self.U, *[1] * (idx.dim() - 2)).expand_as(idx); return self.X[a, idx]

    @property
    def base_pose(self):
        """Attachment end of the organ."""
        return self.links(self.ul)

    @property
    def anchor_pos(self):
        """Point of the plant where the unit is (was) attached; for a fruit the end of its pedicel."""
        P = self.links(self.up); return P[..., :3] + quat_rot(P[..., 3:], self.poff)

    @property
    def grasp_pose(self):
        G = self.links(self.ug); return torch.cat([G[..., :3] + quat_rot(G[..., 3:], self.goff), G[..., 3:]], -1)

    @property
    def tip_pos(self):
        """Free end of the last stalk piece (for a fruit: its attachment)."""
        n = (self.sm.sum(-1) - 1).clamp(min=0)[..., None]; L = self.links(self.sl.gather(-1, n))[..., 0, :]; v = torch.zeros_like(L[..., :3]); v[..., 0] = self.sv[..., 0].gather(-1, n)[..., 0]; return L[..., :3] + quat_rot(L[..., 3:], v)

    def find(self, cls, env=0):
        return [u for u in range(self.U) if self.unit_cls[env][u] in ((cls,) if isinstance(cls, str) else cls)]

    def class_mask(self, *cls):
        return torch.tensor([[c in cls for c in r] for r in self.unit_cls], device=self.device) & self.valid

    # ---- reset ------------------------------------------------------------------------------------------
    def reset(self, env_ids=None, generator=None):
        dev, c = self.device, self.cfg; ids = torch.arange(self.E, device=dev) if env_ids is None else torch.as_tensor(env_ids, device=dev, dtype=torch.long); em = torch.zeros(self.E, dtype=torch.bool, device=dev); em[ids] = True; am = em[self.a_env]; arts = self.all[am]; r = lambda *s: torch.rand(*s, device=dev, generator=generator)
        for k, x in self.lim.items():
            new = x[..., 0] + (x[..., 2] - x[..., 0]) * r(self.E, self.U) if c.randomize else x[..., 1]; new = torch.where(torch.isfinite(x[..., 1]), new, x[..., 1]); new = torch.maximum(new, c.reserve * self.rest_load[..., 0 if k == "f_pull" else 1]) if k in ("f_pull", "m_peel") else new; self.par[k] = torch.where(em[:, None], new, self.par[k])
        sc = torch.ones(self.A, 1, device=dev); jit = torch.zeros(self.A, self.D, device=dev); dp = torch.zeros(self.E, self.P, 3, device=dev); yaw = torch.zeros(self.E, self.P, device=dev)
        if c.randomize:
            lo, hi = c.stiffness_range; sc = lo * (hi / lo) ** r(self.A, 1); jit = (2 * r(self.A, self.D) - 1) * c.shape_jitter * self.jit; dp[..., :2] = (2 * r(self.E, self.P, 2) - 1) * c.plant_jitter[0]; yaw = (2 * r(self.E, self.P) - 1) * c.plant_jitter[1]
        if self.my is not None:
            y = self.my_lim; new = y[..., 0] + (y[..., 2] - y[..., 0]) * r(self.A, 1) if c.randomize else y[..., 1]; hold = HOLD[0] + (HOLD[2] - HOLD[0]) * r(self.A, 1) if c.randomize else HOLD[1]; self.my = torch.where(am[:, None], torch.where(torch.isfinite(y[..., 1]), torch.maximum(new, hold * self._size(torch.where(self.lin, 0.0, self.grav))), y[..., 1]), self.my)
        amc, det, scc = am.cpu(), self.det, sc.cpu(); leaf_like = self.lin.cpu(); K = torch.where(leaf_like, self.K0, self.K0 * scc); Ar = c.alpha * K * self.dt ** 2; C = torch.where(leaf_like, 2 * c.zeta * torch.sqrt(K * Ar), self.beta * K)
        self.K[amc], self.C[amc], self.Ar[amc] = K[amc], C[amc], Ar[amc]; Kd = K.to(dev); eff = torch.where(self.lin, 0.0, -self.grav) + Kd * jit; self.effort = torch.where(am[:, None], eff, self.effort); self._push_props(arts)
        h = .5 * yaw; qy = torch.stack([0 * h, 0 * h, torch.sin(h), torch.cos(h)], -1); mv = lambda X, e, p: torch.cat([self.origin0[e, p] + dp[e, p] + quat_rot(qy[e, p], X[:, :3] - self.origin0[e, p]), quat_mul(qy[e, p], X[:, 3:])], -1)
        self.view.set_root_transforms(mv(self.root0, self.a_env, self.a_plant), arts); q = torch.where(am[:, None], jit, self.q); self.view.set_dof_positions(q, arts); self.view.set_dof_velocities(torch.zeros_like(q), arts); ri = torch.arange(self.rest.count, device=dev)[em[self.r_env]]; R = mv(self.rest0, self.r_env, self.r_plant); self.rest.set_transforms(R, ri)
        self.age[ids] = 0
        for t, v in ((self.detached, False), (self.was_cut, False), (self.just, False), (self.cnt, 0), (self.max_util, 0.0), (self.rest_util, 0.0), (self.cut_s, -1.0), (self.peak_force, 0.0), (self.peak_moment, 0.0), (self.load, 0.0), (self.force, 0.0), (self.moment, 0.0), (self.bend, 0.0), (self.util, 0.0)):
            t[ids] = v
        self.q = q.clone(); self.q0 = torch.where(am[:, None], jit, self.q0); self.qd = torch.where(am[:, None], jit, self.qd)
