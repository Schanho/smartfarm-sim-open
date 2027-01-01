"""Whole strawberry plant on an elevated bed as separable organs.

Plant frame: origin = crown base on the substrate surface, X along the bed, aisle at -Y, Z up.
Gutter profile (plant frame): lip crest at y = -LIP_Y, z = LIP_Z; outside wall below it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import strawberry_fruit as SF, strawberry_organs as SO
from .meshkit import Mesh, bezier, curve_noise, frame_from_z, grid_faces, merge, rot, tube, unit

LIP_Y, LIP_Z = 0.052, 0.020

# Where old leaves sit (shares and ranges: docs/research_strawberry_canopy.md, section 4). az: angle from the aisle direction (rad, both signs), elev: start
# angle from vertical, length of the petiole (m), k: how fast it sinks (rad/m), tilt: blade below horizontal, scale of the blade, dead: share of completely dry
# ones. "lip" is open to view, "under" partly; the others are covered by fresh leaves, which must be parted or held in a bunch first.
OLD_PLACE = {
    "lip":     dict(p=.24, az=(0.0, .90), elev=(1.10, 1.40), length=(.110, .160), k=(11, 19), tilt=None, scale=(.80, 1.05), dead=.18),        # over the gutter lip, in front of the wall
    "under":   dict(p=.18, az=(0.0, 1.10), elev=(1.30, 1.50), length=(.060, .100), k=(6, 14), tilt=(0.0, .50), scale=(.70, 1.0), dead=.35),    # on the substrate, aisle side, below the canopy
    "middle":  dict(p=.22, az=(0.0, 3.14), elev=(.60, 1.05), length=(.085, .135), k=(2, 7), tilt=(.30, 1.20), scale=(.78, 1.05), dead=.10),    # between the petioles, under the fresh blades
    "high":    dict(p=.08, az=(0.0, 3.14), elev=(.30, .60), length=(.120, .170), k=(2, 5), tilt=(.20, .90), scale=(.78, 1.05), dead=.03),      # yellowing leaf still held up among the fresh ones
    "between": dict(p=.17, az=(1.20, 2.00), elev=(.90, 1.30), length=(.085, .130), k=(4, 12), tilt=(.20, 1.0), scale=(.78, 1.05), dead=.14),   # towards the neighbour plant
    "inner":   dict(p=.11, az=(2.44, 3.14), elev=(.80, 1.30), length=(.075, .125), k=(4, 12), tilt=(.20, 1.0), scale=(.78, 1.05), dead=.20)}   # towards the bed centre

# Fruit load (docs/research_strawberry_fruitload.md, section 6). n, sd: flowers left per truss; period: days between trusses; dt: days between flowers of a truss;
# since: days since this bed was picked, as (share, low, high). "normal" is the default: a well loaded house, a little less than the first version of the scene.
# "commercial" is what thinned Korean beds carry on a normal day (few red fruits); "heavy" is a pick-your-own house just before opening.
CROP = {"commercial": dict(n=4.8, sd=1.2, period=32., dt=2.6, since=((.35, 0, 1), (.65, 1, 3.5))),
        "normal":     dict(n=6.5, sd=1.6, period=26., dt=2.3, since=((.12, 0, 2), (.40, 4, 10), (.48, 9, 16))),
        "heavy":      dict(n=8.0, sd=1.8, period=24., dt=2.0, since=((.10, 0, 1), (.40, 4, 10), (.50, 10, 16)))}

# Condition of a plant: number of leaves, blade size, old leaves (mean of the draw), petiole stubs, fresh leaves over the lip, runners
STATE = {"normal":  dict(nl=(13, 18), size=(.80, 1.06), old=((0, 1, 2, 3, 4), (.12, .30, .32, .18, .08)), stubs=(0, 5), spill=((0, 1, 2), (.38, .44, .18)), run=.33, crop="normal"),
         "messy":   dict(nl=(15, 20), size=(.82, 1.08), old=((3, 4, 5), (.45, .40, .15)), stubs=(0, 3), spill=((0, 1, 2), (.20, .50, .30)), run=.6, crop="normal"),       # before the leaf work
         "cleaned": dict(nl=(10, 13), size=(.82, 1.04), old=((0, 1), (.7, .3)), stubs=(3, 7), spill=((0, 1), (.7, .3)), run=0., crop="normal"),                         # after the leaf work
         "weak":    dict(nl=(7, 10), size=(.60, .82), old=((0, 1, 2), (.3, .4, .3)), stubs=(0, 4), spill=((0, 1), (.8, .2)), run=.1, crop="commercial")}


@dataclass
class Organ:
    name: str
    cls: str                                  # class label of the organ as a whole
    meshes: list                              # Mesh in the plant frame
    base: np.ndarray                          # attachment point
    axis: np.ndarray                          # growth direction at the attachment
    removable: bool = False
    work: dict = field(default_factory=dict)  # detach point, grasp point, diameter, length, mass ...
    path: np.ndarray | None = None            # centre line of the stalk (for physics chains)


def march(p0, d0, length, k, rng, n=40, lip=True, r=0.002, wander=0.35, drop_side=0.0):
    """Stalk under gravity: the direction turns towards -Z with rate k (rad/m); it rests on the gutter lip, then hangs in front."""
    ds = length / (n - 1); P = [np.asarray(p0, float)]; d = unit(np.asarray(d0, float)); w = np.stack([curve_noise(n, 3, rng) for _ in range(3)], 1) * wander
    for i in range(1, n):
        ang = np.arccos(np.clip(-d[2], -1, 1)); g = np.array([drop_side, 0, -1.0]); t = g - d * g.dot(d)
        d = unit(d + (unit(t) * min(k * ds, ang) if np.linalg.norm(t) > 1e-6 else 0) + w[i] * ds * 3)
        q = P[-1] + d * ds
        if lip:
            y, z = q[1], q[2]; crest = LIP_Z + 0.003 + r
            if y > -LIP_Y - 0.008:                                                         # substrate, rising towards the crest of the lip
                a = np.clip((-y - 0.014) / (LIP_Y - 0.018), 0, 1); a = a * a * (3 - 2 * a); lo = 0.004 + r + (crest - 0.004 - r) * a
                if z < lo:
                    out_ = np.array([d[0], min(d[1], -0.35) if y < -0.02 else d[1], 0.0]); q[2] = lo; d = unit(out_ + np.array([0, 0, 0.45 * np.linalg.norm(out_) if 0.05 < a < 0.95 else 0.02]))
            elif z < crest and y > -LIP_Y - 0.012 - r:
                q[1] = -LIP_Y - 0.012 - r
        P.append(q)
    P = np.array(P)
    for _ in range(4):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    return P


WALL = LIP_Y + .0125                                                                        # outer face of the gutter wall is at y = -WALL


def drape(ms):
    """Blade against the gutter. A blade lies on one side of the wall (the side of its centre); what crosses the wall goes over the crest of the lip instead of
    through the wall. Nothing goes below the substrate. Returns the share of vertices that moved by more than 8 mm, + .15 when a triangle
    got stretched (used to redraw bad poses)."""
    far = n = 0; long_ = False
    for m in ms:
        if not m.mat.startswith("leaf:"):                                                  # the petiole was led over the lip by march()
            continue
        v = m.v; o = v.copy(); y, z = o[:, 1], o[:, 2]; inn = -LIP_Y + .004; below = z < LIP_Z + .002; top = LIP_Z - .012
        if y.mean() < -LIP_Y - .004:                                                       # hangs or lies outside: low parts go to the outer face, parts near the crest onto it
            out_ = below & (y > -WALL) & (z < np.where(y < inn, top, -.005)); v[out_, 1] = -WALL - .0030 * ((z[out_] > -.072) & (z[out_] < -.045)); v[below & ~out_ & (y > -WALL), 2] = LIP_Z + .002
        else:
            deep = below & (y < inn) & (y > -LIP_Y - .003) & (z < top); v[deep, 1] = inn; v[below & ~deep & (y < inn), 2] = LIP_Z + .002; low = (v[:, 1] >= inn) & (v[:, 2] < .004); v[low, 2] = .004
        far += int((np.linalg.norm(v - o, axis=1) > .008).sum()); n += len(v); t = m.tris(); e = lambda q: np.linalg.norm(q[t[:, 0]] - q[t[:, 1]], axis=1).max(); long_ |= bool(e(v) > max(.025, 1.35 * e(o)))
    return far / max(n, 1) + .15 * long_


def keep_off(ms):
    """Hanging parts (bracts, sepals, pedicels, leaves of a runner) stay in front of the wall."""
    for m in ms:
        if m.v[:, 1].mean() < -LIP_Y:
            q = (m.v[:, 1] > -WALL) & (m.v[:, 2] < LIP_Z); m.v[q, 1] = -WALL - .0004 - .0030 * ((m.v[q, 2] > -.072) & (m.v[q, 2] < -.045))        # the wall has a bead at this height
    return ms


def resample(P, n):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); u = np.linspace(0, s[-1], n); return np.stack([np.interp(u, s, P[:, k]) for k in range(3)], 1)


def crown(rng, lod=0):
    r = rng.uniform(0.0075, 0.0105); h = rng.uniform(0.018, 0.030); P = bezier([0, 0, -0.012], [0, 0, 0.004], [0.002, -0.002, h * 0.6], [0.003, -0.004, h], 14)
    f = lambda th, s: 1 + 0.10 * np.cos(5 * th + s * 90) + 0.06 * np.sin(11 * th - s * 200)
    out = [tube(P, r * np.array([.8, .95, 1, 1.05, 1.08, 1.08, 1.05, 1.0, .95, .9, .82, .72, .6, .45]), 22 if lod == 0 else 10, "crown", f)]
    for i in range(12 if lod == 0 else 7):                                              # papery stipules sheathing the crown
        a = i * 2.3998; z = h * rng.uniform(0.0, 0.8); m = SF.blade(rng.uniform(0.018, 0.030), rng.uniform(0.009, 0.014), a=.35, b=.75, nl=12 if lod == 0 else 6, nw=7 if lod == 0 else 4, curl=(rng.uniform(-.1, .4), rng.uniform(-.9, .3)), fold=-0.55, twist=rng.normal(0, .25), rng=rng, base_w=.8)
        m.mat = "stipule" if rng.random() < 0.7 else "stipule_green"; A = rot([0, 0, 1], a) @ rot([1, 0, 0], rng.uniform(1.15, 1.5)); out.append(m.transform(R=A, t=[r * 0.92 * -np.sin(a), r * 0.92 * np.cos(a), z]))
    return Organ("crown", "crown", out, np.zeros(3), np.array([0, 0, 1.0])), h


def leaf_organ(bank, rng, i, age, az, elev, length, h, scale, lod, tilt=None, k=None, place=None, roll=.22):
    """elev: start angle from vertical (rad). az = 0 points to the aisle (-Y)."""
    d0 = np.array([np.sin(az) * np.sin(elev), -np.cos(az) * np.sin(elev), np.cos(elev)]); p0 = np.array([0.003 + d0[0] * 0.006, -0.003 + d0[1] * 0.006, h * (0.3 if age in ("old", "dead") else 0.75)])
    k = k if k is not None else {"young": 1.0, "mature": rng.uniform(1.5, 5.5), "old": rng.uniform(11, 19), "dead": rng.uniform(16, 30)}[age]
    P = march(p0, d0, length, k, rng, 40, True, 0.002, 0.30)
    if tilt is None:
        dv = unit(P[-1] - P[-5]); pitch = np.arcsin(np.clip(-dv[2], -1, 1))
        tilt = {"young": rng.uniform(-0.9, -0.2), "mature": np.clip(0.55 * pitch + rng.uniform(-0.1, 0.45) + (rng.uniform(.5, 1.1) if rng.random() < .36 else 0), -0.3, 1.45), "old": np.clip(pitch * 0.9 + rng.uniform(-0.1, 0.3), 0.2, 1.4), "dead": rng.uniform(0.9, 1.5)}[age]
    ms = SO.leaf(bank[age], int(rng.integers(1 << 30)), age, petiole=length, tilt=tilt, scale=scale, lod=lod, path=resample(P, 30 if lod == 0 else 12), roll=roll); q = np.concatenate([m.v for m in ms if m.mat.startswith("leaf:")]); out_ = q[:, 1] < -LIP_Y - .0125
    if age == "mature":
        shade = str(rng.choice(["", "@a", "@b", "@c", "@d"], p=[.40, .20, .15, .15, .10]))
        for m in ms:
            m.mat += shade if m.mat.startswith("leaf:mature") else ""
    clip = (float((out_ & (q[:, 2] < LIP_Z)).mean()), drape(ms))
    aged = age in ("old", "dead"); nm = f"{'old_leaf' if aged else 'leaf'}_{i:02d}"; r = np.linalg.norm(ms[0].v[:12] - ms[0].v[:12].mean(0), axis=1).mean()
    s = np.linspace(0, length, len(P)); g = P[int(np.searchsorted(s, min(0.035, length * 0.4)))]
    o = Organ(nm, "old_leaf" if aged else "leaf", ms, P[0], unit(P[2] - P[0]), aged, dict(detach=P[0].tolist(), grasp=g.tolist(), diameter=float(2.6e-3), length=float(length), mass=float(0.0022 * scale ** 2 + 0.0012 if not aged else 0.0012), stage=age, **(dict(place=place) if place else {})), P); o.clip = clip; return o


def fit(make, cost, lod, tries=24, good=.06):
    """make(t, lod) -> Organ; the first draw with a small cost (decided at LOD2, so that all levels of detail agree)."""
    C = []
    for t in range(tries):
        C.append(cost(make(t, 2).clip))
        if C[-1] < good:
            break
    return make(int(np.argmin(C)), lod)


def old_leaf(bank, seed, i, h, lod, place=None, dead=None, az=None):
    """One old leaf at a random (or given) place of OLD_PLACE. seed: tuple. Redrawn until the blade neither hangs through the wall nor lies in the substrate."""
    rng = np.random.default_rng([*seed, 0]); place = place or str(rng.choice(list(OLD_PLACE), p=np.array([c["p"] for c in OLD_PLACE.values()]) / sum(c["p"] for c in OLD_PLACE.values()))); c = OLD_PLACE[place]; dead = rng.random() < c["dead"] if dead is None else dead
    def make(t, lod):
        r = np.random.default_rng([*seed, 1 + t]); U = lambda q: r.uniform(*q); a = U(c["az"]) * r.choice([-1, 1]) if az is None else az + r.normal(0, .15)
        return leaf_organ(bank, r, i, "dead" if dead else "old", a, U(c["elev"]), U(c["length"]), h, U(c["scale"]) * (.82 if dead else 1), lod, None if c["tilt"] is None else U(c["tilt"]) + (.25 if dead else 0), U(c["k"]) * (1.4 if dead else 1), place)
    return fit(make, (lambda q: q[1] + .5 * max(0, .5 - q[0])) if place == "lip" else (lambda q: q[1] + .3 * q[0] * (place != "under")), lod)


def spill_leaf(bank, seed, i, h, lod, S=()):
    """Fresh leaf that hangs over the lip in front of the wall and the trusses, chosen so that no stalk or fruit (segments S) pierces it."""
    def make(t, lod):
        r = np.random.default_rng([*seed, 1 + t]); return leaf_organ(bank, r, i, "mature", r.uniform(-.9, .9), r.uniform(.95, 1.25), r.uniform(.13, .18), h, r.uniform(.80, 1.08), lod, k=r.uniform(6, 12), place="spill")
    C = []
    for t in range(24):
        o = make(t, 2); C.append(o.clip[1] + .5 * max(0, .5 - o.clip[0]) + .10 * crossings(S, blades([o])))
        if C[-1] < .06:
            break
    return make(int(np.argmin(C)), lod)


def stubs(rng, h, n):
    """What earlier leaf work leaves on the crown: short dry petiole stumps, each its own organ."""
    out = []
    for i in range(n):
        a = rng.uniform(0, 6.28); e = rng.uniform(.75, 1.45); L = rng.uniform(.009, .026); d = np.array([np.sin(a) * np.sin(e), -np.cos(a) * np.sin(e), np.cos(e)]); p = np.array([d[0] * .0068, d[1] * .0068, h * rng.uniform(.05, .40)]); r = rng.uniform(.0013, .0019); dry = rng.random() < .6
        c = bezier(p, p + d * L * .35, p + d * L * .7 + np.array([0, 0, rng.normal(0, .0015)]), p + d * L + np.array([rng.normal(0, .002), rng.normal(0, .002), rng.normal(-.001, .002)]), 9); c[:, 2] = np.maximum(c[:, 2], .003)
        rad = r * np.array([1.75, 1.45, 1.2, 1.05, 1, 1, .98, .95 if not dry else .70, .85 if not dry else .30]); m = [tube(c, rad, 10, "petiole_dead" if dry else "petiole_old", SO.ribbed(rng, .10 if dry else .05, 3))]
        if not dry:                                                                         # the last millimetres are brown on a fresh stump as well
            m.append(tube(c[-3:] + d * .0004, rad[-3:] * 1.06, 10, "petiole_dead", None))
        out.append(Organ(f"stub_{i}", "petiole_stub", m, p, d, False, dict(diameter=2 * r, length=float(L)), c))
    return out


def debris(bank, rng, n):
    """Pieces of dry leaflets on the substrate around the crown."""
    out = []
    for i in range(n):
        lf = bank["dead"][["terminal", "left", "right"][rng.integers(3)]][0]; m = lf.mesh(dict(seed=int(rng.integers(1e6)), fold=rng.uniform(.1, .6), cup=rng.uniform(0, 3), bend0=rng.uniform(-.2, .4), bend1=rng.uniform(0, 1.0), bendn=1, twist=rng.normal(0, .4), wave=.10, roll=rng.uniform(.3, 1.6), crumple=rng.uniform(.002, .005), pleat=1.4), 2)
        m = m.transform(R=rot([0, 0, 1], rng.uniform(0, 6.28)) @ rot([1, 0, 0], rng.normal(0, .25) + (np.pi if rng.random() < .4 else 0)), s=rng.uniform(.30, .62)); m.v[:, 2] -= m.v[:, 2].min(); a = rng.uniform(0, 6.28); q = rng.uniform(.022, .060); m = m.transform(t=[q * np.sin(a) * 1.2, float(np.clip(-q * np.cos(a), -.022, .07)), .0045]); m.mat = "leaf:" + lf.key; out.append(m)
    return [Organ("debris", "litter", out, np.zeros(3), np.array([0, 0, 1.0]))] if out else []


VIEWS = dict(aisle=(0, -.96, .28), high=(0, -.62, .78), top=(0, -.05, 1.0))              # directions from the plant towards the observer


def occlusion(organs, cell=.0025, tol=.004):
    """For every old leaf: share of its blade that is seen from the aisle, obliquely from above and from the top, and the fresh leaves that cover it.
    Own plant only (neighbours hide more). Written to work["visible"] and work["covered_by"]."""
    T = [o for o in organs if o.cls == "old_leaf"]
    if not T:
        return organs
    C = []; I = []; B = []
    for k, o in enumerate(organs):
        for m in o.meshes:
            if m.mat not in ("hair", "filament"):
                t = m.tris(); C.append(m.v[t].mean(1)); I.append(np.full(len(t), k)); B.append(np.full(len(t), m.mat.startswith("leaf:")))
    C, I, B = np.concatenate(C), np.concatenate(I), np.concatenate(B); idx = {id(o): k for k, o in enumerate(organs)}
    for o in T:
        o.work["visible"] = {}; o.work["covered_by"] = []
    for name, d in VIEWS.items():
        d = unit(np.array(d, float)); a = unit(np.cross([0, 0, 1.0], d)); b = np.cross(d, a); g = np.floor(np.stack([C @ a, C @ b], 1) / cell).astype(np.int64); g -= g.min(0); q = g[:, 0] * (g[:, 1].max() + 1) + g[:, 1]; dep = C @ d; order = np.lexsort((dep, q)); last = np.r_[q[order][1:] != q[order][:-1], True]; top = order[last]; u, inv = np.unique(q, return_inverse=True); front = top[inv]
        for o in T:
            k = idx[id(o)]; sel = (I == k) & B; cells, first = np.unique(q[sel], return_index=True); mine = np.nonzero(sel)[0][first]; f = front[mine]; seen = (I[f] == k) | (dep[f] - dep[mine] < tol); o.work["visible"][name] = round(float(seen.mean()), 3); who, cnt = np.unique(I[f][~seen], return_counts=True)
            o.work["covered_by"] += [organs[w].name for w, c in zip(who, cnt) if c > .04 * len(cells) and organs[w].cls == "leaf"]
    for o in T:
        o.work["covered_by"] = sorted(set(o.work["covered_by"]))
    return organs


def bracts(rng, p, d, lod, n=2, size=0.018):
    out = []; F = frame_from_z(d)
    for i in range(n):
        a = rng.uniform(0, 6.28) if i == 0 else a + np.pi * rng.uniform(.6, 1.4); L = size * rng.uniform(.6, 1.35)
        teeth = [(rng.uniform(.4, .85), rng.uniform(.12, .4)) for _ in range(3)] if rng.random() < .5 else None
        m = SF.blade(L, L * rng.uniform(.30, .5), nl=20 if lod == 0 else 7, nw=9 if lod == 0 else 4, teeth=teeth, curl=(rng.uniform(-.8, .4), rng.uniform(-2.6, 1.8)), fold=rng.uniform(.2, .7), twist=rng.normal(0, .6), rng=rng, base_w=.55); m.mat = "leaf:sepal" if rng.random() < .85 else "leaf:sepal_dry"
        out.append(m.transform(R=F @ rot([0, 0, 1], a) @ rot([1, 0, 0], rng.uniform(.5, 1.2)), t=np.asarray(p) + F @ rot([0, 0, 1], a) @ np.array([0, .0014, 0])))
    return out


def blades(organs):
    """Triangles (n, 3, 3) of all leaf blades."""
    T = [m.v[m.tris()] for o in organs for m in o.meshes if m.mat.startswith("leaf:") and o.cls in ("leaf", "old_leaf")]; return np.concatenate(T) if T else np.zeros((0, 3, 3))


def bones(organs):
    """Segments (n, 2, 3) of stalks, pedicels, runners and fruit bodies, for the test against blades. The first 35 mm at the crown are left out."""
    S = []
    for o in organs:
        if o.path is not None and o.cls not in ("leaf", "old_leaf", "petiole_stub"):
            P = resample(np.asarray(o.path), 24); P = P[np.linalg.norm(P, axis=1) > .035]; S += [np.stack([P[:-1], P[1:]], 1)] if len(P) > 1 else []
        if "center" in o.work:
            c = np.array(o.work["center"]); w = o.work["width"] * .42; h = o.work["length"] * .45; S.append(np.array([[c - d, c + d] for d in np.diag([w, w, h])]))
        elif o.cls in ("flower", "bud"):
            S.append(np.array([[o.base - d, o.base + d] for d in np.eye(3) * (.009 if o.cls == "flower" else .005)]))
    return np.concatenate(S) if S else np.zeros((0, 2, 3))


def crossings(S, T):
    """Number of segments that pass through at least one triangle (Moeller-Trumbore)."""
    if not len(S) or not len(T):
        return 0
    lo, hi = S.min((0, 1)) - .002, S.max((0, 1)) + .002; T = T[(T.max(1) > lo).all(1) & (T.min(1) < hi).all(1)]; n = 0; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    for a, b in S:
        d = b - a; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-14; f = np.where(ok, 1 / np.where(ok, det, 1), 0); s = a - T[:, 0]; u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1); n += bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).any())
    return n


def free_of(make, T, lod, tries=8):
    """make(t, lod) -> list of Organ; the first draw whose stalks and fruits do not pass through the blades T, otherwise the best one (decided at LOD2)."""
    C = []
    for t in range(tries if len(T) else 1):
        C.append(crossings(bones(make(t, 2)), T))
        if C[-1] == 0:
            break
    return make(int(np.argmin(C)), lod)


def crop_trusses(rng, crop):
    """Stage lists of the trusses of one plant, oldest first, from the age of each truss and the days since the last picking: [(age, [stage, ...]), ...]."""
    c = CROP[crop]; q = np.cumsum([x[0] for x in c["since"]]); k = c["since"][int(np.searchsorted(q, rng.random() * q[-1]))]; since = rng.uniform(k[1], k[2]); period = c["period"] * (1 + .12 * rng.normal()); age = rng.uniform(0, period) - 6; T = []
    while age < 83:
        t, out = 0.0, []
        for i in range(int(np.clip(round(rng.normal(c["n"], c["sd"])), 2, 10))):
            a = age - t + rng.normal(0, 1.2); t += rng.uniform(.6, 1.4) * c["dt"] * (1.5 if i == 0 else 1)
            if a > -9:
                out.append("bud" if a < 0 else "flower" if a < 4 else "green" if a < 22 else "white" if a < 33 else "pink" if a < 35.5 else "turning" if a < 38.5 else ("deep" if rng.random() < .08 else "ripe") if a < 38.5 + since else "picked")
        if out and set(out) != {"picked"}:
            T.append((age, out))
        age += period
    return T[::-1]


def truss(fruits, rng, idx, az, h, lod, stages, length=None, wall_y=None):
    """Hanging fruit truss. fruits: dict stage -> list of (key, Fruit); stages: one entry per flower, oldest first ("picked" = bare pedicel). Returns the stalk
    organ and the fruit / flower organs."""
    young = not (set(stages) - {"bud", "flower", "green"}) and stages.count("green") <= 2
    out = []; L = length or (rng.uniform(.085, .14) if young else rng.uniform(0.12, 0.235)); e = rng.uniform(.25, .8) if young else rng.uniform(0.5, 0.95); d0 = np.array([np.sin(az) * np.sin(e), -np.cos(az) * np.sin(e), np.cos(e)])
    P = march([0.003, -0.006, h * 0.6], d0, L, rng.uniform(5, 12) if young else rng.uniform(13, 20), rng, 44, True, 0.0025, 0.45); r0 = rng.uniform(0.0019, 0.0027)
    side = 16 if lod == 0 else 8; rad = r0 * np.interp(np.linspace(0, 1, 44), [0, .08, 1], [1.35, 1.05, .92]); node = P[-1]; dn = unit(P[-1] - P[-4])
    hr = np.random.default_rng(int(rng.integers(1 << 30)))                              # hairs exist at LOD0 only: own generator, so that all LODs have the same pose
    stalk = [tube(P if lod == 0 else resample(P, 18), rad if lod == 0 else np.interp(np.linspace(0, 1, 18), np.linspace(0, 1, 44), rad), side, "peduncle", SO.ribbed(rng, .06, 4))]
    if lod == 0:
        stalk.append(SO.tube_hairs(P, rad, hr, 26000, .0010))
    stalk += bracts(rng, node, dn, lod, int(rng.integers(2, 4)), .019)
    n = len(stages); wall = -(LIP_Y + 0.012) if wall_y is None else wall_y
    # nodes: main node (primary), then two secondary nodes that carry the rest
    sec = []
    for sg in (1, -1):
        ln = rng.uniform(.018, .050) if young else rng.uniform(.016, .090); q = node + np.array([sg * rng.uniform(.12, .55), -rng.uniform(.05, .45), rng.uniform(-.6, .5) if young else -rng.uniform(.5, 1.0)]) * ln; q[1] = q[1] if young or q[1] < wall - .003 else wall - .003; c = bezier(node, node + dn * ln * .35, q + np.array([0, 0, ln * .3]), q, 14)
        stalk.append(tube(c, np.linspace(r0 * .80, r0 * .66, 14), side - 4, "peduncle", SO.ribbed(rng, .05, 4))); stalk += bracts(rng, q, unit(c[-1] - c[-3]), lod, 2, .013)
        if lod == 0:
            stalk.append(SO.tube_hairs(c, np.full(14, r0 * .72), hr, 24000, .0009))
        sec.append((q, unit(c[-1] - c[-3])))
    items = []
    for i, st in enumerate(stages):                                                     # primary first: oldest and biggest
        nd, dd = (node, dn) if i == 0 else sec[(i + 1) % 2]
        ln = rng.uniform(.030, .100) * (1.0 if i < 5 else .75) * (.6 if young else 1); a = rng.uniform(0, 2 * np.pi); ln = max(.022, ln - rng.uniform(.005, .020)) if st == "picked" else ln
        end = nd + np.array([np.cos(a) * ln * .42, -abs(np.sin(a)) * ln * .40, -ln * rng.uniform(.70, .95)]); items.append([st, nd, dd, ln, end])
    rads = {"ripe": .0185, "deep": .0185, "turning": .0175, "pink": .0165, "white": .0150, "green": .0105, "flower": .0150, "bud": .0065, "picked": .0035}; lens = {"ripe": .042, "deep": .042, "turning": .039, "pink": .036, "white": .033, "green": .021, "flower": .004, "bud": .008, "picked": .002}
    E = np.array([it[4] for it in items]); R = np.array([rads[it[0]] for it in items]); H = np.array([lens[it[0]] for it in items]); gap = np.where(rng.random((n, n)) < .4, 1.08, rng.uniform(1.15, 1.35, (n, n)))
    for _ in range(260):                                                                # push bodies apart (capsules along Z), keep them off the wall
        for a in range(n):
            for b in range(a + 1, n):
                dz = max(0.0, max(E[a, 2] - H[a] + R[a], E[b, 2] - H[b] + R[b]) - min(E[a, 2] - R[a] * .7, E[b, 2] - R[b] * .7)); dxy = E[a, :2] - E[b, :2]; dist = np.sqrt(dxy @ dxy + dz * dz) + 1e-9; m = (R[a] + R[b]) * gap[a, b] - dist
                if m > 0:
                    sz = np.sign(E[a, 2] - E[b, 2] + 1e-6); u = np.array([*dxy / max(np.linalg.norm(dxy), 1e-4), 1.6 * sz]) / 1.6; E[a] += u * m * .26; E[b] -= u * m * .26
        if young:                                                                       # flowers stay on or above the lip
            up_ = E[:, 1] > wall - R; E[up_, 2] = np.maximum(E[up_, 2], LIP_Z + .4 * R[up_] + .004)
        else:
            E[:, 1] = np.minimum(E[:, 1], wall - R * .95)
    for j, (st, nd, dd, ln, _) in enumerate(items):
        end = E[j]; up = np.array([rng.normal(0, .12), rng.normal(0, .12), 1.0]); dist = np.linalg.norm(end - nd)
        if st in ("flower", "bud"):
            up = unit(np.array([rng.normal(0, .5), -rng.uniform(.4, 1.2), rng.uniform(.1, .8)])); c = bezier(nd, nd + dd * dist * .4, end - up * dist * .35, end, 18)
        else:
            c = bezier(nd, nd + (dd + np.array([0, 0, .1])) * dist * .45, end + up * dist * .40, end, 20)
        rp = rng.uniform(.0008, .0011) * (1 if st not in ("flower", "bud", "green") else .82); rr = rp * np.interp(np.linspace(0, 1, len(c)), [0, .08, .85, 1], [1.35, 1.05, 1.0, 1.35])
        ped = [tube(c, rr, 11 if lod == 0 else 6, "peduncle", SO.ribbed(rng, .04, 3))]
        if lod == 0:
            ped.append(SO.tube_hairs(c, rr, hr, 26000, .0008))
        stalk += ped; T = unit(c[-1] - c[-3])
        if st == "picked":                                                                 # snapped at the abscission zone: a dry brown tip, no calyx
            stalk.append(tube(np.stack([c[-4], c[-2], end, end + T * .0022]), rp * np.array([1.06, 1.25, 1.35, .7]), 8, "petiole_dead", None)); continue
        if st == "flower" or st == "bud":
            ms = SF.flower(int(rng.integers(1 << 30)), rng.uniform(.0115, .0145), lod, aged=rng.random() < .3) if st == "flower" else SF.bud(int(rng.integers(1 << 30)), rng.uniform(.0034, .0048), lod)
            F = frame_from_z(T); [m.transform(R=F, t=end) for m in ms]; out.append(Organ(f"{st}_{idx}{j:02d}", st, ms, end, T, True, dict(detach=end.tolist(), diameter=2 * rp, mass=.0006), c)); continue
        key, fr = fruits[st][rng.integers(len(fruits[st]))]; F = frame_from_z(-T) @ rot([0, 0, 1], rng.uniform(0, 6.28)); sc = rng.uniform(.88, 1.08) * (1.06 if j == 0 else 1)
        ms = fr.mesh(key, lod) + SF.calyx(np.random.default_rng(int(rng.integers(1 << 30))), {"green": .0095, "white": .0125}.get(st, .0150) * rng.uniform(.9, 1.15), reflex={"green": -.35, "white": .15, "pink": .4, "turning": .5}.get(st, rng.uniform(.5, 1.0)), lod=lod)
        [m.transform(R=F, s=sc, t=end) for m in ms]; keep_off([m for m in ms if m.mat.startswith("leaf:")]); vol = 4 / 3 * np.pi * (fr.W * sc / 2) ** 2 * fr.L * sc / 2 * .92
        cls = {"ripe": "ripe_fruit", "deep": "ripe_fruit", "turning": "turning_fruit", "pink": "turning_fruit"}.get(st, "unripe_fruit")
        out.append(Organ(f"{cls}_{idx}{j:02d}", cls, ms, end, T, True, dict(detach=end.tolist(), cut=c[-6].tolist(), center=(end + T * fr.L * sc * .48).tolist(), diameter=2 * rp, length=float(fr.L * sc), width=float(fr.W * sc), mass=float(vol * 970), stage=st, ripeness=float(fr.rip)), c))
    return [Organ(f"truss_{idx}", "peduncle", stalk[:1] + keep_off(stalk[1:]), P[0], unit(P[2] - P[0]), False, dict(diameter=2 * r0, length=float(L)), P)] + out


def runner(bank, rng, idx, az, h, lod, length=None, daughters=None, base=None):
    """Stolon that crosses the lip and hangs into the aisle, nodes with bracts, young daughter plants with root pegs."""
    L = length or float(rng.choice([rng.uniform(.16, .32), rng.uniform(.34, .75)], p=[.4, .6])); e = rng.uniform(.75, 1.2); d0 = np.array([np.sin(az) * np.sin(e), -np.cos(az) * np.sin(e), np.cos(e)]); p0 = np.array([0.004, -0.007, h * .35]) if base is None else np.asarray(base)
    n = 80; P = march(p0, d0, L, rng.uniform(4.5, 9), rng, n, True, .0016, .75); r = rng.uniform(.0010, .00155); s = np.linspace(0, L, n); inter = rng.uniform(.18, .24); nodes = [x for x in np.arange(inter, L - .01, inter)]
    rad = r * np.interp(s, [0, .01, L], [1.5, 1.05, .82])
    for j, x in enumerate(nodes):                                                          # the stolon changes direction a little at every node
        a = rng.uniform(0, 6.28); w = np.clip(s - x, 0, None); f = P[:, 1] < -LIP_Y - .012; P = P + (w * rng.uniform(.10, .30) * f)[:, None] * np.array([np.cos(a), -abs(np.sin(a)) * .5, 0])
    ds = L / (n - 1); tl = rng.uniform(.030, .060); az2 = rng.normal(0, .7); goal = unit(np.array([np.sin(az2) * .8, -np.cos(az2) * .6, rng.uniform(.5, 1.1)])); i0 = int((L - tl) / ds); d = unit(P[i0] - P[i0 - 1])   # the growing tip turns up again
    for i in range(i0 + 1, n):
        d = unit(d + goal * 2.6 * ds / tl); P[i] = P[i - 1] + d * ds
    for x in nodes:
        rad = rad * (1 + .75 * np.exp(-((s - x) / .0032) ** 2))
    nr_ = {0: 0, 1: 72, 2: 36}.get(lod, 24); Pd = P if lod == 0 else resample(P, nr_); rd = rad if lod == 0 else np.interp(np.linspace(0, L, nr_), s, rad); ms = [tube(Pd, rd, 12 if lod == 0 else 7, "runner", None, uv_scale=(1, 1 / max(L, .1)))]
    if lod == 0:
        ms.append(SO.tube_hairs(P, rad, np.random.default_rng(int(1e6 * L)), 30000, .0012))
    at = lambda x: (np.stack([np.interp(x, s, P[:, k]) for k in range(3)]), unit(np.stack([np.interp(min(x + .004, L), s, P[:, k]) - np.interp(x - .004, s, P[:, k]) for k in range(3)])))
    for j, x in enumerate(nodes + [L]):
        p, d = at(x); ms += bracts(rng, p, d, lod, 1 if j % 2 == 0 and x < L else 2, .011)
        if x == L or j % 2 == 1:                                                          # daughter plant (every second node and the tip)
            big = rng.uniform(.32, .62) if x < L else rng.uniform(.14, .34); nl = int(rng.integers(2, 5)) if x < L else int(rng.integers(2, 4)); a0 = rng.uniform(0, 6.28)
            for q in range(nl):
                a = a0 + q * 2.4; up = unit(np.array([np.cos(a) * .7, np.sin(a) * .5 - .25, 1.0])); c = bezier(p, p + d * .004 + up * .01, p + up * .03 * (big / .4), p + up * .055 * (big / .4) + np.array([0, 0, .006]), 12)
                ms += SO.leaf(bank["young" if q or x == L else "mature"], int(rng.integers(1 << 30)), "young" if q or x == L else "mature", scale=big * rng.uniform(.8, 1.15), tilt=rng.uniform(-.5, .5), lod=lod, path=c, hair=lod == 0)
            for q in range(int(rng.integers(3, 8))):                                       # aerial root pegs
                a = rng.uniform(0, 6.28); dr = unit(np.array([np.cos(a), np.sin(a), -.8])); l = rng.uniform(.003, .011); ms.append(tube(np.stack([p, p + dr * l * .5, p + dr * l + np.array([0, 0, -.001])]), np.array([.0007, .0006, .00025]), 6, "root"))
    return Organ(f"runner_{idx}", "runner", ms[:1] + keep_off(ms[1:]), P[0], unit(P[2] - P[0]), True, dict(detach=P[0].tolist(), cut=at(.02)[0].tolist(), grasp=at(min(.09, L * .4))[0].tolist(), diameter=2 * r, length=float(L), mass=float(.004 + .008 * L)), P)


def plant(bank, fruits, seed, lod=0, n_leaves=None, n_old=None, n_runner=None, state="normal", crop=None, places=None, n_spill=None):
    """Returns a list of Organ. state: a key of STATE (condition of the plant), crop: a key of CROP (default: the one of the state).
    places = list of OLD_PLACE names forces the old leaves (their number and position)."""
    rng = np.random.default_rng(seed); own = lambda k: np.random.default_rng([seed, k]); S = STATE[state]; pick = lambda q, r: int(r.choice(q[0], p=q[1])); cr, h = crown(own(0), lod); out = [cr]; again = []                                       # again: the same leaves at another LOD, for the test against stalks
    nl = n_leaves or int(rng.integers(S["nl"][0], S["nl"][1] + 1)); no = pick(S["old"], rng) if n_old is None else n_old; ns = pick(S["spill"], rng) if n_spill is None else n_spill; ny = int(rng.integers(1, 3)); a0 = rng.uniform(0, 6.28); nl -= ns; vig = own(42).uniform(.88, 1.13); small = min(1, np.mean(S["size"]) / .95) * vig
    for i in range(nl):                                                                    # inner leaves upright, outer ones spread out
        t = i / max(nl - 1, 1); young = i < ny; az = a0 + i * 2.513 + rng.normal(0, .25); front = np.cos(az)
        elev = np.interp(t, [0, .3, .75, 1], [.08, .20, .46, .95]) + rng.normal(0, .12); L = (rng.uniform(.06, .10) if young else np.interp(t, [0, .5, 1], [.165, .18, .125]) * rng.uniform(.76, 1.18)) * (1.05 if front > .3 else 1) * small
        if not young and front < -0.2:
            elev = min(elev, .80)
        make = lambda l, a=(own, i, "young" if young else "mature", az, elev, L, h, rng.uniform(.45, .62) if young else rng.uniform(*S["size"]) * (.35 + .65 * vig)), r=.22 if young else .50: leaf_organ(bank, a[0](100 + a[1]), *a[1:], l, roll=r); again.append(make); out.append(make(lod))
    no = len(places) if places is not None else no; az = None
    for i in range(no):                                                                    # some old leaves come in pairs, one on the other
        o = old_leaf(bank, (seed, 200 + i), 50 + i, h, lod, places[i] if places else pair[0] if (pair := (out[-1].work["place"], az) if i and own(300 + i).random() < .3 else None) else None, az=pair[1] if not places and pair else None); again.append(lambda l, k=(places[i] if places else pair[0] if pair else None, pair[1] if not places and pair else None), i=i: old_leaf(bank, (seed, 200 + i), 50 + i, h, l, k[0], az=k[1])); az = float(np.arctan2(o.axis[0], -o.axis[1])); out.append(o)
    T = crop_trusses(own(40), crop or S["crop"]); r_ = own(41); nt = len(T); azs = np.clip(r_.permutation(np.linspace(-.95, .95, nt)) + r_.normal(0, .22, nt), -1.3, 1.3) if nt > 1 else r_.normal(0, .5, nt)
    B = blades(out if lod == 2 else [make(2) for make in again]) if lod < 3 else np.zeros((0, 3, 3)); first = len(out)
    for i, (_, st) in enumerate(T):
        make = lambda t, l, i=i, st=st: truss(fruits, own(400 + i + 1000 * t), i, azs[i] + (0 if t == 0 else own(400 + i + 1000 * t).normal(0, .25)), h, l, st)
        out += free_of(make, B, lod)
    nr = int(rng.random() < S["run"]) + int(rng.random() < S["run"] * .4) if n_runner is None else n_runner
    for i in range(nr):
        out += free_of(lambda t, l, i=i: [runner(bank, own(500 + i + 1000 * t), i, own(500 + i + 1000 * t).uniform(-1.1, 1.1), h, l)], B, lod)
    G = bones(out[first:]) if lod < 3 else np.zeros((0, 2, 3))
    for i in range(ns):                                                                    # after the trusses: these leaves lie in front of fruits and old leaves
        out.append(spill_leaf(bank, (seed, 600 + i), 40 + i, h, lod, G))
    out += stubs(own(700), h, int(own(701).integers(S["stubs"][0], S["stubs"][1] + 1)))
    if lod < 3:
        out += debris(bank, own(702), int(own(703).integers(0, 4)))
    return occlusion(out) if lod < 3 else out
