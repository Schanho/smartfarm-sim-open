"""CPU checks of the strawberry plants (no GPU, about a minute each).

python scripts/check_strawberry.py stats [state] [n]   organs, fruits by stage, leaf area, steep leaflets, old leaves by place, longest triangle edge
python scripts/check_strawberry.py bed [n]             how much of an old leaf is seen inside a full bed (own plant and five neighbours), by viewing direction
python scripts/check_strawberry.py lod                 same pose in LOD0/1/2, and stalks or fruits that pierce a leaf
"""
import collections
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sfgen import greenhouse as GH, strawberry_plant as SP, strawberry_scene as SS  # noqa: E402
from sfgen.meshkit import rot, unit  # noqa: E402

VIEW = dict(aisle=(0, -.96, .28), worker=(0, -.62, .78), worker_left=(-.5, -.55, .68), worker_right=(.5, -.55, .68), top=(0, -.05, 1.0))
CELL = .0025
is_blade = lambda m: m.mat.startswith("leaf:")


def stats_one(a):
    seed, state = a; b, fr = SS.bank(); O = SP.plant(b, fr, seed, 2, state=state); area = steep = n = below = 0; edge = 0.0
    for o in O:
        if o.cls not in ("leaf", "old_leaf"):
            continue
        for m in filter(is_blade, o.meshes):
            v = m.v[m.tris()]
            if o.cls == "old_leaf":
                edge = max(edge, float(np.linalg.norm(v[:, 1] - v[:, 0], axis=1).max())); continue
            c = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); area += np.linalg.norm(c, axis=1).sum() / 2; u = unit(c.sum(0)); steep += abs(u[2]) < .5; n += 1
        if o.cls == "leaf":
            q = np.concatenate([m.v for m in filter(is_blade, o.meshes)]); below += ((q[:, 1] < -SP.LIP_Y) & (q[:, 2] < SP.LIP_Z)).mean() > .5
    return collections.Counter(o.cls for o in O), [(o.work["place"], o.work["stage"]) for o in O if o.cls == "old_leaf"], area * 1e4, steep, n, below, edge


def stats(state="normal", n=60):
    n = int(n)
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(stats_one, [(s, state) for s in range(1, n + 1)]))
    C = sum((r[0] for r in R), collections.Counter()); fruit = [sum(r[0][k] for k in ("ripe_fruit", "turning_fruit", "unripe_fruit")) for r in R]; ripe = [r[0]["ripe_fruit"] for r in R]; P = collections.Counter(p for r in R for p, _ in r[1])
    print(f"{n} plants, state {state}; per plant:", {k: round(v / n, 2) for k, v in sorted(C.items())})
    print(f"fruits {np.mean(fruit):.1f} ({min(fruit)} to {max(fruit)}), ripe {np.mean(ripe):.1f}, plants without ripe fruit {np.mean(np.array(ripe) == 0):.0%}")
    print(f"fresh leaf area {np.mean([r[2] for r in R]):.0f} cm2, leaflets steeper than 60 deg {sum(r[3] for r in R) / sum(r[4] for r in R):.0%}, fresh leaves over the lip {np.mean([r[5] for r in R]):.2f}")
    print("old leaves by place", {k: f"{v / sum(P.values()):.0%}" for k, v in P.items()}, "completely dry", f"{np.mean([d == 'dead' for r in R for _, d in r[1]]):.0%}", "longest triangle edge", f"{max(r[6] for r in R) * 1000:.0f} mm")


def bed_one(c):
    b, fr = SS.bank(); C, I, org = [], [], []
    for j in (-1, 0, 1):
        for s in (0, 1):
            for o in SP.plant(b, fr, 1000 + c * 6 + (j + 1) * 2 + s, 2):
                R = rot([0, 0, 1], np.pi * s); t = np.array([j * SS.PITCH, 2 * GH.ROW * s, 0]); k = len(org); org.append((o, j == 0 and s == 0))
                for m in o.meshes:
                    q = m.v[m.tris()].mean(1) @ R.T + t; C.append(q); I.append(np.stack([np.full(len(q), k), np.full(len(q), is_blade(m))], 1))
    T = [k for k, (o, m) in enumerate(org) if m and o.cls == "old_leaf"]
    if not T:
        return []
    C, I = np.concatenate(C), np.concatenate(I); S = {k: [] for k in T}
    for d in VIEW.values():
        d = unit(np.array(d, float)); a = unit(np.cross([0, 0, 1.], d)); g = np.floor(np.stack([C @ a, C @ np.cross(d, a)], 1) / CELL).astype(int); g -= g.min(0); q = g[:, 0] * (g[:, 1].max() + 1) + g[:, 1]; dep = C @ d
        o = np.lexsort((dep, q)); top = o[np.r_[q[o][1:] != q[o][:-1], True]]; front = top[np.unique(q, return_inverse=True)[1]]
        for k in T:
            sel = np.nonzero((I[:, 0] == k) & (I[:, 1] == 1))[0]; mine = sel[np.unique(q[sel], return_index=True)[1]]; f = front[mine]; S[k].append(float(((I[f, 0] == k) | (dep[f] - dep[mine] < .004)).mean()))
    return [(org[k][0].work["place"], *S[k]) for k in T]


def bed(n=60):
    with ProcessPoolExecutor(8) as ex:
        A = [x for r in ex.map(bed_one, range(int(n))) for x in r]
    v = np.array([a[1:] for a in A]); print(len(A), "old leaves in a full bed; visible share of the blade")
    for name, x in zip(VIEW, v.T):
        print(f"  {name:13s} mean {x.mean():.2f}   under 10 % visible: {(x < .1).mean():.0%}   under 30 %: {(x < .3).mean():.0%}   over 70 %: {(x > .7).mean():.0%}")
    for p in SP.OLD_PLACE:
        x = np.array([a[2] for a in A if a[0] == p]); print(f"  {p:8s} n {len(x):3d}  worker view mean {x.mean():.2f}, under 10 % visible {(x < .1).mean():.0%}" if len(x) else f"  {p}: none")


def lod_one(s):
    b, fr = SS.bank(); O = [{o.name: o for o in SP.plant(b, fr, s, k, state=SS.STATES[s])} for k in (0, 1, 2)]; w = 0.0
    for q in O[:2]:
        assert set(q) == set(O[2]), (s, set(q) ^ set(O[2]))
        for n, o in q.items():
            r = O[2][n]; w = max([w, np.abs(o.base - r.base).max()] + [np.abs(np.array(o.work[k]) - r.work[k]).max() for k in ("detach", "cut", "grasp", "center") if k in o.work])
    L = list(O[2].values()); G = SP.bones(L); return s, w * 1000, SP.crossings(G, SP.blades(L)), len(G)


def lod():
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(lod_one, range(1, 13)))
    print(f"largest pose difference between LODs {max(r[1] for r in R):.3f} mm; stalks or fruits through a leaf {sum(r[2] for r in R)} of {sum(r[3] for r in R)} segments, plants {[r[0] for r in R if r[2]]}")


if __name__ == "__main__":
    dict(stats=stats, bed=bed, lod=lod)[sys.argv[1] if len(sys.argv) > 1 else "stats"](*sys.argv[2:])
