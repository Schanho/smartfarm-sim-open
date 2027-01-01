"""The hidden old leaves of a plant folder, the identity of a plan, and the result files of tests/table_hidden.py. Needs no simulator."""
from __future__ import annotations

import glob
import hashlib
import json
import os

from .organ_physics import HIDDEN, HIDDEN_VISIBLE, seen_share

VERSION = "plan 2"                                 # part of sig(): plans of an older kind are ignored like those of other plant files


def sig(folder, plants):
    """Content of the plant files: a plan is only valid for the plant it was made for."""
    return hashlib.sha1(VERSION.encode() + b"".join(open(os.path.join(folder, p + ".json"), "rb").read() for p in plants)).hexdigest()[:10]


def all_targets(folder, limit=HIDDEN_VISIBLE):
    """Every old leaf with a hidden place and at most `limit` of the blade visible straight from the aisle (JSON visible.aisle): list of dict(plants, plant, organ, place, visible, hidden). That are 25 leaves in the plants of
    2026-12-26. Three of them (hidden = False) are better visible obliquely from above and do not count for organ_physics.hidden_targets(), which takes the larger of the two shares.
    "between": two plants are simulated, the second one stands on the side of the target, as in plan_hidden.auto_targets()."""
    out, names = [], sorted(f[:-5] for f in os.listdir(folder) if f.endswith("_lod1.json"))
    for n in names:
        for o in json.load(open(os.path.join(folder, n + ".json"))):
            v = o.get("visible", {})
            if o["cls"] == "old_leaf" and o.get("place") in HIDDEN and v.get("aisle", 0.0) <= limit:
                pl = (n,)
                if o["place"] == "between":
                    q = next(x for x in names if x != n); pl = (n, q) if o["path"][-1][0] > 0 else (q, n)
                out.append(dict(plants=pl, plant=n, organ=f"{n}/{o['name']}" if len(pl) > 1 else o["name"], place=o["place"], visible=v, hidden=seen_share(v) <= limit))
    return out


def beside(t, left, right):
    """The target t with a plant on each side: left neighbour, plant, right neighbour. A neighbour that t already has stays."""
    old = list(t["plants"]); i = old.index(t["plant"]); return dict(t, plants=(old[0] if i else left, t["plant"], old[-1] if i < len(old) - 1 else right), organ=f"{t['plant']}/{t['organ'].split('/')[-1]}")


def renumber(p, plants, new):
    """Plan p, made in a row `plants`, for the row `new`: the anchors get the numbers of the plants in it. Anchors on a plant that is not there any more are left out. None if there were some and none is left."""
    old = list(plants); new = list(new); a = [[new.index(old[int(x[0])])] + list(x[1:]) for x in p.get("anchors", ()) if old[int(x[0])] in new]; return None if p.get("anchors") and not a else dict(p, anchors=a)


def stored(file, folder, t, mode):
    """Valid plans of a file for the leaf of the target t, whatever stood beside the plant when they were made, with the plant numbers of t."""
    leaf = (t["plant"], t["organ"].split("/")[-1]); out = []
    for k, p in json.load(open(file)).items():
        pl, organ = k.split("/", 1); pl = pl.split(","); organ = organ.rsplit("/", 1)[0].split("/"); own = organ[0] if len(organ) > 1 else pl[0]
        if p.get("success") and p["mode"] == mode and (own, organ[-1]) == leaf and p["sig"] == sig(folder, pl) and (q := renumber(p, pl, t["plants"])):
            out.append(q)
    return out


MODES = {"part": "two hands, one sweeps leaves aside", "bunch": "two hands, one holds a bunch", "one": "one hand"}
A, B = "<!-- measured: written by tests/table_hidden.py --write, do not edit by hand -->", "<!-- end of measured part -->"
HEAD = """# Hidden old leaves: how well the scripted motions work

{measured}

## How it was measured

- One command: `bash scripts/hidden_leaf.sh table`. It searches a motion for every leaf and mode that has none (`sfgym/search_hidden.py`), replays the stored motions (`tests/table_hidden.py`) and writes this file and `tests/hidden_results.json`.
- Leaves: every old leaf in `out/strawberry/plants` (lod1) with a hidden place (middle, between, under, high, inner) of which at most 60 % is visible straight from the aisle.
- Every leaf gets the same search settings and the same measurement for all three modes. A motion that worked in less than 70 % of the last test of its search gets a second search with another seed, and the better one of the two is kept. No motion was edited by hand.
- "Identical": the same nominal plant in every environment. It says whether the motion works at all and whether the simulation repeats itself.
- "Randomised": strength of every attachment, stiffness, shape of the leaves and pose of the plant are drawn anew in every environment. The random numbers of the measurement were never used by the search.
- All leaves of the plant are simulated. Fruit trusses are pictures, as in the default task: the hands do not feel them, but it is watched whether a hand is inside a fruit or a truss stalk.
- The motions are scripted. They know where the petioles are at the start of the grasp (from the simulator, not from a camera) and follow them; a second pull from another direction is made when the leaf is still on.

## What counts as success

A run is a success when all of this is true at its end:

1. The old leaf is off and more than 4 cm away from its place.
2. No other leaf is torn off. No fresh leaf was loaded above 85 % of the strength of its attachment, strained by more than 8 % or squeezed with more than 10 N. The crown was pushed with less than 8 N.
3. All fresh leaves are back within 15 mm of where they were.
4. With two hands: at least one fresh leaf was really moved by more than 1 cm; a bunch holds at least 3 petioles.
5. No hand was more than 5 mm inside a pictured fruit, and none was inside the stalk of a pictured truss (more than 1 mm beyond its middle line).

Uncovering the blade is not part of it, because a hand that can see enough already does not have to. It has its own columns: "blade seen" is the share of the old blade in the picture of the wrist camera before the leaves are
moved and after, and "uncovered" counts the successful runs in which it grew by more than 10 points. With one hand no leaf is moved first: there the two numbers are the view from the waiting place and the best view on the way in.

"With simulated trusses" is another 24 random runs with trusses that can be pushed and torn off (the random draws are not the same ones, because there are more organs). There, rule 5 is replaced by the real thing: a truss or a fruit that comes off or is overloaded is a failure. Rule 5 stays for what is still a picture, that is the fruits of the neighbours and, for a leaf between two plants, the trusses of the second plant.

## What the numbers do not say

- Nothing about a real plant. The strength and the stiffness of the attachments are partly assumed (sfgym/organ_params.py says which), and leaf blades are thin rigid plates that cannot fold or tear.
- Nothing about a policy with a camera. The script knows where every petiole is, also behind leaves. That one hand does as well as two only means that a hand which already knows the place can reach it; it does not mean that uncovering is useless for a robot that has to find the leaf.
- Nothing about new plants. Every motion was searched for this very plant and tested on variations of it (strength, stiffness, leaf shape, small shifts), not on another plant.
- Nothing about a robot arm. The hands move freely in the air; reach, joint limits and collisions of an arm are not checked.
- Trusses and the neighbour plants that are not simulated are pictures. The column with simulated trusses shows how much this matters.
- 24 runs are few: 20 of 24 means a true rate between about 64 and 93 %, 12 of 24 between about 31 and 69 % (95 % interval). Differences of a few runs between two leaves or modes mean nothing.
- A second pull from another direction is part of the motions, but it starts after the 12 s of a training episode.
"""


def write(parts, folder, root):
    """Puts the measured parts (json files of tests/table_hidden.py) together: tests/hidden_results.json, and the measured part of docs/hidden_leaf_results.md. The text around it stays as it is, and so do the leaves that were not measured again."""
    T = all_targets(folder); R = {}; f = os.path.join(root, "tests/hidden_results.json"); old = json.load(open(f)) if os.path.exists(f) else {}; add = lambda r: R.update({(r["plant"], r["organ"], r["mode"], r["trusses"]): r}); S = {t["plants"]: sig(folder, t["plants"]) for t in T}
    for r in old.get("rows", []) + old.get("with_simulated_trusses", []):        # leaves that are not in `parts` keep their numbers as long as the plant files are the same
        if r.get("sig") == S.get(tuple(r["plants"])):
            add(r)
    for f in sorted(glob.glob(os.path.join(parts, "*.json"))):
        add(json.load(open(f)))
    rows, miss = [], []
    for t in T:
        for m in MODES:
            r = R.get((t["plant"], t["organ"].split("/")[-1], m, False)); rows.append(r) if r else miss.append(f"{t['plant']}/{t['organ'].split('/')[-1]}/{m}")
    if not rows:
        raise SystemExit(f"no measured parts in {parts}")
    n = rows[0]["envs"]; got = [r for r in rows if r["plan"]]; name = lambda r: r["plant"].replace("_lod1", "") + "/" + r["organ"]; pct = lambda v: f"{100 * v:.0f}"; dates = sorted(r["date"] for r in R.values()); say = [A, f"Measured {dates[0]} to {dates[-1]}, {n} identical and {n} randomised environments per leaf and mode, seed of the measurement {sorted({r['seed'] for r in rows})}, seed of the search {sorted({r['plan_seed'] for r in got if r.get('plan_seed') is not None})}, {len(T)} leaves.", ""]
    if miss:
        say += [f"**Not complete: {len(miss)} of {len(T) * len(MODES)} parts are missing:** " + ", ".join(miss), ""]
    n24 = f"of {n}"; say += [f"| mode | success on random plants: mean of all leaves | leaves with at least 80 % | at least 50 % | below 20 % | with simulated trusses: mean of all leaves |", "|---|---|---|---|---|---|"]; tr = {(r["plant"], r["organ"], r["mode"]): r for k, r in R.items() if k[3]}
    for m, text in MODES.items():
        q = [r for r in rows if r["mode"] == m]; c = [r["random"]["clean"] / r["envs"] if r["plan"] else 0.0 for r in q]; t = [(x["random"]["clean"] / x["envs"] if x["plan"] else 0.0) for r in q if (x := tr.get((r["plant"], r["organ"], m)))]; say.append(f"| {text} | {pct(sum(c) / max(len(c), 1))} % | {sum(x >= .8 for x in c)} | {sum(x >= .5 for x in c)} | {sum(x < .2 for x in c)} | {pct(sum(t) / len(t)) + ' %' if t else 'not measured'}{'' if len(t) == len(q) else f' ({len(t)} leaves)'} |")
    best = {}
    for r in rows:
        best.setdefault(name(r), []).append((r["random"]["clean"] if r["plan"] else 0, r["mode"]))
    real = {}
    for r in tr.values():
        real.setdefault(name(r), []).append(r["random"]["clean"] if r["plan"] else 0)
    c = [max(v) for v in real.values() if len(v) == len(MODES)]; b = [max(v) for v in best.values()]; say += ["", f"Best of the three modes per leaf: at least 80 % on {sum(x[0] >= .8 * n for x in b)} of {len(b)} leaves, at least 50 % on {sum(x[0] >= .5 * n for x in b)}, below 20 % on {sum(x[0] < .2 * n for x in b)}. (Choosing the best mode after the measurement makes this a little too good.)" + (f" With simulated trusses: at least 80 % on {sum(x >= .8 * n for x in c)} of {len(c)}, at least 50 % on {sum(x >= .5 * n for x in c)}, below 20 % on {sum(x < .2 * n for x in c)}." if c else ""), "",
        f"| leaf | place | seen from the aisle | mode | success, identical, {n24} | success, random, {n24} | uncovered, random | blade seen, random, median | random with simulated trusses, {n24} | why random runs fail: leaf stays on / fresh leaf hurt / torn off / not back / fruit hit / in a truss stalk |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        head = f"| {name(r)}{'' if r['counted'] else ' *'} | {r['place']} | {pct(r['visible']['aisle'])} % | {r['mode']} |"; x = tr.get((r["plant"], r["organ"], r["mode"]))
        if not r["plan"]:
            say.append(head + " no motion found | no motion found | - | - | - | - |"); continue
        a, b = r["same"], r["random"]; say.append(head + f" {a['clean']} | {b['clean']} | {b['uncovered']} | {pct(b['before'][1])} % to {pct(b['after'][1])} % | {x['random']['clean'] if x and x['plan'] else '-'} | {r['envs'] - b['off']} / {b['hurt']} / {b['torn']} / {b['not_back']} / {b['fruit']} / {b['truss']} |")
    say += ["", "\\* better visible obliquely from above than 60 %: not a hidden target for the training (`organ_physics.hidden_targets`), measured all the same.", B]; f = os.path.join(root, "docs/hidden_leaf_results.md"); new = "\n".join(say)
    if os.path.exists(f) and A in (old := open(f).read()) and B in old:
        text = old[:old.index(A)] + new + old[old.index(B) + len(B):]
    else:
        text = HEAD.format(measured=new)
    open(f, "w").write(text); json.dump(dict(date=dates[-1], envs=n, seed=rows[0]["seed"], sig_version=VERSION, missing=miss, rows=rows, with_simulated_trusses=list(tr.values())), open(os.path.join(root, "tests/hidden_results.json"), "w"), indent=1); print(f"{len(rows)} parts written, {len(miss)} missing: {f}")
