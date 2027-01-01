"""Package of this project for other people: code, finished scenes and only those assets that they really use.

  .venv/bin/python scripts/make_share.py --out /path/smartfarm_share          copies everything into /path/smartfarm_share/smartfarm_sim
  .venv/bin/python scripts/make_share.py --out /path/smartfarm_share --tar    also one tar file per part (code, common, strawberry, cucumber, lab), each with sha256
  .venv/bin/python scripts/make_share.py --check                              in an unpacked package: is every file there that the scenes, plants and python modules need?

What goes in: python code, docs, licence list, out/scenes and out/lab, all plants with their sidecars, the textures and props that they refer to (followed through the USD files), the skies of the renders and
the banks for growing new plants. What stays out: reference photos (refs/, mixed rights), caches, tools, old plant versions, test renders. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = dict(strawberry=["strawberry_lite", "strawberry_hero", "strawberry_hidden", "strawberry_messy"], cucumber=["cucumber_house", "cucumber_empty"], lab=["lab_rack", "lab_rack_a"])
SEEDS = {"strawberry": ["out/strawberry/plants/*.usd*"], "cucumber": ["out/cucumber/plants/*.usd*", "out/cucumber/house/*.usd*"], "lab": ["out/lab/*.usd*", "out/lab/plants/*.usd*"], "common": ["out/greenhouse/*.usd*"]}
EXTRA = {"strawberry": ["out/strawberry/plants/*.json", "out/strawberry/textures/bank.pkl", "assets_src/prepared/materials/substrate_coco_peat/substrate_coco_peat_v1_height.png"], "cucumber": ["assets_src/prepared/materials/substrate_coco_peat/substrate_coco_peat_v1_height.png", "out/cucumber/plants/*.json", "out/cucumber/house/*.json", "out/cucumber/house/textures/*.npy", "out/cucumber/textures/*.pkl", "assets_src/pbr/Concrete034/*_Color.jpg", "assets_src/pbr/dirty_concrete/*_diff_2k.jpg", "assets_src/pbr/Foil003/*_Displacement.jpg", *[f"assets_src/pbr/{n}/*_Opacity.jpg" for n in ("Leaking003", "Scratches003", "Scratches005", "SurfaceImperfections016")], *[f"assets_src/prepared/materials/gutter_white_plastic/gutter_white_trim_v2_{n}.png" for n in ("albedo", "normal", "roughness")]], "lab": ["assets_src/pbr/Styrofoam001/*_2K-JPG_*.jpg", "out/lab/*.json", "out/lab/plants/*.json", "out/lab/textures_plant/bank.pkl"],
         "common": ["assets_src/hdri/abandoned_greenhouse/*", "assets_src/hdri/kloofendal_48d_partly_cloudy_puresky/*", "assets_src/hdri/kloofendal_overcast_puresky/*", "assets_src/LICENSES.csv"]}
for _p in ("strawberry", "cucumber"):
    EXTRA[_p].append(f"out/{_p}/textures/*.jpg"); EXTRA[_p].append(f"out/{_p}/textures/*.png")          # all pictures of the banks, also those that no finished plant uses: a new plant may draw them
CODE = ["README.md", "README_en.md", "LICENSE*", "ATTRIBUTION.md", "requirements.txt", "run.sh", "sfgen/**/*.py", "sfgen/**/*.mdl", "sfgym/*.py", "scripts/*.py", "scripts/*.sh", "tests/*.py", "tests/*.json", "docs/*.md", "docs/img/share/*", "models/**/*"] + [f"docs/images/materials_{n}.jpg" for n in ("derived_tiles", "hdri", "library", "masks", "pbr_albedo", "props", "substrate_closeup")]          # only the pictures that the documents show
SKIP = ("__pycache__", "/_cache/", "blender_preview", "share_private", "sfgen/tex_groundcloth.py", "sfgen/tex_gutter.py", "sfgen/build_material_library.py")          # the last three make library textures from sources that are not in the package; their results are
PRIVATE = r"/home/(?!\.\.\.)[a-z]\w+|[\w.]+@(?:gmail|naver|daum)\.\w+"
try:
    from share_private import NEUTRAL, PRIVATE as _P; PRIVATE += "|" + _P          # optional local word list
except ImportError:
    NEUTRAL = []
PRIVATE = re.compile(PRIVATE)


def refs(path):
    """Every file that a USD file needs, itself included: (files, names that were not found)."""
    from pxr import UsdUtils
    layers, assets, lost = UsdUtils.ComputeAllDependencies(path); return {os.path.realpath(x.realPath) for x in layers if x.realPath} | {os.path.realpath(str(x)) for x in assets}, {str(x) for x in lost if os.path.basename(str(x)) not in ("OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl")}


def quiet(fn, *a):
    """USD warns once per OmniPBR.mdl, which only Isaac Sim has: keep that off the screen."""
    sys.stderr.flush(); null, keep = os.open(os.devnull, os.O_WRONLY), os.dup(2); os.dup2(null, 2)
    try:
        return fn(*a)
    finally:
        os.dup2(keep, 2); os.close(null); os.close(keep)


def have():
    """Parts whose folder is there: a package may have been unpacked without some of them."""
    return [p for p in ("strawberry", "cucumber", "lab") if os.path.isdir(os.path.join(ROOT, "out", p, "plants"))] + ["common"]


def closure():
    """{file: part} of all assets, and what is missing."""
    use, lost = {}, {}; miss_ = lambda g, part: lost.setdefault(g, f"the generators of {part}")
    for part in ("strawberry", "cucumber", "lab", "common"):
        seeds = [f for f in (os.path.join(ROOT, f"out/scenes/{s}.usda") for s in SCENES.get(part, [])) if os.path.exists(f)] + [f for g in SEEDS[part] for f in sorted(glob.glob(os.path.join(ROOT, g)))]
        for s in seeds:
            files, miss = quiet(refs, s)
            for m in miss | {f for f in files if not os.path.exists(f)}:
                lost.setdefault(m, os.path.relpath(s, ROOT))
            for f in files:
                use.setdefault(f, set()).add(part)
        for g in EXTRA[part] + [f"out/scenes/{s}*.json" for s in SCENES.get(part, [])]:
            fs = glob.glob(os.path.join(ROOT, g))
            if not fs and part in have() and not g.endswith("house/*.json"):
                miss_(g, part)
            for f in fs:
                use.setdefault(os.path.realpath(f), set()).add(part)
    return {f: next(iter(p)) if len(p) == 1 else "common" for f, p in use.items() if os.path.exists(f)}, lost


def code():
    none = [g for g in CODE if not glob.glob(os.path.join(ROOT, g), recursive=True)]
    if none:
        sys.exit("nothing found for: " + ", ".join(none))
    return sorted({f for g in CODE for f in glob.glob(os.path.join(ROOT, g), recursive=True) if os.path.isfile(f) and not any(k in f for k in SKIP)})


def attribution(files):
    """Readable credits for the CC-BY sources and the list of CC0 ones, only for what is in the package. Derived pictures name the photos they come from in the index.json next to them."""
    rows = list(csv.DictReader(open(os.path.join(ROOT, "assets_src/LICENSES.csv")))); rel = [os.path.relpath(f, ROOT) for f in files]; used = [r for r in rows if any(x == r["file"].rstrip("/") or x.startswith(r["file"].rstrip("/") + "/") for x in rel)]; by = [r for r in rows if "BY" in r["licence"] and "index.json" not in r["licence"]]; assert not any("BY" in r["licence"] for r in used), "a CC BY file would be packed: ATTRIBUTION.md and LICENSE-ASSETS.md say that there is none"
    out = ["# Attribution", "", "Third-party material. The complete list with file names is `assets_src/LICENSES.csv`; it also names files that are not in this package, among them every one whose licence names CC BY.", "", "## CC0 / public domain, files that are in this package", ""] + sorted({f"- {r['author']}: {r['url']} ({r['licence']})" for r in used if "BY" not in r["licence"]})
    return "\n".join(out + ["", "## CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)", "", "The following photos, data sets and 3D models were looked at and measured as a reference for colours, shapes and patterns. None of these files, and no texture cut out of them, is in this package. Thank you.", ""] + sorted({f"- {r['author']}: {r['url']}" for r in by})) + "\n"


def check():
    """Is this copy complete? Returns the number of problems."""
    use, lost = closure(); bad = [f"{m} (needed by {s})" for m, s in lost.items()]; out = [os.path.relpath(f, ROOT) for f in use if not f.startswith(os.path.realpath(ROOT) + os.sep)]; bad += [f"{f} lies outside of the project" for f in out]
    for p, names in SCENES.items():
        if p not in have():
            print(f"part {p}: not installed"); continue
        bad += [f"out/scenes/{n}.usda is missing" for n in names if not os.path.exists(os.path.join(ROOT, f"out/scenes/{n}.usda"))]
    for d in ("out/strawberry/plants", "out/cucumber/plants", "out/lab/plants"):
        if d.split("/")[1] not in have():
            continue
        n = glob.glob(os.path.join(ROOT, d, "*.usdc")); bad += [f"{os.path.relpath(f, ROOT)} has no sidecar" for f in n if re.search(r"plant_\d+_lod|/[ab]_[sl]\d+", f) and not os.path.exists(f[:-5] + ".json")]; print(f"{d}: {len(n)} files")
    sys.path.insert(0, ROOT)
    for f in sorted(f for f in use if f.endswith(".pkl")):                       # banks of the generators: they hold objects of numpy and scipy and open only with the versions of requirements.txt
        try:
            with open(f, "rb") as g:
                pickle.load(g)
        except Exception as e:
            bad.append(f"{os.path.relpath(f, ROOT)} does not open: {type(e).__name__} {e} (python 3.12 and the versions of requirements.txt are needed)")
    print(f"{len(use)} asset files, {sum(map(os.path.getsize, use)) / 1e9:.2f} GB"); print("\n".join("PROBLEM " + b for b in bad) or "complete: every reference resolves"); return len(bad)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); ap.add_argument("--tar", action="store_true"); ap.add_argument("--check", action="store_true"); A = ap.parse_args()
    if A.check or not A.out:
        sys.exit(min(check(), 1))
    if check():
        sys.exit("not complete, nothing written")
    lic = [n for n in ("LICENSE", "LICENSE-ASSETS.md", "LICENSE-CC-BY-4.0.txt") if not os.path.exists(os.path.join(ROOT, n))]
    if lic:
        sys.exit(f"{', '.join(lic)} missing: without a licence nobody may use, change or pass on the code and the plants")
    for n in ("README.md", "README_en.md"):
        if "@@" in open(os.path.join(ROOT, n)).read():
            sys.exit(f"{n} still has an open place (@@)")
    top = os.path.join(os.path.abspath(A.out), "smartfarm_sim"); assert not os.path.exists(top), f"{top} exists already, take another folder"; use, _ = closure(); open(os.path.join(ROOT, "ATTRIBUTION.md"), "w").write(attribution(use)); parts = {**{f: "code" for f in code()}, **use}; size = {}
    for f, part in sorted(parts.items()):
        rel = os.path.relpath(f, os.path.realpath(ROOT)) if f.startswith(os.path.realpath(ROOT)) else os.path.relpath(f, ROOT); assert not rel.startswith(("..", "refs")), rel; t = os.path.join(top, rel); os.makedirs(os.path.dirname(t), exist_ok=True); size[part] = size.get(part, 0) + os.path.getsize(f)
        if f.endswith((".py", ".md", ".sh", ".mdl", ".txt", ".csv")):
            s = open(f, encoding="utf-8").read()
            for a, b in NEUTRAL:
                s = a.sub(b, s)
            open(t, "w", encoding="utf-8").write(s); shutil.copymode(f, t)
        else:
            shutil.copyfile(f, t)
    bad = [(os.path.relpath(f, top), m.group(0)) for f in glob.glob(top + "/**/*", recursive=True) if f.endswith((".py", ".md", ".sh", ".json", ".usda", ".csv", ".mdl", ".txt", ".yaml", ".pt")) for m in [PRIVATE.search(open(f, encoding="utf-8", errors="ignore").read())] if m]
    print(", ".join(f"{k} {v / 1e6:.0f} MB" for k, v in sorted(size.items()))); print("private strings:", bad or "none")
    if bad:
        sys.exit(1)
    if A.tar:
        sums = []
        for part in sorted(size):
            t = os.path.join(os.path.abspath(A.out), f"smartfarm_{part}.tar")
            with tarfile.open(t, "w") as z:
                for f, p in sorted(parts.items()):
                    if p == part:
                        rel = os.path.relpath(f, os.path.realpath(ROOT)); z.add(os.path.join(top, rel), "smartfarm_sim/" + rel, filter=lambda i: (setattr(i, "uname", ""), setattr(i, "gname", ""), setattr(i, "uid", 0), setattr(i, "gid", 0), i)[-1])
            h = hashlib.sha256()
            with open(t, "rb") as g:
                for b in iter(lambda: g.read(1 << 22), b""):
                    h.update(b)
            sums.append(f"{h.hexdigest()}  {os.path.basename(t)}"); print(f"{t} {os.path.getsize(t) / 1e6:.0f} MB")
        open(os.path.join(os.path.abspath(A.out), "SHA256SUMS"), "w").write("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
