#!/usr/bin/env bash
# Rebuild strawberry assets: bash scripts/rebuild_strawberry.sh [old|all|none]  (which textures), then plants, greenhouse parts and scenes.
set -e; cd "$(dirname "$0")/.."; unset PYTHONPATH PYTHONHOME; export OMP_NUM_THREADS=2; P=.venv/bin/python
case "${1:-none}" in
 all) nice -n 5 $P -m sfgen.strawberry_bank out/strawberry/textures 2048 ;;
 old) nice -n 5 $P - <<'PY'
from concurrent.futures import ProcessPoolExecutor
from sfgen import strawberry_bank as B
if __name__ == "__main__":
    import pickle
    d = "out/strawberry/textures"; J = [(d, a, k, i, 2048, B.OLD_SEV[i] if a == "old" else 1) for a, n in (("old", 8), ("dead", 2)) for k in ("terminal", "left", "right") for i in range(n)]
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(B._leaf, J))
    bank, fr = B.load(d)
    for a in ("old", "dead"): bank[a] = {k: [lf for b, kk, lf in R if b == a and kk == k] for k in ("terminal", "left", "right")}
    pickle.dump((bank, fr), open(d + "/bank.pkl", "wb")); print(len(R), "old leaf textures")
PY
 ;;  fruit) nice -n 5 $P - <<'PY'
import pickle
from concurrent.futures import ProcessPoolExecutor
from sfgen import strawberry_bank as B
if __name__ == "__main__":
    d = "out/strawberry/textures"; nf = dict(ripe=5, deep=2, turning=3, pink=2, white=3, green=3); bank, fr = B.load(d)
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(B._fruit, [(d, s, i, 2048) for s, m in nf.items() for i in range(m)]))
    fr = {}
    for st, k, f in R: fr.setdefault(st, []).append((k, f))
    pickle.dump((bank, fr), open(d + "/bank.pkl", "wb")); print(len(R), "fruit textures")
PY
 ;; esac
$P -m sfgen.strawberry_scene plants 8 | awk '{n++; t+=$3} END {print n, "plant files"}'
$P -m sfgen.strawberry_scene house
$P - <<'PY'
from sfgen import strawberry_scene as S
print("prims", S.scene(S.OUT + "/scenes/strawberry_lite.usda", lod0=-1), S.scene(S.OUT + "/scenes/strawberry_hero.usda", lod0=.24, nv=5, nh=3, nfar=2), S.scene(S.OUT + "/scenes/strawberry_messy.usda", lod0=-1, seed=11, mix=dict(messy=.75, normal=.2, weak=.05)))
PY
$P scripts/make_hidden_scene.py
echo rebuilt
