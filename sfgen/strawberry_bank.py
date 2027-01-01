"""Build (in parallel) and cache the shared strawberry leaflet and fruit banks: textures on disk + generator objects."""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import strawberry_fruit as SF, strawberry_leaf as SL


def save_tex(d, key, T):
    for k, v in T.items():
        f = f"{d}/{key}_{k}." + ("png" if k.startswith("normal") else "jpg"); im = v[..., ::-1] if v.ndim == 3 else v; im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if k in ("rough", "trans") and im.shape[0] >= 2048 else im
        cv2.imwrite(f, im, [cv2.IMWRITE_JPEG_QUALITY, 94] if f.endswith("jpg") else [])


OLD = ("mottle", "yellow", "redbrown", "rust", "rim", "rim", "rim", "mottle")   # one style per old texture: most old leaves are still mainly green
OLD_SEV = (.28, .45, .62, .79, .08, .13, .18, .42); N_LEAF = (4, 2, 8, 2)            # mature, young, old, dead


def _leaf(a):
    d, age, kind, i, res, sev = a; seed = 1000 + i * 17 + {"terminal": 0, "left": 5, "right": 9}[kind] + {"mature": 0, "young": 300, "old": 600, "dead": 900}[age]; rng = np.random.default_rng(seed)
    L = rng.uniform(.066, .082); lf = SL.Leaflet(seed, L, L * rng.uniform(.84, .97), int(rng.integers(9, 13)), kind); lf.key = f"{age}_{kind}{i}"
    if res:
        save_tex(d, lf.key, SL.textures(lf, res, age, seed, sev, OLD[i % len(OLD)]))
    return age, kind, lf


def _fruit(a):
    d, st, i, res = a; seed = 4000 + i * 13 + 100 * list(SF.STAGE).index(st); rng = np.random.default_rng(seed); s = {"green": .50, "white": .80, "pink": .90, "turning": .95}.get(st, 1.0)
    f = SF.Fruit(seed, rng.uniform(.038, .047) * s, rng.uniform(.032, .037) * s, ["conic", "long", "wedge", "conic", "round"][rng.integers(5)] if st != "green" else "round", SF.STAGE[st] + rng.normal(0, .04), n_achene=int(rng.uniform(170, 240)))
    f.key = f"fruit_{st}{i}"; T = f.maps(res); save_tex(d, f.key, T); f.h = cv2.resize(f.h.astype(np.float32), (768, 768), interpolation=cv2.INTER_AREA); return st, f.key, f


def build(d, res=2048, n=N_LEAF, nf=dict(ripe=5, deep=2, turning=3, pink=2, white=3, green=3), workers=6):
    os.makedirs(d, exist_ok=True); jobs = [(d, age, kind, i, res, [0, 0, OLD_SEV[i % 8], 1][k]) for k, (age, m) in enumerate(zip(("mature", "young", "old", "dead"), n)) for kind in ("terminal", "left", "right") for i in range(m)]
    fj = [(d, st, i, res) for st, m in nf.items() for i in range(m)]
    with ProcessPoolExecutor(workers) as ex:
        A = list(ex.map(_leaf, jobs)); B = list(ex.map(_fruit, fj))
    bank, fruits = {}, {}
    for age, kind, lf in A:
        bank.setdefault(age, {}).setdefault(kind, []).append(lf)
    for st, key, f in B:
        fruits.setdefault(st, []).append((key, f))
    save_tex(d, "sepal", SF.sepal_textures(1)); save_tex(d, "sepal_dry", SF.sepal_textures(2, dry=.9)); save_tex(d, "petal", SF.petal_textures(1))
    for k in ("ripe", "mid", "green"):
        save_tex(d, "achene_" + k, SF.achene_palette(k))
    from . import stem_tex as ST
    for k in ST.STEMS:
        save_tex(d, "stem_" + k, ST.stem(k))
    save_tex(d, "stem_runner", ST.runner())
    pickle.dump((bank, fruits), open(f"{d}/bank.pkl", "wb")); return bank, fruits


def load(d):
    return pickle.load(open(f"{d}/bank.pkl", "rb"))


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2048)
