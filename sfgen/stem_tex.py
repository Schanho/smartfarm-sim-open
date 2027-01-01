"""Seamless stem, crown, root textures. u around the stalk, v along it."""
import numpy as np

from .meshkit import value_noise
from .strawberry_leaf import lin2srgb8, mix, normal_map, smooth, srgb2lin

STEMS = dict(  # base, second colour, streak colour, roughness, spots
    petiole=((150, 168, 88), (126, 148, 66), (176, 188, 116), .50, 0), petiole_old=((158, 136, 78), (126, 92, 52), (150, 78, 60), .62, 60), petiole_dead=((112, 78, 48), (78, 52, 34), (150, 112, 72), .85, 40),
    peduncle=((148, 172, 84), (122, 150, 62), (182, 196, 120), .46, 8), crown=((92, 62, 40), (60, 40, 28), (140, 100, 62), .9, 90), stipule=((142, 92, 56), (104, 62, 40), (176, 128, 84), .75, 30),
    stipule_green=((158, 164, 100), (150, 110, 74), (184, 180, 124), .6, 20), root=((204, 184, 146), (160, 124, 82), (222, 210, 180), .7, 20))


def stem(kind, seed=0, res=512):
    b, c2, st, ro, sp = STEMS[kind]; rng = np.random.default_rng(seed + 11 * list(STEMS).index(kind)); b, c2, st = (srgb2lin(x) for x in (b, c2, st))
    N = lambda c, o=3: value_noise((res, res), c, rng, o, wrap=True); u = np.linspace(0, 1, res, endpoint=False)[None].repeat(res, 0)
    line = value_noise((8, res), 26, rng, 2, wrap=True).mean(0)[None].repeat(res, 0) + .35 * N(14); a = mix(b * np.ones((res, res, 3), np.float32), c2, smooth(-.7, .9, N(3) + .4 * np.cos(2 * np.pi * u)))
    a = mix(a, st, .45 * smooth(.1, .9, line)); a = a * (1 + .07 * N(90, 2))[..., None]; y, x = np.mgrid[0:res, 0:res]
    for _ in range(sp):
        p = rng.uniform(0, res, 2); r = rng.uniform(1.5, 6); d = np.hypot((np.abs(x - p[0]) + res / 2) % res - res / 2, ((np.abs(y - p[1]) + res / 2) % res - res / 2) * .5); a = mix(a, c2 * .6, .6 * smooth(r, r * .5, d))
    h = 3e-5 * line + 1e-5 * N(80, 2)
    return dict(albedo=lin2srgb8(a), normal=normal_map(h[::-1], .025 / res)[::-1], rough=(255 * np.clip(ro + .07 * N(20), .1, 1)).astype(np.uint8))


def runner(seed=0, res=1024):
    """v = 0..1 over the whole length: green at the crown, red-purple on the light side, pale green tip."""
    rng = np.random.default_rng(seed); N = lambda c, o=3: value_noise((res, 256), c, rng, o, wrap=True); v = np.linspace(1, 0, res)[:, None].repeat(256, 1); u = np.linspace(0, 1, 256, endpoint=False)[None].repeat(res, 0)
    g = srgb2lin((140, 158, 78)); r = srgb2lin((146, 74, 54)); r2 = srgb2lin((166, 118, 74)); a = mix(g * np.ones((res, 256, 3), np.float32), r2, .85 * smooth(.02, .25, v + .06 * N(5)) * smooth(1.05, .75, v))
    a = mix(a, r, .70 * smooth(-.2, .8, np.cos(2 * np.pi * u) + .5 * N(8)) * smooth(.03, .3, v) * smooth(1, .8, v)); a = a * (1 + .08 * N(60))[..., None]
    return dict(albedo=lin2srgb8(a), normal=normal_map((2e-5 * N(40))[::-1], .1 / res)[::-1], rough=(255 * np.clip(.45 + .06 * N(20), 0, 1)).astype(np.uint8))
