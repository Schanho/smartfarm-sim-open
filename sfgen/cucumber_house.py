"""Cucumber greenhouse without plants: high-wire / string-trained hydroponic house, reusable USD parts plus layout.

python -m sfgen.cucumber_house textures [word ..]    bake the textures of this module (or only those with one of these words in the name: slab, rail, crate ...) into out/cucumber/house/textures
python -m sfgen.cucumber_house parts                write out/cucumber/house/*.usdc
python -m sfgen.cucumber_house scene                write out/scenes/cucumber_empty.usda and cucumber_empty_cams.json

World frame: rows run along X, floor z = 0, metres. The house is 32 x 16 m (8 bays of 4 m, 2 spans of 8 m). x < 2.9 m is the
concrete headland. A row = two steel gutters at y_row -+ 0.25 m; side = -1 / +1 is the gutter on the -Y / +Y side of the row.
The strings of a row open as a V: the crop wires hang at y_row -+ WIRE_DY.

Placements are tuples (usd, translate, yaw_deg, scale or None); slots are tuples (x, y, side, string_top, string_bottom).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from . import greenhouse as GH, hardkit as H, texlib as T, usd_materials as UM
from .meshkit import Mesh, bezier, curve_noise, grid_faces, merge, rot, tube, unit, value_noise

ROOT = GH.ROOT; OUT = os.path.join(ROOT, "out/cucumber/house"); PBR = os.path.join(ROOT, "assets_src/pbr")
LX, LY = 32.0, 16.0                                    # house
ROW_PITCH, GUT_DY, GUT_W = 1.6, 0.25, 0.25             # row pitch, gutter centre from the row centre, gutter width
X0, X1, MOD = 3.2, 31.2, 4.0                           # first / last metre of the rows, module length
HEAD = 2.9                                             # edge of the concrete path
SLAB_Z, SLAB_L, SLAB_W, SLAB_H = 0.600, 0.985, 0.200, 0.075   # slab bottom above the floor, slab size
CUBE, CUBE_H = 0.100, 0.065
PER_SLAB = 2                                           # plants per 1 m slab: pitch 0.5 m, 2.5 stems per m2 (research_cucumber.md 6.1)
WIRE_Z, WIRE_DY, WIRE_SAG = 3.00, 0.45, 0.012          # crop wire height, distance from the row centre, sag between supports
RAIL_DY, RAIL_R, RAIL_Z = 0.25, 0.0255, 0.095          # pipe rail: +-0.25 m, 51 mm pipe, axis height
CROP_PIPE = (0.10, 1.06, 0.021)                        # white crop pipe of each gutter: |y| from the row centre, axis height, radius
NV = 3                                                 # variants of bed / slab texture
NLIT = 4                                               # variants of the litter module
ROWS = [ROW_PITCH * (i + 1) for i in range(9)]         # row centres; 8.0 m carries the posts of the house
PATHS = [ROW_PITCH * (i + .5) for i in range(10)]
CUBE_Z = SLAB_Z + SLAB_H - .003 + CUBE_H               # top of the growing cubes
_g = [(0, -.0225), (.020, -.0225), (.027, -.004), (.033, 0), (.078, 0), (.086, -.0085), (.103, -.0085), (.1115, .000), (.1195, .0400)]
GUT_PROF = np.array(_g + [(.1225 + .0030 * np.cos(a), .0405 + .0030 * np.sin(a)) for a in np.radians(np.linspace(180, -40, 7))] + [(.1240, .0345)])      # half section (|y|, z), z = 0 carries the slab
GUT_S = float(np.linalg.norm(np.diff(GUT_PROF, axis=0), axis=1).sum()) * 1000     # developed half width in mm
ss = T.ss


# ==== textures ======================================================================================
def _img(i, kind):
    d = f"{PBR}/{i}"; f = next(x for x in sorted(os.listdir(d)) if kind.lower() in x.lower() and x.lower().endswith((".jpg", ".png")) and x != i + ".png")
    return cv2.imread(f"{d}/{f}", cv2.IMREAD_COLOR)


def _mask(i, kind="Opacity"):
    return cv2.cvtColor(_img(i, kind), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def _fit(m, shape, reps=(1, 1), roll=None, flip=0):
    """Repeat a seamless square map reps = (down, across) times over an image of the given shape."""
    if flip & 1: m = m[:, ::-1]
    if flip & 2: m = m[::-1]
    h, w = shape[0] // reps[0], shape[1] // reps[1]; q = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA if w < m.shape[1] else cv2.INTER_CUBIC); q = np.tile(q, (reps[0] + 1, reps[1] + 1) + (1,) * (q.ndim - 2))[:shape[0], :shape[1]]
    return q if roll is None else np.roll(q, roll, (0, 1))


def _half(a):
    """Roughness maps at half resolution (video memory)."""
    return cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA) if a.shape[1] > 2048 else a


def _save(name, C, Z, R, px, d):
    os.makedirs(d, exist_ok=True); cv2.imwrite(f"{d}/{name}_albedo.jpg", T.srgb8(C)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]); cv2.imwrite(f"{d}/{name}_rough.jpg", _half(np.clip(R * 255 + .5, 0, 255).astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, 93])
    if Z is not None:
        n = T.normal_gl(Z, px); dit = np.random.default_rng(3).random(n.shape, dtype=np.float32); cv2.imwrite(f"{d}/{name}_normal.png", np.clip(np.floor((n * .5 + .5) * 255 + dit), 0, 255).astype(np.uint8)[..., ::-1])


def _flat(sh, rgb):
    C = np.empty(sh + (3,), np.float32); C[:] = T.lin(rgb); return C


def _to(C, rgb, m):
    return T.mix(C, np.broadcast_to(T.lin(rgb), C.shape), np.clip(m, 0, 1))


def _text(sh, items):
    """White-on-black text mask; items = (string, x_px, y_px, size_px, angle, bold)."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (sh[1], sh[0]), 0)
    for s, x, y, size, ang, bold in items:
        f = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRound" + ("B" if bold else "R") + ".ttf", int(size)); bb = f.getbbox(s); t = Image.new("L", (bb[2] + 8, bb[3] + 8), 0); ImageDraw.Draw(t).text((4, 4), s, 255, font=f)
        t = t.rotate(ang, expand=True, resample=Image.BICUBIC); im.paste(255, (int(x - t.width / 2), int(y - t.height / 2)), t)
    return np.asarray(im, np.float32) / 255


# developed section of a slab, starting at the bottom centre: +y side, top, -y side
SEC_R = .018
def slab_section(n=None, s=None):
    """(y, z, s) of the developed slab section with rounded edges (bottom centre, -y side, top, +y side); perimeter SEC_P."""
    w, h, r = SLAB_W / 2, SLAB_H, SEC_R; q = np.pi / 2; k = 16; P = [(0, 0)]
    for cx, cz, a0 in ((w - r, r, -q), (w - r, h - r, 0), (-w + r, h - r, q), (-w + r, r, 2 * q)):
        P += [(cx + r * np.cos(a), cz + r * np.sin(a)) for a in a0 + np.linspace(0, q, k)]
    P = np.array(P + [(0, 0)]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s is None: s = np.linspace(0, L[-1], n)
    return -np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1]), s, L[-1]


SEC_P = slab_section(8)[3]
HOLES = [(j + .5) / PER_SLAB for j in range(PER_SLAB)]                                       # plant places along the slab, fraction of 1 m


def tex_slab(v, d):
    """White PE sleeve of a coir slab: 1.0 m x SEC_P (developed, image top = end of the perimeter)."""
    W, px = 4096, 1000 / 4096; hh = int(SEC_P * 1000 / px) // 2 * 2; sh = (hh, W); S = 1000 + 100 * v; r = np.random.default_rng(S)
    y, x = np.mgrid[0:hh, 0:W].astype(np.float32); s = (hh - 1 - y) * px; x = x * px; sP = SEC_P * 1000; top = sP / 2                      # mm
    lo, mid, fine = T.fbm(sh, px, 500, 40, 1.8, seed=S + 1), T.fbm(sh, px, 60, 2, 1.4, seed=S + 2), T.fbm(sh, px, 6, .5, .9, seed=S + 3)
    # relief: foil creases (scan) + long folds that start at the sealed ends + single sharp creases
    foil = _fit(_mask("Foil003", "Displacement"), sh, (1, 2), tuple(r.integers(0, 2000, 2))); foil = foil - foil.mean(); end = np.minimum(x, 1000 - x)
    f1 = T.fbm(sh, px, 90, 5, 1.7, (7, 1), S + 4); gather = -np.abs(T.warp(f1, 10 * lo, 7 * lo, px)) * np.exp(-end / 60)
    # diagonal drag folds of a loose sleeve: ridged noise in a sheared domain, only in patches
    drag = np.zeros(sh, np.float32)
    for k, sg in enumerate((1, -1)):
        f = T.warp(T.fbm(sh, px, 160, 9, 1.75, (5, 1), S + 6 + k), np.zeros(sh, np.float32), sg * 55 * np.sin(x / 1000 * 2 * np.pi * 3 + r.uniform(0, 6)).astype(np.float32), px); drag += -np.abs(f) ** .8 * ss(T.fbm(sh, px, 380, 60, 1.7, seed=S + 9 + k), -.1, 1.3)
    Z = 3.0 * foil + 1.3 * gather + 2.3 * drag + .50 * T.fbm(sh, px, 260, 50, 2.0, (1.5, 1), S + 5)
    q = np.zeros(sh, np.float32)
    for _ in range(46):                                                                    # handling creases
        x0, y0, a, L = r.uniform(0, W), r.uniform(0, hh), r.normal(0, .8) + (np.pi / 2 if r.random() < .35 else 0), r.uniform(60, 420); t = np.linspace(0, 1, 9); c = np.cumsum(r.normal(0, .10, 9)); pts = np.stack([x0 + L * t * np.cos(a + c), y0 + L * t * np.sin(a + c)], 1); m = np.zeros(sh, np.uint8); cv2.polylines(m, [np.round(pts * 8).astype(np.int32)], False, 255, 1, cv2.LINE_AA, 3); q = np.maximum(q, m.astype(np.float32) / 255 * r.uniform(.4, 1))
    Z += .9 * cv2.GaussianBlur(q, (0, 0), 1.4 / px) * 3 + .35 * cv2.GaussianBlur(q, (0, 0), .35 / px)
    C = _flat(sh, [226, 229, 228]); C *= (1 + .012 * lo + .004 * mid)[..., None]; crease = np.clip(cv2.GaussianBlur(q, (0, 0), .3 / px) * 1.4, 0, 1); C = _to(C, [196, 200, 201], .5 * crease); R = .30 + .05 * crease + .02 * lo + .012 * fine
    # printed text on both upper edges and one side
    tx = _text(sh, [(t, px_ / px, hh - sv / px, 11 / px, ang, True) for px_, sv, t, ang in ((168, top + 68, "COIR GROW SLAB", 0), (430, top + 68, "100 x 20 x 7.5 cm", 0), (690, top + 68, "COIR GROW SLAB", 0), (905, top + 68, "LOT " + str(2600 + 17 * v), 0), (300, top - 66, "THIS SIDE UP", 180), (720, top - 66, "COIR GROW SLAB", 180), (905, top - 66, "KEEP DRY", 180))] + [(t, px_ / px, hh - sv / px, 27 / px, ang, True) for px_, sv, t, ang in ((255, 139, "COIR GROW SLAB", 0), (690, 139, "COIR GROW SLAB", 0), (310, sP - 139, "COIR GROW SLAB", 180), (745, sP - 139, "COIR GROW SLAB", 180))])
    mk = np.zeros(sh, np.uint8)                                                             # plain mark in front of the text on the sides: roof over a square with a notch
    for cx, sv, g in ((108, 139, 1), (543, 139, 1), (457, sP - 139, -1), (892, sP - 139, -1)):
        for P_ in (((-15, 2), (15, 2), (15, 15), (3, 5), (-15, 15)), ((-15, -1), (13, -15), (-15, -15)), ((6, -4), (15, 0), (15, -15))): cv2.fillPoly(mk, [np.round(np.array([((cx + g * a) / px, hh - (sv + g * b) / px) for a, b in P_]) * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    tx = np.maximum(tx, mk.astype(np.float32) / 255)
    tx *= ss(mid + .4 * fine + .4 * lo, -2.7, -1.1); C = _to(C, [22, 100, 60], .88 * tx)
    # dust, dried splashes
    dust = _fit(_mask("SurfaceImperfections015"), sh, (1, 2), tuple(r.integers(0, 2000, 2))) * .8 + _fit(_mask("SurfaceImperfections016"), sh, (1, 2), tuple(r.integers(0, 2000, 2)), 1) * .5; up = np.exp(-((s - top) / 95) ** 4)
    C = _to(C, [170, 158, 136], .30 * dust * ss(lo, -1.6, 1.8) * (.45 + .55 * up)); R += .22 * dust * (.5 + .5 * up)
    # plant openings: coir visible in a ragged square cut, brown wash and algae around it
    stripe = ss(-np.abs(x - 935 - .05 * (s - top)), -9, -8.4) + ss(-np.abs(x - 912 - .05 * (s - top)), -3, -2.5); C = _to(C, [38, 104, 104], .72 * np.clip(stripe, 0, 1) * ss(mid + .5 * lo, -2.2, -.4))
    grime = ss(lo + .45 * mid + .25 * fine, .1, 2.4); C = _to(C, [134, 116, 88], .42 * grime); R += .12 * grime
    al = np.zeros(sh, np.float32); br = np.zeros(sh, np.float32); cut = np.zeros(sh, np.float32)
    for h in HOLES:
        dx, dy = np.abs(x - h * 1000), np.abs(s - top); jag = r.normal(0, 1.6, 4); e = np.maximum(np.where(x > h * 1000, dx - jag[0], dx - jag[1]), np.where(s > top, dy - jag[2], dy - jag[3])) - 51.5 - .30 * mid - .6 * np.sin((x + 2.3 * s) / 23); cut = np.maximum(cut, ss(-e, -.25, .35)); rr = np.hypot(x - h * 1000 - r.normal(0, 12), s - top - r.normal(0, 10)); k = r.uniform(.45, 1.1)
        br = np.maximum(br, k * np.exp(-np.clip(rr - 58, 0, 400) / 26) * ss(mid + .6 * lo, -1.2, 1.4)); al = np.maximum(al, r.uniform(.3, 1.1) * np.exp(-np.clip(rr - 60, 0, 400) / 20) * ss(T.fbm(sh, px, 45, 2, 1.4, seed=S + int(h * 50)), -.3, 1.3))
    # runs over the edges: brown drain water from the openings and the slits, on both sides
    lk = _mask("Leaking003"); side = np.zeros(sh, np.float32); n = int(62 / px)
    for c0, fl in ((104, 0), (sP - 104 - 62, 1)):                                          # sides in s; water runs towards the bottom edge
        q = cv2.resize(lk, (W // 2, n), interpolation=cv2.INTER_AREA); q = np.concatenate([q, q[:, ::-1]], 1); q = np.roll(q, r.integers(W), 1) * ss(T.fbm((n, W), px, 200, 20, 1.6, (1, .3), S + 40 + fl), .0, 1.5) * ss(np.arange(n, dtype=np.float32)[:, None] * px + 5 * T.fbm((n, W), px, 30, 2, 1.4, seed=S + 44 + fl), 0, 22); a = hh - int((c0 + 62) / px); side[a:a + n] = np.maximum(side[a:a + n], q if fl == 0 else q[::-1])
    C = _to(C, [122, 92, 58], .52 * side); R += .15 * side; C = _to(C, [128, 98, 62], .55 * br); C = _to(C, [96, 108, 52], .62 * al); C = _to(C, [52, 62, 30], .5 * ss(al, .55, 1.0)); R += .2 * al
    # drain slits near the lower edges with algae and stains
    slit = np.zeros(sh, np.uint8)
    for sd in (0, 1):
        for xs in np.array([.17, .40, .62, .84]) * 1000 + r.normal(0, 18, 4):
            s0 = 108 + r.uniform(-2, 5); L = r.uniform(26, 42); a = r.normal(1.15, .1) * r.choice([1, -1]); pts = np.array([[xs, s0], [xs + L * np.cos(a), s0 + abs(L * np.sin(a))]]); pts[:, 1] = pts[:, 1] if sd == 0 else sP - pts[:, 1]; cv2.polylines(slit, [np.round(np.stack([pts[:, 0] / px, hh - pts[:, 1] / px], 1) * 8).astype(np.int32)], False, 255, int(1.6 / px), cv2.LINE_AA, 3)
    sl = slit.astype(np.float32) / 255; halo = cv2.GaussianBlur(sl, (0, 0), 6 / px) * 5; C = _to(C, [104, 84, 46], .7 * np.clip(halo, 0, 1) * ss(mid, -1, 1)); C = _to(C, [22, 18, 14], sl); Z -= .8 * sl
    # coir crumbs near the openings
    for _ in range(620):
        q = 52 + r.exponential(26); an = r.uniform(0, 2 * np.pi); h = HOLES[r.integers(len(HOLES))] * 1000 + q * np.cos(an) * 1.25; sy = top + q * np.sin(an) * .95; a, b = int(hh - sy / px), int(h / px) % W
        if 4 < a < hh - 4: cv2.ellipse(C, (b, a), (max(1, int(min(r.lognormal(-.5, .7), 4.5) / px)), max(1, int(min(r.lognormal(-1.5, .5), 1.2) / px))), r.uniform(0, 180), 0, 360, (T.lin(r.choice([54, 40, 74]) * np.array([1, .72, .5])) * 1.0).tolist(), -1, cv2.LINE_AA)
    su = GH.prep("substrate_coco_peat", "substrate_coco_peat_v1"); q = T.lin(_fit(cv2.imread(su["albedo"]), (2048, 2048))[..., ::-1].astype(np.float32)); q = np.tile(q, (2, 2, 1))[:hh, :W]; C = T.mix(C, q, cut); hz = _fit(cv2.imread(su["albedo"].replace("albedo", "height"), -1).reshape(4096, 4096, -1)[..., 0].astype(np.float32), (2048, 2048)); hz = np.tile((hz - hz.mean()) / hz.std(), (2, 2))[:hh, :W]; R = R * (1 - cut) + .95 * cut; Z += 1.1 * cut * hz
    # weld at both ends: dimpled band
    w = np.exp(-((end - 6) / 3.5) ** 4); Z += w * .12 * np.sin(x * 2 * np.pi / 1.6) * np.sin(s * 2 * np.pi / 1.6); C = _to(C, [208, 211, 210], .5 * w)
    g = T.blur(Z * (1 - cut), 7, px); np.save(f"{d}/slab_{v}_relief.npy", cv2.resize(g, (512, 266), interpolation=cv2.INTER_AREA).astype(np.float32))          # coarse part becomes geometry
    np.save(f"{d}/slab_{v}_cut.npy", cv2.resize(cut, (512, 266), interpolation=cv2.INTER_AREA).astype(np.float32)); _save(f"slab_{v}", C, Z - .75 * g, np.clip(R, .2, .97), px, d); return f"slab_{v}"


def _cube_print(sh, px, h1, r):
    """Mask of the print on the cube film: staggered rows of a small unreadable mark (dark square, two or three thin strokes), 4 bands."""
    m = np.zeros(sh, np.uint8); q = lambda p: np.round(np.array(p) / px * 8).astype(np.int32)
    for b in range(4):
        y0, tilt, dx, dy = b * h1 * px, r.uniform(-.10, .10), r.uniform(17.5, 19.5), r.uniform(9.8, 11.0); ph = r.uniform(0, dx); g = 1.42
        for i in range(-3, 12):
            for j in range(-1, int(400 / dx) + 2):
                cx, cy = ph + (j + .5 * (i % 2)) * dx, 2 + i * dy + tilt * ((j * dx) % 100 - 50)
                if not 1 < cy < 62: continue
                k = r.uniform(.75, 1); P = lambda u, v: (cx + g * (u + .25 * v), y0 + cy - g * v); cv2.fillPoly(m, [q([P(-3.6, 1.1), P(-1.3, 1.1), P(-1.3, -.9), P(-3.6, -.9)])], int(255 * k), cv2.LINE_AA, 3)
                for a, e, v in ((-.6, 4.2, .85), (-.6, 3.1, -.75), (-3.4, 2.2, -2.3)): cv2.polylines(m, [q([P(a, v), P(e + r.normal(0, .2), v)])], False, int(235 * k), max(1, round(.72 / px)), cv2.LINE_AA, 3)
    return m.astype(np.float32) / 255


def tex_cube(d):
    """tops: 4 x 4 cells of 0.1 m (rockwool under moss, plant hole); sides: 4 bands of 0.4 x 0.065 m of white printed film."""
    N = 2048; px = 400 / N; sh = (N, N); r = np.random.default_rng(5); y, x = np.mgrid[0:N, 0:N].astype(np.float32) * px; n = 100
    w1, w2 = 5 * T.fbm(sh, px, 20, 3, 1.6, seed=31), 5 * T.fbm(sh, px, 20, 3, 1.6, seed=32); fib = .8 * T.warp(T.fbm(sh, px, 6, .5, 1.0, (3, 1), 1), w1, 2.2 * w2, px) + .8 * T.warp(T.fbm(sh, px, 6, .5, 1.0, (1, 3), 2), 2.2 * w2, w1, px) + .7 * T.fbm(sh, px, 3, .4, .8, seed=33); lump = T.fbm(sh, px, 24, 2, 1.5, seed=3); mid = T.fbm(sh, px, 30, 1, 1.4, seed=4)
    C = _flat(sh, [112, 92, 58]); C *= np.clip(1 + .12 * fib + .16 * lump, .3, 2)[..., None]; k = np.kron(r.uniform(.45, 1.0, (4, 4)), np.ones((N // 4, N // 4))).astype(np.float32); cx, cy = (x % n) - 50, (y % n) - 50; rr = np.hypot(cx, cy)
    # moss: cushions of 4-12 mm with a fine velvet, brown and bare in places, wettest around the plant hole
    cu = T.fbm(sh, px, 13, 2.2, 1.7, seed=41); vel = T.fbm(sh, px, 1.6, .25, .6, seed=42); big = T.fbm(sh, px, 45, 6, 2.0, seed=21); wet = ss(-rr + 10 * mid, -48, -8); a = np.clip(1.25 * k - .12 + .22 * big + .14 * cu, 0, 1.2); mo = ss(a, .30, .62)
    C = _to(C, [66, 52, 34], .75 * wet); C = _to(C, [66, 80, 30], .95 * mo); C = _to(C, [42, 58, 22], .9 * ss(a + .10 * cu, .55, .95)); C = _to(C, [24, 32, 14], .85 * ss(-cu + .5 * wet, .35, 1.5) * mo); C = _to(C, [104, 116, 44], .55 * ss(cu + .35 * vel, .9, 2.2) * mo); C *= np.clip(1 + (.05 + .16 * mo) * vel + .05 * fib, .35, 1.8)[..., None]
    br = ss(T.fbm(sh, px, 22, 2, 1.6, seed=43) - .5 * k, .5, 1.5); C = _to(C, [70, 48, 28], .75 * br); edge = np.maximum(np.abs(cx), np.abs(cy)); C = _to(C, [186, 180, 158], .45 * ss(edge + 2 * mid, 42, 48) * ss(T.fbm(sh, px, 14, 1, 1.2, seed=8), .8, 1.8))
    hole = ss(-rr - 1.2 * lump, -13.5, -11.5); C = _to(C, [22, 18, 12], hole); Z = (.18 * fib * (1 - mo) + .75 * cu * mo + .10 * vel * mo + .35 * lump) * (1 - hole); R = np.clip(.93 - .22 * wet * (1 - .5 * mo), .3, .95) * np.ones(sh, np.float32)
    _save("cube_top", C, Z, R, px, d)
    sh = (1332, 2048); px = 400 / 2048; h1 = 333; yy = (np.arange(1332, dtype=np.float32)[:, None] % h1) * px; lo, mid, fine = T.fbm(sh, px, 90, 12, 1.6, seed=11), T.fbm(sh, px, 24, 1, 1.4, seed=12), T.fbm(sh, px, 5, .8, 1.0, seed=13)
    # the thin film shows the wet rockwool where it sticks to it, stays white where it stands off
    C = _flat(sh, [228, 228, 222]); C *= (1 + .012 * lo)[..., None]; stick = ss(lo + .35 * mid, -.1, 1.3); C = _to(C, [196, 194, 176], .55 * stick); pr = _cube_print(sh, px, h1, r) * ss(mid + .5 * fine + .4 * lo, -2.7, -1.1); C = _to(C, [34, 40, 50], .90 * pr); R = .30 + .10 * stick + .02 * mid
    dust = _fit(_mask("SurfaceImperfections015"), (2048, 2048), (2, 2))[:1332]; C = _to(C, [172, 160, 136], .30 * dust); lk = np.concatenate([np.roll(cv2.resize(_mask("Leaking003"), (2048, h1)), 531 * i, 1) for i in range(4)]); C = _to(C, [134, 108, 68], .25 * lk * ss(lo, -.8, 1.4))
    g = ss(-yy + 1.6 * mid + 1.6 * lo + .8 * fine, -6.0, -.5); C = _to(C, [120, 122, 70], .60 * ss(g, 0, .6)); C = _to(C, [66, 74, 34], .75 * ss(g, .45, 1)); C = _to(C, [108, 86, 54], .45 * ss(yy + 3 * mid + 2 * lo, 58, 66)); R += .25 * g + .10 * lk + .15 * dust
    foil = _fit(_mask("Foil003", "Displacement"), sh, (2, 3)); _save("cube_side", C, 1.6 * (foil - foil.mean()) + .25 * lo, np.clip(R, .2, .95), px, d); return "cube"


def tex_rail(d):
    """White painted 51 mm heating pipe used as a rail: image x = around (0.160 m, 0 = top), y = 2.0 m along."""
    px = 2000 / 4096; sh = (4096, 328); r = np.random.default_rng(9); y, x = np.mgrid[0:4096, 0:328].astype(np.float32) * px; th = np.minimum(x, 328 * px - x)                  # mm from the top line
    lo, mid, fine = T.fbm(sh, px, 900, 60, 1.7, (1, 3), 1), T.fbm(sh, px, 50, 2, 1.4, (1, 2), 2), T.fbm(sh, px, 5, .9, .8, seed=3); lng = T.fbm(sh, px, 400, 1, 1.0, (1, 60), 4)
    C = _flat(sh, [216, 214, 203]); C *= (1 + .02 * lo + .01 * mid)[..., None]; R = .36 + .03 * mid; Z = .05 * mid
    dirt = ss(-th + 9 * mid + 6 * lo, -44, -10) * (.5 + .5 * ss(fine + .5 * lo, -1, 1)); C = _to(C, [138, 122, 94], .52 * dirt); R += .28 * dirt
    wear = ss(-th + 2.2 * mid + 2.0 * lo + 1.3 * lng, -9.5, -5.5) * ss(lng + 1.2 * lo + .5 * mid, -1.7, .1); C = _to(C, [112, 108, 101], .92 * wear); C *= (1 + .10 * lng * wear)[..., None]; R = R * (1 - wear) + (.34 + .05 * lng) * wear; Z -= .09 * wear
    rim = np.clip(cv2.GaussianBlur(wear, (0, 0), 1.6 / px) * 2 - 0, 0, 1) * (1 - wear); rust = rim * ss(mid + lo, -.2, 1.5) + ss(mid * .8 + fine * .35 + .6 * lo, 2.0, 2.5) * ss(-th, -55, -5); C = _to(C, [118, 66, 34], .8 * np.clip(rust, 0, 1)); R += .35 * np.clip(rust, 0, 1); Z += .08 * np.clip(rust, 0, 1)
    sc = _fit(_mask("Scratches003"), (4096, 4096), (2, 2))[:, 300:628]; C = _to(C, [126, 122, 114], .5 * sc); runs = ss(T.fbm(sh, px, 60, 2, 1.3, (9, 1), 7), 1.2, 2.2) * ss(th, 18, 40); C = _to(C, [122, 88, 54], .35 * runs)
    _save("rail", C, Z, np.clip(R, .2, .95), px, d); return "rail"


def tex_gutter_floor(d):
    """Inside of the gutter below the slabs: drain water film, algae, coir dust; 1.0 m along x 0.25 m across."""
    px = 1000 / 2048; sh = (512, 2048); lo, mid, fine = T.fbm(sh, px, 300, 30, 1.7, (3, 1), 1), T.fbm(sh, px, 50, 2, 1.4, (2, 1), 2), T.fbm(sh, px, 6, .9, .9, seed=3); v = np.abs(np.arange(512, dtype=np.float32)[:, None] - 256) * px
    C = _flat(sh, [196, 194, 180]); a = ss(-v + 26 * lo + 14 * mid, -110, 10); C = _to(C, [122, 106, 62], .8 * a); C = _to(C, [66, 74, 34], .85 * ss(a + .25 * mid + .2 * lo, .5, 1.1)); C = _to(C, [30, 34, 18], .7 * ss(a + .3 * mid, .95, 1.3)); R = .55 + .1 * mid - .3 * ss(a, .7, 1); Z = .15 * mid + .06 * fine
    _save("gutter_floor", C, Z, np.clip(R, .12, .9), px, d); return "gutter_floor"


def tex_gutter_row(d):
    """Gutter sheet, 1.0 m along x 0.25 m of developed half section (image bottom = channel, 0.20 m = rolled lip): soiled lip, brown runs, algae in the channel."""
    b = GH.prep("gutter_white_plastic", "gutter_white_trim_v2"); o = 512; hh, W = 1024, 4096; px = 1000 / W; C = T.lin(cv2.imread(b["albedo"])[o:o + hh, :, ::-1].astype(np.float32)); R = cv2.imread(b["rough"], 0)[o:o + hh].astype(np.float32) / 255; sh = (hh, W); s = (hh - 1 - np.arange(hh, dtype=np.float32)[:, None]) * px
    lo, mid, fine = T.fbm(sh, px, 500, 40, 1.8, (1.5, 1), 1), T.fbm(sh, px, 50, 2, 1.4, seed=2), T.fbm(sh, px, 5, .6, .9, seed=3); lip = GUT_S - 6; n = int(60 / px); q = cv2.resize(_mask("Leaking003"), (W // 2, n), interpolation=cv2.INTER_AREA); q = np.roll(np.concatenate([q, q[:, ::-1]], 1), 700, 1); k = np.zeros(sh, np.float32); a = hh - int(lip / px); k[a:a + n] = q * ss(np.arange(n, dtype=np.float32)[:, None] * px, 0, 6)
    C = _to(C, [126, 96, 60], .62 * k * ss(lo, -1.0, 1.4)); soil = ss(-np.abs(s - lip) + 5 * lo + 5 * mid + 2 * fine, -9, 3); C = _to(C, [112, 86, 56], .62 * soil); C = _to(C, [62, 48, 34], .5 * ss(soil * (1 + .3 * mid), .75, 1.2)); ch = ss(-s + 16 * lo + 9 * mid, -118, -20); C = _to(C, [120, 108, 66], .5 * ch); C = _to(C, [66, 74, 38], .55 * ss(ch + .2 * mid, .6, 1.1)); C = _to(C, [150, 134, 104], .30 * ss(lo + .5 * mid, -.4, 2)); R = R + .25 * soil + .15 * k - .1 * ch
    n = f"{d}/gutter_row"; cv2.imwrite(n + "_albedo.jpg", T.srgb8(C)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]); cv2.imwrite(n + "_rough.jpg", _half(np.clip(R * 255, 50, 245).astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, 93]); cv2.imwrite(n + "_normal.png", cv2.imread(b["normal"])[o:o + hh]); return "gutter_row"


def tex_steel_white(d):
    """White painted structural steel with dust, drips and a few rust chips; 1 x 1 m, vertical = image vertical."""
    N = 2048; px = 1000 / N; sh = (N, N); lo, mid, fine = T.fbm(sh, px, 700, 60, 1.8, seed=1), T.fbm(sh, px, 60, 2, 1.4, seed=2), T.fbm(sh, px, 5, .9, .8, seed=3); C = _flat(sh, [220, 222, 219]); C *= (1 + .012 * lo + .006 * mid)[..., None]; R = .40 + .02 * mid
    dust = _fit(_mask("SurfaceImperfections015"), sh, (2, 2)); C = _to(C, [160, 150, 130], .30 * dust * ss(lo, -1.4, 1.8)); R += .2 * dust; runs = ss(T.fbm(sh, px, 40, 1.5, 1.3, (1, 14), 5), 1.1, 2.6); C = _to(C, [142, 122, 90], .34 * runs); chip = ss(T.fbm(sh, px, 26, 1.2, 1.25, seed=6) + .5 * lo, 3.0, 3.25); C = _to(C, [112, 74, 48], .8 * chip); Z = .12 * mid + .03 * fine - .1 * chip; R += .35 * chip
    _save("steel_white", C, Z, np.clip(R, .2, .95), px, d); return "steel_white"


def tex_pipe(d):
    """Old cream-white crop pipe, 4.0 m along (image vertical) x once around (image x = 0 is the top line). Mostly clean paint with a dust film on top,
    rust only at two damaged places, small stains at the saddles (0.667, 2.0, 3.333 m) and at the joints (0, 1.333, 2.667 m): shifts by 1.333 m
    and mirror images keep saddles and joints in place."""
    from scipy.ndimage import gaussian_filter1d
    H_, W_ = 8192, 272; px = 4000 / H_; sh = (H_, W_); y, x = np.mgrid[0:H_, 0:W_].astype(np.float32) * px; per = W_ * px; th = np.minimum(x, per - x); r = np.random.default_rng(37)          # th = mm from the top line
    lo, mid, fine = T.fbm(sh, px, 900, 60, 1.8, (1, 2), 31), T.fbm(sh, px, 50, 2, 1.4, seed=32), T.fbm(sh, px, 5, .9, .8, seed=33); C = _flat(sh, [214, 211, 199]); C *= (1 + .020 * lo + .012 * mid)[..., None]; R = .40 + .03 * mid; C = _to(C, [198, 188, 160], .35 * ss(lo, .2, 2))
    dust = _fit(_mask("SurfaceImperfections015"), (1024, 272), (1, 1)); dust = np.tile(dust, (8, 1)); top = ss(-th + 5 * lo + 3 * mid, -36, -8); C = _to(C, [168, 156, 128], (.16 + .40 * top) * (.45 + .55 * dust)); R += .30 * top + .12 * dust; C = _to(C, [120, 104, 78], .30 * top * ss(fine + .6 * mid, .9, 2.0))
    dy = lambda c: np.abs((y - c + 2000) % 4000 - 2000); wide = T.fbm(sh, px, 160, 14, 1.6, seed=36); b = T.fbm(sh, px, 26, 1.2, 1.35, (1.3, 1), 35)
    # damaged places: paint blisters off, rust and brown stains around it
    bad = np.maximum(np.exp(-(dy(1390) / 170) ** 4), .9 * np.exp(-(dy(2890) / 300) ** 4)) * ss(wide, -.7, .9) * ss(T.fbm(sh, px, 90, 20, 1.6, seed=38), -.6, .8); q = b + 1.9 * bad; chip = ss(q, 3.05, 3.25) * (bad > .12)
    # saddles and joints: thin rust ring, three strengths
    for c, k in ((666.7, .9), (2000, .35), (3333.3, .55), (0, .55), (1333.3, 1.0), (2666.7, .4)): t = dy(c); ring = k * np.exp(-((y - c + 2000) % 4000 - 2003 + 1.5 * mid) ** 2 / 9) * ss(b + .5 * fine, .1, 1.5); chip = np.maximum(chip, ss(ring, .50, .75)); bad = np.maximum(bad, .75 * k * np.exp(-(t / 16) ** 2))
    for _ in range(24):                                                                    # single knocks
        a, e, s = r.uniform(0, 4000), r.uniform(0, per), float(np.clip(r.lognormal(.35, .55), .7, 4.2)); chip = np.maximum(chip, ss(-np.hypot(dy(a) * r.uniform(.5, 1), np.abs((x - e + per / 2) % per - per / 2)) - .8 * fine, -s, -s + .8))
    halo = np.clip(cv2.GaussianBlur(chip, (0, 0), 3.0 / px) * 1.9, 0, 1) * ss(mid, -1.4, 1.0); st = np.clip(.62 * halo + .30 * bad * ss(b + .4 * wide, .1, 1.7), 0, 1); C = _to(C, [172, 126, 74], st)
    # drips: rusty water runs round the pipe to its lowest line below the bad places
    run = T.fbm(sh, px, 70, 1.6, 1.3, (14, 1), 39); src = gaussian_filter1d(np.clip(chip * 2 + .25 * bad, 0, 1).max(1), 5 / px, mode="wrap")[:, None]; C = _to(C, [150, 106, 62], .55 * ss(run + 1.0 * src, 1.5, 2.8) * ss(th, 16, 44) * np.clip(1.6 * src, 0, 1)); C = _to(C, [134, 116, 86], .22 * ss(run, .9, 2.4) * ss(th, 26, 60))
    C = _to(C, [92, 54, 32], .92 * chip); C = _to(C, [48, 32, 24], .6 * chip * ss(fine + .5 * mid, .5, 1.6)); sc = _fit(_mask("Scratches003"), (2048, 2048), (2, 2))[:, 300:572]; C = _to(C, [160, 154, 140], .35 * np.tile(sc, (4, 1))); Z = .08 * mid + .02 * fine - .16 * chip + .07 * chip * fine + .10 * np.clip(halo - chip, 0, 1); R += .45 * chip + .15 * st
    _save("pipe_worn", C, Z, np.clip(R, .2, .95), px, d); print("pipe: chipped area %.2f %%" % (100 * float((chip > .5).mean())), flush=True); return "pipe_worn"


def tex_concrete(v, d):
    """Headland path tile 4.0 m (image x = Y of the house) x 3.0 m with cross joint, wheel tracks, stains."""
    W, hh = 4096, 3072; px = 4000 / W; sh = (hh, W); S = 40 + 10 * v; y, x = np.mgrid[0:hh, 0:W].astype(np.float32) * px; lo, mid, fine = T.fbm(sh, px, 1800, 150, 1.8, seed=S), T.fbm(sh, px, 260, 6, 1.5, seed=S + 1), T.fbm(sh, px, 14, 2, .8, seed=S + 2)
    b = np.float32(cv2.resize(_img("Concrete034", "Color"), (W, W // 2), interpolation=cv2.INTER_CUBIC))[..., ::-1]; b = np.concatenate([b, b[::-1]])[:hh]; C = T.lin(np.clip(b * [.93, .92, .885], 0, 255)); g = np.float32(cv2.resize(_img("dirty_concrete", "diff"), (hh, hh)))[..., ::-1] / 255; g = np.roll(np.concatenate([g, g], 1), 777 * v, 1)[:, :W]; g = g / np.median(g, (0, 1))
    C = C * np.clip(g, .25, 1.35) ** 1.5; C *= (1 + .05 * lo + .03 * mid + .03 * fine)[..., None]; R = .72 + .06 * mid - .10 * ss(lo, 0, 1.5); Z = .35 * mid * .4 + .10 * fine
    tr = np.zeros(sh, np.float32)
    for c, w, k in ((820 + 60 * v, 95, .6), (1420, 110, .8), (1900 - 70 * v, 90, .55), (2350, 70, .4)):
        q = np.exp(-((y - c - 26 * np.sin(x / 4000 * 2 * np.pi + c)) / w) ** 4); tr = np.maximum(tr, k * q * ss(T.fbm(sh, px, 900, 10, 1.5, (6, 1), S + int(c) % 7 + 3), -1.0, 1.6))
    C = _to(C, [84, 80, 72], .42 * tr); R -= .12 * tr; f = T.fbm(sh, px, 700, 14, 1.8, seed=S + 11); damp = ss(f + .10 * mid, .7, 2.3); C *= (1 - .34 * damp)[..., None]; R -= .25 * damp
    gr = ss(T.fbm(sh, px, 120, 8, 1.5, seed=S + 12) + .4 * lo, 1.7, 2.4); C = _to(C, [74, 80, 46], .35 * gr)
    j = np.abs(x - 2000 - 1.5 * mid * .4); cut = ss(-j, -3.6, -2.4); C = _to(C, [40, 37, 32], .92 * cut); C = _to(C, [92, 82, 66], .45 * np.exp(-j / 16) * (1 - cut)); Z -= 3 * cut; R += .2 * cut
    cr = np.zeros(sh, np.uint8); r = np.random.default_rng(S)
    for _ in range(2):
        p = np.array([r.uniform(0, W), 0 if r.random() < .5 else hh], float); a = r.uniform(.9, 2.2) * (1 if p[1] == 0 else -1); P = [p.copy()]
        for _ in range(60): a += r.normal(0, .16); p = p + 32 * np.array([np.cos(a), np.sin(a)]); P.append(p.copy())
        cv2.polylines(cr, [np.round(np.array(P) * 8).astype(np.int32)], False, 255, 1, cv2.LINE_AA, 3)
    cr = cv2.GaussianBlur(cr.astype(np.float32) / 255, (0, 0), .7); C = _to(C, [44, 40, 34], np.clip(1.3 * cr, 0, .85)); Z -= .8 * cr
    _save(f"concrete_{v}", C, Z, np.clip(R, .25, .95), px, d); return f"concrete_{v}"


def tex_cloth_row(v, d):
    """Ground cloth strip under a double row, 2.0 m along x 0.90 m: the woven cloth of prepared/ with algae, drain water and soil below the gutters."""
    b = GH.prep("ground_cloth_white", f"ground_cloth_white_v{v + 1}"); W, hh = 4096, 1844; px = 2000 / W; o = 300 + 900 * v; C = T.lin(cv2.imread(b["albedo"])[o:o + hh, :, ::-1].astype(np.float32)); R = cv2.imread(b["rough"], 0)[o:o + hh].astype(np.float32) / 255; sh = (hh, W); S = 60 + 20 * v
    y = np.abs(np.arange(hh, dtype=np.float32)[:, None] - hh / 2) * px; lo, mid, fine = T.fbm(sh, px, 900, 60, 1.8, (1.5, 1), S), T.fbm(sh, px, 160, 4, 1.45, (1.6, 1), S + 1), T.fbm(sh, px, 9, 1, .9, seed=S + 2); band = np.exp(-((y - 235) / 120) ** 2) + .55 * np.exp(-(y / 170) ** 2)
    a = np.clip(band * (.55 + .30 * lo + .22 * mid) + .06 * fine * band, 0, 1); C = _to(C, [172, 158, 128], .70 * ss(a, .12, .6)); C = _to(C, [128, 120, 90], .50 * ss(a + .10 * mid, .38, .85)); C = _to(C, [74, 68, 50], .34 * ss(a + .12 * mid + .05 * fine, .78, 1.2)); R = R - .16 * ss(a, .6, 1); tan = np.exp(-((y - 215) / 150) ** 4) * ss(lo + .5 * mid, -1.3, 1.3) * ss(fine + .35 * T.fbm(sh, px, 3.5, .8, .6, seed=S + 9), -1.6, 1.4); C = _to(C, [164, 140, 106], .42 * tan)
    f = T.fbm(sh, px, 420, 12, 1.75, (1.4, 1), S + 5); rim = np.exp(-((f - .9) / .035) ** 2) * ss(mid, -1.2, .8); C = _to(C, [150, 116, 74], .5 * rim); C = _to(C, [176, 156, 122], .28 * ss(f, .9, 1.4)); soil = ss(T.fbm(sh, px, 60, 1.5, 1.15, seed=S + 7) + .5 * lo, 2.0, 2.7); C = _to(C, [70, 50, 34], .75 * soil); R += .1 * soil
    os.makedirs(d, exist_ok=True); n = f"{d}/cloth_row_{v}"; cv2.imwrite(n + "_albedo.jpg", T.srgb8(C)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]); cv2.imwrite(n + "_rough.jpg", _half(np.clip(R * 255, 40, 250).astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, 93]); cv2.imwrite(n + "_normal.png", cv2.imread(b["normal"])[o:o + hh]); return f"cloth_row_{v}"


def tex_plates(d):
    """Row number plates 1 to 10, cells 0.20 x 0.15 m, 5 across, 2 down."""
    px = .4; sh = (750, 2500); lo, mid = T.fbm(sh, px, 200, 20, 1.6, seed=1), T.fbm(sh, px, 30, 1, 1.3, seed=2); C = _flat(sh, [228, 228, 222]); C *= (1 + .015 * lo)[..., None]; bar = _flat(sh, [30, 92, 58]); y = np.arange(750)[:, None] % 375; x = np.arange(2500)[None] % 500
    C = T.mix(C, bar, ((y > 292) & (y < 352) & (x > 24) & (x < 476)).astype(np.float32)[..., None] * .95); it = []; wt = []
    for i in range(10): cx, cy = (i % 5) * 500 + 250, (i // 5) * 375; it.append((str(i + 1), cx, cy + 152, 245, 0, True)); wt.append((f"오이  {i + 1}열", cx, cy + 322, 40, 0, True))
    C = _to(C, [24, 26, 30], .95 * _text(sh, it) * ss(mid, -2.4, -1.2)); C = _to(C, [226, 228, 222], .95 * _text(sh, wt)); dust = _fit(_mask("SurfaceImperfections015"), (sh[1], sh[1]), (3, 3))[:750]; C = _to(C, [150, 138, 112], .45 * dust); C = _to(C, [96, 100, 60], .4 * ss(y / 375 + .12 * mid, .86, 1.05)); C = _to(C, [118, 74, 44], .6 * ss(T.fbm(sh, px, 40, 3, 1.4, (1, 6), 5), 2.2, 2.8))
    _save("plates", C, .15 * lo, .36 + .3 * dust, px, d); return "plates"


def tex_board(d):
    """0.9 x 0.6 m white board with a work table and two sheets of paper (left 0.9 m), front of a fertiliser sack 0.45 x 0.6 m (right)."""
    px = .75; sh = (800, 1800); r = np.random.default_rng(12); lo, mid = T.fbm(sh, px, 300, 30, 1.7, seed=1), T.fbm(sh, px, 40, 1.5, 1.4, seed=2); y, x = np.mgrid[0:800, 0:1800].astype(np.float32); C = _flat(sh, [232, 233, 230]); C *= (1 + .012 * lo)[..., None]; bd = x < 1200; m = np.zeros(sh, np.uint8)
    for i in range(9): cv2.line(m, (60, 170 + 62 * i), (780, 170 + 62 * i), 255, 2)
    for i in range(6): cv2.line(m, (60 + 144 * i, 170), (60 + 144 * i, 170 + 62 * 8), 255, 2)
    C = _to(C, [40, 44, 60], .85 * m.astype(np.float32) / 255); it = [("작업 일지", 300, 60, 74, 0, True)] + [(s, 132 + 144 * i, 190, 34, 0, True) for i, s in enumerate(("구역", "적엽", "유인", "수확", "방제"))] + [(f"{i + 1}동", 132, 252 + 62 * i, 34, 0, False) for i in range(7)]; C = _to(C, [30, 34, 52], .9 * _text(sh, it))
    cells = r.permutation(28)[:17]; w = [(f"{r.integers(5, 9)}/{r.integers(1, 29)}", 276 + 144 * int(c % 4) + r.normal(0, 8), 252 + 62 * int(c // 4) + r.normal(0, 4), 36, r.normal(0, 5), False) for c in cells]; C = _to(C, [30, 60, 150], .85 * _text(sh, w[:11])); C = _to(C, [170, 36, 30], .85 * _text(sh, w[11:]))
    for x0, y0, a in ((850, 90, 3), (880, 440, -4)):                                       # sheets of paper with lines, held by magnets
        R_ = cv2.boxPoints(((x0 + 130, y0 + 150), (240, 300), a)); q = np.zeros(sh, np.uint8); cv2.fillPoly(q, [np.round(R_).astype(np.int32)], 255, cv2.LINE_AA); C = _to(C, [244, 243, 236], q.astype(np.float32) / 255); l = np.zeros(sh, np.uint8)
        for k in range(14): cv2.line(l, (x0 + 40, y0 + 40 + 17 * k), (x0 + 40 + int(r.uniform(60, 180)), y0 + 40 + 17 * k), 255, 3, cv2.LINE_AA)
        C = _to(C, [70, 72, 78], .6 * l.astype(np.float32) / 255); cv2.circle(C, (x0 + 130, y0 + 14), 14, T.lin([190, 40, 34]).tolist(), -1, cv2.LINE_AA)
    weave = .5 + .5 * np.sin(x * 2 * np.pi / 3.2) * np.sin(y * 2 * np.pi / 3.2); S = _flat(sh, [226, 227, 222]) * (1 - .05 * weave)[..., None]; band = ((y > 150) & (y < 520) & (x > 1240) & (x < 1760)).astype(np.float32); S = _to(S, [34, 92, 158], .92 * band); S = _to(S, [236, 238, 234], .95 * _text(sh, [("양액 비료", 1500, 210, 96, 0, True), ("A 제", 1500, 340, 110, 0, True)])); S = _to(S, [40, 44, 50], .85 * _text(sh, [("질산칼슘   20 kg", 1500, 570, 52, 0, True), ("습기를 피해 보관", 1500, 660, 34, 0, False)]))
    C = np.where(bd[..., None], C, S); dust = _fit(_mask("SurfaceImperfections015"), (1800, 1800), (2, 2))[:800]; C = _to(C, [150, 138, 112], .30 * dust * ss(lo, -1.2, 1.6)); _save("board", C, .10 * mid + .05 * weave * ~bd, np.clip(np.where(bd, .24, .55) + .25 * dust, .2, .95), px, d); return "board"


def tex_trap(name, rgb, d):
    """Four different sticky cards 0.10 x 0.25 m side by side: printed grid, glue sheen, dust, trapped insects."""
    px = 400 / 2048; sh = (1280, 2048); r = np.random.default_rng(len(name)); x = (np.arange(2048) * px) % 100; y = np.arange(1280)[:, None] * px; mid, lo = T.fbm(sh, px, 40, 2, 1.4, seed=1), T.fbm(sh, px, 160, 20, 1.6, seed=2); C = _flat(sh, rgb); C *= (1 + .03 * lo + .015 * mid)[..., None]
    line = ((np.abs((y + 12.5) % 25 - 12.5) < .25) | (np.abs((x[None] + 0) % 25 - 12.5) < .25)) & (x[None] > 4) & (x[None] < 96); C = _to(C, [40, 40, 36], .35 * line.astype(np.float32)); R = .24 + .12 * ss(mid, -1, 1.5); Z = .10 * mid
    dust = _fit(_mask("SurfaceImperfections016"), (2048, 2048), (3, 3))[:1280]; C = _to(C, [150, 136, 104], .28 * dust * ss(lo, -.8, 1.5))
    for _ in range(1100):                                                                  # whitefly, thrips, fungus gnats
        a, b = r.uniform(0, 2048), r.uniform(0, 1280); big = r.random() < .16; L = r.uniform(1.6, 3.2) if big else r.uniform(.5, 1.3); an = r.uniform(0, 180); col = T.lin([40, 32, 26] if big or r.random() < .55 else [206, 202, 186]).tolist(); cv2.ellipse(C, (int(a), int(b)), (max(1, int(L / 2 / px)), max(1, int(L / 5 / px))), an, 0, 360, col, -1, cv2.LINE_AA)
        if big:
            for q in (-35, 35): cv2.ellipse(C, (int(a + L / 4 / px * np.cos(np.radians(an + q))), int(b + L / 4 / px * np.sin(np.radians(an + q)))), (max(1, int(L / 2.6 / px)), max(1, int(L / 8 / px))), an + q, 0, 360, T.lin([120, 112, 88]).tolist(), -1, cv2.LINE_AA)
    _save("trap_" + name, C, Z, R, px, d); return "trap_" + name


def tex_crate(name, rgb, d):
    """Used crate plastic, 0.5 x 0.5 m tile: sun bleached patches, scuffs, soil dust, dried juice."""
    N = 2048; px = 500 / N; sh = (N, N); S = 200 + len(name); lo, mid, fine = T.fbm(sh, px, 300, 40, 1.8, seed=S), T.fbm(sh, px, 40, 1.5, 1.4, seed=S + 1), T.fbm(sh, px, 4, .5, .8, seed=S + 2); base = T.lin(rgb); C = np.empty(sh + (3,), np.float32); C[:] = base; C = T.mix(C, np.broadcast_to(base * .72 + .16, C.shape), np.clip(.35 + .28 * lo, 0, 1)); C *= (1 + .03 * mid)[..., None]
    sc = np.clip(_fit(_mask("Scratches003"), sh) + _fit(_mask("Scratches005"), sh, (2, 2)), 0, 1); C = T.mix(C, np.broadcast_to(base * .5 + .42, C.shape), .55 * sc); scuff = ss(T.fbm(sh, px, 60, 1, 1.2, (5, 1), S + 3) + .5 * lo, 1.3, 2.6); C = T.mix(C, np.broadcast_to(base * .5 + .36, C.shape), .5 * scuff)
    dust = _fit(_mask("SurfaceImperfections015"), sh); C = _to(C, [142, 122, 92], .55 * dust * ss(lo + .4 * mid, -1.2, 1.6)); mud = ss(T.fbm(sh, px, 50, 1, 1.3, seed=S + 4) + .4 * lo, 1.7, 2.6); C = _to(C, [96, 74, 52], .6 * mud); _save("crate_" + name, C, .10 * mid + .02 * fine - .06 * sc + .1 * mud, np.clip(.38 + .22 * dust + .12 * scuff + .3 * mud, .2, .95), px, d); return "crate_" + name


def _bake(a):
    f, args = a; return globals()[f](*args)


def bake_textures(outdir=OUT, workers=4, only=None):
    """Bake all textures of this module (about 40 s with 4 workers)."""
    from concurrent.futures import ProcessPoolExecutor
    d = os.path.join(outdir, "textures"); os.makedirs(d, exist_ok=True); jobs = [("tex_slab", (v, d)) for v in range(NV)] + [(f, (v, d)) for v in range(2) for f in ("tex_concrete", "tex_cloth_row")] + [(f, (d,)) for f in ("tex_cube", "tex_rail", "tex_gutter_floor", "tex_gutter_row", "tex_steel_white", "tex_pipe", "tex_plates", "tex_board")] + [("tex_crate", ("yellow", [226, 170, 28], d)), ("tex_crate", ("green", [52, 142, 66], d)), ("tex_crate", ("blue", [36, 84, 164], d)), ("tex_trap", ("yellow", [232, 200, 22], d)), ("tex_trap", ("blue", [28, 92, 176], d))]
    jobs = [j for j in jobs if only is None or any(o in j[0] for o in only)]
    with ProcessPoolExecutor(workers) as ex:
        for n in ex.map(_bake, jobs): print("texture", n, flush=True)



# ==== parts: helpers ================================================================================
def _mats(st, root, d):
    """Materials of this module; everything else comes from greenhouse.materials()."""
    t = lambda n, z=True: (f"{d}/{n}_albedo.jpg", f"{d}/{n}_rough.jpg", f"{d}/{n}_normal.png" if z else None); M = {}

    def tex(key, n, size, f=UM.pbr, **k):
        a, r, z = t(n); M[key] = lambda path: f(st, path, a, r, normal=z, uv_scale=(1 / size[0], 1 / size[1]), **k)

    def cc0(key, i, size, tint=None, f=UM.pbr, albedo=None, **k):
        m = GH.acg(i); M[key] = lambda path: f(st, path, albedo or m["albedo"], m["rough"], normal=m["normal"], uv_scale=(1 / size, 1 / size), albedo_tint=tint, **k)
    for v in range(NV): tex(f"slab_{v}", f"slab_{v}", (1.0, SEC_P), normal_strength=1.7)
    tex("cube_top", "cube_top", (.4, .4), UM.fabric); tex("cube_side", "cube_side", (.4, .26)); tex("rail", "rail", (.1602, 2.0)); tex("gutter_floor", "gutter_floor", (1.0, .25)); tex("gutter_row", "gutter_row", (1.0, .25)); tex("steel_white", "steel_white", (1.0, 1.0)); tex("pipe_worn", "pipe_worn", (2 * np.pi * CROP_PIPE[2], 4.0)); tex("concrete_0", "concrete_0", (4.0, 3.0), specular=.35); tex("concrete_1", "concrete_1", (4.0, 3.0), specular=.35)
    for k in ("yellow", "green", "blue"): tex("crate_" + k, "crate_" + k, (.5, .5))
    for v in range(2): tex(f"cloth_row_{v}", f"cloth_row_{v}", (2.0, .90), UM.fabric)
    tex("plates", "plates", (1.0, .30)); tex("board", "board", (1.35, .60)); cc0("wood", "Cardboard003", .5, (.95, .90, .82)); tex("trap_yellow", "trap_yellow", (.4, .25)); tex("trap_blue", "trap_blue", (.4, .25))
    pm = f"{ROOT}/assets_src/prepared/materials/metal"; cc0("zinc", "Metal039", .4, f=UM.metal, albedo=pm + "/galvanised_matt_albedo.png"); cc0("zinc_new", "Metal037", .4, f=UM.metal, albedo=pm + "/galvanised_new_albedo.png")
    cc0("paint_frame", "PaintedMetal012", 1.0, (.92, .60, .03)); cc0("tread", "Metal009", .3, (.5, .5, .5), UM.metal)
    for k, c in dict(plastic_white=(.80, .80, .77), reel_yellow=(.90, .66, .06), reel_yellow2=(.93, .76, .26), reel_white=(.80, .80, .78)).items(): cc0(k, "Plastic013B", .3, c)
    cc0("plastic_black", "Plastic012B", .3); cc0("rubber_tyre", "Rubber004", .3); M["roof_glass"] = lambda path: UM.film(st, path, .50, scatter_transmission=(.80, .79, .725), scatter_reflection=(.18, .18, .17), roughness=.10); M["wall_film"], M["wall_film_n"] = [(lambda path, t=t: UM.film(st, path, .10, scatter_transmission=t, scatter_reflection=(.24, .262, .205), roughness=.24, dirt=f"{PBR}/SurfaceImperfections015/SurfaceImperfections015_2K-JPG_Opacity.jpg", dirt_amount=.16, dirt_color=(.30, .27, .19))) for t in ((.625, .690, .512), (.662, .695, .408))]          # _n: wall that only gets blue sky light
    col = lambda c, r, f=UM.pbr, **k: (lambda path: f(st, path, c, r, **k))
    M.update(twine_white=col((.68, .68, .63), .62), wire=col((.50, .51, .52), .34, UM.metal), hose=col((.020, .020, .021), .38), hose_dusty=col((.050, .046, .040), .62), stake=col((.016, .016, .017), .45), hose_white=col((.62, .62, .57), .36), stump_end=col((.50, .40, .22), .85), apron=col((.045, .085, .070), .82, UM.fabric), pvc_grey=col((.23, .24, .25), .42), pvc_white=col((.62, .62, .58), .34),
             pe_clear=lambda path: UM.film(st, path, .03, scatter_transmission=(.40, .41, .40), scatter_reflection=(.34, .35, .35), roughness=.16), handle_red=col((.42, .025, .02), .4), handle_blue=col((.02, .08, .36), .4), screen_lcd=col((.05, .07, .06), .15), chrome=col((.70, .70, .70), .16, UM.metal),
             crumb=col((.040, .026, .016), .95), cable=col((.03, .03, .032), .5))
    sd = os.path.join(ROOT, "out/cucumber/textures/stem_cuc_petiole_dead"); M["stump"] = lambda path: UM.pbr(st, path, sd + "_albedo.jpg", sd + "_rough.jpg", normal=sd + "_normal.png", albedo_tint=(1.55, 1.95, 1.75), specular=.3)
    m = GH.acg("LeafSet011"); M["leaf_dry"] = lambda path: UM.pbr(st, path, m["albedo"], .82, albedo_tint=(.80, 1.12, 1.05)); M["leaf_pale"] = lambda path: UM.pbr(st, path, m["albedo"], .85, albedo_tint=(1.35, 2.15, 1.9)); M["leaf_yellow"] = lambda path: UM.pbr(st, path, m["albedo"], .75, albedo_tint=(1.5, 2.3, .75)); cache = {}

    def get(k):
        if k not in cache: cache[k] = M[k](f"{root}/Looks/{k}")
        return cache[k]
    get.names = set(M); return get


class CPart(GH.Part):
    """greenhouse.Part plus the materials of the cucumber house."""

    def __init__(self, path, root="/part"):
        super().__init__(path, root); base, own = self.get, _mats(self.st, root, os.path.join(OUT, "textures")); self.get = lambda k: own(k) if k in own.names else base(k)


def spline(pts, n=40):
    from scipy.interpolate import CubicSpline
    p = np.asarray(pts, float); s = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-5) ** .5)]); return CubicSpline(s, p, bc_type="natural")(np.linspace(0, s[-1], n))


def twist(C, r=.0009, pitch=.009, mat="twine_white", sides=5):
    """Two-strand twine along any polyline."""
    from .meshkit import curve_frames
    C = np.asarray(C, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); k = max(8, int(L[-1] / pitch * 6)); t = np.linspace(0, L[-1], k); C = np.stack([np.interp(t, L, C[:, i]) for i in range(3)], 1); _, N, B = curve_frames(C); b = 2 * np.pi * t / pitch
    return merge([tube(C + (np.cos(b + a)[:, None] * N + np.sin(b + a)[:, None] * B) * r * .5, r * .64, sides, mat, cap=False) for a in (0, np.pi)], mat)


def lathe(prof, c, axis=(0, 1, 0), n=32, mat="zinc", smooth=False):
    """Revolve (radius, offset along axis) points around `axis` through c."""
    a = unit(np.asarray(axis, float)); u = unit(np.cross(a, [0.13, .31, .94])); w = np.cross(a, u); th = np.linspace(0, 2 * np.pi, n + 1); D = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w; prof = np.asarray(prof, float); out = []
    runs = [prof] if smooth else [prof[i:i + 2] for i in range(len(prof) - 1)]
    for q in runs:
        V = np.asarray(c, float) + q[:, None, 1:2] * a + q[:, None, 0:1] * D[None]; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); uv = np.stack(np.broadcast_arrays(th[None] * max(q[:, 0].max(), .01), s[:, None]), -1); out.append(Mesh(V.reshape(-1, 3), grid_faces(len(q), n + 1), uv.reshape(-1, 2), mat))
    return merge(out, mat)


def bar(a, b, w, h, mat="zinc", r=.003, up=(0, 0, 1)):
    return H.beam(a, b, w, h, r, up, mat)


# ==== parts: crop row ===============================================================================


def cube_poses(v):
    """Growing cubes of bed variant v: (x, y, yaw_deg, side); used by the bed geometry and by the string positions."""
    r = np.random.default_rng(3100 + v); out = []
    for side in (-1, 1):
        for k in range(4):
            for h in HOLES: out.append((k + h + r.normal(0, .004), side * GUT_DY + r.normal(0, .003), r.normal(0, 3.0), side))
    return out


def slab_mesh(x0, yc, tex_v, turn, rng):
    """One coir slab in its wrinkled sleeve. turn = laid the other way round (180 deg about the vertical)."""
    L = SLAB_L; xs = np.unique(np.concatenate([np.linspace(0, .045, 16), np.linspace(.045, L - .045, 176), np.linspace(L - .045, L, 16)])); sy, sz, s, per = slab_section(116); n = len(s); rel = np.load(f"{OUT}/textures/slab_{tex_v}_relief.npy")
    X, S = np.meshgrid(xs, s, indexing="ij"); u = X / L; rh, rw = rel.shape; d = cv2.remap(rel, (u * (rw - 1)).astype(np.float32), ((1 - S / per) * (rh - 1)).astype(np.float32), cv2.INTER_CUBIC) * 1.6e-3; d = d - .0042 * ss(cv2.remap(np.load(f"{OUT}/textures/slab_{tex_v}_cut.npy"), (u * (rw - 1)).astype(np.float32), ((1 - S / per) * (rh - 1)).astype(np.float32), cv2.INTER_LINEAR), .3, .9)
    e = np.minimum(X, L - X); k = ss(e, .009, .030); fat = value_noise((len(xs), 24), 6, rng, 3); fat = cv2.resize(fat, (n, len(xs)), interpolation=cv2.INTER_CUBIC)
    y, z = sy[None] * (1 + .03 * (1 - k)), np.broadcast_to(sz[None], X.shape); ny, nz = -np.gradient(sz, s), np.gradient(sy, s); q = np.hypot(ny, nz); y = y + k * d * ny / q; top = ss(z, .03, SLAB_H); z = z + k * d * nz / q * top + .0062 * fat * top * k
    zm = .036; z = zm + (z - zm) * (.035 + .965 * k); bend = rng.uniform(-.006, .010, 2); z = z + np.where(X < L / 2, bend[0], bend[1]) * (1 - ss(e, 0, .014)); z = np.maximum(z, .0004); V = np.stack([X, y, z], -1).reshape(-1, 3); uv = np.stack([u, S], -1).reshape(-1, 2)
    m = Mesh(V, grid_faces(len(xs), n), uv, f"slab_{tex_v}"); R = rot([0, 0, 1], np.pi * turn + rng.normal(0, .004)); m.v[:, 0] -= L / 2; return m.transform(R, [x0 + L / 2, yc, SLAB_Z])


def cube_mesh(x, y, yaw, rng, cell):
    """Rockwool growing cube: mossy lumpy top with the plant hole, sides wrapped in thin printed film with drag wrinkles and a loose, uneven upper edge."""
    n = 49; g = np.linspace(-1, 1, n); A, B = np.meshgrid(g, g, indexing="ij"); a = CUBE / 2 - .0012; sq = 1 - .06 * (A ** 2 * B ** 2) ** 2; rr = np.hypot(A * a, B * a); rim = np.maximum(np.abs(A), np.abs(B)); z = CUBE_H - .0030 + .0018 * value_noise((n, n), 5, rng, 2) + .0016 * np.abs(value_noise((n, n), 13, rng, 2)) - .018 * ss(-rr, -.0142, -.0112) - .0030 * ss(rim, .86, 1.0)
    ci, cj = cell % 4, cell // 4; uv = np.stack([.1 * (ci + .5 + .49 * A), .1 * (cj + .5 + .49 * B)], -1); top = Mesh(np.stack([A * a * sq, B * a * sq, z], -1).reshape(-1, 3), grid_faces(n, n), uv.reshape(-1, 2), "cube_top")
    c = np.array(H.rrect(CUBE, CUBE, .006, 4)); q = []
    for i in range(len(c)):
        p0, p1 = c[i], c[(i + 1) % len(c)]; m = 22 if np.linalg.norm(p1 - p0) > .03 else 1; q += [p0 + (p1 - p0) * j / m for j in range(m)]
    q = np.array(q + [q[0]]); per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); k, nz = len(q), 15; nrm = unit(q); per *= .4 / per[-1]
    wrap = lambda f: f * (1 - ss(per, .37, .40)) + np.roll(f, 0)[..., :1] * ss(per, .37, .40); lv = np.array([0, .06, .14, .24, .34, .44, .54, .64, .73, .81, .87, .92, .955, .98, 1.0]); f = value_noise((nz * 4, k), 22, rng, 2); L_, S_ = np.meshgrid(lv, per, indexing="ij"); sk = rng.uniform(-.09, .09)
    ridge = lambda c, amp: amp * np.abs(cv2.remap(f, (((S_ + c * L_ * .065) % .4) / .4 * (k - 1)).astype(np.float32), (L_ * (nz * 4 - 1) * .35).astype(np.float32), cv2.INTER_LINEAR)); d = ridge(.6 + sk * 8, .0017) + ridge(-.9, .0012) - .0004                      # diagonal drag wrinkles, 0.8-1.5 mm
    lo1, lo2 = wrap(curve_noise(k, 5, rng)), wrap(curve_noise(k, 9, rng)); loose = (.0012 + .0018 * ss(lo1, -.3, 1.6)) * ss(L_, .72, 1.0) ** 1.5; hem = CUBE_H + np.clip(.0004 + .0016 * lo2 + .0012 * lo1, -.0035, .0042)       # upper edge: stands off 1-3 mm, up to 4 mm above or 3 mm below the top face
    off = wrap(d * ss(L_, 0, .10)) + loose; V = np.stack([q[None, :, 0] + nrm[None, :, 0] * off, q[None, :, 1] + nrm[None, :, 1] * off, lv[:, None] * hem[None]], -1); V[:, -1] = V[:, 0]; uv = np.stack(np.broadcast_arrays(per[None] + .1 * (cell % 4), .065 * (cell // 4) + .0005 + .064 * lv[:, None]), -1)
    side = Mesh(V.reshape(-1, 3), grid_faces(nz, k)[:, ::-1], uv.reshape(-1, 2), "cube_side"); R = rot([0, 0, 1], np.radians(yaw)); t = [x, y, SLAB_Z + SLAB_H - .003]
    return [top.transform(R, t), side.transform(R, t)]


def stump(x, y, d, rng):
    """Dry cut stub of the first shoot in the growing cube, d = horizontal direction it leans to: ribbed, shrunken, with a frayed bright end."""
    L = rng.uniform(.030, .085); r = rng.uniform(.0042, .0062); n = 16; t = np.linspace(0, 1, n); el = rng.uniform(.35, 1.2); d = unit(np.array([*d, 0.0])); p = np.array([x, y, CUBE_Z - .006]) + d * .007; w = np.cross([0, 0, 1], d)
    C = p + L * t[:, None] * (np.cos(el) * d + np.sin(el) * np.array([0, 0, 1.0])) + (.10 * L * np.sin(t * 2.6))[:, None] * w - (.12 * L * t ** 2)[:, None] * np.array([0, 0, 1.0]); a = rng.uniform(0, 6.28, 3); th = np.linspace(0, 2 * np.pi, 15)
    prof = lambda th, s: 1 + .13 * np.cos(5 * th + a[0]) + .05 * np.sin(2 * th + 90 * s + a[1]) + .22 * np.exp(-((s - .55 * L) / .006) ** 2)
    m = tube(C, r * np.interp(t, [0, .1, .85, 1], [1.15, 1, .92, 1.02]), 14, "stump", prof, cap=False, uv_scale=(1.0, 14.0)); m.v[-15:] += (rng.uniform(-.001, .0045, 15) * (np.arange(15) < 14) + 0)[:, None] * unit(C[-1] - C[-3]); m.v[-1] = m.v[-15]; T = unit(C[-1] - C[-3]); c = C[-1] - .003 * T; ring = m.v[-15:]
    cap = Mesh(np.concatenate([ring, c[None]]), np.array([[i, i + 1, 15] for i in range(14)]), np.concatenate([np.stack([.5 + .5 * np.cos(th), .5 + .5 * np.sin(th)], 1), [[.5, .5]]]), "stump_end"); return [m, cap]


def dripper(P, xh, yh, zh, cx, cy, yaw, inner, rng):
    """Button dripper on the hose, spaghetti tube and stake in the cube. inner = sign of the hose side. One tube in three is white and bends over the
    stake in a high arc. Returns the place of the stake (x, y)."""
    P.add(lathe([(0, 0), (.0068, 0), (.0072, .0012), (.0072, .0062), (.0055, .0074), (.0030, .0080), (.0030, .0135), (0, .0135)], [xh, yh, zh + .0070], (0, 0, 1), 14, "stake")); R = rot([0, 0, 1], np.radians(yaw)); sx = rng.choice([-1, 1]); f = R @ np.array([sx * rng.uniform(.016, .034), inner * rng.uniform(.012, .034), 0]) + [cx, cy, CUBE_Z - .001]
    white = rng.random() < .36; tilt = unit(np.array([sx * rng.uniform(.03, .22), inner * rng.uniform(-.1, .28), 1.0])); L = rng.uniform(.062, .115); tip, head = f - tilt * .03, f + tilt * L; w = unit(np.cross(tilt, [0, 1, 0]))
    P.add(H.extrude([(-.0029, -.0009), (-.0009, -.0029), (.0009, -.0029), (.0029, -.0009), (.0029, .0009), (.0009, .0029), (-.0009, .0029), (-.0029, .0009)], tip, head, w, mat="stake"))      # stake shaft with a head and a rib
    P.add(H.pipe(head - tilt * .004, head + tilt * .013, .0040, 10, "stake")); P.add(H.extrude([(-.008, -.0008), (.008, -.0008), (.008, .0008), (-.008, .0008)], f + tilt * .012, f + tilt * .020, w, mat="stake"))
    s = np.array([xh, yh, zh + .0195]); h = head + tilt * .013; far = rng.uniform(.10, .19) * rng.choice([-1, 1]); out = -inner * rng.uniform(.0, .02)
    if white:                                                                              # leaves the stake upwards, bends over and drops to the hose
        g = (s - h) * [1, 1, 0]; a = rng.normal(0, .5); g = rot([0, 0, 1], a) @ g; g = unit(g) * max(np.linalg.norm(g), .06); up = rng.uniform(.020, .045); k = unit(g); w2 = np.cross([0, 0, 1], k) * rng.uniform(-.02, .02)
        P.add(tube(spline([h - tilt * .006, h + tilt * .010, h + tilt * up + k * .012, h + tilt * (up + .006) + k * .034, h + tilt * up * .5 + k * .060 + w2, h + [0, 0, -.055] + k * .078 + 1.4 * w2, s + [0, 0, .030] - .1 * g, s + [0, 0, .010], s], 90), .0021, 9, "hose_white", cap=False)); P.add(tube(spline([h - tilt * .004, h + tilt * .008, h + tilt * .018 + k * .003], 8), .0033, 9, "stake"))
    else:
        P.add(tube(spline([s, s + [0, 0, .016], s + [far * .35, inner * .010, .040 + rng.uniform(0, .02)], [xh + far, yh + inner * rng.uniform(-.004, .02), zh + rng.uniform(.008, .05)], [xh + far * rng.uniform(1.0, 1.3), yh + out, zh + rng.uniform(.045, .085)], [(xh + far * .5 + h[0]) / 2, (yh + h[1]) / 2, h[2] + rng.uniform(.030, .060)], h + tilt * .022, h - tilt * .004], 110), .0021, 9, "hose", cap=False))
    return f[:2]


def wire_z(x):
    """Crop wire height at house coordinate x: supported every 4 m, small sag between."""
    t = (np.asarray(x, float) / 4.0) % 1.0; return WIRE_Z - 4 * WIRE_SAG * t * (1 - t)


def bed(path, v=0):
    """4 m of a double row, x in [0, 4], y = 0 between the two gutters. Contains gutters, stand, slabs, cubes, drip system, CO2 tube, crop wires."""
    rng = np.random.default_rng(50 + v); P = CPart(path); per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(GUT_PROF, axis=0), axis=1))]); poses = cube_poses(v)
    for si, side in enumerate((-1, 1)):
        yc = side * GUT_DY
        for sg in (1, -1):
            m = H.extrude([(sg * a, b) for a, b in GUT_PROF], [0, yc, SLAB_Z], [MOD, yc, SLAB_Z], closed=False, mat="gutter_row"); m.uv = np.stack([m.uv[:, 1] + .31 * si + (.17 if sg > 0 else 0), m.uv[:, 0]], 1); P.add(m, "gutter", collide=True)
            q = [(sg * (a + .0012), b - .0006) for a, b in GUT_PROF[6:]]; m = H.extrude(q, [-.022, yc, SLAB_Z], [.022, yc, SLAB_Z], closed=False, mat="gutter_in"); P.add(m, "gutter"); P.add(H.pipe([.012, yc + sg * .1150, SLAB_Z + .016], [.012, yc + sg * .1205, SLAB_Z + .017], .0042, 6, "wire"))
        fl = H.extrude([(a, b + .0007) for a, b in np.concatenate([(GUT_PROF * [-1, 1])[8:0:-1], GUT_PROF[1:9]])], [0, yc, SLAB_Z], [MOD, yc, SLAB_Z], closed=False, mat="gutter_floor"); fl.uv = fl.uv[:, ::-1] + [.4 * si, 0]; P.add(fl, "gutter")
        for k in range(4): P.add(slab_mesh(k + (1 - SLAB_L) / 2 + rng.normal(0, .002), yc + rng.normal(0, .0025), int(rng.integers(NV)), int(rng.integers(2)), rng), "substrate")
        # supply hose on the inner side of the slab, drippers, stakes
        yh = yc - side * .079; t = np.linspace(0, MOD, 90); en = np.sin(np.pi * t / MOD); zh = SLAB_Z + SLAB_H + .0085; hy, hz = .006 * curve_noise(90, 9, rng) * en, np.abs(.0035 * curve_noise(90, 12, rng)) * en; P.add(tube(np.stack([t, yh + hy, zh + hz], 1), .0085, 12, "hose_dusty", uv_scale=(.053, 1)))
        for x, y, yaw, s in poses:
            if s != side: continue
            P.add(cube_mesh(x, y, yaw, rng, int(rng.integers(16))), "substrate"); xh = x + rng.uniform(.065, .13) * rng.choice([-1, 1]); xh = np.clip(xh, .03, MOD - .03); f = dripper(P, xh, yh + np.interp(xh, t, hy), zh + np.interp(xh, t, hz), x, y, yaw, -side, rng)
            if rng.random() < .62: P.add(stump(x, y, (-np.sign(f[0] - x), -side * rng.uniform(.1, .9)), rng), "stem")          # the live stem leaves the cube towards the aisle, the stake stands on the other half
        for xs in np.arange(.5, MOD, 1.0) + rng.normal(0, .02, 4):                         # bent steel wire that keeps the lowered stems off the path
            y0, o = yc + side * .1255, side; w = spline([[xs, yc + side * .060, SLAB_Z - .013], [xs, yc + side * .105, SLAB_Z - .016], [xs, y0 + o * .012, SLAB_Z - .010], [xs, y0 + o * .085, SLAB_Z - .012], [xs, y0 + o * .125, SLAB_Z + .015], [xs, y0 + o * .132, SLAB_Z + .085], [xs, y0 + o * .124, SLAB_Z + .100]], 40); P.add(tube(w, .0026, 8, "wire"))
        # crop wire in the wave of its supports
        t = np.linspace(0, MOD, 41); P.add(tube(np.stack([t, 0 * t + side * WIRE_DY, wire_z(t + X0)], 1), .002, 8, "wire", cap=False))
    zb = SLAB_Z - .0235                                                                    # stand: cross bar, two legs with floor plates, saddles
    for xl in (.667, 2.0, 3.333):
        P.add(bar([xl, -.40, zb - .015], [xl, .40, zb - .015], .030, .030)); P.add(H.pipe([xl + .032, -.27, .16], [xl + .032, .27, .16], .0085, 10, "zinc"))
        for side in (-1, 1):
            yl = side * GUT_DY; P.add(H.pipe([xl, yl, .006], [xl, yl, zb - .030], .0135, 16, "zinc"), collide=True); P.add(lathe([(0, 0), (.044, 0), (.044, .006), (.022, .010), (.0165, .040), (.0140, .040)], [xl, yl, .003], (0, 0, 1), 24, "plastic_black", smooth=False)); P.add(bar([xl, yl, zb - .062], [xl, yl, zb - .030], .036, .036, "zinc_new")); P.add(H.pipe([xl, yl + side * .012, zb - .046], [xl, yl + side * .030, zb - .046], .0045, 6, "wire"))
            for sg in (-1, 1): P.add(bar([xl, yl + sg * .129, zb - .002], [xl, yl + sg * .129, SLAB_Z + .020], .022, .0025, "zinc_new", .001, (0, 1, 0)))
    yp, zp, rp = CROP_PIPE
    for side in (-1, 1):
        t = np.linspace(0, MOD, 25); m = tube(np.stack([t, 0 * t + side * yp, zp - .004 * np.sin(np.pi * ((t - .667) / 1.333 % 1))], 1), rp, 20, "pipe_worn", uv_scale=(2 * np.pi * rp, 1), cap=False); m.uv[:, 1] = (m.uv[:, 1] if (v + (side > 0)) % 2 else MOD - m.uv[:, 1]) + MOD / 3 * ((2 * v + (side > 0)) % 3); P.add(m)          # every module and side shows another stretch of the 4 m texture; saddles and joints stay in place
        q = lathe([(rp - .001, -.030), (rp + .0022, -.029), (rp + .0026, -.026), (rp + .0026, .026), (rp + .0022, .029), (rp - .001, .030)], [.045, side * yp, zp - .002], (1, 0, 0), 24, "pipe_worn", smooth=False); q.uv = np.stack([np.arctan2(-q.v[:, 1] + side * yp, q.v[:, 2] - zp) * rp, 1.29 + q.v[:, 0]], 1); P.add(q); P.add(H.pipe([.045, side * yp, zp + rp], [.045, side * yp, zp + rp + .0045], .0032, 6, "zinc"))          # sleeve joint
        for xl in (.667, 2.0, 3.333): P.add(H.pipe([xl, side * yp, zb - .030], [xl, side * yp, zp - rp - .002], .0055, 8, "zinc_new")); a = np.radians(np.linspace(180, 360, 12)); P.add(tube(np.stack([0 * a + xl, side * yp + (rp + .003) * np.cos(a), zp + (rp + .003) * np.sin(a)], 1), .0032, 7, "zinc_new"))
    f = value_noise((60, 16), 12, rng, 3); m = H.sheet([0, -.45, .0068], [MOD, 0, 0], [0, .90, 0], 100, 30, f"cloth_row_{v % 2}", lambda x, y: .0020 * cv2.remap(f, ((y + .45) / .9 * 15).astype(np.float32), (x / MOD * 59).astype(np.float32), cv2.INTER_CUBIC) * np.sin(np.pi * x / MOD) ** .5 * (1 - (np.abs(y) / .45) ** 6)); m.uv[:, 0] += .7 * v; P.add(m, "floor")
    return P.save()


def co2(path, v=0):
    """4 m of the milky lay-flat CO2 tube that rests on the lower ties of the stand (never flipped, so that it is continuous)."""
    rng = np.random.default_rng(90 + v); P = CPart(path)
    t = np.linspace(0, MOD, 120); a = np.linspace(0, 2 * np.pi, 21); f = .55 + .25 * np.interp(t % 1.333, [0, .667, 1.333], [1, 0, 1]); rz, ry = .025 * f, .025 * (2 - f) ** .6; zc = .172 + rz + .0 * t - .010 * np.sin(np.pi * ((t - .667) / 1.333 % 1)); wob = .004 * curve_noise(120, 14, rng) * np.sin(np.pi * t / MOD); V = np.stack([np.broadcast_to(t[:, None], (120, 21)), .088 + wob[:, None] + ry[:, None] * np.cos(a), zc[:, None] + rz[:, None] * np.sin(a) * (1 + .06 * curve_noise(120, 40, rng)[:, None])], -1)
    P.add(Mesh(V.reshape(-1, 3), grid_faces(120, 21), None, "pe_clear"))
    for x in np.arange(.2, MOD, .4): P.add(lathe([(0, .0002), (.0012, .0002)], [x, .088 + np.interp(x, t, wob), np.interp(x, t, zc + rz)], (0, 0, 1), 10, "stake"))          # punched outlets
    return P.save()


# ==== parts: strings ================================================================================
STR_DZ = WIRE_Z - CUBE_Z + .010                        # length in z, the lower end sits in the plant hole
KINDS = ("reel_white", "hook", "reel_yellow", "hook", "reel_white", "hook", "reel_yellow2", "hook")       # string_v uses KINDS[v % 8]


def string(path, v=0, lean=0.0, end=None):
    """Hook or reel on the crop wire with wound twine and the twine down to the stem base. Origin = crop wire; the gutter lies towards +y
    (side = -1; use yaw 180 for side +1). The lower end is at (lean, WIRE_DY - GUT_DY, -STR_DZ). end: other lower end, then without a knot
    (cucumber_scene uses end = (0, 0, -0.16): the plant asset brings the rest of the twine)."""
    rng = np.random.default_rng(700 + v); P = CPart(path); kind = KINDS[v % len(KINDS)]; short = end is not None; end = np.asarray(end, float) if short else np.array([lean, WIRE_DY - GUT_DY, -STR_DZ]); d = unit(end); a = np.radians(np.linspace(200, -60, 14)); r = .0036
    hk = np.stack([0 * a, r * np.cos(a) - 0 * a, r * np.sin(a) * 1.0], 1)
    if kind == "hook":                                                                     # bent steel double hook, twine wound lengthwise
        W, zc = .108, -.052; cx = np.array([-W, 0, 0]); a = np.radians(np.linspace(-150, 150, 16)); ring = np.stack([.0045 * np.sin(a), 0 * a, .0002 + .0042 * np.cos(a)], 1); arm = lambda g: spline([[g * .0026, 0, -.0045], [g * .010, 0, -.018], [g * .055, 0, -.036], [g * (W - .010), 0, zc + .004], [g * (W + .010), 0, zc - .004], [g * (W + .014), 0, zc + .008], [g * (W + .004), 0, zc + .014]], 30)
        P.add(tube(np.concatenate([arm(-1)[::-1], ring[1:-1], arm(1)]) + cx, .0015, 8, "wire"))
        for i in range(48):                                                                # turns of twine
            w, h0 = .0105 * rng.uniform(.05, 1) ** .8, W + rng.uniform(-.010, .004); t = np.linspace(0, 2 * np.pi, 34); q = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .5; ph = rng.uniform(-1, 1); sag = -.007 * (1 - q ** 2) * rng.uniform(.3, 1.2)
            P.add(tube(cx + np.stack([h0 * q, ph * np.sqrt(max(0, 1 - (w / .011) ** 2)) * .0070 * np.abs(np.sin(t)) ** .5 + .0012 * np.sin(2 * t + 9 * ph), zc + w * np.sin(t) + sag], 1), .00100, 5, "twine_white", cap=False), "string")
        st = np.array([0, .003, zc - .006])
    else:                                                                                  # plastic spool in a bent wire bracket
        c = np.array([0, .004, -.062]); ax = np.array([1.0, 0, 0]); R1, R0, hw = .0275, .009, .0165; P.add(tube(np.concatenate([hk[::-1][:0], np.stack([0 * a + 0, r * np.cos(a), r * np.sin(a)], 1), spline([hk[-1], [0, .002, -.012], [0, .003, -.024], [hw * .7, .003, -.028], [hw + .006, .004, -.036], [hw + .006, .004, -.062]], 26)[1:]]), .0016, 8, "wire")); P.add(H.pipe(c + ax * (hw + .008), c - ax * (hw + .004), .0022, 8, "wire"))
        for g in (-1, 1):
            P.add(lathe([(.003, 0), (R1 - .002, 0), (R1, .0008), (R1, .0018), (R1 - .002, .0026), (.011, .0026), (.0095, .004), (.003, .004)], c + ax * g * hw, ax * g, 36, kind))
            for q in range(6): b = q * np.pi / 3; e = np.array([0, np.cos(b), np.sin(b)]); P.add(H.box(np.minimum(*(c + ax * g * (hw + .0026) + e * o for o in (.010, .024))) - .0008, np.maximum(*(c + ax * g * (hw + .0026) + e * o for o in (.010, .024))) + .0008, .0003, kind))
        P.add(lathe([(R0, -hw), (R0, hw)], c, ax, 20, kind)); fill = rng.uniform(.014, .0225); nl = 13; t = np.linspace(0, 2 * np.pi * nl, nl * 26); X = (hw - .0016) * (2 * np.abs((t / (2 * np.pi) / 6.5) % 2 - 1) - 1); rad = fill + .0012 * np.sin(t * .37) + .0008 * (np.arange(len(t)) > len(t) / 2)
        P.add(lathe([(fill - .0008, -hw + .0005), (fill, -hw * .5), (fill - .0004, 0), (fill, hw * .5), (fill - .0008, hw - .0005)], c, ax, 30, "twine_white", smooth=True), "string"); P.add(tube(np.stack([c[0] + X, c[1] + rad * np.cos(t), c[2] + rad * np.sin(t)], 1), .0011, 5, "twine_white", cap=False), "string"); st = c + np.array([X[-1], fill + .001, 0])
    n = 70; t = np.linspace(0, 1, n)[:, None]; C = st * (1 - t) + end * t; w = .0 if short else 1.0; C[:, 0] += w * .0035 * curve_noise(n, 3, rng) * np.sin(np.pi * t[:, 0]); C[:, 1] += w * (.0035 * curve_noise(n, 3, rng) + .006) * np.sin(np.pi * t[:, 0]); k = int(np.linalg.norm(end - st) / .009 * 6); tt = np.linspace(0, 1, k); C = np.stack([np.interp(tt, t[:, 0], C[:, i]) for i in range(3)], 1)
    for s in (0, np.pi): b = 2 * np.pi * np.linalg.norm(end - st) * tt / .009 + s; P.add(tube(C + np.stack([np.cos(b), np.sin(b), 0 * b], 1) * .00040, .00052, 5, "twine_white", cap=False), "string")
    if short: return P.save()
    kn = C[-4] + [0, 0, .035]; P.add(twist(spline([kn, kn + [.004, .003, .003], kn + [.009, -.002, -.010], kn + [.013, .005, -.030], kn + [.022 + rng.uniform(0, .012), .010, -.0355], kn + [.036 + rng.uniform(0, .02), .002, -.035]], 60)), "string"); b = np.linspace(0, 6.5 * np.pi, 60); P.add(twist(kn + np.stack([.0016 * np.cos(b), .0016 * np.sin(b), np.linspace(-.004, .004, 60)], 1), .0008), "string"); return P.save()


# ==== parts: row ends, heating, structure ===========================================================
def row_end(path, brace=True):
    """End of a double row at x = 0 (crop towards +x): post, wire anchors, gutter caps with drains, stem bows, hose ends."""
    rng = np.random.default_rng(3); P = CPart(path); xp = -.12; zt = WIRE_Z - .03; P.add(bar([xp, 0, 0], [xp, 0, WIRE_Z + .06], .060, .060, "steel_white", .005, (1, 0, 0)), collide=True); P.add(bar([xp, 0, 0], [xp, 0, .008], .16, .16, "zinc", .003, (1, 0, 0)))
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)): P.add(H.pipe([xp + sx * .058, sy * .058, .006], [xp + sx * .058, sy * .058, .022], .007, 6, "zinc_new"))
    P.add(bar([xp, -.50, zt], [xp, .50, zt], .040, .040, "steel_white")); P.add([H.pipe([xp + .02, 0, 2.35], [xp + 1.15, 0, .035], .0165, 14, "steel_white"), bar([xp + 1.10, 0, .0], [xp + 1.22, 0, .010], .08, .02, "zinc")] if brace else []); [P.add(H.pipe([xp, s * .03, zt - .32], [xp, s * .40, zt - .02], .0095, 8, "zinc")) for s in (-1, 1)]
    for s in (-1, 1):
        y, z = s * WIRE_DY, wire_z(X0) + 0; P.add(H.pipe([xp - .035, y, z], [xp + .07, y, z], .0045, 8, "wire")); P.add(H.pipe([xp - .030, y, z], [xp - .021, y, z], .010, 6, "zinc_new"))
        for g in (-1, 1): P.add(H.pipe([xp + .065, y, z + g * .008], [xp + .155, y, z + g * .008], .0030, 7, "zinc_new"))                            # turnbuckle
        for q in (.065, .155): P.add(H.pipe([xp + q - .007, y, z], [xp + q + .007, y, z], .0095, 8, "zinc_new"))
        for g in range(3): b = np.linspace(0, 6.28, 14); P.add(tube(np.stack([0 * b + xp + .185 + .007 * g, y + .0045 * np.cos(b), z + .0045 * np.sin(b)], 1), .0016, 6, "wire", cap=False))
        yc = s * GUT_DY; w = .134; lo, hi = SLAB_Z - .030, SLAB_Z + .058                   # folded end cap
        P.add(H.box([-.030, yc - w, lo], [-.0285, yc + w, hi], .0006, "zinc_new")); P.add(H.box([-.030, yc - w, lo], [.012, yc + w, lo + .0015], .0006, "zinc_new")); [P.add(H.box([-.030, yc + g * w - .0008, lo], [.012, yc + g * w + .0008, hi], .0006, "zinc_new")) for g in (-1, 1)]
        P.add(tube(spline([[-.016, yc, lo + .002], [-.016, yc, lo - .06], [-.020, yc, lo - .10]], 10), .0215, 18, "pvc_grey")); P.add(H.pipe([-.016, yc, lo - .040], [-.016, yc, lo - .002], .0255, 18, "pvc_grey"))
        P.add(tube(np.concatenate([[[-.020, yc, lo - .09]], bezier([-.020, yc, lo - .12], [-.022, yc, lo - .20], [-.03, yc - s * .06, .22], [-.035, yc - s * .085, .10], 14), [[-.035, yc - s * .085, -.02]]]), .0165, 16, "pvc_grey")); P.add(lathe([(.034, 0), (.034, .004), (.0165, .006)], [-.035, yc - s * .085, .001], (0, 0, 1), 20, "plastic_black"))
        yh = yc - s * .079; zh = SLAB_Z + SLAB_H + .0085; b = spline([[0, yh, zh], [-.05, yh, zh - .003], [-.085, yh, zh + .006], [-.092, yh + .004, zh + .024], [-.070, yh + .008, zh + .036], [-.020, yh + .010, zh + .036], [.03, yh + .008, zh + .030]], 40); P.add(tube(b, .0083, 12, "hose_dusty")); P.add(H.box([-.052, yh - .014, zh - .012], [-.040, yh + .022, zh + .048], .003, "stake"))      # hose folded back into a figure-of-eight clip
    for zb, rr in ((SLAB_Z + .030, .425), (SLAB_Z + .150, .405)):                          # bows that carry the lowered stems around the row end
        a = np.linspace(-np.pi / 2, np.pi / 2, 40); arc = np.stack([-.03 - .92 * rr * np.cos(a), rr * np.sin(a), 0 * a + zb], 1); arc = np.concatenate([[[.55, -rr, zb]], [[.25, -rr, zb]], arc, [[.25, rr, zb]], [[.55, rr, zb]]]); P.add(tube(arc, .0085, 12, "zinc_new"))
    for y, x in ((-.415, .40), (.415, .40), (-.414, .02), (.414, .02)): P.add(H.pipe([x, y, SLAB_Z - .055], [x, y, SLAB_Z + .158], .0055, 8, "zinc_new")); P.add(bar([x, y, SLAB_Z - .05], [x, np.sign(y) * .30, SLAB_Z - .05], .012, .012))
    for x, y in ((-.42, 0),): P.add(H.pipe([x, y, SLAB_Z + .02], [x, y, SLAB_Z + .158], .0055, 8, "zinc_new")); P.add(H.pipe([x + .005, y, SLAB_Z + .045], [xp - .03, y, SLAB_Z + .045], .0085, 10, "zinc_new"))
    yp, zp, rp = CROP_PIPE; a = np.linspace(-np.pi / 2, np.pi / 2, 24); P.add(tube(np.concatenate([[[0, -yp, zp]], np.stack([xp - yp * np.cos(a), yp * np.sin(a), 0 * a + zp], 1), [[0, yp, zp]]]), rp, 20, "steel_white", uv_scale=(2 * np.pi * rp, 1)))
    P.add(H.box([xp - .036, -.045, 1.62], [xp - .030, .045, 1.72], .002, "zinc")); return P.save()


def rail(path, v=0, L=X1 - X0 + .1):
    """Pipe rail of one path: two 51 mm pipes, supports every 1.25 m, return bend at the headland (x < 0), rubber hoses at the far end. y = 0 is the path centre."""
    rng = np.random.default_rng(20 + v); P = CPart(path); n = 57; x = np.linspace(L, .30, n); mk = lambda s: np.stack([x, s * RAIL_DY + .0022 * curve_noise(n, 9, rng), RAIL_Z + .0016 * curve_noise(n, 22, rng)], 1); a = np.linspace(-np.pi / 2, np.pi / 2, 26); xb = -.40; zb = .012 + RAIL_R + .001
    xr = np.array([.26, .245, .23, .0, -.23, -.245, -.26, -.38]); zr = np.array([0, .03, .09, .5, .91, .97, 1, 1]); dn = lambda s: np.stack([xr, np.full(8, s * RAIL_DY), RAIL_Z + (zb - RAIL_Z) * zr], 1); arc = np.stack([xb - RAIL_DY * np.cos(a), RAIL_DY * np.sin(a), 0 * a + zb], 1); P.add(tube(np.concatenate([mk(-1), dn(-1), arc, dn(1)[::-1], mk(1)[::-1]]), RAIL_R, 28, "rail", uv_scale=(.1602, 1.0)), collide=True)
    for xw in (-.37, .29, 14.0, 26.5):                                                     # weld beads
        for s in (-1, 1): z = RAIL_Z if xw > .05 else zb; P.add(lathe([(RAIL_R - .001, -.005), (RAIL_R + .0014, -.0025), (RAIL_R + .0016, .001), (RAIL_R - .001, .005)], [xw, s * RAIL_DY, z], (1, 0, 0), 28, "zinc", smooth=True))
    for xs in np.arange(.45, L, 1.25):
        xs = xs + rng.normal(0, .015); yw = rng.normal(0, .006); P.add(bar([xs, -.335 + yw, .0065], [xs, .335 + yw, .0065], .032, .007, "zinc", .001))
        for s in (-1, 1):
            y = s * RAIL_DY; P.add(bar([xs, y, .008], [xs, y, RAIL_Z - RAIL_R - .001], .030, .004, "zinc", .001, (0, 1, 0))); a2 = np.radians(np.linspace(200, 340, 12)); q = [((RAIL_R + .001) * np.cos(b), (RAIL_R + .001) * np.sin(b)) for b in a2] + [((RAIL_R + .004) * np.cos(b), (RAIL_R + .004) * np.sin(b)) for b in a2[::-1]]; P.add(H.extrude(q, [xs - .015, y, RAIL_Z], [xs + .015, y, RAIL_Z], mat="zinc"))
    for s, zt in ((-1, .42), (1, .66)):                                                    # rubber hose to the header pipes
        y = s * RAIL_DY; P.add(tube(spline([[L - .02, y, RAIL_Z], [L + .10, y, RAIL_Z + .012], [L + .22, y, RAIL_Z + .12], [L + .27, y * .9, zt - .10], [L + .28, y * .9, zt]], 40), .0205, 16, "hose")); [P.add(lathe([(.0215, -.005), (.0225, -.005), (.0225, .005), (.0215, .005)], [L + q, y, RAIL_Z + .002], (1, 0, 0), 24, "zinc_new")) for q in (.015,)]
    return P.save()


def header(path):
    """Heating supply and return along the far gable (y from 0 to LY), with a valve stub at every path. x = 0 is the pipe axis."""
    P = CPart(path)
    for z, h in ((.42, "handle_blue"), (.66, "handle_red")):
        P.add(H.pipe([0, .10, z], [0, LY - .10, z], .038, 24, "steel_white", 40, .0))
        for y in PATHS: yy = y + (-.225 if z < .5 else .225); P.add(H.pipe([-.09, yy, z], [0, yy, z], .021, 14, "steel_white")); P.add(H.box([-.082, yy - .026, z - .026], [-.030, yy + .026, z + .026], .008, "zinc_new")); P.add(H.pipe([-.056, yy, z + .026], [-.056, yy, z + .050], .006, 8, "zinc_new")); P.add(H.box([-.066, yy - .010, z + .050], [-.046, yy + .085, z + .056], .004, h))
    for y in np.arange(1.6, LY, 1.6): P.add(bar([.055, y, 0], [.055, y, .74], .035, .035, "zinc")); [P.add(bar([.055, y, z - .046], [-.045, y, z - .046], .030, .012, "zinc")) for z in (.42, .66)]
    P.add(H.pipe([.02, .1, 1.05], [.02, LY - .1, 1.05], .0315, 18, "pvc_grey")); P.add(H.pipe([.02, .1, .94], [.02, LY - .1, .94], .025, 18, "hose")); [P.add(tube(spline([[.02, y + s * .17, .94], [-.10, y + s * .17, .93], [-.22, y + s * .17, .80], [-.42, y + s * .17, SLAB_Z + SLAB_H + .012]], 20), .0085, 10, "hose")) for y in ROWS for s in (-1, 1)]
    return P.save()


def wall_pipes(path, L=26.8):
    """Stack of five horizontal 51 mm heating pipes along a side wall (x from 0 to L, wall towards -y) with brackets and a rolled ground cloth edge."""
    P = CPart(path)
    for i in range(5): P.add(H.pipe([0, 0, .28 + .17 * i], [L, 0, .28 + .17 * i], .0255, 20, "steel_white", 30, .003))
    for i in (0, 2): a = np.linspace(-np.pi / 2, np.pi / 2, 14); P.add([tube(np.stack([x + s * .085 * np.cos(a), 0 * a, .28 + .17 * (i + j) + .085 + .085 * np.sin(a)], 1), .0255, 18, "steel_white", uv_scale=(.16, 1)) for x, s, j in ((L, 1, 0), (0, -1, 1))])
    for x in np.arange(.6, L, 2.0): P.add(bar([x, -.045, .0], [x, -.045, 1.08], .040, .020, "zinc", .002, (0, 1, 0))); [P.add(bar([x, -.04, .28 + .17 * i - .029], [x, .030, .28 + .17 * i - .029], .030, .005, "zinc", .001)) for i in range(5)]
    return P.save()


def _tray(P, a, b, rng, cables=5):
    """Perforated cable tray 0.12 m wide from a to b (along x) with loosely laid cables; a, b = middle of the bottom."""
    a, b = np.array(a, float), np.array(b, float); L = b[0] - a[0]; P.add(H.extrude([(-.06, .045), (-.06, 0), (.06, 0), (.06, .045), (.0588, .045), (.0588, .0012), (-.0588, .0012), (-.0588, .045)], a, b, mat="zinc_new"))
    n = int(L / .28)
    for i in range(cables): t = np.linspace(a[0], b[0], n); r = [.0045, .0060, .0035, .0075, .0050][i % 5]; P.add(tube(np.stack([t, a[1] - .04 + .02 * i + .010 * curve_noise(n, max(4, n // 6), rng), a[2] + r + .002 + .010 * np.abs(curve_noise(n, max(4, n // 5), rng)) * (i > 2)], 1), r, 7, "cable" if i % 3 else "pvc_grey", cap=False))


def _shears(P, c, side, mat):
    """Harvest shears on a hook, blades down; c = hook point on a wall that faces +y."""
    c = np.array(c, float); P.add(tube(np.array([c + [0, -.03, 0], c + [0, .006, 0], c + [0, .012, .010]]), .0022, 7, "wire"))
    for s in (-1, 1): P.add(tube(spline([c + [s * .004, .006, -.085], c + [s * .020, .006, -.055], c + [s * .020, .006, -.018], c + [s * .004, .006, -.003], c + [-s * .001, .006, -.002]], 20), .0050, 9, mat)); P.add(H.extrude([(-.006, -.0008), (.006, -.0008), (.002, .0008), (-.006, .0008)], c + [s * .004, .006, -.080], c + [-s * .003, .006, -.145], (0, 1, 0), mat="zinc"))


def gear_side(path, L=26.8, v=0):
    """What hangs on a side wall above the heating pipes: cable tray, water pipe with valves, junction boxes, twine reels, ladder. x from 0 to L, wall plane y = 0 (the interior is +y)."""
    rng = np.random.default_rng(410 + v); P = CPart(path); _tray(P, [-3.2, .10, 2.36], [L + 1.2, .10, 2.36], rng); z = 1.32
    for x in np.arange(-3, L + 1, 2.0): P.add(bar([x, .005, 2.350], [x, .165, 2.350], .030, .018, "zinc")); P.add(H.box([x - .015, .0, 2.22], [x + .015, .006, 2.36], .001, "zinc"))
    P.add(H.pipe([-1.0, .075, z], [L, .075, z], .025, 18, "pvc_grey", 20, .004)); P.add(H.pipe([-1.0, .060, z + .085], [L, .060, z + .085], .0125, 12, "pvc_white", 20, .006))
    for x in np.arange(-.6, L, 1.5): P.add(H.box([x - .012, .0, z - .032], [x + .012, .052, z + .032], .002, "plastic_black"))
    for x in (1.9, 9.9, 17.9, 25.4):                                                       # tapping with ball valve and hose tail
        P.add(lathe([(.025, -.05), (.033, -.05), (.033, .05), (.025, .05)], [x, .075, z], (1, 0, 0), 20, "pvc_grey")); P.add(H.pipe([x, .075, z], [x, .075, z - .16], .016, 14, "pvc_grey")); P.add(H.box([x - .024, .050, z - .12], [x + .024, .100, z - .075], .006, "stake")); P.add(H.box([x - .008, .100, z - .104], [x + .070, .112, z - .092], .003, "handle_red" if x < 15 else "handle_blue"))
        P.add(tube(spline([[x, .075, z - .15], [x, .080, z - .24], [x + .03, .20, z - .30], [x + .10, .24, z - .20], [x + .20, .16, z - .24], [x + .26, .20, z - .62]], 40), .0105, 10, "hose_dusty"))
    for x in (3.5, 11.5, 19.5):                                                            # junction boxes, conduits up to the tray
        P.add(H.box([x - .11, .0, 1.62], [x + .11, .085, 1.90], .010, "gutter_in")); P.add(H.box([x - .095, .085, 1.64], [x + .095, .090, 1.88], .004, "pvc_white")); P.add(H.pipe([x + .03, .04, 1.90], [x + .03, .04, 2.36], .010, 10, "pvc_grey")); P.add(H.pipe([x - .03, .04, 1.90], [x - .03, .04, 2.36], .010, 10, "pvc_grey")); P.add(tube(spline([[x - .05, .04, 1.62], [x - .05, .045, 1.50], [x - .08, .05, 1.42], [x - .3, .05, 1.43]], 16), .0045, 7, "cable"))
    for x0 in (6.4, 14.6, 22.6):                                                           # spare reels, twine coils and a sticky roll on hooks
        for i in range(int(rng.integers(3, 6))):
            x = x0 + .16 * i + rng.normal(0, .01); r = rng.uniform(.045, .075); zc = 1.88 - r; P.add(tube(np.array([[x, -.01, 1.88], [x, .07, 1.88], [x, .085, 1.895]]), .0025, 7, "wire")); m = str(rng.choice(["reel_white", "reel_yellow", "twine_white", "hose"])); a = np.linspace(0, 2 * np.pi, 26)
            for k in range(5 if m in ("twine_white", "hose") else 1): q = tube(np.stack([x + (r + rng.normal(0, .003)) * np.cos(a), .035 + .009 * k + .003 * np.sin(2 * a + k), zc + .003 + (r * rng.uniform(1.0, 1.25)) * np.sin(a) - r * .1], 1), .0045 if m == "hose" else .006 if m == "twine_white" else .013, 7, m, cap=False); P.add(q)
    x0, w = 7.9 + 8 * v, .21                                                               # aluminium ladder leaning on the pipes
    for s in (-1, 1): P.add(bar([x0 + s * w, .47, .02], [x0 + s * (w - .02), .205, 2.62], .022, .060, "chrome", .003, (1, 0, 0))); P.add(H.box([x0 + s * w - .016, .435, .008], [x0 + s * w + .016, .505, .050], .004, "rubber_tyre"))
    for k in range(9): t = (.25 + .28 * k) / 2.6; P.add(H.pipe([x0 - w, .47 - .265 * t, .02 + 2.6 * t], [x0 + w, .47 - .265 * t, .02 + 2.6 * t], .0135, 10, "chrome"))
    return P.save()


def gear_door(path):
    """What hangs on and stands at the door wall, x along the wall (0 to LY, the door is at 7 to 9), wall plane y = 0, interior +y: tray, board, tools, valve station, sacks, roll of cloth."""
    rng = np.random.default_rng(420); P = CPart(path); _tray(P, [.15, .10, 2.60], [LY - .15, .10, 2.60], rng, 4)
    for x in np.arange(.5, LY, 1.0): P.add(bar([x, .005, 2.590], [x, .165, 2.590], .030, .018, "zinc"))
    for x in (9.55, 9.75, 9.88): P.add(H.pipe([x, .06, 1.84], [x, .06, 2.61], .0125, 10, "pvc_grey"))          # conduits of the control box
    u, w_ = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 5), indexing="ij"); x0 = 10.35; P.add(Mesh(np.stack([x0 + .9 * u, 0 * u + .0315, 1.15 + .6 * w_], -1).reshape(-1, 3), grid_faces(7, 5)[:, ::-1], np.stack([.9 * (1 - u), .6 * w_], -1).reshape(-1, 2), "board")); P.add(H.box([x0 - .01, .010, 1.14], [x0 + .91, .030, 1.76], .003, "chrome")); P.add(H.box([x0 + .2, .03, 1.115], [x0 + .7, .075, 1.125], .002, "chrome")); [P.add(H.pipe([x0 + .3 + .08 * i, .05, 1.134], [x0 + .41 + .08 * i, .055, 1.134], .008, 10, m)) for i, m in enumerate(("handle_blue", "handle_red"))]
    P.add(bar([4.75, .020, 1.72], [6.55, .020, 1.72], .060, .024, "zinc")); T_ = ("handle_red", "crate_yellow", "handle_red", "handle_blue", "crate_yellow")          # tool rail between door and boots
    for i in range(5): _shears(P, [4.86 + .13 * i + rng.normal(0, .008), .035, 1.70], 1, T_[i])
    x = 5.62; a = np.linspace(0, 2 * np.pi, 40); P.add(tube(np.array([[x, -.0, 1.71], [x, .11, 1.71], [x, .125, 1.73]]), .0035, 8, "wire")); [P.add(tube(np.stack([x + (.115 + .004 * k % 3 * .004) * np.cos(a), .045 + .012 * k + .004 * np.sin(3 * a + k), 1.57 + (.145 + .006 * np.sin(k * 2.1)) * np.sin(a)], 1), .0065, 8, "hose", cap=False)) for k in range(6)]
    for i, m in enumerate(("twine_white", "twine_white", "reel_yellow")): x = 5.90 + .14 * i; P.add(tube(np.array([[x, -.0, 1.71], [x, .07, 1.71], [x, .08, 1.72]]), .0028, 8, "wire")); [P.add(tube(np.stack([x + (.045 + .002 * k) * np.cos(a), .035 + .010 * k + .003 * np.sin(2 * a + k), 1.655 + .062 * np.sin(a)], 1), .0060, 7, m, cap=False)) for k in range(4)]
    g = np.linspace(-1, 1, 15); A, B = np.meshgrid(g, np.linspace(0, 1, 19), indexing="ij"); f = value_noise((15, 19), 5, rng, 2); X = 6.40 + (.035 + .125 * B ** .6) * A; Y = .045 + .030 * np.cos(A * 9 + 2 * B) * (1 - .4 * B) + .012 * f; P.add(Mesh(np.stack([X, Y, 1.71 - .62 * B - .03 * A ** 2 * (1 - B)], -1).reshape(-1, 3), grid_faces(15, 19), None, "apron")); P.add(H.pipe([6.40, .0, 1.715], [6.40, .07, 1.715], .004, 8, "wire"))          # work apron
    for z, m in ((.80, "pvc_grey"), (1.32, "pvc_grey")): P.add(H.pipe([1.05, .10, z], [2.60, .10, z], .0315, 20, m)); [P.add(H.box([x - .015, .0, z - .036], [x + .015, .072, z + .036], .002, "plastic_black")) for x in (1.15, 2.5)]          # valve station of the irrigation
    for i in range(4):
        x = 1.32 + .34 * i; P.add(H.pipe([x, .10, .80], [x, .10, 1.32], .0165, 14, "pvc_grey")); P.add(H.box([x - .032, .062, 1.00], [x + .032, .138, 1.075], .010, "stake")); P.add(H.pipe([x, .10, 1.07], [x, .10, 1.135], .024, 16, "stake")); P.add(tube(spline([[x, .10, 1.13], [x + .02, .11, 1.18], [x + .06, .08, 1.30], [x + .05, .05, 1.60], [x + .02, .05, 2.60]], 24), .0035, 6, "cable")); P.add(H.box([x - .010, .118, .90], [x + .055, .130, .912], .003, "handle_red")); P.add(H.box([x - .022, .075, .885], [x + .022, .125, .925], .005, "stake"))
    P.add(H.pipe([2.60, .10, .80], [2.82, .10, .80], .0315, 18, "pvc_grey")); P.add(H.pipe([2.82, .10, .84], [2.82, .10, .48], .052, 22, "handle_blue")); P.add(H.pipe([2.82, .10, .90], [2.82, .10, .84], .060, 22, "stake")); P.add(H.pipe([1.05, .10, 1.32], [1.05, .10, .02], .0315, 18, "pvc_grey")); P.add(H.pipe([2.45, .10, 1.35], [2.45, .10, 1.40], .007, 8, "zinc")); P.add(H.pipe([2.45, .085, 1.44], [2.45, .115, 1.44], .034, 24, "chrome")); P.add(H.pipe([2.45, .115, 1.44], [2.45, .1165, 1.44], .030, 24, "pvc_white"))
    for i, (dx, yw) in enumerate(((0, 2), (.02, -4), (-.015, 5), (.62, -3), (.60, 3))):    # sacks of fertiliser on a pallet
        n, m = 25, 19; A, B = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, m), indexing="ij"); f = value_noise((n, m), 4, rng, 3); e = (1 - np.abs(A) ** 5) * (1 - np.abs(B) ** 5); pu = (np.maximum(1 - A ** 4, 0) * np.maximum(1 - B ** 4, 0)) ** .5; k = i if i < 3 else i - 3; z0 = .155 + .118 * k; q = []
        for s in (1, -1): V = np.stack([A * .285 * (1 - .05 * B ** 2), B * .205 * (1 - .06 * A ** 2), s * (.058 * pu + .010 * f * pu) + .058 - .0], -1).reshape(-1, 3); q.append(Mesh(V, grid_faces(n, m)[:, ::s], np.stack([.9 + .225 - .215 * B, .3 + .29 * A], -1).reshape(-1, 2), "board"))
        P.add([g_.transform(rot([0, 0, 1], np.radians(yw)), [3.62 + dx, .33, z0]) for g_ in q])
    for y in (.13, .33, .53): P.add(H.box([3.25, y - .045, .118], [4.60, y + .045, .140], .002, "wood")); P.add(H.box([3.25, y - .045, .014], [4.60, y + .045, .030], .002, "wood"))
    for x in (3.32, 3.92, 4.53): P.add(H.box([x - .05, .09, .030], [x + .05, .57, .118], .002, "wood"))
    a = np.linspace(0, 9 * 2 * np.pi, 260); r = .035 + .0055 * a / (2 * np.pi) + .0012 * np.sin(3 * a); C = np.stack([np.stack([0 * a + x, .20 + r * np.cos(a), .105 + r * np.sin(a)], 1) for x in (12.35 + 1.1, 12.35 + 2.75)]); uv = np.stack([np.broadcast_to(np.linspace(0, 1.65, 2)[:, None], (2, 260)), np.broadcast_to(np.cumsum(np.r_[0, np.diff(a)] * r)[None], (2, 260))], -1); P.add(Mesh(C.reshape(-1, 3), grid_faces(2, 260), uv.reshape(-1, 2), "cloth1"))          # rest of a roll of ground cloth
    return P.save()


def trellis(path):
    """Cross pipe at a structural frame that carries the crop wires of one 8 m span; x = 0 is the frame."""
    rng = np.random.default_rng(8); P = CPart(path); z = WIRE_Z - .002 - .021; P.add(H.pipe([0, .05, z], [0, GH.SPAN - .05, z], .021, 18, "zinc", 12, .004))
    for y in (.03, GH.SPAN - .03): P.add(H.box([-.035, y - .035, z - .03], [.075, y + .035, z + .03], .003, "zinc_new"))
    for y in np.arange(.8, GH.SPAN, 1.6):                                                  # hangers from the lattice girder
        P.add(H.pipe([.0, y, z + .018], [.0, y, GH.EAVE - .52], .0045, 8, "wire")); b = np.linspace(0, 2 * np.pi, 20); P.add(tube(np.stack([0 * b, y + .0245 * np.cos(b), z + .0245 * np.sin(b)], 1), .0035, 7, "wire", cap=False)); P.add(H.pipe([0, y, z + .14], [0, y, z + .20], .0075, 8, "zinc_new"))
    for y0 in ROWS[:5]:
        for s in (-1, 1):
            y = y0 + s * WIRE_DY
            if 0 < y < GH.SPAN: b = np.linspace(-.3, 3.44, 14); P.add(tube(np.stack([.004 * np.sin(b * 3), y + .0036 * np.cos(b), z + .021 + .002 + .0036 * np.sin(b)], 1), .0013, 6, "wire")); P.add(tube(np.stack([0 * b + .006, y + .012 * np.linspace(-1, 1, 14), z + .0235 * np.sqrt(1 - (.012 / .0235 * np.linspace(-1, 1, 14)) ** 2)], 1), .0013, 6, "wire"))
    return P.save()


def headland(path):
    """Concrete path x in [0, HEAD], y in [0, LY], with a worn edge towards the crop."""
    rng = np.random.default_rng(12); P = CPart(path); nx, ny = 30, 27; hn = value_noise((200, 800), 9, rng, 3)
    for k in range(4):
        x, y = np.meshgrid(np.linspace(0, HEAD, nx), np.linspace(0, 4, ny), indexing="ij"); e = np.where(x > HEAD - .01, .012 * curve_noise(ny, 14, rng)[None], 0); z = .012 + .0016 * cv2.remap(hn, ((y + 4 * k) / 16 * 799).astype(np.float32), (x / HEAD * 199).astype(np.float32), cv2.INTER_CUBIC); f = k in (1, 2)
        V = np.stack([x + e * 0, y + 4 * k, z], -1); uv = np.stack([y if not f else 4 - y, x if k % 2 == 0 else x + .1], -1); P.add(Mesh(V.reshape(-1, 3), grid_faces(nx, ny), uv.reshape(-1, 2), f"concrete_{k % 2}"), "floor", collide=True)
        E = V[-1]; W = np.stack([E, E + np.stack([.008 + 0 * E[:, 0], 0 * E[:, 0], np.full(ny, -.006)], 1), E * [1, 1, 0] + [.010, 0, -.02]]); P.add(Mesh(W.reshape(-1, 3), grid_faces(3, ny), np.stack(np.broadcast_arrays(np.linspace(0, 4, ny)[None], np.array([0, .01, .03])[:, None]), -1).reshape(-1, 2), "concrete_0"), "floor")
    return P.save()


# ==== parts: equipment ==============================================================================
def trolley(path, lift=.95):
    """Scissor lift cart on the pipe rail, 1.9 x 0.62 m, front towards +x; z = 0 is the top of the rail pipe (RAIL_Z + RAIL_R above the cloth)."""
    P = CPart(path); f = "paint_frame"; L, zb = 1.80, .20; add = lambda *m: [P.add(q) for q in m]
    for s in (-1, 1): add(bar([-L / 2, s * .17, zb], [L / 2, s * .17, zb], .040, .080, f))
    for x in (-L / 2 + .02, -.30, .30, L / 2 - .02): add(bar([x, -.19, zb], [x, .19, zb], .040, .060, f))
    for x in (-.70, .70):                                                                  # rail wheels with double flange, rubber floor wheels
        add(H.pipe([x, -.33, .072], [x, .33, .072], .0125, 14, "chrome"))
        for s in (-1, 1):
            add(lathe([(.014, -.034), (.093, -.034), (.095, -.030), (.095, -.027), (.074, -.018), (.072, -.010), (.072, .010), (.074, .018), (.095, .027), (.095, .030), (.093, .034), (.014, .034)], [x, s * .25, .072], (0, 1, 0), 44, "zinc")); add(bar([x, s * .17, .06], [x, s * .17, zb - .03], .07, .008, f, .002, (0, 1, 0)))
        for s in (-1, 1): add(lathe([(0, -.020), (.045, -.020), (.048, -.013), (.075, -.018), (.082, -.012), (.082, .012), (.075, .018), (.048, .013), (.045, .020), (0, .020)], [x + .16, s * .10, .020 + .082 - .12], (0, 1, 0), 36, "rubber_tyre")); add(bar([x + .16, s * .10, .01], [x + .16, s * .10, zb], .05, .035, "zinc_new", .003))
    add(H.box([-.62, -.150, zb + .035], [-.10, .150, zb + .215], .012, "plastic_black"), H.box([-.60, -.153, zb + .19], [-.12, .153, zb + .205], .004, "handle_red"), H.box([.06, -.13, zb + .035], [.46, .13, zb + .19], .010, "steel_white"), H.pipe([.20, -.131, zb + .11], [.20, -.140, zb + .11], .016, 18, "handle_red"), H.box([.30, -.135, zb + .08], [.41, -.130, zb + .15], .002, "screen_lcd"))
    a, n = 1.52, 2; h = lift / n; c = np.sqrt(a * a - h * h); z0 = zb + .235                # two stage scissor
    for i in range(n):
        z = z0 + i * h
        for s in (-1, 1): add(bar([-c / 2, s * .150, z], [c / 2, s * .150, z + h], .018, .045, f, .002, (0, 0, 1)), bar([c / 2, s * .126, z], [-c / 2, s * .126, z + h], .018, .045, f, .002, (0, 0, 1)), H.pipe([0, s * .105, z + h / 2], [0, s * .172, z + h / 2], .014, 14, "chrome"))
        for x in (-c / 2, c / 2): add(H.pipe([x, -.175, z], [x, .175, z], .0125, 12, "chrome"))
    for x in (-c / 2, c / 2): add(H.pipe([x, -.175, z0 + lift], [x, .175, z0 + lift], .0125, 12, "chrome"))
    p0, p1 = np.array([-.42, 0, z0 + .02]), np.array([.28, 0, z0 + h * 1.18]); m = p0 + (p1 - p0) * .58; add(H.pipe(p0, m, .030, 20, "plastic_black"), H.pipe(m, p1, .017, 16, "chrome"), H.pipe(m - (p1 - p0) * .01, m + (p1 - p0) * .02, .033, 20, "zinc_new")); add(tube(spline([p0 + [.05, .03, .03], [-.25, .07, z0 + .16], [-.05, .09, z0 + .02], [.10, .05, zb + .18]], 24), .006, 8, "hose"))
    zp = z0 + lift + .045; Lp = 1.86                                                       # platform with toe rim, grating, railing, control box
    for s in (-1, 1): add(bar([-Lp / 2, s * .27, zp], [Lp / 2, s * .27, zp], .030, .060, f))
    for x in np.linspace(-Lp / 2 + .015, Lp / 2 - .015, 5): add(bar([x, -.27, zp - .006], [x, .27, zp - .006], .030, .045, f))
    for y in np.linspace(-.24, .24, 17): add(H.box([-Lp / 2 + .03, y - .0015, zp + .004], [Lp / 2 - .03, y + .0015, zp + .028], .0005, "zinc_new"))
    for x in np.linspace(-Lp / 2 + .05, Lp / 2 - .05, 38): add(H.box([x - .0025, -.255, zp + .018], [x + .0025, .255, zp + .027], .0005, "zinc_new"))
    for s in (-1, 1): add(H.box([-Lp / 2, s * .285 - .0015, zp + .03], [Lp / 2, s * .285 + .0015, zp + .10], .0005, f))
    for s in (-1, 1):
        y = s * .275; r = .016; q = [[-Lp / 2 + .03, y, zp], [-Lp / 2 + .03, y, zp + .98]]; add(tube(np.concatenate([[q[0]], bezier([-Lp / 2 + .03, y, zp + .90], [-Lp / 2 + .03, y, zp + 1.0], [-Lp / 2 + .03, y, zp + 1.02], [-Lp / 2 + .14, y, zp + 1.02], 10), bezier([Lp / 2 - .14, y, zp + 1.02], [Lp / 2 - .03, y, zp + 1.02], [Lp / 2 - .03, y, zp + 1.0], [Lp / 2 - .03, y, zp + .90], 10), [[Lp / 2 - .03, y, zp]]]), r, 14, f), H.pipe([-Lp / 2 + .03, y, zp + .55], [Lp / 2 - .03, y, zp + .55], .013, 12, f)); add(H.pipe([0, y, zp], [0, y, zp + 1.02], .013, 12, f))
    add(H.pipe([Lp / 2 - .03, -.275, zp + 1.02 - .03], [Lp / 2 - .03, .275, zp + 1.02 - .03], .014, 12, f), H.pipe([Lp / 2 - .03, -.275, zp + .55], [Lp / 2 - .03, .275, zp + .55], .012, 12, f), H.pipe([-Lp / 2 + .03, -.27, zp + .95], [-Lp / 2 + .03, .27, zp + .95], .0035, 8, "wire"))
    b = np.array([Lp / 2 - .10, .05, zp + .98]); add(H.box(b - [.05, .11, .05], b + [.05, .11, .06], .010, "crate_yellow"), H.pipe(b + [0, -.06, .06], b + [0, -.06, .085], .018, 18, "handle_red"), H.pipe(b + [0, .02, .06], b + [0, .02, .078], .010, 14, "plastic_black"), H.pipe(b + [0, .07, .06], b + [.01, .07, .125], .006, 10, "plastic_black"), lathe([(0, 0), (.012, .002), (.013, .010), (.009, .018), (0, .021)], b + [.011, .07, .120], (0, 0, 1), 14, "plastic_black", smooth=True))
    add(tube(spline([b + [0, .10, -.05], b + [-.04, .16, -.30], b + [-.05, .20, -.70], [Lp / 2 - .22, .20, zp - .06], [.30, .18, z0 + .30], [.20, .10, zb + .19]], 50), .007, 8, "cable"), H.box([Lp / 2 - .42, -.16, zp + .028], [Lp / 2 - .22, .02, zp + .085], .012, "rubber_tyre")); return P.save()


def crate(path, mat="crate_yellow", v=0):
    """Perforated harvest crate 52 x 36 x 30 cm (container box), origin at the floor centre."""
    P = CPart(path); W, D, Z, t = .52, .36, .30, .0028; b = lambda x0, x1, y0, y1, z0, z1: P.add(H.box([min(x0, x1), min(y0, y1), z0], [max(x0, x1), max(y0, y1), z1], .0009, mat))
    for s in (-1, 1):
        for along, (A, B) in (("x", (W, D)), ("y", (D, W))):
            y0 = s * (B / 2 - t); y1 = s * B / 2; F = (lambda a0, a1, o0, o1, z0, z1: b(a0, a1, o0, o1, z0, z1)) if along == "x" else (lambda a0, a1, o0, o1, z0, z1: b(o0, o1, a0, a1, z0, z1)); F(-A / 2, A / 2, y0, y1, 0, .042); n = 20 if along == "x" else 13
            if along == "x": F(-A / 2, A / 2, y0, y1, .232, Z)
            else: F(-A / 2, -.055, y0, y1, .215, Z); F(.055, A / 2, y0, y1, .215, Z); F(-.055, .055, y0, y1, .275, Z); F(-.055, .055, y0, y1, .215, .232); F(-.06, .06, y0 + s * t, y1 + s * .010, .270, .276)
            for z in (.092, .140, .186): F(-A / 2, A / 2, y0, y1, z - .0035, z + .0035)
            for q in np.linspace(-A / 2 + .012, A / 2 - .012, n): F(q - .0036, q + .0036, y0, y1, .040, .234)
            for q in ((-.26, -.085, .085, .26) if along == "x" else (-.18, .18)): q = np.clip(q, -A / 2 + .004, A / 2 - .004); F(q - .003, q + .003, y1, y1 + s * .010, 0, Z)                          # outer ribs
            F(-A / 2 - .010, A / 2 + .010, y1, y1 + s * .010, Z - .003, Z); F(-A / 2 - .009, A / 2 + .009, y1 + s * .0075, y1 + s * .010, Z - .020, Z); F(-A / 2, A / 2, y1, y1 + s * .008, .228, .231); F(-A / 2, A / 2, y1, y1 + s * .008, .040, .043)
    for x in np.linspace(-W / 2 + .01, W / 2 - .01, 24): b(x - .0025, x + .0025, -D / 2, D / 2, .006, .010)
    for y in np.linspace(-D / 2 + .01, D / 2 - .01, 17): b(-W / 2, W / 2, y - .0025, y + .0025, .005, .009)
    return P.save()


def trap(path, color="yellow", v=0):
    """Sticky card 0.10 x 0.25 m, curled, on a wire to the crop wire; origin = crop wire, card hangs at z -0.45 .. -0.70."""
    P = CPart(path); rng = np.random.default_rng(60 + v); w, h, z0 = .10, .25, -.45; u, q = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 21), indexing="ij"); c = rng.uniform(.004, .014); off = c * u ** 2 + .008 * np.sin(q * 3 + v) + .004 * u * q
    P.add(Mesh(np.stack([u * w / 2, off, z0 - q * h], -1).reshape(-1, 3), grid_faces(13, 21), np.stack([.1 * (v % 4) + .05 + .0495 * u, .25 * (1 - q)], -1).reshape(-1, 2), "trap_" + color)); r0 = .004 * np.sin(v); a = np.radians(np.linspace(200, -40, 10))
    P.add(tube(np.concatenate([np.stack([0 * a, .0034 * np.cos(a), .0034 * np.sin(a)], 1), spline([[0, .002, -.004], [.004, .002, -.02], [-.003, .003, -.2], [0, .004 + r0, z0 + .02], [0, .010 + r0, z0 - .006], [0, r0 - .003, z0 - .008]], 24)]), .0008, 5, "wire")); return P.save()


def plate(path, n):
    """Row number plate 0.20 x 0.15 m; faces -x, origin = plate centre."""
    P = CPart(path); i = n - 1; u, v = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij"); bow = .004 * (u - .5) ** 2 * 4; V = np.stack([-.003 + bow, (.5 - u) * .20, (v - .5) * .15], -1); P.add(Mesh(V.reshape(-1, 3), grid_faces(5, 5), np.stack([.2 * (i % 5) + .0005 + .199 * u, .15 * (1 - i // 5) + .0005 + .149 * v], -1).reshape(-1, 2), "plates"))
    P.add(Mesh((V + [.003, 0, 0]).reshape(-1, 3), grid_faces(5, 5)[:, ::-1], None, "pvc_white")); [P.add(H.pipe([-.0045, s * .030, .062], [.002, s * .030, .062], .0035, 10, "zinc_new")) for s in (-1, 1)]; return P.save()


def climate_box(path):
    """Aspirated climate box with louvred intake on three cords; origin = centre of the box, cords go up to the girder."""
    P = CPart(path); m = "gutter_in"; P.add(H.box([-.20, -.09, -.12], [.20, .09, .12], .014, m)); P.add(H.box([-.215, -.105, .12], [.215, .105, .132], .010, m))
    for i in range(7): z = -.09 + .026 * i; P.add(H.extrude([(0, 0), (.018, -.012), (.018, -.0145), (0, -.003)], [.02, -.090, z], [.18, -.090, z], mat=m)); P.add(H.box([.02, -.0915, z + .002], [.18, -.0900, z + .020], .0005, "stake"))
    P.add(lathe([(.030, 0), (.046, 0), (.046, .016), (.042, .018), (.030, .004)], [-.10, -.090, .0], (0, -1, 0), 32, m)); P.add(lathe([(0, .001), (.031, .001)], [-.10, -.090, .0], (0, -1, 0), 28, "stake")); [P.add(H.box([-.10 - .040, -.0985, z - .001], [-.10 + .040, -.0965, z + .001], .0004, "wire")) for z in (-.024, -.012, 0, .012, .024)]; P.add(H.box([-.055, -.0912, -.105], [.0, -.0900, -.075], .0004, "screen_lcd")); P.add(H.box([-.19, -.0908, .075], [-.06, -.0900, .108], .0004, "handle_blue"))
    zt = GH.EAVE - .55 - 2.05
    for x, y in ((-.18, 0), (.18, .06), (.18, -.06)): P.add(H.pipe([x, y, .13], [x * .15, y * .1, .55], .0013, 6, "wire"))
    P.add(H.pipe([0, 0, .55], [0, 0, zt], .0018, 6, "wire")); a = np.linspace(0, 5 * 2 * np.pi, 120); P.add(tube(np.concatenate([[[.05, .06, .13]], np.stack([.02 + (.055 + .003 * np.sin(a * .7)) * np.cos(a), .03 + .010 * a / 31 + .004 * np.sin(a * 1.7), .24 + .06 * np.sin(a)], 1), [[.01, .01, .42], [.004, .004, .70], [.004, .004, zt]]]), .0032, 7, "cable")); return P.save()


def fan(path):
    """Circulation fan of greenhouse.fan(); origin on the floor below, axis along x, centre at z = 3.62."""
    P = CPart(path); GH.fan(P, [0, 0, 3.62], np.random.default_rng(1)); P.add(H.box([-.05, .235, 3.60], [.05, .285, 3.68], .006, "pvc_grey")); P.add(tube(spline([[0, .26, 3.68], [.03, .28, 3.85], [0, .20, GH.EAVE - .56]], 16), .0035, 7, "cable")); return P.save()


def litter(path, v=0, L=4.0):
    """Dry leaf pieces, coir crumbs and twine ends on the cloth of one path (x in [0, L], |y| < 0.8), densest under the gutters."""
    rng = np.random.default_rng(800 + v); P = CPart(path); boxes = [(.17, .775, .052, .17), (.475, .775, .055, .17), (.80, .775, .052, .16), (.17, .24, .05, .13), (.46, .25, .05, .14), (.81, .25, .05, .14)]
    for i in range(95):
        s = float(np.clip(rng.lognormal(np.log(.017), .60), .006, .062)); y = rng.choice([-1, 1]) * np.clip(rng.normal(.55, .16), 0, .8) if rng.random() < .75 else rng.uniform(-.45, .45); n = 13; A, B = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij"); q = np.sqrt(np.clip(1 - B ** 2 / 2, 0, 1)); X, Y = A * q, B * np.sqrt(np.clip(1 - A ** 2 / 2, 0, 1)); r = np.hypot(X, Y); th = np.arctan2(Y, X); k = 1 + .16 * np.sin(th * rng.integers(3, 6) + rng.uniform(0, 6)) + .10 * np.sin(th * 7 + rng.uniform(0, 6))
        z = value_noise((n, n), 4, rng, 3) * .55 + rng.uniform(.1, .9) * X ** 2 + rng.uniform(-.2, .7) * Y ** 2 * r; z = z - z.min(); cu, cv, ru, rv = boxes[rng.integers(6)]; f = .75; uv = np.stack([cu + ru * f * X * .8, cv + rv * f * Y * .8], -1); m = Mesh(np.stack([X * k * s, Y * k * s * rng.uniform(.6, 1), z * s * rng.uniform(.3, .9) + .0035], -1).reshape(-1, 3), grid_faces(n, n), uv.reshape(-1, 2), str(rng.choice(["leaf_dry", "leaf_pale", "leaf_yellow"], p=[.52, .40, .08]))); P.add(m.transform(rot([0, 0, 1], rng.uniform(0, 6.3)), [rng.uniform(.06, L - .06), y, .0045 * (abs(y) > .33)]), "old_leaf")
    n = 420; c = np.stack([rng.uniform(0, L, n), rng.choice([-1, 1], n) * np.clip(np.abs(rng.normal(.52, .10, n)), 0, .8), np.full(n, .0040)], 1); c[:, 2] += .0045 * (np.abs(c[:, 1]) > .35); s = np.clip(rng.lognormal(np.log(.0022), .5, n), .0008, .008); e = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -.6]]); F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    V = c[:, None] + e[None] * s[:, None, None] * rng.uniform(.5, 1.3, (n, 6, 1)); P.add(Mesh(V.reshape(-1, 3), (F[None] + 6 * np.arange(n)[:, None, None]).reshape(-1, 3), None, "crumb"), "floor")
    for i in range(5): x, y = rng.uniform(.2, L - .2), rng.uniform(-.7, .7); a = np.cumsum(rng.normal(0, .5, 14)); p = np.cumsum(np.stack([np.cos(a), np.sin(a), 0 * a], 1) * .013, 0) + [x, y, .0050]; p[:, 2] += .0045 * ss(np.abs(p[:, 1]), .31, .35); P.add(twist(spline(p, 60)), "string")
    return P.save()


# ==== shell =========================================================================================
def _rebind(path, src, dst):
    """Copy a greenhouse part look: meshes that use Looks/<src> get the material dst of this module (own file only)."""
    st = Usd.Stage.Open(path); get = _mats(st, "/part", os.path.join(OUT, "textures")); m = get(dst); n = 0
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh) and UsdShade.MaterialBindingAPI(p).GetDirectBinding().GetMaterialPath().name == src: UM.bind(p, m); n += 1
    st.GetRootLayer().Save(); return n


def _part(a):
    name, f, k = a; p = f"{OUT}/{name}.usdc"; n = globals()[f](p, **k) if f in globals() else getattr(GH, f)(p, **k)
    if f == "bay": _rebind(p, "galv", "steel_white"); _rebind(p, "glass", "roof_glass")
    if f == "side_wall": _rebind(p, "film", "wall_film_n" if name == "wall_n" else "wall_film"); _rebind(p, "white_paint", "steel_white")
    return name, n, os.path.getsize(p) / 1e6


def part_list(lean=0.0):
    J = [(f"bed_{v}", "bed", dict(v=v)) for v in range(NV)] + [("co2_0", "co2", {}), ("co2_1", "co2", dict(v=1)), ("row_end_b", "row_end", dict(brace=False))] + [(f"string_{v}", "string", dict(v=v, lean=lean)) for v in range(8)] + [(f"rail_{v}", "rail", dict(v=v)) for v in range(2)] + [(f"litter_{v}", "litter", dict(v=v)) for v in range(NLIT)] + [(f"plate_{n}", "plate", dict(n=n)) for n in range(1, len(ROWS) + 1)]
    J += [(f"trap_{c}_{v}", "trap", dict(color=c, v=v)) for c in ("yellow", "blue") for v in range(2)] + [(f"crate_{c}", "crate", dict(mat="crate_" + c)) for c in ("yellow", "green", "blue")] + [(n, n, {}) for n in ("row_end", "header", "trellis", "wall_pipes", "gear_door", "headland", "trolley", "climate_box", "fan")]
    return J + [(f"gear_side_{v}", "gear_side", dict(v=v)) for v in range(2)] + [("bay_a", "bay", dict(seed=11)), ("bay_vent", "bay", dict(vent_open=True, seed=12)), ("floor", "floor", dict(x0=HEAD, x1=LX, y0=0, y1=LY, seed=5)), ("wall_x", "side_wall", dict(L=LX)), ("wall_n", "side_wall", dict(L=LX)), ("wall_y", "side_wall", dict(L=LY)), ("wall_door", "side_wall", dict(L=LY, door=True))]


def build_parts(outdir=OUT, workers=4, only=None, lean=0.0):
    """Write all USD parts into outdir (default out/cucumber/house). lean = offset along x between wire hook and stem base."""
    global OUT
    from concurrent.futures import ProcessPoolExecutor
    OUT = outdir; os.makedirs(outdir, exist_ok=True); J = [j for j in part_list(lean) if only is None or any(j[0].startswith(o) for o in only)]
    if not os.path.exists(f"{outdir}/textures/slab_0_relief.npy"): bake_textures(outdir, workers)
    if workers <= 1: return [_part(j) for j in J]
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(_part, J))
    return R


# ==== layout ========================================================================================
def string_positions(rows=None, seed=0, lean=0.0):
    """Exact twine ends for the plant assembler: list of slots (x, y, side, string_top, string_bottom) in house coordinates.
    x, y = plant hole of the growing cube (its top is at z = CUBE_Z), side = -1 / +1 gutter of the row, string_top = point on the crop wire."""
    out = []
    for r in (range(len(ROWS)) if rows is None else rows):
        for k in range(int(round((X1 - X0) / MOD))):
            v, flip = _bed_choice(r, k, seed); poses = cube_poses(v)
            for x, y, yaw, side in poses:
                if flip: x, y, side = MOD - x, -y, -side
                gx, gy = X0 + k * MOD + x, ROWS[r] + y; top = np.array([gx - lean * -side, ROWS[r] + side * WIRE_DY, float(wire_z(gx))]); out.append((float(gx), float(gy), int(side), top.tolist(), (top + [lean * -side, -side * (WIRE_DY - GUT_DY), -STR_DZ]).tolist()))
    return out


def _bed_choice(r, k, seed=0):
    g = np.random.default_rng((seed, r, k)); return int((r + 2 * k + g.integers(2)) % NV), bool(g.integers(2))


def layout(seed=0, lean=0.0, strings=True, shell=True, props=True, outdir=OUT):
    """Placements [(usd, translate, yaw_deg, scale)] of the 32 x 16 m house and the plant slots (see string_positions)."""
    rng = np.random.default_rng(seed + 77); u = lambda n: f"{outdir}/{n}.usdc"; Pl = []; put = lambda n, t, yaw=0.0, sc=None: Pl.append((n if os.path.isabs(n) else u(n), [float(q) for q in t], float(yaw), sc))
    if shell:
        for i in range(8):
            for j in range(2): put("bay_vent" if (i + j) % 2 else "bay_a", [i * GH.BAY, j * GH.SPAN, 0])
        put("floor", [0, 0, 0]); put("headland", [0, 0, 0]); put("wall_n", [0, 0, 0]); put("wall_x", [LX, LY, 0], 180); put("wall_door", [0, LY, 0], -90); put("wall_y", [LX, 0, 0], 90); put("header", [LX - .30, 0, 0]); put("gear_side_0", [3.4, 0, 0]); put("gear_side_1", [3.4 + 26.8, LY, 0], 180); put("gear_door", [0, LY, 0], -90); put("wall_pipes", [3.4, .13, 0]); put("wall_pipes", [3.4 + 26.8, LY - .13, 0], 180)
        for i in range(1, 8):
            for j in range(2): put("trellis", [i * GH.BAY, j * GH.SPAN, 0])
        for i in (1, 4, 7):
            for j in range(2): put("fan", [i * GH.BAY - 2.0, j * GH.SPAN + 4.0, 0], 180 * j)
    for r, y in enumerate(ROWS):
        for k in range(int(round((X1 - X0) / MOD))):
            v, flip = _bed_choice(r, k, seed); put(f"bed_{v}", [X0 + (k + flip) * MOD, y, 0], 180 * flip); put(f"co2_{k % 2}", [X0 + k * MOD, y, 0])
        put("row_end_b" if abs(y % GH.SPAN) < .01 else "row_end", [X0, y, 0]);      # the brace would hit the house post
        put("row_end", [X1, y, 0], 180); put(f"plate_{r + 1}", [X0 - .12 - .038, y + rng.normal(0, .004), 1.67 + rng.normal(0, .006)], rng.normal(0, 3))
    for i, y in enumerate(PATHS):
        put(f"rail_{i % 2}", [X0, y, 0])
        for k in range(7): f = int(rng.integers(2)); put(f"litter_{rng.integers(NLIT)}", [X0 + (k + f) * MOD, y, 0], 180 * f)
    slots = string_positions(None, seed, lean)
    if strings:
        for i, s in enumerate(slots):                                                      # one type per row, a few replacements
            kinds = [(1, 3, 5, 7), (2, 6), (0, 4)][(0, 0, 1, 1, 0, 2, 0, 0, 1)[i * len(ROWS) // len(slots)]]; kinds = kinds if rng.random() > .05 else (0, 2, 4, 6); v = int(rng.choice(kinds)); put(f"string_{v}", s[3], 0 if s[2] < 0 else 180)
    if props:
        for r in range(len(ROWS)):                                                         # traps on the crop wires
            for k, x in enumerate(np.arange(5.2 + 1.3 * (r % 3), X1 - 1, 4.6)): s = 1 if (r + k) % 2 else -1; put(f"trap_{'blue' if (r + 2 * k) % 5 == 0 else 'yellow'}_{rng.integers(2)}", [x, ROWS[r] + s * WIRE_DY, float(wire_z(x))], rng.uniform(-30, 30) + 180 * rng.integers(2))
        put("climate_box", [16.07, ROWS[4] - .19, 2.05], 4); put("trolley", [X0 + 1.42, PATHS[3], RAIL_Z + RAIL_R], 180)
        for n, x, y, z, a in (("yellow", 1.05, 7.35, .013, 88), ("yellow", 1.06, 7.36, .3145, 90.5), ("yellow", 1.04, 7.34, .616, 86), ("yellow", 1.07, 7.77, .013, 93), ("green", 1.05, 7.79, .3145, 89), ("blue", .46, 9.3, .013, 4), ("blue", .47, 9.31, .3145, 1)): put("crate_" + n, [x, y, z], a)
        D = f"{ROOT}/assets_src/prepared/props"
        for n, t, a in (("korean_fire_extinguisher_01", [.30, 3.1, .013], 20), ("plastic_broom", [.25, 11.2, .013], 80), ("rubber_boots", [.34, 10.4, .013], 75), ("industrial_pastic_container", [.44, 15.35, .013], 6), ("hand_truck", [.45, 4.6, .013], 265), ("garden_hose_wall_mounted_01", [.06, 12.05, 1.15], -90), ("cardboard_box_01", [.64, 1.45, .014], 8)): put(f"{D}/{n}.usda", t, a)
    return Pl, slots


def scene(path=f"{ROOT}/out/scenes/cucumber_empty.usda", seed=0):
    """Test stage without plants, plus the camera file for scripts/render_isaac.py."""
    from .strawberry_scene import Stage
    S = Stage(path); Pl, slots = layout(seed); g = set()
    for i, (usd, t, yaw, sc) in enumerate(Pl):
        n = os.path.splitext(os.path.basename(usd))[0].lstrip("_"); a = n.split("_")[0]
        if a not in g: S.group(a); g.add(a)
        S.ref(f"{a}/{n}_{i:04d}", usd, t, yaw, sc)
    y = PATHS[3]; yb = ROWS[3] - GUT_DY
    cams = dict(aisle=dict(eye=[5.4, PATHS[4] - .03, 1.50], target=[17, PATHS[4] + .02, 1.36], hfov=68), bed=dict(eye=[12.05, yb - .52, 1.06], target=[12.42, yb + .06, .66], hfov=52, fstop=800, focus=.80), close=dict(eye=[14.45, ROWS[3] - GUT_DY - .30, .93], target=[14.52, ROWS[3] - GUT_DY, .70], hfov=58, fstop=1100, focus=.36), head=dict(eye=[.42, 3.55, 1.60], target=[4.1, 6.9, .92], hfov=74),
                hook=dict(eye=[12.0, PATHS[1] + .04, 2.62], target=[12.72, ROWS[1] - WIRE_DY, 2.90], hfov=50, fstop=560, focus=.80), rail=dict(eye=[7.6, PATHS[4] - .1, .62], target=[9.4, PATHS[4] + .12, .10], hfov=60), wide=dict(eye=[.6, 8.7, 2.5], target=[14, 6.6, 1.5], hfov=80))
    n = S.save(cams); json.dump([dict(x=a, y=b, side=c, string_top=d, string_bottom=e) for a, b, c, d, e in slots], open(f"{OUT}/slots.json", "w")); return n, len(slots)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("textures", "all"): bake_textures(only=sys.argv[2:] or None)
    if cmd in ("parts", "all"):
        for r in build_parts(only=sys.argv[2:] or None): print("part %-14s %8d tris %7.2f MB" % r, flush=True)
    if cmd in ("scene", "all"): print("scene: placements, slots", scene())
