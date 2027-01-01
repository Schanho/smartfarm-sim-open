"""Textures of the lab mock-up without plants: powder coat, beam with scuffs, white boards, EPS foam, embossed panel, wall paint, printed sky, partition cloth -> out/lab/textures.

Everything is made here from noise plus two CC0 sources: ambientCG Styrofoam001 (real bead relief) and the Poly Haven sky kloofendal_48d (cloud shapes of the print).
The two photos in refs/lab were only looked at (sizes, positions, colours), no pixel of them is used. Heights in mm, px = mm per pixel, image row 0 = top of the part.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from texlib import blur, fbm, lin, mix, normal_gl, srgb8, ss, warp                     # noqa: E402
from sfgen.lab_spec import G, RACK_W                                                    # noqa: E402

ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "out/lab/textures"); K = RACK_W / .780       # K rescales features that were measured in the photos
STY = os.path.join(ROOT, "assets_src/pbr/Styrofoam001/Styrofoam001_2K-JPG_"); SKY = os.path.join(ROOT, "assets_src/hdri/kloofendal_48d_partly_cloudy_puresky/kloofendal_48d_partly_cloudy_puresky_4k.hdr")


def save(name, alb, h=None, rough=None, px=.2, k=1.0, n=None):
    """alb linear rgb, h height map in mm (or n = ready normal), rough 0..1."""
    os.makedirs(OUT, exist_ok=True); w = lambda s, im, *a: (cv2.imwrite(f"{OUT}/new_{name}_{s}", im, *a), os.replace(f"{OUT}/new_{name}_{s}", f"{OUT}/{name}_{s}"));          # replaced in one step: a renderer that has the old file open keeps it
    w("albedo.jpg", srgb8(alb)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if h is not None:
        n = normal_gl(h, px, k)
    if n is not None:
        d = np.random.default_rng(7).random(n.shape, dtype=np.float32); w("normal.png", np.clip(np.floor((n * .5 + .5) * 255 + d), 0, 255).astype(np.uint8)[..., ::-1])
    if rough is not None:
        w("rough.jpg", np.clip(rough * 255 + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])


def full(shape, c):
    a = np.empty(shape + (3,), np.float32); a[:] = c; return a


def specks(shape, px, n, r_mm, rng, box=None):
    """Mask of n small irregular crumbs, r_mm = (min, max) radius; box = (x0, y0, x1, y1) as a share of the picture."""
    m = np.zeros(shape, np.uint8); h, w = shape; x0, y0, x1, y1 = box or (0, 0, 1, 1)
    for _ in range(n):
        r = rng.uniform(*r_mm) ** 1.0 / px; c = (rng.uniform(x0, x1) * w, rng.uniform(y0, y1) * h); a = np.sort(rng.uniform(0, 2 * np.pi, 7)); q = np.stack([c[0] + r * rng.uniform(.4, 1.2, 7) * np.cos(a) * rng.uniform(.7, 1.8), c[1] + r * rng.uniform(.4, 1.2, 7) * np.sin(a)], 1)
        cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m, (0, 0), .7).astype(np.float32) / 255


def scratches(shape, px, n, L, rng, box=None, ang=(0, np.pi), width=1):
    m = np.zeros(shape, np.uint8); h, w = shape; x0, y0, x1, y1 = box or (0, 0, 1, 1)
    for _ in range(n):
        a, l = rng.uniform(*ang), rng.uniform(*L) / px; t = np.linspace(-.5, .5, 12); b = rng.normal(0, .08); c = np.array([rng.uniform(x0, x1) * w, rng.uniform(y0, y1) * h]); d = np.array([np.cos(a), np.sin(a)]); q = c + l * (t[:, None] * d + (b * (t ** 2 * 4 - 1))[:, None] * d[::-1] * [-1, 1])
        cv2.polylines(m, [np.round(q * 16).astype(np.int32)], False, int(rng.uniform(70, 255)), width, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


PAINT = np.array([.480, .470, .512], np.float32)         # light grey powder coat, slightly lilac (against the foam and the board under the same light, photo b)


def paint(seed=11):
    """Tile 0.3 m."""
    s, px, r = (2048, 2048), 300 / 2048, np.random.default_rng(seed); o = fbm(s, px, 2.2, .30, 1.0, seed=seed); c = fbm(s, px, 120, 8, 1.6, seed=seed + 1); g = fbm(s, px, .9, .15, .6, seed=seed + 2)
    dirt = specks(s, px, 45, (.10, .32), r); sc = scratches(s, px, 16, (4, 26), r); A = full(s, PAINT) * (1 + .012 * c + .010 * g)[..., None]; A = mix(A, full(s, (.10, .09, .08)), .7 * dirt); A = mix(A, A * 1.22, .35 * sc)
    save("paint", A, .0065 * o + .05 * fbm(s, px, 80, 14, 2.0, seed=seed + 3), np.clip(.40 + .02 * c + .015 * g + .1 * dirt, 0, 1), px)


def beam(name, L, per, crease, seed, scuffs=()):
    """1:1 beam skin: u = along the beam (L mm), v = developed profile from the top edge down (per mm). crease = distance of the lower crease from the top edge, scuffs = (x mm, length mm) of rubbed places there."""
    px = L / 4096; s = (int(round(per / px)), 4096); r = np.random.default_rng(seed); o = fbm(s, px, 2.2, .3, 1.0, seed=seed); c = fbm(s, px, 160, 10, 1.6, (2, 1), seed=seed + 1); g = fbm(s, px, .9, .15, .6, seed=seed + 2); y = (np.arange(s[0], dtype=np.float32)[:, None] + .5) * px; x = (np.arange(4096, dtype=np.float32)[None] + .5) * px
    A = full(s, PAINT) * (1 + .014 * c + .010 * g)[..., None]; h = .0065 * o; R = .38 + .02 * c
    dust = ss(c + .5 * o, .2, 2.2) * (np.exp(-((y - 14.5) / 2.2) ** 2) + .35 * np.exp(-((y - 24) / 3) ** 2)); A = mix(A, full(s, (.20, .185, .165)), .55 * dust); R = R + .2 * dust
    for x0, l in scuffs:                                                                    # paint rubbed to a crackled white skin with thin dark cracks
        w = np.exp(-(((x - x0) / (.5 * l)) ** 4)) * np.exp(-((y - crease - 2.4 - 1.0 * np.sin(x / 17 + x0)) / 1.1) ** 2) * ss(fbm(s, px, 60, 6, 1.4, seed=seed + 6), -.7, .9); q = fbm(s, px, 4, .3, 1.0, (2.2, 1), seed=seed + 5); hi, lo = ss(q, .3, .9) * w, ss(-q, .5, 1.0) * w; A = mix(A, full(s, (.78, .78, .79)), .80 * hi); A = mix(A, full(s, (.17, .17, .18)), .55 * lo); h = h + .12 * (hi - lo); R = R + .2 * hi
    d = specks(s, px, 60, (.10, .35), r); sc = scratches(s, px, 14, (5, 40), r, ang=(-.35, .35)); A = mix(A, full(s, (.07, .06, .055)), .75 * d); A = mix(A, A * 1.25, .4 * sc); save(name, A, h, np.clip(R, 0, 1), px)


def board(name, w, d, seed, dirty=False):
    """1:1 white coated board, w x d mm, image bottom = front edge."""
    px = w / 4096; s = (int(round(d / px)), 4096); r = np.random.default_rng(seed); c = fbm(s, px, 400, 30, 1.7, seed=seed); g = fbm(s, px, 1.6, .3, .8, seed=seed + 1); sm = ss(fbm(s, px, 120, 6, 1.5, (3, 1), seed=seed + 2), .8, 2.4)
    A = full(s, (.80, .795, .78)) * (1 + .008 * c - .02 * sm)[..., None]; d1 = specks(s, px, 26, (.12, .45), r); d2 = specks(s, px, 3, (.5, .8), r, (.05, .1, .6, .95)); A = mix(A, full(s, (.10, .085, .07)), .8 * np.maximum(d1, d2)); sc = scratches(s, px, 22, (8, 70), r); A = mix(A, A * .9, .5 * sc)
    if dirty:                                                                               # neighbour shelf: dark crumbs in the back corner and rubbed marks along the left edge
        crumb = np.zeros(s, np.float32)
        for k, n in ((.010, 90), (.020, 85), (.045, 30)):
            q = np.zeros(s, np.uint8); X = np.abs(r.normal(0, k, n)) * 1.5 + .002; Y = np.abs(r.normal(0, k * .9, n)) + .002
            for a, b in zip(X, Y): cv2.circle(q, (int(a * s[1] * 16), int(b * s[1] * 16)), int(np.clip((.28 + r.exponential(.24)) / px, 1.2, 6.5) * 16), 255, -1, cv2.LINE_AA, 4)
            crumb = np.maximum(crumb, cv2.GaussianBlur(q, (0, 0), .8) / 255.)
        film = np.exp(-(np.hypot(x_ := (np.arange(s[1], dtype=np.float32)[None] + .5) * px, (y_ := (np.arange(s[0], dtype=np.float32)[:, None] + .5) * px) * 1.1) / 17) ** 2) * ss(fbm(s, px, 5, .5, 1.0, seed=seed + 8), -.8, 1.2)
        ed = 7.0 + 1.3 * fbm((s[0], 8), px, 60, 6, 1.4, seed=seed + 9)[:, :1] + .012 * y_; rub = np.exp(-((x_ - ed) / 1.25) ** 2) * ss(fbm(s, px, 7, .6, 1.0, seed=seed + 7), -.55, .25) * ss(y_, 14, 26) + .8 * scratches(s, px, 130, (.8, 4.0), r, (.018, .06, .034, .95), (1.2, 1.9), 1) * ss(fbm(s, px, 18, 1.0, 1.2, seed=seed + 7), .1, 1.0); A = mix(A, full(s, (.20, .18, .16)), .72 * film); A = mix(A, full(s, (.035, .032, .032)), .93 * np.clip(np.maximum(crumb, rub), 0, 1))
    save(name, A, .0025 * g + .002 * fbm(s, px, 8, 1.5, 1.2, seed=seed + 3), np.clip(.30 + .05 * sm + .02 * c + .2 * d1, 0, 1), px)


def _sty(shape, px, seed):
    """Bead relief of the scan (tile taken as 0.2 m) resampled to px: normal xy and shade, both wrap."""
    k = .2e3 / 2048 / px; out = []
    for f, g in (("NormalGL.jpg", 0), ("AmbientOcclusion.jpg", 1), ("Displacement.jpg", 1)):
        im = cv2.imread(STY + f, 1)[..., ::-1].astype(np.float32) / 255; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); r = np.random.default_rng(seed); im = np.roll(im, tuple(r.integers(0, im.shape[0], 2)), (0, 1)); im = np.tile(im, (shape[0] // im.shape[0] + 1, shape[1] // im.shape[1] + 1, 1))[:shape[0], :shape[1]]; out.append(im if not g else im[..., 0])
    n, ao, dis = out; n = n * 2 - 1; n /= np.maximum(n[..., 2:], .2); return n[..., :2], ao, dis


def beads(shape, px, pitch, rng):
    """Pressed EPS beads: distance to the nearest joint (mm), a random value per bead and a mask of the small gaps where three beads meet, from the Voronoi cells of a jittered hexagonal grid."""
    from scipy.spatial import cKDTree
    h, w = shape[0] * px, shape[1] * px; gy, gx = np.meshgrid(np.arange(-2, h / (pitch * .87) + 3), np.arange(-2, w / pitch + 3), indexing="ij"); c = np.stack([(gx + .5 * (gy % 2)) * pitch, gy * pitch * .87], -1).reshape(-1, 2) + rng.normal(0, .17 * pitch, (gy.size, 2)); Y, X = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32); d, i = cKDTree(c).query(np.stack([(X + .5) * px, (Y + .5) * px], -1).reshape(-1, 2), k=3, workers=8)
    a, b = c[i[:, 0]], c[i[:, 1]]; e = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(a - b, axis=1)); v = rng.random(len(c)).astype(np.float32); g = np.exp(-((d[:, 2] - d[:, 0]) / .30) ** 2) * (v[i].sum(1) % 1 > .72); return e.reshape(shape).astype(np.float32), v[i[:, 0]].reshape(shape), g.reshape(shape).astype(np.float32)


MARKS = ((243, 76.9), (470, 76.5), (697, 75.5))            # ejector marks: x, distance from the top edge, mm (photo b)
VENT = (80.0 / K, 15.82 / K)                               # vent lines of the mould in photo b: rack coordinate of one long line, pitch (long and broken lines alternate), mm
BRUISES = ((651.3, 1.1, 1.7), (662.6, 1.4, 1.4), (668.0, .8, 1.8), (680.5, 2.0, 1.1), (707.5, .9, 1.5), (560, 2.2, .6), (505, 3.5, .5), (350, 2.6, .5), (120, 2.2, .5), (62, 1.0, .9))          # chips of the lower edge: x, half width, height, mm
CREASE = ((613, 85.4), (623, 82.5), (645, 80.9), (665, 80.9), (679, 77.5), (693, 75.7))            # shallow crease: x, distance from the top edge, mm


def foam_front(L, H, x0, seed=21):
    """1:1 front of the moulded EPS block, L x H mm, x0 = rack coordinate of its left end. Flat skin; what one sees is the honeycomb of the pressed beads (stronger to the right and at the bottom), small torn pits at bead corners, the vent lines, three ejector marks and one crease."""
    px = L / 6144; s = (int(round(H / px)), 6144); r = np.random.default_rng(seed); nxy, ao, dis = _sty(s, px, seed); y = (np.arange(s[0], dtype=np.float32)[:, None] + .5) * px; x = (np.arange(6144, dtype=np.float32)[None] + .5) * px; h = np.zeros(s, np.float32); lines = np.zeros(s, np.float32); X0 = VENT[0] * K - x0; p = VENT[1] * K
    for i in range(-int(X0 / p) - 1, int((L - X0) / p) + 1):
        xl = X0 + i * p + r.normal(0, .20); t = r.normal(0, .003); op = r.uniform(.62, 1.0) * (.75 if (xl + x0) < 160 * K else 1); g = np.exp(-((x - xl - t * (y - 40)) / .20) ** 2) * (.78 + .22 * np.clip(fbm((s[0], 8), px, 14, 1, 1.2, seed=seed + i)[:, :1], -1, 1)); end = (.72 + r.normal(0, .006)) * H
        for a, b in (((.145 + r.normal(0, .012)) * H, end),) if i % 2 == 0 else ((-3, (.33 + r.normal(0, .012)) * H), ((.53 + r.normal(0, .012)) * H, end)):
            lines = np.maximum(lines, op * g * ss(y, a, a + 2.5) * (1 - ss(y, b - 4, b)))
    h -= .20 * lines; ring = np.zeros(s, np.float32); inside = np.zeros(s, np.float32)
    for (mx, my), op in zip(MARKS, (.22, .85, .70)):
        d = np.hypot(x - (mx * K - x0), y - my * K * (H / (91.3 * K))); ring = np.maximum(ring, op * np.exp(-((d - 7.0 * K) / .28) ** 2)); inside = np.maximum(inside, op * (1 - ss(d, 6.6 * K, 7.0 * K)))
    web = np.exp(-(beads(s, px, 2.3 * K, r)[0] / .16) ** 2) * inside; h -= .30 * ring + .20 * web - .12 * inside * fbm(s, px, 3, .6, 1.2, seed=seed + 70)
    e, cell, gap = beads(s, px, 2.75 * K, r); right = ss(x / L, .42, .90); amt = np.clip(.20 + .62 * right + .40 * ss(y, .70 * H, .95 * H) + .18 * fbm(s, px, 70, 8, 1.5, seed=seed + 90), .10, 1.15) * (1 - .6 * inside); wob = .75 + .5 * ss(fbm(s, px, 6, 1, 1.2, seed=seed + 92), -1, 1); joint = np.exp(-(e / .30) ** 2) * amt * wob; h += (.095 * np.sqrt(np.clip(e / 1.1, 0, 1)) + .050 * (cell - .5)) * amt
    pit = np.zeros(s, np.uint8); lip = np.zeros(s, np.uint8); gy, gx = np.nonzero(gap > .5); n = 260; k = r.integers(0, len(gx), 40 * n); k = k[r.random(len(k)) < (.12 + .88 * ss(gx[k] / s[1], .22, .55)) * (.5 + .5 * ss(np.abs(gy[k] / s[0] - .5), .5, .1))][:n]          # torn places at bead corners: irregular, 0.5 to 1.6 mm, each with a raised lit edge below it
    for i, j in zip(gx[k], gy[k]):
        q = r.lognormal(-.95, .38) * K / px; t = np.sort(r.uniform(0, 2 * np.pi, 9)); f = r.uniform(.35, 1.15, 9); Q = np.stack([i + q * f * np.cos(t) * r.uniform(.8, 1.7), j + q * f * np.sin(t) * .8], 1); cv2.fillPoly(lip, [np.round((Q + [.30 * q, .75 * q]) * 16).astype(np.int32)], int(r.uniform(90, 255)), cv2.LINE_AA, 4); cv2.fillPoly(pit, [np.round(Q * 16).astype(np.int32)], int(r.uniform(90, 255)), cv2.LINE_AA, 4)
    pit = cv2.GaussianBlur(pit, (0, 0), .12 / px).astype(np.float32) / 255; lip = np.clip(cv2.GaussianBlur(lip, (0, 0), .15 / px).astype(np.float32) / 255 - pit, 0, 1); h += .10 * lip - .40 * pit
    cx, cy = np.array([[(a * K - x0), b * K * (H / (91.3 * K))] for a, b in CREASE]).T; yc = np.interp(x[0], cx, cy).astype(np.float32)[None]; in_ = ss(x, cx[0], cx[0] + 25) * (1 - ss(x, cx[-1] - 8, cx[-1])); cr = np.exp(-((y - yc) / 1.3) ** 2) * in_ * (.55 + .45 * np.clip(fbm((8, s[1]), px, 12, 2, 1.2, seed=seed + 95)[:1], -1, 1)); h -= .16 * np.exp(-((y - yc + 2.2) / 2.2) ** 2) * in_
    rag = np.clip(1 + .35 * fbm(s, px, 1.6, .3, 1.0, seed=seed + 96), .3, 2); chip = np.zeros(s, np.float32); rim = np.zeros(s, np.float32)
    for bx, bw, bh in BRUISES:
        dx, dy = (x - (bx * K - x0)) / (bw * K), (H - y) / (bh * K); q = np.exp(-(np.abs(dx) ** 2.6 + dy ** 2) * rag); chip = np.maximum(chip, ss(q, .35, .62)); rim = np.maximum(rim, np.exp(-(((dx + 1.6) / .8) ** 2 + (dy / 1.3) ** 2)))
    h -= .5 * chip
    c1, c2 = fbm(s, px, 300, 20, 1.7, seed=seed + 1), fbm(s, px, 60, 4, 1.5, seed=seed + 2); low = ss(y, H - 3.2, H - .3) * (.35 + .65 * ss(c2, -1, 1.2)); top = (1 - ss(y, .3, 2.5)) * ss(c2, -.2, 1.8); wave = fbm(s, px, 40, 2, 1.5, (1, 3), seed=seed + 94) * (1 - .5 * right)
    grime = np.clip(.26 * ss(c1 + .4 * c2, .2, 2.2) + .60 * low + .25 * top, 0, 1); runs = ss(fbm(s, px, 60, 2, 1.3, (.12, 1), seed=seed + 4), 1.2, 2.6) * (1 - y / H) * .25; crumbs = specks(s, px, 26, (.08, .25), r); crumb2 = specks(s, px, 90, (.12, .45), r, (0, .972, 1, 1))
    A = full(s, (.845, .86, .86)) * (.92 + .08 * ao ** .8)[..., None] * (1 + .020 * wave)[..., None]; A = mix(A, full(s, (.48, .455, .41)), .42 * grime + .5 * runs); A = A * (1 + .07 * (cell - .5) * amt)[..., None]; A = mix(A, full(s, (.36, .39, .41)), np.clip(.20 * joint + .13 * inside, 0, 1)); A = mix(A, full(s, (.93, .95, .95)), np.clip(.40 * lip + .60 * cr + .5 * rim, 0, 1)); A = mix(A, full(s, (.20, .20, .20)), np.clip(.84 * lines * (1 - .45 * right) + .55 * ring + .34 * web + .55 * pit, 0, 1)); A = mix(A, full(s, (.09, .075, .06)), np.maximum(.8 * np.maximum(.6 * crumbs, crumb2), .82 * chip))
    n = normal_gl(h + .012 * wave + .02 * fbm(s, px, 40, 8, 1.6, seed=seed + 9), px); v = np.stack([n[..., 0] / n[..., 2] + .16 * nxy[..., 0] * amt, n[..., 1] / n[..., 2] + .16 * nxy[..., 1] * amt, np.ones(s, np.float32)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True); save("foam_front", A, None, np.clip(.62 + .1 * grime + .05 * (1 - ao), 0, 1), px, n=v)


def foam_tile(seed=22):
    """Tile 0.2 m for the other faces of the block."""
    px = 200 / 2048; s = (2048, 2048); nxy, ao, dis = _sty(s, px, seed); c = fbm(s, px, 100, 6, 1.5, seed=seed); r = np.random.default_rng(seed); e, cell, _ = beads(s, px, 2.75, r); A = full(s, (.835, .85, .85)) * (.72 + .28 * ao ** .8)[..., None]; A = mix(A, full(s, (.48, .455, .41)), .3 * ss(c, .2, 2.4)); A = mix(A, full(s, (.10, .08, .06)), .8 * specks(s, px, 50, (.1, .5), r)); A = mix(A, full(s, (.42, .44, .45)), .35 * np.exp(-(e / .2) ** 2)); n = normal_gl(.28 * np.sqrt(np.clip(e / 1.1, 0, 1)) + .15 * cell, px)
    v = np.concatenate([1.5 * nxy + n[..., :2] / n[..., 2:], np.ones(s + (1,), np.float32)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True); save("foam_tile", A, None, np.full(s, .65, np.float32), px, n=v)


def panel(seed=31):
    """Tile 0.4 m: cream sheet with an embossed relief: worm-like pebbles, about 7 mm wide and 5 mm high (enlarged photo b, 1.25 mm per pixel there), darker in the joints, so that the relief also shows in flat light."""
    px = 400 / 2048; s = (2048, 2048); a = fbm(s, px, 8.5, 2.0, 1.0, (1.35, 1), seed=seed); b = fbm(s, px, 4.6, 1.1, 1.0, seed=seed + 1); a = warp(a, .9 * fbm(s, px, 16, 4, 1.5, seed=seed + 2), .9 * fbm(s, px, 16, 4, 1.5, seed=seed + 3), px); isl = ss(a, -1.2, 1.2) + .50 * ss(b, -1.4, 1.5); f = fbm(s, px, 1.2, .3, .7, seed=seed + 4); patch = ss(fbm(s, px, 70, 14, 1.6, seed=seed + 7), -1.8, .8)
    h = (.62 * isl + .012 * f) * (.65 + .35 * patch) + .05 * fbm(s, px, 90, 25, 1.8, seed=seed + 5); c = fbm(s, px, 200, 20, 1.6, seed=seed + 6); low = np.clip(blur(isl, 2.2, px) - isl, -1, 1); r = np.random.default_rng(seed)
    A = full(s, (.768, .706, .655)) * (1 - .24 * low * (.6 + .4 * patch) + .012 * c)[..., None]; A = mix(A, full(s, (.25, .2, .14)), .4 * specks(s, px, 10, (.12, .3), r)); save("panel", np.clip(A, 0, .9), h, np.clip(.60 - .06 * ss(a, .2, 1.4) + .02 * f, 0, 1), px)


GREEN = np.array([.520, .570, .525], np.float32)          # pale green-grey wall paint (picked next to the left post in both photos, with the foam as white)


def wall(seed=41):
    """Tile 1 m: roller paint with small drips, stains and dents."""
    px = 1000 / 4096; s = (4096, 4096); r = np.random.default_rng(seed); o = fbm(s, px, 5, .7, 1.1, seed=seed); c = fbm(s, px, 700, 60, 1.8, seed=seed + 1); m = fbm(s, px, 40, 3, 1.4, seed=seed + 2); A = full(s, GREEN) * (1 + .018 * c + .008 * m)[..., None]; h = .016 * o + .16 * fbm(s, px, 300, 40, 2.0, seed=seed + 3)
    st = ss(m + .7 * c, 2.0, 3.4) * .5; dr = ss(fbm(s, px, 40, 1.5, 1.3, (.10, 1), seed=seed + 4), 2.3, 3.4) * ss(c, -.5, 1); sp = specks(s, px, 110, (.2, .9), r); sc = scratches(s, px, 26, (6, 60), r)
    A = mix(A, full(s, (.24, .23, .18)), np.clip(.20 * st + .20 * dr, 0, 1)); A = mix(A, full(s, (.12, .12, .10)), .6 * sp); A = mix(A, A * .78, .5 * sc); dent = ss(fbm(s, px, 16, 2, 1.3, seed=seed + 6), 2.6, 3.4); h = h - .25 * dent - .06 * sc; A = mix(A, A * .8, .35 * dent); save("wall", A, h, np.clip(.52 + .03 * m - .03 * o, 0, 1), px)


WARM = np.array([.586, .560, .458], np.float32)           # the same wall beside the shelf: yellowed next to the lamp (photo b: 233, 225, 196 where the panel shows 226, 218, 195)


def wall_left(L, z0, z1, zb, seed=43):
    """1:1 wall beside the shelf, L mm deep (left = front edge), from height z0 to z1; warm and soiled below zb, pale green with a grey blotch above. Photo b: short vertical streaks and dark specks in the upper rear part, a grainy brown band where the board hides the rest (the wall is seen past the board edge, down to about 30 mm below it)."""
    px = L / 1536; s = (int(round((z1 - z0) / px)), 1536); r = np.random.default_rng(seed); z = z1 - (np.arange(s[0], dtype=np.float32)[:, None] + .5) * px; x = (np.arange(s[1], dtype=np.float32)[None] + .5) * px; o = fbm(s, px, 5, .7, 1.1, seed=seed); c = fbm(s, px, 300, 40, 1.8, seed=seed + 1); m = fbm(s, px, 40, 3, 1.4, seed=seed + 2); W_ = 1 - ss(z, zb, zb + 8)
    A = (full(s, GREEN) * (1 - W_)[..., None] + full(s, WARM) * W_[..., None]) * (1 + .018 * c + .010 * m)[..., None]; h = .014 * o + .06 * fbm(s, px, 160, 30, 2.0, seed=seed + 3); hu = lambda v: (z1 - v) / (z1 - z0)
    up = ss(x / L, .28, .62) * ss(z, .52 * zb, .80 * zb) * W_; smear = ss(fbm(s, px, 26, 1.2, 1.2, (.07, 1), seed=seed + 4), .5, 2.4) * (.35 + .65 * ss(fbm(s, px, 60, 10, 1.3, seed=seed + 5), -.4, 1.4)); A = mix(A, full(s, (.30, .28, .235)), .34 * smear * up)
    st = scratches(s, px, 46, (4, 17), r, (.34, hu(zb - 4), .98, hu(.72 * zb)), (np.pi / 2 - .10, np.pi / 2 + .10), 2) + .5 * scratches(s, px, 26, (3, 10), r, (.40, hu(.80 * zb), .98, hu(.45 * zb)), (np.pi / 2 - .5, np.pi / 2 + .5), 2); A = mix(A, full(s, (.17, .155, .125)), np.clip(.55 * cv2.GaussianBlur(st, (0, 0), 1.2), 0, 1)); h = h - .05 * np.clip(st, 0, 1)
    sp = np.maximum(specks(s, px, 34, (.35, 1.15), r, (.42, hu(.92 * zb), .97, hu(.52 * zb))), .8 * specks(s, px, 60, (.15, .5), r, (.1, hu(zb), 1, 1))); A = mix(A, full(s, (.15, .135, .11)), .78 * sp)
    g = fbm(s, px, 1.5, .3, .8, seed=seed + 6); zv = np.clip(z + 24, 0, None); band = np.exp(-zv / 16) * (.35 + .65 * ss(x / L, .10, .60)) * ss(fbm(s, px, 45, 4, 1.3, (2.5, 1), seed=seed + 7), -1.2, 1.0); A = mix(A, full(s, (.31, .27, .205)), np.clip(band * (.30 + .24 * g), 0, .6))
    blot = np.exp(-((x - 4) / 20) ** 2) * ss(z, zb + 118, zb + 150) * ss(fbm(s, px, 9, 1.0, 1.0, seed=seed + 8) + .6 * m, -.4, 1.2); A = mix(A, full(s, (.24, .27, .27)), .55 * blot); save("wall_left", A, h, np.clip(.52 + .03 * m + .1 * sp, 0, 1), px)


def sky(W, H, clouds, bands, seed=51):
    """1:1 printed sky, W x H mm. clouds = (x mm, z mm above the lower edge, width mm, aspect, strength, variant), bands = heights (mm) of joints between print strips with their gain above / below. Cloud shapes: CC0 HDRI, torn into wisps."""
    px = W / 4096; s = (int(round(H / px)), 4096); z = (s[0] - np.arange(s[0], dtype=np.float32)[:, None] - .5) * px; x = (np.arange(4096, dtype=np.float32)[None] + .5) * px; c = fbm(s, px, 1500, 90, 1.8, (2, 1), seed=seed); st = fbm(s, px, 260, 5, 1.5, (5, 1), seed=seed + 1)
    t = ss(z / H, .0, .8); A = full(s, (.012, .078, .29)) * (1 - t)[..., None] + full(s, (.016, .098, .33)) * t[..., None]; A = A * (1 + .09 * c + .035 * st)[..., None]; hd = cv2.imread(SKY, -1)[500:1010, :, ::-1]; al = np.clip((hd[..., 0] / hd[..., 2] - .34) / .62, 0, 1).astype(np.float32); src = [(700, 125, 1150, 275), (1440, 95, 1840, 300), (2410, 150, 2750, 320), (1890, 255, 2070, 375), (3120, 200, 3680, 385)]; M = np.zeros(s, np.float32)
    for i, (cx, cz, w, asp, op, k) in enumerate(clouds):
        x0, y0, x1, y1 = src[k]; q = al[y0:y1, x0:x1]; q = cv2.copyMakeBorder(q, 20, 20, 20, 20, cv2.BORDER_CONSTANT); wp = max(8, int(w / px)); hp = max(6, int(w * asp / px)); q = cv2.GaussianBlur(cv2.resize(q, (wp, hp), interpolation=cv2.INTER_CUBIC), (0, 0), max(.8, wp * .030)); u = int(cx / px - wp / 2); v = int(s[0] - cz / px - hp / 2); a0, b0, a1, b1 = max(u, 0), max(v, 0), min(u + wp, 4096), min(v + hp, s[0])
        if a1 > a0 and b1 > b0:
            M[b0:b1, a0:a1] = np.maximum(M[b0:b1, a0:a1], op * q[b0 - v:b1 - v, a0 - u:a1 - u])
    M = warp(M, 9 * fbm(s, px, 120, 8, 1.4, (3, 1), seed=seed + 4), 4 * fbm(s, px, 90, 6, 1.4, (3, 1), seed=seed + 5), px); wisps = .13 * ss(blur(st, 3, px) + .5 * c, .9, 2.8); M = np.clip(M * (.72 + .28 * ss(st, -1.2, 1.0)) + wisps, 0, 1); halo = np.clip(blur(M, 14, px) * .9 + blur(M, 45, px) * .7, 0, 1); A = mix(A, full(s, (.075, .27, .60)), .60 * halo); A = mix(A, full(s, (.50, .71, .91)), .88 * M ** 1.1)
    for zb, up, dn in bands:
        A = np.where((z > zb)[..., None], A * np.array(up, np.float32) * (1 + .22 * ss(z, zb + 230, zb))[..., None], A * np.array(dn, np.float32) * (1 + .30 * (1 - z / zb))[..., None])
    g = np.random.default_rng(seed).standard_normal(s + (3,)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), .8); A = np.clip(A * (1 + .035 * g.mean(-1, keepdims=True) * 1.7 + .02 * g), .004, 1); save("sky_print", A, .010 * fbm(s, px, 2.2, .5, .8, seed=seed + 7) + .25 * fbm(s, px, 500, 90, 2, seed=seed + 8), np.clip(.50 + .02 * st, 0, 1), px)


def cloth(seed=61):
    """Tile 0.25 m: tightly woven cover of the partition, colour comes from the material tint."""
    px = 250 / 1024; s = (1024, 1024); X, Y = np.meshgrid(np.arange(1024) * px, np.arange(1024) * px); p = 250 / 160; w = (np.sin(2 * np.pi * X / p) * np.sin(2 * np.pi * Y / p)).astype(np.float32); c = fbm(s, px, 100, 8, 1.6, seed=seed); g = fbm(s, px, 2, .4, .8, seed=seed + 1); save("cloth", full(s, (.8, .8, .8)) * (1 + .06 * w + .05 * c + .05 * g)[..., None], .05 * w + .02 * g, np.full(s, .85, np.float32), px)


def dark(name="black_matt", c=(.022, .0205, .0195), px=200 / 1024, seed=71, o=.012):
    """Tile 0.2 m: matt black plastic, fine grain, a few light scratches and dust."""
    s = (1024, 1024); r = np.random.default_rng(seed); g = fbm(s, px, 1.2, .25, .7, seed=seed); d = specks(s, px, 90, (.08, .22), r); sc = scratches(s, px, 14, (4, 30), r); cl = fbm(s, px, 80, 6, 1.5, seed=seed + 1); A = full(s, c) * (1 + .10 * cl)[..., None]; A = mix(A, full(s, (.25, .24, .22)), .35 * d + .12 * sc); save(name, A, o * g, np.clip(.42 + .05 * cl + .02 * g, 0, 1), px)


if __name__ == "__main__":                               # contact sheet for a look at the textures
    import glob
    fs = sorted(glob.glob(OUT + "/*_albedo.jpg")); rows = []
    for f in fs:
        im = cv2.imread(f); k = 1400 / im.shape[1]; im = cv2.resize(im[:int(min(im.shape[0], 420 / k))], None, fx=k, fy=k, interpolation=cv2.INTER_AREA); cv2.putText(im, os.path.basename(f), (8, 24), 0, .7, (0, 0, 255), 2); rows.append(im)
    os.makedirs("/tmp/sfs/lab/rack", exist_ok=True); cv2.imwrite("/tmp/sfs/lab/rack/tex.jpg", np.vstack(rows))
