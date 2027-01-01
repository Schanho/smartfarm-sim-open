"""Dark coco + peat + perlite substrate, seamless. usage: python sfgen/tex_substrate.py [--res 4096] [--size 0.5] [--seed 1] [--out DIR]"""
import argparse, os, sys, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texlib import *
ap = argparse.ArgumentParser(); A = ap.add_argument
A('--res', type=int, default=4096); A('--size', type=float, default=.5); A('--seed', type=int, default=1); A('--name', default='substrate_coco_peat')
A('--perlite', type=float, default=1.0); A('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../assets_src/prepared/materials/substrate_coco_peat'))
a = ap.parse_args(); N = a.res; L = a.size * 1000; px = L / N; r = np.random.default_rng(a.seed); t0 = time.time()
area = (a.size / .5) ** 2
H = fbm((N, N), px, 160, 4, 1.9, seed=a.seed) * 1.8 + fbm((N, N), px, 14, 1.2, 1.5, seed=a.seed + 1) * .7       # gentle relief in mm
C = np.empty((N, N, 3), np.float32); C[:] = lin([34, 24, 17]); C *= np.exp(.35 * fbm((N, N), px, 6, .15, 1.0, seed=a.seed + 2))[..., None]
R = np.full((N, N), .92, np.float32); K = np.zeros((N, N), np.uint8)      # K: 0 fines, 1 granule, 2 chip, 3 fibre, 4 perlite
noise = fbm((N, N), px, 3, .12, 1.0, seed=a.seed + 3); grain = fbm((N, N), px, 1.0, .1, .6, seed=a.seed + 4)

def put(cx, cy, mask, dome, col, rough, kind, sink=.35, tint=None):
    """drop one particle: mask 0..1, dome thickness in mm (same patch size), centre in px"""
    h, w = mask.shape; ys = (np.arange(h) + int(cy) - h // 2) % N; xs = (np.arange(w) + int(cx) - w // 2) % N; ix = np.ix_(ys, xs)
    hh = H[ix]; m = mask > .02
    if not m.any(): return
    base = np.percentile(hh[mask > .5], 62) if (mask > .5).any() else hh[m].mean()
    nh = base + dome - sink * dome.max(); up = (nh > hh) & m; al = np.where(up, mask, 0)[..., None]
    c = np.asarray(col, np.float32)[None, None] * (tint if tint is not None else 1)
    C[ix] = C[ix] * (1 - al) + c * al; H[ix] = np.where(up, hh * (1 - mask) + nh * mask, hh); R[ix] = np.where(up, rough, R[ix]); K[ix] = np.where(up & (mask > .5), kind, K[ix])

def blob(d_mm, aspect, ang, rough_edge, power=2.0, facets=0):
    """irregular rounded particle: returns mask, dome(0..1)"""
    s = int(d_mm / px * .5 * max(aspect, 1) * 1.35) + 3; y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32) * px
    c, sn = np.cos(ang), np.sin(ang); u = (x * c + y * sn) / (d_mm / 2 * aspect); v = (-x * sn + y * c) / (d_mm / 2)
    th = np.arctan2(v, u); rad = np.sqrt(u * u + v * v); e = np.ones_like(th)
    for k in range(2, 8): e += rough_edge / k * np.cos(k * th + r.uniform(0, 6.28)) * r.normal(1, .3)
    if facets:
        q = np.full_like(rad, -9)
        for f in range(facets): f0 = 6.283 * f / facets + r.normal(0, .35); q = np.maximum(q, (u * np.cos(f0) + v * np.sin(f0)) / r.uniform(.72, 1.0))
        rad = .55 * q + .45 * rad
    q = rad / e; sharp = d_mm / 2 / px
    return np.clip((1 - q) * sharp + .5, 0, 1), np.clip(1 - np.clip(q, 0, 1) ** power, 0, 1) ** .6

pal = [lin(c) for c in ([30, 21, 15], [43, 30, 21], [55, 38, 26], [70, 48, 32], [88, 60, 39], [38, 30, 25], [104, 72, 46])]; pw = np.array([.25, .25, .19, .13, .07, .08, .03])
def granules(n, lo, hi, sink):
    d = np.exp(r.uniform(np.log(lo), np.log(hi), n)); P = r.uniform(0, N, (n, 2)); k = r.choice(len(pal), n, p=pw)
    for i in range(n):
        m, z = blob(d[i], r.uniform(1, 1.9), r.uniform(0, 6.28), .28); s = m.shape[0]; oy, ox = r.integers(0, N - s, 2)
        tex = np.exp(.38 * noise[oy:oy + s, ox:ox + s] + .16 * grain[oy:oy + s, ox:ox + s])
        put(*P[i], m, z * d[i] * r.uniform(.35, .6) * (1 + .12 * noise[oy:oy + s, ox:ox + s]), pal[k[i]] * r.uniform(.75, 1.25), r.uniform(.82, .97), 1, sink, tex[..., None])
def chips(n):
    cp = [lin(c) for c in ([118, 84, 54], [95, 66, 42], [137, 100, 66], [74, 50, 33], [58, 40, 28])]
    for i in range(n):
        d = r.uniform(1.8, 4.2); asp = r.uniform(1.3, 3.0); an = r.uniform(0, 6.28); m, z = blob(d, asp, an, .16, 6, facets=int(r.integers(4, 7))); s = m.shape[0] // 2
        y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32) * px; v = -x * np.sin(an) + y * np.cos(an); oy, ox = r.integers(0, N - 2 * s - 1, 2)
        st = np.sin(v / r.uniform(.09, .16) + 2.2 * noise[oy:oy + 2 * s + 1, ox:ox + 2 * s + 1]); tilt = (x * r.normal(0, .16) + y * r.normal(0, .16))
        put(*r.uniform(0, N, 2), m, np.maximum(z * r.uniform(.6, 1.3) + .05 * st + tilt, .02), cp[r.integers(5)] * r.uniform(.6, 1.05), r.uniform(.75, .9), 2, .2,
            np.exp(.16 * st + .3 * noise[oy:oy + 2 * s + 1, ox:ox + 2 * s + 1])[..., None])
def fibres(n, wlo, whi, llo, lhi, sink=.1):
    fp = [lin(c) for c in ([150, 110, 70], [126, 88, 54], [101, 68, 42], [172, 133, 90], [80, 54, 36])]
    for i in range(n):
        ln = np.exp(r.uniform(np.log(llo), np.log(lhi))); wd = r.uniform(wlo, whi); q = max(8, int(ln / .8)); st = ln / q
        th = r.uniform(0, 6.28) + np.cumsum(np.clip(np.cumsum(r.normal(0, .02, q)), -.09, .09) + r.normal(0, .13, q) + (r.random(q) < .07) * r.normal(0, .7, q)); p = np.stack([np.cumsum(np.cos(th)), np.cumsum(np.sin(th))], 1) * st / px
        p -= p.min(0); s = np.ceil(p.max(0)).astype(int) + 12; p += 6
        im = np.zeros((s[1], s[0]), np.uint8); q8 = np.round(p * 16).astype(np.int32)[:, None]; w0 = max(1, int(round(wd / px)))
        cv2.polylines(im, [q8], False, 255, w0, cv2.LINE_AA, 4); m = im.astype(np.float32) / 255
        core = cv2.GaussianBlur(m, (0, 0), max(.5, w0 * .35)); core /= core.max() + 1e-6
        lift = fbmpatch(s[1], s[0]) * .5; put(*r.uniform(0, N, 2), m, (core * wd + np.abs(lift)) * (m > 0), fp[r.choice(5, p=[.22, .26, .24, .1, .18])] * r.uniform(.65, 1.15), r.uniform(.65, .85), 3, sink, (.55 + .5 * core)[..., None])
def fbmpatch(h, w):
    oy, ox = r.integers(0, N, 2); return np.take(np.take(LOW, np.arange(h) + oy, 0, mode='wrap'), np.arange(w) + ox, 1, mode='wrap')
def perlite(n, lo=1.2, hi=4.6):
    for i in range(n):
        d = lo * (hi / lo) ** (r.random() ** 1.15); m, z = blob(d, r.uniform(1, 1.45), r.uniform(0, 6.28), .2, 3.0, facets=int(r.integers(5, 9))); s = m.shape[0]; oy, ox = r.integers(0, N - s, 2)
        nn = noise[oy:oy + s, ox:ox + s]; pit = ss(-grain[oy:oy + s, ox:ox + s] - .9, 0, .5) * .5; dirt = ss(nn + r.normal(-.6, .7), 0, 1.6)[..., None] * r.uniform(.3, .95)
        c = lin([222, 218, 207]) * r.uniform(.78, 1.0); tint = (1 - .35 * pit[..., None]) * (1 - dirt) + dirt * (lin([112, 84, 58]) / c)
        put(*r.uniform(0, N, 2), m, z * d * r.uniform(.45, .65) - pit * .12 + .06 * nn * z, c, .9, 4, r.uniform(.15, .55), tint)
LOW = fbm((N, N), px, 30, 5, 1.6, seed=a.seed + 5)
n = lambda k: int(k * area)
granules(n(60000), .45, 1.3, .35); granules(n(16000), 1.0, 2.6, .4); fibres(n(3200), .06, .15, 3, 14); chips(n(520)); granules(n(9000), 1.2, 3.6, .4); perlite(n(620 * a.perlite), .9, 4.2)
fibres(n(700), .1, .24, 6, 28); granules(n(42000), .35, 1.2, .3); chips(n(260)); fibres(n(2400), .05, .13, 3, 12); perlite(n(260 * a.perlite), .7, 3.4); granules(n(9000), .9, 2.2, .35)
fibres(n(240), .1, .26, 8, 40, 0); granules(n(9000), .3, .8, .2)
print('particles', round(time.time() - t0, 1), 's; coverage', {k: round(float((K == i).mean()), 3) for i, k in enumerate(['fines', 'granule', 'chip', 'fibre', 'perlite'])})
ao = ao_from_height(H, px, (.4, 1.0, 2.5, 6.0), 1.1)
wet = ss(fbm((N, N), px, 200, 15, 2.0, seed=a.seed + 7), -.4, 1.2)                                           # damp areas: darker, smoother
org = K != 4; C *= np.where(org, 1 - .28 * wet, 1 - .1 * wet)[..., None]; C *= (.45 + .55 * ao)[..., None]      # only part of the cavity shade in albedo
R = np.clip(R - .07 * wet * org + .03 * noise, .74, 1)
save_set(a.out, a.name, C, H, R, px, 1.0, ao, dict(seed=a.seed, coverage_perlite=float((K == 4).mean()), author='generated, sfgen/tex_substrate.py', licence='CC0'))
m = (C.mean((0, 1))); print('mean albedo linear', m, 'height range mm', H.min(), H.max(), round(time.time() - t0, 1), 's')
