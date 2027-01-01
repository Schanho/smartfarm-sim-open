"""Periodic (seamless) texture helpers for the derived materials. numpy + scipy + cv2 only.

All functions work on N x M float32 images that wrap in both axes. Heights are in millimetres, `px` is mm per pixel.
"""
import numpy as np, cv2, scipy.fft as sf

def fbm(shape, px, lmax, lmin, beta=1.8, stretch=(1.0, 1.0), seed=0):
    """Periodic gaussian noise, unit std. lmax/lmin wavelengths in mm, stretch=(along x, along y): > 1 makes the features longer in that direction."""
    h, w = shape; r = np.random.default_rng(seed)
    ky = sf.fftfreq(h, px).astype(np.float32)[:, None] * stretch[1]
    kx = sf.rfftfreq(w, px).astype(np.float32)[None] * stretch[0]
    k = np.sqrt(kx * kx + ky * ky); k[0, 0] = 1e9
    a = np.where(k < 1.0 / lmax, 0, k ** (-beta)) * np.exp(-(k * lmin) ** 2)
    a[0, 0] = 0
    f = a * np.exp(2j * np.pi * r.random(a.shape, dtype=np.float32)) * np.sqrt(-np.log(r.random(a.shape, dtype=np.float32) + 1e-9))
    o = sf.irfft2(f.astype(np.complex64), s=shape, workers=8).astype(np.float32)
    return (o - o.mean()) / o.std()

def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def warp(im, dx, dy, px):
    """Sample im at (x+dx, y+dy), offsets in mm, wrapping."""
    h, w = im.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p = 64; e = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_WRAP)
    return cv2.remap(e, np.mod(X + dx / px, w) + p, np.mod(Y + dy / px, h) + p, cv2.INTER_LINEAR)

def blur(im, sigma_mm, px):
    s = sigma_mm / px; p = int(min(4 * s + 2, min(im.shape[:2]) - 1))
    if s > 6:                       # cheap for large kernels
        f = int(max(1, s // 3)); h, w = im.shape[:2]
        sm = cv2.resize(im, (w // f, h // f), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.copyMakeBorder(blur(sm, sigma_mm, px * f), 2, 2, 2, 2, cv2.BORDER_WRAP), ((w // f + 4) * f, (h // f + 4) * f),
                          interpolation=cv2.INTER_LINEAR)[2 * f:2 * f + h, 2 * f:2 * f + w]
    e = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_WRAP)
    return cv2.GaussianBlur(e, (0, 0), s)[p:-p, p:-p]

def normal_gl(height_mm, px, strength=1.0):
    """OpenGL tangent normal (green = up in the image) from a height map in mm."""
    dx = (np.roll(height_mm, -1, 1) - np.roll(height_mm, 1, 1)) / (2 * px) * strength
    dy = (np.roll(height_mm, -1, 0) - np.roll(height_mm, 1, 0)) / (2 * px) * strength
    n = np.stack([-dx, dy, np.ones_like(dx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n

def ao_from_height(h, px, radii=(0.6, 1.5, 4.0, 10.0), k=1.0):
    o = np.ones_like(h)
    for r in radii: o *= 1 - 0.55 * np.clip(k * (blur(h, r, px) - h) / r, 0, 1)
    return o

def lin(c):
    c = np.asarray(c, np.float32) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(np.float32)

def srgb8(a, seed=1):
    a = np.clip(a, 0, 1); s = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055) * 255
    s += np.random.default_rng(seed).random(s.shape[:2], dtype=np.float32)[..., None] - .5      # dither
    return np.clip(s + .5, 0, 255).astype(np.uint8)

def mix(a, b, m):
    if m.ndim < a.ndim: m = m[..., None]
    return a * (1 - m) + b * m

def save_set(folder, name, albedo_lin, height_mm, rough, px, nstrength=1.0, ao=None, meta=None, extra=None):
    import os, json
    assert all(np.isfinite(x).all() for x in (albedo_lin, height_mm, rough)), 'non-finite values in ' + name
    os.makedirs(folder, exist_ok=True); w = lambda s, im: cv2.imwrite(f'{folder}/{name}_{s}.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    w('albedo', srgb8(albedo_lin)[..., ::-1])
    n = normal_gl(height_mm, px, nstrength); d8 = np.random.default_rng(7).random(n.shape, dtype=np.float32); w('normal', np.clip(np.floor((n * .5 + .5) * 255 + d8), 0, 255).astype(np.uint8)[..., ::-1])   # 8 bit, dithered
    if 'gutter' in name: w('normal16', np.clip((n * .5 + .5) * 65535 + .5, 0, 65535).astype(np.uint16)[..., ::-1])   # smooth glossy surface: 16 bit for hero shots
    w('roughness', np.clip(rough * 255 + .5, 0, 255).astype(np.uint8))
    lo, hi = float(height_mm.min()), float(height_mm.max()); w('height', ((height_mm - lo) / max(hi - lo, 1e-6) * 65535).astype(np.uint16))
    if ao is not None: w('ao', np.clip(ao * 255 + .5, 0, 255).astype(np.uint8))
    for k, v in (extra or {}).items(): w(k, v)
    m = dict(name=name, size_m=[round(albedo_lin.shape[1] * px / 1000, 4), round(albedo_lin.shape[0] * px / 1000, 4)], mm_per_px=px,
             height_mm_min=lo, height_mm_max=hi, normal='OpenGL, 8 bit dithered (normal16 = 16 bit where present)', albedo='sRGB', roughness='linear', height='linear 16 bit, value*(max-min)+min in mm')
    m.update(meta or {}); json.dump(m, open(f'{folder}/{name}.json', 'w'), indent=1)
