"""Camera response and imperfections (numpy + OpenCV or Pillow only, works in Isaac Sim python and in the venv).

develop(hdr, ev100) : linear radiance in nits -> 8 bit sRGB photo look (exposure, highlight shoulder, slight toe)
imperfections(ldr)  : blur, vignetting, shot + read noise, sharpening halo, JPEG  (strength 0..1)
"""
import numpy as np


def _blur(a, s):
    if s <= 0: return a
    try:
        import cv2; return cv2.GaussianBlur(a, (0, 0), s)
    except ImportError:
        from scipy.ndimage import gaussian_filter; return gaussian_filter(a, (s, s) + (0,) * (a.ndim - 2))


def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-8) ** (1 / 2.4) - .055)


def meter_ev100(hdr, key=0.30, white=0.95):
    """Phone like metering of an image in cd/m2: log average to `key`, but the 97th percentile never above `white`
    (white plastic then ends at sRGB 230-240 as in the reference video, not at 255)."""
    L = hdr[::2, ::2] @ np.array([.2126, .7152, .0722], np.float32); L = L[np.isfinite(L) & (L > 0)]; g = float(np.exp(np.log(L + 1e-3).mean())); p = float(np.percentile(L, 97))
    k = min(key / g, white / p); return float(np.log2(1.0 / (1.2 * k)))


def shoulder(x, a=0.62, w=3.2):
    """Linear up to a, then a smooth roll off that reaches 1 at w (camera highlight compression)."""
    t = np.clip((x - a) / (w - a), 0, 1); s = (w - a) / (1 - a); return np.where(x < a, x, a + (1 - a) * (1 - (1 - t) ** s))


def auto_wb(hdr, amount=0.75):
    """Phone like white balance from the bright, nearly neutral pixels (gutter, floor, cloth)."""
    x = hdr.reshape(-1, 3)[::7].astype(np.float32); L = x @ np.array([.2126, .7152, .0722], np.float32); lo, hi = np.percentile(L, [35, 97]); c = x / (L[:, None] + 1e-6)
    m = (L > lo) & (L < hi) & (np.abs(c[:, 0] - c[:, 2]) < .75) & (np.abs(2 * c[:, 1] - c[:, 0] - c[:, 2]) < .35)
    if m.sum() < 500: return np.ones(3, np.float32)
    g = np.median(x[m] / x[m][:, 1:2], 0); w = (1 / g) ** amount; return (w / (w @ np.array([.2126, .7152, .0722]))).astype(np.float32)


def develop(hdr, ev100, strength=0.0, seed=0, wb="auto", sat=1.0, toe=0.010, bleach=0.45, contrast=0.0, wb_mul=(1, 1, 1), white=3.2):
    """white: exposed value that reaches 255 (lower = highlights burn out earlier).
    contrast: gain (Y / 0.18) ** contrast on the exposed image, as the picture profile of a phone does (0 = off)."""
    if isinstance(wb, str): wb = auto_wb(hdr)
    x = np.nan_to_num(hdr.astype(np.float32), posinf=1e6) * (1.0 / (1.2 * 2.0 ** ev100)) * np.array(wb, np.float32) * np.array(wb_mul, np.float32); L = (x @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    if contrast: x = x * (np.maximum(L, 1e-5) / .18) ** contrast; L = L * (np.maximum(L, 1e-5) / .18) ** contrast
    x = np.maximum(L + (x - L) * sat, 0); x = np.maximum(x - toe * x / (x + 0.03), 0)
    if strength > 0: x = _optics(x, strength, seed)
    m = x.max(-1, keepdims=True) + 1e-6; y = .6 * shoulder(x, w=white) + .4 * x * (shoulder(m, w=white) / m)       # mix of per channel and hue preserving
    t = np.clip((m - .55) / 2.2, 0, 1); y = y + (y.max(-1, keepdims=True) - y) * bleach * np.sqrt(t)          # bright colours lose saturation like on a sensor (else sunlit leaves seen from below turn neon lime)
    y = srgb(np.clip(y, 0, 1))
    if strength > 0: y = _sensor(y, strength, seed)
    return (np.clip(y, 0, 1) * 255 + .5).astype(np.uint8)


def _optics(x, s, seed):
    h, w = x.shape[:2]; r = np.random.default_rng(seed); x = _blur(x, .55 * s * w / 1280); glow = _blur(np.minimum(x, 4), w * .012); x = x * (1 - .03 * s) + glow * .03 * s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); d = ((xx / w - .5 - r.normal() * .01) ** 2 + ((yy - h / 2) / w) ** 2) / .3125
    return x * (1 - .22 * s * d)[..., None]


def _sensor(y, s, seed):
    r = np.random.default_rng(seed + 1); h, w = y.shape[:2]; n = r.standard_normal((h, w, 3)).astype(np.float32); n = .75 * n.mean(-1, keepdims=True) * 1.7 + .45 * n; n = _blur(n, .45) * 1.35
    y = y + n * (.0045 + .011 * np.sqrt(np.clip(1 - y, 0, 1))) * s; return y + (y - _blur(y, 1.0)) * .35 * s


def imperfections(ldr, strength=1.0, seed=0):
    """Same defects for an already tone mapped 8 bit image (training frames)."""
    y = ldr.astype(np.float32) / 255; lin = np.where(y <= .04045, y / 12.92, ((y + .055) / 1.055) ** 2.4); y = srgb(np.clip(_optics(lin, strength, seed), 0, 1)); return (np.clip(_sensor(y, strength, seed), 0, 1) * 255 + .5).astype(np.uint8)


def id_colors(ids):
    u, inv = np.unique(ids, return_inverse=True); r = np.random.default_rng(3); c = (r.random((len(u), 3)) * 200 + 55).astype(np.uint8); c[u == 0] = 0; return c[inv.reshape(ids.shape)]


def write_png(path, img):
    try:
        import cv2; cv2.imwrite(path, img[..., ::-1])
    except ImportError:
        from PIL import Image; Image.fromarray(img).save(path)
