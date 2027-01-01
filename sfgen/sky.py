"""Sky helper: split a sun out of a lat-long HDRI so that the sun can be a separate DistantLight (clean shadows, no fireflies).
python -m sfgen.sky <in.hdr> -> <in>_nosun.hdr + <in>_sky.json (sun direction, horizontal irradiance of sky and sun per texture unit)."""
import json, os, sys
import numpy as np


def split_sun(path, radius_deg=6.0, clip=None):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float64); h, w, _ = im.shape
    lum = im @ [.2126, .7152, .0722]; th = (np.arange(h) + .5) / h * np.pi; ph = (np.arange(w) + .5) / w * 2 * np.pi
    i, j = np.unravel_index(lum.argmax(), lum.shape); P, T = np.meshgrid(ph, th)
    c = np.cos(T) * np.cos(th[i]) + np.sin(T) * np.sin(th[i]) * np.cos(P - ph[j]); ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
    ring = (ang > radius_deg) & (ang < radius_deg + 1.5); lim = np.median(lum[ring]) if clip is None else clip
    out = im.copy(); m = (ang < radius_deg) & (lum > lim); out[m] *= (lim / lum[m])[:, None]
    dw = np.sin(T) * (np.pi / h) * (2 * np.pi / w) * np.clip(np.cos(T), 0, None)
    e = lambda a: (a * dw[..., None]).sum((0, 1))
    info = dict(source=os.path.basename(path), sun_elevation_deg=float(90 - np.degrees(th[i])), sun_azimuth_tex_deg=float(np.degrees(ph[j])),
                has_sun=bool(lum.max() > 100), E_sky_per_unit=[float(v) for v in e(out)], E_sun_per_unit=[float(v) for v in e(im - out)])
    b = os.path.splitext(path)[0]; cv2.imwrite(b + "_nosun.hdr", out[..., ::-1].astype(np.float32)); json.dump(info, open(b + "_sky.json", "w"), indent=1)
    return info


if __name__ == "__main__":
    for p in sys.argv[1:]: print(split_sun(p))
