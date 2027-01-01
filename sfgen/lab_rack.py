"""Rack, foam, back panel, room, neighbour rack, props and light of the lab mock-up (everything except the plants) -> out/lab/rack.usdc, cams.json, colliders.json.

  .venv/bin/python -m sfgen.lab_rack [--tex]          --tex also makes the textures again (about 1 min)
  bash scripts/gpu_run.sh -m 7000 -w 3000 bash run.sh render --usd out/lab/rack.usdc --keep-lights --cams out/lab/cams.json --cam photo_b --mode pt --spp 64 --out DIR
  out/lab/rack_a.usda is the same file with the variant "a" selected (older arrangement: black box, lamp on the left post, sky wall 5 cm further right).

Frame and sizes: sfgen/lab_spec.py (x = 0 left outer edge of the rack, y = 0 its front, z = 0 top of the shelf board; everything follows RACK_W). What the photos say about the parts:
  posts   every flange is a flat pocket: plain outside, 5 mm deep, key holes only in the inner sheet (their ground is always grey, never see-through), a recessed groove runs in the inner corner; upper and lower half meet in a dirty joint 21 mm below the board
  beams   vertical lip 12 mm, set-back wall, slope, vertical foot 11 mm; the lip hides the edge of the board, which lies inside
  wall    the vertical light / dark border left of the rack is a corner of the wall at (-60, 100) mm, not a shadow: it runs on above the foam and in the lower bay of photo a; so the lamp sits behind y = 100 mm
  light   fitted, not measured: two ceiling panels and four spots (layout b only), the hidden LED strip and the lamp of the next rack. Every lamp was rendered alone and their strengths and colours were solved so that about 400 patches of both photos come out right.
          With all lamps on RTX renders 10 to 15 % darker than the sum of the single lamps; the numbers below contain that. The nits depend on the layout (variant), the colours do not
ASSUMED (not in the photos): depth of the foam, height above the floor, shelf 3, ceiling and far side of the room, number, type and place of the room lamps, housing of the LED strip.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import shapely
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from . import hardkit as H, lab_rack_tex as T, lab_spec as S, usd_materials as UM, usd_plant as UP
from .lab_spec import G, RACK_W as W
from .meshkit import Mesh, bezier, curve_noise, grid_faces, merge, rot, tube, unit, value_noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "out/lab"); TEX = T.OUT
K = W / .780; F, D, P = G["flange"], G["depth"], G["hole_pitch"]; BL, BT, FT = G["beam_low"], G["beam_top"], G["foam_top"]; FLOOR = -G["shelf_h"]
mm = lambda *a: tuple(x * K * 1e-3 for x in a) if len(a) > 1 else a[0] * K * 1e-3
POCK, SHEET, GROOVE = mm(5.0), mm(1.2), mm(8.6)          # depth of the flange pocket, sheet, start of the inner strip measured from the corner
WALL_X, WALL_Y, BACK_Y, PANEL_Y, PRINT_Y = mm(-60), mm(100), mm(343), mm(290), mm(337)
SHELF2, SHELF3 = mm(-371), mm(-742); NB_X, NB_Z = W + mm(12), mm(-12)          # neighbour rack: gap and height of its shelf
FOAM = dict(x0=F + mm(1.0), x1=W - F - mm(1.0), y0=mm(1.5), y1=mm(200), z0=BT + mm(.8), z1=FT + mm(1.2))
LAMP = dict(x0=mm(29), x1=mm(690), y=mm(139), z=BT - mm(12.5), w=mm(8), half=mm(6.87), front=(mm(8), mm(6.67)), back=(mm(7), mm(15.5)), cap=mm(19.8))          # LED strip between two lips (depth at the left, right end) with a closed left end: fitted to 190 points of the light edge on wall and panel in photo b. The end cap gives the soft horizontal upper edge of the light on the wall, the deeper back lip at the right keeps the top right of the panel dim


# ---- meshes in a local frame (a, b, c) and their placement
def prism(path, c0, c1, split=35.0):
    """Skin of an open or closed line in (a, b), swept along c. Normals point to the right of the walking direction (outside of an anticlockwise outline). uv = (length along the line, c) in metres."""
    Q = np.asarray(path, float); d = unit(np.diff(Q, axis=0)); cols, F_, s = [(0, 0.0)], [], 0.0
    for i in range(len(Q) - 1):
        if i and np.degrees(np.arccos(np.clip(d[i] @ d[i - 1], -1, 1))) > split:
            cols.append((i, s))
        s += np.linalg.norm(Q[i + 1] - Q[i]); cols.append((i + 1, s)); F_.append((len(cols) - 2, len(cols) - 1))
    q = np.array([Q[i] for i, _ in cols]); u = np.array([v for _, v in cols]); n = len(cols); V = np.concatenate([np.c_[q, np.full(n, c)] for c in (c0, c1)]); uv = np.concatenate([np.c_[u, np.full(n, c)] for c in (c0, c1)]); return Mesh(V, [[a, b, b + n, a + n] for a, b in F_], uv)


def place(m, O=(0, 0, 0), A=(1, 0, 0), B=(0, 1, 0), C=(0, 0, 1), mat=None):
    M = np.array([A, B, C], float); q = m.copy(); q.v = np.asarray(O, float) + q.v @ M; q.mat = mat or q.mat; return q.flip() if np.linalg.det(M) < 0 else q


def arc(c, r, a0, a1, n=4):
    a = np.radians(np.linspace(a0, a1, n)); return [(c[0] + r * np.cos(x), c[1] + r * np.sin(x)) for x in a]


def flat(poly, depth=0.0, uv_scale=1.0):
    """Shapely polygon (with holes) in (a, b) at c = 0, facing +c; depth > 0 adds the walls of the outline and of the holes down to -depth."""
    out = []
    for g in (poly.geoms if hasattr(poly, "geoms") else [poly]):
        g = shapely.geometry.polygon.orient(g); t = [np.array(p.exterior.coords)[:3] for p in shapely.constrained_delaunay_triangles(g).geoms]; t = [q if np.linalg.det(q[1:] - q[0]) > 0 else q[::-1] for q in t]; v = np.concatenate(t); out.append(Mesh(np.c_[v, np.zeros(len(v))], np.arange(len(v)).reshape(-1, 3), v * uv_scale))
        if depth:
            for r in [g.exterior, *g.interiors]:
                out.append(Mesh(*(lambda m: (m.v, m.f, m.uv))(prism(np.array(r.coords), -depth, 0))))
    return merge(out)


def rbox(lo, hi, r=.001, mat="x"):
    """Box with all edges chamfered by r (smooth enough to catch a highlight)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); s = hi - lo; r = min(r, .45 * s.min()); q = [(r, 0), (s[0] - r, 0), (s[0], r), (s[0], s[1] - r), (s[0] - r, s[1]), (r, s[1]), (0, s[1] - r), (0, r), (r, 0)]; out = [prism(q, r, s[2] - r, 30)]
    i = [(r, r), (s[0] - r, r), (s[0] - r, s[1] - r), (r, s[1] - r)]; side = {0: (0, 1), 2: (2, 3), 4: (4, 5), 6: (6, 7)}
    for z, zc in ((s[2] - r, s[2]), (r, 0.0)):
        up = zc > z; cap = [np.r_[p, zc] for p in i]; f = [cap if up else cap[::-1]]; e = [np.r_[p, z] for p in q[:-1]]
        for k, (a, b) in zip((0, 1, 2, 3), ((0, 1), (2, 3), (4, 5), (6, 7))):
            c0, c1 = cap[k], cap[(k + 1) % 4]; w = [e[a], e[b], c1, c0]; f.append(w if up else w[::-1]); n = e[(b + 1) % 8]; w = [e[b], n, c1]; f.append(w if up else w[::-1])
        for w in f:
            w = np.array(w); t = [[0, 1, 2]] + ([[0, 2, 3]] if len(w) == 4 else []); out.append(Mesh(w, t, w[:, :2]))
    m = merge(out, mat); m.v = m.v + lo; return m


# ---- rack
def keyhole():
    R, w, low = mm(5.2), mm(3.0), mm(-8.0); a = np.degrees(np.arcsin(w / R)); return shapely.Polygon(arc((0, 0), R, -90 + a, 270 - a, 20) + arc((0, low), w, 180, 360, 9))


def post(x, y, sx, sy, z0, z1, phase, mat="paint", slots=False, pale=False):
    """Corner post, outer corner at (x, y), flanges go to +sx and +sy. phase = height of one hole centre, pale = shallow, light ground of the holes in the side flange (right back post in photo b)."""
    r, r2 = mm(1.1), mm(1.9); t, c = POCK, GROOVE; e = mm(.7)
    outer = arc((t - r, F - r), r, 0, 90) + arc((r, F - r), r, 90, 180) + arc((r2, r2), r2, 180, 270, 6) + arc((F - r, r), r, 270, 360) + arc((F - r, t - r), r, 0, 90)
    groove = arc((c + e, t - e), e, 90, 180) + [(c, SHEET), (SHEET, SHEET), (SHEET, c)] + arc((t - e, c + e), e, 270, 360); zs = np.linspace(z0, z1, max(2, int((z1 - z0) / .04) + 1)); ms = [prism(o, a, b) for o in (outer, groove) for a, b in zip(zs[:-1], zs[1:])]          # short pieces, because lean() bends the post
    a0, a1 = c + e, F - r; hole = shapely.affinity.translate(keyhole(), mm(19.6), 0); lo, hi = mm(-14.5), mm(-14.5) + P; k0, k1 = int(np.ceil((z0 - phase - lo) / P)), int(np.floor((z1 - phase - hi) / P)); cell = flat(shapely.Polygon([(a0, lo), (a1, lo), (a1, hi), (a0, hi)], [hole.exterior.coords[::-1]])); wall = prism(np.array(hole.exterior.coords)[::-1], -SHEET, 0); q = []
    for k in range(k0, k1 + 1):
        for m in (cell, wall):
            m = m.copy(); m.v[:, 1] += phase + k * P; m.uv = m.uv + [0, k * P]; q.append(m)
    for u0, u1 in ((z0, phase + k0 * P + lo), (phase + k1 * P + hi, z1)):
        if u1 - u0 > 1e-6: q.append(flat(shapely.box(a0, u0, a1, u1)))
    s = merge(q); back = merge([flat(shapely.box(c, a, F - SHEET, b)) for a, b in zip(zs[:-1], zs[1:])]); back.v[:, 2] -= t - SHEET; cap0 = rbox((mm(1), mm(1), z0), (mm(2), mm(2), z0 + mm(1)), mm(.05)); dots = merge([rbox((F - mm(.3), mm(2.2), phase + k * P - mm(1.7)), (F + mm(.10), mm(3.4), phase + k * P + mm(1.7)), mm(.05)) for k in range(k0, k1 + 1) if phase + k * P < BT - mm(46)] or [cap0])          # small slots in the edge of the front flange (photo b, left post)
    one, two = (lambda s: place(s, (0, t, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0))), (lambda s: place(s, (t, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))); both = lambda s: [one(s), two(s)]; ms += both(s); shallow = back.copy(); shallow.v[:, 2] += (t - SHEET) - mm(1.0) - SHEET if pale else 0          # both flanges carry the strip
    cap = shapely.Polygon([(0, 0), (F, 0), (F, t), (t, t), (t, F), (0, F)]); ms.append(place(flat(cap), (0, 0, z1))); return [place(merge(q), (x, y, 0), (sx, 0, 0), (0, sy, 0), mat=n) for q, n in ((ms, mat), ([one(back)], "post_in"), ([two(shallow)], "post_pale" if pale else "post_in"), ([dots], "grime"))[:4 if slots else 3]]


HB = BT - BL                                                                             # height of a beam
BEAM_X = F - mm(20)                                                                     # the front beams run 20 mm behind the posts: a camera at the other end of the rack looks 14 mm deep behind their edge


def beam_path():
    h = lambda v: mm(v) if v > -40 else -HB + mm(v + 43.7); a = mm
    return [(a(16), h(-10)), (a(16), h(-2.2)), (a(4.7), h(-2.2)), (a(4.7), h(-.3)), (a(4.4), h(0)), (a(3.8), h(0)), (a(3.5), h(-.4)), (a(3.5), h(-9.4)), (a(3.75), h(-10.7)), (a(4.5), h(-11.8)), (a(5.6), h(-12.6)), (a(7.0), h(-12.9)), (a(14.2), h(-13.1)), (a(15.0), h(-13.9)), (a(15.0), h(-22.9)), (a(9.0), h(-23.3)), (a(8.7), h(-23.55)), (a(3.4), h(-32.4)), (a(2.7), h(-33.6)), (a(2.5), h(-34.8)), (a(2.5), h(-42.9)), (a(3.2), h(-43.7)), (a(24.0), h(-43.7)), (a(24.0), h(-36))]


def beam(p0, along, inward, L, z, mat="paint"):
    """Beam of length L from p0 (x, y) with its top edge at z. mat 'beam_*' gets a 1:1 texture."""
    q = np.array(beam_path()); C = np.r_[along, 0.0]; A = np.r_[inward, 0.0]; m = prism(q, 0, L)
    if mat != "paint":
        per = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); m.uv = np.c_[m.uv[:, 1] / L, 1 - m.uv[:, 0] / per]
    return place(m, (p0[0], p0[1], z), A, (0, 0, 1), C, mat)


def beam_numbers():
    q = np.array(beam_path()); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] * 1e3; return s[-1], s[np.argmin(np.linalg.norm(q - [mm(2.7), -HB + mm(10.1)], axis=1))]


def shelf(add, x0, z, front="paint", top="board", sides=True, g=mm(5.9), gl=mm(5.9)):
    """Beams and board of one level; the board lies inside the lips, its top is at z; gl = its distance from the left side (4 mm gap at the neighbour, photo b)."""
    e = F + mm(.5); Lx, Ly = W - 2 * e, D - 2 * e; zb = z - mm(.7); add(beam((x0 + BEAM_X, 0), (1, 0), (0, 1), W - 2 * BEAM_X, zb, front)); xl = x0 + F - lean_by(x0, z - HB / 2); add([beam((q, -mm(.10)), (1, 0), (0, 1), mm(w), zb + mm(.03), "grime_joint") for q, w in ((xl - mm(.2), 1.0), (x0 + W - F + (LEAN_R if x0 == 0 else 0) - mm(.5), .8))])          # black dirt in the joint between beam and post
    if sides: add([beam((x0, e), (0, 1), (1, 0), Ly, zb), beam((x0 + W, e), (0, 1), (-1, 0), Ly, zb), beam((x0 + e, D), (1, 0), (0, -1), Lx, zb)])
    t = mm(9); lo, hi = np.array([x0 + gl, g, z - t]), np.array([x0 + W - g, D - g, z]); r = mm(.5); m = rbox(lo, hi, r, top); m.uv = (m.v[:, :2] - lo[:2]) / (hi - lo)[:2]
    if x0 == 0: m.v[:, 0] -= mm(5.0) * np.clip(1 - m.v[:, 0] / mm(400), 0, 1) * np.clip(1 - m.v[:, 1] / D, 0, 1)          # follows the leaning post
    add(m)


LEAN_R, LEAN_NB = mm(2.6), mm(-3.6)                                                      # right front post and the neighbour's left front post against a square rack: the gap between them is only 6 mm wide in photo b


def lean_by(x, z):
    """How far the left front post stands left of its place: 5.5 mm below z = 0.3 m, nothing under the foam (both photos show it, 5 to 6 px)."""
    return mm(5.5) * np.clip((mm(470) - z) / mm(170), 0, 1) if x == 0 else 0.0 * z


def lean(ms):
    for m in ms: m.v = m.v.copy(); m.v[:, 0] -= lean_by(0, m.v[:, 2])
    return ms


def shift(ms, d):
    for m in ms: m.v = m.v.copy(); m.v[:, 0] += d
    return ms


def lean_back(ms, a=mm(5), b=mm(6.5)):
    """The right back post (and the neighbour's left one, less) stands a (z = 0) to b (z = 0.35 m) further right than a square rack would have it: 5 to 8 px in photo b."""
    for m in ms: m.v = m.v.copy(); m.v[:, 0] += a + (b - a) * np.clip(m.v[:, 2] / mm(350), 0, 1.3)
    return ms


def rack(add, x0, dz, top, phase, fronts, tops, ztop, gl=mm(5.9)):
    zj = mm(-21.4) + dz
    for x, y, sx, sy in ((x0, 0, 1, 1), (x0 + W, 0, -1, 1), (x0, D, 1, -1), (x0 + W, D, -1, -1)):
        fix = lean if x == 0 and y == 0 else lean_back if x == W and y == D else (lambda q: lean_back(q, mm(3.5), mm(4))) if x == NB_X and y == D else (lambda q: shift(q, LEAN_R)) if x == W else (lambda q: shift(q, LEAN_NB)) if x == NB_X else list; kw = dict(slots=fix is lean, pale=fix is lean_back); add(fix(post(x, y, sx, sy, FLOOR, zj - mm(.35), phase, **kw))); add(fix(post(x, y, sx, sy, zj + mm(.35), ztop, phase, **kw)))
        add(fix([place(prism([(mm(.6), F - mm(.8)), (mm(.6), mm(.6)), (F - mm(.8), mm(.6))], zj - mm(.5), zj + mm(.5)), (x, y, 0), (sx, 0, 0), (0, sy, 0), mat="grime")]))
        add(rbox((x + min(0, sx * mm(34)) - (mm(2) if sx > 0 else 0), y + min(0, sy * mm(34)) - (mm(2) if sy > 0 else 0), FLOOR), (x + max(0, sx * mm(34)) + (mm(2) if sx < 0 else 0), y + max(0, sy * mm(34)) + (mm(2) if sy < 0 else 0), FLOOR + mm(18)), .002, "black"))
    for i, z in enumerate((dz, SHELF2 + dz, SHELF3 + dz)): shelf(add, x0, z, fronts[i], tops[i], gl=gl)
    if top is not None: shelf(add, x0, top, fronts[3], "board_plain", sides=False)          # no beam at the back and the sides: photo a looks under the top level and shows none


def grime_line(rng):
    """Dirty joint on the front face of the left post (photo b: a black, ragged, slightly falling line with blots)."""
    n = 90; t = np.linspace(0, 1, n); x = mm(1.0) + t * (F - mm(1.2)); z = mm(-21.4) + mm(.9) * (.5 - t) + mm(.28) * curve_noise(n, 9, rng); w = mm(.88) * (1 + .5 * np.clip(curve_noise(n, 14, rng), -1, 1.6)) * np.clip(6 * t, .15, 1); w[(t > .33) & (t < .37)] *= 3.2; w[(t > .50) & (t < .53)] *= 3.0; V = np.concatenate([np.c_[x, np.full(n, -mm(.06)), z + s * w] for s in (-1, 1)])
    return Mesh(V, [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)], None, "grime")


# ---- foam
def foam(rng):
    """Moulded block: flat front with small chips (the finest ones are painted by lab_rack_tex.foam_front), a top the stalks stick in, and the plain other faces."""
    f = FOAM; L, Hh = f["x1"] - f["x0"], f["z1"] - f["z0"]; nx = int(L / .0010); X1 = np.linspace(0, L, nx + 1); e, e1 = mm(.6), mm(.35); Z1 = np.unique(np.r_[np.linspace(0, e, 5), np.linspace(e, mm(5), 9), np.linspace(mm(5), Hh - mm(4), 30), np.linspace(Hh - mm(4), Hh - e1, 7), np.linspace(Hh - e1, Hh, 5)].round(7)); nz = len(Z1) - 1; X, Z = np.meshgrid(X1, Z1, indexing="ij"); s = X.shape; zl = Z / Hh; big = value_noise((nx + 1, 60), 9, rng, 2); y = mm(.12) * big[:, np.clip((zl[0] * 59).round().astype(int), 0, 59)]
    y += e1 * (1 - np.sqrt(np.clip(1 - np.clip((Z - Hh + e1) / e1, 0, 1) ** 2, 0, 1))) + .8 * e * (1 - np.sqrt(np.clip(1 - np.clip((e - Z) / e, 0, 1) ** 2, 0, 1)))
    top = mm(.05) * curve_noise(nx + 1, 150, rng, 3) + mm(.05) * curve_noise(nx + 1, 24, rng) + mm(.12) * curve_noise(nx + 1, 3, rng); low = mm(.10) * np.clip(curve_noise(nx + 1, 110, rng, 3) + .6 * curve_noise(nx + 1, 14, rng), -.3, 3); dz = np.zeros(s) + (top - np.abs(top).max() * .2)[:, None] * np.clip((zl - .85) / .15, 0, 1) ** 2 + low[:, None] * np.clip((.1 - zl) / .1, 0, 1) ** 2
    for x, w, h in T.BRUISES:                                                          # chips of the lower edge
        q = np.exp(-(((X - mm(x) + f["x0"]) / mm(w)) ** 2) ** 1.5) * np.exp(-(Z / mm(h)) ** 2); y += mm(1.6) * q; dz += .5 * mm(h) * q * (Z < mm(h))
    V = np.stack([f["x0"] + X, f["y0"] + y, f["z0"] + np.clip(Z + dz, 0, Hh * 1.03)], -1); front = Mesh(V.reshape(-1, 3), grid_faces(nx + 1, nz + 1), np.stack([X / L, zl], -1).reshape(-1, 2), "foam_front"); front = front if front.normals()[:, 1].mean() < 0 else front.flip()
    E = V[:, -1]; m = 40; t = np.linspace(0, 1, m) ** 1.6; tn = value_noise((nx + 1, m), 40, rng, 3) * mm(.4) * np.minimum(1, 8 * t); Vt = np.stack([np.repeat(E[:, :1], m, 1), E[:, 1:2] + t * (f["y1"] - E[:, 1:2]), E[:, 2:3] * (1 - np.minimum(1, 6 * t)) + f["z1"] * np.minimum(1, 6 * t) + tn], -1); topm = Mesh(Vt.reshape(-1, 3), grid_faces(nx + 1, m), Vt[..., :2].reshape(-1, 2) / .2, "foam"); topm = topm if topm.normals()[:, 2].mean() > 0 else topm.flip()
    b = rbox((f["x0"], f["y0"] + mm(2), f["z0"]), (f["x1"], f["y1"], f["z1"] - mm(1)), .001, "foam"); b.uv = np.where(np.abs(b.normals()[:, :1]) > .5, b.v[:, [1, 2]], b.v[:, [0, 2]]) / .2; return [front, topm, b]


# ---- wires and props
def twin(P_, r, mats=("wire_red", "wire_black"), turns=3.0, sides=7, up=None):
    from .meshkit import curve_frames
    P_ = np.asarray(P_, float); _, N, B = curve_frames(P_, up); s = np.linspace(0, 1, len(P_)) * 2 * np.pi * turns; o = (np.cos(s)[:, None] * B + np.sin(s)[:, None] * N) * r * 1.02; return [tube(P_ + o, r, sides, mats[0], uv_scale=(.01, 1)), tube(P_ - o, r, sides, mats[1], uv_scale=(.01, 1))]


def spline(pts, n=80):
    from scipy.interpolate import CubicSpline
    p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .6)]; return CubicSpline(s / s[-1], p)(np.linspace(0, 1, n))


px_a = lambda pts, axis, v: np.array([S.on_plane("a", p, axis, v) for p in pts])
cb = lambda *p: [(x / 4 + 200, y / 4 + 520) for x, y in p]                                 # pixels of a 4 x enlargement of photo a around the box


def facets(c, X, Y, n, r, k=22):
    """Engraved face of the metal button: a fan of small tilted facets that sparkles."""
    q = np.random.default_rng(9); t = np.linspace(0, 2 * np.pi, k + 1); V = []
    for a, b in zip(t[:-1], t[1:]):
        h = q.uniform(-.35, .35, 3) * r; V += [c + n * (r * .35 + .3 * h[0]), c + r * (np.cos(a) * X + np.sin(a) * Y) + n * max(h[1], 0), c + r * (np.cos(b) * X + np.sin(b) * Y) + n * max(h[2], 0)]
    m = Mesh(np.array(V), [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(k)], None, "chrome"); return m if (m.normals() @ n).mean() > 0 else m.flip()


def control_box(add, rng):
    """Open black box of photo a: pose from a fit of its 7 visible corners (rest 3 to 8 px)."""
    x, y, a, w, d, h = .3325 * K, -.0011 * K, -.0751, mm(204.5), mm(140.2), mm(110.2); t = mm(5.5); A = np.array([np.cos(a), np.sin(a), 0]); B = np.array([-np.sin(a), np.cos(a), 0]); O = np.array([x, y, mm(.2)]); Z = np.array([0, 0, 1.0]); at = lambda u, v, c: O + u * A + v * B + c * Z
    slot = shapely.box(mm(8), mm(9), mm(86), mm(29)); win = shapely.box(mm(13), mm(52), mm(37), mm(80)); fr = shapely.box(0, 0, w, h) - slot - win; add(place(flat(fr, t), O, A, Z, -B, "box")); add(place(flat(fr), O + t * B, A, Z, B, "box"))
    holes = shapely.unary_union([shapely.Point(w * u, h - mm(6)).buffer(mm(1.7)) for u in (.13, .26, .69, .82)]); bk = shapely.box(0, 0, w, h) - holes; add(place(flat(bk, t), O + d * B, A, Z, B, "box")); add(place(flat(bk), O + (d - t) * B, A, Z, -B, "box"))
    for u0, bm in ((0, "box"), (w - t, "box_side")): add([place(m, O, A, B, Z, bm) for m in [rbox((u0, t * .98, 0), (u0 + t, d - t * .98, h), mm(.35))]])
    add(place(rbox((t * .9, t * .9, 0), (w - t * .9, d - t * .9, mm(4)), mm(.3)), O, A, B, Z, "box"))
    c = at(mm(170), 0, mm(74)); n = -B                                                       # metal push button, 19 mm, with ring
    add([H.pipe(c, c + n * mm(2.2), mm(11), 40, "chrome"), H.pipe(c + n * mm(2.0), c + n * mm(3.0), mm(8.2), 36, "black"), facets(c + n * mm(3.2), A, Z, n, mm(8.0)), H.pipe(c - n * mm(26), c, mm(9.2), 24, "steel")])
    add(place(rbox((mm(15), mm(-9), mm(60)), (mm(35), mm(14), mm(63)), mm(.4)), O, A, B, Z, "steel")); add(place(rbox((mm(5), mm(-11), mm(58)), (mm(34), mm(-8.6), mm(67)), mm(.4)), O, rot((0, 0, 1), -.0) @ A, B, Z, "alu")); add(place(rbox((mm(48), mm(3), mm(11)), (mm(84), mm(30), mm(24)), mm(.6)), O, A, B, Z, "wire_grey"))
    fy = lambda c: y - mm(14) + 0 * c                                                         # cables hang in front of the shelf edge
    def hang(p, yv, r, mat="wire_black", start=None, n=70):
        q = px_a(cb(*p), 1, yv); q = np.vstack([start, q]) if start is not None else q; q = np.vstack([q, q[-1] + [mm(4), mm(2), -mm(120)], q[-1] + [mm(12), mm(10), -mm(300)]]); add(tube(spline(q, n + 40), r, 10, mat, uv_scale=(.01, 1))); return q
    v0 = -mm(16)
    for p, s in ((((172, 500), (150, 560), (147, 640), (147, 760), (150, 864)), (mm(26), mm(20), mm(20))), (((195, 500), (165, 560), (152, 640), (149, 760), (151, 864)), (mm(33), mm(20), mm(21))), (((250, 520), (205, 600), (192, 690), (210, 790), (240, 864)), (mm(52), mm(20), mm(20))), (((285, 530), (268, 580), (258, 690), (258, 790), (260, 864)), (mm(66), mm(20), mm(20)))): hang(p, v0, mm(1.55), start=[at(s[0], s[1], s[2]), at(s[0], -mm(3), s[2] - mm(2))])
    q = px_a(cb((147, 690), (147, 775)), 1, v0); add(H.pipe(q[0], q[1], mm(4.0), 14, "black")); add(H.pipe(q[0] + [0, 0, mm(5)], q[1] - [0, 0, mm(6)], mm(2.5), 12, "black"))
    q = px_a(cb((548, 425), (541, 480), (538, 600)), 1, v0 + mm(4)); add(tube(spline(np.vstack([c + n * mm(4), q]), 40), mm(.9), 8, "wire_black")); q2 = px_a(cb((537, 598), (537, 645)), 1, v0 + mm(3)); add(rbox(q2[1] - [mm(4), mm(2.5), 0], q2[0] + [mm(4), mm(2.5), 0], mm(.8), "black")); add([rbox(q2[i] - [mm(4.2), mm(2.7), mm(1.1)], q2[i] + [mm(4.2), mm(2.7), mm(1.1)], mm(.3), "label_grey") for i in (0, 1)])
    for k in (-1, 1): hang(((537 + 3 * k, 650), (535 + 5 * k, 700), (532 + 6 * k, 780), (529 + 8 * k, 864)), v0 + mm(3), mm(1.1))
    top = at(mm(150), t / 2, h); q = px_a(cb((497, 290), (489, 440), (481, 560), (466, 650), (450, 760), (438, 864)), 1, v0 - mm(1)); q = np.vstack([at(mm(158), mm(40), h - mm(45)), at(mm(154), mm(16), h - mm(4)), top + [0, 0, mm(4.5)], top - B * mm(7) - [0, 0, mm(3)], q[1:], q[-1] + [-mm(8), 0, -mm(200)]]); q = spline(q, 170); add([tube(q + [o, 0, 0], mm(1.1), 8, m, uv_scale=(.01, 1)) for o, m in ((-mm(1.2), "wire_black"), (mm(1.2), "wire_red"))])
    q = lambda *p: np.array([S.on_plane("a", (u / 2.6 + 200, v / 2.6 + 520), 1, y + mm(95)) for u, v in p]); add([tube(spline(q(*p), 50), mm(r), 8, "wire_grey") for p, r in ((((225, 118), (248, 104), (266, 118), (267, 140), (258, 160), (240, 190)), 1.0), (((236, 150), (250, 135), (264, 134), (268, 152), (262, 190)), .9), (((262, 122), (290, 131), (325, 118), (342, 88), (341, 66)), .8), (((341, 66), (356, 66), (372, 88), (383, 125), (386, 175), (380, 220)), 1.1))])          # loops above the edge of the box
    add([place(_lathe([(0, mm(1.5)), (mm(1.7), mm(1.2)), (mm(2.5), 0)], np.linspace(0, 2 * np.pi, 15)), at(w * u, d - t, h - mm(6)), A, Z, -B, "label") for u in (.13, .26, .69, .82)])
    # wire loops on the board, right of the box
    z = lambda pts, dz: px_a(cb(*pts), 2, 0) + np.c_[np.zeros((len(pts), 2)), np.broadcast_to(dz, len(pts))]; e = at(w + mm(2), mm(86), mm(30)); lo, up = mm(1.4), mm(4.2)
    add(twin(spline(np.vstack([at(w - mm(20), d + mm(6), mm(34)), z(((880, 335), (960, 365), (1040, 420), (1085, 480), (1108, 580), (1112, 612), (1050, 610), (960, 560), (900, 490), (862, 452)), (mm(26), mm(16), mm(8), up, lo, lo, lo, lo, up, mm(6)))]), 150), mm(1.25), turns=2.0, up=(0, 0, 1)))
    add(twin(spline(np.vstack([at(w - mm(16), d + mm(8), mm(22)), z(((880, 380), (980, 395), (1060, 430), (1160, 505), (1230, 570), (1272, 612), (1255, 636), (1180, 652), (1080, 655), (985, 630), (915, 560), (870, 480)), (mm(16), mm(9), up, up, lo, lo, lo, lo, lo, lo, lo, up))]), 170), mm(1.25), turns=2.5, up=(0, 0, 1)))
    far = lambda c: at(w - mm(14), d + mm(9), c); add(twin(spline(np.vstack([far(mm(14)), z(((872, 430), (930, 465), (1040, 500), (1150, 520), (1260, 530), (1322, 560), (1328, 585), (1290, 610), (1200, 622), (1100, 612), (1000, 578), (920, 535), (872, 470)), (mm(9), up, up, up, lo, lo, lo, up, up, up, up, up, up)), far(mm(6))]), 200), mm(.95), turns=2.2, up=(0, 0, 1)))
    add(twin(spline(np.vstack([z(((872, 455), (900, 520), (960, 590), (1050, 640), (1130, 655), (1200, 640), (1216, 610), (1190, 560), (1130, 500), (1060, 440)), (up, up, lo, up, up, up, up, up, mm(6), mm(6)))]), 150), mm(.95), turns=1.6, up=(0, 0, 1)))
    return O, A, B, (w, d, h)


def round_lamp(add):
    """Black lamp / lens housing on a clamp arm at the left post, twin cable, black mount parts low left (photo a)."""
    c = S.on_plane("a", (3, 397), 1, mm(-50)); ax = unit(np.array([-.45, -.89, .04])); R = mm(58); X = unit(np.cross([0, 0, 1.0], ax)); Y = np.cross(ax, X)
    prof = [(0, -30), (.42, -30), (.45, -29), (.45, -25), (.84, -25), (.88, -24), (.88, -19), (.84, -18.6), (.84, -17.6), (.93, -17.2), (.95, -16), (.95, -11), (.91, -10.6), (.91, -9.4), (.98, -9), (1.0, -7.5), (1.0, 6), (.975, 7.5), (.90, 7.5), (.86, 5), (.80, 2), (.74, 2)]; th = np.linspace(0, 2 * np.pi, 73)
    add(place(_lathe([(a * R, mm(b)) for a, b in prof], th), c, X, Y, ax, "black")); add(place(_lathe([(.74 * R, mm(2)), (.60 * R, mm(4.5)), (.35 * R, mm(6.5)), (0, mm(7.2))], th), c, X, Y, ax, "lens"))
    p1, p0 = S.on_plane("a", (57, 405), 1, mm(-9)), S.on_plane("a", (20, 408), 1, mm(-34)); d = unit(p1 - p0); add(H.beam(p0, p0 + d * mm(26), mm(8), mm(9), mm(1.2), mat="black")); q = p0 + d * mm(30); add(rbox(q - [mm(6), mm(7), mm(8)], q + [mm(6), mm(7), mm(9)], mm(1.5), "black")); add(H.pipe(q + [0, -mm(10), 0], q + [0, mm(10), 0], mm(2.4), 14, "steel")); add(H.beam(q, p1 + d * mm(-2), mm(7), mm(7), mm(1), mat="black")); add(rbox((mm(12), mm(-9), p1[2] - mm(7)), (F + mm(4), mm(-.2), p1[2] + mm(6)), mm(1), "black")); add(rbox((F + mm(1), mm(-4), p1[2] - mm(6)), (F + mm(5), mm(12), p1[2] + mm(5)), mm(1), "black"))
    q = px_a([(10, 434), (11, 470), (12, 500), (15, 555), (18, 590), (21, 610)], 1, mm(-46)); add(twin(spline(q, 90), mm(.9), mats=("wire_orange", "wire_black"), turns=5)); q = px_a([(21, 610), (24, 645), (28, 690), (32, 736), (34, 760), (36, 800)], 1, mm(-46)); add(twin(spline(q, 80), mm(1.0), ("wire_black", "wire_dred"), turns=3)); j = px_a([(32, 709), (34, 720)], 1, mm(-46)); add(H.pipe(j[0], j[1], mm(4), 10, "black"))
    q = px_a([(-6, 585), (0, 612), (7, 650), (14, 690)], 1, mm(-80)); add(tube(spline(q, 40), mm(2.2), 10, "wire_black"))
    b = lambda p, y0, y1, r=.002: rbox(np.r_[p[0][0], y0, p[1][2]], np.r_[p[1][0], y1, p[0][2]], r, "black"); add(b(px_a([(-20, 686), (29, 700)], 1, mm(-110)), mm(-170), mm(-110))); add(b(px_a([(-20, 700), (19, 760)], 1, mm(-110)), mm(-150), mm(-116))); add(b(px_a([(90, 725), (127, 760)], 1, mm(-100)), mm(-150), mm(-100)))
    o = S.on_plane("a", (17, 749), 1, mm(-190)); add(H.pipe(o - [0, 0, mm(30)], o, mm(42), 48, "black")); add(H.pipe(o - [0, 0, mm(2)], o + [0, 0, mm(3)], mm(17), 32, "teal"))


def _lathe(prof, th):
    q = np.array(prof, float); V, F_, n = [], [], 0
    for (r0, z0), (r1, z1) in zip(q[:-1], q[1:]):
        for r, z in ((r0, z0), (r1, z1)): V.append(np.c_[r * np.cos(th), r * np.sin(th), np.full(len(th), z)])
        k = len(th); F_ += [[n + i, n + i + 1, n + k + i + 1, n + k + i] for i in range(k - 1)]; n += 2 * k
    return Mesh(np.concatenate(V), F_, np.concatenate(V)[:, :2])


def near_shape(add):
    """Out-of-focus black thing at the left edge of photo b, 10 to 14 cm in front of the phone. Hidden in the file, only shown for the camera photo_b (it would hang in the work space)."""
    C, _ = S.ray("b", (0, 0)); at = lambda p, d: C + (lambda r: r / np.linalg.norm(r))(S.ray("b", p)[1]) * d; add(_slab([at(p, .13) for p in ((-60, 512), (4, 515), (14, 530), (17, 560), (18, 670), (12, 695), (0, 705), (-60, 708))], .004)); add(tube(spline([at(p, .125) for p in ((-68, 700), (-32, 755), (-2, 822), (27, 891), (50, 960))], 30), .0032, 14, "void"))


def _slab(p, t):
    p = np.array(p); c = p.mean(0); n = unit(np.cross(p[1] - p[0], p[3] - p[0])); X = unit(p[1] - p[0]); Y = np.cross(n, X); q = np.c_[(p - c) @ X, (p - c) @ Y]; g = shapely.Polygon(q); m = flat(g if g.is_valid else g.convex_hull, t); return place(m, c, X, Y, n, "void")


# ---- scene
def clouds():
    """Clouds of the print in mm from its left lower corner; pixels of the photos, projected on the wall (photo a: the wall stood 55 mm further right)."""
    x0, z0 = mm(294) * 1e3, mm(10) * 1e3; out = []
    for ph, u, v, w, asp, op, k in (("b", 1140, 592, 62, .42, .95, 0), ("b", 1099, 688, 20, .4, .6, 2), ("b", 1112, 772, 46, .50, .85, 4), ("b", 1150, 420, 40, .45, .30, 1), ("b", 985, 22, 90, .28, .45, 4), ("b", 1165, 20, 70, .3, .30, 1), ("a", 538, 132, 88, .42, .62, 4), ("a", 640, 66, 60, .35, .6, 1)):
        X = S.on_plane(ph, (u, v), 1, PRINT_Y); s = S.size_at(ph, w, X) * 1e3; out.append((X[0] * 1e3 - x0 - (55 * K if ph == "a" else 0), X[2] * 1e3 - z0, 1.35 * s, asp, op, k))
    r = np.random.default_rng(3); return out + [(r.uniform(900, 2000) * K, r.uniform(80, 1100) * K, r.uniform(150, 420) * K, r.uniform(.3, .5), r.uniform(.5, .9), int(r.integers(5))) for _ in range(9)] + [(r.uniform(200, 900) * K, r.uniform(760, 1150) * K, r.uniform(160, 380) * K, .4, .7, int(r.integers(5))) for _ in range(4)]


PRINT = (mm(1900), mm(1250))


WL = (WALL_Y + mm(6), BACK_Y - mm(8), mm(-80), mm(760))                 # wall beside the shelf with its own skin: y from, to, z from, to


def wall_left_size(): return (WL[1] - WL[0]) * 1e3, WL[2] * 1e3, WL[3] * 1e3, BT * 1e3


def textures():
    from concurrent.futures import ProcessPoolExecutor
    per, crease = beam_numbers(); L = (W - 2 * BEAM_X) * 1e3; b = ((W - mm(11.6)) * 1e3, (D - mm(11.6)) * 1e3); step = (S.on_plane("b", (1100, 622), 1, PRINT_Y)[2] - mm(10)) * 1e3; f = FOAM
    jobs = [(T.paint, ()), (T.beam, ("beam_top", L, per, crease, 12, ((529 * K, 150 * K), (615 * K, 60 * K), (723 * K, 46 * K), (147 * K, 40 * K)))), (T.beam, ("beam_shelf", L, per, crease, 13, ((317 * K, 50 * K),))), (T.board, ("board", *b, 14)), (T.board, ("board_nb", *b, 15, True)), (T.foam_front, ((f["x1"] - f["x0"]) * 1e3, (f["z1"] - f["z0"]) * 1e3, f["x0"] * 1e3)), (T.foam_tile, ()), (T.panel, ()), (T.wall, ()), (T.wall_left, wall_left_size()), (T.sky, (PRINT[0] * 1e3, PRINT[1] * 1e3, clouds(), ((step, (1.35, 1.22, 1.10), (1, 1, 1)),))), (T.cloth, ()), (T.dark, ()), (T.dark, ("black_box", (.030, .0275, .026), 200 / 1024, 72, .008))]
    with ProcessPoolExecutor(5) as ex: [r.result() for r in [ex.submit(fn, *a) for fn, a in jobs]]


def materials(st, root):
    t = lambda n: dict(albedo=f"{TEX}/{n}_albedo.jpg", roughness=f"{TEX}/{n}_rough.jpg", normal=f"{TEX}/{n}_normal.png"); p = lambda n, s=1.0, **k: (lambda q: UM.pbr(st, q, **t(n), uv_scale=(1 / s, 1 / s), **k)); c = lambda col, r, **k: (lambda q: UM.pbr(st, q, col, r, **k)); PC = tuple(map(float, T.PAINT))
    M = dict(paint=p("paint", .3 * K), beam_top=p("beam_top"), beam_shelf=p("beam_shelf"), board=p("board", albedo_tint=(1.12, 1.12, 1.12)), board_nb=p("board_nb", albedo_tint=(1.12, 1.12, 1.12)), board_plain=c((.78, .775, .76), .32), foam_front=p("foam_front", specular=.35), foam=p("foam_tile", specular=.35), panel=p("panel", .4 * K, normal_strength=1.15, specular=.4), panel_a=p("panel", .25 * K, normal_strength=1.1, specular=.4, albedo_tint=(1.18, .945, .76)), wall=p("wall", normal_strength=.7), wall_front=p("wall", normal_strength=.7, albedo_tint=(1.30, 1.15, .98)), wall_left=p("wall_left", normal_strength=.7), corner=c((.560, .612, .570), .5), sky_print=p("sky_print", specular=.12), cloth=p("cloth", .25, albedo_tint=(.24, .43, .76), specular=.25), cloth_dark=p("cloth", .25, albedo_tint=(.007, .032, .115), specular=.25), cloth_low=p("cloth", .25, albedo_tint=(.150, .215, .345), specular=.25),
             black=p("black_matt", .2, albedo_tint=(.24, .24, .255), specular=.22), box=p("black_box", .2, albedo_tint=(.22, .19, .235), specular=.42), box_side=p("black_box", .2, albedo_tint=(.41, .335, .385), specular=.50), grime=c((.012, .011, .010), .8), steel=c((.55, .55, .55), .32, metallic=1.0), rod=c((.62, .61, .60), .42, metallic=1.0), chrome=c((.72, .73, .74), .14, metallic=1.0), alu=c((.42, .43, .45), .42, metallic=1.0), dark_line=c((.010, .016, .030), .5), trim=c((.76, .75, .72), .45), caulk=c((.86, .86, .84), .38), tape=c((.93, .74, .54), .07), cable_white=c((.93, .93, .925), .38),
             wire_red=c((.30, .020, .032), .38), wire_dred=c((.06, .008, .008), .42), wire_orange=c((.15, .022, .012), .42), void=c((.003, .003, .003), .95, specular=0.0), post_in=c((.33, .335, .36), .5), post_pale=c((.47, .46, .465), .5), grime_joint=c((.020, .019, .019), .75), rod_core=c((.055, .052, .05), .5), wire_black=c((.014, .014, .015), .38), wire_grey=c((.06, .06, .06), .35), label=c((.7, .7, .68), .5), label_grey=c((.33, .32, .30), .45), lens=c((.30, .33, .36), .08), teal=c((.02, .30, .26), .4), ceiling=c((.72, .72, .70), .8), floor=c((.26, .27, .27), .35), room=c((.55, .56, .53), .7), led_body=c((.50, .50, .49), .5))
    cache = {}

    def get(k):
        if k not in cache: cache[k] = M[k](f"{root}/Looks/{k}")
        return cache[k]
    return get, M


class Group:
    """Meshes of one prim group, merged per material."""

    def __init__(self, path, label): self.path, self.label, self.b = path, label, {}

    def __call__(self, m, mat=None):
        for x in (m if isinstance(m, (list, tuple)) else [m]): self.b.setdefault(mat or x.mat, []).append(x)

    def write(self, st, get):
        UsdGeom.Xform.Define(st, self.path); n = 0
        for k, ms in self.b.items(): m = merge(ms, k); UP.add_mesh(st, f"{self.path}/{k}", m, get(k), self.label); n += len(m.f)
        return n


def quad(o, du, dv, mat, uv=None):
    """Flat sheet seen from the side of du x dv; uv in metres, or uv = 1 for 0..1."""
    o, du, dv = (np.asarray(v, float) for v in (o, du, dv)); s = (1, 1) if uv == 1 else (np.linalg.norm(du), np.linalg.norm(dv)); return Mesh([o, o + du, o + du + dv, o + dv], [[0, 1, 2, 3]], [[0, 0], [s[0], 0], [s[0], s[1]], [0, s[1]]], mat)


ROOM = dict(x0=-1.7, x1=3.3, y0=-3.4, z1=1.68)
# Lamps: kind, position, target (None = straight down), size (rect: side, disk: radius, m), half angle of the cone (softness stays 0: RTX 5.1 dims a lamp 100 to 2000 times when it is not; a wide emitter makes the soft edge), nits per layout, colour
COOL, WARM = (0.749, 0.888, 1.000), (0.922, 1.000, 0.894)
LAMPS = dict(
    panel_right=("rect", (2.20, -.90, None), None, .90, None, dict(a=1.13e4, b=1.04e4), COOL),
    panel_front=("rect", (1.00, -2.90, None), None, .90, None, dict(a=1.01e4, b=4.14e3), COOL),
    spot_left=("disk", (-.10, -2.10, None), (.48, 0, .46), .12, 3.4, dict(a=0, b=1.83e5), WARM),
    spot_middle=("disk", (.55, -1.30, None), (.42, 0, .46), .12, 4.8, dict(a=0, b=5.55e4), WARM),
    spot_steep=("disk", (1.20, -.70, None), (.42, 0, .46), .12, 5.35, dict(a=0, b=7.62e4), WARM),
    spot_right=("disk", (1.30, -.50, None), (.74, 0, .48), .12, 6.5, dict(a=0, b=4.36e4), COOL))
LED_COL = (1.000, 0.900, 0.640); NB_COL = (0.960, 1.000, 0.980)
LED_NITS, NB_NITS = dict(a=8.8e5, b=3.05e5), dict(a=2.9e4, b=2.9e4)          # photo a shows the lamp about twice as bright against the room as photo b


def cable(rng, a):
    p = on_panel([(330, 300), (345, 315), (370, 333), (400, 339), (450, 340), (520, 332), (570, 326), (612, 328)], mm(6.0) if a else mm(2.5)); q = np.array([S.on_plane("b", u, 1, PANEL_Y + mm(8)) for u in ((1158, 362), (1172, 369), (1190, 373))]); p[:, 1] = p[:, 1] if a else PANEL_Y - mm(2.5); p[:, 2] += 0 if a else mm(16) * np.clip((mm(800) - p[:, 0]) / mm(150), 0, 1); e = q[-1]
    return tube(spline(np.vstack([[mm(300), PANEL_Y - mm(2.5), mm(520)], p[1:], [mm(806), PANEL_Y + mm(4), mm(430)], q, e + [mm(90), mm(12), -mm(8)], e + [mm(300), mm(20), mm(16)], e + [mm(620), mm(22), mm(60)], [NB_X + W + mm(150), PANEL_Y + mm(20), mm(560)]]), 260), mm(2.3), 12, "cable_white", uv_scale=(.01, 1))


def tape(st, get, rng):
    """Clear packing tape over the cable, upper right of the panel (photo a): smooth, slightly creased, bright at its cut edge."""
    c = on_panel(((533, 332), (571, 330), (575, 304), (531, 306)), mm(.35)); m = 24; u, v = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, m), indexing="ij"); V = (1 - u)[..., None] * ((1 - v)[..., None] * c[0] + v[..., None] * c[3]) + u[..., None] * ((1 - v)[..., None] * c[1] + v[..., None] * c[2]); V[..., 1] -= mm(.9) * np.abs(value_noise((m, m), 5, rng, 2)); t = Mesh(V.reshape(-1, 3), grid_faces(m, m), None, "tape"); t = t if t.normals()[:, 1].mean() < 0 else t.flip()
    g = Group("/lab/back_panel_tape", "structure"); g(t); g(tube(np.array([c[1], .5 * (c[1] + c[2]), c[2]]) - [0, mm(.8), 0], mm(.7), 6, "label")); g(tube(np.array([c[2], .5 * (c[2] + c[3]), c[3]]) - [0, mm(.8), 0], mm(.35), 6, "label")); g.write(st, get)


def panel_y(x, k):
    """Depth of the panel. In photo a the right back post is hidden and the panel runs on to the front post: there it hangs in front of that post."""
    return PANEL_Y - (mm(41) * np.clip((np.asarray(x) - mm(60)) / (W - F - mm(60)), 0, 1.05) if k == "a" else 0 * np.asarray(x))


def on_panel(pts, dy):
    """Pixels of photo a on the sloped panel, dy in front of it."""
    out = []
    for p in pts:
        y = PANEL_Y
        for _ in range(6): X = S.on_plane("a", p, 1, y - dy); y = float(panel_y(X[0], "a"))
        out.append(X)
    return np.array(out)


def back_panel(g, k):
    """Layout a: the panel slopes forward to the right and stands on the board as soon as it is in front of the rear edge of the board."""
    m = "panel_a" if k == "a" else "panel"; x0, x1, z0, zt, t = WALL_X + mm(7.5), W + (mm(26) if k == "b" else mm(4)), mm(-110), mm(473), mm(4); xs = [x0, mm(60), mm(285), x1] if k == "a" else [x0, x1]
    for i, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
        zb = mm(.4) if i == 2 else z0; h = zt - zb; o, d = np.array([a, float(panel_y(a, k)), zb]), np.array([b - a, float(panel_y(b, k) - panel_y(a, k)), 0]); q = quad(o, d, (0, 0, h), m); q.uv = q.uv + [a, zb]; g(q); g(quad(o + [0, t, 0], d, (0, 0, h), "trim")); g(quad(o + [0, 0, h], d, (0, t, 0), "trim"))
    zb = mm(.4) if k == "a" else z0; g(quad((x1, float(panel_y(x1, k)), zb), (0, t, 0), (0, 0, zt - zb), "trim")); g(rbox((WALL_X + mm(.6), PANEL_Y - mm(2.8), z0), (x0 + mm(.9), PANEL_Y + t, zt), mm(2.7), "caulk"))


def neighbour(g):
    """The next rack with its dirty shelf, the bracket of photo a and the threaded rod between the back posts of the two racks."""
    rack(g, NB_X, NB_Z, mm(575), mm(24.6), ("paint",) * 4, ("board_nb", "board_plain", "board_plain"), mm(599), mm(9.5)); x, y, r, pt = W + mm(11.4), mm(257), mm(1.45), mm(1.75); z = np.arange(mm(-380), mm(560), pt / 12); a = 2 * np.pi * z / pt
    g(tube(np.array([[x, y, z[0]], [x, y, z[-1]]]), r, 14, "rod_core")); g(tube(np.c_[x + (r + mm(.1)) * np.cos(a), y + (r + mm(.1)) * np.sin(a), z], mm(.40), 5, "rod")); g(rbox((W + mm(3), mm(258.6), mm(-380)), (NB_X + mm(5), mm(261), mm(560)), mm(.3), "paint")); q = mm(-3.2); g(rbox((NB_X + mm(3.2), D - POCK - mm(.5), NB_Z), (NB_X + mm(4.3), D - POCK + mm(.4), mm(560)), mm(.05), "grime_joint")); g(rbox((W + LEAN_R - mm(1), F + mm(1), FLOOR), (NB_X + LEAN_NB + mm(1), F + mm(2), mm(599)), mm(.1), "grime")); g(rbox((NB_X - mm(1), mm(241), NB_Z - mm(24)), (NB_X + mm(7.5), mm(242), NB_Z - mm(1.5)), mm(.2), "grime_joint")); g(rbox((NB_X + mm(8.9), mm(5), NB_Z - mm(10.6)), (NB_X + mm(9.7), D - mm(6), NB_Z - mm(8.8)), mm(.1), "grime_joint"))          # line between the two back posts, dark ground of the gap between the front posts, dirt under the edge of the board
    g(rbox((NB_X + mm(9), q, mm(38)), (NB_X + mm(52), mm(-.1), mm(79)), mm(1), "black")); [g(H.pipe((NB_X + mm(17), q - mm(1.4), z_), (NB_X + mm(17), q + mm(1), z_), mm(2.6), 12, "black")) for z_ in (mm(48), mm(69))]


def build(path):
    os.makedirs(OUT, exist_ok=True); tmp = path.replace(".usdc", f"_new{os.getpid()}.usdc"); st = Usd.Stage.CreateNew(tmp); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0); r = UsdGeom.Xform.Define(st, "/lab"); st.SetDefaultPrim(r.GetPrim()); UsdGeom.Scope.Define(st, "/lab/Looks"); get, M = materials(st, "/lab"); rng = np.random.default_rng(5); n = 0; [get(k) for k in M]
    vs = r.GetPrim().GetVariantSets().AddVariantSet("layout"); [vs.AddVariant(k) for k in "ab"]
    for k, top in (("a", mm(603)), ("b", mm(603))):
        vs.SetVariantSelection(k)
        with vs.GetVariantEditContext():
            g = Group("/lab/rack", "structure"); rack(g, 0.0, 0.0, BT + mm(.7), mm(-2.4), ("beam_shelf", "paint", "paint", "beam_top"), ("board", "board_plain", "board_plain"), top); g(lean([grime_line(rng)])); [g(rbox((x, mm(7), FOAM["z0"]), (x + mm(3), mm(9), FOAM["z1"] - mm(5)), mm(.2), gm)) for x, gm in ((F - mm(1), "grime"), (W - F - mm(2), "foam"))]; n += g.write(st, get)
            g = Group("/lab/room/cable", "structure"); UsdGeom.Xform.Define(st, "/lab/room"); g(cable(rng, k == "a")); g.write(st, get); g = Group("/lab/room/partition", "structure"); partition(g); g.write(st, get); UsdGeom.Xformable(st.GetPrimAtPath("/lab/room/partition")).AddTranslateOp().Set(Gf.Vec3d(mm(55) if k == "a" else 0, 0, 0))
            g = Group("/lab/back_panel", "structure"); back_panel(g, k); g.write(st, get)
            g = Group("/lab/neighbour_rack", "structure"); neighbour(g); n += g.write(st, get); UsdGeom.Xformable(st.GetPrimAtPath("/lab/neighbour_rack")).AddTranslateOp().Set(Gf.Vec3d(-mm(6) if k == "a" else 0, 0, 0))          # the gap between the racks is about 6 to 8 mm in photo a, 12 mm in photo b
            g = Group("/lab/lamp", "structure")
            if k == "a": tape(st, get, rng); round_lamp(g); g.write(st, get); g = Group("/lab/box", "structure"); box = control_box(g, rng); n += g.write(st, get)
            else: near_shape(g); g.path = "/lab/lamp/near_shape"; UsdGeom.Xform.Define(st, "/lab/lamp"); g.write(st, get); UsdGeom.Imageable(st.GetPrimAtPath(g.path)).MakeInvisible()
    g = Group("/lab/foam", "substrate"); g(foam(rng)); n += g.write(st, get)
    g = Group("/lab/room/shell", "structure"); room(g, rng); g.write(st, get)
    nits = lights(st)
    for k in "ab":
        vs.SetVariantSelection(k)
        with vs.GetVariantEditContext(): [st.GetPrimAtPath("/lab/light/" + q).GetAttribute("inputs:intensity").Set(float(v[k])) for q, v in nits.items()]
    info = dict(tris=int(n)); colliders(box); cams(); vs.SetVariantSelection("b"); st.GetRootLayer().Save(); os.replace(tmp, path); open(OUT + "/rack_a.usda", "w").write('#usda 1.0\n(\n    defaultPrim = "lab"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [@./rack.usdc@]\n)\n\nover "lab" (\n    variants = { string layout = "a" }\n)\n{\n}\n'); return info


def room(g, rng):
    R = ROOM; x0, x1, y0, z1 = R["x0"], R["x1"], R["y0"], R["z1"]; H_ = z1 - FLOOR
    r = mm(6); g(quad((x0, WALL_Y, FLOOR), (WALL_X - r - x0, 0, 0), (0, 0, H_), "wall_front")); r2 = mm(8); [g(quad((WALL_X, WALL_Y + r, za), (0, BACK_Y - WALL_Y - r - r2, 0), (0, 0, zb - za), n, 1 if n == "wall_left" else None)) for za, zb, n in ((FLOOR, WL[2], "wall"), (WL[2], WL[3], "wall_left"), (WL[3], z1, "wall"))]; th = np.linspace(-90, 0, 9) * np.pi / 180; q = Mesh(np.concatenate([np.c_[WALL_X - r + r * np.cos(th), WALL_Y + r + r * np.sin(th), np.full(9, z)] for z in (FLOOR, z1)]), [[i, i + 1, i + 10, i + 9] for i in range(8)], np.concatenate([np.c_[r * th, np.full(9, z)] for z in (FLOOR, z1)]), "wall"); g(q)
    g(quad((WALL_X + r2, BACK_Y, FLOOR), (x1 - WALL_X - r2, 0, 0), (0, 0, H_), "wall")); th = np.linspace(180, 90, 9) * np.pi / 180; q = Mesh(np.concatenate([np.c_[WALL_X + r2 + r2 * np.cos(th), BACK_Y - r2 + r2 * np.sin(th), np.full(9, z)] for z in (FLOOR, z1)]), [[i, i + 1, i + 10, i + 9] for i in range(8)], None, "corner"); g(q if q.normals()[:, 0].mean() > 0 else q.flip())
    g(quad((x0, y0, FLOOR), (x1 - x0, 0, 0), (0, BACK_Y - y0, 0), "floor")); g(quad((x0, BACK_Y, z1), (x1 - x0, 0, 0), (0, y0 - BACK_Y, 0), "ceiling")); g(quad((x1, BACK_Y, FLOOR), (0, y0 - BACK_Y, 0), (0, 0, H_), "room")); g(quad((x1, y0, FLOOR), (x0 - x1, 0, 0), (0, 0, H_), "room")); g(quad((x0, y0, FLOOR), (0, WALL_Y - y0, 0), (0, 0, H_), "room"))


def partition(g):
    """Office partition with the printed sky: dark blue edge band, dark joint, print, plain blue below."""
    y = PRINT_Y; xa, xb, xc = mm(263), mm(291), mm(294); z0, zt = mm(10), mm(10) + PRINT[1]; X1 = xc + PRINT[0]
    g(rbox((xa, y, FLOOR), (xb, BACK_Y, zt), mm(1.2), "cloth_dark")); g(quad((xb, y + mm(2.5), FLOOR), (xc - xb, 0, 0), (0, 0, zt - FLOOR), "dark_line")); zs = mm(-90); g(quad((xc, y + mm(1.4), zs), (X1 - xc, 0, 0), (0, 0, z0 + mm(12) - zs), "cloth")); g(quad((xc, y + mm(1.4), FLOOR), (X1 - xc, 0, 0), (0, 0, zs - FLOOR), "cloth_low")); m = 80; x = np.linspace(xc, X1, m); lift = mm(1.6) * np.abs(np.sin(np.linspace(0, 23, m))) ** 2          # lower edge of the paper stands off a little
    zz = np.r_[z0, z0 + mm(12), z0 + mm(40), zt]; k = np.r_[1.0, .55, 0, 0]; V = np.stack([np.repeat(x[:, None], 4, 1), y - lift[:, None] * k, np.repeat(zz[None], m, 0)], -1); s = Mesh(V.reshape(-1, 3), grid_faces(m, 4), np.stack([np.repeat(((x - xc) / PRINT[0])[:, None], 4, 1), np.repeat(((zz - z0) / PRINT[1])[None], m, 0)], -1).reshape(-1, 2), "sky_print"); g(s if s.normals()[:, 1].mean() < 0 else s.flip()); e = V[:, 0]; g(Mesh(np.concatenate([e, e + [0, -mm(.2), -mm(1.5)]]), [[i, i + 1, m + i + 1, m + i] for i in range(m - 1)], None, "label"))


def lights(st):
    """Lamps under /lab/light and the housing of the LED strip. Returns the nits per layout, which go into the variants."""
    UsdGeom.Xform.Define(st, "/lab/light"); nits = {}

    def lamp(name, kind, p, target, size, cone, L, col):
        l = (UsdLux.DiskLight if kind == "disk" else UsdLux.RectLight).Define(st, "/lab/light/" + name); w, h = size if isinstance(size, tuple) else (size, size); x = UsdGeom.Xformable(l); p = Gf.Vec3d(*map(float, (p[0], p[1], ROOM["z1"] - .004 if p[2] is None else p[2])))
        if kind == "disk": l.CreateRadiusAttr(w)
        else: l.CreateWidthAttr(w); l.CreateHeightAttr(h)
        l.GetPrim().CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float); l.CreateColorAttr(Gf.Vec3f(*col)); l.CreateNormalizeAttr(False); nits[name] = L
        if cone: q = UsdLux.ShapingAPI.Apply(l.GetPrim()); q.CreateShapingConeAngleAttr(float(cone)); q.CreateShapingConeSoftnessAttr(0.0)
        if target is None: x.AddTranslateOp().Set(p)
        else: x.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(p, Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1)).GetInverse())
    for n, a in LAMPS.items(): lamp(n, *a)
    l = LAMP; yc, z, h = l["y"], l["z"], l["half"]; lamp("led", "rect", ((l["x0"] + l["x1"]) / 2, yc, z), None, (l["x1"] - l["x0"], l["w"]), None, LED_NITS, LED_COL); lamp("led_neighbour", "rect", (NB_X + mm(420), D - mm(16), NB_Z + mm(560)), None, (mm(560), mm(30)), None, NB_NITS, NB_COL)          # no cone for the long strip: RTX 5.1 cuts it into a hard-edged patch (seen). The neighbour's lamp hangs at the back, so that its shelf is bright and the front of its back post is not (photo b)
    g = Group("/lab/light/led_body", "structure"); xa, xb, t = l["x0"] - mm(4), l["x1"] + mm(4), mm(1.2); lip = lambda y0, d0, d1: Mesh([[x, y, q] for y in (y0, y0 + t) for x, q in ((xa, z - d0), (xb, z - d1), (xb, z + mm(.6)), (xa, z + mm(.6)))], [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]], None, "led_body")
    g([rbox((xa, yc - h - t, z + mm(.5)), (xb, yc + h + t, z + mm(3.2)), mm(.4), "led_body"), lip(yc - h - t, *l["front"]), lip(yc + h, *l["back"]), rbox((xa - t, yc - h - t, z - l["cap"]), (xa, yc + h + t, z + mm(3.2)), mm(.3), "led_body"), rbox((xb, yc - h - t, z - mm(9)), (xb + t, yc + h + t, z + mm(3.2)), mm(.3), "led_body")]); q = (NB_X + mm(420), D - mm(16), NB_Z + mm(560)); g([rbox((q[0] - mm(284), q[1] - mm(17), q[2] + mm(.8)), (q[0] + mm(284), q[1] + mm(17), q[2] + mm(4)), mm(.4), "led_body"), rbox((q[0] - mm(284), q[1] + mm(16), q[2] - mm(30)), (q[0] + mm(284), q[1] + mm(17.2), q[2] + mm(1)), mm(.3), "led_body")])          # base and rear shield of the neighbour's lamp: without it the print 40 mm behind burns out
    get, _ = materials(st, "/lab"); g.write(st, get); return nits


def colliders(box):
    """Boxes for the physics, lab frame. Entries with "layout" exist only in that arrangement (box, round lamp, the sloped panel of photo a, the neighbour rack that stands 6 mm further left there), "yaw" (rad, about z) turns a box about its centre."""
    c = []; add = lambda n, lo, hi, **k: c.append(dict(name=n, centre=[round(float(a + b) / 2, 5) for a, b in zip(lo, hi)], half_size=[round(float(b - a) / 2, 5) for a, b in zip(lo, hi)], **k)); t = POCK
    for rn, x0, dz, top, zt, kw in (("rack", 0.0, 0.0, BT, mm(603), {}), ("neighbour", NB_X, NB_Z, mm(575), mm(599), dict(layout="b")), ("neighbour", NB_X - mm(6), NB_Z, mm(575), mm(599), dict(layout="a"))):
        for s, xa, xb in (("left", 0, F), ("right", W - F, W)):
            for q, ya, yb in (("front", 0, F), ("back", D - F, D)): e = {("rack", "left", "front"): (-mm(5.5), 0), ("rack", "right", "front"): (LEAN_R, LEAN_R), ("rack", "right", "back"): (mm(5), mm(7)), ("neighbour", "left", "front"): (LEAN_NB, LEAN_NB), ("neighbour", "left", "back"): (mm(3.5), mm(4.2))}.get((rn, s, q), (0, 0)); add(f"{rn}_post_{q}_{s}", (x0 + xa + e[0], ya, FLOOR), (x0 + xb + e[1], yb, zt), **kw)          # e: the leaning posts, see lean()
        for nm, z in (("shelf", dz), ("lower_shelf", SHELF2 + dz), ("lowest_shelf", SHELF3 + dz), ("top_shelf", top)):
            add(f"{rn}_{nm}_board", (x0, mm(5), z - mm(9)), (x0 + W, D - mm(5), z), **kw); add(f"{rn}_{nm}_beam_front", (x0 + F, mm(2.5), z - HB), (x0 + W - F, mm(24), z), **kw); add(f"{rn}_{nm}_beam_back", (x0 + F, D - mm(24), z - HB), (x0 + W - F, D - mm(2.5), z), **kw); add(f"{rn}_{nm}_beam_left", (x0 + mm(2.5), F, z - HB), (x0 + mm(24), D - F, z), **kw); add(f"{rn}_{nm}_beam_right", (x0 + W - mm(24), F, z - HB), (x0 + W - mm(2.5), D - F, z), **kw)
    f = FOAM; add("foam", (f["x0"], f["y0"], f["z0"]), (f["x1"], f["y1"], f["z1"])); add("back_panel", (WALL_X, PANEL_Y, mm(-110)), (W + mm(26), PANEL_Y + mm(4), mm(473)), layout="b"); add("back_panel_left", (WALL_X, PANEL_Y, mm(-110)), (mm(60), PANEL_Y + mm(4), mm(473)), layout="a"); xs = np.array([mm(60), W + mm(4)]); ys = panel_y(xs, "a"); yaw = float(np.arctan2(ys[1] - ys[0], xs[1] - xs[0])); Lp = float(np.hypot(xs[1] - xs[0], ys[1] - ys[0])); c.append(dict(name="back_panel", centre=[round(float(v), 5) for v in (xs.mean() - np.sin(yaw) * mm(2), ys.mean() + np.cos(yaw) * mm(2), mm(236.7))], half_size=[round(v, 5) for v in (Lp / 2, mm(2), mm(236.3))], yaw=round(yaw, 5), layout="a")); add("partition", (mm(263), PRINT_Y, FLOOR), (mm(294) + PRINT[0], BACK_Y, mm(10) + PRINT[1])); add("wall_left_front", (ROOM["x0"], WALL_Y, FLOOR), (WALL_X, BACK_Y + .05, ROOM["z1"])); add("wall_back", (WALL_X, BACK_Y, FLOOR), (ROOM["x1"], BACK_Y + .05, ROOM["z1"])); add("floor", (ROOM["x0"], ROOM["y0"], FLOOR - .05), (ROOM["x1"], BACK_Y, FLOOR)); l = LAMP; add("led_bar", (l["x0"] - mm(5.2), l["y"] - mm(12), l["z"] - l["cap"]), (l["x1"] + mm(5.2), l["y"] + mm(12), l["z"] + mm(3.2)))
    O, A, B, (w, d, h) = box; q = O + .5 * (w * A + d * B); c.append(dict(name="box", centre=[round(float(v), 5) for v in (q[0], q[1], h / 2)], half_size=[round(float(v) / 2, 5) for v in (w, d, h)], yaw=round(float(np.arctan2(A[1], A[0])), 5), layout="a")); q = S.on_plane("a", (3, 397), 1, mm(-50)) + mm(11) * np.array([.45, .89, -.04]); c.append(dict(name="round_lamp", centre=[round(float(v), 5) for v in q], half_size=[mm(56), mm(38), mm(60)], layout="a")); json.dump(c, open(OUT + "/colliders.json", "w"), indent=1)


def photo_cam(ph):
    """Fitted camera as a USD camera-to-world matrix (row vectors) with focal length and principal point in pixels."""
    R, C = S.camera(ph); c = S.CAMS[ph]; M = np.eye(4); M[0, :3], M[1, :3], M[2, :3], M[3, :3] = R[0], -R[1], -R[2], C; f = S.on_plane(ph, c["c"], 1, mm(-30)); return dict(eye=C.round(6).tolist(), target=f.round(6).tolist(), matrix=M.round(9).tolist(), f_px=c["f"], c_px=list(c["c"]), res=list(c["size"]), aperture_mm=1.8, focus=round(float(S.project(ph, f)[1][0]), 4))


GRADE = dict(photo_b=dict(ev=8.1, grade=0.000, toe=.02, white=1.4, bleach=1.0, wb=[0.943, 1, 0.995]), photo_a=dict(ev=8.05, grade=0.010, toe=.02, white=1.4, bleach=1.0, wb=[1.088, 1, 0.999]))          # fitted together with the lamps
VIEW = dict(grade=.10, toe=.02, white=1.4, bleach=1.0, wb=[.97, 1, 1.03])


def cams():
    c = {"photo_b": {**photo_cam("b"), **GRADE["photo_b"], "show": ["/lab/lamp/near_shape"]}, "photo_a": {**photo_cam("a"), **GRADE["photo_a"]},
         "front": dict(eye=[W / 2, -mm(640), mm(400)], target=[W / 2, 0, mm(270)], hfov=68, aperture_mm=1.8, focus=mm(640), res=[1280, 800], ev=8.2, **VIEW, hide=["/lab/lamp/near_shape"]), "wrist": dict(eye=[mm(400), -mm(330), mm(235)], target=[mm(415), -mm(40), mm(275)], hfov=87, aperture_mm=1.0, focus=mm(300), res=[1280, 720], ev=8.4, **VIEW, hide=["/lab/lamp/near_shape"]), "low": dict(eye=[mm(210), -mm(330), mm(95)], target=[mm(430), mm(40), mm(330)], hfov=70, aperture_mm=1.0, focus=mm(400), res=[1280, 720], ev=8.4, **VIEW, hide=["/lab/lamp/near_shape"])}
    json.dump(c, open(OUT + "/cams.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tex", action="store_true"); A_ = ap.parse_args()
    if A_.tex or not os.path.exists(TEX + "/sky_print_albedo.jpg"): textures()
    print("built", OUT + "/rack.usdc", build(OUT + "/rack.usdc"))
