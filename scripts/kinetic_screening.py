"""Kinematic and kinetic screening of Case B from the joint data of the model (no LEM, no Slide3).

For every cell of the overall pit face (ground smoothed over 60 m, as KinematicSensor):
  1. kinematics  - which planes and wedges of the joint sets of the unit at the face can daylight
                   (no friction cut-off: the weakest mechanism is sought, which may be stable);
  2. kinetics    - analytical factor of safety with the model's own joint strength (c, phi) and unit weight:
                   plane  : Hoek & Bray dry plane failure, no tension crack, horizontal crest;
                   wedge  : Hoek & Bray (1981) / Wyllie & Mah (2004) wedge with cohesion, dry, horizontal crest.
  H = local slope height (relief of the smoothed ground within R of the cell); R = 50, 100 and 200 m.
Data: compute text of the Case B model (joint sets, c, phi, unit weight).
Output: <outdir>/kinetic_rows.json, one row per admissible mechanism and cell (scale R, position,
face dip and dip direction, H, unit, plane or wedge, joint set(s), analytical FS, trend, plunge).
The cell minima of these rows are data/screening/caseB_kinetic_screening.csv.

Usage
    set DDMGSO_CASE=model1s
    python scripts/kinetic_screening.py [compute.txt] [outdir]
"""
import os
import re
import sys
import json
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddmgso import problems as P                       # noqa: E402
from ddmgso.joints import KinematicSensor, load_joints, _angdiff   # noqa: E402

TXT = sys.argv[1] if len(sys.argv) > 1 else str(P.DATA / 'compute.txt')
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'results' / 'screening')
os.makedirs(OUT, exist_ok=True)
text = open(TXT, encoding='latin1').read()

# material data from the model (matid in the anisotropic functions is 1-based: soil<matid>)
soil = {}
for m in re.finditer(r'\n\t(soil\d+) = type: (\d+) ([^\n]*)', text):
    kv = dict(re.findall(r'(\w+): ([-\d.]+)', m.group(3)))
    soil[m.group(1)] = dict(type=int(m.group(2)), **{k: float(v) for k, v in kv.items()})
fn_of = {k: int(v['fnid']) for k, v in soil.items() if v['type'] == 13}
i = text.find('anisotropic strength functions:')
block = text[i:text.find('\n\n', i)]
sets_by_fn, cur = {}, None
for line in block.split('\n')[1:]:
    mm = re.match(r'\d+ num: \d+ id: (\d+)', line.strip())
    if mm:
        cur = int(mm.group(1)); sets_by_fn[cur] = []; continue
    mm = re.search(r'dip: ([-\d.]+) dipdir: ([-\d.]+) .*matid: (\d+)', line)
    if mm:
        js = soil[f'soil{mm.group(3)}']
        sets_by_fn[cur].append(dict(dip=float(mm.group(1)), dipdir=float(mm.group(2)), c=js['c'] * 1000.0,  # kPa
                                    phi=js['phi'], mat=f'soil{mm.group(3)}'))
UNIT = {'soil9': 'AA', 'soil16': 'FF', 'soil21': 'QQ'}
JS = {u: sets_by_fn[fn_of[u]] for u in fn_of}
GAM = {u: soil[u]['uw'] * 1000.0 for u in fn_of}       # kN/m3
print('joint data from the model:')
for u in JS:
    print(f'  {UNIT[u]} ({u}, gamma {GAM[u]:.1f} kN/m3):',
          ', '.join(f"{s['dip']:.0f}/{s['dipdir']:.0f} c={s['c']:.0f} phi={s['phi']:.0f}" for s in JS[u]))


def nvec(dip, dd):                       # upward unit normal of a plane
    d, a = np.radians(dip), np.radians(dd)
    return np.array([np.sin(d) * np.sin(a), np.sin(d) * np.cos(a), np.cos(d)])


def line_dir(v):                         # trend, plunge of a line (downward)
    v = v / np.linalg.norm(v)
    if v[2] > 0:
        v = -v
    return np.degrees(np.arctan2(v[0], v[1])) % 360, np.degrees(np.arcsin(-v[2]))


def ang(u, v):                           # angle between two lines (0..90)
    return np.arccos(np.clip(abs(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)), 0, 1))


def plane_fs(s, fdip, H, gam):
    p, f = np.radians(s['dip']), np.radians(fdip)
    if s['dip'] >= fdip - 1 or s['dip'] < 5:
        return np.nan
    A = H / np.sin(p)
    W = 0.5 * gam * H ** 2 * (1 / np.tan(p) - 1 / np.tan(f))
    return (s['c'] * A + W * np.cos(p) * np.tan(np.radians(s['phi']))) / (W * np.sin(p))


def wedge_fs(a, b, fdip, fdir, H, gam):
    """Hoek & Bray wedge, dry, horizontal upper slope. Returns (FS, trend, plunge) or nan if not a wedge."""
    na, nb = nvec(a['dip'], a['dipdir']), nvec(b['dip'], b['dipdir'])
    nf, ns = nvec(fdip, fdir), np.array([0, 0, 1.0])
    l5 = np.cross(na, nb)
    if np.linalg.norm(l5) < 1e-6:
        return np.nan, np.nan, np.nan
    tr, pl = line_dir(l5)
    d = _angdiff(tr, fdir)
    if d >= 90:
        return np.nan, tr, pl
    app = np.degrees(np.arctan(np.tan(np.radians(fdip)) * np.cos(np.radians(d))))
    if not (2 < pl < app):                                   # line of intersection must daylight in the face
        return np.nan, tr, pl
    l1, l2, l3, l4 = np.cross(na, nf), np.cross(nb, nf), np.cross(na, ns), np.cross(nb, ns)
    t24, t45, t13, t35 = ang(l2, l4), ang(l4, l5), ang(l1, l3), ang(l3, l5)
    t2na, t1nb = ang(l2, na), ang(l1, nb)
    tnn = np.arccos(np.clip(np.dot(na, nb), -1, 1))          # angle between the (upward) normals, may exceed 90 deg
    psa, psb, ps5 = np.radians(a['dip']), np.radians(b['dip']), np.radians(pl)
    X = np.sin(t24) / (np.sin(t45) * np.cos(t2na))
    Y = np.sin(t13) / (np.sin(t35) * np.cos(t1nb))
    A = (np.cos(psa) - np.cos(psb) * np.cos(tnn)) / (np.sin(ps5) * np.sin(tnn) ** 2)
    B = (np.cos(psb) - np.cos(psa) * np.cos(tnn)) / (np.sin(ps5) * np.sin(tnn) ** 2)
    if A <= 0 or B <= 0:                                     # contact lost on one plane -> plane sliding, not a wedge
        return np.nan, tr, pl
    fs = 3.0 / (gam * H) * (a['c'] * X + b['c'] * Y) + A * np.tan(np.radians(a['phi'])) + B * np.tan(np.radians(b['phi']))
    return fs, tr, pl


# face map
idx = P.load_index()
K = KinematicSensor(idx, load_joints(P.DATA / 'aniso_joints.json'))
names = [str(n) for n in idx.material_names]
g = np.array(idx.ground, float)
ok = np.isfinite(g)
k = int(round(60 / idx.h))
gs = np.where(ok, uniform_filter(np.where(ok, g, 0), k) / np.maximum(uniform_filter(ok.astype(float), k), 1e-9), np.nan)
FACE_MIN = 25.0                          # overall face dip that counts as pit wall
step = 4
rows = []
for R in (50.0, 100.0, 200.0):
    r = int(round(R / idx.h))
    relief = maximum_filter(np.nan_to_num(gs, nan=-1e9), size=2 * r + 1) - minimum_filter(np.nan_to_num(gs, nan=1e9), size=2 * r + 1)
    for iy in range(0, idx.ny, step):
        for ix in range(0, idx.nx, step):
            fd, fr = K.face_dip[iy, ix], K.face_dir[iy, ix]
            if not np.isfinite(fd) or fd < FACE_MIN:
                continue
            x, y = idx.x0 + ix * idx.h, idx.y0 + iy * idx.h
            mi = idx.material_at(x, y, g[iy, ix] - 40) if np.isfinite(g[iy, ix]) else None
            if mi is None or names[mi] not in JS:
                continue
            u = names[mi]; H = float(np.clip(relief[iy, ix], 10, 500)); gam = GAM[u]; js = JS[u]
            for s in js:                                     # plane sliding
                if _angdiff(s['dipdir'], fr) <= 20:
                    f = plane_fs(s, fd, H, gam)
                    if np.isfinite(f):
                        rows.append(dict(R=R, x=x, y=y, fdip=fd, fdir=fr, H=H, unit=UNIT[u], kind='plane',
                                         mech=f"{s['dip']:.0f}/{s['dipdir']:.0f}", fs=float(f), trend=s['dipdir'], plunge=s['dip']))
            for a in range(len(js)):                         # wedges
                for b in range(a + 1, len(js)):
                    f, tr, pl = wedge_fs(js[a], js[b], fd, fr, H, gam)
                    if np.isfinite(f):
                        rows.append(dict(R=R, x=x, y=y, fdip=fd, fdir=fr, H=H, unit=UNIT[u], kind='wedge',
                                         mech=f"{js[a]['dip']:.0f}/{js[a]['dipdir']:.0f}+{js[b]['dip']:.0f}/{js[b]['dipdir']:.0f}",
                                         fs=float(f), trend=float(tr), plunge=float(pl)))
json.dump(rows, open(f'{OUT}/kinetic_rows.json', 'w'))
print('rows', len(rows))
