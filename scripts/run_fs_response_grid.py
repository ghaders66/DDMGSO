"""FS response grid around a refined critical surface, computed with the Slide3 engine.

Two physically meaningful parameters are applied to the best refined surface (all other shape fixed):
  lambda : depth factor. Every point keeps its plan position and its depth below ground is multiplied by lambda
           (0.6 = 40 % shallower sliding mass, 1.4 = 40 % deeper). Daylight lines stay where they are.
  s      : shift along strike (m). The whole surface is moved horizontally along the slope (perpendicular to the
           dip direction of its best-fit plane) and re-draped, i.e. every point keeps its depth below the new ground.
Grid n x n (default 21 x 21 = 441 surfaces), evaluated from the centre outwards, in batches of 24, resumable.
The centre point (lambda = 1, s = 0) must reproduce the refined FS: this is checked and reported.

Usage
    python scripts/run_fs_response_grid.py ex4 [n] [smax]      (Case A)
    python scripts/run_fs_response_grid.py m1s [n] [smax]      (Case B)
Inputs: data/run_inputs/<base file> and the study folder of the LR4 runs in results/.
Results: results/fs_landscape_<case>/grid.json and meta.json; batches in slide3_batches/fs_landscape_<case>/
"""
import json
import os
import sys
import time
from pathlib import Path

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'ex4'
os.environ['DDMGSO_CASE'] = 'model1s' if MODEL == 'm1s' else 'ex4'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 21
SMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
LAM = (0.6, 1.4)
BATCH = 24

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ddmgso import problems as P                                           # noqa: E402
from ddmgso.evaluators import SolverUnavailable                            # noqa: E402
from ddmgso.families import NurbsMultiDisplace, _check_mesh                # noqa: E402
from ddmgso.screening import SurfaceRejected                               # noqa: E402
from ddmgso.slide3.engine import Slide3EngineSolver                        # noqa: E402

SOURCE = P.SOURCE
RES = HERE / 'results'
CFG = {'ex4': ('base_core_exp_B600.json', 'slide3_refine_base_core_exp_B600_multi_B1000', 2),
       'm1s': ('base_best5_m1s.json', 'slide3_refine_base_best5_m1s_multi_B1000', 2)}
base_file, ref_folder, seed = CFG[MODEL]
OUT = RES / f'fs_landscape_{MODEL}'
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)
    with open(OUT / 'run.log', 'a', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


idx = P.load_index()
g = idx.ground_at
base = json.loads((HERE / 'data' / 'run_inputs' / base_file).read_text())[str(seed)]
ref = [r for r in json.loads((RES / ref_folder / 'study.json').read_text()) if int(r['seed']) == seed][0]
fam = NurbsMultiDisplace(P.nurbs11(idx), base['u'])
V0, F0 = fam.generate(np.array(ref['best_u']))
D0 = g(V0[:, 0], V0[:, 1]) - V0[:, 2]                     # depth below ground of every vertex

# dip direction of the best-fit plane through the buried part; strike is perpendicular to it
m = D0 > 1.0
A = np.c_[V0[m, 0], V0[m, 1], np.ones(m.sum())]
a, b, _ = np.linalg.lstsq(A, V0[m, 2], rcond=None)[0]
dip_dir = -np.array([a, b]) / np.hypot(a, b)               # horizontal direction of steepest descent
strike = np.array([-dip_dir[1], dip_dir[0]])
dip = float(np.degrees(np.arctan(np.hypot(a, b))))
azi = float((np.degrees(np.arctan2(dip_dir[0], dip_dir[1]))) % 360)


def surface(lam, s):
    xy = V0[:, :2] + s * strike
    gz = g(xy[:, 0], xy[:, 1])
    if np.any(np.isnan(gz)):
        raise SurfaceRejected('moved outside the model')
    V = np.c_[xy, gz - lam * D0]
    _check_mesh(V, F0, g, True)
    return V, F0


lams = np.linspace(*LAM, N)
ss = np.linspace(-SMAX, SMAX, N)
meta = {'model': MODEL, 'seed': seed, 'refined_fs': ref['best_fs'], 'base_fs': base['fs'], 'n': N,
        'lambda': lams.tolist(), 's': ss.tolist(), 'strike_xy': strike.tolist(), 'dip_dir_xy': dip_dir.tolist(),
        'plane_dip_deg': dip, 'dip_direction_deg': azi, 'source': str(SOURCE)}
(OUT / 'meta.json').write_text(json.dumps(meta, indent=1))

gp = OUT / 'grid.json'
grid = json.loads(gp.read_text()) if gp.exists() and not os.environ.get('GRID_DRY_RUN') else {}
cells = sorted(((i, j) for i in range(N) for j in range(N)),
               key=lambda ij: ((ij[0] - N // 2) ** 2 + (ij[1] - N // 2) ** 2, ij))
todo = []
for i, j in cells:
    key = f'{i},{j}'
    if key in grid:
        continue
    try:
        todo.append((key, surface(lams[i], ss[j])))
    except SurfaceRejected as e:
        grid[key] = {'lam': float(lams[i]), 's': float(ss[j]), 'fs': None, 'status': f'geometry: {e}'}
if not os.environ.get('GRID_DRY_RUN'):
    gp.write_text(json.dumps(grid))
log(f'{MODEL}: {N}x{N} grid, {len(todo)} surfaces to compute, plane dip {dip:.1f} deg towards {azi:.0f} deg')

if os.environ.get('GRID_DRY_RUN'):
    sys.exit(0)
solver = Slide3EngineSolver(HERE / 'slide3_batches' / f'fs_landscape_{MODEL}', SOURCE, {'family': 'fs_landscape'})
t0 = time.time()
for k in range(0, len(todo), BATCH):
    chunk = todo[k:k + BATCH]
    while True:
        try:
            fs = solver.evaluate_batch([m for _, m in chunk])
            break
        except SolverUnavailable as e:
            log(f'Slide3 unavailable ({e}) - check VPN/licence, retry in 2 min')
            time.sleep(120)
    for (key, _), f in zip(chunk, fs):
        i, j = map(int, key.split(','))
        grid[key] = {'lam': float(lams[i]), 's': float(ss[j]), 'fs': None if f is None else float(f),
                     'status': 'ok' if f is not None else 'solver rejected'}
    gp.write_text(json.dumps(grid))
    done = min(k + BATCH, len(todo))
    eta = (time.time() - t0) / done * (len(todo) - done) / 60
    log(f'{done}/{len(todo)} surfaces, about {eta:.0f} min left')

c = grid.get(f'{N // 2},{N // 2}', {}).get('fs')
ok = [v['fs'] for v in grid.values() if v['fs'] is not None]
log(f'DONE {MODEL}: centre FS {c} (refined surface {ref["best_fs"]}; must match), '
    f'{len(ok)}/{N * N} valid, min {min(ok) if ok else None}')
