"""Run one method of either code version on a synthetic terrain with a substitute solver.

Usage: python run_case.py <package root> <package name> <method> <budget> <seed> <out.jsonl> [family]
The run log (every proposal with its kind, decision vector and value) is written to out.jsonl,
so that two code versions can be compared proposal by proposal.
"""
import sys
from pathlib import Path

import numpy as np

root, pkg, method, budget, seed, out = sys.argv[1:7]
family_kind = sys.argv[7] if len(sys.argv) > 7 else 'roi'
sys.path.insert(0, root)
import importlib  # noqa: E402

P = importlib.import_module(f'{pkg}.problems')
fams = importlib.import_module(f'{pkg}.families')
harness = importlib.import_module(f'{pkg}.harness')


class SyntheticIndex:
    """Ground grid of an inclined, undulating slope (h = 10 m) with the attributes used by the code."""

    def __init__(self):
        self.h = 10.0
        self.x0, self.y0 = -2400.0, -2300.0
        self.nx, self.ny = 451, 461
        x = self.x0 + self.h * np.arange(self.nx)
        y = self.y0 + self.h * np.arange(self.ny)
        X, Y = np.meshgrid(x, y)
        self.ground = 2100.0 - 0.45 * (X + 1750.0) + 30.0 * np.sin(Y / 200.0) + 15.0 * np.cos(X / 90.0)

    def ground_at(self, x, y):
        fx = (np.asarray(x) - self.x0) / self.h
        fy = (np.asarray(y) - self.y0) / self.h
        ix = np.clip(np.floor(fx).astype(int), 0, self.nx - 2)
        iy = np.clip(np.floor(fy).astype(int), 0, self.ny - 2)
        tx, ty = fx - ix, fy - iy
        g = self.ground
        z = ((1 - tx) * (1 - ty) * g[iy, ix] + tx * (1 - ty) * g[iy, ix + 1]
             + (1 - tx) * ty * g[iy + 1, ix] + tx * ty * g[iy + 1, ix + 1])
        out = (fx < 0) | (fy < 0) | (fx > self.nx - 1) | (fy > self.ny - 1)
        return np.where(out, np.nan, z)


IDX = SyntheticIndex()
P.load_index = lambda: IDX


class SubstituteSolver:
    """Deterministic stand-in for Slide3: a smooth function of the depth distribution with
    rejections for very deep masses (no physical meaning; used only to compare code versions)."""
    name = 'substitute'

    def evaluate_batch(self, meshes):
        out = []
        for V, F in meshes:
            d = IDX.ground_at(V[:, 0], V[:, 1]) - V[:, 2]
            d = d[np.isfinite(d) & (d > 0)]
            if d.size == 0 or d.max() > 220:
                out.append(None)
                continue
            out.append(round(1.0 + abs(d.max() - 90.0) / 120.0 + 0.002 * d.std() + 0.0005 * d.size ** 0.5, 5))
        return out


if family_kind == 'roi':
    fam = fams.PrefilteredFamily(P.nurbs11(IDX), IDX)
elif family_kind == 'full':
    fam = fams.PrefilteredFamily(P.nurbs11_full(IDX), IDX)
else:   # LR4 on a fixed admissible search surface
    base = P.nurbs11(IDX)
    u0 = None
    for k in range(5000):
        u = importlib.import_module(f'{pkg}.core').rd_point(k, 11) if pkg == 'ddmgso' else \
            importlib.import_module(f'{pkg}.core').rd_point(k, 11)
        try:
            fams.PrefilteredFamily(base, IDX).generate(u)
            V, F = base.generate(u)
            if SubstituteSolver().evaluate_batch([(V, F)])[0] is not None:
                u0 = u
                break
        except Exception:
            continue
    fam = fams.PrefilteredFamily(fams.NurbsMultiDisplace(base, u0), IDX)

log_dir = Path(out).parent / ('logs_' + Path(out).stem)
r = harness.run_one(method, fam, SubstituteSolver(), int(budget), int(seed), log_dir)
(log_dir / f'{method}_seed{int(seed):03d}.jsonl').replace(out)
print(method, 'best', r['best_fs'], 'calls', r['solver_calls'], 'proposals', r['proposals'], 'stop', r['stop'])
