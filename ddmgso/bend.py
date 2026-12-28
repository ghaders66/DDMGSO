"""Surface bend (kink) measure and a bend-limited family wrapper (geometry only, no solver call).

bend_profile(V, F, index, cell): the part of the surface below the ground is binned into square plan cells
(side `cell`, ~ column size); each cell gets the area-weighted mean base normal. The bend between two
neighbouring cells (8-neighbourhood) is the angle between their normals. Returns the maximum bend over all
neighbouring pairs of well-filled cells (>= 30 % of the cell area), in degrees, and the same over pairs
2 and 3 cells apart (bend accumulated over 2-3 columns).
BendLimitedFamily(inner, index, max_bend): rejects surfaces whose bend exceeds max_bend (degrees),
as a free geometric rejection, like Slide3's SAO concavity limit (whose exact definition is not public).
"""
from __future__ import annotations

import numpy as np

from .families import Family
from .screening import SurfaceRejected


def bend_profile(V, F, index, cell: float = 10.0):
    T = V[F]
    c = T.mean(axis=1)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    A = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2 * A, 1e-12)[:, None]
    n[n[:, 2] < 0] *= -1
    zg = index.ground_at(c[:, 0], c[:, 1])
    k = np.isfinite(zg) & (zg - c[:, 2] > 0.5)
    if k.sum() < 10:
        return dict(bend1=np.nan, bend2=np.nan, bend3=np.nan)
    c, n, A = c[k], n[k], A[k]
    ix = np.floor(c[:, 0] / cell).astype(np.int64)
    iy = np.floor(c[:, 1] / cell).astype(np.int64)
    ix -= ix.min(); iy -= iy.min()
    nx, ny = ix.max() + 1, iy.max() + 1
    S = np.zeros((ny, nx, 3)); W = np.zeros((ny, nx)); P = np.zeros((ny, nx))
    np.add.at(S, (iy, ix), n * A[:, None])
    np.add.at(W, (iy, ix), A)
    np.add.at(P, (iy, ix), A * n[:, 2])            # plan area of the base inside the cell
    ok = P >= 0.3 * cell * cell
    N = S / np.maximum(np.linalg.norm(S, axis=2, keepdims=True), 1e-12)
    out = {}
    pad = 3
    Np = np.zeros((ny + 2 * pad, nx + 2 * pad, 3)); Np[pad:pad + ny, pad:pad + nx] = N
    Op = np.zeros((ny + 2 * pad, nx + 2 * pad), bool); Op[pad:pad + ny, pad:pad + nx] = ok
    yy, xx = np.nonzero(ok)
    for lag in (1, 2, 3):
        best = 0.0
        for dy, dx in ((0, lag), (lag, 0), (lag, lag), (lag, -lag)):
            y2, x2 = yy + pad + dy, xx + pad + dx
            m = Op[y2, x2]
            if not m.any():
                continue
            d = (N[yy[m], xx[m]] * Np[y2[m], x2[m]]).sum(axis=1)
            best = max(best, float(np.degrees(np.arccos(np.clip(d, -1, 1))).max()))
        out[f'bend{lag}'] = best
    return out


class BendLimitedFamily(Family):
    def __init__(self, inner: Family, index, max_bend: float, cell: float = 10.0):
        self.inner, self.index, self.max_bend, self.cell = inner, index, float(max_bend), cell

    @property
    def dim(self) -> int:
        return self.inner.dim

    def to_physical(self, u):
        return self.inner.to_physical(u)

    def generate(self, u):
        V, F = self.inner.generate(u)
        b = bend_profile(V, F, self.index, self.cell)['bend1']
        if np.isfinite(b) and b > self.max_bend:
            raise SurfaceRejected(f'bend {b:.1f} deg > {self.max_bend:g}')
        return V, F

    def spec(self):
        s = dict(self.inner.spec()); s['max_bend'] = self.max_bend; s['bend_cell'] = self.cell
        return s

    def __getattr__(self, name):                       # delegate anything else (lower, upper, name, ...)
        return getattr(self.inner, name)
