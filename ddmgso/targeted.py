"""Slope-targeted deterministic candidate pool for whole-model search.

A plain QMC pool over the 11 NURBS parameters wastes most points: A and B are
drawn independently over the whole pit, so the A-B axis rarely spans a steep
slope and the surface is rejected or gives a high FS.  Here only the way the
end points (A, B) are drawn changes; all other parameters keep their QMC value.

For pool point k (QMC vector q in [0,1]^11, deterministic):
  * the mass centre M is drawn by inverse CDF from the map  w = slope^p  (slope
    of the ground smoothed over `smooth_m`, so benches do not dominate; cells
    flatter than `min_slope` get zero weight)            <- q[0], q[1]
  * the axis direction is the local fall line at M (smoothed gradient), turned
    by an angle in [-max_turn, +max_turn]                <- q[2]
  * the axis length L in [L_min, L_max]                  <- q[3]
  * gamma (floor level) = lower end-point ground - depth, depth in rel_gamma <- q[10]
  * A = M - L/2 d,  B = M + L/2 d   (then mapped back to u; points outside the
    box are clipped by dropping the candidate)
No FS value and no solver call is used. The idea of weighting candidates by the
terrain slope is shared with the Intelligent Search of Slide3; the formulation
here is independent.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from .core import qmc_point


class SlopeTargetedPool:
    def __init__(self, family, index, smooth_m=60.0, p=2.0, min_slope=15.0,
                 max_turn_deg=35.0, L_range=(250.0, 1400.0), ab_dims=(0, 1, 2, 3),
                 rel_gamma=(-60.0, 250.0), gamma_dim=10):
        self.fam, self.idx = getattr(family, 'inner', family), index
        self.ab = ab_dims
        g = np.array(index.ground, float)
        valid = np.isfinite(g)
        k = max(1, int(round(smooth_m / index.h)))
        gf = np.where(valid, g, 0.0)
        num = uniform_filter(gf, k, mode='nearest')
        den = uniform_filter(valid.astype(float), k, mode='nearest')
        gs = np.where(valid & (den > 0.5), num / np.maximum(den, 1e-9), np.nan)
        gy, gx = np.gradient(gs, index.h)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        w = np.where(np.isfinite(slope) & (slope >= min_slope), slope ** p, 0.0)
        self.gx, self.gy, self.slope = gx, gy, slope
        self.w = w
        row = w.sum(axis=1)
        self.row_cdf = np.cumsum(row) / row.sum()
        self.col_cdf = np.cumsum(w, axis=1) / np.maximum(row[:, None], 1e-300)
        self.max_turn = np.radians(max_turn_deg)
        self.L_range = L_range
        self.rel_gamma, self.gdim = rel_gamma, gamma_dim
        self.lo = np.asarray(self.fam.lower, float)
        self.hi = np.asarray(self.fam.upper, float)

    def _cell(self, a, b):
        iy = int(np.searchsorted(self.row_cdf, a, side='right'))
        iy = min(iy, len(self.row_cdf) - 1)
        ix = int(np.searchsorted(self.col_cdf[iy], b, side='right'))
        ix = min(ix, self.col_cdf.shape[1] - 1)
        return iy, ix

    def point(self, q):
        q = np.asarray(q, float)
        iy, ix = self._cell(q[0], q[1])
        h = self.idx.h
        mx, my = self.idx.x0 + ix * h, self.idx.y0 + iy * h
        gx, gy = self.gx[iy, ix], self.gy[iy, ix]
        n = np.hypot(gx, gy)
        if not np.isfinite(n) or n == 0:
            return None
        th = np.arctan2(-gy, -gx) + (2 * q[2] - 1) * self.max_turn       # fall line +- turn
        L = self.L_range[0] + q[3] * (self.L_range[1] - self.L_range[0])
        d = np.array([np.cos(th), np.sin(th)])
        A = np.array([mx, my]) - 0.5 * L * d
        B = np.array([mx, my]) + 0.5 * L * d
        X = self.lo + q * (self.hi - self.lo)
        X[self.ab[0]], X[self.ab[1]], X[self.ab[2]], X[self.ab[3]] = A[0], A[1], B[0], B[1]
        if self.rel_gamma is not None:                   # floor level relative to the lower end point
            za, zb = self.idx.ground_at(np.array([A[0], B[0]]), np.array([A[1], B[1]]))
            if not (np.isfinite(za) and np.isfinite(zb)):
                return None
            r0, r1 = self.rel_gamma
            X[self.gdim] = min(za, zb) - (r0 + q[self.gdim] * (r1 - r0))
        u = (X - self.lo) / (self.hi - self.lo)
        if np.any(u < 0) or np.any(u > 1):
            return None
        return u

    def pool(self, seed, n, D, start=0):
        """Deterministic pool of n points (QMC index seed*100000 + start + i); None-points dropped."""
        out = []
        for i in range(n):
            u = self.point(qmc_point(seed * 100_000 + start + i, D))
            if u is not None:
                out.append(u)
        return np.array(out)
