"""Geometric column screening of candidate slip surfaces (no limit-equilibrium computation).

The screening reproduces the column checks that Slide3 applies before or during an
analysis, so that clearly inadmissible surfaces are rejected without a solver call:

  * the slip surface is rasterised on a column grid (``columnsx`` columns across the
    plan extent of the surface); a column is active where the surface lies below the
    ground;
  * at least ``min_columns`` active columns;
  * the sliding mass is closed: active columns on the edge of the surface footprint
    with a depth above ``daylight_tol`` may not exceed 2 % of the active columns;
  * the maximum depth of the sliding mass is not below the minimum-depth filter of
    the model (Slide3 error -115);
  * at most ``max_steep_columns`` columns have a base inclination above
    ``max_base_angle_deg`` (Slide3 error -413).

A surface that fails a check raises ``SurfaceRejected``; the evaluation layer then
returns +inf without charging an evaluation. The screening is a filter, not an
admissibility test: the Spencer FS is always computed by Slide3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


class SurfaceRejected(ValueError):
    """Geometric rejection of a candidate surface (no solver call)."""


@dataclass
class ScreeningSettings:
    columnsx: int = 50                  # columns across the plan extent of the surface
    min_depth: Optional[float] = 50.0   # minimum-depth filter of the model (m)
    max_base_angle_deg: float = 80.0    # base inclination limit of the model
    max_steep_columns: int = 4          # columns allowed above the base inclination limit
    min_columns: int = 30
    daylight_tol: float = 6.0           # m; tolerance of the plan-grid ground interpolation on benches


def rasterize(V: np.ndarray, F: np.ndarray, xs: np.ndarray, ys: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest intersection elevation and upward triangle normal of vertical lines
    through the grid points (xs, ys)."""
    nx, ny = xs.size, ys.size
    zb = np.full((ny, nx), np.inf)
    nrm = np.zeros((ny, nx, 3))
    dx = xs[1] - xs[0] if nx > 1 else 1.0
    dy = ys[1] - ys[0] if ny > 1 else 1.0
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = np.cross(B - A, C - A)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-300
    N[N[:, 2] < 0] *= -1.0
    det = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    i0 = np.ceil((np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0]) - xs[0]) / dx).astype(int)
    i1 = np.floor((np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0]) - xs[0]) / dx).astype(int)
    j0 = np.ceil((np.minimum(np.minimum(A[:, 1], B[:, 1]), C[:, 1]) - ys[0]) / dy).astype(int)
    j1 = np.floor((np.maximum(np.maximum(A[:, 1], B[:, 1]), C[:, 1]) - ys[0]) / dy).astype(int)
    for t in np.nonzero((np.abs(det) > 1e-12) & (i1 >= i0) & (j1 >= j0) &
                        (i1 >= 0) & (j1 >= 0) & (i0 < nx) & (j0 < ny))[0]:
        ii = np.arange(max(i0[t], 0), min(i1[t], nx - 1) + 1)
        jj = np.arange(max(j0[t], 0), min(j1[t], ny - 1) + 1)
        PX, PY = np.meshgrid(xs[ii], ys[jj])
        l1 = ((B[t, 1] - C[t, 1]) * (PX - C[t, 0]) + (C[t, 0] - B[t, 0]) * (PY - C[t, 1])) / det[t]
        l2 = ((C[t, 1] - A[t, 1]) * (PX - C[t, 0]) + (A[t, 0] - C[t, 0]) * (PY - C[t, 1])) / det[t]
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-12) & (l2 >= -1e-12) & (l3 >= -1e-12)
        if not inside.any():
            continue
        z = l1 * A[t, 2] + l2 * B[t, 2] + l3 * C[t, 2]
        sub = zb[np.ix_(jj, ii)]
        upd = inside & (z < sub)
        if upd.any():
            sub[upd] = z[upd]
            zb[np.ix_(jj, ii)] = sub
            nsub = nrm[np.ix_(jj, ii)]
            nsub[upd] = N[t]
            nrm[np.ix_(jj, ii)] = nsub
    return zb, nrm


def screen_surface(V: np.ndarray, F: np.ndarray, index, settings: ScreeningSettings = ScreeningSettings()) -> None:
    """Apply the column checks to the triangulated surface (V, F); raise
    SurfaceRejected if one of them fails."""
    lo, hi = V[:, :2].min(axis=0), V[:, :2].max(axis=0)
    w = (hi[0] - lo[0]) / settings.columnsx
    if w <= 0:
        raise SurfaceRejected('degenerate plan extent')
    xs = lo[0] + w * (np.arange(settings.columnsx) + 0.5)
    ny = max(1, int(np.ceil((hi[1] - lo[1]) / w)))
    ys = lo[1] + w * (np.arange(ny) + 0.5)
    zb, nrm = rasterize(V, F, xs, ys)
    X, Y = np.meshgrid(xs, ys)
    zg = index.ground_at(X, Y)
    act = np.isfinite(zb) & np.isfinite(zg) & (zg - zb > 1e-3)
    if act.sum() < settings.min_columns:
        raise SurfaceRejected('too few active columns')
    # closed sliding mass: active columns may not reach the edge of the surface footprint
    footprint = np.isfinite(zb)
    edge = footprint & ~(np.roll(footprint, 1, 0) & np.roll(footprint, -1, 0) &
                         np.roll(footprint, 1, 1) & np.roll(footprint, -1, 1))
    edge[0, :] |= footprint[0, :]; edge[-1, :] |= footprint[-1, :]
    edge[:, 0] |= footprint[:, 0]; edge[:, -1] |= footprint[:, -1]
    depth_grid = np.where(act, zg - zb, 0.0)
    open_edge = act & edge & (depth_grid > settings.daylight_tol)
    if open_edge.sum() > 0.02 * act.sum():
        raise SurfaceRejected('slip surface does not daylight (mass not closed)')
    depth = (zg - zb)[act]
    if settings.min_depth is not None and depth.max() < settings.min_depth:
        raise SurfaceRejected('maximum depth below minimum depth filter')
    n = nrm[act]
    base_angle = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))
    if (base_angle > settings.max_base_angle_deg).sum() > settings.max_steep_columns:
        raise SurfaceRejected('too many columns with base angle above limit')
