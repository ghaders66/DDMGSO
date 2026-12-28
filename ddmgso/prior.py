"""Solver-free priors that rank candidate surfaces before any evaluation.

SlopePrior    depth-weighted mean ground slope under the buried part of the surface
JointPrior    alignment of the slip base with the weak joint sets of the model
KineticPrior  simplified kinetic estimate with the joint and base-material strengths

The slope prior follows the physical idea that steep ground above a deep part of
the slip surface means large driving forces, i.e. a likely low FS:

    score(u) = depth-weighted mean ground slope (degrees) under the part of the
               surface that lies below the ground

Steep ground above a deep part of the slip surface means large driving
forces, i.e. a likely low FS. Candidates that are geometrically invalid, or
whose maximum depth is below the model's minimum-depth filter, score -inf.
The priors use only the terrain, the geometry of the family and the strength data
of the model; they use no FS values and cost no solver call.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .screening import SurfaceRejected


class SlopePrior:
    def __init__(self, family, index, min_depth: Optional[float] = -1.0):
        if min_depth == -1.0:                       # default: the model's minimum-depth filter
            from .problems import MIN_DEPTH
            min_depth = MIN_DEPTH
        self.family = family
        self.index = index
        self.min_depth = min_depth
        g = index.ground
        gy, gx = np.gradient(g, index.h)
        self.slope = np.degrees(np.arctan(np.hypot(gx, gy)))       # degrees, nan outside

    def _slope_at(self, x, y):
        ix = np.clip(np.rint((x - self.index.x0) / self.index.h).astype(int), 0, self.index.nx - 1)
        iy = np.clip(np.rint((y - self.index.y0) / self.index.h).astype(int), 0, self.index.ny - 1)
        return self.slope[iy, ix]

    def score_one(self, u: np.ndarray) -> float:
        try:
            V, F = self.family.generate(np.clip(u, 0.0, 1.0))
        except SurfaceRejected:
            return -np.inf
        C = V[F].mean(axis=1)
        zg = self.index.ground_at(C[:, 0], C[:, 1])
        depth = zg - C[:, 2]
        ok = np.isfinite(depth) & (depth > 0)
        if not ok.any():
            return -np.inf
        if self.min_depth is not None and depth[ok].max() < self.min_depth:
            return -np.inf
        sl = self._slope_at(C[ok, 0], C[ok, 1])
        w = depth[ok]
        good = np.isfinite(sl)
        if not good.any():
            return -np.inf
        return float((w[good] * sl[good]).sum() / w[good].sum())

    def __call__(self, U: np.ndarray) -> np.ndarray:
        return np.array([self.score_one(u) for u in np.atleast_2d(U)])


class JointPrior:
    """Joint-alignment prior for anisotropic rock models: the score of joints.JointSensor
    (the share of the slip base that runs along weak planes with a driving dip), with the
    slope prior as a small tie-break. Inadmissible candidates score -inf."""

    def __init__(self, family, index, joints_file=None, slope_weight: float = 0.002):
        from .joints import JointSensor, load_joints
        from .problems import DATA
        self.slope = SlopePrior(family, index)
        self.family, self.slope_weight = family, slope_weight
        self.sensor = JointSensor(index, load_joints(joints_file or DATA / 'aniso_joints.json'))

    def score_one(self, u: np.ndarray) -> float:
        s = self.slope.score_one(u)
        if not np.isfinite(s):
            return -np.inf
        V, F = self.family.generate(np.clip(u, 0.0, 1.0))
        return self.sensor.score(V, F) + self.slope_weight * s

    def __call__(self, U: np.ndarray) -> np.ndarray:
        return np.array([self.score_one(u) for u in np.atleast_2d(U)])


class KineticPrior:
    """Kinetic prior for anisotropic rock models: a simplified 3D estimate on the candidate
    surface with the joint c, phi and A/B ranges and the base-material strength of the model
    (kinetic.KineticEstimator). Score = -log(FS_est) + small slope tie-break. With
    nonlinear_hb=True the Hoek-Brown base strength is linearised at the local stress level
    (kinetic II)."""

    def __init__(self, family, index, materials_file=None, slope_weight: float = 0.002, nonlinear_hb: bool = False):
        from .kinetic import KineticEstimator
        from .problems import DATA
        self.slope = SlopePrior(family, index)
        self.family, self.slope_weight = family, slope_weight
        text = open(materials_file or DATA / 'kinetic_materials.txt', encoding='latin1').read()
        self.est = KineticEstimator(index, text, nonlinear_hb=nonlinear_hb)

    def score_one(self, u: np.ndarray) -> float:
        s = self.slope.score_one(u)
        if not np.isfinite(s):
            return -np.inf
        V, F = self.family.generate(np.clip(u, 0.0, 1.0))
        f = self.est.fs(V, F)
        if not np.isfinite(f) or f <= 0:
            return -np.inf
        return -float(np.log(f)) + self.slope_weight * s

    def __call__(self, U: np.ndarray) -> np.ndarray:
        return np.array([self.score_one(u) for u in np.atleast_2d(U)])
