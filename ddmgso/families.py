"""Slip-surface families: decision vector in the unit cube -> triangulated surface.

Every family maps u in [0, 1]^D to physical parameters, builds a triangulated
surface and applies inexpensive geometric checks. An inadmissible geometry raises
``SurfaceRejected``; the optimizer then receives +inf without a solver call.

Nurbs11             eleven-parameter NURBS family of Ma et al. (2023, Int. J. Geomech.
                    23(8), 04023114): exponential surface with boundary conditions,
                    11 x 11 control net, edge weights 0.1, quadratic in both directions.
                    Used for the global search.
PrefilteredFamily   wrapper that adds the geometric column screening (``screening.py``).
NurbsDisplaceRefine one displacement field added to the exact search surface.
NurbsMultiDisplace  LR4: coarse and fine displacement fields on the exact search surface;
                    u = 0.5 reproduces the search surface.
"""
from __future__ import annotations

import collections
from typing import Dict, Sequence, Tuple

import numpy as np

from .meshio import grid_triangles, triangle_normals
from .screening import ScreeningSettings, SurfaceRejected, screen_surface

class Family:
    name: str = 'family'
    names: Sequence[str] = ()
    lower: np.ndarray
    upper: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.lower)

    def to_physical(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.dim,) or not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u > 1):
            raise ValueError(f'Require normalised vector in [0,1]^{self.dim}')
        return self.lower + u * (self.upper - self.lower)

    def generate(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def spec(self) -> Dict:
        return {'family': self.name, 'parameters': list(self.names),
                'lower': self.lower.tolist(), 'upper': self.upper.tolist()}


def _check_mesh(V: np.ndarray, F: np.ndarray, ground=None, require_daylight=True, tol: float = 6.0) -> None:
    n = triangle_normals(V, F)
    area = np.linalg.norm(n, axis=1)
    if np.any(area < 1e-8):
        raise SurfaceRejected('degenerate triangle')
    if ground is not None and require_daylight:
        edges = collections.Counter(tuple(sorted((int(a), int(b))))
                                    for tri in F for a, b in zip(tri, np.roll(tri, -1)))
        bnd = np.array(sorted({i for e, k in edges.items() if k == 1 for i in e}))
        zg = ground(V[bnd, 0], V[bnd, 1])
        if np.any(np.isnan(zg)):
            raise SurfaceRejected('surface boundary outside the model')
        if np.any(V[bnd, 2] < zg - tol):
            raise SurfaceRejected('surface boundary below ground (mass not closed)')


# Eleven-parameter NURBS family (global search)

CONTROL_UV = np.array([-1.1, -1.0, -0.9, -0.8, -0.5, 0.0, 0.5, 0.8, 0.9, 1.0, 1.1])


def _bspline_basis(knots: np.ndarray, degree: int, t: np.ndarray, n_ctrl: int) -> np.ndarray:
    """Cox-de Boor basis matrix B[len(t), n_ctrl] for a clamped knot vector."""
    t = np.clip(t, knots[degree], knots[-degree - 1] - 1e-12)
    B = np.zeros((t.size, len(knots) - 1))
    for i in range(len(knots) - 1):
        B[:, i] = (t >= knots[i]) & (t < knots[i + 1])
    for p in range(1, degree + 1):
        Bn = np.zeros((t.size, len(knots) - 1 - p))
        for i in range(len(knots) - 1 - p):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            term = np.zeros(t.size)
            if d1 > 0:
                term += (t - knots[i]) / d1 * B[:, i]
            if d2 > 0:
                term += (knots[i + p + 1] - t) / d2 * B[:, i + 1]
            Bn[:, i] = term
        B = Bn
    return B[:, :n_ctrl]


def _clamped_uniform(n_ctrl: int, degree: int) -> np.ndarray:
    inner = np.linspace(0, 1, n_ctrl - degree + 1)[1:-1]
    return np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])


class Nurbs11(Family):
    """X = {Ax, Ay, Bx, By, w, dz, alpha_u, alpha_v, beta_u, beta_v, gamma}."""
    name = 'nurbs_11_ma2023'
    names = ('Ax', 'Ay', 'Bx', 'By', 'w', 'dz', 'alpha_u', 'alpha_v', 'beta_u', 'beta_v', 'gamma')

    def __init__(self, lower, upper, ground, degree: int = 2, edge_weight: float = 0.1,
                 n_eval: int = 41, require_daylight: bool = True):
        self.lower = np.asarray(lower, float)
        self.upper = np.asarray(upper, float)
        self.ground = ground
        self.degree = degree
        self.edge_weight = edge_weight
        self.n_eval = n_eval
        self.require_daylight = require_daylight
        n = CONTROL_UV.size
        self.knots = _clamped_uniform(n, degree)
        t = np.linspace(0, 1, n_eval)
        self.B = _bspline_basis(self.knots, degree, t, n)
        self.F = grid_triangles(n_eval, n_eval)

    @staticmethod
    def exponential_coefficients(Az, Bz, au, av, bu, bv, gamma) -> np.ndarray:
        """Solve Eq. 2 (a-d) for H1..H4 (linear system; equivalent to Eq. 3)."""
        def row(u, v):
            return [np.exp(au * u), np.exp(-bu * u), np.exp(av * v), np.exp(-bv * v)]
        M = np.array([row(-1, 0), row(1, 0), row(0, -1), row(0, 1)])
        mid = 0.5 * (Az + Bz)
        rhs = np.array([Az, Bz, mid, mid]) - gamma
        return np.linalg.solve(M, rhs)

    def control_net(self, X) -> Tuple[np.ndarray, np.ndarray]:
        Ax, Ay, Bx, By, w, dz, au, av, bu, bv, gamma = X
        A = np.array([Ax, Ay])
        B = np.array([Bx, By])
        L = np.linalg.norm(B - A)
        if L < 1e-6 or w <= 0:
            raise SurfaceRejected('degenerate A-B axis or width')
        za, zb = self.ground(np.array([Ax, Bx]), np.array([Ay, By]))
        if np.isnan(za) or np.isnan(zb):
            raise SurfaceRejected('A or B outside the model')
        Az, Bz = za + dz, zb + dz
        H = self.exponential_coefficients(Az, Bz, au, av, bu, bv, gamma)
        e_u = (B - A) / L
        e_v = np.array([-e_u[1], e_u[0]])
        M = 0.5 * (A + B)
        U, Vv = np.meshgrid(CONTROL_UV, CONTROL_UV, indexing='xy')     # [v_index, u_index]
        Z = (H[0] * np.exp(au * U) + H[1] * np.exp(-bu * U) +
             H[2] * np.exp(av * Vv) + H[3] * np.exp(-bv * Vv) + gamma)
        XY = M + U[..., None] * (0.5 * L) * e_u + Vv[..., None] * (0.5 * w) * e_v
        P = np.concatenate([XY, Z[..., None]], axis=-1)
        Wt = np.ones(U.shape)
        Wt[0, :] = Wt[-1, :] = Wt[:, 0] = Wt[:, -1] = self.edge_weight
        return P, Wt

    def generate(self, u):
        X = self.to_physical(u)
        P, Wt = self.control_net(X)
        if not np.all(np.isfinite(P)):
            raise SurfaceRejected('non-finite control net')
        Bv = Bu = self.B
        num = np.einsum('ai,bj,ji,jik->bak', Bu, Bv, Wt, P)   # [v_eval, u_eval, 3]
        den = np.einsum('ai,bj,ji->ba', Bu, Bv, Wt)
        S = num / den[..., None]
        V = S.reshape(-1, 3)
        F = self.F
        nz = triangle_normals(V, F)[:, 2]
        if np.median(nz) < 0:
            F = F[:, ::-1]
            nz = -nz
        if np.any(nz <= 0):
            raise SurfaceRejected('spline surface folds over in plan (non-graph surface)')
        _check_mesh(V, F, self.ground, self.require_daylight)
        return V, F


class PrefilteredFamily(Family):
    """Wraps a family with the geometric column screening (no LEM) that reproduces the
    column checks of Slide3: closed sliding mass, maximum depth not below the minimum-depth
    filter of the model, at least 30 active columns, at most four columns with a base
    inclination above 80 degrees. Rejected surfaces cost no evaluation, for every method
    alike. On 2371 surfaces evaluated by Slide3 the screening rejected 1196, of which 1123
    were also rejected by Slide3; the remaining 73 had FS >= 1.17."""

    def __init__(self, inner: Family, index, settings=None):
        self.inner, self.index = inner, index
        if settings is None:
            from .problems import MIN_DEPTH
            settings = ScreeningSettings(min_depth=MIN_DEPTH)
        self.settings = settings
        self.name = inner.name + '+screening'
        self.names, self.lower, self.upper = inner.names, inner.lower, inner.upper

    def generate(self, u):
        V, F = self.inner.generate(u)
        screen_surface(V, F, self.index, self.settings)      # raises SurfaceRejected
        return V, F

    def spec(self):
        return {**self.inner.spec(), 'screening': 'column checks (steep <= 4, depth, daylight, >= 30 columns)'}


# LR4: displacement fields on the exact search surface (refinement)

class NurbsDisplaceRefine(Family):
    """Refinement by one smooth displacement field added to the exact search surface.

    V'(s,t) = V(s,t) + d(s,t). d is a clamped quadratic B-spline (n_ctrl x n_ctrl) over the parameter
    window that holds the sliding mass (+ margin); its border coefficients are fixed at zero, so d is
    continuous and vanishes outside the window. Free: vertical coefficients ((n_ctrl-2)^2, +/- amp_z) and
    horizontal coefficients on a coarser (k_xy-2)^2 grid for dx and dy (+/- amp_xy).
    u = 0.5 reproduces the base surface exactly (no re-fitting error).
    """
    name = 'nurbs_displace_refine'

    def __init__(self, base: 'Nurbs11', base_u, n_ctrl: int = 9, k_xy: int = 5, amp_z: float = 30.0,
                 amp_xy: float = 40.0, margin: float = 0.12):
        self.base, self.base_u = base, np.asarray(base_u, float)
        self.V0, self.F0 = base.generate(self.base_u)
        ne = base.n_eval
        G = self.V0.reshape(ne, ne, 3)                       # [t, s, 3]
        gz = base.ground(G[..., 0].ravel(), G[..., 1].ravel()).reshape(ne, ne)
        below = np.isfinite(gz) & (G[..., 2] < gz - 0.5)
        if not below.any():
            raise SurfaceRejected('base surface has no sliding mass')
        g = np.linspace(0, 1, ne)
        ti, si = np.where(below)
        s0, s1, t0, t1 = g[si.min()], g[si.max()], g[ti.min()], g[ti.max()]
        ms, mt = margin * max(s1 - s0, 1e-3), margin * max(t1 - t0, 1e-3)
        s0, s1, t0, t1 = s0 - ms, s1 + ms, t0 - mt, t1 + mt

        def win_basis(lo, hi, n):
            q = (g - lo) / (hi - lo)
            inside = (q >= 0) & (q <= 1)
            Bq = _bspline_basis(_clamped_uniform(n, 2), 2, np.clip(q, 0, 1), n)
            Bq[~inside] = 0.0
            return Bq[:, 1:-1]                               # border coefficients fixed at zero
        self.Bs_z, self.Bt_z = win_basis(s0, s1, n_ctrl), win_basis(t0, t1, n_ctrl)
        self.Bs_h, self.Bt_h = win_basis(s0, s1, k_xy), win_basis(t0, t1, k_xy)
        self.nz, self.nh = (n_ctrl - 2) ** 2, (k_xy - 2) ** 2
        self.lower = np.r_[np.full(self.nz, -amp_z), np.full(2 * self.nh, -amp_xy)]
        self.upper = -self.lower
        self.names = tuple(f'dz{i}' for i in range(self.nz)) + tuple(f'dx{i}' for i in range(self.nh)) + \
            tuple(f'dy{i}' for i in range(self.nh))
        self.n_ctrl, self.k_xy, self.amp_z, self.amp_xy = n_ctrl, k_xy, amp_z, amp_xy
        self.fit_rms = 0.0

    def generate_unchecked(self, u):
        a = self.to_physical(u)
        m, k = self.n_ctrl - 2, self.k_xy - 2
        cz = a[:self.nz].reshape(m, m)
        cx = a[self.nz:self.nz + self.nh].reshape(k, k)
        cy = a[self.nz + self.nh:].reshape(k, k)
        dz = self.Bt_z @ cz @ self.Bs_z.T
        dx = self.Bt_h @ cx @ self.Bs_h.T
        dy = self.Bt_h @ cy @ self.Bs_h.T
        return self.V0 + np.stack([dx, dy, dz], axis=-1).reshape(-1, 3), self.F0

    def generate(self, u):
        a = self.to_physical(u)
        m, k = self.n_ctrl - 2, self.k_xy - 2
        cz = a[:self.nz].reshape(m, m)                       # [t, s]
        cx = a[self.nz:self.nz + self.nh].reshape(k, k)
        cy = a[self.nz + self.nh:].reshape(k, k)
        dz = self.Bt_z @ cz @ self.Bs_z.T                    # [t, s]
        dx = self.Bt_h @ cx @ self.Bs_h.T
        dy = self.Bt_h @ cy @ self.Bs_h.T
        V = self.V0 + np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
        F = self.F0
        nz = triangle_normals(V, F)[:, 2]
        if np.median(nz) < 0:
            F = F[:, ::-1]
            nz = -nz
        if np.any(nz <= 0):
            raise SurfaceRejected('displaced surface folds over in plan (non-graph surface)')
        _check_mesh(V, F, self.base.ground, self.base.require_daylight)
        return V, F

    def spec(self):
        d = super().spec()
        d.update({'base_u': self.base_u.tolist(), 'amp_z': self.amp_z, 'amp_xy': self.amp_xy})
        return d


class NurbsMultiDisplace(Family):
    """LR4: coarse-to-fine displacement fields on the exact search surface.

    levels = [(n_ctrl, k_xy, amp_z, amp_xy), ...]; each level is a NurbsDisplaceRefine-type field and the
    fields add up. u is the concatenation of the level vectors; u = 0.5 everywhere is the base surface.
    `slices` gives each level's index range (used by the coarse-to-fine method).
    """
    name = 'nurbs_multi_displace'

    def __init__(self, base: 'Nurbs11', base_u, levels=((5, 4, 40.0, 60.0), (9, 5, 20.0, 30.0)), margin=0.12):
        self.levels = [NurbsDisplaceRefine(base, base_u, n_ctrl=n, k_xy=k, amp_z=az, amp_xy=ah, margin=margin)
                       for n, k, az, ah in levels]
        self.base, self.base_u = base, np.asarray(base_u, float)
        self.V0, self.F0 = self.levels[0].V0, self.levels[0].F0
        lo, hi, self.slices, a = [], [], [], 0
        for L in self.levels:
            lo.append(L.lower); hi.append(L.upper)
            self.slices.append(slice(a, a + len(L.lower))); a += len(L.lower)
        self.lower, self.upper = np.concatenate(lo), np.concatenate(hi)
        self.names = tuple(f'L{i}_{n}' for i, L in enumerate(self.levels) for n in L.names)
        self.level_spec = [list(x) for x in levels]

    def generate(self, u):
        u = np.asarray(u, float)
        D = np.zeros_like(self.V0)
        for L, sl in zip(self.levels, self.slices):
            V, _ = L.generate_unchecked(u[sl])
            D += V - self.V0
        V = self.V0 + D
        F = self.F0
        nz = triangle_normals(V, F)[:, 2]
        if np.median(nz) < 0:
            F = F[:, ::-1]
            nz = -nz
        if np.any(nz <= 0):
            raise SurfaceRejected('displaced surface folds over in plan (non-graph surface)')
        _check_mesh(V, F, self.base.ground, self.base.require_daylight)
        return V, F

    def spec(self):
        d = super().spec()
        d.update({'base_u': self.base_u.tolist(), 'levels': self.level_spec})
        return d
