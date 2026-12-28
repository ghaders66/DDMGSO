"""Core DMGSO: Deterministic Memory-Guided Sensing Optimization.

This module contains the single-trajectory optimizer and the components that the
dendritic search (``dendrite.py``) reuses. In the study it is the optimizer of both
levels of the LR4 refinement; the global search uses D-DMGSO.

Each iteration
    1. probes the current state along a fixed direction set at a local radius
       delta = 0.5 s and, if no local probe improves the state, at a long-range
       radius Delta = min(4 s, 0.3);
    2. converts the probe results into improvement-weighted direction vectors
       (or, with a sensing memory, into distance-weighted slope vectors);
    3. adds a memory vector that continues along the gain-weighted recent success
       path and repels the state from recently rejected candidates;
    4. fuses the three vectors with weights that move from local to long-range and
       memory evidence as stagnation grows, and evaluates the resulting candidate
       together with an optional local quadratic surrogate step;
    5. accepts the candidate, moves to the best probe, or records a failure, and
       adapts the step size multiplicatively;
    6. relocates to a distant point of the R_d low-discrepancy sequence after
       repeated failures or convergence of the step.

The search runs in the unit cube [0, 1]^D. For a fixed objective, bounds,
configuration, run identifier and start point, the sequence of evaluated points
is identical on every run.

Reference
    Saadati, G. et al. Deterministic memory-guided sensing optimization (DMGSO).
    Companion paper; see the repository README for the full citation.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray

# Index offsets that keep start points and relocation candidates in disjoint
# parts of the low-discrepancy sequence.
_RELOC_OFFSET = 10_000
_RELOC_STRIDE = 100_000


# Deterministic low-discrepancy sequence


def _rd_alpha(dim: int) -> Array:
    """Generator vector of the R_d sequence (Roberts, 2018)."""
    phi = 2.0
    for _ in range(200):
        phi = (1.0 + phi) ** (1.0 / (dim + 1))
    return np.array([(1.0 / phi) ** (j + 1) for j in range(dim)], dtype=np.float64) % 1.0


def rd_point(index: int, dim: int) -> Array:
    """Point ``index`` of the R_d sequence in [0, 1)^dim."""
    return (0.5 + (index + 1) * _rd_alpha(dim)) % 1.0


def qmc_point(index: int, dim: int) -> Array:
    """Deterministic low-discrepancy point used throughout the package (R_d)."""
    return rd_point(index, dim)


# Geometry helpers


def reflect_unit(u: Array) -> Array:
    """Reflect into [0, 1] with a closed-form triangle wave."""
    y = np.mod(np.asarray(u, dtype=np.float64), 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def _hadamard_rows(D: int) -> Array:
    n = 1
    while n < D:
        n *= 2
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H[:, :D]


def build_directions(D: int, k_diag: int = 8) -> Array:
    """Probing directions: the 2D signed axis directions and k_diag diagonal
    directions (+/- pairs of Sylvester-Hadamard rows restricted to D columns).
    k_diag is rounded down to an even number and capped by what is available.
    All directions are unit vectors and pairwise distinct."""
    dirs: List[Array] = []
    eye = np.eye(D)
    for j in range(D):
        dirs.append(eye[j].copy())
        dirs.append(-eye[j].copy())
    if D >= 2 and k_diag >= 2:
        rows = _hadamard_rows(D)
        n_pairs = min(k_diag // 2, rows.shape[0])
        for i in range(n_pairs):
            v = rows[i] / np.sqrt(D)
            dirs.append(v)
            dirs.append(-v)
    out = np.vstack(dirs)
    assert np.unique(np.round(out, 12), axis=0).shape[0] == out.shape[0]
    return out


def boundary_normal(u: Array, bmem, radius: float, eps: float) -> Optional[Array]:
    """Outward normal of the inadmissible region at u, estimated from remembered
    invalid points within ``radius`` (search boundary sensing, SB3)."""
    acc = np.zeros(u.size)
    for b in bmem:
        d = b - u
        n = float(np.linalg.norm(d))
        if eps < n <= radius:
            acc += d / n
    n = float(np.linalg.norm(acc))
    return acc / n if n > eps else None


def project_directions(dirs: Array, nrm: Optional[Array], cos_thr: float, eps: float) -> Array:
    """Directions with d.n > cos_thr are turned onto the tangent plane of the
    remembered boundary (SB3)."""
    if nrm is None:
        return dirs
    out = dirs.copy()
    for i, d in enumerate(dirs):
        c = float(d @ nrm)
        if c > cos_thr:
            t = d - c * nrm
            nt = float(np.linalg.norm(t))
            out[i] = t / nt if nt > eps else -nrm
    return out


def slope_vector(u: Array, slopes, s: float, cfg) -> Array:
    """Descent vector from measured directional slopes g = (f(u) - f(u + r d)) / r.
    Each entry (g, u_meas, d) is weighted by exp(-|u - u_meas| / (decay s));
    only improving directions (g > 0) contribute."""
    num = np.zeros(u.size)
    den = 0.0
    for g, um, d in slopes:
        w = math.exp(-float(np.linalg.norm(u - um)) / max(cfg.sb_mem_decay * s, cfg.eps))
        gg = max(g, 0.0)
        num += w * gg * d
        den += w * abs(gg)
    return num / den if den > cfg.eps else np.zeros(u.size)


def vector_from_improvements(f0: float, f_list: Array, dirs: Array, eps: float) -> Array:
    """Improvement-weighted mean of the probing directions (zero if none improved)."""
    if not np.isfinite(f0):
        # Current point inadmissible: every finite probe counts as an improvement.
        imp = np.where(np.isfinite(f_list), 1.0, 0.0)
    else:
        imp = np.where(np.isfinite(f_list), f0 - f_list, -np.inf)
    w = np.maximum(0.0, imp)
    total = float(w.sum())
    if total <= eps:
        return np.zeros(dirs.shape[1])
    return (w[:, None] * dirs).sum(axis=0) / total


# Configuration and run log


@dataclass
class DMGSOConfig:
    """Configuration of DMGSO. Step sizes and radii are fractions of the unit cube."""

    # Budget: number of charged objective evaluations (cache hits are free)
    FE_budget: int = 1000

    # Direction set: number of diagonal directions in addition to the 2D axes
    k_diag: int = 2

    # Step size and multiplicative adaptation
    s0: float = 0.2
    s_min: float = 1e-6
    s_max: float = 0.5
    c_plus: float = 2.0
    c_minus: float = 0.5

    # Sensing radii relative to the current step; long-range probes are used only
    # when no local probe improves the current state
    rho_local: float = 0.5
    rho_global: float = 4.0
    delta_min: float = 1e-10
    Delta_max: float = 0.3

    # Initial design: number of low-discrepancy points evaluated as one batch
    # before the search starts from the best of them (1 = single start point)
    n_init: int = 1

    # Relocation
    stag_trigger: int = 10          # consecutive failures that trigger relocation
    max_relocs: int = 1000
    reloc_candidates: int = 16      # R_d candidates per relocation; the farthest is used
    reloc_archive_max: int = 2000   # visited states used for the distance criterion

    # Memory
    mem_success_B: int = 8          # favourable memory: recent accepted moves
    mem_trap_B: int = 10            # unfavourable memory: recently rejected candidates
    mem_pull: float = 0.35
    mem_push: float = 0.25

    # Local quadratic surrogate fitted to the archive of evaluated points; its
    # minimiser inside a trust region of radius s is a second candidate. It is
    # used only up to model_max_dim variables.
    model_max_dim: int = 12
    model_points_factor: float = 2.0
    model_first: bool = True        # after a successful surrogate step, try it again first

    # Fusion gate scale (None: equal to stag_trigger)
    gate_stag_scale: Optional[float] = None

    # Refinement phase: when s <= refine_s, long-range sensing is skipped
    refine_enable: bool = True
    refine_s: float = 1e-3

    # Sensing memory and search boundary sensing
    sb_sense_k: int = 0             # directions probed per iteration in rotation (0 = all)
    sb_slope_memory: bool = False   # reuse measured directional slopes (distance-weighted)
    sb_mem_decay: float = 2.0       # slope weight exp(-|u - u_meas| / (decay s))
    sb_boundary: bool = False       # remember invalid probes and sense along the boundary
    sb_boundary_radius: float = 3.0 # invalid points within radius * s define the boundary normal
    sb_boundary_cos: float = 0.3    # probes with d.n > cos are projected onto the tangent plane

    # Evaluation cache (key: unit-cube vector rounded to cache_decimals)
    use_cache: bool = True
    cache_decimals: int = 12

    eps: float = 1e-12

    # Iteration trace
    trace_enable: bool = False
    trace_every: int = 1


@dataclass
class DMGSORunLog:
    best_f: float
    best_x: Array
    fe_used: int
    n_accept: int
    n_reloc: int
    wall_time_sec: float
    stagnation_count: Optional[int] = None
    trace_rows: List[dict] = field(default_factory=list)
    history: List[Tuple[int, float]] = field(default_factory=list)
    cache_hits: int = 0
    n_failed_evals: int = 0
    n_iter: int = 0
    stopped_early: bool = False


# Objective wrapper: normalisation, cache, budget, best-so-far


class _Evaluator:
    def __init__(self, f, lb, ub, budget, f_batch, use_cache, decimals):
        self.f = f
        self.f_batch = f_batch
        self.lb = lb
        self.span = ub - lb
        self.budget = int(budget)
        self.use_cache = use_cache
        self.dec = decimals
        self.fe = 0
        self.cache_hits = 0
        self.n_failed = 0
        self.best_f = np.inf
        self.best_u: Optional[Array] = None
        self.history: List[Tuple[int, float]] = []
        self._cache: Dict[bytes, float] = {}
        self._warned = False
        self.U_hist: List[Array] = []   # archive of evaluated points (unit cube)
        self.F_hist: List[float] = []

    def to_x(self, u: Array) -> Array:
        return self.lb + np.asarray(u) * self.span

    def remaining(self) -> int:
        return self.budget - self.fe

    def _safe_scalar(self, x: Array) -> float:
        try:
            v = float(self.f(x))
        except Exception as exc:  # reported once, then treated as inadmissible
            self.n_failed += 1
            if not self._warned:
                warnings.warn(f"Objective raised {type(exc).__name__}: {exc}. Treated as inf.")
                self._warned = True
            return np.inf
        return v if np.isfinite(v) else np.inf

    def _call(self, X: Array) -> Array:
        if self.f_batch is None:
            return np.array([self._safe_scalar(x) for x in X])
        try:
            vals = np.asarray(self.f_batch(X), dtype=np.float64).reshape(-1)
            if vals.size != X.shape[0]:
                raise ValueError("f_batch returned a wrong number of values")
        except Exception as exc:
            if not self._warned:
                warnings.warn(f"f_batch failed ({exc}); falling back to serial calls.")
                self._warned = True
            return np.array([self._safe_scalar(x) for x in X])
        bad = ~np.isfinite(vals)
        self.n_failed += int(bad.sum())
        vals[bad] = np.inf
        return vals

    def evaluate(self, U: Array) -> Array:
        """Evaluate the rows of U (unit cube). Returns the values of the longest
        prefix of rows that fits in the remaining budget; cached rows are free.
        Exceptions derived from BaseException (budget exhausted, operator stop)
        propagate to the caller."""
        U = np.atleast_2d(U)
        vals = np.full(U.shape[0], np.inf)
        groups: Dict[bytes, List[int]] = {}
        order: List[Tuple[bytes, int]] = []
        n_ok = 0
        for i, u in enumerate(U):
            key = np.round(u, self.dec).tobytes() if self.use_cache else bytes(str(i), "ascii") + b"#" + u.tobytes()
            if self.use_cache and key in self._cache:
                vals[i] = self._cache[key]
                self.cache_hits += 1
            elif self.use_cache and key in groups:
                groups[key].append(i)
                self.cache_hits += 1
            else:
                if len(order) >= self.remaining():
                    break
                groups[key] = [i]
                order.append((key, i))
            n_ok = i + 1
        if order:
            X = np.array([self.to_x(U[i]) for _, i in order])
            fx = self._call(X)
            for (key, i), v in zip(order, fx):
                self.fe += 1
                for j in groups[key]:
                    vals[j] = v
                if self.use_cache:
                    self._cache[key] = float(v)
                self.U_hist.append(U[i].copy())
                self.F_hist.append(float(v))
                if v < self.best_f:
                    self.best_f = float(v)
                    self.best_u = U[i].copy()
                    self.history.append((self.fe, self.best_f))
        return vals[:n_ok]


# Memory and fusion


def memory_guidance_vector(u: Array, success_mem: Deque[Tuple[Array, float]],
                           trap_mem: Deque[Array], cfg: DMGSOConfig) -> Array:
    """Memory vector v_M: pull along the gain-weighted recent success path plus a
    push away from recently rejected candidates. A term is omitted when its memory
    is empty or its norm vanishes."""
    vM = np.zeros(u.size)
    if success_mem:
        d = np.array([e[0] for e in success_mem])
        g = np.array([e[1] for e in success_mem])
        w = g / (g.sum() + cfg.eps)
        p = (w[:, None] * d).sum(axis=0)
        n = np.linalg.norm(p)
        if n > cfg.eps:
            vM += cfg.mem_pull * p / n
    if trap_mem:
        rep = np.zeros(u.size)
        for e in trap_mem:
            dv = u - e
            q = float(dv @ dv)
            rep += 1.0 * dv / (q + cfg.eps)
        n = np.linalg.norm(rep)
        if n > cfg.eps:
            vM += cfg.mem_push * rep / n
    return vM


def directional_fusion_weights(stagnation: int, vL: Array, vG: Array, vM: Array,
                               gate_scale: float, eps: float) -> Tuple[float, float, float]:
    """Fusion weights. The base weights move from local to long-range and memory
    evidence as stagnation grows (gate = min(1, S / gate_scale)); each is scaled by
    the share of its vector in the sum of the three norms and the weights are
    normalised to one."""
    gate = min(1.0, stagnation / max(1.0, gate_scale))
    wL = 0.55 - 0.25 * gate
    wG = 0.30 + 0.15 * gate
    wM = 0.15 + 0.10 * gate
    nL, nG, nM = (float(np.linalg.norm(v)) for v in (vL, vG, vM))
    s = nL + nG + nM + eps
    wL *= (nL + eps) / s
    wG *= (nG + eps) / s
    wM *= (nM + eps) / s
    t = wL + wG + wM + eps
    return wL / t, wG / t, wM / t


# Local quadratic surrogate


def _quad_features(Z: Array) -> Array:
    n, D = Z.shape
    cols = [np.ones(n)]
    cols += [Z[:, i] for i in range(D)]
    for i in range(D):
        for j in range(i, D):
            cols.append(Z[:, i] * Z[:, j] * (0.5 if i == j else 1.0))
    return np.column_stack(cols)


def _trust_region_step(g: Array, H: Array, radius: float) -> Array:
    """Minimise g.p + 0.5 p.H.p subject to ||p|| <= radius (eigen-decomposition)."""
    lam, Q = np.linalg.eigh(0.5 * (H + H.T))
    gq = Q.T @ g
    if lam[0] > 1e-12:
        p = -Q @ (gq / lam)
        if np.linalg.norm(p) <= radius:
            return p
    lo = max(0.0, -lam[0]) + 1e-12
    hi = lo + np.linalg.norm(g) / radius + abs(lam).max() + 1.0
    for _ in range(100):  # bisection on the shift so that ||p|| = radius
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(gq / (lam + mid)) > radius:
            lo = mid
        else:
            hi = mid
    return -Q @ (gq / (lam + hi))


def surrogate_step(u: Array, ev, radius: float, cfg: DMGSOConfig) -> Optional[Array]:
    """Fit a quadratic model to the evaluated points nearest to u (``ev`` provides
    U_hist and F_hist) and return its minimiser inside the trust region, or None if
    the dimension exceeds model_max_dim or there are not enough data."""
    D = u.size
    n_coef = 1 + D + D * (D + 1) // 2
    if D > cfg.model_max_dim or len(ev.F_hist) < n_coef + 1:
        return None
    F = np.asarray(ev.F_hist)
    ok = np.isfinite(F)
    if ok.sum() < n_coef + 1:
        return None
    U = np.asarray(ev.U_hist)[ok]
    F = F[ok]
    d = np.linalg.norm(U - u, axis=1)
    m = min(U.shape[0], int(np.ceil(cfg.model_points_factor * n_coef)))
    idx = np.argsort(d, kind="stable")[:m]
    R = float(d[idx].max())
    if R <= cfg.eps:
        return None
    Z = (U[idx] - u) / R
    A = _quad_features(Z)
    coef, *_ = np.linalg.lstsq(A, F[idx], rcond=None)
    g = coef[1 : 1 + D]
    H = np.zeros((D, D))
    k = 1 + D
    for i in range(D):
        for j in range(i, D):
            H[i, j] = H[j, i] = coef[k]
            k += 1
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))) or np.linalg.norm(g) <= cfg.eps:
        return None
    p = _trust_region_step(g, H, radius / R) * R
    return p if np.linalg.norm(p) > cfg.eps else None


# Optimizer


def dmgso_optimize(
    f: Callable[[Array], float],
    lb: Array,
    ub: Array,
    cfg: DMGSOConfig,
    run_id: int = 0,
    x0: Optional[Array] = None,
    f_batch: Optional[Callable[[Array], Array]] = None,
) -> DMGSORunLog:
    """Minimise f over the box [lb, ub].

    f        objective of a physical parameter vector, returning a scalar
    run_id   index of the deterministic start design and relocation candidates
    x0       optional start point (used first; the design is filled from R_d)
    f_batch  optional f(X) -> values for a 2-D array X; probes and candidates of
             one step are then evaluated as one batch
    """
    t0 = time.time()
    lb = np.asarray(lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub, dtype=np.float64).reshape(-1)
    if lb.shape != ub.shape or not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("lb and ub must be finite vectors of equal length.")
    if np.any(ub <= lb):
        raise ValueError("Every upper bound must exceed its lower bound.")

    D = lb.size
    dirs = build_directions(D, cfg.k_diag)
    gate_scale = cfg.gate_stag_scale if cfg.gate_stag_scale is not None else cfg.stag_trigger

    ev = _Evaluator(f, lb, ub, cfg.FE_budget, f_batch, cfg.use_cache, cfg.cache_decimals)

    n0 = max(1, int(cfg.n_init))
    starts: List[Array] = []
    if x0 is not None:
        starts.append(np.clip((np.asarray(x0, dtype=np.float64) - lb) / (ub - lb), 0.0, 1.0))
    # run r uses the r-th block of n0 consecutive points of the sequence
    j = 0
    while len(starts) < n0:
        starts.append(qmc_point(run_id * n0 + j, D))
        j += 1
    u = starts[0]

    def _log(stop_early: bool, stagnation: int, n_accept: int, n_reloc: int, it: int, trace):
        best_u = ev.best_u if ev.best_u is not None else u
        return DMGSORunLog(best_f=ev.best_f, best_x=ev.to_x(best_u), fe_used=ev.fe,
                           n_accept=n_accept, n_reloc=n_reloc, wall_time_sec=time.time() - t0,
                           stagnation_count=stagnation, trace_rows=trace, history=list(ev.history),
                           cache_hits=ev.cache_hits, n_failed_evals=ev.n_failed, n_iter=it,
                           stopped_early=stop_early)

    fv = ev.evaluate(np.array(starts))
    trace: List[dict] = []
    if fv.size == 0:
        return _log(False, 0, 0, 0, 0, trace)
    k0 = int(np.argmin(fv))
    u, f_cur = starts[k0].copy(), float(fv[k0])

    s = cfg.s0
    stagnation = n_accept = n_reloc = it = 0
    reloc_j = 0
    success_mem: Deque[Tuple[Array, float]] = deque(maxlen=max(1, cfg.mem_success_B))
    trap_mem: Deque[Array] = deque(maxlen=max(1, cfg.mem_trap_B))
    archive: List[Array] = [p.copy() for p in starts[: fv.size]]
    stopped_early = False
    last_moved_by = ""
    sb_on = cfg.sb_sense_k > 0 or cfg.sb_slope_memory or cfg.sb_boundary
    sb_cursor = 0
    sb_slopes: Dict[Tuple, Tuple[float, Array, Array]] = {}
    sb_bmem: Deque[Array] = deque(maxlen=128)
    sb_nfeas = 0

    while ev.remaining() > 0:
        it += 1
        refine_active = cfg.refine_enable and s <= cfg.refine_s

        # surrogate-first step after a successful surrogate move
        if cfg.model_first and last_moved_by == "model" and ev.remaining() > 0:
            p = surrogate_step(u, ev, s, cfg)
            if p is not None:
                u_q = np.clip(u + p, 0.0, 1.0)
                fq = ev.evaluate(u_q[None, :])
                if fq.size and fq[0] < f_cur:
                    d = u_q - u
                    success_mem.append((d / (np.linalg.norm(d) + cfg.eps), float(f_cur - fq[0])))
                    u, f_cur = u_q, float(fq[0])
                    archive.append(u.copy())
                    n_accept += 1
                    stagnation = 0
                    s = min(s * cfg.c_plus, cfg.s_max)
                    continue
            last_moved_by = ""

        # local sensing -> vL
        delta = max(cfg.delta_min, cfg.rho_local * s)
        if sb_on:
            if cfg.sb_sense_k > 0:
                kk = min(cfg.sb_sense_k, len(dirs))
                sel = (sb_cursor + np.arange(kk)) % len(dirs)
                sb_cursor = (sb_cursor + kk) % len(dirs)
            else:
                sel = np.arange(len(dirs))
            Dl = dirs[sel]
            if cfg.sb_boundary:
                Dl = project_directions(Dl, boundary_normal(u, sb_bmem, cfg.sb_boundary_radius * s, cfg.eps),
                                        cfg.sb_boundary_cos, cfg.eps)
        else:
            Dl = dirs
        P = reflect_unit(u + delta * Dl)
        fL = ev.evaluate(P)
        if fL.size == 0:
            break
        if sb_on:
            sb_nfeas = 0
            fresh = []
            for i in range(fL.size):
                if np.isfinite(fL[i]):
                    sb_nfeas += 1
                    if np.isfinite(f_cur):
                        g = (f_cur - float(fL[i])) / delta
                        fresh.append((g, u.copy(), Dl[i]))
                        if cfg.sb_slope_memory:
                            sb_slopes[('L', int(sel[i]))] = (g, u.copy(), Dl[i].copy())
                elif cfg.sb_boundary:
                    sb_bmem.append(P[i].copy())
            if not np.isfinite(f_cur):
                vL = vector_from_improvements(f_cur, fL, Dl[: fL.size], cfg.eps)
            else:
                vL = slope_vector(u, list(sb_slopes.values()) if cfg.sb_slope_memory else fresh, s, cfg)
        else:
            vL = vector_from_improvements(f_cur, fL, dirs[: fL.size], cfg.eps)
        k = int(np.argmin(fL))
        best_probe_f, best_probe_u = float(fL[k]), P[k]
        local_improved = best_probe_f < f_cur

        # long-range sensing -> vG (only if no local probe improved)
        vG = np.zeros(D)
        Delta = 0.0
        if not refine_active and ev.remaining() > 0 and not local_improved:
            Delta = max(delta, min(cfg.Delta_max, cfg.rho_global * s))
            Dg = Dl if sb_on else dirs
            PG = reflect_unit(u + Delta * Dg)
            fG = ev.evaluate(PG)
            if fG.size and sb_on and np.isfinite(f_cur):
                gl = []
                for i in range(fG.size):
                    if np.isfinite(fG[i]):
                        sb_nfeas += 1
                        gl.append(((f_cur - float(fG[i])) / Delta, u.copy(), Dg[i]))
                    elif cfg.sb_boundary:
                        sb_bmem.append(PG[i].copy())
                vG = slope_vector(u, gl, s, cfg)
                k = int(np.argmin(fG))
                if fG[k] < best_probe_f:
                    best_probe_f, best_probe_u = float(fG[k]), PG[k]
            elif fG.size:
                vG = vector_from_improvements(f_cur, fG, Dg[: fG.size], cfg.eps)
                k = int(np.argmin(fG))
                if fG[k] < best_probe_f:
                    best_probe_f, best_probe_u = float(fG[k]), PG[k]

        # memory guidance -> vM
        vM = memory_guidance_vector(u, success_mem, trap_mem, cfg)

        # fusion
        wL, wG, wM = directional_fusion_weights(stagnation, vL, vG, vM, gate_scale, cfg.eps)
        v_raw = wL * vL + wG * vG + wM * vM
        signal = float(np.linalg.norm(v_raw))

        # candidates: fused direction and surrogate step (one batch)
        cands: List[Array] = []
        labels: List[str] = []
        u_c = None
        if signal > cfg.eps:
            u_c = reflect_unit(u + s * v_raw / signal)
            cands.append(u_c)
            labels.append("candidate")
        p = surrogate_step(u, ev, s, cfg)
        if p is not None:
            cands.append(np.clip(u + p, 0.0, 1.0))
            labels.append("model")
        cand_f, u_cand_accept, cand_label = np.inf, None, ""
        if cands and ev.remaining() > 0:
            fc = ev.evaluate(np.array(cands))
            if fc.size:
                k = int(np.argmin(fc))
                cand_f, u_cand_accept, cand_label = float(fc[k]), cands[k], labels[k]

        # acceptance and step adaptation
        u_old, f_old = u, f_cur
        moved_by = ""
        if cand_f < f_cur and cand_f <= best_probe_f:
            u, f_cur, moved_by = u_cand_accept.copy(), cand_f, cand_label
            s = min(s * cfg.c_plus, cfg.s_max)
        elif best_probe_f < f_cur:
            # A probe improved but the fused step did not: move to the probe and
            # keep the step size.
            u, f_cur, moved_by = best_probe_u.copy(), best_probe_f, "probe"
        else:
            stagnation += 1
            if u_c is not None:
                trap_mem.append(u_c.copy())
            # with search boundary sensing, a round without any admissible probe
            # does not shrink the step
            if not (cfg.sb_boundary and sb_nfeas == 0 and np.isfinite(f_cur)):
                s = max(s * cfg.c_minus, cfg.s_min)
            if not np.isfinite(f_cur):
                # inadmissible current state: relocate at once
                stagnation = max(stagnation, cfg.stag_trigger)

        last_moved_by = moved_by
        if moved_by:
            n_accept += 1
            stagnation = 0
            d = u - u_old
            nd = np.linalg.norm(d)
            if nd > cfg.eps and np.isfinite(f_old):
                success_mem.append((d / nd, float(f_old - f_cur)))
            archive.append(u.copy())

        # convergence and relocation
        converged = (not moved_by) and s <= cfg.s_min * (1.0 + 1e-12)
        relocated = 0
        if (converged or stagnation >= cfg.stag_trigger) and n_reloc < cfg.max_relocs and ev.remaining() > 0:
            m = max(1, cfg.reloc_candidates)
            base = _RELOC_OFFSET + run_id * _RELOC_STRIDE + reloc_j
            C = np.array([qmc_point(base + i, D) for i in range(m)])
            reloc_j += m
            A = np.array(archive[-cfg.reloc_archive_max:])
            dmin = np.sqrt(((C[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
            u_new = C[int(np.argmax(dmin))]
            fr = ev.evaluate(u_new[None, :])
            if fr.size == 0:
                break
            u, f_cur = u_new, float(fr[0])
            s = cfg.s0
            stagnation = 0
            success_mem.clear()
            trap_mem.clear()
            archive.append(u.copy())
            n_reloc += 1
            last_moved_by = ""
            relocated = 1
        elif converged:
            stopped_early = True

        if cfg.trace_enable and it % max(1, cfg.trace_every) == 0:
            row = {"iter": it, "fe_used": ev.fe, "f": f_cur, "best_f_so_far": ev.best_f,
                   "accepted": int(bool(moved_by)), "moved_by": moved_by, "relocated": relocated,
                   "step_size": s, "delta": delta, "Delta": Delta, "stagnation": stagnation,
                   "signal_norm": signal, "wL": wL, "wG": wG, "wM": wM, "cache_hits": ev.cache_hits}
            trace.append(row)

        if stopped_early:
            break

    return _log(stopped_early, stagnation, n_accept, n_reloc, it, trace)
