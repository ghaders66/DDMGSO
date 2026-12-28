"""D-DMGSO: dendritic extension of DMGSO for large multi-basin search domains.

The search keeps a beam of B branch tips instead of a single trajectory. In every
round each tip sprouts children

  * along b directions of the DMGSO direction set (axes and Hadamard diagonals),
    taken cyclically so that every direction is used over a few rounds; the best
    tip (the focal tip) sprouts fovea_factor * b children;
  * one memory child along the gain-weighted success path of its lineage.

The children of all tips are evaluated as one batch. Tips and children then compete
in one pool, and the best B points that are at least ``div_radius`` apart survive.
The beam is regulated by five deterministic rules:

  1. geometric screening of children before any solver call (in the family);
  2. selection in the common pool with a minimum separation;
  3. relative pruning: a tip older than ``min_age`` rounds and worse than
     best * (1 + margin) is removed; the margin tightens linearly from
     margin_start to margin_end with the consumed budget;
  4. convergence pruning: a tip whose step reached s_min is removed;
  5. invalid pruning: a tip without an admissible surface is replaced at once
     by the best of a few fresh, prior-ranked candidates.

Removed tips are regrown at the best archived point that is far enough from the
live tips (no evaluation cost, step s0 / 2) or at a fresh prior-ranked point.

Optional components used in the study
  * search boundary sensing (SB3): directions that point into a region of
    remembered inadmissible points are projected onto its tangent plane;
  * prior-ranked seeding: initial and regrown tips are chosen from a pool of
    low-discrepancy candidates ranked by a solver-free prior (``priors.py``);
  * seed expansion: when the pool contains too few admissible candidates, local
    low-discrepancy patterns are placed around the best admissible ones.

Steps follow the DMGSO rule (x c_plus after an improving child, x c_minus
otherwise). For a fixed objective, configuration and run identifier the sequence
of evaluated points is identical on every run.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional

import numpy as np

from .core import (DMGSOConfig, boundary_normal, build_directions, memory_guidance_vector,
                   project_directions, qmc_point, reflect_unit)


class CentralMemory:
    """Archive of all evaluations of all branches."""

    def __init__(self, batch_fn: Callable[[np.ndarray], np.ndarray], eps: float):
        self.batch_fn = batch_fn
        self.U_hist: List[np.ndarray] = []
        self.F_hist: List[float] = []
        self.eps = eps

    def evaluate(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(U)
        if U.shape[0] == 0:
            return np.zeros(0)
        v = np.asarray(self.batch_fn(U), dtype=float)
        for u, f in zip(U, v):
            self.U_hist.append(u.copy())
            self.F_hist.append(float(f))
        return v


@dataclass
class DendriteConfig:
    beam: int = 4                    # live branch tips B at the start
    branches: int = 4                # direction children per tip and round (b)
    beam_end: Optional[int] = None   # adaptive beam: B changes linearly to beam_end with the budget
    width: Optional[int] = None      # if set, b = round(width / B) (constant children per round)
    fovea_factor: int = 2            # the focal tip sprouts fovea_factor * b direction children
    k_diag: int = 8                  # diagonal directions in the direction set
    memory_child: bool = True
    n_init: int = 16                 # size of the initial design
    div_radius: float = 0.08         # minimum distance between surviving tips (unit cube)
    margin_start: float = 0.30
    margin_end: float = 0.03
    min_age: int = 3
    reseed_from_memory: bool = True
    reseed_candidates: int = 16
    invalid_regrow: int = 6          # fresh candidates evaluated per invalid tip
    seed_expand: bool = False        # local patterns around admissible prior candidates
    seed_expand_radius: float = 0.12 # half-width of the local box (unit cube)
    seed_expand_per: int = 24        # local candidates per anchor
    seed_expand_anchors: int = 8     # at most this many anchors
    sb_boundary: bool = False        # search boundary sensing (SB3)
    sb_boundary_radius: float = 3.0  # invalid points within radius * s define the boundary normal
    sb_boundary_cos: float = 0.3     # directions with d.n > cos are projected onto the tangent plane
    prior_pool_init: int = 400       # prior-ranked candidates for the initial design
    prior_pool_regrow: int = 64      # prior-ranked candidates for each regrown tip
    dmgso: DMGSOConfig = field(default_factory=lambda: DMGSOConfig(n_init=1))


@dataclass
class Tip:
    u: np.ndarray
    f: float
    s: float
    born: int
    cursor: int = 0
    success: Deque = field(default_factory=lambda: collections.deque(maxlen=8))


def dendritic_dmgso(batch_fn: Callable[[np.ndarray], np.ndarray], D: int, dc: DendriteConfig,
                    run_id: int = 0, budget_used: Callable[[], float] = lambda: 0.0,
                    trace: Optional[list] = None,
                    prior: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                    init_U: Optional[np.ndarray] = None) -> None:
    """Run D-DMGSO until the objective stops it (budget exhausted).

    batch_fn     objective of a batch of unit-cube vectors (rows), returning values
    budget_used  callable returning the consumed fraction of the search budget
    prior        solver-free score of candidate rows (higher = more promising)
    init_U       optional warm start: points already evaluated (cache hits are free)
    """
    cfg = dc.dmgso
    dirs = build_directions(D, dc.k_diag)
    mem = CentralMemory(batch_fn, cfg.eps)
    qn = [run_id * 100_000]

    def qmc(n):
        k = qn[0]
        qn[0] += n
        return np.array([qmc_point(k + i, D) for i in range(n)])

    def far_enough(u, tips):
        return all(np.linalg.norm(u - t.u) >= dc.div_radius for t in tips)

    # initial design -> first beam (best, mutually separated)
    def seeded(n, pool, exclude):
        """n candidates from a prior-ranked pool, separated from `exclude` and each other."""
        C = qmc(pool)
        sc = prior(C)
        if dc.seed_expand:
            ok = np.flatnonzero(np.isfinite(sc))
            if len(ok) < 2 * n and len(ok) > 0:
                anchors = ok[np.argsort(-sc[ok], kind='stable')][: dc.seed_expand_anchors]
                Q = qmc(dc.seed_expand_per)                      # one deterministic local pattern
                L = np.concatenate([np.clip(C[a] + dc.seed_expand_radius * (2.0 * Q - 1.0), 0.0, 1.0)
                                    for a in anchors])
                C = np.concatenate([C, L])
                sc = np.concatenate([sc, prior(L)])
        chosen = []
        for k in np.argsort(-sc, kind='stable'):
            if len(chosen) == n or not np.isfinite(sc[k]):
                break
            if all(np.linalg.norm(C[k] - e) >= dc.div_radius for e in list(exclude) + chosen):
                chosen.append(C[k])
        for k in range(len(C)):                       # fill up if the prior found too few
            if len(chosen) == n:
                break
            if not any(np.array_equal(C[k], c) for c in chosen):
                chosen.append(C[k])
        return np.array(chosen)

    if init_U is not None and len(init_U):
        U0 = np.asarray(init_U, float)[: dc.n_init]
        if len(U0) < dc.n_init and prior is not None:
            U0 = np.concatenate([U0, seeded(dc.n_init - len(U0), dc.prior_pool_init, list(U0))])
    else:
        U0 = seeded(dc.n_init, dc.prior_pool_init, []) if prior is not None else qmc(dc.n_init)
    F0 = mem.evaluate(U0)
    tips: List[Tip] = []
    for k in np.argsort(F0, kind='stable'):
        if len(tips) == dc.beam:
            break
        if far_enough(U0[k], tips) and (np.isfinite(F0[k]) or not tips):
            tips.append(Tip(U0[k].copy(), float(F0[k]), cfg.s0, 0))

    def regrow(rnd, live) -> Tip:
        if dc.reseed_from_memory and mem.F_hist:
            F = np.asarray(mem.F_hist)
            U = np.asarray(mem.U_hist)
            for k in np.argsort(F, kind='stable'):
                if not np.isfinite(F[k]):
                    break
                if far_enough(U[k], live):
                    return Tip(U[k].copy(), float(F[k]), cfg.s0 * 0.5, rnd)
        if prior is not None:
            c = seeded(1, dc.prior_pool_regrow, [t.u for t in live])[0]
            f = float(mem.evaluate(c[None, :])[0])
            return Tip(c.copy(), f, cfg.s0, rnd)
        C = qmc(dc.reseed_candidates)
        A = np.asarray(mem.U_hist)
        k = int(np.argmax(np.sqrt(((C[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)).min(axis=1)))
        f = float(mem.evaluate(C[k][None, :])[0])
        return Tip(C[k].copy(), f, cfg.s0, rnd)

    while len(tips) < dc.beam:
        tips.append(regrow(0, tips))

    rnd = 0
    while True:
        rnd += 1
        frac = min(1.0, max(0.0, budget_used()))
        B = dc.beam if dc.beam_end is None else int(round(dc.beam + (dc.beam_end - dc.beam) * frac))
        B = max(1, B)
        b_now = dc.branches if dc.width is None else max(1, int(round(dc.width / B)))
        if len(tips) > B:                               # adaptive beam: drop the worst tips
            tips = sorted(tips, key=lambda t: t.f)[:B]
        best = min(range(len(tips)), key=lambda i: tips[i].f)

        # children of all tips (one batch)
        kids, owner = [], []
        for i, t in enumerate(tips):
            nb = b_now * (dc.fovea_factor if i == best else 1)
            nb = min(nb, len(dirs))
            idxs = [(t.cursor + j) % len(dirs) for j in range(nb)]
            tdirs = dirs
            if dc.sb_boundary:
                rad = dc.sb_boundary_radius * t.s
                Fh = np.asarray(mem.F_hist)
                bad = [mem.U_hist[k] for k in np.flatnonzero(~np.isfinite(Fh))
                       if np.linalg.norm(mem.U_hist[k] - t.u) <= rad] if len(Fh) else []
                tdirs = project_directions(dirs, boundary_normal(t.u, bad, rad, cfg.eps),
                                           dc.sb_boundary_cos, cfg.eps)
            for di in idxs:
                kids.append(reflect_unit(t.u + t.s * tdirs[di])); owner.append(i)
            t.cursor = (t.cursor + nb) % len(dirs)
            if dc.memory_child and t.success:
                v = memory_guidance_vector(t.u, t.success, collections.deque(), cfg)
                n = np.linalg.norm(v)
                if n > cfg.eps:
                    kids.append(reflect_unit(t.u + t.s * v / n)); owner.append(i)
        fk = mem.evaluate(np.array(kids))

        # step adaptation per tip
        improved = [False] * len(tips)
        for k, i in enumerate(owner):
            if fk[k] < tips[i].f:
                improved[i] = True
        pool = []                                       # (f, u, parent index, is_child)
        for i, t in enumerate(tips):
            pool.append((t.f, t.u, i, False))
        for k, i in enumerate(owner):
            if np.isfinite(fk[k]):
                pool.append((float(fk[k]), kids[k], i, True))
        for i, t in enumerate(tips):
            t.s = min(t.s * cfg.c_plus, cfg.s_max) if improved[i] else max(t.s * cfg.c_minus, cfg.s_min)

        # selection: best B, mutually separated
        pool.sort(key=lambda r: r[0])
        new: List[Tip] = []
        for f, u, i, is_child in pool:
            if len(new) == B:
                break
            if not far_enough(u, new):
                continue
            parent = tips[i]
            if is_child:
                t = Tip(u.copy(), f, parent.s, parent.born, parent.cursor,
                        collections.deque(parent.success, maxlen=8))
                step = u - parent.u
                ns = np.linalg.norm(step)
                if ns > cfg.eps and np.isfinite(parent.f):
                    t.success.append((step / ns, float(parent.f - f)))
            else:
                t = parent
            if any(t is x for x in new):
                continue
            new.append(t)

        # relative and convergence pruning
        fb = min(t.f for t in new) if new else np.inf
        margin = dc.margin_start + (dc.margin_end - dc.margin_start) * frac
        keep, cut = [], 0
        for t in new:
            old = rnd - t.born >= dc.min_age
            worse = np.isfinite(fb) and (not np.isfinite(t.f) or t.f > fb * (1 + margin))
            conv = t.s <= cfg.s_min * (1 + 1e-12)
            if t.f == fb and not conv:
                keep.append(t)                          # the best tip is protected from relative pruning
            elif conv or (old and worse):
                cut += 1
            else:
                keep.append(t)

        # invalid pruning and regrowth
        bad = [t for t in keep if not np.isfinite(t.f)]
        keep = [t for t in keep if np.isfinite(t.f)]
        if bad:
            C = (seeded(dc.invalid_regrow * len(bad), dc.prior_pool_regrow * len(bad), [t.u for t in keep])
                 if prior is not None else qmc(dc.invalid_regrow * len(bad)))
            fc_ = mem.evaluate(C)
            for k in np.argsort(fc_, kind='stable'):
                if len(keep) == B or not np.isfinite(fc_[k]):
                    break
                if far_enough(C[k], keep):
                    keep.append(Tip(C[k].copy(), float(fc_[k]), cfg.s0, rnd))
            cut += len(bad)
        while len(keep) < B:
            if not any(np.isfinite(mem.F_hist)):
                C = (seeded(dc.invalid_regrow, dc.prior_pool_regrow, [t.u for t in keep])
                     if prior is not None else qmc(dc.invalid_regrow))
                fc_ = mem.evaluate(C)
                k = int(np.argmin(fc_))
                keep.append(Tip(C[k].copy(), float(fc_[k]), cfg.s0, rnd))
            else:
                keep.append(regrow(rnd, keep))
        tips = keep
        if trace is not None:
            trace.append({'round': rnd, 'f': [t.f for t in tips], 's': [t.s for t in tips],
                          'children': len(kids), 'cut': cut})
