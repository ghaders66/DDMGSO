"""Search and refinement methods of the study, compared under identical accounting.

All methods work in the unit cube and call ``objective.batch(U)`` with whole sets of
candidates, so one Slide3 computation serves a complete round, swarm or probe set.

Registered methods (the keys are the names used in the run logs)
----------------------------------------------------------------
dendrite_slope_sb3_core_exp    D-DMGSO, slope prior, SB3, seed expansion (Case A study region)
dendrite_slope_sb3_core        ablation: without seed expansion
abl_no_sb3                     ablation: without search boundary sensing
abl_no_prior                   ablation: without prior (plain low-discrepancy design)
dendrite_jnt_sb3_core_exp      D-DMGSO with the joint-alignment prior (Case B)
dendrite_kin_sb3_core_exp      D-DMGSO with the kinetic I prior (Case B)
dendrite_kin2_sb3_core_exp     D-DMGSO with the kinetic II prior (Case B)
dendrite_census_tgt            slope-targeted census + regional D-DMGSO (Case A whole pit)
pso20                          particle swarm optimisation, 20 particles
lr_coarse_fine                 LR4 coarse-to-fine refinement (used on the NurbsMultiDisplace family)
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .core import DMGSOConfig, dmgso_optimize


def _reflect(P: np.ndarray) -> np.ndarray:
    y = np.mod(P, 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


# Particle swarm optimisation (reference method)


def run_pso(obj, D: int, seed: int, population: int = 20, chi: float = 0.7298437881283576,
            c: float = 2.05, v0: float = 0.1) -> None:
    """Constriction-factor PSO (Clerc and Kennedy, 2002) with reflective bounds; one
    batch per generation. The pseudo-random stream is NumPy's default_rng(seed)."""
    rng = np.random.default_rng(seed)
    X = rng.random((population, D))
    V = rng.uniform(-v0, v0, X.shape)
    P = X.copy()
    PF = obj.batch(X)
    while True:
        g = P[int(np.argmin(PF))].copy()
        V = chi * (V + c * rng.random(X.shape) * (P - X) + c * rng.random(X.shape) * (g - X))
        prop = X + V
        X = _reflect(prop)
        V[(prop < 0) | (prop > 1)] = 0.0
        F = obj.batch(X)
        better = F < PF
        P[better], PF[better] = X[better], F[better]


# Budget stages and sub-boxes


class _StageDone(BaseException):
    """A stage reached its share of the charged-evaluation budget."""


class _Stage:
    """View of the shared objective limited to `limit` total charged evaluations
    (counted on the shared objective) and optionally to a sub-box of the unit cube."""

    def __init__(self, obj, limit=None, centre=None, half_width=None):
        self.obj, self.limit = obj, limit
        self.lo = self.hi = None
        if centre is not None:
            self.lo = np.clip(centre - half_width, 0.0, 1.0)
            self.hi = np.clip(centre + half_width, 0.0, 1.0)
        self.proposal_limit = obj.proposal_limit

    def _map(self, Z):
        return Z if self.lo is None else self.lo + np.asarray(Z) * (self.hi - self.lo)

    def unmap(self, U):
        return U if self.lo is None else (np.asarray(U) - self.lo) / np.maximum(self.hi - self.lo, 1e-12)

    def batch(self, Z):
        if self.limit is not None and self.obj.calls >= self.limit:
            raise _StageDone()
        return self.obj.batch(self._map(np.atleast_2d(Z)))

    def scalar(self, z):
        return float(self.batch(np.asarray(z)[None, :])[0])


class _MappedPrior:
    """Prior evaluated on the physical unit-cube vectors of a sub-box stage."""

    def __init__(self, prior, stage):
        self.prior, self.stage = prior, stage

    def __call__(self, U):
        return self.prior(self.stage._map(np.atleast_2d(U)))


def _plan_centroid(family, index, u):
    """Plan centroid of the buried part of the surface u (None if nothing is buried)."""
    V, F = family.generate(np.clip(u, 0.0, 1.0))
    c = V[F].mean(axis=1)
    d = index.ground_at(c[:, 0], c[:, 1]) - c[:, 2]
    ok = np.isfinite(d) & (d > 0.5)
    return c[ok, :2].mean(axis=0) if ok.any() else None


# D-DMGSO

# Configuration of D-DMGSO used for all searches of the study
DDMGSO_SETTINGS = dict(beam=6, beam_end=3, width=18, n_init=24, sb_boundary=True, seed_expand=True)


def _make_prior(kind, family):
    if not kind:
        return None
    from .problems import load_index
    from .prior import JointPrior, KineticPrior, SlopePrior
    idx = load_index()
    if kind == 'joint':
        return JointPrior(family, idx)
    if kind == 'kinetic':
        return KineticPrior(family, idx)
    if kind == 'kinetic2':
        return KineticPrior(family, idx, nonlinear_hb=True)
    return SlopePrior(family, idx)


def run_dendrite(obj, D, seed, use_prior=False, **kw):
    from .dendrite import DendriteConfig, dendritic_dmgso
    prior = _make_prior(use_prior, obj.family)
    dendritic_dmgso(obj.batch, D, DendriteConfig(**kw), run_id=seed,
                    budget_used=lambda: obj.calls / obj.budget, prior=prior)


# Whole-pit search: slope-targeted census and regional D-DMGSO


def run_dendrite_census(obj, D, seed, M=16, sep=400.0, pool=12000, per_region=200, member_r=300.0,
                        census_batch=500, keep=4, shares=(0.30, 0.30, 0.40), hw=0.15, ab_dims=(0, 1, 2, 3),
                        keep_init=24, census_share=0.40, tgt_kw=None, **kw):
    """1. A slope-targeted pool of candidates is ranked by the slope prior (no solver call).
    2. Up to M regions are formed from the plan centroids of the best candidates
       (representatives at least `sep` apart; members within `member_r`).
    3. Census: the members of all regions are evaluated round-robin in large batches,
       up to `census_share` of the budget.
    4. The `keep` best regions are searched with D-DMGSO inside a sub-box of the end-point
       parameters (half-width `hw`) around the best surface of the region, started from
       its best census surfaces; after each stage (budget shares `shares`) the worse half
       of the regions is dropped."""
    from .dendrite import DendriteConfig, dendritic_dmgso
    from .evaluators import BudgetExhausted
    from .prior import SlopePrior
    from .problems import load_index
    from .targeted import SlopeTargetedPool
    fam = getattr(obj.family, 'inner', obj.family)
    idx = load_index()
    prior = SlopePrior(obj.family, idx)
    C = SlopeTargetedPool(obj.family, idx, **(tgt_kw or {})).pool(seed, pool, D)
    sc = prior(C)
    order = [k for k in np.argsort(-sc, kind='stable') if np.isfinite(sc[k])]
    cen = {}
    reps, cents = [], []
    for k in order:                                    # region representatives
        c = _plan_centroid(fam, idx, C[k]); cen[k] = c
        if c is not None and all(np.hypot(*(c - q)) >= sep for q in cents):
            reps.append(k); cents.append(c)
        if len(reps) == M:
            break
    members = {i: [] for i in range(len(reps))}       # census candidates per region (best prior first)
    for k in order:
        c = cen.get(k)
        if c is None:
            c = cen[k] = _plan_centroid(fam, idx, C[k])
        if c is None:
            continue
        i = int(np.argmin([np.hypot(*(c - q)) for q in cents]))
        if np.hypot(*(c - cents[i])) <= member_r and len(members[i]) < per_region:
            members[i].append(k)
        if all(len(v) >= per_region for v in members.values()):
            break
    hist = {i: [] for i in members}
    flat = [(i, k) for i in members for k in members[i]]
    if census_share is not None:                       # round-robin over regions, capped share of the budget
        rr = [(i, members[i][j]) for j in range(per_region) for i in members if j < len(members[i])]
        flat = rr[: int(census_share * obj.budget)]
    for a in range(0, len(flat), census_batch):        # census in large batches
        chunk = flat[a:a + census_batch]
        v = obj.batch(np.array([C[k] for _, k in chunk]))
        for (i, k), f in zip(chunk, v):
            if np.isfinite(f):
                hist[i].append((float(f), C[k].copy()))
    obj.census = {i: min((f for f, _ in hist[i]), default=None) for i in hist}
    cfg_kw = dict(DDMGSO_SETTINGS)
    cfg_kw.update(kw)
    B = obj.budget
    best_of = lambda i: min((f for f, _ in hist[i]), default=np.inf)        # noqa: E731

    def run_region(i, limit, rid):
        bf, bu = min(hist[i], key=lambda t: t[0])
        c = np.full(D, 0.5); h = np.full(D, 0.5)
        for d in ab_dims:
            c[d] = bu[d]; h[d] = hw
        st = _Stage(obj, limit=limit, centre=c, half_width=h)
        start, span = obj.calls, max(1, limit - obj.calls)

        def tracked(Z):
            v = st.batch(Z)
            U = st._map(np.atleast_2d(Z))
            hist[i].extend((float(f), u.copy()) for f, u in zip(v, U) if np.isfinite(f))
            return v
        sel = []
        for f, u in sorted(hist[i], key=lambda t: t[0]):
            inside = all(abs(u[d] - c[d]) <= h[d] for d in ab_dims)
            if inside and all(np.linalg.norm(u - w) >= 0.02 for w in sel):
                sel.append(u)
            if len(sel) == keep_init:
                break
        try:
            dendritic_dmgso(tracked, D, DendriteConfig(**cfg_kw), run_id=rid,
                            budget_used=lambda: (obj.calls - start) / span, prior=_MappedPrior(prior, st),
                            init_U=st.unmap(np.array(sel)) if sel else None)
        except _StageDone:
            pass

    alive = [i for i in sorted(hist, key=best_of) if np.isfinite(best_of(i))][:keep]
    if not alive:
        raise BudgetExhausted()
    rest = B - obj.calls
    for stage, share in enumerate(shares):
        last = stage == len(shares) - 1 or len(alive) == 1
        per = int(share * rest / len(alive))
        for n, i in enumerate(alive):
            lim = (B + 1) if (last and n == len(alive) - 1) else obj.calls + per
            run_region(i, lim, seed * 100 + 10 * stage + i)
        if last:
            break
        alive = sorted(alive, key=best_of)[: max(1, len(alive) // 2)]
    raise BudgetExhausted()


# LR4: coarse-to-fine refinement with the core DMGSO


def run_lr_coarse_fine(obj, D, seed, share_coarse=0.35, s0_coarse=0.25, s0_fine=0.2, fine_sense_k=20):
    """The family must be NurbsMultiDisplace (possibly wrapped). The coarse field is
    optimised with `share_coarse` of the budget, then the fine field starts from the best
    surface so far with the remaining budget. Both levels start from w = 0.5, i.e. from the
    search surface; the fine level probes `fine_sense_k` directions per iteration in
    rotation and reuses the measured slopes."""
    fam = getattr(obj.family, 'inner', obj.family)
    sl = fam.slices
    best = {'f': np.inf, 'u': np.full(D, 0.5)}

    def make_batch(level_sl, base_u):
        def fb(Z):
            Z = np.atleast_2d(Z)
            U = np.repeat(base_u[None, :], len(Z), axis=0)
            U[:, level_sl] = Z
            v = obj.batch(U)
            k = int(np.argmin(v))
            if v[k] < best['f']:
                best['f'], best['u'] = float(v[k]), U[k].copy()
            return v
        return fb
    B = obj.budget
    lim = int(share_coarse * B)
    n0 = sl[0].stop - sl[0].start
    fb0 = make_batch(sl[0], np.full(D, 0.5))

    def fb0_stage(Z):
        if obj.calls >= lim:
            raise _StageDone()
        return fb0(Z)
    try:
        dmgso_optimize(lambda z: float(fb0_stage(z)[0]), np.zeros(n0), np.ones(n0),
                       DMGSOConfig(FE_budget=lim, n_init=1, s0=s0_coarse), run_id=0,
                       x0=np.full(n0, 0.5), f_batch=fb0_stage)
    except _StageDone:
        pass
    for L in range(1, len(sl)):                       # finer levels start from the best surface so far
        base_u = best['u'].copy()
        n1 = sl[L].stop - sl[L].start
        fb1 = make_batch(sl[L], base_u)
        dmgso_optimize(lambda z: float(fb1(z)[0]), np.zeros(n1), np.ones(n1),
                       DMGSOConfig(FE_budget=B, n_init=1, s0=s0_fine, sb_sense_k=fine_sense_k, sb_slope_memory=True),
                       run_id=0, x0=np.full(n1, 0.5), f_batch=fb1)


# Registry

_TGT = dict(smooth_m=60.0, p=2.0, min_slope=15.0, rel_gamma=(-20.0, 80.0), max_turn_deg=20.0, L_range=(200.0, 900.0))

METHODS: Dict[str, Callable] = {
    'dendrite_slope_sb3_core_exp': lambda o, D, s: run_dendrite(o, D, s, use_prior=True, **DDMGSO_SETTINGS),
    'dendrite_slope_sb3_core': lambda o, D, s: run_dendrite(o, D, s, use_prior=True,
                                                            **{**DDMGSO_SETTINGS, 'seed_expand': False}),
    'abl_no_sb3': lambda o, D, s: run_dendrite(o, D, s, use_prior=True, **{**DDMGSO_SETTINGS, 'sb_boundary': False}),
    'abl_no_prior': lambda o, D, s: run_dendrite(o, D, s, use_prior=False, **DDMGSO_SETTINGS),
    'dendrite_jnt_sb3_core_exp': lambda o, D, s: run_dendrite(o, D, s, use_prior='joint', **DDMGSO_SETTINGS),
    'dendrite_kin_sb3_core_exp': lambda o, D, s: run_dendrite(o, D, s, use_prior='kinetic', **DDMGSO_SETTINGS),
    'dendrite_kin2_sb3_core_exp': lambda o, D, s: run_dendrite(o, D, s, use_prior='kinetic2', **DDMGSO_SETTINGS),
    'dendrite_census_tgt': lambda o, D, s: run_dendrite_census(o, D, s, tgt_kw=_TGT),
    'pso20': lambda o, D, s: run_pso(o, D, s, population=20),
    'lr_coarse_fine': lambda o, D, s: run_lr_coarse_fine(o, D, s),
}
