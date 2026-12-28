"""Determinism of DMGSO, D-DMGSO and the refinement loop on analytic test functions.

Each optimizer is run twice with the same configuration and run identifier; the sequences of
evaluated points must be identical. A different run identifier must give a different sequence.
Run with:  python -m pytest tests   or   python tests/test_determinism.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmgso.core import DMGSOConfig, dmgso_optimize            # noqa: E402
from ddmgso.dendrite import DendriteConfig, dendritic_dmgso     # noqa: E402


class Budget(BaseException):
    pass


def objective(U):
    """Shifted Rastrigin-type function with an inadmissible region (returns inf there)."""
    U = np.atleast_2d(U)
    Z = 10.0 * (U - 0.37)
    f = 10 * Z.shape[1] + (Z ** 2 - 10 * np.cos(2 * np.pi * Z)).sum(axis=1)
    f[U[:, 0] + U[:, 1] > 1.6] = np.inf
    return f


def run_core(run_id, D=12, budget=400, **kw):
    seen = []

    def fb(X):
        seen.extend(map(tuple, np.round(X, 15)))
        return objective(X)
    dmgso_optimize(lambda x: float(fb(np.atleast_2d(x))[0]), np.zeros(D), np.ones(D),
                   DMGSOConfig(FE_budget=budget, **kw), run_id=run_id, f_batch=fb)
    return seen


def run_dendrite(run_id, D=11, budget=400, prior=True):
    seen = []

    def fb(U):
        if len(seen) >= budget:
            raise Budget()
        seen.extend(map(tuple, np.round(U, 15)))
        return objective(U)
    score = (lambda U: -np.abs(np.atleast_2d(U) - 0.4).sum(axis=1)) if prior else None
    try:
        dendritic_dmgso(fb, D, DendriteConfig(beam=6, beam_end=3, width=18, n_init=24, sb_boundary=True,
                                              seed_expand=True), run_id=run_id,
                        budget_used=lambda: len(seen) / budget, prior=score)
    except Budget:
        pass
    return seen


def test_core_deterministic():
    assert run_core(3) == run_core(3)
    assert run_core(3) != run_core(4)


def test_core_rotating_sensing_deterministic():
    kw = dict(D=40, sb_sense_k=20, sb_slope_memory=True, s0=0.2)
    assert run_core(0, **kw) == run_core(0, **kw)


def test_dendrite_deterministic():
    assert run_dendrite(5) == run_dendrite(5)
    assert run_dendrite(5) != run_dendrite(6)


def test_dendrite_without_prior_deterministic():
    assert run_dendrite(2, prior=False) == run_dendrite(2, prior=False)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(name, 'passed')
