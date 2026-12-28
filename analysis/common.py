"""Data access, statistics and figure settings shared by the analysis scripts."""
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = DATA / 'results'
TABLES = RESULTS / 'tables'
FIGURES = ROOT / 'outputs' / 'figures'

REGION, PIT, CASE_B = 'A study region', 'A whole pit', 'B'
SEARCHES_B = ['joint prior', 'slope prior', 'kinetic I', 'kinetic II', 'PSO']

# results of the Intelligent Search (IS) of Slide3 and number of surfaces it evaluated
IS_REGION, IS_PIT, IS_B = 1.0310, 1.0033, 1.3379
IS_COUNT_A, IS_COUNT_B = 12976, 12980


# ---------------------------------------------------------------- data access
_runs = None


def runs():
    """Table of all runs (data/results/per_run_FS.csv)."""
    global _runs
    if _runs is None:
        _runs = pd.read_csv(RESULTS / 'per_run_FS.csv')
    return _runs


def final_fs(case, configuration):
    """Final FS of the runs of one configuration, ordered by run identifier."""
    d = runs()
    d = d[(d.case == case) & (d.configuration == configuration)].sort_values('run_id')
    if d.empty:
        raise KeyError((case, configuration))
    return d.FS_Spencer.to_numpy()


def traces(case, configuration):
    """Best FS after every charged evaluation, one row per run; inf before the first valid FS."""
    t = pd.read_csv(RESULTS / 'best_so_far_traces.csv')
    t = t[(t.case == case) & (t.configuration == configuration)]
    d = runs()
    d = d[(d.case == case) & (d.configuration == configuration)].sort_values('run_id')
    out = np.full((len(d), int(d.budget.iloc[0])), np.inf)
    for row, run in enumerate(d.run_id):
        for k, fs in t[t.run_id == run][['evaluation', 'best_FS']].itertuples(index=False):
            out[row, int(k) - 1:] = fs
    return out


def joined_traces(case, search, refinement):
    """Traces of the search followed by the refinement, on the common axis of charged evaluations."""
    a, b = traces(case, search), traces(case, refinement)
    return np.hstack([a, np.minimum(b, a[:, -1:])])


def read_mesh(name):
    """Vertices and triangles of a slip surface in data/surfaces/ (OBJ format)."""
    v, f = [], []
    for line in (DATA / 'surfaces' / name).read_text(encoding='utf-8').splitlines():
        if line.startswith('v '):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            f.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f, int)


# ---------------------------------------------------------------- statistics
def median_ci(x, n=10000):
    """Median and 95 % percentile bootstrap interval (n resamples, fixed generator)."""
    x = np.asarray(x)
    rng = np.random.default_rng(0)
    b = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return float(np.median(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test with the exact null distribution; zero differences omitted."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w, mean = ranks[d > 0].sum(), len(d) * (len(d) + 1) / 4
    dist = np.zeros(int(ranks.sum()) + 1)
    dist[0] = 1
    for r in ranks:
        dist = dist + np.concatenate([np.zeros(r), dist[:-r]])
    values = np.arange(len(dist))
    return float(dist[np.abs(values - mean) >= abs(w - mean) - 1e-9].sum() / dist.sum())


def a12(x, y):
    """Vargha-Delaney probability that a value of x is lower than a value of y (ties count one half)."""
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] < y[None, :]) + 0.5 * (x[:, None] == y[None, :])).mean())


def a12_test(x, y, n=20000):
    """Permutation p-value of A12 = 0.5 for two independent samples (fixed generator)."""
    z = np.concatenate([x, y])
    observed = abs(a12(x, y) - 0.5)
    rng = np.random.default_rng(0)
    count = 0
    for _ in range(n):
        rng.shuffle(z)
        count += abs(a12(z[:len(x)], z[len(x):]) - 0.5) >= observed - 1e-12
    return count / n


def holm(p):
    """Holm step-down adjustment of a family of p-values."""
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adjusted, running = np.empty(m), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adjusted[k] = running
    return adjusted


def wilson(k, n, z=1.96):
    """Proportion k/n with the Wilson score interval."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def best_of_k(search, refined, k, targets):
    """Probability that the refined FS of the best of k searches is at most a target value.

    The k runs are a random subset of the recorded runs and only the run with the lowest search FS
    is refined. With the runs ranked by search FS (r = 0 lowest), run r is selected in
    C(n - r - 1, k - 1) of the C(n, k) subsets, which gives the probability without sampling.
    """
    n = len(search)
    ranked = np.asarray(refined)[np.argsort(search, kind='stable')]
    weights = np.array([comb(n - r - 1, k - 1) for r in range(n)], float) / comb(n, k)
    return weights @ (ranked[:, None] <= np.atleast_1d(targets)[None, :])


def spearman(x, y):
    """Spearman rank correlation of two samples without ties."""
    r = [np.argsort(np.argsort(v)) for v in (x, y)]
    return float(np.corrcoef(*r)[0, 1])
