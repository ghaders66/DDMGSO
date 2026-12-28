"""Result tables of the article and of the Supplementary Material.

Usage
    python analysis/make_tables.py

All values are computed from the files in data/. One CSV file per table is written to
data/results/tables/; file names carry the table numbers of the article and of the supplement.

Medians are given with 95 % percentile bootstrap intervals. Runs with matched designs are compared
with the exact Wilcoxon signed-rank test, independent runs with the Vargha-Delaney effect size and a
permutation test; p-values are adjusted with the Holm procedure within each table. PSO runs are not
matched with the D-DMGSO designs, so their paired results are descriptive.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from common import (CASE_B, DATA, IS_B, IS_COUNT_B, PIT, REGION, RESULTS, SEARCHES_B, TABLES, a12, a12_test, best_of_k,
                    final_fs, holm, median_ci, runs, spearman, traces, wilcoxon, wilson)


def write(name, frame, decimals=None):
    TABLES.mkdir(parents=True, exist_ok=True)
    if decimals:
        frame = frame.copy()
        for column, d in decimals.items():
            frame[column] = frame[column].map(lambda v: '' if pd.isna(v) else f'{v:.{d}f}')
    frame.to_csv(TABLES / f'{name}.csv', index=False, lineterminator='\n')
    print(f'\n{name}\n{frame.to_string(index=False)}')


def comparison(case, reference, others):
    """Reference configuration against the other configurations of one family of tests."""
    ref = final_fs(case, reference)
    rows, p = [], []
    for name in [reference] + others:
        x = final_fs(case, name)
        m, lo, hi = median_ci(x)
        row = dict(configuration=name, runs=len(x), median=m, ci_low=lo, ci_high=hi, best=x.min())
        if name != reference:
            row['reference_wins'] = f'{int((ref < x).sum())}/{len(x)}'
            row['p'] = wilcoxon(ref, x)
            p.append(row['p'])
        rows.append(row)
    for row, q in zip(rows[1:], holm(p)):
        row['p_holm'] = q
    return pd.DataFrame(rows)


FS4 = dict(median=4, ci_low=4, ci_high=4, best=4, p=6, p_holm=6)
REF_A, REF_PIT = 'D-DMGSO 600 + LR4 1000', 'census 3000 + LR4 1000'


def article_tables():
    write('table_11_budget_allocation', comparison(REGION, REF_A, [
        'D-DMGSO 300 + LR4 1300', 'D-DMGSO 600', 'D-DMGSO 3000', 'D-DMGSO 600 + LR4 2400',
        'D-DMGSO 3000 + LR4 1000', 'D-DMGSO 300']), FS4)
    write('table_12a_search_ablation', comparison(REGION, 'D-DMGSO 600', [
        'D-DMGSO 600, no seed expansion', 'D-DMGSO 600, no SB3', 'D-DMGSO 600, no prior', 'PSO 600']), FS4)
    write('table_12b_refinement_control', comparison(REGION, REF_A, ['PSO 600 + LR4 1000', 'PSO 600']), FS4)
    write('table_13_whole_pit', comparison(PIT, REF_PIT, [
        'census 1000 + LR4 1000', 'census 3000', 'census 1000', 'PSO 3000']), FS4)

    rows = []
    for s in SEARCHES_B:
        x, y = final_fs(CASE_B, f'{s} 600'), final_fs(CASE_B, f'{s} 600 + LR4 1000')
        m, lo, hi = median_ci(y)
        k = int((y <= IS_B).sum())
        q, a, b = wilson(k, len(y))
        rows.append(dict(search=s, search_median=np.median(x), refined_median=m, ci_low=lo, ci_high=hi, best=y.min(),
                         runs_at_or_below_IS=f'{k}/{len(y)}', proportion=q, wilson_low=a, wilson_high=b))
    write('table_14_case_B', pd.DataFrame(rows), dict(search_median=4, refined_median=4, ci_low=4, ci_high=4, best=4,
                                                     proportion=2, wilson_low=2, wilson_high=2))

    rows = []
    for k in range(1, 11):
        n = 600 * k + 1000
        rows.append({'k': k, 'evaluations': n, 'percent_of_IS': round(100 * n / IS_COUNT_B),
                     **{s: float(best_of_k(final_fs(CASE_B, f'{s} 600'), final_fs(CASE_B, f'{s} 600 + LR4 1000'),
                                           k, IS_B)[0]) for s in SEARCHES_B}})
    write('table_15_best_of_k', pd.DataFrame(rows), {s: 3 for s in SEARCHES_B})

    d = runs().groupby(['case', 'configuration'], sort=False)[['charged', 'rejected_by_Slide3', 'removed_by_screening']].sum()
    rows = []
    for case, phase, ours, pso in [
            (REGION, 'search 600', ['D-DMGSO 600'], 'PSO 600'),
            (REGION, 'LR4 1000', [REF_A], 'PSO 600 + LR4 1000'),
            (PIT, 'search 3000', ['census 3000'], 'PSO 3000'),
            (PIT, 'LR4 1000', [REF_PIT], None),
            (CASE_B, 'search 600', ['joint prior 600', 'slope prior 600', 'kinetic I 600'], 'PSO 600'),
            (CASE_B, 'LR4 1000', ['joint prior 600 + LR4 1000'], 'PSO 600 + LR4 1000')]:
        row = dict(case=case, phase=phase)
        for label, names in (('D-DMGSO', ours), ('PSO', [pso] if pso else [])):
            q = [d.loc[(case, n)] for n in names]
            for column, values in (
                    ('rejected_pct', [100 * v.rejected_by_Slide3 / v.charged for v in q]),
                    ('screened_pct', [100 * v.removed_by_screening / (v.charged + v.removed_by_screening) for v in q])):
                text = [f'{v:.1f}' for v in sorted(values)]
                row[f'{label}_{column}'] = '' if not text else text[0] if len(text) == 1 else f'{text[0]}-{text[-1]}'
        rows.append(row)
    write('table_16_rejected_and_screened', pd.DataFrame(rows))


def run_tables():
    d = runs()
    for name, case, columns in [
            ('table_S3_runs_case_A_search', REGION, ['D-DMGSO 300', 'D-DMGSO 600', 'D-DMGSO 3000',
             'D-DMGSO 600, no seed expansion', 'D-DMGSO 600, no SB3', 'D-DMGSO 600, no prior', 'PSO 600']),
            ('table_S4_runs_case_A_refined', REGION, ['D-DMGSO 300 + LR4 1300', REF_A, 'D-DMGSO 600 + LR4 2400',
             'D-DMGSO 3000 + LR4 1000', 'PSO 600 + LR4 1000']),
            ('table_S5_runs_whole_pit', PIT, ['census 1000', 'census 3000', 'PSO 3000', 'census 1000 + LR4 1000',
             REF_PIT]),
            ('table_S6_runs_case_B', CASE_B, [f'{s} 600{r}' for s in SEARCHES_B for r in ('', ' + LR4 1000')])]:
        t = d[d.case == case].pivot(index='run_id', columns='configuration', values='FS_Spencer')[columns]
        write(name, t.rename_axis(columns=None).reset_index())


def supplement_tables():
    B = {s: (final_fs(CASE_B, f'{s} 600'), final_fs(CASE_B, f'{s} 600 + LR4 1000')) for s in SEARCHES_B}
    rows = []
    for s, (x, y) in B.items():
        r = 100 * (x - y) / x
        rows.append(dict(search=s, improved=f'{int((y < x).sum())}/{len(x)}', median_pct=np.median(r), min_pct=r.min(),
                         max_pct=r.max(), spearman_search_refined=spearman(x, y)))
    write('table_S7_reduction_by_LR4', pd.DataFrame(rows),
          dict(median_pct=1, min_pct=1, max_pct=1, spearman_search_refined=2))

    rows = [dict(comparison=f'{s} vs {t}', A12=a12(B[s][1], B[t][1]), p=a12_test(B[s][1], B[t][1]))
            for s, t in combinations(SEARCHES_B, 2)]
    for row, q in zip(rows, holm([r['p'] for r in rows])):
        row['p_holm'] = q
    write('table_S8_pairwise_case_B', pd.DataFrame(rows), dict(A12=2, p=3, p_holm=3))

    rows = []
    for s, (x, y) in B.items():
        rank = np.argsort(np.argsort(x)) + 1
        rows += [dict(search=s, run_id=i, rank_of_search_FS=rank[i], FS_search=x[i], FS_after_LR4=y[i])
                 for i in np.flatnonzero(y <= IS_B)]
    write('table_S9_runs_reaching_IS', pd.DataFrame(rows), dict(FS_search=4, FS_after_LR4=4))

    rows = []
    for label, case, name in [('A study region, D-DMGSO 3000', REGION, 'D-DMGSO 3000'),
                              ('A whole pit, census 3000', PIT, 'census 3000'),
                              ('B, joint prior 600', CASE_B, 'joint prior 600'), ('B, PSO 600', CASE_B, 'PSO 600')]:
        F = traces(case, name)
        for w in (150, 200, 300):
            for eps in (0.003, 0.005):
                k = [q for q in (switch_point(f, w, eps) for f in F) if q]
                q = np.percentile(k, [25, 50, 75]) if k else [np.nan] * 3
                rows.append(dict(trace=label, window=w, epsilon_pct=100 * eps, fired=f'{len(k)}/{len(F)}',
                                 median=q[1], q25=q[0], q75=q[2]))
    write('table_S10_saturation_rule', pd.DataFrame(rows), dict(epsilon_pct=1, median=1, q25=1, q75=1))

    c = pd.read_csv(DATA / 'screening' / 'caseB_kinetic_screening.csv')
    rows = []
    for scale, g in c.groupby('scale_R_m'):
        low = g.loc[g.groupby(['x_m', 'y_m']).kinetic_FS.idxmin()]
        rows.append(dict(scale_R_m=scale, records=len(g), cells=len(low), planar=int((low.mechanism == 'planar').sum()),
                         wedge=int((low.mechanism == 'wedge').sum()), minimum_analytical_FS=low.kinetic_FS.min(),
                         cells_FS_up_to_1_5=int((low.kinetic_FS <= 1.5).sum())))
    write('table_S11_kinetic_screening', pd.DataFrame(rows), dict(minimum_analytical_FS=3))

    codes = [pd.read_csv(RESULTS / f'FS_response_grid_case{case}_codes.csv', dtype={'Slide3_result': str}).assign(case=case)
             for case in 'AB']
    write('table_S12_response_grid_codes', pd.concat(codes)[['case', 'Slide3_result', 'nodes']])

    rows = []
    for case in 'AB':
        g = pd.read_csv(RESULTS / f'FS_response_grid_case{case}.csv')
        z = g.pivot(index='depth_factor_lambda', columns='shift_along_strike_m', values='FS_Spencer').to_numpy()
        valid = np.isfinite(z)
        e = np.abs(z[1:-1] - (z[:-2] + z[2:]) / 2)
        e = e[np.isfinite(e)]
        rows.append(dict(case=case, nodes=z.size, valid=int(valid.sum()), rejected=int((~valid).sum()),
                         FS_centre=z[10, 10], FS_minimum=np.nanmin(z), depth_triplets=len(e),
                         roughness_median=np.median(e) if len(e) else np.nan,
                         roughness_p90=np.percentile(e, 90) if len(e) else np.nan))
    write('response_grid_summary', pd.DataFrame(rows), dict(roughness_median=4, roughness_p90=4))

    rows = []
    for case, ref, others in [
            (REGION, REF_A, ['D-DMGSO 300', 'D-DMGSO 600', 'D-DMGSO 3000', 'D-DMGSO 300 + LR4 1300',
                             'D-DMGSO 600 + LR4 2400', 'D-DMGSO 3000 + LR4 1000', 'PSO 600 + LR4 1000', 'PSO 600']),
            (REGION, 'D-DMGSO 600', ['D-DMGSO 600, no seed expansion', 'D-DMGSO 600, no SB3', 'D-DMGSO 600, no prior',
                                     'PSO 600']),
            (PIT, REF_PIT, ['census 1000 + LR4 1000', 'census 3000', 'census 1000', 'PSO 3000'])]:
        x = final_fs(case, ref)
        for name in others:
            y = final_fs(case, name)
            row = dict(reference=ref, compared=name)
            for tau in (0.0, 0.003, 0.005):
                d = (y - x) / x
                tie = np.abs(d) <= tau
                row[f'tau_{100 * tau:.1f}_pct'] = f'{int(((d > 0) & ~tie).sum())}/{int(tie.sum())}/{int(((d < 0) & ~tie).sum())}'
            rows.append(row)
    write('table_S13_wins_ties_losses', pd.DataFrame(rows))

    rows = []
    for case, x, y in [(REGION, 'D-DMGSO 600', 'PSO 600'), (REGION, REF_A, 'PSO 600 + LR4 1000'), (REGION, REF_A, 'PSO 600'),
                       (PIT, 'census 3000', 'PSO 3000'), (PIT, REF_PIT, 'PSO 3000')]:
        u, v = final_fs(case, x), final_fs(case, y)
        rows.append(dict(case=case, first=x, second=y, A12=a12(u, v), p=a12_test(u, v)))
    write('unpaired_comparisons_with_PSO', pd.DataFrame(rows), dict(A12=2, p=4))

    g = runs().groupby(['case', 'configuration'], sort=False)
    t = g[['charged', 'rejected_by_Slide3', 'removed_by_screening', 'cache_hits', 'proposals', 'batches']].sum()
    t.insert(0, 'runs', g.size())
    t.insert(3, 'rejected_pct', (100 * t.rejected_by_Slide3 / t.charged).round(1))
    write('table_S14_evaluation_accounting', t.reset_index())


def switch_point(F, w, eps):
    """First evaluation k (counted from 1) with (F[k-w] - F[k]) / F[k] < eps, or None."""
    for k in range(w, len(F)):
        if np.isfinite(F[k - w]) and (F[k - w] - F[k]) / F[k] < eps:
            return k + 1
    return None


if __name__ == '__main__':
    article_tables()
    run_tables()
    supplement_tables()
