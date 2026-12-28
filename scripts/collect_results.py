"""Collect the processed results of the article from the run logs.

Usage
    python scripts/collect_results.py [results folder]

Reads the study folders of the run logs (default: results/) and writes to data/results/:

    experiments.csv            one row per experiment: case, name used in the article, study folder,
                               method name in the logs, number of runs, budget
    per_run_FS.csv             final factor of safety and evaluation counts of every run
    best_so_far_traces.csv     best factor of safety found so far; only the evaluations at which the
                               value improves are stored
    FS_response_grid_case*.csv factors of safety and Slide3 result codes of the response grids
    bend_sensitivity.csv       refinements of five Case B surfaces with different bend limits

Slide3 returns negative result codes for surfaces without a valid factor of safety.
"""
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'
OUT = ROOT / 'data' / 'results'

CORE = 'dendrite_slope_sb3_core_exp'
LR4 = 'lr_coarse_fine'
SA, SF, SB = 'slide3pf_nurbs11_', 'slide3pf_nurbs11full_', 'slide3pf_nurbs11_m1s_'
R = 'slide3_refine_base_'
REGION, PIT, B = 'A study region', 'A whole pit', 'B'

# case, configuration, stage, start configuration of the refinement, study folder, method in the logs
EXPERIMENTS = [
    (REGION, 'D-DMGSO 300', 'search', '', SA + 'B300', CORE),
    (REGION, 'D-DMGSO 600', 'search', '', SA + 'B600', CORE),
    (REGION, 'D-DMGSO 3000', 'search', '', SA + 'B3000', CORE),
    (REGION, 'D-DMGSO 600, no seed expansion', 'search', '', SA + 'B600', 'dendrite_slope_sb3_core'),
    (REGION, 'D-DMGSO 600, no SB3', 'search', '', SA + 'B600', 'abl_no_sb3'),
    (REGION, 'D-DMGSO 600, no prior', 'search', '', SA + 'B600', 'abl_no_prior'),
    (REGION, 'PSO 600', 'search', '', SA + 'B600', 'pso20'),
    (REGION, 'D-DMGSO 300 + LR4 1300', 'refinement', 'D-DMGSO 300', R + 'core_exp_B300_multi_B1300', LR4),
    (REGION, 'D-DMGSO 600 + LR4 1000', 'refinement', 'D-DMGSO 600', R + 'core_exp_B600_multi_B1000', LR4),
    (REGION, 'D-DMGSO 600 + LR4 2400', 'refinement', 'D-DMGSO 600', R + 'core_exp_B600_multi_B2400', LR4),
    (REGION, 'D-DMGSO 3000 + LR4 1000', 'refinement', 'D-DMGSO 3000', R + 'core_exp_B3000_multi_B1000', LR4),
    (REGION, 'PSO 600 + LR4 1000', 'refinement', 'PSO 600', R + 'pso_B600_multi_B1000', LR4),
    (PIT, 'census 1000', 'search', '', SF + 'B1000', 'dendrite_census_tgt'),
    (PIT, 'census 3000', 'search', '', SF + 'B3000', 'dendrite_census_tgt'),
    (PIT, 'PSO 3000', 'search', '', SF + 'B3000', 'pso20'),
    (PIT, 'census 1000 + LR4 1000', 'refinement', 'census 1000', R + 'tgt_full_B1000_multi_B1000', LR4),
    (PIT, 'census 3000 + LR4 1000', 'refinement', 'census 3000', R + 'tgt_full_B3000_multi_B1000', LR4),
]
for _name, _method, _tag in [('joint prior', 'dendrite_jnt_sb3_core_exp', 'jnt'), ('slope prior', CORE, 'slope'),
                             ('kinetic I', 'dendrite_kin_sb3_core_exp', 'kin'),
                             ('kinetic II', 'dendrite_kin2_sb3_core_exp', 'kin2'), ('PSO', 'pso20', 'pso')]:
    EXPERIMENTS += [
        (B, f'{_name} 600', 'search', '', SB + 'B600', _method),
        (B, f'{_name} 600 + LR4 1000', 'refinement', f'{_name} 600', R + f'{_tag}_m1s_B600_multi_B1000', LR4)]
BEND = [('none', R + 'best5_m1s_multi_B1000')] + [(a, R + f'best5_m1s_multi_bend{a}_B1000') for a in ('50', '35', '25')]
EXPERIMENTS += [(B, 'five surfaces + LR4 1000, ' + ('no bend limit' if a == 'none' else f'bend <= {a} deg'),
                 'bend study', '', folder, LR4) for a, folder in BEND]
# surfaces 0-4 of the bend study: search and run identifier
BEND_START = [('joint prior', 4), ('PSO', 8), ('kinetic I', 4), ('kinetic II', 1), ('slope prior', 1)]


def study(folder, method):
    rows = json.loads((RES / folder / 'study.json').read_text())
    return {int(r['seed']): r for r in rows if r['method'] == method}


def read_log(folder, method, run):
    """Event counts, charged batches and the improvements of the best FS of one run."""
    kinds, batches, best, steps = Counter(), set(), float('inf'), []
    with open(RES / folder / 'runs' / f'{method}_seed{run:03d}.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            kinds[r['kind']] += 1
            if r['kind'] in ('solver', 'solver_rejected'):
                batches.add(r['batch'])
            if r['kind'] == 'solver' and r['fs'] is not None and r['fs'] < best:
                best = r['fs']
                steps.append((r['call'], best))
    return kinds, len(batches), steps


def write(name, header, rows):
    with open(OUT / name, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    print(f'{name}: {len(rows)} rows')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    experiments, runs, traces = [], [], []
    for case, name, stage, start, folder, method in EXPERIMENTS:
        summary = study(folder, method)
        budget = next(iter(summary.values()))['budget']
        experiments.append([case, name, stage, start, folder, method, len(summary), budget])
        for run, r in sorted(summary.items()):
            kinds, batches, steps = read_log(folder, method, run)
            valid, rejected = kinds['solver'], kinds['solver_rejected']
            if valid + rejected != r['solver_calls']:
                raise ValueError(f'{folder}, run {run}: charged evaluations differ between log and summary')
            if steps[-1][1] != r['best_fs']:
                raise ValueError(f'{folder}, run {run}: best FS differs between log and summary')
            runs.append([case, name, stage, run, r['best_fs'], budget, valid + rejected, valid, rejected,
                         kinds['geometry_rejected'], kinds['cache'], sum(kinds.values()), batches])
            traces += [[case, name, stage, run, call, fs] for call, fs in steps]
    write('experiments.csv', ['case', 'configuration', 'stage', 'start_configuration', 'study_folder',
                              'method_in_logs', 'runs', 'budget'], experiments)
    write('per_run_FS.csv', ['case', 'configuration', 'stage', 'run_id', 'FS_Spencer', 'budget', 'charged', 'valid',
                             'rejected_by_Slide3', 'removed_by_screening', 'cache_hits', 'proposals', 'batches'], runs)
    write('best_so_far_traces.csv', ['case', 'configuration', 'stage', 'run_id', 'evaluation', 'best_FS'], traces)

    rows = []
    for limit, folder in BEND:
        for s, r in sorted(study(folder, LR4).items()):
            rows.append([s, BEND_START[s][0], BEND_START[s][1], limit, r['base_fs'], r['best_fs'], r['solver_calls']])
    write('bend_sensitivity.csv', ['surface', 'search', 'run_id', 'bend_limit_deg', 'FS_after_search', 'FS_after_LR4',
                                   'charged'], rows)

    for case, tag in (('A', 'ex4'), ('B', 'm1s')):
        grid = json.loads((RES / f'fs_landscape_{tag}' / 'grid.json').read_text())
        rows = [[round(v['lam'], 2), round(v['s'], 1), '' if v['fs'] is None else v['fs'],
                 'valid' if v['fs'] is not None else 'rejected']
                for _, v in sorted(grid.items(), key=lambda kv: tuple(map(int, kv[0].split(','))))]
        write(f'FS_response_grid_case{case}.csv',
              ['depth_factor_lambda', 'shift_along_strike_m', 'FS_Spencer', 'status'], rows)
        codes = Counter()
        for p in glob.glob(str(RES.parent / 'slide3_batches' / f'fs_landscape_{tag}' / 'B*' / 'result.json')):
            codes.update('valid' if s['fs'] > 0 else str(int(s['fs'])) for s in json.loads(Path(p).read_text())['surfaces'])
        write(f'FS_response_grid_case{case}_codes.csv', ['Slide3_result', 'nodes'], sorted(codes.items()))


if __name__ == '__main__':
    main()
