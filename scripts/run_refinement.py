"""LR4 refinement of the final surfaces of a global search with the Slide3 engine.

Usage
    python scripts/run_refinement.py <base.json> <budget> <runs, e.g. 0-19> [--full] [--maxbend DEG]

base.json   {run: {"fs": ..., "u": eleven NURBS parameters}}: the search surfaces to refine
            (written by scripts/select_starting_surfaces.py)
--full      the search surfaces come from the whole-model family (nurbs11full)
--maxbend   reject refined surfaces whose bend exceeds DEG degrees (bend-sensitivity study)

Results: results/slide3_refine_<base name>_multi[_bend<DEG>]_B<budget>/
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from ddmgso import problems as P                                  # noqa: E402
from ddmgso.families import NurbsMultiDisplace, PrefilteredFamily  # noqa: E402
from ddmgso.harness import run_one                                # noqa: E402
from ddmgso.slide3.engine import Slide3EngineSolver               # noqa: E402
from run_search import run_with_outages, store                    # noqa: E402

METHOD = 'lr_coarse_fine'


def main():
    args = sys.argv[1:]
    maxbend = None
    if '--maxbend' in args:
        i = args.index('--maxbend'); maxbend = float(args[i + 1]); del args[i:i + 2]
    full = '--full' in args
    if full:
        args.remove('--full')
    if len(args) != 3:
        sys.exit(__doc__)
    base_file, budget, runs = Path(args[0]), int(args[1]), args[2]
    a, b = (int(t) for t in runs.split('-'))
    base = {int(k): v for k, v in json.loads(base_file.read_text()).items()}
    idx = P.load_index()
    nurbs = P.nurbs11_full(idx) if full else P.nurbs11(idx)
    tag = f'{base_file.stem}_multi' + (f'_bend{maxbend:g}' if maxbend is not None else '')
    out = ROOT / 'results' / f'slide3_refine_{tag}_B{budget}'
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    prev = out / 'study.json'
    done = {(r['method'], r['seed']) for r in (json.loads(prev.read_text()) if prev.exists() else [])}
    for s in range(a, b + 1):
        if s not in base or (METHOD, s) in done:
            continue
        inner = NurbsMultiDisplace(nurbs, base[s]['u'])
        if maxbend is not None:
            from ddmgso.bend import BendLimitedFamily
            inner = BendLimitedFamily(inner, idx, maxbend)
        fam = PrefilteredFamily(inner, idx)
        batches = ROOT / 'slide3_batches' / f'refine_{tag}_B{budget}' / f'{METHOD}_seed{s:03d}'
        t0 = time.time()
        r = run_with_outages(
            lambda: run_one(METHOD, fam, Slide3EngineSolver(batches, P.SOURCE, {'family': 'nurbs_lr'}),
                            int(base[s].get('budget', budget)), s, out / 'runs', resume=True),
            out / 'outages.log')
        r['base_fs'] = base[s]['fs']
        print(f"run={s:3d} search FS={base[s]['fs']} refined FS={r['best_fs']} calls={r.get('solver_calls')} "
              f"({time.time() - t0:.0f} s)", flush=True)
        store(out, r)


if __name__ == '__main__':
    main()
