"""Global search with the Slide3 engine as objective (Windows, Slide3 licence required).

Usage
    set DDMGSO_CASE=ex4            (Case A) or model1s (Case B)
    python scripts/run_search.py <nurbs11|nurbs11full> <budget> <runs, e.g. 0-19> <method> [<method> ...]

nurbs11      eleven-parameter NURBS family on the search region of the case
nurbs11full  the same family on the whole model (whole-pit search, Case A)

Results: results/slide3pf_<family><case tag>_B<budget>/ with one JSON-lines log per run
(runs/<method>_seed<NNN>.jsonl) and study.json (best FS and decision vector per run).
Slide3 batches: slide3_batches/<same name>/<method>_seed<NNN>/B00001/...
If Slide3 becomes unavailable (licence or network), the run waits and resumes; recorded
results are replayed from the log, so an interrupted run gives the same result.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P                       # noqa: E402
from ddmgso.evaluators import SolverUnavailable        # noqa: E402
from ddmgso.families import PrefilteredFamily          # noqa: E402
from ddmgso.harness import run_one                     # noqa: E402
from ddmgso.slide3.engine import Slide3EngineSolver    # noqa: E402


class FileLock:
    """Cross-process lock by exclusive creation of a lock file."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        for _ in range(600):
            try:
                self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                time.sleep(0.5)
        raise RuntimeError(f'lock busy: {self.path}')

    def __exit__(self, *a):
        os.close(self.fd)
        os.unlink(str(self.path))


def run_with_outages(run, log_file):
    """Call run() until it completes; while Slide3 is unavailable, wait 2 min and retry."""
    down = None
    while True:
        try:
            r = run()
            break
        except SolverUnavailable as e:
            if down is None:
                down = time.strftime('%Y-%m-%d %H:%M:%S')
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write(f'{down} DOWN: {e}\n')
            print(f'{time.strftime("%H:%M:%S")} Slide3 unavailable (licence or network) - retry in 2 min', flush=True)
            time.sleep(120)
    if down is not None:
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} UP (down since {down})\n')
    return r


def store(out, r):
    """Add one run to study.json (several processes may share one results folder)."""
    prev = out / 'study.json'
    with FileLock(out / 'study.lock'):
        rows = json.loads(prev.read_text()) if prev.exists() else []
        rows = [x for x in rows if (x['method'], x['seed']) != (r['method'], r['seed'])] + [r]
        prev.write_text(json.dumps(rows, indent=1))


def main():
    fam_name, budget, runs = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    methods = sys.argv[4:]
    if not methods:
        sys.exit(__doc__)
    a, b = (int(t) for t in runs.split('-'))
    idx = P.load_index()
    family = PrefilteredFamily({'nurbs11': P.nurbs11, 'nurbs11full': P.nurbs11_full}[fam_name](idx), idx)
    name = f'slide3pf_{fam_name}{P.MODEL_TAG}_B{budget}'
    out = ROOT / 'results' / name
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    prev = out / 'study.json'
    done = {(r['method'], r['seed']) for r in (json.loads(prev.read_text()) if prev.exists() else [])}
    for s in range(a, b + 1):
        for m in methods:
            if (m, s) in done:
                continue
            batches = ROOT / 'slide3_batches' / name / f'{m}_seed{s:03d}'
            t0 = time.time()
            r = run_with_outages(
                lambda: run_one(m, family, Slide3EngineSolver(batches, P.SOURCE, {'family': fam_name}),
                                budget, s, out / 'runs', resume=True),
                out / 'outages.log')
            print(f"{m:28s} run={s:3d} best={r['best_fs']} calls={r.get('solver_calls')} "
                  f"batches={r.get('batches')} stop={r.get('stop')} ({time.time() - t0:.0f} s)", flush=True)
            store(out, r)


if __name__ == '__main__':
    main()
