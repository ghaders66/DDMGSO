"""Run several runs at the same time, one Slide3 engine per process.

Usage
    python scripts/run_parallel.py <workers> search <family> <budget> <runs a-b> <method>
    python scripts/run_parallel.py <workers> refine <base.json> <budget> <runs a-b> [--full] [--maxbend DEG]

Every run is an independent process with its own batch folder; all runs write to the
same results folder (study.json is merged under a file lock). Logs: results/parallel_logs/.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    workers, kind = int(sys.argv[1]), sys.argv[2]
    if kind == 'search':
        fam, budget, runs, method = sys.argv[3:7]
        script, fixed, extra = 'run_search.py', [fam, budget], [method]
    else:
        base, budget, runs = sys.argv[3:6]
        script, fixed, extra = 'run_refinement.py', [base, budget], sys.argv[6:]
    a, b = (int(t) for t in runs.split('-'))
    todo, running = list(range(a, b + 1)), []
    logs = ROOT / 'results' / 'parallel_logs'
    logs.mkdir(parents=True, exist_ok=True)
    while todo or running:
        while todo and len(running) < workers:
            s = todo.pop(0)
            f = open(logs / f'{kind}_{"_".join(Path(x).stem for x in fixed)}_run{s:03d}.log', 'w')
            p = subprocess.Popen([sys.executable, str(ROOT / 'scripts' / script), *fixed, f'{s}-{s}', *extra],
                                 stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
            running.append((s, p, f))
            print(time.strftime('%H:%M:%S'), f'started run {s}', flush=True)
            time.sleep(5)
        for s, p, f in list(running):
            if p.poll() is not None:
                f.close()
                running.remove((s, p, f))
                print(time.strftime('%H:%M:%S'), f'finished run {s} (exit {p.returncode})', flush=True)
        time.sleep(10)
    print('all runs finished', flush=True)


if __name__ == '__main__':
    main()
