"""Bend sensitivity of Case B: LR4 (1000 evaluations) from the five search surfaces of
data/run_inputs/base_best5_m1s.json with bend limits of 25, 35 and 50 degrees and without a limit.

Usage
    set DDMGSO_CASE=model1s
    python scripts/run_bend_study.py [workers]

Every (limit, surface) job is a separate run_refinement.py process; finished jobs are skipped.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data' / 'run_inputs' / 'base_best5_m1s.json'
LIMITS = ['25', '35', '50', None]          # None: no limit (control; reproduces the unconstrained runs)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(lim, s) for lim in LIMITS for s in range(5)]
    logs = ROOT / 'results' / 'parallel_logs'
    logs.mkdir(parents=True, exist_ok=True)
    running = []
    while jobs or running:
        while jobs and len(running) < workers:
            lim, s = jobs.pop(0)
            cmd = [sys.executable, str(ROOT / 'scripts' / 'run_refinement.py'), str(BASE), '1000', f'{s}-{s}']
            if lim is not None:
                cmd += ['--maxbend', lim]
            f = open(logs / f'bend_{lim or "none"}_run{s}.log', 'w')
            running.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)), f))
            print(time.strftime('%H:%M:%S'), 'started: limit', lim, 'surface', s, flush=True)
            time.sleep(10)
        for p, f in list(running):
            if p.poll() is not None:
                f.close()
                running.remove((p, f))
        time.sleep(15)
    print(time.strftime('%H:%M:%S'), 'bend study finished', flush=True)


if __name__ == '__main__':
    main()
