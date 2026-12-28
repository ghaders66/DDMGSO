"""Compare the geometric screening with the verdicts of Slide3 on every surface the engine evaluated.

Usage
    python scripts/validate_screening.py <slide3_batches/study folder> <results/study folder>

For every surface of the run logs that Slide3 evaluated, the screening is applied and the
outcome is tabulated against the Slide3 result (FS returned, error -413, other error).
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P                                                 # noqa: E402
from ddmgso.meshio import mesh_digest                                            # noqa: E402
from ddmgso.screening import ScreeningSettings, SurfaceRejected, screen_surface  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    batches, study = Path(sys.argv[1]), Path(sys.argv[2])
    idx = P.load_index()
    fam = P.nurbs11(idx)
    code = {}
    for rq in glob.glob(str(batches / '*' / 'B*' / 'request.json')):
        res = Path(rq).with_name('result.json')
        if not res.exists():
            continue
        a, b = json.load(open(rq)), json.load(open(res))
        for s, r in zip(a['surfaces'], b['surfaces']):
            code[s['mesh_digest']] = r['fs']
    settings = ScreeningSettings(min_depth=P.MIN_DEPTH)
    tab = collections.Counter()
    for lf in glob.glob(str(study / 'runs' / '*.jsonl')):
        for line in open(lf):
            r = json.loads(line)
            if r['kind'] not in ('solver', 'solver_rejected'):
                continue
            V, F = fam.generate(np.array(r['u']))
            d = mesh_digest(V, F)
            if d not in code:
                continue
            try:
                screen_surface(V, F, idx, settings)
                ours = 'pass'
            except SurfaceRejected as e:
                ours = 'rejected: ' + str(e)
            c = code[d]
            s3 = 'FS returned' if c > 0 else ('-413' if c == -413 else 'other error')
            tab[(ours, s3)] += 1
    for k, v in sorted(tab.items()):
        print(f'{k[0]:55s} {k[1]:12s} {v}')


if __name__ == '__main__':
    main()
