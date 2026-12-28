"""Re-evaluate refined (LR4) surfaces in Slide3 and keep the complete output for inspection.

Usage
    python scripts/verify_surface.py <base.json> <refinement study folder> <runs, e.g. 4,5>

The case is selected with DDMGSO_CASE. Output: slide3_batches/verify_<study>/B00001/
    batch.slide3m2  model with the surfaces as user-defined general surfaces (open in Slide3)
    batch/          Slide3 results, including the column results of the Spencer analysis
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P                     # noqa: E402
from ddmgso.families import NurbsMultiDisplace       # noqa: E402
from ddmgso.slide3.engine import Slide3EngineSolver  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    base_file, study_dir = Path(sys.argv[1]), Path(sys.argv[2])
    runs = [int(s) for s in sys.argv[3].split(',')]
    base = json.loads(base_file.read_text())
    rows = {r['seed']: r for r in json.loads((study_dir / 'study.json').read_text())}
    nurbs = P.nurbs11(P.load_index())
    meshes = []
    for s in runs:
        fam = NurbsMultiDisplace(nurbs, base[str(s)]['u'])
        meshes.append(fam.generate(np.array(rows[s]['best_u'])))
        print(f'run {s}: recorded FS {rows[s]["best_fs"]}', flush=True)
    solver = Slide3EngineSolver(ROOT / 'slide3_batches' / f'verify_{study_dir.name}', P.SOURCE,
                                {'family': 'nurbs_lr'}, keep_heavy=True)
    fs = solver.evaluate_batch(meshes)
    for s, f in zip(runs, fs):
        print(f'run {s}: Slide3 FS {f}', flush=True)
    print('output kept in', solver.last)


if __name__ == '__main__':
    main()
