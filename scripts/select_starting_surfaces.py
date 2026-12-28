"""Collect the final search surfaces of a study as the starting surfaces of LR4.

Usage
    python scripts/select_starting_surfaces.py <results/study folder> <method> <out.json>

Writes {run: {"fs": best FS, "u": decision vector}} for every run of the method.
"""
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    d, m, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    rows = [r for r in json.loads((d / 'study.json').read_text()) if r['method'] == m]
    base = {str(r['seed']): {'fs': r['best_fs'], 'u': r['best_u']} for r in rows}
    out.write_text(json.dumps(base))
    print(f'{len(base)} surfaces -> {out}')


if __name__ == '__main__':
    main()
