"""Parse per-surface results of a Slide3 compute (<model>/<Method>_global_min.rfcidx).

The index file is text with '#'-separated blocks; every analysed surface k has a
block starting with 'q<k>' followed by its FS and 'key: value' lines (surfname,
userid, lambdax, lambday, ...) and later a 'slip mass metrics' block
(slip_direction, total_volume, typ_col_width, ...). The values agree with those
shown by the Slide3 interpreter for all surfaces. Errors appear as negative FS
codes (for example -413: base inclination above the limit, -410: negative FS).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

_KV = re.compile(r'^([A-Za-z_ ]+):\s*(.*)$')


def parse_rfcidx(path_or_text) -> List[Dict[str, object]]:
    if isinstance(path_or_text, (str, Path)) and Path(str(path_or_text)).exists():
        text = Path(path_or_text).read_bytes().decode('latin1')
    else:
        text = str(path_or_text)
    lines = [l.strip() for l in text.splitlines()]
    out: List[Dict[str, object]] = []
    cur = None
    for i, l in enumerate(lines):
        m = re.fullmatch(r'q(\d+)', l)
        if m and i + 1 < len(lines):
            try:
                fs = float(lines[i + 1])
            except ValueError:
                continue
            cur = {'q': int(m.group(1)), 'fs': fs}
            out.append(cur)
            continue
        if cur is None:
            continue
        kv = _KV.match(l)
        if kv:
            k, v = kv.group(1).strip(), kv.group(2).strip()
            if k in cur:
                continue
            try:
                cur[k] = float(v) if ',' not in v else [float(x) for x in v.split(',')]
            except ValueError:
                cur[k] = v
    # The file ends with a repeated block of the global minimum: keep the first
    # occurrence of every surface index.
    seen, uniq = set(), []
    for r in out:
        if r['q'] in seen:
            continue
        seen.add(r['q'])
        uniq.append(r)
    return uniq


def read_compute_results(result_dir) -> Dict[str, List[Dict[str, object]]]:
    d = Path(result_dir)
    return {m: parse_rfcidx(d / f'{m}_global_min.rfcidx') for m in ('Spencer', 'Janbu')
            if (d / f'{m}_global_min.rfcidx').exists()}
