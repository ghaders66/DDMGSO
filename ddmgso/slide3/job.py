"""Write a Slide3 model file that computes N user-defined general surfaces without the GUI.

    python -m ddmgso.slide3.job <source.slide3m2> <out.slide3m2> <obj1> [<obj2> ...]

The output is a copy of the source model whose 'compute' entry is replaced by the
compute text with the given surfaces (compute_text.with_surfaces) and whose 'crc'
entry is crc32(compute). Running the Slide3 engine on the output writes
<out>/Spencer_global_min.rfcidx with one block per surface (q1..qN in the order
given); results.read_compute_results reads it.
"""
import shutil
import sqlite3
import sys
import uuid
import zlib
from pathlib import Path

import numpy as np

from .compute_text import with_surfaces


def read_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith('v '):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            F.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
    return np.array(V), np.array(F, dtype=int)


def make_job(source, out, meshes, uids=None):
    import os
    import tempfile
    out = Path(out)
    # scratch copy in DDMGSO_TMP (default: <repository>/_tmp); always removed, also after an error
    base = Path(os.environ.get('DDMGSO_TMP', Path(__file__).resolve().parents[2] / '_tmp'))
    base.mkdir(parents=True, exist_ok=True)
    tdir = Path(tempfile.mkdtemp(dir=str(base)))
    tmp = tdir / out.name
    try:
        return _make_job(source, out, meshes, uids, tmp)
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def _make_job(source, out, meshes, uids, tmp):
    shutil.copyfile(source, tmp)
    con = sqlite3.connect(str(tmp))
    blob = con.execute("select __big_blob__ from __files__ where value='compute'").fetchone()[0]
    text = blob.decode('utf-8') if isinstance(blob, bytes) else blob
    uids = uids or [str(uuid.uuid4()) for _ in meshes]
    new = with_surfaces(text, meshes, uids).encode('utf-8')
    con.execute("update __files__ set __big_blob__=? where value='compute'", (new,))
    con.execute("update __files__ set __big_blob__=? where value='crc'", (str(zlib.crc32(new)).encode(),))
    con.commit()
    con.close()
    shutil.copyfile(tmp, out)
    return uids


if __name__ == '__main__':
    src, dst, objs = sys.argv[1], sys.argv[2], sys.argv[3:]
    uids = make_job(src, dst, [read_obj(o) for o in objs])
    for k, (o, u) in enumerate(zip(objs, uids), 1):
        print(f'q{k}\t{u}\t{o}')
