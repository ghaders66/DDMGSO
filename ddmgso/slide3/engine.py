"""Evaluation of a batch of slip surfaces with the Slide3 engine (no GUI).

One batch is one model file: a copy of the source model whose compute entry holds
exactly the surfaces of the batch (job.make_job). The engine is started as
``Slide3Compute.exe <model>``; the per-surface Spencer FS are read from
<model>/Spencer_global_min.rfcidx (blocks q1..qN in batch order).

* A negative FS (Slide3 error code) gives None: a solver rejection, which costs one
  charged evaluation.
* No result at all (licence or network interruption, missing engine) raises
  SolverUnavailable; the run waits and resumes, it never receives a guessed FS.
* If the engine stops on one surface after writing the others, the batch is run a
  second time; only if the same surfaces are missing again is the partial result
  accepted and the missing surfaces counted as solver rejections.

Each batch folder keeps request.json (decision vectors, mesh digests, family), the
two .rfcidx index files and result.json; the model copy and the heavy result files
are removed after parsing unless keep_heavy=True.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..evaluators import SolverUnavailable
from ..meshio import mesh_digest, obj_bytes
from .job import make_job
from .results import read_compute_results

Mesh = Tuple[np.ndarray, np.ndarray]

DEFAULT_ENGINE = os.environ.get('SLIDE3_ENGINE', r'C:\Program Files\Rocscience\Slide3\Engine\Slide3Compute.exe')


def batch_uid(batch_no: int, k: int) -> str:
    """Deterministic UID per (batch, surface), so that replays are reproducible."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f'dmgso-s3/batch/{batch_no}/{k}'))


def _clean_engine_tmp(min_age_s=1200):
    """Remove temporary '*.compute.tmp' files of the engine older than 20 minutes from the
    system temporary folder (the engine does not remove them; no engine run lasts that long)."""
    try:
        now = time.time()
        for f in Path(tempfile.gettempdir()).glob('*.compute.tmp'):
            try:
                if now - f.stat().st_mtime > min_age_s:
                    f.unlink()
            except OSError:
                pass
    except Exception:
        pass


def _kill_tree(p):
    """Stop the engine and every process it started."""
    try:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=60)
        else:
            p.kill()
    except Exception:
        pass
    try:
        p.wait(timeout=60)
    except Exception:
        pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class BatchFolders:
    """Numbered batch folders with the surfaces of each batch and a request file."""

    def __init__(self, root: Path, source_model: Path, family_spec: dict):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.source_model = Path(source_model)
        self.family_spec = family_spec
        self.source_sha256 = _sha256(self.source_model) if self.source_model.exists() else None
        self.n_batches = len(list(self.root.glob('B*')))

    def prepare(self, meshes: Sequence[Mesh]) -> Path:
        self.n_batches += 1
        folder = self.root / f'B{self.n_batches:05d}'
        folder.mkdir(exist_ok=False)
        items = []
        for k, (V, F) in enumerate(meshes):
            uid = batch_uid(self.n_batches, k)
            name = f'surface_{k:03d}.obj'
            data = obj_bytes(V, F, f'DMGSO batch {self.n_batches} surface {k} uid {uid}')
            (folder / name).write_bytes(data)
            items.append({'k': k, 'uid': uid, 'obj': name, 'obj_sha256': hashlib.sha256(data).hexdigest(),
                          'mesh_digest': mesh_digest(V, F), 'n_triangles': int(len(F))})
        (folder / 'request.json').write_text(json.dumps({
            'schema': 'dmgso-s3-batch/1', 'created_ns': time.time_ns(), 'batch': self.n_batches,
            'source_model': str(self.source_model), 'source_sha256': self.source_sha256,
            'family': self.family_spec, 'surfaces': items, 'state': 'WAITING_FOR_SLIDE3'}, indent=1),
            encoding='utf-8')
        return folder


class Slide3EngineSolver:
    """Solver interface used by CountingObjective: evaluate_batch(meshes) -> [FS or None]."""
    name = 'slide3_engine_spencer'

    def __init__(self, root: Path, source_model: Path, family_spec: dict = None,
                 engine: str = DEFAULT_ENGINE, method: str = 'Spencer', timeout_s: int = 180,
                 keep_heavy: bool = False):
        self.inner = BatchFolders(root, source_model, family_spec or {})
        self.engine, self.method, self.timeout_s, self.keep_heavy = engine, method, timeout_s, keep_heavy
        self.last = None

    def evaluate_batch(self, meshes: Sequence[Mesh]) -> List[Optional[float]]:
        if not Path(self.engine).exists():
            raise SolverUnavailable(f'Slide3 engine not found: {self.engine}')
        folder = self.inner.prepare(meshes)
        uids = [batch_uid(self.inner.n_batches, k) for k in range(len(meshes))]
        model = folder / 'batch.slide3m2'
        t0 = time.time()
        make_job(self.inner.source_model, model, list(meshes), uids)

        def failed(msg):
            # keep only a small marker of a failed attempt and drop the model copy
            if not self.keep_heavy:
                model.unlink(missing_ok=True)
                for f in folder.glob('surface_*.obj'):
                    f.unlink(missing_ok=True)
                shutil.rmtree(folder / 'batch', ignore_errors=True)
            (folder / 'failed.json').write_text(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                                                            'reason': msg}), encoding='utf-8')
            return SolverUnavailable(f'{msg} in {folder}')

        # the engine writes to a log file; the time limit grows with the size of the batch
        with open(folder / 'engine_log.txt', 'wb') as lf:
            p = subprocess.Popen([self.engine, str(model)], stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            try:
                limit = max(self.timeout_s, 60 + 12 * len(meshes))
                rc = p.wait(timeout=limit)
            except subprocess.TimeoutExpired as e:
                _kill_tree(p)
                raise failed('engine timeout') from e
        _clean_engine_tmp()
        res = read_compute_results(folder / 'batch')
        rows = res.get(self.method, [])
        if not rows:
            raise failed(f'engine returned 0 of {len(meshes)} surfaces (exit {rc})')
        byq = {r['q']: r for r in rows}
        missing = [k for k in range(len(meshes)) if (k + 1) not in byq]
        if missing:
            # a partial result is accepted only when the same batch gives the same gap twice
            h = hashlib.sha1()
            for m in meshes:
                for a_ in m:
                    h.update(np.round(np.asarray(a_, dtype=float), 3).tobytes())
            sig = h.hexdigest()
            seen_f = self.inner.root / 'partial_seen.json'
            seen = json.loads(seen_f.read_text()) if seen_f.exists() else {}
            if seen.get(sig) != missing:
                seen[sig] = missing
                seen_f.write_text(json.dumps(seen), encoding='utf-8')
                raise failed(f'engine returned {len(rows)} of {len(meshes)} surfaces (exit {rc}); '
                             f'repeated once to confirm')
            (folder / 'partial.json').write_text(json.dumps({'exit': rc, 'missing_k': missing,
                                                             'confirmed': True}), encoding='utf-8')
        jan = {r['q']: r for r in res.get('Janbu', [])}
        out: List[Optional[float]] = []
        for k in range(len(meshes)):
            if (k + 1) not in byq:
                out.append(None)
                continue
            fs = float(byq[k + 1]['fs'])
            out.append(fs if fs > 0 else None)
        (folder / 'result.json').write_text(json.dumps({
            'engine_exit': rc, 'seconds': round(time.time() - t0, 2), 'method': self.method,
            'surfaces': [{'k': k, 'uid': uids[k], 'fs': byq[k + 1]['fs'],
                          'janbu': jan.get(k + 1, {}).get('fs'),
                          'slip_direction': byq[k + 1].get('slip_direction'),
                          'lambdax': byq[k + 1].get('lambdax'), 'lambday': byq[k + 1].get('lambday')}
                         for k in range(len(meshes)) if (k + 1) in byq], 'missing_k': missing}, indent=1),
            encoding='utf-8')
        if not self.keep_heavy:
            model.unlink(missing_ok=True)
            for f in (folder / 'batch').glob('*'):
                if f.name != 'errorcodes.txt' and (f.suffix != '.rfcidx' or 'global_min' not in f.name):
                    f.unlink(missing_ok=True)
            for f in folder.glob('surface_*.obj'):
                f.unlink(missing_ok=True)
        self.last = folder
        return out
