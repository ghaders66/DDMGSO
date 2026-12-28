"""Triangle-mesh input/output, content digest and plan-grid triangulation."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np


def read_obj(path) -> Tuple[np.ndarray, np.ndarray]:
    v, f = [], []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == 'v':
            v.append([float(t) for t in s[1:4]])
        elif s[0] == 'f':
            if len(s) != 4:
                raise ValueError('Only triangular OBJ supported')
            f.append([int(t.split('/')[0]) - 1 for t in s[1:]])
    V = np.asarray(v, dtype=float)
    F = np.asarray(f, dtype=int)
    if not np.isfinite(V).all() or F.min() < 0 or F.max() >= len(V):
        raise ValueError('Invalid OBJ')
    return V, F


def obj_bytes(V: np.ndarray, F: np.ndarray, header: str = 'slip surface; metres') -> bytes:
    return ('# ' + header + '\n' +
            ''.join('v %.12f %.12f %.12f\n' % tuple(row) for row in V) +
            ''.join('f %d %d %d\n' % tuple(row + 1) for row in F)).encode('ascii')


def mesh_digest(V: np.ndarray, F: np.ndarray) -> str:
    """Content hash used as evaluation-cache key (independent of the OBJ header)."""
    h = hashlib.sha256()
    h.update(np.round(np.asarray(V, dtype=float), 9).tobytes())
    h.update(np.asarray(F, dtype=np.int64).tobytes())
    return h.hexdigest()


def triangle_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def grid_triangles(nu: int, nv: int) -> np.ndarray:
    """Triangles of a structured (nu x nv) vertex grid, row-major (u fastest)."""
    tris = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = j * nu + i
            b, c, d = a + 1, a + nu, a + nu + 1
            tris.append((a, b, d))
            tris.append((a, d, c))
    return np.array(tris, dtype=int)
