"""Read-only parser for the Slide3 compute input text (the 'compute' blob of a
.slide3m2 file) and a vertical-ray index of the geological cells.

The compute text is plain text with sections such as 'material types:',
'general surfaces:', 'vertices:' and 'cells:'. This module never writes a
.slide3m2 file; it only reads the text exported from one.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_VERTEX = re.compile(r'^\s*(\d+)\s+x:\s*(\S+)\s+y:\s*(\S+)\s+z:\s*(\S+)\s*$', re.M)
_TRI = re.compile(r'^\s*\d+\s+vertices:\s*\[(\d+),(\d+),(\d+)\]\s*$', re.M)


def read_compute_blob(slide3m2: Path) -> str:
    """Return the compute input text stored inside a .slide3m2 (SQLite, read-only)."""
    uri = Path(slide3m2).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as c:
        row = c.execute("SELECT __big_blob__ FROM __files__ WHERE value='compute'").fetchone()
    if not row:
        raise ValueError('Model has no saved compute input')
    return row[0].decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')


def _section(text: str, name: str, next_names: List[str]) -> str:
    start = text.index('\n' + name + ':') + 1
    ends = [text.find('\n' + n + ':', start + 1) for n in next_names]
    ends = [e for e in ends if e > 0]
    return text[start:min(ends) if ends else len(text)]


@dataclass
class Material:
    name: str
    kind: int
    c: float
    phi_deg: float
    unit_weight: float


@dataclass
class ComputeModel:
    settings: Dict[str, str]
    materials: Dict[str, Material]
    vertices: Dict[int, Tuple[float, float, float]]
    cells: List[Tuple[str, np.ndarray]]               # (material name, triangles as vertex ids)
    general_surfaces: List[Tuple[str, np.ndarray]]    # (uid, triangles as vertex ids)
    text: str = field(repr=False, default='')

    # parse
    @classmethod
    def from_text(cls, text: str) -> 'ComputeModel':
        text = '\n' + text.replace('\r\n', '\n').lstrip('﻿')
        desc = _section(text, 'model description', ['material types'])
        settings = dict(re.findall(r'^\s*(\w+):\s*(.*?)\s*$', desc, re.M))
        mats: Dict[str, Material] = {}
        for line in _section(text, 'material types', ['general surfaces', 'vertices']).splitlines():
            m = re.match(r'^\s*(\w+)\s*=\s*(.*)$', line)
            if not m:
                continue
            kv = dict(re.findall(r'(\w+):\s*(\S+)', m[2]))
            mats[m[1]] = Material(m[1], int(kv.get('type', -1)), float(kv.get('c', 'nan')),
                                  float(kv.get('phi', 'nan')), float(kv.get('uw', 'nan')))
        verts = {int(i): (float(x), float(y), float(z)) for i, x, y, z in
                 _VERTEX.findall(_section(text, 'vertices', ['cells']))}
        cells = []
        csec = _section(text, 'cells', ['automatic tension crack', 'water surfaces'])
        for block in re.split(r'\n\s*cell:\s*\d+\s*\n', csec)[1:]:
            mat = re.search(r'material:\s*(\S+)', block)[1]
            tri = np.array(_TRI.findall(block), dtype=np.int64)
            cells.append((mat, tri))
        surfaces = []
        if '\ngeneral surfaces:' in text:
            gsec = _section(text, 'general surfaces', ['vertices'])
            for block in re.split(r'\n\s*generalsurface:\s*\d+\s*\n', gsec)[1:]:
                uid = re.search(r'id:\s*(\S+)', block)[1]
                surfaces.append((uid, np.array(_TRI.findall(block), dtype=np.int64)))
        return cls(settings, mats, verts, cells, surfaces, text)

    @classmethod
    def from_file(cls, path: Path) -> 'ComputeModel':
        path = Path(path)
        if path.suffix.lower() == '.slide3m2':
            return cls.from_text(read_compute_blob(path))
        return cls.from_text(path.read_bytes().decode('utf-8-sig'))

    # helpers
    def mesh(self, tri_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ids = np.unique(tri_ids)
        lut = {int(v): k for k, v in enumerate(ids)}
        V = np.array([self.vertices[int(i)] for i in ids])
        F = np.vectorize(lut.get)(tri_ids)
        return V, F

    def surface_mesh(self, k: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        return self.mesh(self.general_surfaces[k][1])

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        ids = np.unique(np.concatenate([t.ravel() for _, t in self.cells]))
        V = np.array([self.vertices[int(i)] for i in ids])
        return V.min(axis=0), V.max(axis=0)


# Vertical-ray index: ground elevation and material at any (x, y, z)


def _ray_hits(V: np.ndarray, F: np.ndarray, X: np.ndarray, Y: np.ndarray) -> List[np.ndarray]:
    """z of intersections of vertical lines (X[k],Y[k]) with triangles (V,F)."""
    hits: List[List[float]] = [[] for _ in range(X.size)]
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    xmin = np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0])
    xmax = np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0])
    ymin = np.minimum(np.minimum(A[:, 1], B[:, 1]), C[:, 1])
    ymax = np.maximum(np.maximum(A[:, 1], B[:, 1]), C[:, 1])
    det = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    ok = np.abs(det) > 1e-12
    order = np.argsort(X)
    Xs = X[order]
    for t in np.nonzero(ok)[0]:
        lo = np.searchsorted(Xs, xmin[t], side='left')
        hi = np.searchsorted(Xs, xmax[t], side='right')
        if hi <= lo:
            continue
        idx = order[lo:hi]
        idx = idx[(Y[idx] >= ymin[t]) & (Y[idx] <= ymax[t])]
        if idx.size == 0:
            continue
        px, py = X[idx], Y[idx]
        l1 = ((B[t, 1] - C[t, 1]) * (px - C[t, 0]) + (C[t, 0] - B[t, 0]) * (py - C[t, 1])) / det[t]
        l2 = ((C[t, 1] - A[t, 1]) * (px - C[t, 0]) + (A[t, 0] - C[t, 0]) * (py - C[t, 1])) / det[t]
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        z = l1 * A[t, 2] + l2 * B[t, 2] + l3 * C[t, 2]
        for k, zz in zip(idx[inside], z[inside]):
            hits[k].append(float(zz))
    return [np.unique(np.round(np.array(h), 6)) for h in hits]


@dataclass
class ColumnIndex:
    """Regular plan grid storing ground elevation and material intervals."""
    x0: float
    y0: float
    h: float
    nx: int
    ny: int
    ground: np.ndarray                    # (ny, nx), nan outside the model
    intervals: List[List[Tuple[float, float, int]]]   # per cell (iy*nx+ix): (zlo, zhi, material index)
    material_names: List[str]
    material_c: np.ndarray
    material_tanphi: np.ndarray
    material_gamma: np.ndarray

    @classmethod
    def build(cls, model: ComputeModel, h: float = 5.0) -> 'ColumnIndex':
        lo, hi = model.bounds()
        nx = int(np.ceil((hi[0] - lo[0]) / h)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / h)) + 1
        gx = lo[0] + h * np.arange(nx)
        gy = lo[1] + h * np.arange(ny)
        GX, GY = np.meshgrid(gx, gy)
        X, Y = GX.ravel(), GY.ravel()
        names = sorted(model.materials)
        mi = {n: k for k, n in enumerate(names)}
        intervals: List[List[Tuple[float, float, int]]] = [[] for _ in range(X.size)]
        ground = np.full(X.size, np.nan)
        for mat, tri in model.cells:
            V, F = model.mesh(tri)
            for k, z in enumerate(_ray_hits(V, F, X, Y)):
                if z.size >= 2:
                    for a, b in zip(z[0::2], z[1::2]):     # closed volume: pairs of hits
                        intervals[k].append((float(a), float(b), mi[mat]))
                    ground[k] = np.nanmax([ground[k], z.max()])
        for iv in intervals:
            iv.sort()
        mats = [model.materials[n] for n in names]
        return cls(float(lo[0]), float(lo[1]), h, nx, ny, ground.reshape(ny, nx), intervals, names,
                   np.array([m.c for m in mats]), np.tan(np.radians([m.phi_deg for m in mats])),
                   np.array([m.unit_weight for m in mats]))

    def save(self, path: Path) -> None:
        flat = [(k, a, b, m) for k, iv in enumerate(self.intervals) for a, b, m in iv]
        np.savez_compressed(path, meta=np.array([self.x0, self.y0, self.h, self.nx, self.ny]),
                            ground=self.ground, iv=np.array(flat, dtype=float).reshape(-1, 4),
                            names=np.array(self.material_names), c=self.material_c,
                            tanphi=self.material_tanphi, gamma=self.material_gamma)

    @classmethod
    def load(cls, path: Path) -> 'ColumnIndex':
        d = np.load(path, allow_pickle=False)
        x0, y0, h, nx, ny = d['meta']
        nx, ny = int(nx), int(ny)
        intervals: List[List[Tuple[float, float, int]]] = [[] for _ in range(nx * ny)]
        for k, a, b, m in d['iv']:
            intervals[int(k)].append((a, b, int(m)))
        return cls(x0, y0, h, nx, ny, d['ground'], intervals, list(d['names']), d['c'], d['tanphi'], d['gamma'])

    # queries
    def ground_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear ground elevation (nan outside the model)."""
        fx = (np.asarray(x) - self.x0) / self.h
        fy = (np.asarray(y) - self.y0) / self.h
        ix = np.clip(np.floor(fx).astype(int), 0, self.nx - 2)
        iy = np.clip(np.floor(fy).astype(int), 0, self.ny - 2)
        tx, ty = fx - ix, fy - iy
        g = self.ground
        z = ((1 - tx) * (1 - ty) * g[iy, ix] + tx * (1 - ty) * g[iy, ix + 1]
             + (1 - tx) * ty * g[iy + 1, ix] + tx * ty * g[iy + 1, ix + 1])
        out = (fx < 0) | (fy < 0) | (fx > self.nx - 1) | (fy > self.ny - 1)
        return np.where(out, np.nan, z)

    def material_at(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Material index of the point (nearest plan grid node); -1 if none."""
        ix = np.clip(np.rint((np.asarray(x) - self.x0) / self.h).astype(int), 0, self.nx - 1)
        iy = np.clip(np.rint((np.asarray(y) - self.y0) / self.h).astype(int), 0, self.ny - 1)
        out = np.full(np.size(x), -1)
        for k, (i, j, zz) in enumerate(zip(ix.ravel(), iy.ravel(), np.ravel(z))):
            best = -1
            for a, b, m in self.intervals[j * self.nx + i]:
                if a - 1e-6 <= zz <= b + 1e-6:
                    best = m
                    break
            if best < 0 and self.intervals[j * self.nx + i]:
                # Slightly outside all intervals (grid interpolation): nearest interval.
                d = [min(abs(zz - a), abs(zz - b)) for a, b, _ in self.intervals[j * self.nx + i]]
                best = self.intervals[j * self.nx + i][int(np.argmin(d))][2]
            out[k] = best
        return out.reshape(np.shape(x))
