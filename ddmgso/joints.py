"""Joint-aware geometric sensing for anisotropic rock models (no solver call).

Slide3's generalized anisotropic materials give a column base the weak (joint) strength when the base
plane is within A degrees of a joint plane, blending to the intact strength at A + B degrees. A slip
surface can therefore only reach a low FS where its base runs along a weak plane that also dips out of
the slope (kinematic admissibility, Markland-type test).

score(V, F) = area-weighted mean over the triangles below ground of
              w_align(angle to the nearest joint plane of the material at the base)
              * w_drive(base dip, the part of the base that drives sliding)
in [0, 1]. 0 = the surface runs through intact rock only; 1 = the whole base slides on weak planes.
The joint sets, their A/B ranges and the material layout are read from the model's compute text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class JointSet:
    dip: float
    dipdir: float
    A: float
    B: float
    phi: float = 27.0          # friction angle of the joint material (deg)

    def normal(self) -> np.ndarray:
        d, a = np.radians(self.dip), np.radians(self.dipdir)
        # upward unit normal of a plane with dip d and dip direction a (x east, y north)
        return np.array([np.sin(d) * np.sin(a), np.sin(d) * np.cos(a), np.cos(d)])


def parse_aniso(text: str) -> Dict[str, List[JointSet]]:
    """material name -> joint sets of its anisotropic function (materials of type 13 only)."""
    fn_of = {m.group(1): int(m.group(2)) for m in re.finditer(r'\n\t(soil\d+) = type: 13 [^\n]*?fnid: (\d+)', text)}
    i = text.find('anisotropic strength functions:')
    sets: Dict[int, List[JointSet]] = {}
    if i >= 0:
        block = text[i:text.find('\n\n', i)]
        cur = None
        for line in block.split('\n')[1:]:
            m = re.match(r'\d+ num: \d+ id: (\d+)', line.strip())
            if m:
                cur = int(m.group(1)); sets[cur] = []
                continue
            m = re.search(r'dip: ([-\d.]+) dipdir: ([-\d.]+) A1: ([-\d.]+) A2: [-\d.]+ B1: ([-\d.]+) B2: [-\d.]+ matid: (\d+)',
                          line)
            if m and cur is not None:
                pm = re.search(r'\n\tsoil' + m.group(5) + r' = type: 0 [^\n]*?phi: ([-\d.]+)', text)
                sets[cur].append(JointSet(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)),
                                          float(pm.group(1)) if pm else 27.0))
    return {mat: sets.get(fid, []) for mat, fid in fn_of.items()}


def load_joints(path) -> Dict[str, List[JointSet]]:
    """Joint sets saved by parse_aniso (data_<model>/aniso_joints.json)."""
    import json
    from pathlib import Path
    d = json.loads(Path(path).read_text())
    return {m: [JointSet(**s) for s in js] for m, js in d.items()}


class JointSensor:
    def __init__(self, index, text_or_sets, min_drive_dip: float = 10.0):
        self.index = index
        self.by_mat = parse_aniso(text_or_sets) if isinstance(text_or_sets, str) else text_or_sets
        names = [str(n) for n in index.material_names]
        self.normals = {names.index(m): (np.array([s.normal() for s in js]), np.array([[s.A, s.B] for s in js]))
                        for m, js in self.by_mat.items() if m in names and js}
        self.min_drive_dip = min_drive_dip

    def material_at(self, x: float, y: float, z: float) -> int:
        I = self.index
        ix = int(np.clip(round((x - I.x0) / I.h), 0, I.nx - 1))
        iy = int(np.clip(round((y - I.y0) / I.h), 0, I.ny - 1))
        for lo, hi, m in I.intervals[iy * I.nx + ix]:
            if lo - 1e-6 <= z <= hi + 1e-6:
                return m
        return -1

    def triangle_weights(self, V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = V[F]
        c = T.mean(axis=1)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area2 = np.linalg.norm(n, axis=1)
        n = n / np.maximum(area2, 1e-12)[:, None]
        n[n[:, 2] < 0] *= -1                                   # upward normals
        dip = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))
        zg = self.index.ground_at(c[:, 0], c[:, 1])
        below = np.isfinite(zg) & (zg - c[:, 2] > 0.5)
        w = np.zeros(len(F))
        for k in np.flatnonzero(below):
            m = self.material_at(*c[k])
            if m not in self.normals:
                continue
            N, AB = self.normals[m]
            ang = np.degrees(np.arccos(np.clip(np.abs(N @ n[k]), 0, 1)))    # angle between planes
            a = np.clip(1.0 - np.maximum(ang - AB[:, 0], 0) / np.maximum(AB[:, 1], 1e-9), 0, 1)
            w[k] = a.max()
        drive = np.clip(np.sin(np.radians(dip)) / np.sin(np.radians(max(self.min_drive_dip, 1e-3))), 0, 1)
        return w * drive, 0.5 * area2, below

    def score(self, V: np.ndarray, F: np.ndarray) -> float:
        w, area, below = self.triangle_weights(V, F)
        a = area[below]
        return float((w[below] * a).sum() / a.sum()) if a.sum() > 0 else 0.0


def _dir(v):
    """trend (deg, from north clockwise) and plunge (deg) of a downward line v."""
    v = v if v[2] <= 0 else -v
    return np.degrees(np.arctan2(v[0], v[1])) % 360.0, np.degrees(np.arcsin(np.clip(-v[2] / np.linalg.norm(v), -1, 1)))


def _angdiff(a, b):
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


class KinematicSensor(JointSensor):
    """Markland-type kinematic admissibility on top of the joint alignment (Wyllie & Mah 2004):
    plane sliding on set j where  phi_j < dip_j < face dip  and dip direction within `lat` of the face
    dip direction; wedge sliding on the intersection line of two sets of the same unit where
    phi < plunge < apparent face dip in the trend direction. The face = the overall slope (ground
    smoothed over `face_m`, so single benches do not count). Soft limits: full weight inside, linear to 0
    over `soft` degrees. A triangle counts by its alignment with a set times that set's admissibility
    (plane, or any wedge it forms)."""

    def __init__(self, index, sets, face_m: float = 60.0, lat: float = 20.0, soft: float = 10.0):
        super().__init__(index, sets)
        from scipy.ndimage import uniform_filter
        g = np.array(index.ground, float)
        ok = np.isfinite(g)
        k = max(1, int(round(face_m / index.h)))
        num = uniform_filter(np.where(ok, g, 0.0), k, mode='nearest')
        den = uniform_filter(ok.astype(float), k, mode='nearest')
        gs = np.where(ok & (den > 0.5), num / np.maximum(den, 1e-9), np.nan)
        gy, gx = np.gradient(gs, index.h)
        self.face_dip = np.degrees(np.arctan(np.hypot(gx, gy)))
        self.face_dir = np.degrees(np.arctan2(-gx, -gy)) % 360.0      # downhill direction
        self.lat, self.soft = lat, soft
        names = [str(n) for n in index.material_names]
        self.sets_by_idx = {names.index(m): js for m, js in self.by_mat.items() if m in names and js}
        # wedge lines per unit: (i, j, trend, plunge, phi)
        self.wedges = {}
        for mi, js in self.sets_by_idx.items():
            W = []
            for a in range(len(js)):
                for b in range(a + 1, len(js)):
                    L = np.cross(js[a].normal(), js[b].normal())
                    if np.linalg.norm(L) < 1e-6:
                        continue
                    tr, pl = _dir(L / np.linalg.norm(L))
                    W.append((a, b, tr, pl, min(js[a].phi, js[b].phi)))
            self.wedges[mi] = W

    def _soft_lt(self, x, lim):           # 1 if x <= lim, 0 if x >= lim + soft
        return float(np.clip(1.0 - (x - lim) / self.soft, 0.0, 1.0))

    def admissibility(self, mi, fdip, fdir):
        js = self.sets_by_idx[mi]
        adm = np.zeros(len(js))
        for j, s in enumerate(js):
            adm[j] = (self._soft_lt(s.phi, s.dip) * self._soft_lt(s.dip, fdip)
                      * self._soft_lt(_angdiff(s.dipdir, fdir), self.lat))
        for a, b, tr, pl, phi in self.wedges[mi]:
            d = _angdiff(tr, fdir)
            if d >= 90.0:
                continue
            app = np.degrees(np.arctan(np.tan(np.radians(fdip)) * np.cos(np.radians(d))))
            w = self._soft_lt(phi, pl) * self._soft_lt(pl, app)
            adm[a] = max(adm[a], w)
            adm[b] = max(adm[b], w)
        return adm

    def triangle_weights(self, V, F):
        T = V[F]
        c = T.mean(axis=1)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area2 = np.linalg.norm(n, axis=1)
        n = n / np.maximum(area2, 1e-12)[:, None]
        n[n[:, 2] < 0] *= -1
        zg = self.index.ground_at(c[:, 0], c[:, 1])
        below = np.isfinite(zg) & (zg - c[:, 2] > 0.5)
        I = self.index
        w = np.zeros(len(F))
        cache = {}
        for k in np.flatnonzero(below):
            m = self.material_at(*c[k])
            if m not in self.sets_by_idx:
                continue
            ix = int(np.clip(round((c[k, 0] - I.x0) / I.h), 0, I.nx - 1))
            iy = int(np.clip(round((c[k, 1] - I.y0) / I.h), 0, I.ny - 1))
            fd, fr = self.face_dip[iy, ix], self.face_dir[iy, ix]
            if not np.isfinite(fd):
                continue
            key = (m, int(fd // 2), int(fr // 5))
            if key not in cache:
                cache[key] = self.admissibility(m, fd, fr)
            N, AB = self.normals[m]
            ang = np.degrees(np.arccos(np.clip(np.abs(N @ n[k]), 0, 1)))
            al = np.clip(1.0 - np.maximum(ang - AB[:, 0], 0) / np.maximum(AB[:, 1], 1e-9), 0, 1)
            w[k] = float((al * cache[key]).max())
        return w, 0.5 * area2, below
