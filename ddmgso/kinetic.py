"""Kinetic surface estimate for anisotropic rock models (no solver call).

An approximate three-dimensional limit-equilibrium estimate on the triangles of a candidate surface, using only the model's
own strength data (joint sets with c, phi and their A/B angle ranges; Hoek-Brown or Mohr-Coulomb base
materials; unit weights):
    N_t   = gamma * z_t * A_t * cos^2(delta_t)                       (normal force of the column on triangle t)
    R_t   = A_t * c_t + N_t * tan(phi_t)                             (shear resistance)
    D_t   = gamma * z_t * A_t * sin(delta_t) cos(delta_t) * cos(dd_t - slip_dir)   (driving component)
    FS_est = sum R_t / sum D_t
z_t = depth below ground, delta_t / dd_t = dip / dip direction of the base triangle, slip_dir = mean
weighted dip direction. Strength of a triangle in an anisotropic unit: joint strength if the base is
within A of the nearest joint plane, intact (base material) strength beyond A+B, linear blend between
(the Slide3 generalized anisotropic rule). Hoek-Brown materials use the Hoek et al. (2002) equivalent
Mohr-Coulomb c', phi' for slopes. No interslice forces, no 3D side resistance: for ranking only.
"""
from __future__ import annotations

import re
from typing import Dict

import numpy as np


def _hb_equivalent(sigci, gsi, mi, D, gamma_kn, H=400.0):
    """Hoek, Carranza-Torres & Corkum (2002): equivalent MC for slopes. sigci MPa, returns c (kPa), phi (deg)."""
    mb = mi * np.exp((gsi - 100) / (28 - 14 * D))
    s = np.exp((gsi - 100) / (9 - 3 * D))
    a = 0.5 + (np.exp(-gsi / 15) - np.exp(-20 / 3)) / 6
    sigcm = sigci * ((mb + 4 * s - a * (mb - 8 * s)) * (mb / 4 + s) ** (a - 1)) / (2 * (1 + a) * (2 + a))
    s3max = sigcm * 0.72 * (sigcm / (gamma_kn / 1000.0 * H)) ** -0.91
    s3n = s3max / sigci
    t = 6 * a * mb * (s + mb * s3n) ** (a - 1)
    phi = np.degrees(np.arcsin(t / (2 * (1 + a) * (2 + a) + t)))
    c = sigci * ((1 + 2 * a) * s + (1 - a) * mb * s3n) * (s + mb * s3n) ** (a - 1) / (
        (1 + a) * (2 + a) * np.sqrt(1 + t / ((1 + a) * (2 + a))))
    return c * 1000.0, phi


def _hb_local(sigci, gsi, mi, D, s3max):
    """Hoek et al. (2002) equivalent MC fitted over 0..s3max (MPa) at the local stress level: follows the
    non-linear Hoek-Brown envelope that Slide3 uses (an envelope fitted at slope-scale stress overrates shallow strength)."""
    mb = mi * np.exp((gsi - 100) / (28 - 14 * D))
    s = np.exp((gsi - 100) / (9 - 3 * D))
    a = 0.5 + (np.exp(-gsi / 15) - np.exp(-20 / 3)) / 6
    s3n = max(s3max, 1e-4) / sigci
    t = 6 * a * mb * (s + mb * s3n) ** (a - 1)
    phi = np.degrees(np.arcsin(t / (2 * (1 + a) * (2 + a) + t)))
    c = sigci * ((1 + 2 * a) * s + (1 - a) * mb * s3n) * (s + mb * s3n) ** (a - 1) / (
        (1 + a) * (2 + a) * np.sqrt(1 + t / ((1 + a) * (2 + a))))
    return c * 1000.0, phi


def read_materials(text: str) -> Dict[str, dict]:
    """name -> dict(gamma kN/m3, c kPa, phi deg, sets=[(normal, A, B, c, phi)]) from a Slide3 compute text.
    The matid in the anisotropic functions is 1-based (soil<matid>)."""
    soil = {}
    for m in re.finditer(r'\n\t(soil\d+) = type: (\d+) ([^\n]*)', text):
        kv = {k: float(v) for k, v in re.findall(r'(\w+): ([-\d.]+)', m.group(3))}
        soil[m.group(1)] = dict(type=int(m.group(2)), **kv)
    i = text.find('anisotropic strength functions:')
    fns, cur = {}, None
    if i >= 0:
        for line in text[i:text.find('\n\n', i)].split('\n')[1:]:
            mm = re.match(r'\d+ num: \d+ id: (\d+) basematid: (\d+)', line.strip())
            if mm:
                cur = int(mm.group(1)); fns[cur] = dict(base=f'soil{mm.group(2)}', sets=[]); continue
            mm = re.search(r'dip: ([-\d.]+) dipdir: ([-\d.]+) A1: ([-\d.]+) A2: [-\d.]+ B1: ([-\d.]+) B2: [-\d.]+ matid: (\d+)', line)
            if mm and cur is not None:
                d, a = np.radians(float(mm.group(1))), np.radians(float(mm.group(2)))
                n = np.array([np.sin(d) * np.sin(a), np.sin(d) * np.cos(a), np.cos(d)])
                js = soil[f'soil{mm.group(5)}']
                fns[cur]['sets'].append((n, float(mm.group(3)), float(mm.group(4)), js['c'] * 1000.0, js['phi']))
    out = {}
    for name, s in soil.items():
        g = s['uw'] * 1000.0
        if s['type'] == 0:
            out[name] = dict(gamma=g, c=s['c'] * 1000.0, phi=s['phi'], sets=[], hb=None)
        elif s['type'] == 6:
            c, phi = _hb_equivalent(s['sigc'], s['gsi'], s['mi'], s['d'], g)
            out[name] = dict(gamma=g, c=c, phi=phi, sets=[], hb=(s['sigc'], s['gsi'], s['mi'], s['d']))
        elif s['type'] == 13:
            f = fns[int(s['fnid'])]
            b = soil[f['base']]
            hb = None
            if b['type'] == 6:
                c, phi = _hb_equivalent(b['sigc'], b['gsi'], b['mi'], b['d'], b['uw'] * 1000.0)
                hb = (b['sigc'], b['gsi'], b['mi'], b['d'])
            else:
                c, phi = b.get('c', 0) * 1000.0, b.get('phi', 30)
            out[name] = dict(gamma=g, c=c, phi=phi, sets=f['sets'], hb=hb)
    return out


class KineticEstimator:
    def __init__(self, index, text: str, nonlinear_hb: bool = False):
        self.index = index
        self.nonlinear_hb = nonlinear_hb
        mats = read_materials(text)
        self.by_idx = {k: mats[str(n)] for k, n in enumerate(index.material_names) if str(n) in mats}

    def _strength(self, m, n, sn=None):
        M = self.by_idx[m]
        c, phi = M['c'], M['phi']
        if self.nonlinear_hb and sn is not None and M.get('hb') is not None:
            c, phi = _hb_local(*M['hb'], sn)
        if not M['sets']:
            return c, np.tan(np.radians(phi))
        best = None
        for N, A, B, cj, pj in M['sets']:
            ang = np.degrees(np.arccos(np.clip(abs(N @ n), 0, 1)))
            w = 1.0 if ang <= A else max(0.0, 1.0 - (ang - A) / B)
            if best is None or w > best[0]:
                best = (w, cj, pj)
        w, cj, pj = best
        return w * cj + (1 - w) * c, w * np.tan(np.radians(pj)) + (1 - w) * np.tan(np.radians(phi))

    def fs(self, V, F):
        T = V[F]
        c = T.mean(axis=1)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A = 0.5 * np.linalg.norm(n, axis=1)
        n = n / np.maximum(2 * A, 1e-12)[:, None]
        n[n[:, 2] < 0] *= -1
        zg = self.index.ground_at(c[:, 0], c[:, 1])
        z = zg - c[:, 2]
        k = np.flatnonzero(np.isfinite(zg) & (z > 0.5))
        if len(k) < 10:
            return np.inf
        delta = np.arccos(np.clip(n[k, 2], -1, 1))
        dd = np.arctan2(n[k, 0], n[k, 1])
        mats = np.array([self._mat(*c[i]) for i in k])
        ok = np.array([m in self.by_idx for m in mats])
        if ok.sum() < 10:
            return np.inf
        k, delta, dd, mats = k[ok], delta[ok], dd[ok], mats[ok]
        gam = np.array([self.by_idx[m]['gamma'] for m in mats])
        W = gam * z[k] * A[k] * np.cos(delta)                  # column weight (plan area = A cos delta)
        wdir = W * np.sin(delta)
        sd = np.arctan2((wdir * np.sin(dd)).sum(), (wdir * np.cos(dd)).sum())
        Nn = W * np.cos(delta)
        Dr = W * np.sin(delta) * np.cos(dd - sd)
        sn = gam * z[k] * np.cos(delta) ** 2 / 1000.0            # local normal stress (MPa) for the non-linear HB option
        st = np.array([self._strength(m, n[i], s_) for m, i, s_ in zip(mats, k, sn)])
        R = A[k] * st[:, 0] + Nn * st[:, 1]
        d = Dr.sum()
        return float(R.sum() / d) if d > 0 else np.inf

    def _mat(self, x, y, z):
        I = self.index
        ix = int(np.clip(round((x - I.x0) / I.h), 0, I.nx - 1))
        iy = int(np.clip(round((y - I.y0) / I.h), 0, I.ny - 1))
        for lo, hi, m in I.intervals[iy * I.nx + ix]:
            if lo - 1e-6 <= z <= hi + 1e-6:
                return m
        return -1
