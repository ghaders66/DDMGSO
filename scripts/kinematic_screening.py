"""Kinematic (stereographic) screening of Case B and the search region derived from it.

For every fourth cell of the ground grid with an overall face dip of at least 15 degrees,
the joint sets of the unit 40 m below the ground are tested for planar sliding, wedge
sliding (Markland-type tests with soft thresholds) and flexural toppling. Cells with a
sliding score of at least 0.5 are joined into zones (dilation by three cells, about 60 m);
the search region of Case B is the plan box of the largest zone plus 150 m. Only the joint
orientations and friction angles of the model are used; no FS value and no solver call.

Usage
    set DDMGSO_CASE=model1s
    python scripts/kinematic_screening.py [out.png]

The printed region is the one stored in ddmgso/problems.py ('model1s'). For orientation only,
the plan positions of the five critical surfaces reported by the Intelligent Search of
Salvalaggio et al. (2026) are drawn and counted; they are not used to define the region.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
from scipy import ndimage        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P                                 # noqa: E402
from ddmgso.joints import KinematicSensor, _angdiff, load_joints  # noqa: E402

# plan positions of the IS critical surfaces (reference only)
IS_SURFACES = np.array([[616050, 5846670], [615842, 5846530], [616036, 5846650], [615922, 5846580], [615361, 5846530]])


def main():
    out_png = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'screening' / 'case_b_kinematic_screening.png'
    out_png.parent.mkdir(parents=True, exist_ok=True)
    I = P.load_index()
    K = KinematicSensor(I, load_joints(P.DATA / 'aniso_joints.json'))
    step = 4
    ny, nx = I.ny // step + 1, I.nx // step + 1
    Hs = np.full((ny, nx), np.nan)      # sliding score (plane or wedge)
    Ht = np.full((ny, nx), np.nan)      # flexural toppling score
    for j, iy in enumerate(range(0, I.ny, step)):
        for i, ix in enumerate(range(0, I.nx, step)):
            fd, fr = K.face_dip[iy, ix], K.face_dir[iy, ix]
            if not np.isfinite(fd) or fd < 15:
                continue
            x, y = I.x0 + ix * I.h, I.y0 + iy * I.h
            m = K.material_at(x, y, I.ground[iy, ix] - 40)
            if m not in K.sets_by_idx:
                Hs[j, i] = 0
                Ht[j, i] = 0
                continue
            js = K.sets_by_idx[m]
            pl = max(K._soft_lt(s.phi, s.dip) * K._soft_lt(s.dip, fd) * K._soft_lt(_angdiff(s.dipdir, fr), 20)
                     for s in js)
            we = 0
            for a, b, tr, p, phi in K.wedges[m]:
                d = _angdiff(tr, fr)
                if d >= 90:
                    continue
                app = np.degrees(np.arctan(np.tan(np.radians(fd)) * np.cos(np.radians(d))))
                we = max(we, K._soft_lt(phi, p) * K._soft_lt(p, app))
            # flexural toppling (Goodman and Bray, 1976): joints dipping into the face,
            # dip direction within 20 degrees of (face direction + 180), (90 - dip) + phi < face dip
            tp = max(K._soft_lt(_angdiff(s.dipdir, (fr + 180) % 360), 20) * K._soft_lt((90 - s.dip) + s.phi, fd)
                     for s in js)
            Hs[j, i] = max(pl, we)
            Ht[j, i] = tp
    xs = I.x0 + np.arange(nx) * step * I.h
    ys = I.y0 + np.arange(ny) * step * I.h
    hot = np.nan_to_num(Hs) >= 0.5
    lab, n = ndimage.label(ndimage.binary_dilation(hot, iterations=3))     # cells within about 60 m joined
    zones = []
    for k in range(1, n + 1):
        m = (lab == k) & hot
        if m.sum() < 10:
            continue
        jj, ii = np.where(m)
        zones.append((m.sum(), xs[ii].min(), xs[ii].max(), ys[jj].min(), ys[jj].max(), xs[ii].mean(), ys[jj].mean()))
    zones.sort(reverse=True)
    print('sliding-prone zones (at least 10 cells):')
    for z in zones:
        print(f'  {z[0]:4d} cells  x {z[1]:.0f}-{z[2]:.0f}  y {z[3]:.0f}-{z[4]:.0f}  centre ({z[5]:.0f}, {z[6]:.0f})')
    print('toppling-prone cells (score >= 0.5):', int((np.nan_to_num(Ht) >= 0.5).sum()), 'of', int(np.isfinite(Ht).sum()))
    z, mg = zones[0], 150
    roi = ((z[1] - mg, z[2] + mg), (z[3] - mg, z[4] + mg))
    print('search region (largest zone + 150 m):', roi)
    print('region in problems.py:', P.ROI_X, P.ROI_Y)
    inside = [(roi[0][0] < x < roi[0][1]) and (roi[1][0] < y < roi[1][1]) for x, y in IS_SURFACES]
    print('IS critical surfaces inside the region (reference only):', sum(inside), 'of', len(IS_SURFACES))
    e = [I.x0, I.x0 + I.nx * I.h, I.y0, I.y0 + I.ny * I.h]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    for A, M, t, cm in [(ax[0], Hs, 'sliding (plane or wedge)', 'inferno_r'), (ax[1], Ht, 'flexural toppling', 'viridis_r')]:
        A.imshow(I.ground, origin='lower', extent=e, cmap='gray', alpha=0.45)
        jj, ii = np.where(np.isfinite(M))
        A.scatter(xs[ii], ys[jj], c=M[jj, ii], s=7, cmap=cm, vmin=0, vmax=1)
        A.add_patch(plt.Rectangle((roi[0][0], roi[1][0]), roi[0][1] - roi[0][0], roi[1][1] - roi[1][0], fill=False,
                                  ec='g', lw=2, label='search region from the kinematic screening'))
        A.plot(IS_SURFACES[:, 0], IS_SURFACES[:, 1], 'c^', ms=9, mec='k', label='IS critical surfaces (reference only)')
        A.set_title('Case B - kinematic screening: ' + t)
    ax[0].legend(loc='lower left', fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print('figure:', out_png)


if __name__ == '__main__':
    main()
