"""Figure 21: FS response around the best refined surface of the study region of Case A.

Usage: python analysis/figure_21.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import IS_REGION, RESULTS
from figstyle import INK, save, use_style


def figure_21(l0, s, z0):
    """Response of the Spencer FS to depth scaling and shift along strike (Case A)."""
    fig = plt.figure(figsize=(12.8, 10.4))
    keep = np.isfinite(z0).any(axis=1)
    l, z = l0[keep], z0[keep]
    S, L = np.meshgrid(s, l)
    ci = int(np.argmin(abs(l - 1)))
    cj = int(np.argmin(abs(s)))
    vmin, vmax = np.nanmin(z), np.nanmax(z)
    norm = Normalize(vmin, vmax)
    cm = plt.get_cmap('turbo')
    gray = '#E1E5EA'
    ink = INK
    off = vmin - 0.15 * (vmax - vmin)
    ax = fig.add_axes([0.035, 0.365, 0.57, 0.60], projection='3d', computed_zorder=False)
    polygons = []
    floors = []
    fc = []
    for i in range(len(l) - 1):
        for j in range(len(s) - 1):
            ids = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            vals = np.array([z[a, b] for a, b in ids])
            if np.isfinite(vals).all():
                polygons.append([(s[b], l[a], z[a, b]) for a, b in ids])
                floors.append([(s[b], l[a], off) for a, b in ids])
                fc.append(cm(norm(vals.mean())))
    ax.add_collection3d(Poly3DCollection(floors, facecolors=fc, edgecolors='none', alpha=0.47, zorder=1))
    levels = [1.035, 1.05, 1.10, 1.20]
    masked = np.ma.masked_invalid(z)
    ax.contour(
        S, L, masked, levels=levels, zdir='z', offset=off, colors=ink, linewidths=0.65, corner_mask=False, zorder=2
    )
    ax.add_collection3d(
        Poly3DCollection(polygons, facecolors=fc, edgecolors=(1, 1, 1, 0.70), linewidths=0.52, zorder=3)
    )
    ax.plot([0, 0], [1, 1], [off, vmin], color=ink, lw=1, ls=':', zorder=4)
    ax.scatter([0], [1], [vmin], s=65, facecolor='white', edgecolor=ink, linewidth=1.5, depthshade=False, zorder=10)
    ax.text(
        0,
        1.0,
        vmin - 0.013,
        f'Critical surface (LR4)\nFS = {vmin:.5f}',
        ha='center',
        va='top',
        fontsize=11,
        fontweight='bold',
        zorder=12,
        path_effects=[patheffects.withStroke(linewidth=3, foreground='white')],
    )
    ax.set(
        xlim=(s[0], s[-1]),
        ylim=(l[0], l[-1]),
        zlim=(off, vmax),
        xlabel='Shift along strike s (m)',
        ylabel='Depth factor λ',
        zlabel='Spencer FS',
    )
    ax.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    ax.set_yticks([1, 1.1, 1.2, 1.3, 1.4])
    ax.set_zticks([1, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40])
    ax.tick_params(pad=1, labelsize=11)
    ax.set_box_aspect((1.10, 1, 0.75))
    ax.view_init(elev=30, azim=-58)
    ax.xaxis.labelpad = 10
    ax.yaxis.labelpad = 10
    ax.zaxis.labelpad = 8
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 1))
        axis._axinfo['grid']['color'] = (0.72, 0.75, 0.79, 0.7)
    fig.text(0.055, 0.949, '(a)  3D response surface', fontsize=16, fontweight='bold')
    fig.text(0.33, 0.916, 'Entire depth rows λ ≤ 0.88 omitted: 168 rejected nodes', ha='center', fontsize=11)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=fig.add_axes([0.625, 0.525, 0.014, 0.30]))
    cb.ax.tick_params(labelsize=10)
    b = fig.add_axes([0.735, 0.492, 0.235, 0.355])
    cmap = cm.copy()
    cmap.set_bad(gray)
    b.pcolormesh(s, l, masked, cmap=cmap, norm=norm, shading='nearest')
    b.contour(s, l, masked, levels=levels, colors=ink, linewidths=0.8, corner_mask=False)
    b.scatter(0, 1, s=55, facecolor='white', edgecolor=ink, linewidth=1.5, zorder=5)
    b.set(xlabel='Shift s (m)', ylabel='Depth factor λ', xlim=(-157.5, 157.5), ylim=(0.90, 1.42))
    b.set_xticks([-100, 0, 100])
    b.set_yticks([0.9, 1, 1.1, 1.2, 1.3, 1.4])
    b.grid(False)
    b.set_title('Top view, contours 1.035–1.20\nRegional IS = 1.0310', loc='left', fontsize=12, pad=10)
    fig.text(0.71, 0.949, '(b)  Plan response', fontsize=16, fontweight='bold')
    d1 = fig.add_axes([0.085, 0.105, 0.39, 0.245])
    d2 = fig.add_axes([0.565, 0.105, 0.39, 0.245])
    for a, x, y, x0, title, xlabel in [
        (d1, s, z[ci], 0, '(c)  Section along strike', 'Shift along strike s (m), λ = 1'),
        (d2, l, z[:, cj], 1, '(d)  Section in depth', 'Depth factor λ, s = 0 m'),
    ]:
        a.plot(x, y, color='#006BCB', marker='o', ms=5.5, lw=2.3, markeredgecolor='white', markeredgewidth=0.45)
        a.axhline(IS_REGION, color=ink, ls='--', lw=1.2)
        a.scatter(x0, vmin, s=72, facecolor='white', edgecolor=ink, linewidth=1.7, zorder=6)
        a.set(xlabel=xlabel, ylabel='Spencer FS')
        a.set_title(title, loc='left', pad=10)
        a.grid(True, alpha=0.72)
    d1.set_xticks([-150, -100, -50, 0, 50, 100, 150])
    d1.set_ylim(1.017, 1.31)
    d1.text(-150, 1.035, 'Regional IS = 1.0310', fontsize=10)
    d2.set_xlim(0.895, 1.415)
    d2.set_xticks([0.9, 1, 1.1, 1.2, 1.3, 1.4])
    d2.set_ylim(1.027, 1.075)
    fig.text(
        0.5,
        0.038,
        'Case A: 269/441 valid; 168 rejected at λ ≤ 0.88 and 4 at λ = 0.92. Grey = rejected.',
        ha='center',
        fontsize=11,
    )
    fig.text(0.5, 0.017, 'Case B: 44/441 valid. Rejected nodes are left blank.', ha='center', fontsize=11)
    save(fig, 'Figure_21_FS_response')


if __name__ == '__main__':
    use_style()
    grid = pd.read_csv(RESULTS / 'FS_response_grid_caseA.csv').pivot(
        index='depth_factor_lambda', columns='shift_along_strike_m', values='FS_Spencer'
    )
    figure_21(grid.index.to_numpy(), grid.columns.to_numpy(), grid.to_numpy())
