"""Figures 16, S1 and S2: kinetic screening of Case B from the discontinuity data.

Usage: python analysis/figure_16_S1_S2.py

Every cell shows the mechanism with the lowest analytical FS at the mechanism scale R (100 m in
Figure 16, 50 m in Figure S1, 200 m in Figure S2). The analytical FS ranks the cells and is not a
Spencer FS.
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter

from common import DATA
from figstyle import INK, save, shaded_terrain, use_style

OFFSET = np.array([614000.0, 5845000.0])
# search region of the limit-equilibrium analyses (Supplementary Table S2)
ROI_X, ROI_Y = (615262.5, 616562.5), (5846282.5, 5847182.5)
CM = LinearSegmentedColormap.from_list('kinetic', ['#A51032', '#F36B13', '#FFD34B', '#00A18C', '#1847A8'])
NORM = LogNorm(0.9, 6.0, clip=True)


def weakest(scale):
    """Weakest mechanism of every cell at one mechanism scale."""
    c = pd.read_csv(DATA / 'screening' / 'caseB_kinetic_screening.csv')
    c = c[c.scale_R_m == scale]
    low = c.loc[c.groupby(['x_m', 'y_m']).kinetic_FS.idxmin()]
    return low[['x_m', 'y_m']].to_numpy(), low.kinetic_FS.to_numpy(), (low.mechanism == 'wedge').to_numpy(), len(c)


def nearest(x, y, g, xy):
    """Ground elevation at the grid node nearest to each point."""
    ix = np.abs(x[None, :] - xy[:, 0, None]).argmin(axis=1)
    iy = np.abs(y[None, :] - xy[:, 1, None]).argmin(axis=1)
    return g[iy, ix]


def figure(x, y, g, xy, fs, wedge, selected, R):
    """Plan and three-dimensional view of the weakest mechanism of every screening cell."""
    X, Y = np.meshgrid(x - OFFSET[0], y - OFFSET[1])
    xx, yy = (xy - OFFSET).T
    zz = nearest(x, y, g, xy)
    rgba = shaded_terrain(x, y, g)
    fig = plt.figure(figsize=(13.2, 6.6), dpi=120)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.12], left=0.075, right=0.95, bottom=0.245, top=0.87, wspace=0.18)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], projection='3d', computed_zorder=False)
    a.imshow(
        rgba,
        extent=[
            X.min() - (x[1] - x[0]) / 2,
            X.max() + (x[1] - x[0]) / 2,
            Y.min() - (y[1] - y[0]) / 2,
            Y.max() + (y[1] - y[0]) / 2,
        ],
        origin='lower',
        interpolation='nearest',
    )
    a.contour(X, Y, g, levels=np.arange(450, 900, 50), colors='#57584E', linewidths=0.40, alpha=0.76)
    b.plot_surface(
        X, Y, g, facecolors=rgba, rstride=2, cstride=2, linewidth=0, shade=False, antialiased=False, zorder=1
    )
    order = np.argsort(-fs, kind='stable')
    # cells with FS <= 1.5 are drawn last
    for layer, subset in enumerate((fs > 1.5, fs <= 1.5)):
        for mk, mask in [('^', wedge), ('o', ~wedge)]:
            o = order[(mask & subset)[order]]
            size = 26 if layer else 11
            kw = dict(
                c=fs[o],
                cmap=CM,
                norm=NORM,
                marker=mk,
                s=size,
                edgecolors='#151515',
                linewidths=0.28,
                zorder=5 + layer,
            )
            a.scatter(xx[o], yy[o], **kw)
            # symbols are drawn 8 m above the ground for visibility
            b.scatter(xx[o], yy[o], zz[o] + 8, depthshade=False, **kw)
    handles = [
        Line2D([], [], marker='o', color=INK, ls='', label=f'Planar ({(~wedge).sum()} cells)'),
        Line2D([], [], marker='^', color=INK, ls='', label=f'Wedge ({wedge.sum()} cells)'),
    ]
    box = np.array(
        [[ROI_X[0], ROI_Y[0]], [ROI_X[1], ROI_Y[0]], [ROI_X[1], ROI_Y[1]], [ROI_X[0], ROI_Y[1]], [ROI_X[0], ROI_Y[0]]]
    )
    ob = box - OFFSET
    a.plot(
        ob[:, 0],
        ob[:, 1],
        ls='--',
        color=INK,
        lw=1.5,
        zorder=8,
        path_effects=[pe.Stroke(linewidth=2.8, foreground='white'), pe.Normal()],
    )
    t = np.linspace(0, 1, 160)
    p = np.vstack([u + (v - u) * t[:, None] for u, v in zip(box[:-1], box[1:])])
    h = nearest(x, y, g, p)
    pp = p - OFFSET
    b.plot(pp[:, 0], pp[:, 1], h + 10, ls='--', color=INK, lw=1.3, zorder=9)
    handles.append(Line2D([], [], ls='--', color=INK, lw=1.5, label='LEM search region'))
    a.set_title('(a) Spatial screening map', loc='left', pad=10)
    a.set_aspect('equal')
    a.set_xlabel('Easting - 614,000 (m)')
    a.set_ylabel('Northing - 5,845,000 (m)')
    a.set_xlim(X.min(), X.max())
    a.set_ylim(Y.min(), Y.max())
    b.set_title('(b) Screening on the pit terrain', loc='left', pad=10)
    b.set_box_aspect((np.ptp(x), np.ptp(y), np.nanmax(g) - np.nanmin(g) + 25))
    b.set_xlim(X.min(), X.max())
    b.set_ylim(Y.min(), Y.max())
    b.set_zlim(np.nanmin(g), np.nanmax(g) + 25)
    b.view_init(elev=49, azim=-112)
    b.set_proj_type('ortho')
    b.set_xlabel('Easting offset (m)', labelpad=7)
    b.set_ylabel('Northing offset (m)', labelpad=7)
    b.set_zlabel('Elevation (m)', labelpad=5)
    b.tick_params(labelsize=10, pad=1)
    b.set_zticks([500, 700, 900])
    b.xaxis.set_major_locator(MaxNLocator(4))
    b.yaxis.set_major_locator(MaxNLocator(4))
    for axis in (b.xaxis, b.yaxis, b.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor('#BEC8D4')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=len(handles), frameon=False)
    cax = fig.add_axes([0.28, 0.118, 0.44, 0.03])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=NORM, cmap=CM),
        cax=cax,
        orientation='horizontal',
        extend='max' if fs.max() > 6 else 'neither',
        ticks=[0.9, 1, 1.5, 2, 3, 6],
    )
    cb.ax.set_xticklabels(['0.9', '1', '1.5', '2', '3', '6'])
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.set_label('Minimum analytical kinetic FS per cell (log scale)', fontweight='bold')
    fig.text(
        0.5,
        0.028,
        f'R = {R:g} m | {len(fs):,} cell minima from {selected:,} records | Analytical ranking only; no Slide3 evaluation',
        ha='center',
        fontsize=11,
    )
    return fig


if __name__ == '__main__':
    use_style()
    grid = np.load(DATA / 'model_derived' / 'terrain_grids.npz')
    ground = [grid[f'caseB_{k}'].astype(float) for k in 'xyz']
    for R, file_name in (
        (100, 'Figure_16_kinetic_screening'),
        (50, 'Figure_S1_kinetic_screening_R50'),
        (200, 'Figure_S2_kinetic_screening_R200'),
    ):
        save(figure(*ground, *weakest(R), R), file_name)
