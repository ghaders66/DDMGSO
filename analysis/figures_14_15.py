"""Figures 14 and 15: whole-pit search in Case A.

Usage: python analysis/figures_14_15.py
"""

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter

from common import DATA, IS_PIT, PIT, RESULTS, final_fs, median_ci, read_mesh
from figstyle import BLUE, INK, PURPLE, SLATE, TEAL, save, shaded_terrain, use_style

KEYS = ['census 3000 + LR4 1000', 'census 1000 + LR4 1000', 'census 3000', 'census 1000', 'PSO 3000']
BUDGET = [4000, 2000, 3000, 1000, 3000]
LABELS = ['Census 3000 + 1000', 'Census 1000 + 1000', 'Census 3000 only', 'Census 1000 only', 'PSO 3000']
COLORS = [TEAL, PURPLE, TEAL, PURPLE, SLATE]


def load():
    d = {}
    for k in KEYS:
        v = final_fs(PIT, k)
        med, lo, hi = median_ci(v)
        d[k] = dict(v=v, med=med, lo=lo, hi=hi)
    return d, pd.read_csv(RESULTS / 'caseA_whole_pit_footprint.csv')


def figure_14(d, f):
    """Critical surfaces and positions of the surfaces evaluated on the whole pit."""
    n = np.load(DATA / 'model_derived' / 'terrain_grids.npz')
    xs, ys, G = [n['caseA_' + i] for i in 'xyz']
    X, Y = np.meshgrid(xs, ys)
    names = ['North', 'Mid', 'East', 'Best']
    files = ['caseA_IS_north.obj', 'caseA_IS_centre.obj', 'caseA_IS_east.obj', 'caseA_whole_pit_best_after_LR4.obj']
    refcolors = ['#64748B'] * 3 + [BLUE]
    centers = {}
    masks = {}
    Z = G.copy()
    colors = shaded_terrain(xs, ys, G)
    shade = colors[..., 0].copy()
    for name, filename, col in zip(names, files, refcolors):
        v, faces = read_mesh(filename)
        centers[name] = v.mean(axis=0)
        surf = np.ma.filled(
            tri.LinearTriInterpolator(tri.Triangulation(v[:, 0], v[:, 1], faces), v[:, 2])(X, Y), np.nan
        )
        mask = np.isfinite(surf) & (G - surf > 0.5)
        masks[name] = mask
        Z[mask] = surf[mask]
        colors[mask] = (*to_rgb(col), 1)
    fig = plt.figure(figsize=(15.4, 6.6))
    gs = fig.add_gridspec(1, 3, left=0.04, right=0.96, bottom=0.22, top=0.81, wspace=0.31, width_ratios=[1.17, 1, 1])
    a = fig.add_subplot(gs[0, 0], projection='3d')
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[0, 2])
    a.plot_surface(X, Y, Z, facecolors=colors, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    a.set_proj_type('ortho')
    a.view_init(elev=49, azim=-122)
    a.set_box_aspect((np.ptp(xs), np.ptp(ys), np.ptp(G)))
    a.set(
        xlim=(xs[0], xs[-1]),
        ylim=(ys[0], ys[-1]),
        zlim=(G.min(), G.max()),
        xlabel='x (m)',
        ylabel='y (m)',
        zlabel='Elevation (m)',
    )
    a.set_title('(a) Critical slip surfaces', loc='left', pad=18)
    for axis in (a.xaxis, a.yaxis, a.zaxis):
        axis.set_major_locator(MaxNLocator(4, integer=True))
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 1))
        axis.pane.set_edgecolor('#BCC4CE')
    a.set_xticks([-1000, 0, 1000])
    a.set_yticks([-1000, 0, 1000, 2000])
    a.tick_params(labelsize=9, pad=0)
    a.legend(
        handles=[
            Patch(facecolor='#64748B', label='IS surfaces (north, centre, east)'),
            Patch(facecolor=BLUE, label=f'Census 3000 + LR4 1000: {d[KEYS[0]]["v"].min():.4f}'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, 1.04),
        fontsize=10,
    )
    cmap = LinearSegmentedColormap.from_list('fs', ['#092B85', '#007BB5', '#11A579', '#E8B83D', '#C72B22'])
    norm = LogNorm(vmin=IS_PIT, vmax=3, clip=True)
    offsets = {'North': (180, -190), 'Mid': (140, 90), 'East': (-160, 130)}
    for ax, key, title, col in [(b, 'census', '(b) D-DMGSO census', TEAL), (c, 'pso', '(c) PSO', SLATE)]:
        ax.imshow(
            shade,
            extent=(xs[0], xs[-1], ys[0], ys[-1]),
            origin='lower',
            cmap='gray',
            vmin=0.25,
            vmax=0.9,
            alpha=0.52,
            interpolation='nearest',
        )
        q = f[f.method == key].sort_values('FS_Spencer', ascending=False, kind='stable')
        within = int((q.FS_Spencer <= IS_PIT * 1.05).sum())
        frac = 100 * within / len(q)
        ax.scatter(
            q.centroid_x_m, q.centroid_y_m, c=q.FS_Spencer, cmap=cmap, norm=norm, s=5, linewidths=0, alpha=0.88
        )
        for name in names[:3]:
            x, y, _ = centers[name]
            dx, dy = offsets[name]
            ha = 'left' if dx > 0 else 'right'
            ax.scatter(x, y, marker='*', s=105, facecolor='white', edgecolor=INK, linewidth=1, zorder=6)
            tx = ax.text(
                x + dx,
                y + dy,
                'IS ' + ('centre' if name == 'Mid' else name.lower()),
                fontsize=10,
                ha=ha,
                fontweight='bold',
                zorder=7,
            )
            tx.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white')])
        ax.set_title(title, loc='left', pad=19)
        ax.text(
            0.5,
            1.015,
            f'{len(q):,} valid surfaces | {frac:.2f}% within 5% of IS',
            transform=ax.transAxes,
            ha='center',
            va='bottom',
            fontweight='bold',
            color=col,
            fontsize=10.5,
        )
        ax.set(xlim=(xs[0], xs[-1]), ylim=(ys[0], ys[-1]), xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal')
        ax.set_xticks([-2000, -1000, 0, 1000])
        ax.set_yticks([-2000, -1000, 0, 1000, 2000])
        ax.tick_params(labelsize=10)
        ax.grid(False)
    cb = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.43, 0.117, 0.49, 0.032]),
        orientation='horizontal',
        ticks=[1.0033, 1.1, 1.25, 1.5, 2, 3],
    )
    cb.ax.set_xticklabels(['1.0033', '1.10', '1.25', '1.50', '2.00', '≥3.00'])
    cb.set_label('Spencer FS of valid surface (log colour scale)', fontweight='bold', labelpad=5)
    cb.ax.tick_params(labelsize=10)
    fig.text(0.04, 0.105, 'Terrain cut away where slip mesh is >0.5 m below ground.', fontsize=10)
    fig.text(0.04, 0.065, 'Blue takes precedence over grey in overlapping cutaways.', fontsize=10)
    fig.text(
        0.675, 0.027, 'Stars: IS mesh vertex means | 3 runs × 3,000 charged FE per method', ha='center', fontsize=10
    )
    save(fig, 'Figure_14_whole_pit_exploration')


def figure_15(d):
    """Whole-pit results of every run and medians of the configurations."""
    fig = plt.figure(figsize=(13.6, 6.5))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.97, bottom=0.20, top=0.79, wspace=0.45, width_ratios=[1.27, 1])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    order = np.argsort(d[KEYS[0]]['v'], kind='stable')
    for ax in [a, b]:
        ax.axvspan(IS_PIT, IS_PIT * 1.02, color='#BCEFE4', alpha=0.7, zorder=0)
        ax.axvline(IS_PIT, color=INK, ls='--', lw=1.4)
        ax.set_xscale('log')
        ax.set_xlim(0.995, 1.60)
        ax.set_xticks([1, 1.05, 1.1, 1.2, 1.4, 1.6], ['1.00', '1.05', '1.10', '1.20', '1.40', '1.60'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('Spencer FS (log scale)')
        ax.grid(axis='x')
    a.set_title('(a) Matched run outcomes', loc='left', pad=14)
    a.set_ylim(9.6, -0.65)
    a.set_yticks(range(10), [f'Run {i}' for i in order])
    for y, i in enumerate(order):
        for ref, base, col, marker, dy in [(0, 2, TEAL, 'o', -0.14), (1, 3, PURPLE, '^', 0.14)]:
            x = d[KEYS[base]]['v'][i]
            z = d[KEYS[ref]]['v'][i]
            a.plot([x, z], [y + dy, y + dy], color=col, lw=2.0, zorder=2)
            a.scatter(x, y + dy, marker=marker, s=52, facecolor='white', edgecolor=col, linewidth=1.5, zorder=3)
            a.scatter(z, y + dy, marker=marker, s=48, facecolor=col, edgecolor='white', linewidth=0.5, zorder=4)
        a.scatter(d[KEYS[-1]]['v'][i], y, marker='s', s=43, color=SLATE, edgecolor='white', linewidth=0.5, zorder=3)
    b.set_title('(b) Median and 95% bootstrap CI', loc='left', pad=14)
    b.set_ylim(4.65, -0.65)
    b.set_yticks(range(5), [f'{lab}\n({fe:,} FE)' for lab, fe in zip(LABELS, BUDGET)])
    rng = np.random.default_rng(42)
    for i, k in enumerate(KEYS):
        q = d[k]
        col = COLORS[i]
        b.scatter(
            q['v'],
            i + rng.uniform(-0.24, 0.24, 10),
            s=29,
            c=col,
            alpha=0.82,
            edgecolor='white',
            linewidth=0.4,
            zorder=3,
        )
        b.errorbar(
            q['med'],
            i,
            xerr=[[q['med'] - q['lo']], [q['hi'] - q['med']]],
            fmt='D',
            ms=7,
            mfc='white',
            mec=INK,
            mew=1.4,
            ecolor=INK,
            elinewidth=2,
            capsize=4,
            zorder=4,
        )
    handles = [
        Line2D([], [], marker='o', ls='', mfc='white', mec=TEAL, label='Census 3000: search'),
        Line2D([], [], marker='o', ls='', color=TEAL, label='Census 3000 + LR4'),
        Line2D([], [], marker='^', ls='', mfc='white', mec=PURPLE, label='Census 1000: search'),
        Line2D([], [], marker='^', ls='', color=PURPLE, label='Census 1000 + LR4'),
        Line2D([], [], marker='s', ls='', color=SLATE, label='PSO 3000'),
    ]
    fig.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 0.98), fontsize=11)
    fig.text(0.085, 0.095, 'IS reference: 1.0033 | shaded interval: within 2% of IS', fontweight='bold', fontsize=11)
    fig.text(
        0.085, 0.055, 'Run order: ascending census 3000 + LR4 FS; lines link search and refinement.', fontsize=10
    )
    fig.text(0.61, 0.095, 'Equal-budget search: census lower than PSO in 10/10 runs.', fontweight='bold', fontsize=10)
    fig.text(0.61, 0.055, 'Dots: all 10 outcomes; diamonds and bars: median and CI (Table 13).', fontsize=10)
    save(fig, 'Figure_15_whole_pit_runs')


if __name__ == '__main__':
    use_style()
    data, footprint = load()
    figure_14(data, footprint)
    figure_15(data)
