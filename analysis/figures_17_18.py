"""Figures 17 and 18: search, refinement and critical mechanisms in Case B.

Usage: python analysis/figures_17_18.py
"""

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from common import CASE_B, DATA, IS_B, SEARCHES_B as KEYS, final_fs, median_ci, read_mesh
from figstyle import INK, save, shaded_terrain, use_style

LABELS = ['Joint prior', 'Slope prior', 'Kinetic I', 'Kinetic II', 'PSO']
COLORS = ['#D65A00', '#008474', '#7022C9', '#006BCB', '#334155']
OFFSET = np.array([614000.0, 5845000.0])
DEPTH = LinearSegmentedColormap.from_list('depth', ['#F7D84C', '#FF8D20', '#D52643', '#6B1FC1', '#2437A1'])


def load():
    d = {}
    for k in KEYS:
        v, w = final_fs(CASE_B, f'{k} 600'), final_fs(CASE_B, f'{k} 600 + LR4 1000')
        m, lo, hi = median_ci(w)
        d[k] = dict(v=v, w=w, m0=np.median(v), m=m, l=lo, h=hi, count=int((w <= IS_B).sum()), gain=100 * (v - w) / v)
    return d


def figure_17(d):
    """Search and refined results of the five searches in Case B."""
    fig = plt.figure(figsize=(13.2, 5.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1], left=0.15, right=0.90, top=0.85, bottom=0.20, wspace=0.27)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(42)
    for i, (k, c) in enumerate(zip(KEYS, COLORS)):
        q = d[k]
        v, w = q['v'], q['w']
        jit = rng.uniform(-0.13, 0.13, 20)
        a.scatter(v, i - 0.22 + jit * 0.4, marker='|', s=82, color=c, linewidth=1.3, alpha=0.85, zorder=3)
        a.scatter(w, i + 0.19 + jit, s=32, color=c, edgecolor='white', linewidth=0.45, zorder=3)
        a.errorbar(
            q['m'],
            i + 0.19,
            xerr=[[q['m'] - q['l']], [q['h'] - q['m']]],
            fmt='D',
            ms=7,
            mfc='white',
            mec=INK,
            mew=1.4,
            ecolor=INK,
            elinewidth=2,
            capsize=4,
            zorder=5,
        )
        a.scatter(q['m0'], i - 0.22, marker='D', s=50, facecolor='white', edgecolor=c, linewidth=1.5, zorder=4)
        b.scatter(q['gain'], i + jit, s=34, color=c, edgecolor='white', linewidth=0.5, zorder=4)
        b.plot([np.median(q['gain'])] * 2, [i - 0.30, i + 0.30], color=INK, lw=2.7, zorder=5)
        b.text(
            1.015,
            i,
            f'{q["count"]}/20',
            transform=b.get_yaxis_transform(),
            va='center',
            ha='left',
            fontsize=11,
            fontweight='bold',
            clip_on=False,
        )
    for ax in [a, b]:
        ax.set_ylim(4.65, -0.65)
        ax.grid(axis='x')
        ax.set_yticks(range(5), LABELS if ax is a else [''] * 5)
        ax.tick_params(axis='y', length=0 if ax is b else 3)
    a.set_xscale('log')
    a.set_xlim(1.10, 4.5)
    a.set_xticks([1.15, 1.34, 1.6, 2, 2.5, 3, 4], ['1.15', '1.34', '1.6', '2', '2.5', '3', '4'])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.axvline(IS_B, color=INK, lw=1.5, ls='--')
    a.set_xlabel('Spencer FS (log scale)')
    a.set_title('(a) Search and refined outcomes', loc='left', pad=14)
    b.set_xlim(0, 83)
    b.set_xlabel('Paired FS reduction after LR4 (%)')
    b.set_title('(b) Refinement gain', loc='left', pad=14)
    b.text(
        1.015,
        -0.82,
        'FS ≤ IS',
        transform=b.get_yaxis_transform(),
        ha='left',
        fontweight='bold',
        fontsize=10,
        clip_on=False,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker='|', markersize=9, ls='', color=INK, label='Search only'),
            Line2D([], [], marker='o', ls='', color=INK, label='After LR4'),
            Line2D([], [], marker='D', mfc='white', mec=INK, ls='', label='Median'),
            Line2D([], [], ls='--', color=INK, label='IS = 1.3379'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
    )
    fig.text(0.15, 0.09, 'Bars in (a): 95% bootstrap CI after LR4 (Table 14). All 200 endpoints shown.', fontsize=11)
    fig.text(
        0.15,
        0.045,
        'All 100 matched runs improved. Unpaired post-LR4 comparisons: all Holm p = 1.000 (Table S8).',
        fontsize=11,
        fontweight='bold',
    )
    save(fig, 'Figure_17_case_B_runs')


def figure_18(d, xs, ys, G):
    """Three refined mechanisms with an FS below the IS result."""
    files = [
        'caseB_kinetic_I_run4_after_LR4.obj',
        'caseB_PSO_run8_after_LR4.obj',
        'caseB_joint_prior_run4_after_LR4.obj',
    ]
    keys = ['kinetic I', 'PSO', 'joint prior']
    run_ids = [4, 8, 4]
    M = [read_mesh(i) for i in files]
    allv = np.concatenate([v for v, f in M])
    sx = (xs >= allv[:, 0].min() - 120) & (xs <= allv[:, 0].max() + 120)
    sy = (ys >= allv[:, 1].min() - 120) & (ys <= allv[:, 1].max() + 120)
    xs = xs[sx]
    ys = ys[sy]
    G = G[np.ix_(sy, sx)]
    X, Y = np.meshgrid(xs, ys)
    rgba = shaded_terrain(xs, ys, G)
    norm = Normalize(0, 100)
    fig = plt.figure(figsize=(13.5, 5.6))
    gs = fig.add_gridspec(1, 3, left=0.025, right=0.975, bottom=0.19, top=0.91, wspace=0.02)
    zlo = np.nanmin(G)
    zhi = np.nanmax(G)
    prepared = []
    for v, f in M:
        surf = np.ma.filled(tri.LinearTriInterpolator(tri.Triangulation(v[:, 0], v[:, 1], f), v[:, 2])(X, Y), np.nan)
        mask = np.isfinite(G) & np.isfinite(surf) & (G - surf > 0.5)
        depth = G - surf
        Z = np.where(mask, surf, G)
        zlo = min(zlo, np.nanmin(Z))
        prepared.append((Z, mask, depth))
    for j, (k, s, (Z, mask, depth)) in enumerate(zip(keys, run_ids, prepared)):
        c = rgba.copy()
        c[mask] = DEPTH(norm(depth[mask]))
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        c[edge, :3] *= 0.55
        a = fig.add_subplot(gs[0, j], projection='3d')
        a.plot_surface(
            X - OFFSET[0],
            Y - OFFSET[1],
            Z,
            facecolors=c,
            rstride=1,
            cstride=1,
            linewidth=0,
            shade=False,
            antialiased=False,
        )
        a.set_proj_type('ortho')
        a.view_init(elev=38, azim=128)
        a.set_xlim(X.min() - OFFSET[0], X.max() - OFFSET[0])
        a.set_ylim(Y.min() - OFFSET[1], Y.max() - OFFSET[1])
        a.set_zlim(zlo, zhi)
        a.set_box_aspect((np.ptp(xs), np.ptp(ys), zhi - zlo))
        a.set_axis_off()
        a.set_title(
            f'({"abc"[j]}) {LABELS[KEYS.index(k)]} | Run {s}\nSpencer FS = {d[k]["w"][s]:.5f}',
            fontsize=14,
            fontweight='bold',
            pad=2,
        )
    cax = fig.add_axes([0.32, 0.15, 0.36, 0.032])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=DEPTH),
        cax=cax,
        orientation='horizontal',
        ticks=[0, 20, 40, 60, 80, 100],
        extend='max',
    )
    cb.set_label('Slip surface depth below ground (m)')
    fig.text(
        0.5,
        0.035,
        'Identical spatial extent, orientation and scale | No vertical exaggeration | IS reference = 1.3379',
        ha='center',
        fontsize=11,
    )
    save(fig, 'Figure_18_case_B_mechanisms')


if __name__ == '__main__':
    use_style()
    data = load()
    figure_17(data)
    grid = np.load(DATA / 'model_derived' / 'terrain_grids.npz')
    figure_18(data, *(grid[f'caseB_{k}'] for k in 'xyz'))
