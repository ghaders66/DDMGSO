"""Figures 12 and 13: search ablation and effect of LR4 in the study region of Case A.

Usage: python analysis/figures_12_13.py
"""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from common import DATA, IS_REGION, REGION, TABLES, final_fs, median_ci, read_mesh
from figstyle import INK, ORANGE, PURPLE, RED, SLATE, TEAL, TERRAIN, save, shaded_terrain, use_style

ABL = ['D-DMGSO 600', 'D-DMGSO 600, no seed expansion', 'D-DMGSO 600, no SB3', 'D-DMGSO 600, no prior', 'PSO 600']
CONTROL = ['D-DMGSO 600 + LR4 1000', 'PSO 600 + LR4 1000']
LABELS = ['Full D-DMGSO', 'No seed expansion', 'No SB3', 'No slope prior', 'PSO']
COL = [TEAL, ORANGE, PURPLE, RED, SLATE]


def load():
    d = {}
    for k in ABL + CONTROL:
        v = final_fs(REGION, k)
        med, lo, hi = median_ci(v)
        d[k] = dict(v=v, med=med, lo=lo, hi=hi)
    return (
        d,
        pd.read_csv(TABLES / 'table_12a_search_ablation.csv'),
        pd.read_csv(TABLES / 'table_12b_refinement_control.csv'),
    )


def figure_12(d, t2, t3):
    """Ablation of the search, gain by LR4 and comparison of the refined results."""
    fig = plt.figure(figsize=(14.8, 5.9))
    gs = fig.add_gridspec(
        1, 4, width_ratios=[2.6, 0.95, 1.35, 1.62], left=0.125, right=0.975, bottom=0.24, top=0.80, wspace=0.31
    )
    a = fig.add_subplot(gs[0, 0])
    t = fig.add_subplot(gs[0, 1], sharey=a)
    b = fig.add_subplot(gs[0, 2])
    c = fig.add_subplot(gs[0, 3])
    rng = np.random.default_rng(42)
    a.set_title('(a) Search ablation', loc='left', pad=19)
    a.set_ylim(4.65, -0.65)
    a.set_yticks(range(5), LABELS)
    a.set_xlabel('Spencer FS after 600 FE')
    a.grid(axis='x')
    v = np.concatenate([d[k]['v'] for k in ABL])
    a.set_xlim(min(v.min(), IS_REGION) - 0.003, 1.10)
    a.axvline(IS_REGION, color=INK, ls='--', lw=1.3)
    a.text(IS_REGION + 0.0006, 4.59, 'IS 1.0310', va='bottom', fontsize=9, fontweight='bold')
    t.set_axis_off()
    t.set_xlim(0, 1)
    t.text(0.22, -0.88, 'Wins', ha='center', fontweight='bold', fontsize=11)
    t.text(0.78, -0.88, 'Holm p', ha='center', fontweight='bold', fontsize=11)
    for i, k in enumerate(ABL):
        q = d[k]
        col = COL[i]
        if i == 0:
            for ax in (a, t):
                ax.axhspan(-0.42, 0.42, color='#C0EFE6', zorder=0)
        jitter = i + rng.uniform(-0.24, 0.24, 20)
        inside = q['v'] <= 1.10
        a.scatter(q['v'][inside], jitter[inside], s=32, color=col, edgecolor='white', linewidth=0.45, zorder=3)
        # values beyond the axis limit are written out
        for j in np.flatnonzero(~inside):
            a.annotate(
                f'{q["v"][j]:.5f} (run {j})',
                xy=(1.10, i),
                xytext=(1.097, i),
                ha='right',
                va='center',
                color=col,
                fontsize=10,
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=col, lw=1.2),
                annotation_clip=False,
            )
        a.errorbar(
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
            zorder=5,
        )
        if i == 0:
            t.text(0.5, i, 'Reference', ha='center', va='center', color=TEAL, fontweight='bold', fontsize=11)
        else:
            r = t2.iloc[i]
            t.text(0.22, i, r['reference_wins'], ha='center', va='center', fontweight='bold', fontsize=11)
            t.text(0.78, i, f'{r["p_holm"]:.3f}', ha='center', va='center', fontsize=11)
    b.set_title('(b) LR4 gain', loc='left', pad=19)
    for i, (base, ref, col) in enumerate([(ABL[0], CONTROL[0], TEAL), (ABL[4], CONTROL[1], SLATE)]):
        gain = 100 * (d[base]['v'] - d[ref]['v']) / d[base]['v']
        b.scatter(i + rng.uniform(-0.17, 0.17, 20), gain, s=35, c=col, edgecolor='white', linewidth=0.45, zorder=3)
        b.hlines(np.median(gain), i - 0.25, i + 0.25, color=INK, lw=2.3, zorder=4)
        b.text(
            i,
            0.97,
            f'{sum(gain>0)}/20',
            ha='center',
            va='top',
            fontweight='bold',
            color=col,
            transform=b.get_xaxis_transform(),
        )
    b.axhline(0, color=INK, ls='--', lw=1)
    b.set_xticks([0, 1], ['D-DMGSO', 'PSO'])
    b.set_xlim(-0.48, 1.48)
    b.set_ylabel('Paired FS reduction (%)')
    b.grid(axis='y')
    b.set_ylim(bottom=min(-0.08, b.get_ylim()[0]), top=b.get_ylim()[1] * 1.18)
    c.set_title('(c) Refined outcomes', loc='left', pad=19)
    x = d[CONTROL[0]]['v']
    y = d[CONTROL[1]]['v']
    lo = min(x.min(), y.min(), IS_REGION) - 0.002
    hi = max(x.max(), y.max()) + 0.004
    c.plot([lo, hi], [lo, hi], ls='--', lw=1.3, color=INK)
    for mask, col, marker in [(x < y, TEAL, 'o'), (x > y, SLATE, 's'), (x == y, INK, 'D')]:
        c.scatter(x[mask], y[mask], c=col, marker=marker, s=42, edgecolor='white', linewidth=0.6, zorder=3)
    c.set(xlim=(lo, hi), ylim=(lo, hi), xlabel='D-DMGSO + LR4 FS', ylabel='PSO + LR4 FS')
    c.set_aspect('equal', adjustable='box')
    c.set_anchor('N')
    c.grid()
    c.xaxis.set_major_locator(MaxNLocator(4))
    c.yaxis.set_major_locator(MaxNLocator(4))
    c.text(
        0.04,
        0.96,
        f'{sum(x<y)}/20 vs {sum(y<x)}/20\nHolm p = {t3.iloc[1]["p_holm"]:.3f}',
        transform=c.transAxes,
        va='top',
        fontsize=11,
        fontweight='bold',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9),
    )
    c.text(0.96, 0.04, 'Equality line', transform=c.transAxes, ha='right', va='bottom', fontsize=9)
    fig.text(
        0.125, 0.12, 'Dots: individual runs | Diamonds: median and 95% bootstrap CI', fontsize=11, fontweight='bold'
    )
    fig.text(0.125, 0.075, 'Wins: full D-DMGSO lower than comparator; Holm p from Table 12.', fontsize=10)
    fig.text(0.125, 0.037, 'Arrows: off-scale FS values (retained in all statistics).', fontsize=10)
    fig.text(0.73, 0.12, 'Panel (b): positive values indicate improvement.', ha='center', fontsize=10)
    fig.text(0.73, 0.075, 'Panel (c): matched run IDs; above equality favours D-DMGSO.', ha='center', fontsize=10)
    save(fig, 'Figure_12_ablation_and_refinement')


def figure_13(d):
    """Geometry of run 2 before and after refinement."""
    n = np.load(DATA / 'model_derived' / 'terrain_grids.npz')
    xs, ys, G = [n['caseA_roi_' + i] for i in 'xyz']
    X, Y = np.meshgrid(xs, ys)
    G_all = G
    v0, f0 = read_mesh('caseA_region_run2_after_search.obj')
    v1, f1 = read_mesh('caseA_region_run2_after_LR4.obj')

    def raster(v, f):
        return np.ma.filled(tri.LinearTriInterpolator(tri.Triangulation(v[:, 0], v[:, 1], f), v[:, 2])(X, Y), np.nan)

    Z0, Z1 = raster(v0, f0), raster(v1, f1)
    m0 = np.isfinite(G) & np.isfinite(Z0) & (G - Z0 > 0.5)
    m1 = np.isfinite(G) & np.isfinite(Z1) & (G - Z1 > 0.5)
    common = m0 & m1
    dz = Z1 - Z0
    depth = G - Z0
    print(f'vertical change: {dz[common].min():.2f} to {dz[common].max():.2f} m')
    iy, ix = np.where(m0 | m1)
    pad = 14
    sl = (
        slice(max(iy.min() - pad, 0), min(iy.max() + pad + 1, len(ys))),
        slice(max(ix.min() - pad, 0), min(ix.max() + pad + 1, len(xs))),
    )
    X, Y, G, Z0, Z1, m0, m1, common, depth, dz = [v[sl] for v in (X, Y, G, Z0, Z1, m0, m1, common, depth, dz)]
    nd = Normalize(0, np.ceil(depth[m0].max() / 10) * 10)
    dl = np.ceil(np.max(np.abs(dz[common])) / 5) * 5
    nz = TwoSlopeNorm(vmin=-dl, vcenter=0, vmax=dl)
    cd = LinearSegmentedColormap.from_list('depth', ['#E8F7D0', '#52C9B6', '#007BB5', '#12337C'])
    cz = LinearSegmentedColormap.from_list('change', ['#092B85', '#1E88DB', '#F7F7F5', '#E5512B', '#8B0624'])
    gold = '#D19A19'
    fig = plt.figure(figsize=(13.2, 6.6))
    axes = [
        fig.add_axes([0.025, 0.20, 0.47, 0.70], projection='3d'),
        fig.add_axes([0.505, 0.20, 0.47, 0.70], projection='3d'),
    ]
    zmin = np.nanmin(np.r_[Z0[m0], Z1[m1], G[np.isfinite(G)]])
    zmax = np.nanmax(G)
    aspect = (X.max() - X.min(), Y.max() - Y.min(), zmax - zmin + 12)
    ground = shaded_terrain(xs, ys, G_all)[sl][..., :3]
    for i, (ax, z, m) in enumerate(zip(axes, [Z0, Z1], [m0, m1])):
        surf = np.where(m, z, G)
        rgb = np.dstack([ground.copy(), np.ones(G.shape)])
        if i == 0:
            rgb[m] = cd(nd(depth[m]))
        else:
            rgb[common] = cz(nz(dz[common]))
            rgb[m & ~common] = (*to_rgb(gold), 1)
        ax.plot_surface(X, Y, surf, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.set_proj_type('ortho')
        ax.view_init(elev=39, azim=-58)
        ax.set_box_aspect(aspect)
        ax.set(
            xlim=(X.min(), X.max()),
            ylim=(Y.min(), Y.max()),
            zlim=(zmin - 5, zmax + 7),
            xlabel='x (m)',
            ylabel='y (m)',
            zlabel='Elevation (m)',
        )
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4, integer=True))
            axis.pane.set_facecolor((0.97, 0.97, 0.97, 1))
            axis.pane.set_edgecolor('#BCC4CE')
        ax.tick_params(pad=0, labelsize=10)
    fig.text(
        0.045, 0.94, f'(a) After parametric search | FS = {d[ABL[0]]["v"][2]:.4f}', fontsize=15, fontweight='bold'
    )
    fig.text(
        0.525, 0.94, f'(b) After LR4 refinement | FS = {d[CONTROL[0]]["v"][2]:.4f}', fontsize=15, fontweight='bold'
    )
    for pos, cm, norm, lab in [
        ([0.09, 0.135, 0.34, 0.026], cd, nd, 'Depth below ground (m)'),
        ([0.58, 0.135, 0.34, 0.026], cz, nz, 'Vertical change at fixed (x, y) (m)'),
    ]:
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap=cm), cax=fig.add_axes(pos), orientation='horizontal'
        )
        cb.set_label(lab, fontweight='bold', labelpad=5)
        cb.ax.tick_params(labelsize=11)
    fig.legend(
        handles=[
            Patch(facecolor=TERRAIN, label='Terrain'),
            Patch(facecolor=gold, label='Refined cutaway outside common footprint'),
        ],
        loc='lower center',
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        fontsize=11,
    )
    save(fig, 'Figure_13_geometry_before_and_after_LR4')


if __name__ == '__main__':
    use_style()
    data, ablation, control = load()
    figure_12(data, ablation, control)
    figure_13(data)
