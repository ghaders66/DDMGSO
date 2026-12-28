"""Figures 19 and 20: best-of-k selection and bend sensitivity in Case B.

Usage: python analysis/figures_19_20.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import CASE_B, IS_B, RESULTS, best_of_k, final_fs
from figstyle import INK, save, use_style

COLORS = ['#D65A00', '#008474', '#7022C9', '#006BCB', '#334155']
KS = np.arange(1, 11)


def figure_19(d):
    """Probability of reaching a target FS with the best of k searches."""
    fig = plt.figure(figsize=(13.6, 6.6))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1, 1, 0.045], left=0.025, right=0.94, bottom=0.21, top=0.89, wspace=0.10
    )
    cm = LinearSegmentedColormap.from_list(
        'probability3d', ['#163478', '#2258C5', '#009F96', '#B5E34A', '#F7C72D', '#EA650F']
    )
    norm = Normalize(0, 1)
    for i, (key, title) in enumerate([('joint prior', '(a) Joint prior'), ('slope prior', '(b) Slope prior')]):
        ax = fig.add_subplot(gs[i], projection='3d')
        search, refined = d[key]
        ranked = np.sort(refined)
        lo, hi = 1.12, 1.8
        edges = np.unique(np.r_[lo, ranked[(ranked > lo) & (ranked < hi)], IS_B, hi])
        probs = np.array([best_of_k(search, refined, k, edges[:-1]) for k in KS])
        at_is = np.array([best_of_k(search, refined, k, IS_B)[0] for k in KS])
        verts = []
        colors = []
        # one strip per number of searches k
        for j, k in enumerate(KS):
            x0, x1 = k - 0.44, k + 0.44
            for h, (t0, t1) in enumerate(zip(edges[:-1], edges[1:])):
                z = float(probs[j, h])
                color = cm(norm(z))
                verts.append([(x0, t0, z), (x1, t0, z), (x1, t1, z), (x0, t1, z)])
                colors.append(color)
                if h and z > probs[j, h - 1] + 1e-14:
                    z0 = float(probs[j, h - 1])
                    verts.append([(x0, t0, z0), (x1, t0, z0), (x1, t0, z), (x0, t0, z)])
                    colors.append(cm(norm((z0 + z) / 2)))
        poly = Poly3DCollection(verts, facecolors=colors, edgecolors=(0.08, 0.12, 0.19, 0.33), linewidths=0.32)
        ax.add_collection3d(poly)
        for k, z in zip(KS, at_is):
            ax.plot([k - 0.39, k + 0.39], [IS_B, IS_B], [z, z], color=INK, lw=2.2, zorder=20)
            ax.plot([k], [IS_B], [z], marker='o', ms=3, mfc='white', mec=INK, ls='none', zorder=21)
        ax.plot([0.55, 10.45], [IS_B, IS_B], [0, 0], color=INK, ls='--', lw=1.4)
        ax.set(xlim=(0.5, 10.5), ylim=(lo, hi), zlim=(0, 1.02))
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.set_yticks([1.2, IS_B, 1.5, 1.7])
        ax.set_yticklabels(['1.20', '1.3379', '1.50', '1.70'])
        ax.set_zticks([0, 0.25, 0.5, 0.75, 1])
        ax.zaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('Number of searches, k', labelpad=9, fontweight='bold')
        ax.set_ylabel('Target Spencer FS, t', labelpad=12, fontweight='bold')
        ax.set_zlabel('Success probability', labelpad=8, fontweight='bold')
        ax.set_title(title, loc='left', pad=6, fontsize=16, fontweight='bold')
        ax.view_init(elev=31, azim=-122)
        ax.set_box_aspect((1.1, 1.25, 0.84))
        ax.tick_params(pad=1, labelsize=11)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.95, 0.96, 0.98, 1))
            axis.pane.set_edgecolor((0.79, 0.82, 0.87, 1))
            axis._axinfo['grid']['color'] = (0.73, 0.77, 0.83, 0.62)
            axis._axinfo['grid']['linewidth'] = 0.6
        fig.text(
            [0.242, 0.681][i],
            0.115,
            f'At k = 10 and IS target: {at_is[-1]:.1%}',
            ha='center',
            fontsize=13,
            fontweight='bold',
            color=INK,
        )
    cb = fig.add_subplot(gs[2])
    sm = ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    bar = fig.colorbar(sm, cax=cb)
    bar.set_ticks([0, 0.25, 0.5, 0.75, 1])
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    bar.set_label('Success probability', fontweight='bold', labelpad=8)
    fig.legend(
        handles=[
            Line2D([0], [0], color=INK, marker='o', markerfacecolor='white', lw=2, label='IS target = 1.3379'),
            Line2D([0], [0], color=INK, ls='--', lw=1.4, label='IS target projected to base'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, 0.975),
        ncol=2,
        fontsize=12,
        frameon=False,
    )
    fig.text(
        0.5,
        0.065,
        'Exact subset probabilities from 20 recorded runs per method. Separate strips represent integer k; vertical faces mark CDF jumps.',
        ha='center',
        fontsize=11,
    )
    save(fig, 'Figure_19_best_of_k')


def figure_20(y):
    """Refined FS of five surfaces for different limits of the bend between 10 m cells."""
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(left=0.115, right=0.965, bottom=0.19, top=0.79)
    x = np.arange(4)
    names = ['Joint prior, run 4', 'PSO, run 8', 'Kinetic I, run 4', 'Kinetic II, run 1', 'Slope prior, run 1']
    colors = [COLORS[i] for i in [0, 4, 2, 3, 1]]
    for v, n, c, m in zip(y, names, colors, ['o', 's', '^', 'D', 'P']):
        ax.plot(x, v, color=c, lw=2.1, marker=m, ms=7.5, label=n)
    best = y.min(axis=0)
    ax.plot(x, best, color=INK, lw=3.3, marker='D', ms=9, mfc='white', mew=1.8, label='Best of five', zorder=8)
    ax.axhline(IS_B, color=INK, ls='--', lw=1.6)
    ax.text(1.48, IS_B + 0.008, 'IS = 1.3379', fontweight='bold', va='bottom', fontsize=12)
    for i, v in enumerate(best):
        ax.annotate(
            f'{v:.3f}',
            (i, v),
            xytext=(0, -17),
            textcoords='offset points',
            ha='center',
            va='top',
            fontweight='bold',
            fontsize=13,
            color=INK,
        )
    ax.annotate(
        '8.8% below IS',
        xy=(0, best[0]),
        xytext=(0.18, 1.17),
        ha='left',
        fontsize=12,
        fontweight='bold',
        color='#006BCB',
        arrowprops=dict(arrowstyle='->', lw=1.5, color='#006BCB'),
    )
    ax.set_xticks(x, ['25°', '35°', '50°', 'Unlimited'])
    ax.set_xlabel('Maximum allowed bend (categorical settings)')
    ax.set_ylabel('Spencer FS after LR4')
    ax.set_xlim(-0.24, 3.24)
    ax.set_ylim(1.105, 1.405)
    ax.grid(axis='y', alpha=0.8)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, 1.035), ncol=3, fontsize=11.5, handlelength=2.6, columnspacing=1.6
    )
    fig.text(
        0.5,
        0.055,
        'Five fixed base surfaces; 1,000 refinement evaluations per setting. Bend is not the SAO concavity angle.',
        ha='center',
        fontsize=11,
    )
    save(fig, 'Figure_20_bend_sensitivity')


if __name__ == '__main__':
    use_style()
    figure_19(
        {
            k: (final_fs(CASE_B, f'{k} 600'), final_fs(CASE_B, f'{k} 600 + LR4 1000'))
            for k in ('joint prior', 'slope prior')
        }
    )
    bend = pd.read_csv(RESULTS / 'bend_sensitivity.csv', dtype={'bend_limit_deg': str}, keep_default_na=False)
    figure_20(
        bend.pivot(index='surface', columns='bend_limit_deg', values='FS_after_LR4')[
            ['25', '35', '50', 'none']
        ].to_numpy()
    )
