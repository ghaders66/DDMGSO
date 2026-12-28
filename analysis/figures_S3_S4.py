"""Figures S3 and S4: convergence of the search and of the refinement.

Usage: python analysis/figures_S3_S4.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import NullFormatter, NullLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import CASE_B, IS_B, IS_COUNT_B, IS_REGION, REGION, SEARCHES_B, joined_traces
from figstyle import INK, save, use_style

COLORS = ['#D65A00', '#008474', '#7022C9', '#006BCB', '#334155']
LABELS = ['Joint prior', 'Slope prior', 'Kinetic I', 'Kinetic II', 'PSO']
SWITCH = '#8A5E00'


def figure_s3():
    """Median and interquartile range of the best FS in Case B."""
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.97)
    first = 20
    for key, text, color in zip(SEARCHES_B, LABELS, COLORS):
        F = np.sort(joined_traces(CASE_B, f'{key} 600', f'{key} 600 + LR4 1000'), axis=0)
        F = np.where(np.isfinite(F), F, 1e6)
        x = np.arange(1, F.shape[1] + 1)
        low, mid, high = np.percentile(F, [25, 50, 75], axis=0)
        ax.fill_between(x[first - 1:], low[first - 1:], high[first - 1:], step='post', color=color, alpha=0.11, lw=0)
        ax.step(x[first - 1:], mid[first - 1:], where='post', color=color, lw=2.0, label=text)
    ax.set(xscale='log', yscale='log', xlim=(first, 20000), ylim=(1.1, 12.6))
    ax.axvline(600, color=SWITCH, lw=1.3)
    ax.text(660, 11.6, 'Switch to LR4\n(600 evaluations)', color=SWITCH, va='top', fontsize=11)
    ax.axhline(IS_B, color=INK, lw=1.3, ls='--')
    ax.scatter(IS_COUNT_B, IS_B, marker='*', s=170, color=INK, zorder=6)
    ax.text(10200, IS_B * 0.965, f'IS reference: {IS_B:.3f} ({IS_COUNT_B:,} evaluations)', ha='right', va='top', fontsize=11)
    ticks = [1.2, 1.5, 2, 3, 4, 6, 8, 10]
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([20, 100, 600, 1600, IS_COUNT_B], ['20', '100', '600', '1600', f'{IS_COUNT_B:,}'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Charged solver evaluations (log scale)')
    ax.set_ylabel('Best Spencer FS so far (log scale)')
    ax.legend(loc='upper right', bbox_to_anchor=(1, 0.86))
    save(fig, 'Figure_S3_convergence_case_B')


def figure_s4():
    """Best FS of every run, ordered by the final value."""
    cmap = LinearSegmentedColormap.from_list('fs', ['#163478', '#2258C5', '#009F96', '#B5E34A', '#F7C72D', '#EA650F'])
    fig = plt.figure(figsize=(13.2, 6.0))
    panels = [('(a) Case A, study region', joined_traces(REGION, 'D-DMGSO 600', 'D-DMGSO 600 + LR4 1000'), IS_REGION,
               (1.025, 1.10), (1.03, 1.06)),
              ('(b) Case B, joint prior', joined_traces(CASE_B, 'joint prior 600', 'joint prior 600 + LR4 1000'), IS_B,
               (1.1, 3.5), (1.1, 2.6))]
    for j, (title, F, reference, zlim, span) in enumerate(panels):
        F = F[np.argsort(-F[:, -1])]
        n, last = F.shape
        k = np.unique(np.round(np.logspace(np.log10(20), np.log10(last), 220)).astype(int))
        x = np.log10(k)
        norm = Normalize(*span)
        ax = fig.add_subplot(1, 2, j + 1, projection='3d')
        for r in range(n):
            z, y, color = np.clip(F[r, k - 1], *zlim), n - r, cmap(norm(F[r, -1]))
            outline = list(zip(x, np.full(len(x), y), z)) + [(x[-1], y, zlim[0]), (x[0], y, zlim[0])]
            ax.add_collection3d(Poly3DCollection([outline], facecolor=(*color[:3], 0.35), edgecolor='none'))
            ax.plot(x, np.full(len(x), y), z, color=color, lw=1.4)
        ax.plot([np.log10(600)] * 2, [0.5, n + 0.5], [zlim[0]] * 2, color=SWITCH, lw=2)
        ax.plot([x[-1]] * 2, [0.5, n + 0.5], [reference] * 2, color=INK, lw=1.6, ls='--')
        ax.set(xlim=(x[0], x[-1]), ylim=(0.5, n + 0.5), zlim=zlim)
        ax.set_xticks(np.log10([30, 100, 300, 600, 1600]), ['30', '100', '300', '600', '1600'])
        ax.set_yticks([1, 5, 10, 15, 20], ['1', '5', '10', '15', '20'])
        ax.set_box_aspect((1.5, 1, 0.75))
        ax.view_init(elev=22, azim=-62)
        ax.set_xlabel('Charged evaluations (log scale)', labelpad=10)
        ax.set_ylabel('Run, ordered by final FS', labelpad=6)
        ax.set_zlabel('Best Spencer FS so far', labelpad=6)
        fig.text(0.06 + 0.5 * j, 0.93, title, fontsize=15, fontweight='bold')
        fig.text(0.06 + 0.5 * j, 0.89, f'Dashed line: IS = {reference:.4f}; solid line on the base: switch to LR4', fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.96, bottom=0.04, top=0.92, wspace=0.08)
    save(fig, 'Figure_S4_convergence_of_runs')


if __name__ == '__main__':
    use_style()
    figure_s3()
    figure_s4()
