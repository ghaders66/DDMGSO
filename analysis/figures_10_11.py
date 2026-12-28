"""Figures 10 and 11: search-to-refinement transition in the study region of Case A.

Usage: python analysis/figures_10_11.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, FuncFormatter

from common import IS_COUNT_A, IS_REGION, REGION, TABLES, final_fs, joined_traces, traces
from figstyle import BLUE, INK, ORANGE, PURPLE, SLATE, TEAL, save, use_style

# (search, refinement) budgets
REF = (600, 1000)
ORDER = [(300, 0), (600, 0), (3000, 0), (300, 1300), REF, (600, 2400), (3000, 1000)]
COL = {
    (300, 0): '#475569',
    (600, 0): '#475569',
    (3000, 0): '#475569',
    (300, 1300): ORANGE,
    REF: TEAL,
    (600, 2400): BLUE,
    (3000, 1000): PURPLE,
}


def name(key):
    return f'D-DMGSO {key[0]}' + (f' + LR4 {key[1]}' if key[1] else '')


def label(key):
    return f'{key[0]:,} + {key[1]:,}'


def load():
    table = pd.read_csv(TABLES / 'table_11_budget_allocation.csv').set_index('configuration')
    stats = {}
    for key in ORDER:
        r = table.loc[name(key)]
        stats[key] = dict(
            v=final_fs(REGION, name(key)),
            med=float(np.median(final_fs(REGION, name(key)))),
            lo=r.ci_low,
            hi=r.ci_high,
            wins=r.reference_wins,
            p=r.p_holm,
        )

    def frame(t, first=5):
        return pd.DataFrame(t.T, index=np.arange(1, t.shape[1] + 1)).loc[first:]

    joined = {k: frame(joined_traces(REGION, name((k[0], 0)), name(k))) for k in ORDER if k[1]}
    return stats, joined, frame(traces(REGION, 'PSO 600'))


def figure_10(traces, pso):
    """Best FS found so far against the charged evaluations."""
    fig = plt.figure(figsize=(12.8, 5.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.1], left=0.075, right=0.975, bottom=0.18, top=0.75, wspace=0.31)
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
    selected = [(300, 1300), REF, (3000, 1000)]

    def band(ax, t, color, ls='-', width=2.4):
        q = np.quantile(t.to_numpy(), [0.25, 0.5, 0.75], axis=1)
        x = t.index.to_numpy()
        ax.fill_between(x, q[0], q[2], step='post', color=color, alpha=0.19, linewidth=0)
        ax.step(x, q[1], where='post', color=color, ls=ls, lw=width)
        return pd.Series(q[1], index=t.index)

    for ax in axes:
        ax.set_xscale('log')
        ax.minorticks_off()
        ax.grid(axis='y')
        ax.set_xlabel('Charged evaluations (log scale)', labelpad=9)
        ax.set_ylabel('Best-so-far Spencer FS')
        for k in selected:
            med = band(ax, traces[k], COL[k], width=2.9 if k == REF else 2.3)
            if ax is axes[1]:
                ax.scatter(k[0], med.loc[k[0]], s=85, facecolor='white', edgecolor=COL[k], linewidth=2.2, zorder=6)
        band(ax, pso, SLATE, ls='--', width=2.1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{int(x):,}'))
    a, b = axes
    a.set_title('(a) Initial exploration', loc='left', pad=12)
    a.set_xlim(5, 100)
    a.set_xticks([5, 10, 20, 50, 100])
    a.set_ylim(bottom=1.025)
    b.set_title('(b) Search-to-refinement transition', loc='left', pad=12)
    b.set_xlim(100, 14500)
    b.set_xticks([100, 300, 600, 1600, 3000, 4000, 12976])
    b.tick_params(axis='x', rotation=33)
    b.set_ylim(1.026, 1.103)
    b.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    b.axhline(IS_REGION, color=INK, lw=1.25, ls='--')
    b.scatter(IS_COUNT_A, IS_REGION, marker='*', s=230, color=INK, zorder=8)
    b.annotate(
        'IS reference\n1.0310 | 12,976 surfaces',
        xy=(IS_COUNT_A, IS_REGION),
        xytext=(11000, 1.065),
        ha='right',
        fontsize=11,
        fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=INK, lw=1.5),
    )
    med = traces[REF].iloc[-1].median()
    b.scatter(1600, med, s=115, facecolor=COL[REF], edgecolor='white', linewidth=1.2, zorder=8)
    b.annotate(
        f'{med:.4f} median\n1,600 evaluations',
        xy=(1600, med),
        xytext=(1600, 1.082),
        ha='center',
        color=COL[REF],
        fontweight='bold',
        fontsize=13,
        arrowprops=dict(arrowstyle='-', color=COL[REF], lw=1.6),
    )
    handles = [Line2D([0], [0], color=COL[k], lw=3, label=label(k)) for k in selected] + [
        Line2D([0], [0], color=SLATE, lw=2.5, ls='--', label='PSO 600 (search only)')
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.98),
        title='Search + LR4 evaluations',
        title_fontsize=13,
    )
    fig.text(
        0.5,
        0.835,
        'Lines: median   |   Bands: interquartile range (20 runs)   |   Open circles: switch to LR4',
        ha='center',
        fontsize=11,
    )
    save(fig, 'Figure_10_anytime_performance')


def figure_11(stats):
    """Final FS of every run and median gap to the IS result for the tested budgets."""
    fig = plt.figure(figsize=(14.2, 6.5))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[2.5, 1.02, 1.86], left=0.125, right=0.975, bottom=0.29, top=0.85, wspace=0.26
    )
    a = fig.add_subplot(gs[0, 0])
    t = fig.add_subplot(gs[0, 1], sharey=a)
    b = fig.add_subplot(gs[0, 2])
    a.set_title('(a) Final FS across allocations', loc='left', pad=16)
    a.set_ylim(6.6, -0.6)
    a.set_yticks(range(7), [label(k) for k in ORDER])
    a.set_xlabel('Final Spencer FS', labelpad=8)
    a.grid(axis='x')
    allv = np.concatenate([d['v'] for d in stats.values()])
    a.set_xlim(min(allv.min(), IS_REGION) - 0.003, allv.max() + 0.003)
    a.axvline(IS_REGION, color=INK, ls='--', lw=1.3)
    a.text(IS_REGION + 0.0004, 6.48, 'IS 1.0310', fontsize=9, fontweight='bold', va='bottom')
    rng = np.random.default_rng(42)
    t.set_axis_off()
    t.set_xlim(0, 1)
    t.text(0.25, -0.78, 'Wins', ha='center', fontweight='bold', fontsize=12)
    t.text(0.72, -0.78, 'Holm p', ha='center', fontweight='bold', fontsize=12)
    for i, k in enumerate(ORDER):
        d = stats[k]
        c = COL[k]
        if k == REF:
            a.axhspan(i - 0.44, i + 0.44, color='#C0EFE6', zorder=0)
            t.axhspan(i - 0.44, i + 0.44, color='#C0EFE6')
        a.scatter(
            d['v'],
            i + rng.uniform(-0.24, 0.24, 20),
            s=29,
            c=c,
            edgecolor='white',
            linewidth=0.45,
            alpha=0.96,
            zorder=3,
        )
        a.errorbar(
            d['med'],
            i,
            xerr=[[d['med'] - d['lo']], [d['hi'] - d['med']]],
            fmt='D',
            ms=7,
            mfc='white',
            mec=INK,
            mew=1.45,
            ecolor=INK,
            elinewidth=2.1,
            capsize=4,
            zorder=5,
        )
        if k == REF:
            t.text(0.5, i, 'Reference', ha='center', va='center', color=c, fontweight='bold', fontsize=12)
        else:
            t.text(0.25, i, d['wins'], ha='center', va='center', fontweight='bold')
            t.text(0.72, i, '<0.001' if d['p'] < 0.001 else f"{d['p']:.3f}", ha='center', va='center')
    b.set_title('(b) Tested budget combinations', loc='left', pad=16)
    xs = [300, 600, 3000]
    ys = [0, 1000, 1300, 2400]
    gaps = {k: 100 * (d['med'] / IS_REGION - 1) for k, d in stats.items()}
    cm = LinearSegmentedColormap.from_list('gap', ['#D9F04C', '#00A98A', '#007EB5', '#2438A6'])
    norm = Normalize(min(gaps.values()), max(gaps.values()))
    for j, r in enumerate(ys):
        for i, s in enumerate(xs):
            k = (s, r)
            g = gaps.get(k)
            fc = cm(norm(g)) if g is not None else '#E9EDF2'
            b.add_patch(Rectangle((i - 0.46, j - 0.46), 0.92, 0.92, facecolor=fc, edgecolor='white', linewidth=1))
            if g is None:
                b.text(i, j, '—', ha='center', va='center', fontweight='bold', color='#6B7280', fontsize=17)
                continue
            luminance = 0.2126 * fc[0] + 0.7152 * fc[1] + 0.0722 * fc[2]
            tc = INK if luminance > 0.52 else 'white'
            b.text(i, j + 0.12, f'{g:.2f}%', ha='center', va='center', fontsize=16, fontweight='bold', color=tc)
            b.text(i, j - 0.20, f'{s+r:,} FE', ha='center', va='center', fontsize=10, fontweight='bold', color=tc)
            if k == REF:
                b.add_patch(Rectangle((i - 0.44, j - 0.44), 0.88, 0.88, fill=False, edgecolor='#005D48', linewidth=3))
                b.text(i, j + 0.35, 'REF', ha='center', va='center', fontsize=9, fontweight='bold', color=tc)
    b.set_xlim(-0.5, 2.5)
    b.set_ylim(-0.5, 3.5)
    b.set_xticks(range(3), [f'{x:,}' for x in xs])
    b.set_yticks(range(4), [f'{y:,}' for y in ys])
    b.set_xlabel('Search budget (FE)', labelpad=8)
    b.set_ylabel('LR4 budget (FE)', labelpad=6)
    for spine in b.spines.values():
        spine.set_visible(False)
    b.tick_params(length=0)
    fig.text(
        0.13, 0.13, 'Dots: individual runs     Diamonds: median and 95% bootstrap CI', fontsize=11, fontweight='bold'
    )
    fig.text(0.13, 0.09, 'Wins: paired runs favouring 600 + 1,000; Holm-adjusted p-values (Table 11).', fontsize=10)
    fig.text(0.80, 0.13, 'Median FS above IS (%)', ha='center', fontsize=11, fontweight='bold')
    fig.text(0.80, 0.09, '— Not tested   |   REF: selected protocol', ha='center', fontsize=10)
    save(fig, 'Figure_11_budget_allocation')


if __name__ == '__main__':
    use_style()
    statistics, best, pso_best = load()
    figure_10(best, pso_best)
    figure_11(statistics)
