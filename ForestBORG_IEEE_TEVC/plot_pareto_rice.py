
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from compare_final_sets import OUT
from plot_pareto_comparison import GREY, reference_set, select

PATTERN = 'RICE_ForestBORG_continuous_seed{seed}_nfe30000_*_snapshots.pkl'
OBJECTIVES = ['Welfare\n(−utility / $10^4$)', 'Climate damages\n(sum / $10^3$)',
              'Temperature overshoot\n(sum, °C)']
HIGHLIGHTS = [  # (label, objective index or None for compromise, colour, marker, linestyle)
    ('Best welfare', 0, '#0072B2', 'o', '-'),
    ('Best damages', 1, '#D55E00', 's', '-'),
    ('Best temperature', 2, '#009E73', '^', '--'),
    ('Compromise', None, '#CC79A7', '*', '-'),
]


def main():
    ref = reference_set(PATTERN)
    lo, hi = ref.min(axis=0), ref.max(axis=0)
    data = (ref - lo) / (hi - lo)
    print(f'reference set: {len(ref)} solutions')
    print('objective ranges (raw):', [f'{a:.3f} .. {b:.3f}' for a, b in zip(lo, hi)])

    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    x = np.arange(len(OBJECTIVES))
    for row in data:
        ax.plot(x, row, color=GREY, lw=0.6, alpha=0.7, zorder=1)
    for label, j, colour, marker, ls in HIGHLIGHTS:
        i = select(data, j)
        print(f'  {label:18s} raw {np.round(ref[i], 3)}  normalised {np.round(data[i], 3)}')
        ax.plot(x, data[i], color=colour, lw=1.8, ls=ls, marker=marker, ms=7, mec='white', mew=0.8, zorder=3)

    for xi in x:
        ax.axvline(xi, color='black', lw=0.8, zorder=0)
    ax.set_xlim(-0.05, x[-1] + 0.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(x, OBJECTIVES, fontsize=8)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', length=0)
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_ylabel('Normalized value\n← direction of preference', fontsize=8)
    ax.set_title(f'ForestBORG reference set, RICE continuous ({len(ref)} solutions)', loc='left', fontsize=10)

    handles = [Line2D([], [], color=GREY, lw=1, label='All solutions')] + [
        Line2D([], [], color=c, lw=1.8, ls=ls, marker=mk, ms=7, mec='white', label=lab)
        for lab, _, c, mk, ls in HIGHLIGHTS]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.25)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_pareto_rice_continuous.{ext}'), dpi=300, bbox_inches='tight')
    print('saved figs/fig_pareto_rice_continuous.png/.pdf')


if __name__ == '__main__':
    main()
