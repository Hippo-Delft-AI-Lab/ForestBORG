
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from compare_final_sets import OUT, PROBLEMS
from plot_pareto_comparison import NOT_DOM, DOM, dominated_by, reference_set, style_axes

FB_DOM = '#E69F00'   # ForestBORG solutions dominated by POT


def main():
    patterns = PROBLEMS['Folsom']
    fb, pot = reference_set(patterns['ForestBORG']), reference_set(patterns['POT'])
    both = np.vstack([fb, pot])
    lo, hi = both.min(axis=0), both.max(axis=0)
    fb_n, pot_n = (fb - lo) / (hi - lo), (pot - lo) / (hi - lo)
    pot_dom, fb_dom = dominated_by(fb, pot), dominated_by(pot, fb)
    rest = np.vstack([fb_n[~fb_dom], pot_n[~pot_dom]])

    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(fb_n.shape[1])
    # non-dominated solutions at the bottom, the small dominated groups on top so they stay visible
    for row in rest:
        ax.plot(x, row, color=NOT_DOM, lw=0.7, alpha=0.8, zorder=1)
    for row in pot_n[pot_dom]:
        ax.plot(x, row, color=DOM, lw=0.8, ls='--', alpha=0.9, zorder=2)
    for row in fb_n[fb_dom]:
        ax.plot(x, row, color=FB_DOM, lw=1.4, ls='-.', alpha=1.0, zorder=3)
    style_axes(ax, '')

    ax.legend(handles=[
        Line2D([], [], color=NOT_DOM, lw=1.2,
               label=f'Not dominated by the other algorithm ({len(rest)}/{len(fb) + len(pot)})'),
        Line2D([], [], color=DOM, lw=1.2, ls='--',
               label=f'POT dominated by ForestBORG ({pot_dom.sum()}/{len(pot)})'),
        Line2D([], [], color=FB_DOM, lw=1.4, ls='-.',
               label=f'ForestBORG dominated by POT ({fb_dom.sum()}/{len(fb)})')],
        loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, frameon=False,
        handlelength=2.5, borderaxespad=0)

    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_pareto_combined_folsom.{ext}'), dpi=300, bbox_inches='tight')
    print('saved figs/fig_pareto_combined_folsom.png/.pdf')


if __name__ == '__main__':
    main()
