import os

import matplotlib.pyplot as plt
import moocore
import numpy as np
from matplotlib.lines import Line2D

from compare_final_sets import OUT, PROBLEMS, SEEDS, load_final_front

OBJECTIVES = ['Water supply cost\n(shortage index)', 'Peak flood release\n(cfs)',
              'Environmental alteration\n(TAF/day)', 'Hydropower\n(−GWh/yr)']
HIGHLIGHTS = [  # (label, objective index or None for compromise, colour, marker, linestyle)
    ('Best water supply', 0, '#0072B2', 'o', '-'),
    ('Best flood control', 1, '#D55E00', 's', '-'),
    ('Best environmental flows', 2, '#009E73', '^', '-'),
    ('Best hydropower', 3, '#E69F00', 'D', '--'),
    ('Compromise', None, '#CC79A7', '*', '-'),
]
GREY, NOT_DOM, DOM = '#b0b0b0', '#56B4E9', '#882255'


def reference_set(pattern):
    """Non-dominated union of the final archives of all seeds."""
    pooled = np.vstack([load_final_front(pattern.format(seed=s)) for s in SEEDS])
    return np.unique(moocore.filter_dominated(pooled), axis=0)


def select(data, j):
    """Index of the highlighted solution in normalised data: lowest value on objective j
    (first in the reference set's sorted order if tied), or the compromise if j is None."""
    if j is None:
        return int(np.argmin(np.linalg.norm(data, axis=1)))
    return int(np.argmin(data[:, j]))


def dominated_by(a, b):
    """Boolean mask over b: True where some point of a Pareto-dominates it."""
    return np.array([(np.all(a <= p, axis=1) & np.any(a < p, axis=1)).any() for p in b])


def style_axes(ax, title):
    x = np.arange(len(OBJECTIVES))
    for xi in x:
        ax.axvline(xi, color='black', lw=0.8, zorder=0)
    ax.set_xlim(-0.05, x[-1] + 0.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(x, OBJECTIVES, fontsize=8)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', length=0)
    for side in ('top', 'right', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_ylabel('Normalized value\n← direction of preference', fontsize=8)
    ax.set_title(title, loc='left', fontsize=10)


def pareto_panel(ax, data, title):
    x = np.arange(data.shape[1])
    for row in data:
        ax.plot(x, row, color=GREY, lw=0.5, alpha=0.6, zorder=1)
    for label, j, colour, marker, ls in HIGHLIGHTS:
        i = select(data, j)
        ax.plot(x, data[i], color=colour, lw=1.8, ls=ls, marker=marker, ms=7,
                mec='white', mew=0.8, zorder=3)
    style_axes(ax, title)


def dominance_panel(ax, data, mask, title, other, dominated_on_top=True):
    x = np.arange(data.shape[1])
    z_dom, z_not = (2, 1) if dominated_on_top else (1, 2)
    for row in data[~mask]:
        ax.plot(x, row, color=NOT_DOM, lw=0.7, alpha=0.8, zorder=z_not)
    for row in data[mask]:
        ax.plot(x, row, color=DOM, lw=0.8, ls='--', alpha=0.9, zorder=z_dom)
    style_axes(ax, title)
    ax.set_title(title, loc='left', fontsize=10, pad=24)
    ax.legend(handles=[Line2D([], [], color=NOT_DOM, lw=1.2,
                              label=f'Not dominated by {other} ({(~mask).sum()}/{len(mask)})'),
                       Line2D([], [], color=DOM, lw=1.2, ls='--',
                              label=f'Dominated by {other} ({mask.sum()}/{len(mask)})')],
              loc='lower left', bbox_to_anchor=(0, 0.99), ncol=2, fontsize=8, frameon=False,
              handlelength=2.5, borderaxespad=0)


# objective name, unit, sign to report it in (hydropower stored as -GWh/yr), better direction, decimals
TABLE_OBJECTIVES = [
    ('Water supply cost', 'shortage index', 1, 'min', 3),
    ('Peak flood release', 'cfs', 1, 'min', 0),
    ('Environmental alteration', 'TAF/day', 1, 'min', 3),
    ('Hydropower', 'GWh/yr', -1, 'max', 1),
]


def statistics_table(sets, dominated):
    """sets / dominated: dict algorithm -> raw objective array / mask dominated by the other algorithm."""
    import pandas as pd
    rows = []
    for alg, data in sets.items():
        row = {'Algorithm': alg, 'Solutions': len(data),
               'Dominated by other': int(dominated[alg].sum()),
               'Dominated by other (%)': 100 * dominated[alg].mean()}
        for j, (name, _, sign, better, _) in enumerate(TABLE_OBJECTIVES):
            v = sign * data[:, j]
            row[f'{name} mean'] = v.mean()
            row[f'{name} sd'] = v.std(ddof=1)
            row[f'{name} best'] = v.min() if better == 'min' else v.max()
        rows.append(row)
    return pd.DataFrame(rows).set_index('Algorithm')


def latex_table(df):
    algs = list(df.index)
    def fmt(v, dec):
        return f'{v:,.{dec}f}'.replace(',', '{,}')
    def bold_if(alg, col, better, text):
        vals = df[col]
        best = vals.min() if better == 'min' else vals.max()
        return rf'\textbf{{{text}}}' if vals[alg] == best and vals.nunique() > 1 else text
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Folsom reference sets (non-dominated union of five seeds) of ForestBORG and the original POT: '
             r'mean $\pm$ standard deviation and best value of each objective, and the number of solutions dominated '
             r'by the other algorithm. Best value per row in bold.}',
             r'\label{tab:pareto_comparison_folsom}',
             r'\begin{tabular}{ll' + 'r' * len(algs) + '}', r'\toprule',
             ' & & ' + ' & '.join(algs) + r' \\', r'\midrule',
             r'\multicolumn{2}{l}{Solutions in reference set} & ' + ' & '.join(str(df.loc[a, 'Solutions']) for a in algs) + r' \\',
             r'\multicolumn{2}{l}{Dominated by the other algorithm $\downarrow$} & ' + ' & '.join(
                 bold_if(a, 'Dominated by other (%)', 'min',
                         f"{df.loc[a, 'Dominated by other']} ({df.loc[a, 'Dominated by other (%)']:.1f}\\%)") for a in algs) + r' \\',
             r'\midrule']
    for name, unit, _, better, dec in TABLE_OBJECTIVES:
        arrow = r'$\downarrow$' if better == 'min' else r'$\uparrow$'
        mean = ' & '.join(bold_if(a, f'{name} mean', better,
                                  f"{fmt(df.loc[a, f'{name} mean'], dec)} $\\pm$ {fmt(df.loc[a, f'{name} sd'], dec)}") for a in algs)
        best = ' & '.join(bold_if(a, f'{name} best', better, fmt(df.loc[a, f'{name} best'], dec)) for a in algs)
        lines += [rf'{name} ({unit}) {arrow} & mean $\pm$ sd & {mean} \\', rf' & best & {best} \\']
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    patterns = PROBLEMS['Folsom']
    fb, pot = reference_set(patterns['ForestBORG']), reference_set(patterns['POT'])
    both = np.vstack([fb, pot])
    lo, hi = both.min(axis=0), both.max(axis=0)
    fb_n, pot_n = (fb - lo) / (hi - lo), (pot - lo) / (hi - lo)
    pot_dom, fb_dom = dominated_by(fb, pot), dominated_by(pot, fb)
    print(f'ForestBORG reference set: {len(fb)} solutions, {fb_dom.sum()} dominated by POT')
    print(f'POT reference set:        {len(pot)} solutions, {pot_dom.sum()} dominated by ForestBORG')

    table = statistics_table({'ForestBORG': fb, 'POT': pot}, {'ForestBORG': fb_dom, 'POT': pot_dom})
    table.to_csv(os.path.join(OUT, 'pareto_comparison_folsom.csv'))
    with open(os.path.join(OUT, 'pareto_comparison_folsom.tex'), 'w') as f:
        f.write(latex_table(table))
    print(table.T.to_string(float_format=lambda v: f'{v:,.3f}'))
    print('saved figs/pareto_comparison_folsom.csv/.tex')

    fig, axes = plt.subplots(2, 2, figsize=(14, 7.2))
    pareto_panel(axes[0, 0], fb_n, f'a) ForestBORG reference set ({len(fb)} solutions)')
    pareto_panel(axes[0, 1], pot_n, f'b) POT reference set ({len(pot)} solutions)')
    # about half of POT's set is dominated: draw the surviving half on top so it stays visible
    dominance_panel(axes[1, 0], pot_n, pot_dom, 'c) POT solutions dominated by ForestBORG', 'ForestBORG',
                    dominated_on_top=False)
    dominance_panel(axes[1, 1], fb_n, fb_dom, 'd) ForestBORG solutions dominated by POT', 'POT')

    handles = [Line2D([], [], color=GREY, lw=1, label='All solutions')] + [
        Line2D([], [], color=c, lw=1.8, ls=ls, marker=mk, ms=7, mec='white', label=lab)
        for lab, _, c, mk, ls in HIGHLIGHTS]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 0.505), ncol=6, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.08, hspace=0.62, wspace=0.18)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_pareto_comparison_folsom.{ext}'), dpi=300, bbox_inches='tight')
    print('saved figs/fig_pareto_comparison_folsom.png/.pdf')


if __name__ == '__main__':
    main()
