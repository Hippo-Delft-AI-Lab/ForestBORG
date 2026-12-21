
import datetime as dt
import glob
import os
import pickle

import matplotlib.pyplot as plt
import moocore
import numpy as np
from matplotlib.patches import Patch

from compare_final_sets import DATA, OUT, PROBLEMS, SEEDS
from plot_pareto_comparison import HIGHLIGHTS, select

ALGORITHMS = ['ForestBORG', 'POT']
ACTION_LABELS = {'Release_Demand': 'Release\ndemand', 'Hedge_90': 'Hedge 90%', 'Hedge_80': 'Hedge 80%',
                 'Hedge_70': 'Hedge 70%', 'Hedge_60': 'Hedge 60%', 'Hedge_50': 'Hedge 50%',
                 'Flood_Control': 'Flood\ncontrol'}
# delivery actions on one blue ramp (darker = more water released), flood control apart
ACTION_COLORS = {'Release_Demand': '#08306b', 'Hedge_90': '#08519c', 'Hedge_80': '#2171b5',
                 'Hedge_70': '#4292c6', 'Hedge_60': '#6baed6', 'Hedge_50': '#9ecae1',
                 'Flood_Control': '#D55E00'}
DARK_TEXT = {'Hedge_60', 'Hedge_50'}
UNITS = {'Storage': ' TAF', 'Inflow': ' TAF/d', 'Day': ''}


def load_pooled(pattern):
    """Objective values and trees of the non-dominated union of all seeds' final archives."""
    F, trees = [], []
    for seed in SEEDS:
        head, tail = pattern.format(seed=seed).split('*')
        path, = glob.glob(os.path.join(DATA, glob.escape(head) + '*' + tail))
        with open(path, 'rb') as fh:
            snap = pickle.load(fh)
        f_key, t_key = ('Archive_solutions', 'Archive_trees') if 'Archive_solutions' in snap else ('best_f', 'best_P')
        F.append(np.asarray(snap[f_key][-1], dtype=float))
        trees += list(snap[t_key][-1])
    F = np.vstack(F)
    keep = moocore.is_nondominated(F)                       # one copy of duplicate points
    # same (sorted) order as plot_pareto_comparison.reference_set, so ties pick the same solution
    _, first = np.unique(F[keep], axis=0, return_index=True)
    idx = np.flatnonzero(keep)[first]
    return F[idx], [trees[i] for i in idx]


def condition(node):
    name, thr = node.name, int(node.threshold)
    if name == 'Day':
        date = dt.date(2001, 10, 1) + dt.timedelta(days=thr - 1)
        return f'Day < {thr}\n({date:%d %b})'
    return f'{name} < {thr}{UNITS.get(name, "")}'


def layout(root):
    """x (leaf order) and depth of every node; parents centred over their children."""
    pos, leaves = {}, [0]

    def walk(node, depth):
        if not node.is_feature:
            pos[id(node)] = (leaves[0], depth)
            leaves[0] += 1
        else:
            walk(node.l, depth + 1)
            walk(node.r, depth + 1)
            pos[id(node)] = ((pos[id(node.l)][0] + pos[id(node.r)][0]) / 2, depth)
    walk(root, 0)
    return pos, leaves[0]


def draw_tree(ax, tree, objectives):
    tree.build()
    pos, n_leaves = layout(tree.root)
    depth = max(d for _, d in pos.values())
    span = max(n_leaves - 1, 1)
    xy = {k: (x / span if n_leaves > 1 else 0.5, 1 - d / max(depth, 1) * 0.82) for k, (x, d) in pos.items()}

    def edges(node):
        if not node.is_feature:
            return
        (x0, y0) = xy[id(node)]
        for child, label in ((node.l, 'T'), (node.r, 'F')):
            x1, y1 = xy[id(child)]
            ax.plot([x0, x1], [y0, y1], color='#555555', lw=0.8, zorder=1)   # boxes drawn on top
            ax.text((x0 + x1) / 2 + (-0.012 if label == 'T' else 0.012), (y0 + y1) / 2, label,
                    ha='right' if label == 'T' else 'left', va='center', fontsize=6.5, color='#555555')
            edges(child)
    edges(tree.root)

    for node in tree.L:
        x, y = xy[id(node)]
        if node.is_feature:
            fc, ec, tc, text = 'white', '#333333', '#1a1a1a', condition(node)
        else:
            a = str(node.value)
            fc, ec, tc, text = ACTION_COLORS[a], ACTION_COLORS[a], '#1a1a1a' if a in DARK_TEXT else 'white', ACTION_LABELS[a]
        ax.text(x, y, text, ha='center', va='center', fontsize=6.5, color=tc, zorder=3, linespacing=0.95,
                bbox=dict(boxstyle='round,pad=0.35', fc=fc, ec=ec, lw=0.8))   # box sized to its text

    ws, flood, env, hydro = objectives
    ax.text(0.5, -0.04, f'water supply {ws:.3f} · peak flood {flood:,.0f} cfs\n'
                        f'env. alteration {env:.3f} TAF/d · hydropower {-hydro:.1f} GWh/yr',
            ha='center', va='top', fontsize=6.5, color='#444444', transform=ax.transAxes)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(0.0, 1.1)
    ax.axis('off')


def main():
    pooled = {alg: load_pooled(PROBLEMS['Folsom'][alg]) for alg in ALGORITHMS}
    both = np.vstack([pooled[a][0] for a in ALGORITHMS])
    lo, hi = both.min(axis=0), both.max(axis=0)

    # rows = algorithms, columns = solutions of special interest
    fig, axes = plt.subplots(len(ALGORITHMS), len(HIGHLIGHTS), figsize=(22, 7.5))
    for row, alg in enumerate(ALGORITHMS):
        F, trees = pooled[alg]
        norm = (F - lo) / (hi - lo)
        print(f'{alg}: {len(F)} solutions in reference set')
        for col, (label, j, colour, _, _) in enumerate(HIGHLIGHTS):
            i = select(norm, j)
            print(f'  {label:26s} {trees[i]}')
            draw_tree(axes[row, col], trees[i], F[i])
            if row == 0:
                axes[row, col].set_title(f'{"ABCDE"[col]}) {label}', fontsize=11, fontweight='bold',
                                         color=colour, pad=12)
        axes[row, 0].text(-0.12, 0.55, alg, transform=axes[row, 0].transAxes, rotation=90,
                          fontsize=13, ha='center', va='center')

    handles = [Patch(fc=ACTION_COLORS[a], ec=ACTION_COLORS[a], label=ACTION_LABELS[a].replace('\n', ' '))
               for a in ACTION_LABELS]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.1, hspace=0.35, wspace=0.06)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_policy_trees_folsom.{ext}'), dpi=300, bbox_inches='tight')
    print('saved figs/fig_policy_trees_folsom.png/.pdf')


if __name__ == '__main__':
    main()
