
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from compare_final_sets import OUT
from plot_pareto_comparison import select
from plot_pareto_rice import HIGHLIGHTS, PATTERN
from plot_policy_trees import layout, load_pooled

FEATURES = {'mat': 'mat', 'net_output': 'net output', 'year': 'year'}
MIU_BOUNDS = (2065, 2305)          # action bounds of miu in the RICE runs
YEARS = (2005, 2305)               # first and last simulated year (10-year steps)
LEVEL = 0.27                       # vertical distance between tree levels (axes fraction)
CMAP = plt.get_cmap('Blues_r')
MIU_NORM = Normalize(*MIU_BOUNDS)


def levers(value):
    """'miu_2106.158|sr_0.259|irstp_0.077|' -> {'miu': 2106.158, 'sr': 0.259, 'irstp': 0.077}"""
    return {k: float(v) for k, v in (item.split('_') for item in str(value).split('|') if item)}


def reachable(root):
    """ids of nodes that some simulated year can reach (only year splits are decidable)."""
    out = set()

    def walk(node, lo, hi):
        out.add(id(node))
        if not node.is_feature:
            return
        if node.name == 'year':
            if lo < node.threshold:                     # some year in [lo, hi] is < threshold
                walk(node.l, lo, min(hi, node.threshold - 1))
            if hi >= node.threshold:
                walk(node.r, max(lo, node.threshold), hi)
        else:
            walk(node.l, lo, hi)
            walk(node.r, lo, hi)
    walk(root, *YEARS)
    return out


def draw_tree(ax, tree, objectives):
    tree.build()
    pos, n_leaves = layout(tree.root)
    live = reachable(tree.root)
    span = max(n_leaves - 1, 1)
    xy = {k: (x / span if n_leaves > 1 else 0.5, 1 - d * LEVEL) for k, (x, d) in pos.items()}

    def edges(node):
        if not node.is_feature:
            return
        x0, y0 = xy[id(node)]
        for child, label in ((node.l, 'T'), (node.r, 'F')):
            x1, y1 = xy[id(child)]
            dead = id(child) not in live
            ax.plot([x0, x1], [y0, y1], color='#bbbbbb' if dead else '#555555', lw=0.8,
                    ls=':' if dead else '-', zorder=1)
            ax.text((x0 + x1) / 2 + (-0.012 if label == 'T' else 0.012), (y0 + y1) / 2, label,
                    ha='right' if label == 'T' else 'left', va='center', fontsize=7,
                    color='#bbbbbb' if dead else '#555555')
            edges(child)
    edges(tree.root)

    for node in tree.L:
        x, y = xy[id(node)]
        dead = id(node) not in live
        if node.is_feature:
            fc, ec, tc = 'white', '#333333', '#1a1a1a'
            thr = f'{node.threshold:.0f}' if node.name == 'year' else f'{node.threshold:,.0f}'
            text = f'{FEATURES.get(node.name, node.name)} < {thr}'
        else:
            lv = levers(node.value)
            fc = ec = CMAP(MIU_NORM(lv['miu']) * 0.85)            # keep the lightest end readable
            tc = 'white' if MIU_NORM(lv['miu']) < 0.55 else '#1a1a1a'
            text = f"miu {lv['miu']:.0f}\nsr {lv['sr']:.2f}\nirstp {lv['irstp']:.3f}"
        if dead:                                                  # never reached: grey outline only
            fc, ec, tc = 'white', '#bbbbbb', '#aaaaaa'
        ax.text(x, y, text, ha='center', va='center', fontsize=7, color=tc, zorder=3, linespacing=1.0,
                bbox=dict(boxstyle='round,pad=0.35', fc=fc, ec=ec, lw=0.8, ls='--' if dead else '-'))

    welfare, damages, temp = objectives
    ax.text(0.5, 1 - 3 * LEVEL - 0.14, f'welfare {welfare:.3f} · damages {damages:.3f} · temperature {temp:.2f}',
            ha='center', va='top', fontsize=7.5, color='#444444')
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(1 - 3 * LEVEL - 0.25, 1.08)
    ax.axis('off')


def main():
    F, trees = load_pooled(PATTERN)
    lo, hi = F.min(axis=0), F.max(axis=0)
    norm = (F - lo) / (hi - lo)
    print(f'reference set: {len(F)} solutions')

    fig, axes = plt.subplots(1, len(HIGHLIGHTS), figsize=(16, 3.9))
    for ax, (label, j, colour, _, _), letter in zip(axes.flat, HIGHLIGHTS, 'ABCD'):
        i = select(norm, j)
        print(f'  {label:18s} {np.round(F[i], 3)}  {trees[i]}')
        draw_tree(ax, trees[i], F[i])
        ax.set_title(f'{letter}) {label}', loc='left', fontsize=11, fontweight='bold', color=colour, pad=10)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=Normalize(MIU_BOUNDS[0], MIU_BOUNDS[0] + (MIU_BOUNDS[1] - MIU_BOUNDS[0]) / 0.85))
    cax = fig.add_axes((0.3, 0.07, 0.4, 0.032))
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cax.set_xlim(*MIU_BOUNDS)
    cbar.set_label('Leaf colour: miu, year in which emission control reaches 100%', fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    fig.text(0.99, 0.09, 'dotted / grey: branch never reached (year < 2005)', ha='right', fontsize=8, color='#888888')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_policy_trees_rice_continuous.{ext}'), dpi=300, bbox_inches='tight')
    print('saved figs/fig_policy_trees_rice_continuous.png/.pdf')


if __name__ == '__main__':
    main()
