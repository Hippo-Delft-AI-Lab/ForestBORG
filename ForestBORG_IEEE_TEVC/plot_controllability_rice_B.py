
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

FORESTBORG = '/Users/damlaakoluk/Downloads/ForestBORG-master'
sys.path.append(FORESTBORG)           # pickles reference ForestBORG's `optimizer` package

import plot_controllability_map as pcm
PROJECT_DATA = pcm.DATA               # this repository's output_data
from plot_controllability_map import DEPTHS, GAMMAS, OUT, RESTARTS

DATASETS = {   # key: (data folder, file pattern, [(output name, colour min %, colour max %[, 'raw'])])
    # this repository's output_data (an absolute folder overrides the ForestBORG-master default)
    'rice_project': (PROJECT_DATA,
                     'RICE_ForestBORG_continuous_seed42_nfe20000_depth{depth}_*_gamma{gamma}_tau0.02_restart{restart}_v1_snapshots.pkl',
                     [('rice_continuous_B_final', 98, 100)]),
    'rice': ('output_data_RICE_figure3',
             'RICE_ForestBORG_continuous_seed42_nfe20000_depth{depth}_*_gamma{gamma}_tau0.02_restart{restart}_v1_snapshots.pkl',
             [('rice_B_final', 95, 100), ('rice_B_final_folsomscale', 75, 100)]),
    'folsom': ('output_data_Folsom_figure3',
               'folsom_ForestBORG_discrete_seed42_nfe20000_depth{depth}_*_gamma{gamma}_tau0.02_restart{restart}_v1_snapshots.pkl',
               [('folsom_forestborg_B_final', 70, 90, 'raw')]),
}


def option_b(maps, lo, hi, name, target, scale='ratio'):
    # 'ratio': HV / target HV;  'raw': normalised HV itself (maps hold 100 * HV / target)
    factor, label = (1, 'HV / target HV') if scale == 'ratio' else (target, 'Hypervolume')
    fig, axes = plt.subplots(1, len(RESTARTS), figsize=(7.16, 2.9), sharey=True)
    for k, r in enumerate(RESTARTS):
        data = np.array([[maps[(r, g)][-1, DEPTHS.index(d)] for g in GAMMAS] for d in DEPTHS]) / 100 * factor
        im = axes[k].imshow(data, cmap='Blues', vmin=lo / 100, vmax=hi / 100, aspect='auto', origin='lower')
        for (y, x), v in np.ndenumerate(data):
            axes[k].text(x, y, f'{v:.3f}', ha='center', va='center', fontsize=7.5,
                         color='white' if v > (lo + 0.6 * (hi - lo)) / 100 else '#1a1a1a')
        axes[k].set_xticks(range(len(GAMMAS)), GAMMAS)
        axes[k].set_yticks(range(len(DEPTHS)), DEPTHS)
        axes[k].set_title(f'restart {r}', fontsize=10)
        axes[k].set_xlabel(r'$\gamma$', fontsize=10)
        axes[k].tick_params(labelsize=8, length=0)
    axes[0].set_ylabel('Maximum tree depth', fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    cbar = fig.colorbar(im, cax=fig.add_axes((0.92, 0.2, 0.015, 0.65)))
    cbar.set_label(f'{label}\n(20,000 NFE)', fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_controllability_{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved figs/fig_controllability_{name}.png/.pdf')


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for key, (folder, pattern, outputs) in DATASETS.items():
        if which not in (key, 'all'):
            continue
        pcm.DATA = os.path.join(FORESTBORG, 'output_data', folder)
        maps, target = pcm.controllability(pattern)
        print(f'{key}: target HV {target:.4f}')
        for name, lo, hi, *scale in outputs:
            option_b(maps, lo, hi, name, target, *scale)
