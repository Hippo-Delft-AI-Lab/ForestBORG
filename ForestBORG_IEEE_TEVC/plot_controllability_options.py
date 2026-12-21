
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D

from plot_controllability_map import DEPTHS, GAMMAS, NFE_GRID, OUT, PROBLEMS, RESTARTS, controllability

LO, HI = 75, 100                      # colour range for the zoomed maps
DEPTH_COLORS = plt.get_cmap('Blues')(np.linspace(0.35, 1.0, len(DEPTHS)))


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_controllability_folsom_{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved figs/fig_controllability_folsom_{name}.png/.pdf')


def grid_axes():
    fig, axes = plt.subplots(len(RESTARTS), len(GAMMAS), figsize=(7.16, 7.0), sharex=True, sharey=True)
    for j, g in enumerate(GAMMAS):
        axes[0, j].set_title(rf'$\gamma$ = {g}', fontsize=10)
    for i, r in enumerate(RESTARTS):
        axes[i, -1].text(1.04, 0.5, f'restart {r}', transform=axes[i, -1].transAxes, rotation=270,
                         va='center', fontsize=10)
    return fig, axes


def option_a(maps):
    levels = np.arange(LO, HI + 0.1, 2.5)
    cmap = plt.get_cmap('Blues', len(levels) - 1)
    fig, axes = grid_axes()
    for i, r in enumerate(RESTARTS):
        for j, g in enumerate(GAMMAS):
            cs = axes[i, j].contourf(DEPTHS, NFE_GRID / 1000, np.clip(maps[(r, g)], LO, HI), levels=levels,
                                     cmap=cmap, norm=BoundaryNorm(levels, cmap.N))
            axes[i, j].contour(DEPTHS, NFE_GRID / 1000, maps[(r, g)], levels=[90], colors='white', linewidths=1)
            axes[i, j].set_xticks(DEPTHS)
            axes[i, j].tick_params(labelsize=8)
    fig.supxlabel('Maximum tree depth', fontsize=10)
    fig.supylabel(r'Number of function evaluations ($10^3$)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    cbar = fig.colorbar(cs, cax=fig.add_axes((0.9, 0.15, 0.02, 0.7)), ticks=range(LO, HI + 1, 5))
    cbar.set_label(f'Percent of target hypervolume (%), {LO}% or less in lightest shade; white line = 90%', fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    save(fig, 'A_contour')


def option_a_discrete(maps):
    """Option A with one column per tested depth (no interpolation between depths)."""
    from matplotlib.collections import LineCollection
    levels = np.arange(LO, HI + 0.1, 2.5)
    cmap = plt.get_cmap('Blues', len(levels) - 1)
    x_edges = np.arange(len(DEPTHS) + 1) + DEPTHS[0] - 0.5
    y_edges = np.r_[NFE_GRID - 125, NFE_GRID[-1] + 125] / 1000
    fig, axes = grid_axes()
    for i, r in enumerate(RESTARTS):
        for j, g in enumerate(GAMMAS):
            ax = axes[i, j]
            m = maps[(r, g)]
            mesh = ax.pcolormesh(x_edges, y_edges, np.clip(m, LO, HI), cmap=cmap,
                                 norm=BoundaryNorm(levels, cmap.N), shading='flat')
            # 90 % line, drawn along cell edges
            above = m >= 90
            segs = []
            for c in range(above.shape[1]):
                for k in np.flatnonzero(above[1:, c] != above[:-1, c]) + 1:
                    segs.append([(x_edges[c], y_edges[k]), (x_edges[c + 1], y_edges[k])])
                if c:
                    for k in np.flatnonzero(above[:, c] != above[:, c - 1]):
                        segs.append([(x_edges[c], y_edges[k]), (x_edges[c], y_edges[k + 1])])
            ax.add_collection(LineCollection(segs, colors='white', linewidths=1.2))
            for x in x_edges[1:-1]:      # thin gaps make the depth columns explicit
                ax.axvline(x, color='white', lw=0.5)
            ax.set_xticks(DEPTHS)
            ax.tick_params(labelsize=8)
    fig.supxlabel('Maximum tree depth', fontsize=10)
    fig.supylabel(r'Number of function evaluations ($10^3$)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    cbar = fig.colorbar(mesh, cax=fig.add_axes((0.9, 0.15, 0.02, 0.7)), ticks=range(LO, HI + 1, 5))
    cbar.set_label(f'Percent of target hypervolume (%), {LO}% or less in lightest shade; white line = 90%', fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    save(fig, 'A_discrete')


def option_b(maps):
    fig, axes = plt.subplots(1, len(RESTARTS), figsize=(7.16, 2.9), sharey=True)
    for k, r in enumerate(RESTARTS):
        data = np.array([[maps[(r, g)][-1, DEPTHS.index(d)] for g in GAMMAS] for d in DEPTHS]) / 100
        im = axes[k].imshow(data, cmap='Blues', vmin=LO / 100, vmax=HI / 100, aspect='auto', origin='lower')
        for (y, x), v in np.ndenumerate(data):
            axes[k].text(x, y, f'{v:.3f}', ha='center', va='center', fontsize=7.5,
                         color='white' if v > (LO + 0.6 * (HI - LO)) / 100 else '#1a1a1a')
        axes[k].set_xticks(range(len(GAMMAS)), GAMMAS)
        axes[k].set_yticks(range(len(DEPTHS)), DEPTHS)
        axes[k].set_title(f'restart {r}', fontsize=10)
        axes[k].set_xlabel(r'$\gamma$', fontsize=10)
        axes[k].tick_params(labelsize=8, length=0)
    axes[0].set_ylabel('Maximum tree depth', fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    cbar = fig.colorbar(im, cax=fig.add_axes((0.92, 0.2, 0.015, 0.65)))
    cbar.set_label('HV / target HV\n(20,000 NFE)', fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    save(fig, 'B_final')


def option_d(maps):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    markers = {500: 'o', 2000: 's', 5000: '^'}
    gamma_offset = {3: -0.15, 4: 0, 5: 0.15}
    for (r, g), m in maps.items():
        ax.scatter(np.array(DEPTHS) + gamma_offset[g], m[-1], marker=markers[r], s=18,
                   facecolor='none', edgecolor='#5682bb', linewidth=0.9)
    med = np.median([m[-1] for m in maps.values()], axis=0)
    ax.plot(DEPTHS, med, color='#1a1a1a', lw=1.6, marker='_', ms=14, label='median')
    handles = [Line2D([], [], marker=mk, ls='', mfc='none', mec='#5682bb', label=f'restart {r}')
               for r, mk in markers.items()] + [Line2D([], [], color='#1a1a1a', lw=1.6, label='median of 9 settings')]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc='lower right')
    ax.set_xticks(DEPTHS)
    ax.set_ylim(75, 100)
    ax.set_xlabel(r'Maximum tree depth ($\gamma$ = 3, 4, 5 left to right)', fontsize=8)
    ax.set_ylabel('% of target HV at 20,000 NFE', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis='y', lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, 'D_summary')


if __name__ == '__main__':
    maps, _ = controllability(PROBLEMS['folsom'])
    for option in (option_a, option_a_discrete, option_b, option_d):
        option(maps)
