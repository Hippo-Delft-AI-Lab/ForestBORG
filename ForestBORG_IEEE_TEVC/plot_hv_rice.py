
import glob
import os
import pickle
import sys

import matplotlib.pyplot as plt
import moocore
import numpy as np

from compare_final_sets import DATA, OUT, SEEDS


def load_run(pattern):
    paths = glob.glob(os.path.join(DATA, glob.escape(pattern.split('*')[0]) + '*' + pattern.split('*')[1]))
    with open(paths[0], 'rb') as f:
        snapshots = pickle.load(f)
    key = 'Archive_solutions' if 'Archive_solutions' in snapshots else 'best_f'
    return np.asarray(snapshots['nfe']), [np.asarray(gen, dtype=float) for gen in snapshots[key]]


CASES = {   # key: ({algorithm: file pattern}, title, output name, reference point per objective)
    'rice': ({'ForestBORG': 'RICE_ForestBORG_continuous_seed{seed}_nfe30000_*_snapshots.pkl'},
             'ForestBORG on RICE (continuous actions)', 'rice_continuous', 1.0),
    'folsom': ({'ForestBORG': 'Folsom_ForestBORG_discrete_seed{seed}_nfe30000_*_snapshots.pkl',
                'POT': 'Folsom_Herman_seed{seed}_nfe30000_*_snapshots.pkl'},
               'Folsom', 'folsom', 1.1),
}
REF = 1.0           # reference point in normalised space (1 = worst value of the union); set per case
COLORS = {'ForestBORG': '#225ea8', 'POT': '#cb181d'}


def hypervolume(front, lo, hi):
    norm = (front - lo) / (hi - lo)
    norm = norm[np.all(norm < REF, axis=1)]
    return moocore.hypervolume(norm, ref=np.full(front.shape[1], REF)) if len(norm) else 0.0


def cumulative_fronts(fronts):
    """Non-dominated set of everything seen up to each snapshot (never pruned)."""
    seen, out = fronts[0], []
    for f in fronts:
        seen = moocore.filter_dominated(np.vstack([seen, f]))
        out.append(seen)
    return out


def plot(curves, target, title, target_label, name, ylim):
    """curves: {(algorithm, seed): (nfe, hv)}"""
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    labelled = set()
    for (alg, _), (nfe, hv) in curves.items():
        n = sum(a == alg for a, _ in curves)
        ax.plot(nfe / 1000, hv, color=COLORS[alg], lw=1.3, alpha=0.85,
                label=None if alg in labelled else f'{alg} ({n} seeds)')
        labelled.add(alg)
    ax.axhline(target, color='#444444', lw=1, ls='--', label=target_label)
    ax.set_xlabel(r'Number of function evaluations ($10^3$)', fontsize=10)
    ax.set_ylabel('Hypervolume', fontsize=10)
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlim(0, max(nfe[-1] for nfe, _ in curves.values()) / 1000)
    ax.set_ylim(*ylim)
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.tick_params(labelsize=9)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved figs/{name}.png/.pdf')


def main(case):
    global REF
    patterns, title, out, REF = CASES[case]
    print(f'== {title}')
    runs = {(alg, seed): load_run(pat.format(seed=seed)) for alg, pat in patterns.items() for seed in SEEDS}
    # one normalisation for all algorithms: min / max of the union of all final archives,
    # so 1 is the worst value of that union per objective (reference point REF per case)
    finals = np.vstack([fronts[-1] for _, fronts in runs.values()])
    lo, hi = finals.min(axis=0), finals.max(axis=0)

    archive, cumulative, cum_finals = {}, {}, []
    for key, (nfe, fronts) in runs.items():
        cum = cumulative_fronts(fronts)
        cum_finals.append(cum[-1])
        archive[key] = (nfe, np.array([hypervolume(f, lo, hi) for f in fronts]))
        cumulative[key] = (nfe, np.array([hypervolume(f, lo, hi) for f in cum]))
    target_archive = hypervolume(moocore.filter_dominated(finals), lo, hi)
    target_cum = hypervolume(moocore.filter_dominated(np.vstack(cum_finals)), lo, hi)

    print(f'{"algorithm":>10} {"seed":>5} {"archive HV":>11} {"cumul. HV":>10} {"gap":>7} {"dips":>5} {"largest dip":>12}')
    for key in runs:
        hv_a, hv_c = archive[key][1], cumulative[key][1]
        drops = -np.diff(hv_a)[np.diff(hv_a) < -1e-12]
        print(f'{key[0]:>10} {key[1]:5d} {hv_a[-1]:11.4f} {hv_c[-1]:10.4f} {hv_c[-1] - hv_a[-1]:7.4f} '
              f'{len(drops):5d} {drops.max() if len(drops) else 0:12.4f}')
        assert np.all(np.diff(hv_c) >= -1e-12), 'cumulative HV must be monotone'
    print(f'reference sets: archive {target_archive:.4f}, cumulative {target_cum:.4f}')

    lows = [min(hv.min() for _, hv in c.values()) for c in (archive, cumulative)]
    ylim = (min(lows) - 0.03, max(target_archive, target_cum) + 0.03)
    plot(cumulative, target_cum, f'{title}: all solutions found so far',
         'non-dominated union, all runs', f'fig_hv_{out}_forestborg_cumulative', ylim)
    plot(archive, target_archive, rf'{title}: $\epsilon$-archive',
         'reference set', f'fig_hv_{out}_forestborg', ylim)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for case in CASES:
        if which in (case, 'all'):
            main(case)
