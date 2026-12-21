
import glob
import os
import pickle

import moocore
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'output_data')
OUT = os.path.join(HERE, 'figs')

DEPTHS = [2, 3, 4, 5, 6]
GAMMAS = [3, 4, 5]
RESTARTS = [500, 2000, 5000]
NFE_GRID = np.arange(500, 20001, 250)

PROBLEMS = {
    'folsom': 'Folsom_ForestBORG_discrete_seed42_nfe20000_depth{depth}_*_gamma{gamma}_tau0.02_restart{restart}_v1_snapshots.pkl',
    'rice_continuous': 'RICE_ForestBORG_continuous_seed42_nfe20000_depth{depth}_*_gamma{gamma}_tau0.02_restart{restart}_v1_snapshots.pkl',
}


def load_run(pattern):
    head, tail = pattern.split('*')
    paths = glob.glob(os.path.join(DATA, glob.escape(head) + '*' + glob.escape(tail)))
    if len(paths) != 1:
        raise FileNotFoundError(f'{pattern}: found {len(paths)} files')
    with open(paths[0], 'rb') as f:
        snapshots = pickle.load(f)
    return np.asarray(snapshots['nfe']), [np.asarray(gen, dtype=float) for gen in snapshots['Archive_solutions']]


def hypervolume(front, lo, hi):
    norm = (front - lo) / (hi - lo)
    norm = norm[np.all(norm < 1, axis=1)]
    return moocore.hypervolume(norm, ref=np.ones(front.shape[1])) if len(norm) else 0.0


def controllability(pattern):
    runs = {(r, g, d): load_run(pattern.format(depth=d, gamma=g, restart=r))
            for r in RESTARTS for g in GAMMAS for d in DEPTHS}
    finals = np.vstack([fronts[-1] for _, fronts in runs.values()])
    lo, hi = finals.min(axis=0), finals.max(axis=0)
    target = hypervolume(moocore.filter_dominated(finals), lo, hi)

    maps = {}
    for (r, g, d), (nfe, fronts) in runs.items():
        hv = np.array([hypervolume(f, lo, hi) for f in fronts])
        # value at each grid NFE = last snapshot taken at or before it
        idx = np.clip(np.searchsorted(nfe, NFE_GRID, side='right') - 1, 0, None)
        maps.setdefault((r, g), np.zeros((len(NFE_GRID), len(DEPTHS))))[:, DEPTHS.index(d)] = 100 * hv[idx] / target
    return maps, target

