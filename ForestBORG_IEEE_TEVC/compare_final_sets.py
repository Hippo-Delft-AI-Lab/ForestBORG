
import glob
import os
import pickle

import moocore
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'output_data')
OUT = os.path.join(HERE, 'figs')
SEEDS = [17, 42, 104, 303, 902]
TABLE_METRICS = ['IGD+', 'eps+', 'RefCont', 'C(self,other)', '|A|']

PROBLEMS = {
    'Folsom': {
        'POT': 'Folsom_Herman_seed{seed}_nfe30000_*_snapshots.pkl',
        'ForestBORG': 'Folsom_ForestBORG_discrete_seed{seed}_nfe30000_*_snapshots.pkl',
    },
}


def load_final_front(pattern):
    paths = glob.glob(os.path.join(DATA, glob.escape(pattern.split('*')[0]) + '*' + pattern.split('*')[1]))
    if len(paths) != 1:
        raise FileNotFoundError(f'{pattern}: found {len(paths)} files')
    with open(paths[0], 'rb') as f:
        snapshots = pickle.load(f)
    key = 'Archive_solutions' if 'Archive_solutions' in snapshots else 'best_f'
    front = np.asarray(snapshots[key][-1], dtype=float)
    return moocore.filter_dominated(front)


def generational_distance(a, ref):
    """GD: mean Euclidean distance from each point in A to its nearest reference point."""
    return float(np.mean([np.sqrt(((ref - p) ** 2).sum(axis=1)).min() for p in a]))


def coverage(a, b):
    """C(A,B): fraction of points in B weakly dominated by at least one point in A."""
    dominated = [(np.all(a <= p, axis=1)).any() for p in b]
    return float(np.mean(dominated))


def compare(problem, patterns):
    fronts = {(alg, seed): load_final_front(pat.format(seed=seed))
              for alg, pat in patterns.items() for seed in SEEDS}

    pooled = np.vstack(list(fronts.values()))
    lo, hi = pooled.min(axis=0), pooled.max(axis=0)
    norm = {k: (v - lo) / (hi - lo) for k, v in fronts.items()}

    # Reference set: non-dominated union of all final archives, with run labels.
    # keep_weakly=True keeps every copy of a point found by several runs, so each
    # of those runs is credited with it in RefCont.
    labels = np.concatenate([[i] * len(v) for i, v in enumerate(norm.values())])
    stacked = np.vstack(list(norm.values()))
    nd = moocore.is_nondominated(stacked, keep_weakly=True)
    ref_set = np.unique(stacked[nd], axis=0)
    run_keys = list(norm.keys())
    ref_ids = labels[nd]

    ref_point = np.ones(pooled.shape[1])
    rows = []
    for seed in SEEDS:
        for alg, other in (('POT', 'ForestBORG'), ('ForestBORG', 'POT')):
            a, b = norm[(alg, seed)], norm[(other, seed)]
            n_ref = int(np.sum(ref_ids == run_keys.index((alg, seed))))
            rows.append({
                'Seed': seed,
                'Algorithm': alg,
                'HV': moocore.hypervolume(a, ref=ref_point),
                'GD': generational_distance(a, ref_set),
                'IGD+': moocore.igd_plus(a, ref=ref_set),
                'eps+': moocore.epsilon_additive(a, ref=ref_set),
                'RefCont': n_ref / len(ref_set),
                'C(self,other)': coverage(a, b),
                '|A|': len(a),
            })
    df = pd.DataFrame(rows)
    return df, len(ref_set)


def to_wide(df):
    metrics = TABLE_METRICS
    wide = df.pivot(index='Seed', columns='Algorithm', values=metrics)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([metrics, ['POT', 'ForestBORG']]))
    mean = wide.mean().to_frame('Mean').T
    std = wide.std().to_frame('Std').T
    return pd.concat([wide, mean, std])


def latex(wide, problem, n_ref):
    better = {'IGD+': min, 'eps+': min, 'RefCont': max, 'C(self,other)': max}
    head = (r'\begin{table*}[t]' '\n' r'\centering' '\n'
            rf'\caption{{Final approximation sets on {problem}: original POT vs.\ ForestBORG per seed. '
            r'IGD$^+$ and $\varepsilon^+$ in normalised objective space; '
            rf'reference set = non-dominated union of all 10 final archives ({n_ref} points). '
            r'Best per seed in bold.}' '\n'
            rf'\label{{tab:final_sets_{problem.lower()}}}' '\n'
            r'\setlength{\tabcolsep}{3pt}' '\n'
            r'\begin{tabular}{l' + 'cc' * 5 + '}\n' r'\toprule' '\n'
            r' & \multicolumn{2}{c}{IGD$^+$ $\downarrow$}'
            r' & \multicolumn{2}{c}{$\varepsilon^+$ $\downarrow$} & \multicolumn{2}{c}{Ref.\ contr.\ $\uparrow$}'
            r' & \multicolumn{2}{c}{$C(\cdot,\text{other})$ $\uparrow$} & \multicolumn{2}{c}{$|A|$} \\' '\n'
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}' '\n'
            r'Seed' + r' & POT & FB' * 5 + r' \\' '\n' r'\midrule' '\n')
    body = ''
    for idx, row in wide.iterrows():
        if idx == 'Mean':
            body += r'\midrule' '\n'
        cells = []
        for metric in TABLE_METRICS:
            pot, fb = row[(metric, 'POT')], row[(metric, 'ForestBORG')]
            for v in (pot, fb):
                s = f'{v:.0f}' if metric == '|A|' else (f'{100 * v:.1f}\\%' if metric in ('RefCont', 'C(self,other)') else f'{v:.3f}')
                if metric in better and idx != 'Std' and v == better[metric](pot, fb) and pot != fb:
                    s = rf'\textbf{{{s}}}'
                cells.append(s)
        label = 'Mean' if idx == 'Mean' else ('Std' if idx == 'Std' else str(idx))
        body += label + ' & ' + ' & '.join(cells) + r' \\' '\n'
    seeds = [i for i in wide.index if i not in ('Mean', 'Std')]
    wins = []
    for metric in TABLE_METRICS:
        if metric not in better:
            wins += ['--', '--']
            continue
        pot, fb = wide.loc[seeds, (metric, 'POT')], wide.loc[seeds, (metric, 'ForestBORG')]
        fb_wins = int(sum(better[metric](p, f) == f and p != f for p, f in zip(pot, fb)))
        pot_wins = int(sum(better[metric](p, f) == p and p != f for p, f in zip(pot, fb)))
        wins += [f'{pot_wins}/{len(seeds)}', f'{fb_wins}/{len(seeds)}']
    body += r'\midrule' '\n' 'Wins & ' + ' & '.join(wins) + r' \\' '\n'
    tail = r'\bottomrule' '\n' r'\end{tabular}' '\n' r'\end{table*}' '\n'
    return head + body + tail


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 200)
    pd.set_option('display.float_format', lambda v: f'{v:.4f}')
    for problem, patterns in PROBLEMS.items():
        df, n_ref = compare(problem, patterns)
        wide = to_wide(df)
        print(f'\n=== {problem}  (reference set: {n_ref} points) ===')
        print(wide.to_string())
        df.to_csv(os.path.join(OUT, f'final_set_comparison_{problem.lower()}.csv'), index=False)
        with open(os.path.join(OUT, f'final_set_comparison_{problem.lower()}.tex'), 'w') as f:
            f.write(latex(wide, problem, n_ref))
