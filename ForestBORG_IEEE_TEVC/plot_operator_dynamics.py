
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Operator classes and colours
# --------------------------------------------------------------------------- #
# Stacking order (bottom -> top). Edit if your operator names differ.
OPERATORS = [
    "mutation_point_1", "mutation_point_2", "mutation_point_3",
    "mutation_subtree_1", "mutation_subtree_2", "mutation_subtree_3",
    "mutation_random",
]
LABELS = {
    "mutation_point_1": "point 1",   "mutation_point_2": "point 2",
    "mutation_point_3": "point 3",   "mutation_subtree_1": "subtree 1",
    "mutation_subtree_2": "subtree 2", "mutation_subtree_3": "subtree 3",
    "mutation_random": "random (control)",
}
# One hue per class, lightness steps within a class. Validated for
# colour-vision deficiency on adjacent pairs (OKLab dE >= 16 under protan/deutan).
COLORS = {
    "mutation_point_1":   "#85b4f0",
    "mutation_point_2":   "#5682bb",
    "mutation_point_3":   "#285388",
    "mutation_subtree_1": "#f0986f",
    "mutation_subtree_2": "#ba673f",
    "mutation_subtree_3": "#863709",
    "mutation_random":    "#7b69c6",
}
CLASS_OF = lambda op: ("point" if "point" in op else
                       "subtree" if "subtree" in op else "random")
CLASSES = ["point", "subtree", "random"]
CLASS_COLORS = {"point": "#5682bb", "subtree": "#ba673f", "random": "#7b69c6"}
CLASS_LABELS = {"point": "point mutations", "subtree": "subtree mutations",
                "random": "random mutation (control)"}

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_long(path):
    df = pd.read_csv(path)
    need = {"seed", "nfe", "operator", "count"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"{path}: missing columns {sorted(missing)}")
    return df


def load_wide(pattern):
    frames = []
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"(\d+)", os.path.basename(f))
        seed = int(m.group(1)) if m else len(frames) + 1
        w = pd.read_csv(f)
        nfe_col = next((c for c in w.columns if c.lower() in ("nfe", "evaluations", "iteration")), None)
        if nfe_col is None:
            sys.exit(f"{f}: no column named nfe / evaluations / iteration")
        ops = [c for c in w.columns if c != nfe_col]
        long = w.melt(id_vars=nfe_col, value_vars=ops, var_name="operator", value_name="count")
        long = long.rename(columns={nfe_col: "nfe"})
        long["seed"] = seed
        frames.append(long)
    if not frames:
        sys.exit(f"no files match {pattern}")
    return pd.concat(frames, ignore_index=True)


def load_pkl(pattern, every=25):
    """Read ForestBORG *_snapshots.pkl files directly.

    snapshots['mutation_operators'][op] holds one archive count per main-loop
    iteration. Restart re-seeding also spends NFE but records nothing, so the
    iteration index is mapped linearly onto [0, final NFE]. `every` thins the
    series (one sample per `every` iterations) to keep the figure light.
    """
    import pickle
    frames = []
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"seed(\d+)", os.path.basename(f))
        seed = int(m.group(1)) if m else len(frames) + 1
        with open(f, "rb") as fh:
            snap = pickle.load(fh)
        ops = snap["mutation_operators"]
        n_iter = len(next(iter(ops.values())))
        idx = np.arange(every - 1, n_iter, every)
        nfe = np.round((idx + 1) * snap["nfe"][-1] / n_iter).astype(int)
        for op, counts in ops.items():
            counts = np.asarray(counts)[idx]
            frames.append(pd.DataFrame({"seed": seed, "nfe": nfe, "operator": op, "count": counts}))
    if not frames:
        sys.exit(f"no files match {pattern}")
    return pd.concat(frames, ignore_index=True)


def make_demo(n_seeds=5, n_nfe=27500, step=50, rng=None):
    """Synthetic data that mimics the qualitative behaviour of the real run."""
    rng = rng or np.random.default_rng(1)
    rows = []
    nfe = np.arange(step, n_nfe + step, step)
    for s in range(1, n_seeds + 1):
        total = 250 * (1 - np.exp(-nfe / 9000)) * (1 + 0.05 * np.sin(nfe / 2500))
        w_point = rng.dirichlet([1, 1, 1]) ** 2            # which point op "wins"
        w_point /= w_point.sum()
        for i, t in enumerate(nfe):
            f = 1 - np.exp(-t / 4000)                        # early -> late
            share = {
                "mutation_point_1":   0.12 * (1 - f) + w_point[0] * 0.95 * f,
                "mutation_point_2":   0.12 * (1 - f) + w_point[1] * 0.95 * f,
                "mutation_point_3":   0.12 * (1 - f) + w_point[2] * 0.95 * f,
                "mutation_subtree_1": 0.18 * (1 - f) + 0.015 * f,
                "mutation_subtree_2": 0.16 * (1 - f) + 0.015 * f,
                "mutation_subtree_3": 0.15 * (1 - f) + 0.010 * f,
                "mutation_random":    0.15 * (1 - f) + 0.010 * f,
            }
            z = sum(share.values())
            for op, v in share.items():
                c = max(0, total[i] * v / z + rng.normal(0, 1.5))
                rows.append((s, int(t), op, c))
    return pd.DataFrame(rows, columns=["seed", "nfe", "operator", "count"])

# --------------------------------------------------------------------------- #
# Transformations
# --------------------------------------------------------------------------- #
def shares(df, smooth=1, normalise=True):
    """Return dict seed -> DataFrame(index=nfe, columns=OPERATORS) of shares
    (or of raw archive counts when normalise=False)."""
    out = {}
    for seed, g in df.groupby("seed"):
        w = g.pivot_table(index="nfe", columns="operator", values="count", aggfunc="sum")
        w = w.reindex(columns=OPERATORS).fillna(0.0).sort_index()
        tot = w.sum(axis=1).replace(0, np.nan)
        sh = w.div(tot, axis=0).fillna(0.0) if normalise else w
        if smooth > 1:
            sh = sh.rolling(smooth, min_periods=1, center=True).mean()
        out[seed] = sh
    return out


def class_shares(sh):
    cs = pd.DataFrame(index=sh.index)
    for c in CLASSES:
        cs[c] = sh[[op for op in OPERATORS if CLASS_OF(op) == c]].sum(axis=1)
    return cs


def summarise(share_by_seed, threshold=0.9):
    rows = []
    for seed, sh in share_by_seed.items():
        cs = class_shares(sh)
        final = sh.iloc[-20:].mean()                     # average of last 20 samples
        final_cls = cs.iloc[-20:].mean()
        above = cs["point"] >= threshold
        # first NFE after which the point class never drops below threshold again
        sustained = None
        for k in range(len(above)):
            if above.iloc[k:].all():
                sustained = int(cs.index[k])
                break
        rows.append({
            "seed": seed,
            "dominant_operator": LABELS[final.idxmax()],
            "dominant_share": round(float(final.max()), 3),
            "point_share_end": round(float(final_cls["point"]), 3),
            "subtree_share_end": round(float(final_cls["subtree"]), 3),
            "random_share_end": round(float(final_cls["random"]), 3),
            f"nfe_point_share_ge_{int(threshold*100)}pct": sustained,
        })
    return pd.DataFrame(rows).set_index("seed")

# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.35,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def kfmt(x, _):
    return f"{x/1000:g}k" if x else "0"


POT_LS = (0, (3, 1.5))


def plot(share_by_seed, out, width=7.16, vlines=(), title="", pot_line=True, class_panel=False,
         count_by_seed=None):
    """count_by_seed: if given, row 1 shows raw operator occurrence (archive counts)."""
    style()
    seeds = sorted(share_by_seed)
    n = len(seeds)
    height = width * 0.52
    fig = plt.figure(figsize=(width, height))
    gs_top = fig.add_gridspec(1, n, wspace=0.12, left=0.07, right=0.99, top=0.86, bottom=0.60)
    gs_bot = fig.add_gridspec(1, 3 if class_panel else 2,
                              width_ratios=[1.5, 1, 1] if class_panel else [1.75, 1],
                              wspace=0.36 if class_panel else 0.28,
                              left=0.07, right=0.99, top=0.45, bottom=0.11)

    # ---- row 1: per-seed stacked shares (or raw occurrence counts) -------- #
    top = count_by_seed or share_by_seed
    if count_by_seed:
        ymax = max(c.sum(axis=1).max() for c in count_by_seed.values())
        yticks = matplotlib.ticker.MaxNLocator(nbins=4, integer=True).tick_values(0, ymax)
        yticks = yticks[yticks <= ymax * 1.05]
    else:
        yticks = [0, 0.5, 1.0]
    for j, seed in enumerate(seeds):
        ax = fig.add_subplot(gs_top[0, j])
        sh = top[seed]
        ax.stackplot(sh.index, [sh[op].values for op in OPERATORS],
                     colors=[COLORS[op] for op in OPERATORS],
                     edgecolor="white", linewidth=0.12)
        if pot_line and not count_by_seed:
            # Original POT has no operator selection: every child gets random mutation.
            ax.axhline(1.0, color=COLORS["mutation_random"], lw=2.2, ls=POT_LS, clip_on=False, zorder=4)
        ax.set_xlim(sh.index.min(), sh.index.max())
        ax.set_ylim(0, ymax * 1.05 if count_by_seed else 1)
        ax.set_title(f"seed {seed}", pad=5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(kfmt))
        ax.set_xticks(np.arange(0, sh.index.max() + 1, 10000))
        for v in vlines:
            ax.axvline(v, color="black", lw=0.4, ls=":", alpha=0.6)
        if j == 0:
            ax.set_ylabel("operator occurrence" if count_by_seed else "share of archive")
            ax.set_yticks(yticks)
        else:
            ax.set_yticks(yticks); ax.set_yticklabels([])
        ax.grid(False)

    # ---- row 2 left: class-level median + band across seeds --------------- #
    axc = fig.add_subplot(gs_bot[0, 0])
    # seeds are sampled at different NFE, so put them all on one shared grid
    lo_nfe = max(share_by_seed[s].index.min() for s in seeds)
    hi_nfe = min(share_by_seed[s].index.max() for s in seeds)
    common = pd.Index(np.linspace(lo_nfe, hi_nfe, 600))
    stacks = {c: [] for c in CLASSES}
    for seed in seeds:
        cs = class_shares(share_by_seed[seed])
        for c in CLASSES:
            stacks[c].append(np.interp(common, cs.index, cs[c].values))
    for c in CLASSES:
        arr = np.vstack(stacks[c])
        med, lo, hi = np.median(arr, 0), arr.min(0), arr.max(0)
        axc.fill_between(common, lo, hi, color=CLASS_COLORS[c], alpha=0.22, lw=0)
        axc.plot(common, med, color=CLASS_COLORS[c], lw=1.4, label=CLASS_LABELS[c])
    if pot_line:
        # Original POT has no operator selection: every child gets random mutation.
        axc.plot(common, np.ones(len(common)), color=CLASS_COLORS["random"], lw=2.6, ls=POT_LS,
                 label="original POT (static)", zorder=4)
    axc.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=2.2, fontsize=6, frameon=True, framealpha=0.9, facecolor="white", edgecolor="none")
    axc.set_xlim(common.min(), common.max())
    axc.set_ylim(0, 1.04)
    axc.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axc.set_xticks(np.arange(0, common.max() + 1, 5000))
    axc.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(kfmt))
    axc.set_xlabel("number of function evaluations (NFE)")
    axc.set_ylabel("share of archive")
    axc.set_title("operator class (median, min–max over seeds)", loc="left", pad=3)
    for v in vlines:
        axc.axvline(v, color="black", lw=0.4, ls=":", alpha=0.6)

    # ---- row 2 right: end-of-run composition per seed --------------------- #
    axe = fig.add_subplot(gs_bot[0, 1])
    y = np.arange(n)
    left = np.zeros(n)
    light_steps = {"mutation_point_1", "mutation_subtree_1"}   # dark text on light fills
    for op in OPERATORS:
        vals = np.array([share_by_seed[s][op].iloc[-20:].mean() for s in seeds])
        axe.barh(y, vals, left=left, color=COLORS[op], edgecolor="white",
                 linewidth=0.4, height=0.7)
        for i, v in enumerate(vals):           # label only segments >= 15 %
            if v >= 0.15:
                axe.text(left[i] + v / 2, y[i], f"{v:.0%}", ha="center", va="center",
                         fontsize=6.5, color="#1a1a1a" if op in light_steps else "white")
        left += vals
    axe.set_yticks(y); axe.set_yticklabels([f"seed {s}" for s in seeds])
    axe.invert_yaxis()
    axe.set_xlim(0, 1); axe.set_xticks([0, 0.5, 1]); axe.set_xticklabels(["0", "0.5", "1"])
    axe.set_xlabel("share at end of run")
    axe.set_title("end of run, per operator", loc="left", pad=3)
    axe.grid(False)

    # ---- row 2 right: end-of-run composition per operator CLASS ----------- #
    # (for discrete actions point 1/2/3 and subtree 1/2/3 are the same operator)
    if class_panel:
        axk = fig.add_subplot(gs_bot[0, 2])
        rows = {s: class_shares(share_by_seed[s]).iloc[-20:].mean() for s in seeds}
        if pot_line:
            rows["POT"] = pd.Series({"point": 0.0, "subtree": 0.0, "random": 1.0})
        yk = np.arange(len(rows))
        left = np.zeros(len(rows))
        for c in CLASSES:
            vals = np.array([r[c] for r in rows.values()])
            axk.barh(yk, vals, left=left, color=CLASS_COLORS[c], edgecolor="white", linewidth=0.4, height=0.7)
            for i, v in enumerate(vals):
                if v >= 0.15:
                    pot_row = pot_line and i == len(rows) - 1
                    axk.text(left[i] + v / 2, yk[i], f"{v:.0%}" + (" (static)" if pot_row else ""), ha="center",
                             va="center", fontsize=6.5, color="#1a1a1a" if pot_row else "white",
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none") if pot_row else None)
            left += vals
        if pot_line:
            axk.patches[-1].set_hatch("////")       # the POT bar: static, not measured
            axk.patches[-1].set_edgecolor("white")
        axk.set_yticks(yk)
        axk.set_yticklabels([f"seed {s}" for s in seeds] + (["POT"] if pot_line else []))
        axk.tick_params(axis="y", labelleft=True)
        axk.set_ylim(len(rows) - 0.5, -0.5)
        axk.set_xlim(0, 1); axk.set_xticks([0, 0.5, 1]); axk.set_xticklabels(["0", "0.5", "1"])
        axk.set_xlabel("share at end of run")
        axk.set_title("end of run, per class", loc="left", pad=3)
        axk.grid(False)

    # ---- shared legend, grouped by class ---------------------------------- #
    handles = [Patch(facecolor=COLORS[op], label=LABELS[op]) for op in OPERATORS]
    if pot_line:
        handles.append(Line2D([], [], color=COLORS["mutation_random"], lw=2.2, ls=POT_LS,
                              label="original POT: random (static)"))
    fig.legend(handles=handles, loc="upper right", ncol=4, bbox_to_anchor=(0.995, 0.995),
               handlelength=1.2, columnspacing=1.0, handletextpad=0.5)
    if title:
        fig.text(0.07, 0.955, title, fontsize=9, fontweight="bold", va="center")

    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=600 if ext == "png" else None)
    print(f"wrote {out}.pdf and {out}.png")

# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--long", help="long CSV: seed,nfe,operator,count")
    src.add_argument("--wide", help="glob of per-seed wide CSVs (one column per operator)")
    src.add_argument("--pkl", help="glob of ForestBORG *_snapshots.pkl files (one per seed)")
    src.add_argument("--demo", action="store_true", help="synthetic data, to preview the layout")
    p.add_argument("--out", default="fig_operator_dynamics", help="output stem (no extension)")
    p.add_argument("--every", type=int, default=25, help="--pkl only: keep one sample per N iterations")
    p.add_argument("--smooth", type=int, default=1, help="rolling-mean window in samples")
    p.add_argument("--vlines", type=float, nargs="*", default=[], help="NFE positions for dotted vertical lines")
    p.add_argument("--width", type=float, default=7.16, help="figure width in inches")
    p.add_argument("--title", default="", help="label in the top-left corner, e.g. Folsom")
    p.add_argument("--no-pot", action="store_true", help="omit the static original-POT reference line")
    p.add_argument("--counts", action="store_true",
                   help="top row: raw operator occurrence (archive counts) instead of shares")
    p.add_argument("--class-panel", action="store_true", help="add an end-of-run panel per operator class")
    a = p.parse_args()

    # No data source given (e.g. VS Code "Run"): plot the Folsom ForestBORG runs.
    if not (a.demo or a.long or a.wide or a.pkl):
        here = os.path.dirname(os.path.abspath(__file__))
        a.pkl = os.path.join(here, "output_data", "Folsom_ForestBORG_*nfe30000*_snapshots.pkl")
        if a.out == "fig_operator_dynamics":
            a.out = os.path.join(here, "figs", "fig_ops_folsom")
        a.title = a.title or "Folsom"

    if a.demo:
        df = make_demo()
    elif a.long:
        df = load_long(a.long)
    elif a.pkl:
        df = load_pkl(a.pkl, every=a.every)
    else:
        df = load_wide(a.wide)

    unknown = sorted(set(df["operator"]) - set(OPERATORS))
    if unknown:
        print(f"warning: operators not in OPERATORS list are ignored: {unknown}", file=sys.stderr)

    sh = shares(df, smooth=a.smooth)
    summ = summarise(sh)
    summ.to_csv(f"{a.out}_summary.csv")
    print(summ.to_string())
    plot(sh, a.out, width=a.width, vlines=a.vlines, title=a.title, pot_line=not a.no_pot, class_panel=a.class_panel,
         count_by_seed=shares(df, smooth=a.smooth, normalise=False) if a.counts else None)


if __name__ == "__main__":
    main()
