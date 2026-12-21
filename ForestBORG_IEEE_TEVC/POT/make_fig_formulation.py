import argparse
import copy
import os
import pickle
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Uncertainty lists as given in the thesis (Fig. 5.5 / Table 5.1 and Fig. 5.6 / Table 5.4).
UNCERTAINTIES = {
    "Folsom": ["daily inflow", "yearly inflow", "LP3 100-yr flood estimate", "water-year centroid"],
    "RICE": ["SSP scenario", "fossil fuel availability", "climate sensitivity distr.",
             "climate impact elasticity", "t2xco2 index", "backstop price", "negative emissions"],
}
# Arguments used when the file is run in Jupyter / the VS Code Interactive Window, where there is
# no command line. Edit these, or call main([...]) yourself.
INTERACTIVE_ARGS = [
    "output_data/RICE_ForestBORG_continuous_seed42_nfe20000_depth4_epsilons[0.05 0.05 0.05]_gamma4_tau0.02_restart2000_v1_snapshots.pkl",
    "--model", "RICE",
    "--select", "compromise",
    "--out", "output_data/Figs/fig_formulation.pdf",
]
LEAF_COLORS = ["#cfe8cf", "#a8d5a2", "#7fc27a", "#dcefd8", "#5aae56", "#b9e0b3", "#8fcf8a", "#e8f5e4",
               "#6fbf6a", "#c5e6c0"]


# ----------------------------------------------------------------------------- data

def load_snapshots(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def final_archive(snap):
    """Trees and objective vectors of the last snapshot; accepts Forest BORG and ptreeopt pickles."""
    if "Archive_trees" in snap:
        return list(snap["Archive_trees"][-1]), np.asarray(snap["Archive_solutions"][-1], dtype=float)
    return list(snap["best_P"][-1]), np.asarray(snap["best_f"][-1], dtype=float)  # original POT


def select_tree(trees, F, how):
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Fn = (F - lo) / span
    if how == "compromise":
        idx = int(np.argmin(np.sqrt(((Fn - Fn.mean(axis=0)) ** 2).sum(axis=1))))
    elif how.startswith("best:"):
        idx = int(np.argmin(F[:, int(how.split(":")[1])]))
    elif how.startswith("index:"):
        idx = int(how.split(":")[1])
    else:
        raise ValueError(how)
    return trees[idx], F[idx], idx


# ----------------------------------------------------------------------------- tree helpers

def fmt_number(v):
    v = float(v)
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def fmt_action(value):
    """'miu_2200.415|sr_0.33|irstp_0.038|' -> 'miu 2200\\nsr 0.33\\nirstp 0.038'; 'Hedge_80' -> 'Hedge 80'."""
    s = str(value)
    parts = [p for p in s.split("|") if p] if "|" in s else [s]
    out = []
    for p in parts:
        name, sep, val = p.rpartition("_")
        if sep:
            try:
                val = fmt_number(val)
            except ValueError:
                pass
            out.append(f"{name} {val}")
        else:
            out.append(p)
    return "\n".join(out)


def fmt_feature(node):
    op = "=" if getattr(node, "is_discrete", False) else "<"
    return f"{node.name} {op} {fmt_number(node.threshold)}"


def leaf_tags(tree):
    """Distinct action values in depth-first order -> a1, a2, ..."""
    tags = {}
    for node in tree.L:
        if not node.is_feature and str(node.value) not in tags:
            tags[str(node.value)] = f"a{len(tags) + 1}"
    return tags


def layout(tree):
    """Leaves at consecutive x in depth-first order; parents centred over their children."""
    pos, next_x = {}, [0.0]

    def rec(node, depth):
        if node.is_feature:
            x = 0.5 * (rec(node.l, depth + 1) + rec(node.r, depth + 1))
        else:
            x, next_x[0] = next_x[0], next_x[0] + 1.0
        pos[id(node)] = (x, -float(depth))
        return x

    rec(tree.root, 0)
    return pos


def latex_list(tree, tags):
    items = []
    for node in tree.L:
        if node.is_feature:
            items.append(rf"(\text{{{node.name}}}, {fmt_number(node.threshold)})")
        else:
            items.append(rf"\mathbf{{a}}_{{{tags[str(node.value)][1:]}}}")
    return "$T = [" + ",\\ ".join(items) + "]$"


# ----------------------------------------------------------------------------- panels

def draw_tree(ax, tree, tags, colors, fontsize=6.5):
    pos = layout(tree)
    for node in tree.L:
        if node.is_feature:
            x, y = pos[id(node)]
            for child, lab in ((node.l, "T"), (node.r, "F")):
                cx, cy = pos[id(child)]
                ax.annotate("", xy=(cx, cy + 0.22), xytext=(x, y - 0.22),
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.2", shrinkA=0, shrinkB=0))
                ax.text(0.5 * (x + cx) + (-0.12 if lab == "T" else 0.12), 0.5 * (y + cy), lab,
                        fontsize=fontsize - 1, ha="right" if lab == "T" else "left", va="center", color="0.3")
    for node in tree.L:
        x, y = pos[id(node)]
        if node.is_feature:
            ax.text(x, y, fmt_feature(node), fontsize=fontsize, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#cfdcf0", ec="0.3", lw=0.6))
        else:
            tag = tags[str(node.value)]
            ax.text(x, y, f"{tag}\n{fmt_action(node.value)}", fontsize=fontsize - 0.5, ha="center", va="center",
                    linespacing=1.1,
                    bbox=dict(boxstyle="round,pad=0.3", fc=colors[tag], ec="0.3", lw=0.6))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.45)
    ax.axis("off")


def draw_partition(ax, tree, meta, tags, colors, axes_names=None, fixed=None, n=300, fontsize=6.5):
    names, bounds = list(meta["features"]), [tuple(b) for b in meta["feature_bounds"]]
    used = Counter(nd.index for nd in tree.L if nd.is_feature)
    if axes_names:
        ax_idx = [names.index(a) for a in axes_names]
    else:
        ax_idx = [i for i, _ in used.most_common(2)]
    if not ax_idx:
        ax.text(0.5, 0.5, "tree has a single leaf;\nno partition", ha="center", va="center", fontsize=fontsize)
        ax.axis("off")
        return
    one_d = len(ax_idx) == 1
    ix = ax_idx[0]
    iy = ax_idx[1] if not one_d else None

    states = [0.5 * (lo + hi) for lo, hi in bounds]          # unused and fixed indicators
    for key, val in (fixed or {}).items():
        states[names.index(key)] = float(val)

    xs = np.linspace(*bounds[ix], n)
    ys = np.linspace(*bounds[iy], n) if not one_d else np.array([0.0])
    T = copy.deepcopy(tree)                                  # evaluate() increments leaf counts
    grid = np.empty((len(ys), len(xs)), dtype=int)
    order = {v: k for k, v in enumerate(tags)}
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            s = list(states)
            s[ix] = xv
            if not one_d:
                s[iy] = yv
            value, _ = T.evaluate(s)
            grid[j, i] = order[str(value)]

    cmap = matplotlib.colors.ListedColormap([colors[tags[v]] for v in tags])
    extent = (bounds[ix][0], bounds[ix][1], (bounds[iy][0] if not one_d else 0), (bounds[iy][1] if not one_d else 1))
    ax.imshow(grid, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(tags) - 0.5,
              interpolation="nearest")
    # threshold lines of the plotted indicators
    for nd in tree.L:
        if nd.is_feature and nd.index == ix:
            ax.axvline(nd.threshold, color="0.25", lw=0.6)
        elif nd.is_feature and iy is not None and nd.index == iy:
            ax.axhline(nd.threshold, color="0.25", lw=0.6)
    # region labels at the centroid of each connected component
    try:
        from scipy import ndimage
        for k, v in enumerate(tags):
            lab, nlab = ndimage.label(grid == k)
            for c in range(1, nlab + 1):
                mask = lab == c
                if mask.sum() < 0.03 * grid.size:
                    continue
                jj, ii = np.nonzero(mask)
                ax.text(xs[int(ii.mean())], ys[int(jj.mean())] if not one_d else 0.5, tags[v],
                        ha="center", va="center", fontsize=fontsize)
    except ImportError:
        for k, v in enumerate(tags):
            jj, ii = np.nonzero(grid == k)
            if len(ii):
                ax.text(xs[int(ii.mean())], ys[int(jj.mean())] if not one_d else 0.5, tags[v],
                        ha="center", va="center", fontsize=fontsize)
    ax.set_xlabel(names[ix], fontsize=fontsize)
    if one_d:
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.set_box_aspect(0.3)                                 # one indicator used: show a strip
    else:
        ax.set_ylabel(names[iy], fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 1, length=2)
    others = [names[i] for i in used if i not in ax_idx]
    if others:
        ax.set_title(", ".join(f"{o} = {fmt_number(states[names.index(o)])}" for o in others),
                     fontsize=fontsize - 1, pad=2)


def draw_xlrm(ax, meta, model, metrics=None, fontsize=6.5):
    import textwrap

    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                    fc=fc, ec="0.3", lw=0.7))
        ax.text(x + w / 2, y + h - 0.08, title, ha="center", va="top", fontsize=fontsize, weight="bold")
        ax.text(x + w / 2, y + h - 0.42, "\n".join(lines), ha="center", va="top", fontsize=fontsize - 1,
                linespacing=1.2)

    if meta.get("action_bounds"):
        levers = [f"{a} [{fmt_number(lo)}, {fmt_number(hi)}]" for a, (lo, hi) in zip(meta["actions"], meta["action_bounds"])]
    else:
        levers = [a.replace("_", " ") for a in meta["actions"]]
    lever_lines = textwrap.wrap("; ".join(levers), 46)[:3]
    feats = [f"{f} [{fmt_number(lo)}, {fmt_number(hi)}]" for f, (lo, hi) in zip(meta["features"], meta["feature_bounds"])]
    mets = list(metrics) if metrics else list(meta["metrics"])

    ax.set_xlim(0, 10)
    ax.set_ylim(-0.25, 3.75)
    ax.axis("off")
    box(0.1, 0.25, 2.4, 2.0, "X  uncertainties", UNCERTAINTIES[model], "#f6dada")
    box(3.3, 0.25, 3.4, 2.0, f"R  {model}: indicator candidates", feats, "#cfdcf0")
    box(7.5, 0.25, 2.4, 2.0, "M  metrics", mets, "#e6e6e6")
    box(3.3, 2.55, 3.4, 1.15, "L  levers", lever_lines, "#cfe8cf")
    ax.add_patch(FancyArrowPatch((2.5, 1.25), (3.3, 1.25), arrowstyle="-|>", mutation_scale=8, lw=1.0, color="0.2"))
    ax.add_patch(FancyArrowPatch((6.7, 1.25), (7.5, 1.25), arrowstyle="-|>", mutation_scale=8, lw=1.0, color="0.2"))
    ax.add_patch(FancyArrowPatch((5.0, 2.55), (5.0, 2.27), arrowstyle="-|>", mutation_scale=8, lw=1.0, color="0.2"))
    ax.text(2.9, 1.38, "scenario", ha="center", va="bottom", fontsize=fontsize - 1)
    ax.text(7.1, 1.38, "F(T)", ha="center", va="bottom", fontsize=fontsize - 1)
    ax.text(5.0, -0.2, "policy tree T maps the indicators to a leaf vector at every step",
            ha="center", va="bottom", fontsize=fontsize - 1)


# ----------------------------------------------------------------------------- main

def _repo_root():
    try:
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    except NameError:                                        # Jupyter: no __file__
        cwd = os.getcwd()
        return os.path.dirname(cwd) if os.path.basename(cwd) == "POT" else cwd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pickle")
    p.add_argument("--model", choices=list(UNCERTAINTIES), required=True)
    p.add_argument("--select", default="compromise")
    p.add_argument("--axes", default=None, help="comma-separated indicator names for panel (b)")
    p.add_argument("--fix", action="append", default=[], help="name=value for a third used indicator")
    p.add_argument("--metrics", default=None, help="comma-separated metric names overriding meta_info")
    p.add_argument("--out", default="fig_formulation.pdf")
    p.add_argument("--repo", default=_repo_root(),
                   help="repository root (makes POT.tree importable); default: parent of this script's folder")
    a = p.parse_args(argv)

    sys.path.insert(0, os.path.abspath(a.repo))
    if not os.path.isabs(a.pickle) and not os.path.exists(a.pickle):
        a.pickle = os.path.join(a.repo, a.pickle)            # relative to the repo root
    if not os.path.isabs(a.out) and not os.path.isdir(os.path.dirname(a.out) or "."):
        a.out = os.path.join(a.repo, a.out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    snap = load_snapshots(a.pickle)
    meta = snap["meta_info"]
    trees, F = final_archive(snap)
    tree, f_sel, idx = select_tree(trees, F, a.select)
    tags = leaf_tags(tree)
    colors = {t: LEAF_COLORS[i % len(LEAF_COLORS)] for i, t in enumerate(tags.values())}
    fixed = dict(kv.split("=") for kv in a.fix)
    metrics = a.metrics.split(",") if a.metrics else None

    plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.16, 3.9))                     # IEEE double-column width
    gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1.55], width_ratios=[1.35, 1.0], hspace=0.4, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    draw_tree(ax_a, tree, tags, colors)
    draw_partition(ax_b, tree, meta, tags, colors,
                   axes_names=a.axes.split(",") if a.axes else None, fixed=fixed)
    draw_xlrm(ax_c, meta, a.model, metrics)
    for ax, lab in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")):
        ax.text(-0.02, 1.02, lab, transform=ax.transAxes, fontsize=8, weight="bold", ha="right", va="bottom")
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300, bbox_inches="tight")

    print(f"selected archive index {idx} ({a.select}); objectives {np.array2string(f_sel, precision=4)}")
    print("depth-first list for the text:\n  " + latex_list(tree, tags))
    print("leaf legend for the caption:")
    for value, tag in tags.items():
        print(f"  {tag}: {fmt_action(value).replace(chr(10), ', ')}")
    print(f"depth {tree.get_depth()}, {sum(1 for n in tree.L if n.is_feature)} indicator nodes, "
          f"{sum(1 for n in tree.L if not n.is_feature)} leaves; written {a.out}")


if __name__ == "__main__":
    main(INTERACTIVE_ARGS if "ipykernel" in sys.modules else None)
