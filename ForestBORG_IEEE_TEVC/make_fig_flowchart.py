
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

MM = 1 / 25.4
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
C_INIT, C_ARCH, C_POP, C_OP, C_RESTART = "#eef2f8", "#dbe8f7", "#e3f1e0", "#fdebd9", "#f3f3f0"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6.5, "savefig.dpi": 600, "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(89 * MM, 140 * MM))
ax.set_xlim(0, 10)
ax.set_ylim(0, 16.6)
ax.axis("off")


def box(x, y, w, h, text, fc="white", fs=5.8, bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=INK, lw=0.6))
    if bold_first:
        head, _, rest = text.partition("\n")
        ax.text(x + w / 2, y + h - 0.13, head, ha="center", va="top", fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.13 - 0.36, rest, ha="center", va="top", fontsize=fs - 0.5, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def diamond(cx, cy, w, h, text, fs=6.0):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, fc=C_RESTART, ec=INK, lw=0.6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.2)


def arrow(p, q, text=None, dx=0.12, ha="left", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if text:
        dy = 0.15 if p[1] == q[1] else 0.0
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, fontsize=5.5, color=INK2, ha=ha,
                va="bottom" if dy else "center")


# ---- main column -------------------------------------------------------------
W, X = 5.4, 0.5
cx = X + W / 2

box(X, 15.2, W, 1.25,
    "Initialise\n$\\lambda$ random trees, pruned and evaluated;\nseed archive $A$ with the $\\epsilon$-box non-dominated ones",
    C_INIT, bold_first=True)
arrow((cx, 15.2), (cx, 14.75))

diamond(cx, 13.9, 5.4, 1.7,
        "every $r$ iterations: restart if\n$\\epsilon$-progress unchanged for 10 it.\nor $|P|/|A| \\notin [0.75\\gamma,\\,1.25\\gamma]$")
arrow((cx, 13.05), (cx, 12.65), "no", dx=0.12)

box(X, 11.4, W, 1.25,
    "Select parents\n$T_1$ uniform from archive $A$\n$T_2$ from population $P$ by Pareto tournament of size $k$",
    C_ARCH, bold_first=True)
arrow((cx, 11.4), (cx, 10.85))

box(X, 9.6, W, 1.25,
    "Crossover\na subtree of $T_2$ replaces a subtree of $T_1$\n(random indicator nodes); redraw while depth $> d_{\\max}$",
    "white", bold_first=True)
arrow((cx, 9.6), (cx, 9.05))

box(X, 7.8, W, 1.25,
    "Mutate\noperator $o$ drawn with probability $Q_o \\propto C_o + 1$\nprune; evaluate $\\mathbf{F}(T)$; $N_{FE} +\\!= 1$",
    C_OP, bold_first=True)
arrow((cx, 7.8), (cx, 7.25))

box(X, 6.0, W, 1.25,
    "Update population $P$ (Pareto dominance)\ndiscard if dominated; otherwise replace a random\nmember, preferring one that it dominates",
    C_POP, bold_first=True)
arrow((cx, 6.0), (cx, 5.45))

box(X, 4.2, W, 1.25,
    "Update archive $A$ ($\\epsilon$-box dominance)\ndiscard if $\\epsilon$-box dominated; else remove members\nit $\\epsilon$-box dominates, insert, $\\epsilon$-progress $+\\!= 1$",
    C_ARCH, bold_first=True)
arrow((cx, 4.2), (cx, 3.65))

diamond(cx, 3.05, 3.6, 1.1, "$N_{FE} < N_{\\max}$?")
# loop back (yes)
ax.plot([cx - 1.8, 0.15, 0.15, X], [3.05, 3.05, 13.9, 13.9], color=INK, lw=0.7)  # to left vertex
ax.add_patch(FancyArrowPatch((0.15, 13.9), (cx - 2.7, 13.9), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK))
ax.text(0.22, 8.4, "yes", fontsize=5.5, color=INK2, rotation=90, va="center")
arrow((cx, 2.5), (cx, 1.95), "no", dx=0.12)
box(X + 1.1, 1.15, W - 2.2, 0.8, "Return archive $A$", C_INIT)

# ---- restart branch (right) ---------------------------------------------------
RX, RW = 6.75, 3.2
box(RX, 10.3, RW, 3.6,
    "Restart\n$P \\leftarrow$ copy of $A$\n\nwhile $|P| < \\gamma|A|$:\n  draw member of $A$,\n  mutate (operator by $Q_o$),\n  evaluate, $N_{FE} +\\!= 1$,\n  add to $P$ and offer to $A$\n\n$k \\leftarrow \\max(2,\\lfloor\\tau\\gamma|A|\\rfloor)$",
    C_RESTART, fs=6.0, bold_first=True)
arrow((cx + 2.7, 13.9), (RX, 13.9), "yes", dx=0.0, ha="center")
ax.plot([RX + RW / 2, RX + RW / 2], [10.3, 9.4], color=INK, lw=0.7)
ax.plot([RX + RW / 2, X + W], [9.4, 9.4], color=INK, lw=0.7)
ax.add_patch(FancyArrowPatch((X + W + 0.3, 9.4), (X + W, 9.4), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK))
ax.text(RX + RW / 2 + 0.1, 9.85, "then continue", fontsize=5.5, color=INK2, va="center")

# ---- operator credit side note ------------------------------------------------
box(RX, 6.0, RW, 2.75,
    "Operator credit\n$C_o$ = members of $A$ whose\nlast mutation used $o$\n\n7 operators: point / subtree\n$\\times$ 1, 2, 3 actions changed,\n+ random (POT control)",
    C_OP, fs=6.0, bold_first=True)
ax.plot([X + W, RX], [8.4, 8.4], color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.plot([RX + RW / 2, RX + RW / 2, X + W], [6.0, 4.8, 4.8], color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.text(RX + RW / 2 + 0.1, 5.4, "$A$ feeds $C_o$", fontsize=5.5, color=INK2, va="center")

fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig2_flowchart.pdf"))
fig.savefig(os.path.join(OUT, "fig2_flowchart.png"))
print("written figs/fig2_flowchart.pdf/.png")
