
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
INK, GREY, FILL = "black", "#444444", "#f2f2f2"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})

W_IN, H_IN = 3.5, 5.9
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
ax.set_xlim(0, 10)
ax.set_ylim(0, 16)
ax.axis("off")

FS, FS2 = 7.5, 6.5          # title / sub-line font sizes (pt)
LW = 0.75


def rbox(x, y, w, h, title, sub=None, terminal=False):
    """Rectangle (rounded corners for terminals) with title and optional sub-line."""
    style = "round,pad=0.02,rounding_size=0.35" if terminal else "round,pad=0.02,rounding_size=0.06"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc="white" if terminal else FILL,
                                ec=INK, lw=LW))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=FS)
    else:
        ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=FS, linespacing=1.1)
        ax.text(x + w / 2, y + 0.12, sub, ha="center", va="bottom", fontsize=FS2, color=GREY,
                linespacing=1.1)


def diamond(cx, cy, w, h, title, sub=None):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, fc=FILL, ec=INK, lw=LW))
    if sub is None:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=FS)
    else:
        ax.text(cx, cy + 0.16, title, ha="center", va="center", fontsize=FS)
        ax.text(cx, cy - 0.26, sub, ha="center", va="center", fontsize=FS2, color=GREY)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=LW, color=INK,
                                 shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color=INK, lw=LW, solid_capstyle="butt")


# ---- geometry ------------------------------------------------------------------
X, W = 0.45, 8.3                     # main column
cx = X + W / 2
H1, H2 = 0.95, 1.25                 # one-line box / two-line box heights

# Start
rbox(cx - 1.4, 15.0, 2.8, 0.7, "Start", terminal=True)
arrow((cx, 15.0), (cx, 14.45))

# Initial population
rbox(X, 13.2, W, H2, "Randomly generate initial population",
     r"$\lambda$ random trees, pruned and evaluated; archive $A$ seeded by $\epsilon$-box dominance")
arrow((cx, 13.2), (cx, 12.6))

# Restart check
rbox(X, 11.1, W, 1.45, "Check whether search should be revived through a restart",
     r"every $r$ it.: $\epsilon$-progress stalled or $|P|/|A|\notin[0.75\gamma,1.25\gamma]$ "
     "\n" r"$\Rightarrow$ refill $P$ from $A$, $k\leftarrow\max(2,\lfloor\tau\gamma|A|\rfloor)$")

# split to two parents
yb = 11.1
ysplit = 10.75
line([cx, cx], [yb, ysplit])
LX, LW_, RX, RW_ = X, 3.9, X + W - 3.9, 3.9
lcx, rcx = LX + LW_ / 2, RX + RW_ / 2
line([lcx, rcx], [ysplit, ysplit])
arrow((lcx, ysplit), (lcx, 10.3))
arrow((rcx, ysplit), (rcx, 10.3))

rbox(LX, 8.85, LW_, 1.45, "Choose one parent\nfrom archive",
     r"$T_1$ drawn uniformly from $A$")
rbox(RX, 8.85, RW_, 1.45, "Select other parent\nfrom population",
     r"$T_2$ by tournament of size $k$ on $P$")

# merge
ymerge = 8.45
line([lcx, lcx], [8.85, ymerge])
line([rcx, rcx], [8.85, ymerge])
line([lcx, rcx], [ymerge, ymerge])
arrow((cx, ymerge), (cx, 8.0))

# offspring
rbox(X, 6.75, W, H2, "Generate one offspring through crossover and mutation",
     r"subtree of $T_2$ into $T_1$; mutation operator $o$ drawn with $Q_o\propto C_o+1$")
arrow((cx, 6.75), (cx, 6.15))

# population update
rbox(X, 4.9, W, H2, "Update population with the offspring",
     r"Pareto dominance: discard if dominated, else replace a member of $P$")
arrow((cx, 4.9), (cx, 4.3))

# archive update
rbox(X, 3.05, W, H2, "Update archive with the offspring",
     r"$\epsilon$-box dominance; an accepted offspring credits operator $o$ in $C_o$")
arrow((cx, 3.05), (cx, 2.5))

# stop test
diamond(cx, 1.75, 5.8, 1.6, "Stop condition reached?", r"$N_{FE}\geq N_{\max}$")
ax.text(cx + 0.12, 1.75 - 0.8 - 0.05, "Yes", fontsize=FS2, va="top", ha="left")
arrow((cx, 1.0), (cx, 0.55))
rbox(cx - 1.5, -0.15, 3.0, 0.7, "Output archive", terminal=True)

# loop back (No) to the restart check, on the right
xr = 9.45
line([cx + 2.9, xr], [1.75, 1.75])
line([xr, xr], [1.75, 11.85])
arrow((xr, 11.85), (X + W, 11.85))
ax.text(cx + 3.05, 1.9, "No", fontsize=FS2, ha="left", va="bottom")

ax.set_ylim(-0.3, 15.8)
fig.subplots_adjust(0.0, 0.0, 1.0, 1.0)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig2_flowchart_ieee.pdf"))
fig.savefig(os.path.join(OUT, "fig2_flowchart_ieee.png"))
print("written figs/fig2_flowchart_ieee.pdf/.png")
