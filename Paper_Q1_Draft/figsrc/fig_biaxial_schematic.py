"""Figure S17: schematic of the biaxial 2:1 load case (no data).

(a) skin element of a pressurized fuselage, hoop stress pR/t along y and longitudinal stress pR/(2t) along x;
(b) plate under sigma_0 and 0.5 sigma_0 with the modeled quarter; (c) quarter model with its boundary conditions.
Arrow lengths are proportional to the applied tractions; R = 1 mm, L = 6 mm.

Usage:  python fig_biaxial_schematic.py [output.pdf]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("Fig_biaxial_schematic.pdf")
plt.rcParams.update({"font.size": 9, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
CS, CE, CN = "#0072B2", "#009E73", "#333333"


def arrow(ax, p, q, c=CN, lw=1.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, shrinkA=0, shrinkB=0))


fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[0.95, 1.05, 1.15], wspace=0.08))
for ax in axs:
    ax.set_aspect("equal"); ax.axis("off")

ax = axs[0]                                             # (a) fuselage skin element
ax.add_patch(Rectangle((-0.7, -0.7), 1.4, 1.4, fc="#F2F2F2", ec=CN, lw=0.8))
ax.add_patch(Circle((0, 0), 0.14, fc="white", ec=CN, lw=0.7))
for x in (-0.4, 0, 0.4):
    arrow(ax, (x, 0.7), (x, 1.2), CS); arrow(ax, (x, -0.7), (x, -1.2), CS)
for y in (-0.4, 0, 0.4):
    arrow(ax, (0.7, y), (0.95, y), CS); arrow(ax, (-0.7, y), (-0.95, y), CS)
ax.text(0, 1.26, r"hoop $\sigma_h=pR/t$", fontsize=8, ha="center", va="bottom", color=CS)
ax.text(1.0, 0, r"$\sigma_L$", fontsize=8, ha="left", va="center", color=CS)
ax.text(0, -1.3, r"$\sigma_L=pR/(2t)$" "\n" r"$\lambda=\sigma_L/\sigma_h=0.5$", fontsize=8, ha="center", va="top")
ax.text(0, 0.45, "fastener\nhole", fontsize=7, ha="center", va="center", color="#6B6B6B")
ax.set_xlim(-1.3, 1.4); ax.set_ylim(-2.0, 1.75)

ax = axs[1]                                             # (b) full plate
ax.add_patch(Rectangle((-1, -1), 2, 2, fc="#F2F2F2", ec=CN, lw=0.8))
ax.add_patch(Circle((0, 0), 1 / 6, fc="white", ec=CN, lw=0.8))
ax.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec=CE, lw=1.0, ls="--"))
for x in np.linspace(-0.8, 0.8, 5):
    arrow(ax, (x, 1.0), (x, 1.42), CS); arrow(ax, (x, -1.0), (x, -1.42), CS)
for y in np.linspace(-0.8, 0.8, 5):
    arrow(ax, (1.0, y), (1.21, y), CS); arrow(ax, (-1.0, y), (-1.21, y), CS)
ax.text(0, 1.47, r"$\sigma_0$", fontsize=9, ha="center", va="bottom", color=CS)
ax.text(1.26, 0, r"$0.5\,\sigma_0$", fontsize=9, ha="left", va="center", color=CS)
ax.text(0.95, 0.95, "quarter\nmodelled", fontsize=7, ha="right", va="top", color="#00785A")
ax.annotate("", xy=(-1, -1.62), xytext=(1, -1.62), arrowprops=dict(arrowstyle="<->", lw=0.6, color=CN))
ax.text(0, -1.66, r"$2L=12$ mm", fontsize=8, ha="center", va="top")
ax.set_xlim(-1.5, 1.9); ax.set_ylim(-2.0, 1.75)

ax = axs[2]                                             # (c) quarter model, 1 mm = 0.25 units
k = 0.25; Lq, R = 6 * k, 1 * k
th = np.linspace(0, np.pi / 2, 60)
poly = np.vstack([[R, 0], [Lq, 0], [Lq, Lq], [0, Lq], [0, R],
                  np.column_stack([R * np.cos(th[::-1]), R * np.sin(th[::-1])])[1:-1]])
ax.add_patch(Polygon(poly, closed=True, fc="#F2F2F2", ec=CN, lw=0.8))
for x in np.linspace(0.15, Lq - 0.15, 5):
    arrow(ax, (x, Lq), (x, Lq + 0.36), CS)
for y in np.linspace(0.15, Lq - 0.15, 5):
    arrow(ax, (Lq, y), (Lq + 0.18, y), CS)
ax.text(Lq / 2, Lq + 0.42, r"$\sigma\,n=(0,\sigma_0)$", fontsize=8, ha="center", va="bottom", color=CS)
ax.text(Lq + 0.24, Lq / 2, r"$\sigma\,n=(0.5\sigma_0,0)$", fontsize=8, ha="left", va="center", color=CS, rotation=90)
for y in np.linspace(R + 0.12, Lq - 0.1, 5):
    ax.add_patch(Circle((-0.05, y), 0.04, fc="white", ec=CN, lw=0.6))
for x in np.linspace(R + 0.12, Lq - 0.1, 5):
    ax.add_patch(Circle((x, -0.05), 0.04, fc="white", ec=CN, lw=0.6))
ax.text(-0.14, (R + Lq) / 2, r"$u=0$", fontsize=8, ha="right", va="center", rotation=90)
ax.text((R + Lq) / 2, -0.14, r"$v=0$", fontsize=8, ha="center", va="top")
ax.plot([R], [0], "o", color="#D55E00", ms=4, zorder=5)
ax.text(R + 0.08, 0.1, r"$K_t=\sigma_{yy}(R,0)/\sigma_0$", fontsize=8, ha="left", va="bottom", color="#B3471A")
ax.plot([0], [R], "s", color="#6B6B6B", ms=3.5, zorder=5)
ax.text(0.06, R + 0.06, r"$\sigma_{xx}(0,R)$", fontsize=8, ha="left", va="bottom", color="#6B6B6B")
ax.text(0.85, 0.9, r"$R=1$, $L=6$ mm" "\n" r"$E=71$ GPa, $\nu=0.33$" "\n" "plane stress", fontsize=7,
        ha="center", va="center", color="#6B6B6B")
ax.set_xlim(-0.45, Lq + 0.6); ax.set_ylim(-0.4, Lq + 0.75)
for ax, letter in zip(axs, "abc"):
    ax.text(0.0, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
fig.savefig(out)
print(f"written {out}")
