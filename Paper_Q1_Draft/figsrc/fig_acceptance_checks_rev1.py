"""Figure 4 of main_JoAAA_rev1 (Figure 6 of the earlier draft): reference-free checks of the energy form.

(a) normalized quadrature gap |g|/|Pi_h| against the rms of the normalized hole traction;
(b) SCF deviation dK against the traction rms. Runs are colored by dK, the deviation of the recovered K_t from the
finite element value of each case. Solid line: traction threshold fixed on the sound runs at L/a = 6; dashed: the
earlier post hoc threshold 0.091; dotted: gap threshold 1e-6 and the 1 % tolerance. Circled: failures that pass both
the gap and the post hoc traction threshold.

Usage:  python fig_acceptance_checks_rev1.py [runs_gap_traction_dump.csv] [output.pdf]
(default input: ../review_data/runs_gap_traction_dump.csv)
The CSV is review_data/runs_gap_traction_dump.csv of the Zenodo archive.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

csv = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "review_data" / "runs_gap_traction_dump.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("Fig6_acceptance_checks_rev1.pdf")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})

D = pd.read_csv(csv)
T = D[D.trac.notna()].copy()                      # the 69 transfer runs store the hole traction
T["rgap"] = T.gap.abs() / T.Pi.abs()
T["dK"] = 100 * (T.scf - T.scf_fem).abs() / T.scf_fem
T["grp"] = np.where(T.case.str.endswith("6"), 0,
                    np.where(T.case.isin(["lingkaran12", "lingkaran24", "lingkaran48"]), 1, 2))

T_FIX = T[(T.grp == 0) & (T.dK <= 1) & (T.rgap < 1e-6)].trac.max()   # 0.0185
T_POST, G_THR = 0.091, 1e-6
miss = (T.dK > 1) & (T.trac <= T_POST) & (T.rgap < G_THR)
MK = ["s", "^", "D"]
LAB = ["$L/a=6$ (31)", "$L/a=12$ to 48 (15)", "$L/a=180$ (23)"]
norm = LogNorm(vmin=1e-2, vmax=1e3)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.34))
for k in range(3):
    m = T.grp == k
    sc = axs[0].scatter(T.trac[m], T.rgap[m], c=T.dK[m], cmap="viridis", norm=norm, marker=MK[k], s=18,
                        edgecolor="k", lw=0.3, zorder=3)
    axs[1].scatter(T.trac[m], T.dK[m], c=T.dK[m], cmap="viridis", norm=norm, marker=MK[k], s=18,
                   edgecolor="k", lw=0.3, zorder=3)
for ax in axs:
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(T_FIX, color="0.25", lw=0.8, ls="-", zorder=1)
    ax.axvline(T_POST, color="0.25", lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("rms of normalized hole traction")
    ax.scatter(T.trac[miss], (T.rgap if ax is axs[0] else T.dK)[miss], s=80, facecolor="none",
               edgecolor="#D55E00", lw=1.0, zorder=4)
    ax.margins(0.05)
axs[0].axhline(G_THR, color="0.25", lw=0.8, ls=":", zorder=1)
axs[0].set_ylabel(r"normalized quadrature gap $|g|/|\hat\Pi_h|$")
axs[1].axhline(1.0, color="0.25", lw=0.8, ls=":", zorder=1)
axs[1].set_ylabel(r"SCF deviation $\delta_K$ [%]")
axs[0].text(2.5, 2.5e-6, r"gap $10^{-6}$", fontsize=8, color="#6B6B6B", ha="center", va="bottom")
axs[1].text(5.5, 0.8, "1 % tolerance", fontsize=8, color="#6B6B6B", ha="right", va="top")
handles = [Line2D([], [], marker=MK[k], ls="", mfc="0.75", mec="k", mew=0.3, ms=5, label=LAB[k]) for k in range(3)]
handles += [Line2D([], [], color="0.25", lw=0.8, ls="-", label=f"traction {T_FIX:.4f}, fixed at $L/a=6$"),
            Line2D([], [], color="0.25", lw=0.8, ls="--", label="traction 0.091, post hoc"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#D55E00", mew=1.0, ms=7,
                   label="failure missed at 0.091")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.47, 0.98), ncol=3, fontsize=8,
           handletextpad=0.3, columnspacing=1.2)
cb = fig.colorbar(sc, ax=axs, shrink=0.92, pad=0.02)
cb.set_label(r"$\delta_K$ [%]")
for ax, letter in zip(axs, "ab"):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.savefig(out)
print(f"written {out}; traction threshold at L/a = 6: {T_FIX:.4f}; circled runs: {int(miss.sum())}")
