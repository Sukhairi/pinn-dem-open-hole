"""Reference-free acceptance checks for the 69 transfer runs (follow-up review N1).

(a) normalized quadrature gap |g|/|Pi_h| against the rms of the normalized hole traction, colored by e_syy;
(b) traction rms against e_syy. Dashed lines: gap threshold 1e-6 and traction threshold (largest rms of a run
with e_syy < 1 %, 0.0914). Both thresholds were set after inspecting these runs (post hoc).
Data: ../review_data/runs_gap_traction_dump.csv, written from gap_all_v2.csv and the run JSON files
(column 'trac' = trac_fitur_rms; empty for the 80 stage-2 runs, which did not store it).
Run from this folder:  python fig_traction_vs_gap.py
"""
import csv, os, json
import numpy as np
from matplotlib.colors import LogNorm
from style import *

HERE = os.path.dirname(os.path.abspath(__file__))
R = [r for r in csv.DictReader(open(os.path.join(HERE, "..", "review_data", "runs_gap_traction_dump.csv")))
     if r["trac"] != ""]
g = np.array([abs(float(r["gap"])) / abs(float(r["Pi"])) for r in R])
t = np.array([float(r["trac"]) for r in R])
e = np.array([100 * float(r["e_syy"]) for r in R])
case = [r["case"] for r in R]

def grp(c):
    if c.endswith("6"): return 0          # L/a = 6 (circle and ellipses)
    if c in ("lingkaran12", "lingkaran24", "lingkaran48"): return 1
    return 2                              # L/a = 180
MK = ["s", "^", "D"]; LAB = ["$L/a=6$", "$L/a=12$ to 48", "$L/a=180$"]
G_THR = 1e-6
T_THR = t[e < 1].max()
fail = e >= 1
missed = fail & (g < G_THR) & (t <= T_THR)

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(wspace=0.32))
norm = LogNorm(vmin=0.05, vmax=2e6)
for k in range(3):
    m = np.array([grp(c) == k for c in case])
    sc = axs[0].scatter(t[m], np.maximum(g[m], 1e-16), c=e[m], cmap="viridis", norm=norm, marker=MK[k],
                        s=16, edgecolor="k", lw=0.3, label=f"{LAB[k]} ({m.sum()})")
    axs[1].scatter(t[m], e[m], c=e[m], cmap="viridis", norm=norm, marker=MK[k], s=16, edgecolor="k", lw=0.3)
for ax in axs:
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(T_THR, color="0.35", lw=0.6, ls="--")
    ax.set_xlabel(r"rms of normalized hole traction $\hat{\sigma}n$")
axs[0].axhline(G_THR, color="0.35", lw=0.6, ls="--")
axs[0].set_ylabel(r"normalized quadrature gap $|g|/|\hat\Pi_h|$")
axs[1].axhline(1.0, color="0.35", lw=0.6, ls=":")
axs[1].set_ylabel(r"$e_{\sigma_{yy}}$ [%]")
for ax in axs:
    i = np.where(missed)[0]
    ax.scatter(t[i], (np.maximum(g[i], 1e-16) if ax is axs[0] else e[i]), s=70, facecolor="none",
               edgecolor=OI["verm"], lw=1.0)
axs[0].annotate("missed by both\n($L/a=48$, short, seed 2)", xy=(t[missed][0], max(g[missed][0], 1e-16)),
                xytext=(0.006, 1e-3), fontsize=6.5, color=OI["verm"],
                arrowprops=dict(arrowstyle="-", color=OI["verm"], lw=0.6))
axs[0].text(T_THR * 1.15, 3e-16, f"{T_THR:.3f}", fontsize=6.5, color="0.3")
axs[0].text(4.0, 2.2e-6, r"$10^{-6}$", fontsize=6.5, color="0.3")
from matplotlib.lines import Line2D
axs[0].legend(handles=[Line2D([], [], marker=MK[k], ls="", mfc="0.75", mec="k", mew=0.3, ms=4.5,
              label=f"{LAB[k]} ({sum(grp(c) == k for c in case)})") for k in range(3)],
              loc="upper left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
cb = fig.colorbar(sc, ax=axs, shrink=0.9, pad=0.02); cb.set_label(r"$e_{\sigma_{yy}}$ [%]")
panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
out = os.path.join(HERE, "..", "figures", "fig_traction_vs_gap.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
summ = dict(n=int(len(R)), n_good=int((~fail).sum()), n_fail=int(fail.sum()), trac_thr=float(T_THR),
            flagged_by_gap=int((fail & (g >= G_THR)).sum()), flagged_by_trac=int((fail & (t > T_THR)).sum()),
            flagged_by_either=int((fail & ((g >= G_THR) | (t > T_THR))).sum()),
            missed=[r["file"] for r, mm in zip(R, missed) if mm],
            good_trac_range=[float(t[~fail].min()), float(t[~fail].max())])
print(json.dumps(summ, indent=1))
