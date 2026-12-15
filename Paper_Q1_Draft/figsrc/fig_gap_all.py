"""Normalized quadrature gap |g|/|Pi_h| against the final stress error for every run that recorded the gap
(stage-2 activation and calibration runs at L/a=6, and all transfer runs). Data: ../review_data/gap_all_v2.csv (149 runs; v1 omitted 17 short-schedule transfer runs),
collected from DEM/results_D_matched/runs and Geometri/hasil_geometri. Answers pre-review comment G (iii)."""
import csv, os
import numpy as np
from style import *
HERE = os.path.dirname(os.path.abspath(__file__))
R = list(csv.DictReader(open(os.path.join(HERE, "..", "review_data", "gap_all_v2.csv"))))
def grp(c):
    if c == "lingkaran6_ablation": return "Stage-2 runs, $L/a=6$"
    if c.endswith("6"): return "Transfer, $L/a=6$"
    if c in ("lingkaran12", "lingkaran24", "lingkaran48"): return "Transfer, $L/a=12$ to 48"
    return "Transfer, $L/a=180$"
sty = {"Stage-2 runs, $L/a=6$": ("o", OI["blue"]), "Transfer, $L/a=6$": ("s", OI["green"]),
       "Transfer, $L/a=12$ to 48": ("^", OI["orange"]), "Transfer, $L/a=180$": ("D", OI["verm"])}
fig, ax = plt.subplots(figsize=(W1, 2.6))
for k, (m, c) in sty.items():
    g = np.array([abs(float(r["gap"])) / abs(float(r["Pi"])) for r in R if grp(r["case"]) == k])
    e = np.array([float(r["e_syy"]) * 100 for r in R if grp(r["case"]) == k])
    if len(g): ax.scatter(np.maximum(g, 1e-17), e, s=10, marker=m, facecolor="none", edgecolor=c, lw=0.7, label=f"{k} ({len(g)})")
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvline(1e-6, color="0.4", lw=0.6, ls="--"); ax.axhline(1.0, color="0.4", lw=0.6, ls=":")
ax.text(1.6e-6, 1.6, r"$|g|/|\hat\Pi_h|=10^{-6}$", fontsize=6.5, color="0.3")
ax.set_xlabel(r"normalized quadrature gap $|g|/|\hat\Pi_h|$"); ax.set_ylabel(r"$e_{\sigma_{yy}}$ [%]")
ax.legend(loc="upper left", fontsize=6, handletextpad=0.3, borderaxespad=0.2)
out = os.path.join(HERE, "..", "figures", "fig_gap_all.pdf"); fig.savefig(out); fig.savefig(out.replace(".pdf",".png"), dpi=200); print("ditulis", out, len(R))
