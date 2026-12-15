"""Stage-1 capacity grid (16 cells, seed 0 per formulation): all-node stress error e_syy against the SCF
deviation dK (vs unified P2 K_t = 3.2453), with Spearman rho per formulation.
Data: ../../perbandingan/keluaran/hasil_gabungan.csv (e_syy as reported in the stage-1 scorecard)."""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from style import *
HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "..", "..", "perbandingan", "keluaran", "hasil_gabungan.csv")
if not os.path.exists(src): src = os.path.join(HERE, "..", "hasil_gabungan.csv")
d = pd.read_csv(src)
c = d[(d.axis == "capacity") & d.job_id.str.match(r"^s1_L\d_W\d+$") & (d.seed == 0)]
sty = {"PINN": ("o", C_PINN), "VPINN": ("s", C_VPINN), "DEM": ("D", C_DEMF)}
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), constrained_layout=True, sharey=True)
out = {}
for ax, (m, (mk, col)) in zip(axs, sty.items()):
    g = c[c.method == m]
    es, dk = 100 * g.e_syy.values, 100 * np.abs(g.scf.values - 3.2453) / 3.2453
    r, p = spearmanr(es, dk); out[m] = dict(n=int(len(g)), rho=float(r), p=float(p))
    ax.scatter(es, dk, s=14, marker=mk, facecolor="none", edgecolor=col, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(m)
    ps = (rf"{p:.2f}" if p >= 0.01 else rf"{p/10**np.floor(np.log10(p)):.1f}\times10^{{{int(np.floor(np.log10(p)))}}}")
    ax.text(0.04, 0.96, rf"$\rho={r:+.2f}$, $p={ps}$", transform=ax.transAxes, va="top", fontsize=7)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lo, hi = es.min(), es.max(); tk = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5) if lo/1.3 <= t <= hi*1.3]
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk])
    ax.axhline(0.015, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(r"$e_{\sigma_{yy}}$ [%]")
axs[0].set_ylabel(r"$\delta_K$ [%]")
axs[0].text(0.08, 0.017, "reference uncertainty", fontsize=6, color="0.4")
for i, ax in enumerate(axs): panel_label(ax, f"({'abc'[i]})")
outp = os.path.join(HERE, "..", "figures", "fig_stage1_field_vs_peak.pdf")
fig.savefig(outp); fig.savefig(outp.replace(".pdf", ".png"), dpi=200)
print(json.dumps(out, indent=1))
