"""The eight evaluation-point schemes of the energy-form point study (N = 1458, seed 0), journal style.

Point generators are taken unchanged from DEM/figures_C/plot_point_schemes.py (executed up to its
plotting block). Colour is log10 of the quadrature weight over the mean weight; for the Gauss rule the
true transfinite weights r (R_out - R_h) w_rho w_theta are used.
Run from this folder:  python3 fig_point_schemes.py
"""
import os, numpy as np
from style import *
import make_paper_figures as M

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "DEM", "figures_C", "plot_point_schemes.py")
code = open(SRC).read(); code = code[: code.index("schemes = [")]
ns = {}; exec(compile(code.replace("import matplotlib.pyplot as plt", ""), SRC, "exec"), ns)

def gauss_weights(n_dom):
    n = max(2, int(round(np.sqrt(n_dom / 2.0)))); rho, wr = ns["gl"](0.0, 1.0, n); ws = []
    for a, b in ((0.0, 0.25 * np.pi), (0.25 * np.pi, 0.5 * np.pi)):
        th, wt = ns["gl"](a, b, n); TH, RHO = np.meshgrid(th, rho, indexing="ij")
        WT, WR = np.meshgrid(wt, wr, indexing="ij"); Ro = ns["r_outer"](TH); RH = ns["RH"]
        r = (1 - RHO) * RH + RHO * Ro; ws.append((r * (Ro - RH) * WT * WR).ravel())
    return np.concatenate(ws)

SCH = [("gauss", "graded Gauss"), ("uniform_random", "uniform random, fixed"), ("clustered", "clustered, fixed"),
       ("clustered_naive", "clustered, naive weights"), ("hotspot", "hotspot, fixed"), ("mixed", "mixed, fixed"),
       ("uniform_resampled", "uniform, resampled"), ("mixed_resampled", "mixed, resampled")]
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.95), constrained_layout=True)
RH = ns["RH"]; th = np.linspace(0, np.pi / 2, 200)
for ax, (k, t) in zip(axs.flat, SCH):
    xy, w = ns["build_scheme"](k, 1458)
    if k == "gauss": w = gauss_weights(1458)
    c = np.log10(w / w.mean())
    sc = ax.scatter(xy[:, 0] * 6, xy[:, 1] * 6, c=c, cmap="viridis", s=1.6, vmin=-1.5, vmax=1.5, linewidths=0, rasterized=True)
    ax.plot(6 * RH * np.cos(th), 6 * RH * np.sin(th), color=C_BAD, lw=0.9)
    ax.plot([0, 0, 6, 6], [6 * RH, 6, 6, 0], color="black", lw=0.5); ax.plot([6 * RH, 6], [0, 0], color="black", lw=0.5)
    ax.set_xlim(-0.1, 6.1); ax.set_ylim(-0.1, 6.1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(t, fontsize=7.5)
cb = fig.colorbar(sc, ax=axs, fraction=0.025, pad=0.01, shrink=0.85, extend="both")
cb.set_label(r"$\log_{10}(w_i/\bar w)$")
out = os.path.join(M.OUT, "fig_point_schemes.pdf"); fig.savefig(out, dpi=400); print("wrote", out)
