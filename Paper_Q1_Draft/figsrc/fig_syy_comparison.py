"""Main-text figure (review comment M7: one configuration per figure).
Errors of the three formulations against the P2 FEM reference for the circular hole, L/R = 6, all at the
stage-1 anchor (5x64, tanh, Adam then L-BFGS; PINN 1500 interior points, VPINN and DEM 1458), seed 1 each,
the same runs as the ligament profile figure (fig_ligament_profile.py).
Two rows x three columns (six panels): |PINN - FEM|, |VPINN - FEM|, |DEM - FEM| of sigma_yy [MPa] and of
u_x [micrometre]; one logarithmic scale per row; relative L2 error of each panel in its corner.
Read from the stored node predictions (pred columns ux, uy, sxx, syy, sxy) on the P2 node set; no network
evaluation. Run from this folder:  python fig_syy_comparison.py  (writes ../figures/fig_syy_comparison.pdf)
"""
import os, json
import numpy as np
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from style import *

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = lambda *a: os.path.join(ROOT, *a)
SRC = {"PINN": P("results", "fields", "s1_L5_W64_seed1.npz"),
       "VPINN": P("VPINN", "results_V_matched", "fields", "s1_L5_W64_seed1.npz"),
       "DEM": P("DEM", "results_A_matched", "fields", "s1_L5_W64_seed1.npz")}
REF = P("results", "reference_plate_hole_P2.npz")
OUTDIR = os.path.join(HERE, "..", "figures")


def hole(ax):
    th = np.linspace(0, np.pi / 2, 200)
    ax.fill(np.r_[0, np.cos(th), 0], np.r_[0, np.sin(th), 0], color="white", zorder=3, lw=0)
    ax.plot(np.cos(th), np.sin(th), color="0.35", lw=0.6, zorder=4)


def main(src=SRC, ref=REF, outdir=OUTDIR):
    r = np.load(ref); xy = r["nodes"]
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], r["elements"])
    pred = {m: np.load(f)["pred"] for m, f in src.items()}
    rows = [("syy", 3, r"$\sigma_{yy}$", "MPa", 1.0), ("ux", 0, r"$u_x$", r"$\mu$m", 1e3)]
    names = ("PINN", "VPINN", "DEM")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.3), constrained_layout=True)
    stats = {}
    for i, (q, col, sym, unit, sc) in enumerate(rows):
        fem = r[f"{q}_fem"]
        diffs = {m: np.abs(pred[m][:, col] - fem) * sc for m in names}
        hi = 10.0 ** np.ceil(np.log10(max(d.max() for d in diffs.values()))); lo = hi * 1e-4
        norm = LogNorm(lo, hi); lev = np.logspace(np.log10(lo), np.log10(hi), 31)
        for j, m in enumerate(names):
            ax = axs[i, j]
            cd = ax.tricontourf(tri, np.clip(diffs[m], lo, hi), levels=lev, cmap="magma_r", norm=norm)
            e = 100 * np.linalg.norm(pred[m][:, col] - fem) / np.linalg.norm(fem)
            stats[f"{m}_{q}"] = dict(e_pct=float(e), max_abs=float(diffs[m].max()))
            ax.text(0.97, 0.97, f"$e={e:.3f}\\,\\%$", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)
            hole(ax); ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
            ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([0, 2, 4, 6])
            if i == 0: ax.set_title(f"|{m} $-$ FEM|")
            if i == 1: ax.set_xlabel("$x$ [mm]")
            else: ax.set_xticklabels([])
            if j == 0: ax.set_ylabel("$y$ [mm]")
            else: ax.set_yticklabels([])
            panel_label(ax, f"({'abcdef'[3 * i + j]})", dx=-0.02, dy=1.01)
        cb = fig.colorbar(cd, ax=axs[i, :], fraction=0.025, pad=0.02, shrink=0.92)
        cb.set_label(f"$|\\Delta${sym}$|$ [{unit}]")
        cb.set_ticks(10.0 ** np.arange(np.log10(lo), np.log10(hi) + 0.5)); cb.minorticks_off()
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "fig_syy_comparison.pdf")
    fig.savefig(out, dpi=400); fig.savefig(out.replace(".pdf", ".png"), dpi=150); plt.close(fig)
    print("wrote", out); print(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    main()
