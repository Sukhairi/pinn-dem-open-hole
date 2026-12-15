"""Main-text ablation figure (stage 1, capacity grid of 16 cells, one seed per cell).
Two rows x three columns (six panels, ASCE guide):
  row 1  SCF deviation |K_t - K_t,ref| / K_t,ref [%] against the P2 reference K_t,ref = 3.2453
  row 2  training wall time [s]
  columns PINN | VPINN | DEM; one logarithmic colour scale per row, values printed in each cell.
Same data and colour rules as fig_capacity() in make_paper_figures.py (which also shows e_syy).
Run from this folder:  python fig_ablation_scf_time.py   (writes ../figures/fig_ablation_scf_time.pdf)
"""
import csv, json
import numpy as np
from style import *
import make_paper_figures as M
from matplotlib.colors import LogNorm


def main():
    rows = list(csv.DictReader(open(f"{M.GEO}/../perbandingan/keluaran/tabel_capacity_3metode.csv")))
    KREF = 3.2453
    meth = ["PINN", "VPINN", "DEM"]; layers = [4, 5, 6, 7]; neu = [16, 32, 64, 128]
    get = lambda m, key: np.array([[float([r for r in rows if r["method"] == m and int(r["layers"]) == L
                                           and int(r["neurons"]) == W][0][key]) for W in neu] for L in layers])
    spec = [("dev", r"SCF deviation $\delta_K$ [%]", "viridis"), ("wall_time_s", "training wall time [s]", "magma_r")]
    cols = {"PINN": C_PINN, "VPINN": C_VPINN, "DEM": C_DEMF}
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.3), gridspec_kw=dict(wspace=0.12, hspace=0.35))
    stats = {}
    for r_i, (key, lab, cmap) in enumerate(spec):
        data = {m: (100 * np.abs(get(m, "scf") - KREF) / KREF if key == "dev" else get(m, key)) for m in meth}
        vmin = max(min(d.min() for d in data.values()), 1e-3); vmax = max(d.max() for d in data.values())
        for c_i, m in enumerate(meth):
            ax = axs[r_i, c_i]; g = data[m]
            im = ax.imshow(g, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), aspect="auto")
            ax.set_xticks(range(4)); ax.set_xticklabels(neu); ax.set_yticks(range(4)); ax.set_yticklabels(layers)
            for i in range(4):
                for j in range(4):
                    v = g[i, j]; t = np.log(max(v, vmin) / vmin) / np.log(vmax / vmin)
                    dark = t < 0.55 if cmap == "viridis" else t > 0.55
                    txt = f"{v:.0f}" if key == "wall_time_s" else (f"{v:.3f}" if v < 10 else f"{v:.1f}")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if dark else "black")
            if r_i == 0: ax.set_title(m, color=cols[m], fontweight="bold")
            if c_i == 0: ax.set_ylabel("hidden layers")
            else: ax.set_yticklabels([])
            ax.set_xlabel("neurons per layer")
            panel_label(ax, f"({'abcdef'[3 * r_i + c_i]})", dx=-0.02, dy=1.01)
            stats[f"{key}_{m}"] = dict(median=float(np.median(g)), min=float(g.min()), max=float(g.max()))
        cb = fig.colorbar(im, ax=axs[r_i, :], fraction=0.02, pad=0.015); cb.set_label(lab)
    M.save(fig, "fig_ablation_scf_time")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
