"""Field comparison of the three formulations against the unified P2 FEM reference
(circular hole, L/R = 6): sigma_yy, u_x and u_y.

Columns: FEM | |PINN - FEM| | |VPINN - FEM| | |DEM - FEM|, one row per quantity, one shared
logarithmic scale per row (three decades below the largest error of the row). Torch-free: networks are read with numpy_dem.load_state and
evaluated in numpy; strains by central differences in the normalised coordinates.

Models (seed 0 each):
  PINN  results/fields/s3_produksi_net.pt            strong form, production schedule
  VPINN VPINN/results_V_matched/fields/s1_L5_W64_net.pt  weak form V-2, hat family, 5x64
  DEM   Geometri/hasil_geometri/lingkaran6/lingkaran6_seed0.pt  calibrated energy form, log map

Run from this folder:  python3 fig_field_comparison.py [check]
"""
import os, sys, json
import numpy as np
from style import *
import numpy_dem as N
import make_paper_figures as M
from matplotlib.colors import LogNorm

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
E, NU, S0, L = 71000.0, 0.33, 60.0, 6.0
U_REF = S0 * L / E
C1, C2 = 1.0 / (1 - NU ** 2), 1.0 / (2 * (1 + NU))
PINN_PT = os.path.join(ROOT, "results", "fields", "s3_produksi_net.pt")
VPINN_PT = os.path.join(ROOT, "VPINN", "results_V_matched", "fields", "s1_L5_W64_net.pt")


class MLP:
    """tanh MLP of pinn_plate_hole.MLP / dem_model.DEMNet with the hard ansatz u = x N_u, v = y N_v."""
    def __init__(self, path):
        sd = N.load_state(path)
        n = len([k for k in sd if k.endswith("weight")])
        self.W = [sd[f"layers.{i}.weight"] for i in range(n)]
        self.b = [sd[f"layers.{i}.bias"] for i in range(n)]

    def __call__(self, xh):
        h = 2.0 * xh - 1.0
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W.T + b)
        return (h @ self.W[-1].T + self.b[-1]) * xh


def mlp_fields(path, xy_mm, h=1e-6):
    net = MLP(path); xh = np.asarray(xy_mm, float) / L
    u = net(xh)
    ex, ey = np.array([[h, 0.0]]), np.array([[0.0, h]])
    du = (net(xh + ex) - net(xh - ex)) / (2 * h)
    dv = (net(xh + ey) - net(xh - ey)) / (2 * h)
    exx, eyy, gxy = du[:, 0], dv[:, 1], du[:, 1] + dv[:, 0]
    return dict(ux=u[:, 0] * U_REF, uy=u[:, 1] * U_REF, sxx=C1 * (exx + NU * eyy) * S0,
                syy=C1 * (eyy + NU * exx) * S0, sxy=C2 * gxy * S0)


def check():
    """Port check against the predictions stored by the training scripts (old P1 node set)."""
    r = np.load(os.path.join(ROOT, "results", "reference_plate_hole.npz"))
    for pt, npz in ((PINN_PT, PINN_PT.replace("_net.pt", ".npz")), (VPINN_PT, VPINN_PT.replace("_net.pt", ".npz"))):
        f = mlp_fields(pt, r["nodes"]); p = np.load(npz)["pred"]
        print(os.path.basename(pt), "max |ux-stored| / max|ux| =",
              np.abs(f["ux"] - p[:, 0]).max() / np.abs(p[:, 0]).max(),
              " max |syy-stored| / max|syy| =", np.abs(f["syy"] - p[:, 3]).max() / np.abs(p[:, 3]).max())


def main():
    r = M.ref("lingkaran6"); xy = r["nodes"]; tri = M.tri_masked(xy, 1.0, 1.0)
    F = {"PINN": mlp_fields(PINN_PT, xy), "VPINN": mlp_fields(VPINN_PT, xy),
         "DEM": N.fields("lingkaran6", 0, "log", xy_mm=xy)}
    rows = [("syy", r"$\sigma_{yy}$", "MPa", 1.0), ("ux", r"$u_x$", r"$\mu$m", 1e3), ("uy", r"$u_y$", r"$\mu$m", 1e3)]
    stats = {}
    fig, axs = plt.subplots(3, 4, figsize=(W2, 5.55), constrained_layout=True)
    for i, (q, sym, unit, sc) in enumerate(rows):
        fem = r[f"{q}_fem"] * sc
        ax = axs[i, 0]
        cf = ax.tricontourf(tri, fem, levels=64, cmap="viridis")
        cf.set_edgecolor("face"); cf.set_rasterized(True)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, shrink=0.92)
        cb.set_label(f"{sym} [{unit}]"); cb.locator = matplotlib.ticker.MaxNLocator(4); cb.update_ticks()
        diffs = {m: np.abs(F[m][q] * sc - fem) for m in ("PINN", "VPINN", "DEM")}
        hi = 10.0 ** np.ceil(np.log10(max(d.max() for d in diffs.values()))); lo = hi * 1e-4
        norm = LogNorm(lo, hi); lev = np.logspace(np.log10(lo), np.log10(hi), 31)
        for j, m in enumerate(("PINN", "VPINN", "DEM")):
            ax = axs[i, j + 1]
            cd = ax.tricontourf(tri, np.clip(diffs[m], lo, hi), levels=lev, cmap="magma_r", norm=norm)
            cd.set_edgecolor("face"); cd.set_rasterized(True)
            e = 100 * M.rl2(F[m][q], r[f"{q}_fem"]); stats[f"{m}_{q}"] = dict(e_pct=e, max_abs=float(np.abs(diffs[m]).max()))
            ax.text(0.97, 0.97, f"$e={e:.3f}\\,\\%$", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)
        cb2 = fig.colorbar(cd, ax=axs[i, 1:], fraction=0.025, pad=0.02, shrink=0.92)
        cb2.set_label(f"$|\\Delta${sym}$|$ [{unit}]")
        cb2.set_ticks(10.0 ** np.arange(np.log10(lo), np.log10(hi) + 0.5)); cb2.minorticks_off()
    titles = ["FEM (P2)", "|PINN $-$ FEM|", "|VPINN $-$ FEM|", "|DEM $-$ FEM|"]
    for i in range(3):
        for j in range(4):
            ax = axs[i, j]; M.hole_patch(ax, 1.0, 1.0)
            ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6); ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([0, 2, 4, 6])
            if i == 0: ax.set_title(titles[j])
            if i == 2: ax.set_xlabel("$x$ [mm]")
            else: ax.set_xticklabels([])
            if j == 0: ax.set_ylabel("$y$ [mm]")
            else: ax.set_yticklabels([])
            panel_label(ax, f"({'abcdefghijkl'[4 * i + j]})", dx=-0.02, dy=1.01)
    out = os.path.join(M.OUT, "fig_field_comparison.pdf")
    fig.savefig(out, dpi=400); plt.close(fig); print("wrote", out)
    for m in ("PINN", "VPINN", "DEM"):
        f = F[m]; on = (np.abs(xy[:, 1]) < 1e-9) & (np.abs(xy[:, 0] - 1.0) < 1e-6)
        stats[f"{m}_Kt"] = float(f["syy"][on][0] / S0) if on.any() else None
    print(json.dumps(stats, indent=1))
    M.nums({"field_comparison": stats})


if __name__ == "__main__":
    check() if (len(sys.argv) > 1 and sys.argv[1] == "check") else main()
