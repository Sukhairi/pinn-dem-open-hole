"""Field comparison of the two SELECTED models against FEM and Kirsch.

    DEM  optimum : L4_W32,  3330 parameters
    PINN optimum : L5_W64, 16962 parameters

Both were chosen by the same parsimony rule (cheapest architecture within 15
percent of the best stress error in its own grid), and both are evaluated here
at PINN's own production budget: about 3000 domain points, 1250 boundary points,
4000 Adam + 12000 L-BFGS.

Everything is sampled on the SAME reference mesh nodes for all four fields, so
the four curves in the profile panels are directly comparable point by point.

One figure per quantity, eight panels in two rows:

    row 1   DEM | PINN | FEM | Kirsch          one shared colour scale
    row 2   DEM - FEM | PINN - FEM             one shared diverging scale
            profil 1D                          FEM, Kirsch, DEM, PINN
            perbesaran dekat lubang            the same profile for R < s < 2R

Style helpers are imported from plot_dem_vs_fem so these figures match the ones
already in the manuscript.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

import dem_model as D
import plot_dem_vs_fem as V

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures_dem")



def _first(*paths):
    """First path that exists, so the script runs both locally and in a sandbox."""
    for q in paths:
        if os.path.exists(q):
            return q
    raise FileNotFoundError(paths[0])


DEM_CKPT = _first(os.path.join(FIG, "dem_net_L4_W32.pt"),
                  os.path.join(HERE, "..", "DEM_opt", "figures_dem", "dem_net.pt"))
DEM_META = _first(os.path.join(FIG, "dem_net_L4_W32.json"),
                  os.path.join(HERE, "..", "DEM_opt", "figures_dem", "dem_net.json"))
PINN_NPZ = _first(os.path.join(HERE, "..", "results", "fields", "s3_produksi.npz"),
                  "/mnt/user-data/uploads/PINN_PlateHole/results/fields/s3_produksi.npz")
PINN_JSON = _first(os.path.join(HERE, "..", "results", "runs", "s3_produksi.json"),
                   "/mnt/user-data/uploads/PINN_PlateHole/results/runs/s3_produksi.json")

C_FEM = "black"
C_ANA = "#0a7a34"
C_DEM = "#1a3fd6"
C_PINN = "#d81b1b"

FILES = {"ux": "cmp_10_ux.png", "uy": "cmp_11_uy.png", "syy": "cmp_12_syy.png"}


def field_panel(fig, ax, tri, v, levels, cmap, title, sym, unit, R, L,
                tick_style="fixed"):
    cf = ax.tricontourf(tri, v, levels=levels, cmap=cmap, extend="both")
    V.hole_patch(ax, R)
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, L + 0.1)
    ax.set_ylim(-0.1, L + 0.1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title, fontweight="bold", color=V.INK, fontsize=10.5)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(f"{sym} ({unit})", color=V.INK_2, fontsize=9)
    V._cb_ticks(cb, levels[0], levels[-1], style=tick_style)


def diff_panel(fig, ax, tri, diff, m, title, dunit, R, L):
    cf = ax.tricontourf(tri, diff, levels=np.linspace(-m, m, 41),
                        cmap=V.CMAP_DIFF,
                        norm=TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m),
                        extend="both")
    V.hole_patch(ax, R)
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, L + 0.1)
    ax.set_ylim(-0.1, L + 0.1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title, fontweight="bold", color=V.INK, fontsize=10.5)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(f"difference ({dunit})", color=V.INK_2, fontsize=9)
    V._cb_ticks(cb, -m, m, n=7, style="sig")


def profile_panel(ax, s, fem, ana, dem, pinn, xlab, ylab, title, xlim):
    ax.plot(s, fem, color=C_FEM, ls="-", lw=2.6, label="FEM", zorder=3)
    ax.plot(s, ana, color=C_ANA, ls="--", lw=1.8, label="Kirsch analytical",
            zorder=4)
    ax.plot(s, dem, color=C_DEM, ls="-", lw=1.6, label="DEM 4x32", zorder=5)
    ax.plot(s, pinn, color=C_PINN, ls="-.", lw=1.6, label="PINN 5x64",
            zorder=6)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontweight="bold", color=V.INK, fontsize=10.5)
    ax.grid(True, ls=":", alpha=0.7)


def main():
    ref = D.load_reference()
    R, L = D.R_PHYS, D.L_PHYS
    tri = V.triangulation(ref)

    meta = json.load(open(DEM_META))
    net = D.DEMNet(meta["layers"], meta["neurons"], seed=0, hard_bc=True)
    net.load_state_dict(torch.load(DEM_CKPT))
    dem = D.predict(net, ref["nodes"])
    pinn = np.load(PINN_NPZ)["pred"]
    pj = json.load(open(PINN_JSON))

    print(f"[cmp] DEM  {meta['layers']}x{meta['neurons']}, "
          f"{meta['n_params']} par, {meta['wall_time']:.1f} s")
    print(f"[cmp] PINN {pj['layers']}x{pj['neurons']}, "
          f"{pj['n_params']} par, {pj['wall_time']:.1f} s")

    for key, q in V.QUANTITIES.items():
        unit, sym, c = q["unit"], q["sym"], q["comp"]
        a_dem, a_pinn = dem[:, c], pinn[:, c]
        a_fem, a_ana = ref[q["fem"]], ref[q["ana"]]

        lo = min(v.min() for v in (a_dem, a_pinn, a_fem, a_ana))
        hi = max(v.max() for v in (a_dem, a_pinn, a_fem, a_ana))
        levels = np.linspace(lo, hi, 26)

        d_dem, d_pinn = a_dem - a_fem, a_pinn - a_fem
        dunit = unit
        if unit == "mm":                      # nm reads better than 1e-6 mm
            d_dem, d_pinn, dunit = d_dem * 1e6, d_pinn * 1e6, "nm"
        m = float(max(np.abs(d_dem).max(), np.abs(d_pinn).max()))

        fig, axes = plt.subplots(2, 4, figsize=(20.0, 8.4))
        fig.patch.set_facecolor(V.SURFACE)

        for ax, v, t in zip(axes[0],
                            (a_dem, a_pinn, a_fem, a_ana),
                            (f"DEM 4x32: {sym}", f"PINN 5x64: {sym}",
                             f"FEM: {sym}", f"Kirsch analytical: {sym}")):
            field_panel(fig, ax, tri, v, levels, "jet", t, sym, unit, R, L,
                        tick_style="sig" if unit == "mm" else "fixed")

        # both diff panels share one scale, so each carries its own maximum in
        # the title: otherwise the smaller of the two reads as "no error at all"
        diff_panel(fig, axes[1][0], tri, d_dem, m,
                   "Point-wise error: DEM $-$ FEM\n"
                   f"max |difference| = {np.abs(d_dem).max():.4g} {dunit}",
                   dunit, R, L)
        diff_panel(fig, axes[1][1], tri, d_pinn, m,
                   "Point-wise error: PINN $-$ FEM\n"
                   f"max |difference| = {np.abs(d_pinn).max():.4g} {dunit}",
                   dunit, R, L)

        mask, order, s, xlab = V._profile_nodes(ref, q["along"])
        f_l, a_l = a_fem[mask][order], a_ana[mask][order]
        d_l, p_l = a_dem[mask][order], a_pinn[mask][order]
        profile_panel(axes[1][2], s, f_l, a_l, d_l, p_l, xlab,
                      f"{sym} ({unit})", f"1D profile {sym}", (R, L))
        axes[1][2].legend(frameon=True, framealpha=0.9, fontsize=8.5)
        profile_panel(axes[1][3], s, f_l, a_l, d_l, p_l, xlab,
                      f"{sym} ({unit})",
                      f"Zoom near the hole: {sym}", (R, 2.0 * R))
        near = (s >= R) & (s <= 2.0 * R)
        vals = np.concatenate([f_l[near], a_l[near], d_l[near], p_l[near]])
        pad = 0.06 * (vals.max() - vals.min() + 1e-30)
        axes[1][3].set_ylim(vals.min() - pad, vals.max() + pad)

        e_d = 100 * D.rel_l2(a_dem, a_fem)
        e_p = 100 * D.rel_l2(a_pinn, a_fem)
        fig.suptitle(
            f"{sym}: selected model of each method against FEM and Kirsch   "
            f"(DEM 4x32, 3,330 params, error {e_d:.4f} %   |   "
            f"PINN 5x64, 16,962 params, error {e_p:.4f} %)",
            fontsize=13, color=V.INK, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        path = os.path.join(FIG, FILES[key])
        fig.savefig(path, dpi=150, facecolor=V.SURFACE, bbox_inches="tight")
        plt.close(fig)
        print(f"[cmp] {path}   DEM {e_d:.4f} %   PINN {e_p:.4f} %")


if __name__ == "__main__":
    main()
