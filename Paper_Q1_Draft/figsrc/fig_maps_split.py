"""Split version of fig_maps (make_paper_figures.py) for the ASCE six-panel guide.

Same data, colour levels and layout rules as fig_maps; the 3x3 figure is written as two figures:
  fig_maps_syy_ellipses.pdf : ellipse A and ellipse B (DEM, FEM, DEM - FEM), 6 panels
The difference colour scale is narrowed to the 99th percentile of |DEM - FEM| (values beyond it are
clipped at the ends of the colour bar), so that the pattern away from the hole edge is visible.
Run from this folder:  python3 fig_maps_split.py
"""
import json, os
import numpy as np
import make_paper_figures as M
from style import *
import numpy_dem as N


def draw(rows, name, height):
    cap = {"lingkaran6": None, "ellipsA6": 180.0, "ellipsB6": None}
    fig, axs = plt.subplots(len(rows), 3, figsize=(W2, height), constrained_layout=True, squeeze=False)
    out = {}
    for row, (case, title, a, b) in enumerate(rows):
        r = M.ref(case); xy = r["nodes"]; tri = M.tri_masked(xy, a, b)
        f = N.fields(case, 0, "log", xy_mm=xy)
        fem, dem = r["syy_fem"], f["syy"]; d = dem - fem
        hi = max(fem.max(), dem.max()) if cap[case] is None else cap[case]
        lo = min(fem.min(), dem.min()); lo = 10.0 * np.floor(lo / 10.0)
        lev = lo + (hi - lo) * np.linspace(0, 1, 28) ** 1.7
        out[case] = dict(e_syy_pct=100 * M.rl2(dem, fem), max_abs_diff_MPa=float(np.abs(d).max()),
                         peak_fem_MPa=float(fem.max()), peak_dem_MPa=float(dem.max()))
        for col, (v, t) in enumerate(((dem, "DEM"), (fem, "FEM"))):
            ax = axs[row, col]
            cf = ax.tricontourf(tri, v, levels=lev, cmap="viridis", extend="max" if cap[case] else "neither")
            cf.set_edgecolor("face"); cf.set_rasterized(True)
            M.hole_patch(ax, a, b); ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
            ax.set_title(t if row == 0 else "", fontsize=8.5)
            ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
        cb = fig.colorbar(cf, ax=axs[row, :2], fraction=0.035, pad=0.02, shrink=0.9)
        cb.set_label(r"$\sigma_{yy}$ [MPa]"); cb.set_ticks(lev[::5].round(0))
        cb.set_ticklabels([f"{v:.0f}" for v in lev[::5]])
        m = float(np.percentile(np.abs(d), 99.0))
        out[case]["diff_scale_p99_MPa"] = m
        ax = axs[row, 2]
        cd = ax.tricontourf(tri, np.clip(d, -m, m), levels=np.linspace(-m, m, 41), cmap="RdBu_r", extend="both")
        cd.set_edgecolor("face"); cd.set_rasterized(True)
        M.hole_patch(ax, a, b); ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
        ax.set_title("DEM $-$ FEM" if row == 0 else "", fontsize=8.5)
        ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
        cb2 = fig.colorbar(cd, ax=ax, fraction=0.046, pad=0.04); cb2.set_label(r"$\Delta\sigma_{yy}$ [MPa]")
        tk = np.linspace(-0.9 * m, 0.9 * m, 5)          # explicit ticks inside the range: no duplicated end labels
        cb2.set_ticks(tk); cb2.set_ticklabels([f"{v:.2f}" for v in tk]); cb2.minorticks_off()
        axs[row, 0].text(-0.42, 0.5, title, rotation=90, transform=axs[row, 0].transAxes,
                         va="center", ha="center", fontsize=8.5, fontweight="bold")
    M.save(fig, name)
    return out


if __name__ == "__main__":
    o = draw(M.CASES[1:3], "fig_maps_syy_ellipses", 4.8)
    print(json.dumps(o, indent=1))
