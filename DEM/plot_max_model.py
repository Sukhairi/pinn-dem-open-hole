"""Compare DEM and PINN across the shared 16-architecture stage-1 grid.

Both grids were run at a deliberately matched budget: DEM 1458 quadrature points
(27x27x2 panels) + 600 edge points, PINN 1500 collocation points + 600 boundary
points, and 2500 Adam + 8000 L-BFGS on both sides. The maximum architecture,
L7_W128 with 99714 parameters, is the argmin of the stress error on BOTH sides,
so it is the natural head-to-head model.

Figures written to figures_dem/:
    dem_20_maks_vs_pinn.png   three panels, error and cost against capacity
    dem_21_maks_batang.png    head-to-head bar chart at L7_W128
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures_dem")

C_DEM = "#1a3fd6"      # blue, validated against #d81b1b for CVD separation
C_PINN = "#d81b1b"     # red
INK = "#1c1b18"
MUTED = "#6b6a63"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

SCF_FEM = 3.2401
MAXJOB = "s1_L7_W128"


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d.get("stage") == "arch":
            out[d["job_id"]] = d
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="both", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def panel(ax, n, yd, yp, ylabel, title, logy=True):
    o = np.argsort(n)
    ax.plot(n[o], yd[o], "-o", color=C_DEM, lw=2.0, ms=5.5, zorder=3,
            label="DEM", mec=SURFACE, mew=1.2)
    ax.plot(n[o], yp[o], "--s", color=C_PINN, lw=2.0, ms=5.5, zorder=3,
            label="PINN", mec=SURFACE, mew=1.2)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Network parameter count", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=10, color=INK)
    ax.set_title(title, fontsize=11, color=INK, fontweight="bold")
    style(ax)
    return o


def mark_max(ax, x, yd, yp, fmt="{:.4f}"):
    """Direct-label the maximum architecture only, never every point.

    The two values can be almost identical, so the labels are separated
    vertically rather than stacked on the same baseline.
    """
    for y, c, dy, va in ((yd, C_DEM, -12, "top"), (yp, C_PINN, 12, "bottom")):
        ax.plot([x], [y], "o", ms=11, mfc="none", mec=c, mew=2.0, zorder=4)
        ax.annotate(fmt.format(y), (x, y), xytext=(10, dy),
                    textcoords="offset points", ha="left", va=va,
                    fontsize=9, color=c, fontweight="bold", zorder=5)


def main():
    P = load(os.path.join(HERE, "..", "results", "runs", "s1_*.json"))
    if not P:
        P = load("/mnt/user-data/uploads/PINN_PlateHole/results/runs/s1_*.json")
    D = load(os.path.join(HERE, "results_A_matched", "runs", "s1_*.json"))
    if not D:
        D = load(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "results_A_matched", "runs", "s1_*.json"))

    keys = sorted(set(P) & set(D), key=lambda k: P[k]["n_params"])
    n = np.array([P[k]["n_params"] for k in keys], float)
    du = np.array([100 * D[k]["e_u_fem"] for k in keys])
    ds = np.array([100 * D[k]["e_syy_fem"] for k in keys])
    dt = np.array([D[k]["wall_time"] for k in keys])
    pu = np.array([100 * P[k]["e_u_fem"] for k in keys])
    ps = np.array([100 * P[k]["e_syy_fem"] for k in keys])
    pt = np.array([P[k]["wall_time"] for k in keys])
    xmax = float(P[MAXJOB]["n_params"])
    i = keys.index(MAXJOB)

    # ---- figure 1: three panels, one measure per axis, never a dual axis ----
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))
    fig.patch.set_facecolor(SURFACE)

    panel(ax[0], n, du, pu, "Relative $L_2$ error in $u_x$ vs FEM (%)",
          "Displacement error")
    mark_max(ax[0], xmax, du[i], pu[i])

    panel(ax[1], n, ds, ps, r"Relative $L_2$ error in $\sigma_{yy}$ vs FEM (%)",
          "Stress error")
    mark_max(ax[1], xmax, ds[i], ps[i])

    panel(ax[2], n, dt, pt, "Training time (s)", "Computational cost")
    mark_max(ax[2], xmax, dt[i], pt[i], fmt="{:.0f} s")

    # room to the right of the last point so the direct labels never sit on a curve
    for a in ax:
        a.axvline(xmax, color=MUTED, lw=0.9, ls=":", zorder=1)
        a.set_xlim(n.min() / 1.6, n.max() * 4.0)
    ax[0].legend(frameon=False, fontsize=10, loc="upper right")

    fig.suptitle("DEM vs PINN over 16 architectures, point and iteration budgets "
                 "matched\ncircles mark the maximum model L7_W128 "
                 "(99,714 parameters)",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    f1 = os.path.join(FIG, "dem_20_maks_vs_pinn.png")
    fig.savefig(f1, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    # ---- figure 2: head to head at the maximum architecture ----
    labels = [r"$u_x$ vs FEM (%)", r"$u_y$ vs FEM (%)",
              r"$\sigma_{yy}$ vs FEM (%)", "SCF deviation\nvs FEM (%)",
              "Training time (s)"]
    dv = [du[i], 100 * D[MAXJOB]["e_v_fem"], ds[i],
          100 * abs(D[MAXJOB]["scf_dem"] - SCF_FEM) / SCF_FEM, dt[i]]
    pv = [pu[i], 100 * P[MAXJOB]["e_v_fem"], ps[i],
          100 * abs(P[MAXJOB]["scf_pinn"] - SCF_FEM) / SCF_FEM, pt[i]]

    fig, axs = plt.subplots(1, 5, figsize=(16.5, 4.0))
    fig.patch.set_facecolor(SURFACE)
    for a, lab, a_d, a_p in zip(axs, labels, dv, pv):
        bars = a.bar([0, 1], [a_d, a_p], width=0.62,
                     color=[C_DEM, C_PINN], zorder=3,
                     edgecolor=SURFACE, linewidth=2.0)
        for b, v in zip(bars, (a_d, a_p)):
            txt = f"{v:.0f}" if v > 100 else f"{v:.4f}"
            a.annotate(txt, (b.get_x() + b.get_width() / 2, v),
                       xytext=(0, 4), textcoords="offset points",
                       ha="center", fontsize=9.5, color=INK,
                       fontweight="bold")
        a.set_xticks([0, 1])
        a.set_xticklabels(["DEM", "PINN"], fontsize=10, color=INK)
        a.set_title(lab, fontsize=10.5, color=INK)
        a.set_ylim(0, max(a_d, a_p) * 1.28)
        style(a)
        a.grid(axis="x", visible=False)

    fig.suptitle("Maximum model L7_W128 (99,714 parameters), "
                 "identical budget: head-to-head",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    f2 = os.path.join(FIG, "dem_21_maks_batang.png")
    fig.savefig(f2, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    print(f"[maks] {f1}")
    print(f"[maks] {f2}")


if __name__ == "__main__":
    main()
