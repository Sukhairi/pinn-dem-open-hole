"""Compare the model each ablation pipeline actually selected as optimal.

Both pipelines applied the SAME selection rule: the cheapest architecture whose
stress error is within 15 percent of the best in the grid (parsimony, tol 0.15).
They landed on different architectures, and that difference is itself a result:

    DEM  -> L4_W32, 3330 parameters
    PINN -> L5_W64, 16962 parameters

Figures written to figures_dem/:
    dem_22_pareto.png          cost-accuracy trade-off over the stage-1 grid
    dem_23_optimal_batang.png  the production models head to head

The third bar in dem_23 is an equal-capacity control: DEM at PINN's own
architecture (5x64) and PINN's own point and iteration budget. It separates the
method effect from the capacity effect, which the two optima confound.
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

C_DEM = "#1a3fd6"      # DEM, pipeline optimum
C_CTRL = "#0a7a34"     # DEM, equal-capacity control
C_PINN = "#d81b1b"     # PINN, pipeline optimum
INK = "#1c1b18"
MUTED = "#6b6a63"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

SCF_FEM = 3.2401
PICK_DEM, PICK_PINN = "s1_L4_W32", "s1_L5_W64"


def load(*patterns):
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            d = json.load(open(f))
            if d.get("stage") == "arch":
                out[d["job_id"]] = d
        if out:
            break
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


def _first(*paths):
    """First path that exists, so the script runs both locally and in a sandbox."""
    for q in paths:
        if os.path.exists(q):
            return q
    raise FileNotFoundError(paths[0])


def pareto(ax, td, yd, tp, yp, id_, ip, ylabel, title, offs=None):
    """offs: per-series (dx, dy, ha) for the two callout labels, so a label is
    never dropped on top of a neighbouring point."""
    offs = offs or [(0, 15, "center"), (0, 15, "center")]
    ax.scatter(td, yd, s=42, color=C_DEM, zorder=3, label="DEM",
               edgecolor=SURFACE, linewidth=1.1)
    ax.scatter(tp, yp, s=42, color=C_PINN, marker="s", zorder=3, label="PINN",
               edgecolor=SURFACE, linewidth=1.1)
    for (t, y, c, lab), (dx, dy, ha) in zip(
            ((td[id_], yd[id_], C_DEM, "L4_W32"),
             (tp[ip], yp[ip], C_PINN, "L5_W64")), offs):
        ax.plot([t], [y], "o", ms=15, mfc="none", mec=c, mew=2.2, zorder=4)
        ax.annotate(lab, (t, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="bottom" if dy > 0 else "top", fontsize=9,
                    color=c, fontweight="bold", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training time (s)", fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=10, color=INK)
    ax.set_title(title, fontsize=11, color=INK, fontweight="bold")
    style(ax)


def main():
    P = load(os.path.join(HERE, "..", "results", "runs", "s1_*.json"),
             "/mnt/user-data/uploads/PINN_PlateHole/results/runs/s1_*.json")
    D = load(os.path.join(HERE, "results_A_matched", "runs", "s1_*.json"),
             __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "results_A_matched", "runs", "s1_*.json"))
    keys = sorted(set(P) & set(D), key=lambda k: P[k]["n_params"])
    id_, ip = keys.index(PICK_DEM), keys.index(PICK_PINN)

    td = np.array([D[k]["wall_time"] for k in keys])
    tp = np.array([P[k]["wall_time"] for k in keys])
    sd = np.array([100 * D[k]["e_syy_fem"] for k in keys])
    sp = np.array([100 * P[k]["e_syy_fem"] for k in keys])
    ud = np.array([100 * D[k]["e_u_fem"] for k in keys])
    up = np.array([100 * P[k]["e_u_fem"] for k in keys])

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.patch.set_facecolor(SURFACE)
    pareto(ax[0], td, sd, tp, sp, id_, ip,
           r"Relative $L_2$ error in $\sigma_{yy}$ vs FEM (%)",
           "Stress against cost")
    pareto(ax[1], td, ud, tp, up, id_, ip,
           r"Relative $L_2$ error in $u_x$ vs FEM (%)",
           "Displacement against cost",
           offs=[(0, 16, "center"), (-18, -6, "right")])
    ax[0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.suptitle("Cost against accuracy, 16 architectures at an identical "
                 "budget\ncircles mark the architecture chosen by the "
                 "parsimony rule for each method",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    f1 = os.path.join(FIG, "dem_22_pareto.png")
    fig.savefig(f1, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    # ---- production models, PINN's own point and iteration budget ----
    d = json.load(open(_first(
        os.path.join(FIG, "dem_net_L4_W32.json"),
        os.path.join(HERE, "..", "DEM_opt", "figures_dem", "dem_net.json"))))
    n = json.load(open(os.path.join(FIG, "dem_net.json")))
    p = json.load(open(_first(
        os.path.join(HERE, "..", "results", "runs", "s3_produksi.json"),
        "/mnt/user-data/uploads/PINN_PlateHole/results/runs/s3_produksi.json")))

    names = ["DEM optimum\n4x32, 3,330 params",
             "DEM control\n5x64, 16,962 params",
             "PINN optimum\n5x64, 16,962 params"]
    cols = [C_DEM, C_CTRL, C_PINN]
    panels = [
        (r"$e_{u_x}$ vs FEM (%)",
         [100 * d["e_u_fem"], 100 * n["e_u_fem"], 100 * p["e_u_fem"]], "{:.4f}"),
        (r"$e_{u_y}$ vs FEM (%)",
         [100 * d["e_v_fem"], 100 * n["e_v_fem"], 100 * p["e_v_fem"]], "{:.4f}"),
        (r"$e_{\sigma_{yy}}$ vs FEM (%)",
         [100 * d["e_syy_fem"], 100 * n["e_syy_fem"], 100 * p["e_syy_fem"]],
         "{:.4f}"),
        ("SCF deviation vs FEM (%)",
         [100 * abs(d["scf_dem"] - SCF_FEM) / SCF_FEM,
          100 * abs(n["scf_dem"] - SCF_FEM) / SCF_FEM,
          100 * abs(p["scf_pinn"] - SCF_FEM) / SCF_FEM], "{:.4f}"),
        ("Training time (s)",
         [d["wall_time"], n["wall_time"], p["wall_time"]], "{:.0f}"),
    ]

    fig, axs = plt.subplots(1, 5, figsize=(17.2, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for a, (lab, vals, fmt) in zip(axs, panels):
        bars = a.bar([0, 1, 2], vals, width=0.66, color=cols, zorder=3,
                     edgecolor=SURFACE, linewidth=2.0)
        for b, v in zip(bars, vals):
            a.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                       xytext=(0, 4), textcoords="offset points", ha="center",
                       fontsize=9, color=INK, fontweight="bold")
        a.set_xticks([0, 1, 2])
        a.set_xticklabels(["DEM\nopt", "DEM\nctrl", "PINN\nopt"],
                          fontsize=9, color=INK)
        a.set_title(lab, fontsize=10.5, color=INK)
        a.set_ylim(0, max(vals) * 1.3)
        style(a)
        a.grid(axis="x", visible=False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(handles, names, frameon=False, fontsize=9.5, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Production models at the PINN point and iteration budget "
                 "(3,042 vs 3,000 domain points, 1,250 edge points, "
                 "4,000 Adam + 12,000 L-BFGS)",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    f2 = os.path.join(FIG, "dem_23_optimal_batang.png")
    fig.savefig(f2, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    print(f"[opt] {f1}")
    print(f"[opt] {f2}")


if __name__ == "__main__":
    main()
