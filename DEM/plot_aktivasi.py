"""Figures for ablation D, the activation axis on the energy formulation.

Two panels, because the axis has two separate questions and they must not be
mixed on one scale:

    left   how accurate is the converged field, per activation
    right  is the energy it converged to REAL, i.e. how far the training
           quadrature is from a 3x finer rule on the same trained network

The right panel is the one that carries the argument. An activation can drive
the training energy arbitrarily low and still solve nothing, if the field it
builds is invisible to the quadrature rule. Reporting only the left panel would
rank SIREN by a number that does not exist.

Colour encodes the smoothness class of the activation, which is the property the
axis is about. Identity is never colour-alone: every bar is labelled.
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
RES = os.path.join(HERE, "results_D_matched", "runs")

C_SMOOTH = "#1a3fd6"    # C-inf
C_C1 = "#0a7a34"        # C1
C_C0 = "#d81b1b"        # C0
CLS_COLOR = {"C-inf": C_SMOOTH, "C1": C_C1, "C0": C_C0}
INK, MUTED, GRID, SURFACE = "#1c1b18", "#6b6a63", "#e1e0d9", "#fcfcfb"

ORDER = ["gelu", "silu", "sin", "adaptive_tanh", "tanh", "softplus",
         "relu", "siren", "relu2"]
SCF_FEM = 3.2401


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="both", axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def best_per_act(rows, key, absolute=False):
    """Best optimizer per activation, by the given key, NaN runs excluded."""
    out = {}
    for a in ORDER:
        sub = [r for r in rows if r["act"] == a and np.isfinite(r[key])]
        if not sub:
            out[a] = (float("nan"), "-", rows[0]["kelas"])
            continue
        f = (lambda r: abs(r[key])) if absolute else (lambda r: r[key])
        b = min(sub, key=f)
        out[a] = (f(b), b["optimizer"], b["kelas"])
    return out


def hbar(ax, labels, vals, colors, fmt, title, xlabel, ref=None,
         ref_label=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.62, color=colors, zorder=3,
            edgecolor=SURFACE, linewidth=2.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    ax.set_xscale("log")
    for yi, v in zip(y, vals):
        if not np.isfinite(v):
            ax.annotate("diverged (NaN)", (ax.get_xlim()[0], yi),
                        xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=C_C0,
                        fontweight="bold", zorder=5)
            continue
        ax.annotate(fmt.format(v), (v, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=INK, fontweight="bold", zorder=5)
    if ref is not None:
        ax.axvline(ref, color=MUTED, ls=":", lw=1.2, zorder=2)
        ax.annotate(ref_label, (ref, y[0] + 0.55), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=8.5, color=MUTED)
    ax.set_xlabel(xlabel, fontsize=10, color=INK)
    ax.set_title(title, fontsize=11.5, color=INK, fontweight="bold")
    style(ax)


def main():
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "*.json")))]
    rows = [r for r in rows if r["stage"] == "act"]
    if not rows:
        raise SystemExit(f"belum ada hasil tahap 1 di {RES}")

    err = best_per_act(rows, "e_syy_fem")
    gap = best_per_act(rows, "Pi_selisih", absolute=True)

    labels = [f"{a}  ({err[a][2]})" for a in ORDER]
    colors = [CLS_COLOR[err[a][2]] for a in ORDER]

    fig, ax = plt.subplots(1, 2, figsize=(14.6, 5.4))
    fig.patch.set_facecolor(SURFACE)

    hbar(ax[0], labels, [100 * err[a][0] for a in ORDER], colors,
         "{:.4g}", r"Stress accuracy, best optimizer per activation",
         r"Relative $L_2$ error in $\sigma_{yy}$ vs FEM (%), log scale",
         ref=100 * min(v[0] for v in err.values()),
         ref_label="best in grid")

    hbar(ax[1], labels, [max(gap[a][0], 1e-16) for a in ORDER], colors,
         "{:.2g}", "Quadrature gap on the same network",
         r"$|\hat\Pi_{\rm fine} - \hat\Pi_{\rm train}|$, log scale",
         ref=1e-9, ref_label="double-precision noise floor")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in (C_SMOOTH, C_C1, C_C0)]
    fig.legend(handles,
               ["$C^\\infty$, second derivative exists",
                "$C^1$, second derivative piecewise constant",
                "$C^0$, second derivative zero almost everywhere"],
               frameon=False, fontsize=9.5, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Activation axis for the energy formulation, 5x64, matched "
                 "quadrature budget (1,458 domain points, 600 edge points)",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, "dem_30_aktivasi.png")
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"[akt] {path}")

    # ---- second figure: is the reported energy trustworthy at all ----
    fig, a2 = plt.subplots(figsize=(8.4, 5.6))
    fig.patch.set_facecolor(SURFACE)
    good = [r for r in rows if np.isfinite(r["Pi_selisih"])]
    x = np.array([abs(r["Pi_selisih"]) for r in good])
    y = np.array([100 * r["e_syy_fem"] for r in good])
    c = [CLS_COLOR[r["kelas"]] for r in good]
    a2.scatter(np.maximum(x, 1e-16), y, s=58, color=c, zorder=3,
               edgecolor=SURFACE, linewidth=1.2)
    for r, xi, yi in zip(good, np.maximum(x, 1e-16), y):
        if xi > 1e-6 or yi > 1.0:
            a2.annotate(r["act"], (xi, yi), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=CLS_COLOR[r["kelas"]], fontweight="bold")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.axvline(1e-9, color=MUTED, ls=":", lw=1.2, zorder=2)
    a2.set_xlabel(r"Quadrature gap $|\hat\Pi_{\rm fine} - \hat\Pi_{\rm train}|$",
                  fontsize=10, color=INK)
    a2.set_ylabel(r"Relative $L_2$ error in $\sigma_{yy}$ vs FEM (%)",
                  fontsize=10, color=INK)
    a2.set_title("A dishonest training energy always comes with a large error",
                 fontsize=11.5, color=INK, fontweight="bold")
    style(a2)
    a2.grid(True, which="both", axis="y", color=GRID, lw=0.7, zorder=0)
    fig.tight_layout()
    path2 = os.path.join(FIG, "dem_31_celah_kuadratur.png")
    fig.savefig(path2, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"[akt] {path2}")


if __name__ == "__main__":
    main()
