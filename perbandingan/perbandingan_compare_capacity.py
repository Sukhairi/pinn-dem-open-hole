"""Compile and compare the stage-1 capacity (architecture) ablation across all
three neural methods: DEM, PINN, VPINN.

Reads the single unified table that already collects every method's runs,
``perbandingan/keluaran/hasil_gabungan.csv`` (built by kumpul_hasil.py), and
selects axis == "capacity": the 4 depths x 4 widths = 16-cell grid that each
method ran under its own matched protocol (same architecture sweep, same
reference mesh, same FEM/Kirsch scoring).

Outputs, in perbandingan/keluaran/:

    tabel_capacity_3metode.csv     one row per (method, layers, neurons) cell,
                                    48 rows total, the compiled comparison table
    fig_capacity_scf_waktu.png     2 rows (predicted SCF, wall time) x 3
                                    columns (DEM, PINN, VPINN), one shared
                                    colour scale per row so the three methods
                                    are directly comparable by eye

Usage:  python perbandingan_compare_capacity.py
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(HERE, "keluaran", "hasil_gabungan.csv")
OUT_CSV = os.path.join(HERE, "keluaran", "tabel_capacity_3metode.csv")
OUT_FIG = os.path.join(HERE, "keluaran", "fig_capacity_scf_waktu.png")

METHODS = ["DEM", "PINN", "VPINN"]
DEPTHS = [4, 5, 6, 7]
WIDTHS = [16, 32, 64, 128]
SCF_FEM = 3.2401   # reference SCF from the FEM/Kirsch solution (see seleksi_model.py)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"

_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
         "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
         "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", _BLUE)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 120, "savefig.dpi": 200,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
})


def load_capacity():
    rows = list(csv.DictReader(open(IN_CSV)))
    by = {}
    for r in rows:
        if r["axis"] != "capacity" or r["method"] not in METHODS:
            continue
        key = (r["method"], int(r["layers"]), int(r["neurons"]))
        by[key] = r
    return by


def grid(by, method, field, cast=float):
    M = np.full((len(DEPTHS), len(WIDTHS)), np.nan)
    for i, d in enumerate(DEPTHS):
        for j, w in enumerate(WIDTHS):
            r = by.get((method, d, w))
            if r is not None and r.get(field):
                M[i, j] = cast(r[field])
    return M


def write_table(by):
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = ["method", "layers", "neurons", "n_params", "scf", "dev_scf_pct",
             "e_syy_pct", "e_ux_pct", "wall_time_s"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for m in METHODS:
            for d in DEPTHS:
                for wd in WIDTHS:
                    r = by.get((m, d, wd))
                    if r is None:
                        continue
                    scf = float(r["scf"]) if r["scf"] else float("nan")
                    e_syy = float(r["e_syy"]) * 100 if r["e_syy"] else float("nan")
                    e_ux = float(r["e_ux"]) * 100 if r["e_ux"] else float("nan")
                    dev = 100 * abs(scf - SCF_FEM) / SCF_FEM
                    w.writerow([m, d, wd, r.get("n_params", ""), f"{scf:.4f}",
                               f"{dev:.3f}", f"{e_syy:.4f}", f"{e_ux:.4f}",
                               f"{float(r['wall_time']):.1f}"])
    print(f"[compare] wrote {OUT_CSV}")


def panel_scf(fig, ax, M, vmin, vmax, title):
    im = ax.imshow(M, cmap=CMAP_SEQ, aspect="auto", origin="upper",
                   vmin=vmin, vmax=vmax)
    _annotate(ax, M, im, vmin, vmax, fmt="{:.3f}")
    ax.set_title(title, fontweight="bold", color=INK)
    return im


def panel_time(fig, ax, M, vmin, vmax, title):
    im = ax.imshow(M, cmap=CMAP_SEQ, aspect="auto", origin="upper",
                   norm=LogNorm(vmin=vmin, vmax=vmax))
    _annotate(ax, M, im, vmin, vmax, fmt="{:.0f}", log=True)
    ax.set_title(title, fontweight="bold", color=INK)
    return im


def _annotate(ax, M, im, vmin, vmax, fmt, log=False):
    ax.set_xticks(range(len(WIDTHS)), [str(w) for w in WIDTHS])
    ax.set_yticks(range(len(DEPTHS)), [str(d) for d in DEPTHS])
    for i in range(len(DEPTHS)):
        for j in range(len(WIDTHS)):
            v = M[i, j]
            if np.isnan(v):
                continue
            frac = (np.log10(v / vmin) / np.log10(vmax / vmin) if log
                    else (v - vmin) / max(vmax - vmin, 1e-12))
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if frac > 0.55 else INK)


def main():
    by = load_capacity()
    write_table(by)

    scf_all = {m: grid(by, m, "scf") for m in METHODS}
    wt_all = {m: grid(by, m, "wall_time") for m in METHODS}

    scf_vmin = min(np.nanmin(v) for v in scf_all.values())
    scf_vmax = max(np.nanmax(v) for v in scf_all.values())
    wt_vmin = min(np.nanmin(v) for v in wt_all.values())
    wt_vmax = max(np.nanmax(v) for v in wt_all.values())

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    last_scf_im = last_wt_im = None
    for col, m in enumerate(METHODS):
        last_scf_im = panel_scf(fig, axes[0, col], scf_all[m], scf_vmin, scf_vmax,
                                f"{m}: predicted SCF")
        last_wt_im = panel_time(fig, axes[1, col], wt_all[m], wt_vmin, wt_vmax,
                                f"{m}: training wall time (s)")
        axes[1, col].set_xlabel("Neurons per layer")
        if col == 0:
            axes[0, col].set_ylabel("Hidden layers")
            axes[1, col].set_ylabel("Hidden layers")

    cb1 = fig.colorbar(last_scf_im, ax=axes[0, :].tolist(), fraction=0.025, pad=0.015)
    cb1.set_label(r"predicted SCF ($\sigma_{yy}^{max}/\sigma_0$), "
                  f"FEM reference = {SCF_FEM:g}", color=INK_2, fontsize=8)
    cb1.outline.set_edgecolor(AXIS)

    cb2 = fig.colorbar(last_wt_im, ax=axes[1, :].tolist(), fraction=0.025, pad=0.015)
    cb2.set_label("training wall time (s), log scale", color=INK_2, fontsize=8)
    cb2.outline.set_edgecolor(AXIS)

    fig.suptitle("Stage 1 capacity ablation compared across methods: "
                 "DEM vs PINN vs VPINN (4x4 depth x width grid, matched budget "
                 "and reference mesh; one shared colour scale per row)",
                 fontweight="bold", color=INK, fontsize=12.5)
    fig.savefig(OUT_FIG, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"[compare] wrote {OUT_FIG}")

    for m in METHODS:
        s, w = scf_all[m], wt_all[m]
        i, j = np.unravel_index(np.nanargmin(np.abs(s - SCF_FEM)), s.shape)
        print(f"[compare] {m:6s} closest SCF to FEM: L{DEPTHS[i]}_W{WIDTHS[j]} "
              f"scf={s[i, j]:.4f} (dev {100*abs(s[i,j]-SCF_FEM)/SCF_FEM:.3f}%) "
              f"wall={w[i, j]:.0f}s   |   cheapest cell: L{DEPTHS[0]}_W{WIDTHS[0]} "
              f"wall={w[0,0]:.0f}s   most expensive: L{DEPTHS[-1]}_W{WIDTHS[-1]} "
              f"wall={w[-1,-1]:.0f}s")


if __name__ == "__main__":
    main()
