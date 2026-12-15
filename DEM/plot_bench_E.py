"""Figures for ablation E, CPU vs GPU, measured on the user's RTX 4060 Laptop.

The finding that organises every panel: at the problem sizes this study works
at, the GPU is LATENCY-bound, not throughput-bound. The proof is panel 3 —
multiplying the quadrature by 8.8x changes the GPU time per iteration by 0 to
5 percent in float32, while the CPU time rises 3 to 7x. A device doing real
arithmetic cannot be indifferent to an 8.8x increase in arithmetic.

Architecture is an ORDERED quantity (3330 < 16962 < 99714 parameters), so it is
encoded with a single-hue light-to-dark ramp rather than categorical hues.
Device in panel 3 is categorical, so it gets the validated two-hue pair.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.environ.get("BENCH_FIG", HERE)

# Architecture is ordered, so it is a SEQUENTIAL encoding: one hue, light to
# dark, checked for lightness monotonicity (0.66 -> 0.50 -> 0.34) rather than
# against the categorical separation floor, which does not apply to a ramp.
# Because three ramp steps in one hue are close by construction, identity never
# rests on colour: every line also carries its own marker shape and a direct
# label at its right end.
RAMP = ["#6d93ee", "#1a3fd6", "#08199c"]     # sequential: small -> large net
MARKS = ["o", "s", "^"]
C_CPU, C_GPU = "#1a3fd6", "#d81b1b"          # categorical pair, CVD-validated
INK, MUTED, GRID, SURFACE = "#1c1b18", "#6b6a63", "#e1e0d9", "#fcfcfb"

ARCHS = [(3330, "4x32"), (16962, "5x64"), (99714, "7x128")]
NDOM = [1458, 3042, 12800]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="both", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("t_adam", "t_lbfgs", "t_total", "adam_it_per_s",
                  "lbfgs_it_per_s", "Pi_final", "e_syy_fem"):
            if k in r and r[k] != "":
                r[k] = float(r[k])
        for k in ("n_params", "n_dom", "num_threads"):
            if k in r and r[k] != "":
                r[k] = int(r[k])
    return rows


def pick(rows, dev, dt, npar, nd):
    for r in rows:
        if (r["device"] == dev and r["dtype"] == dt
                and r["n_params"] == npar and r["n_dom"] == nd):
            return r
    raise KeyError((dev, dt, npar, nd))


def main():
    rows = load(os.path.join(HERE, "hasil_bench_E.csv"))
    th = load(os.path.join(HERE, "hasil_bench_E_threads.csv"))
    info = json.load(open(os.path.join(HERE, "hasil_bench_E_mesin.json")))

    fig, ax = plt.subplots(1, 3, figsize=(17.4, 5.0))
    fig.patch.set_facecolor(SURFACE)

    # --- panels 1 and 2: speed-up, one per dtype -----------------------
    for a, dt in zip(ax[:2], ("float64", "float32")):
        for (npar, name), col, mk in zip(ARCHS, RAMP, MARKS):
            sp = [pick(rows, "cpu", dt, npar, nd)["t_total"]
                  / pick(rows, "cuda", dt, npar, nd)["t_total"] for nd in NDOM]
            a.plot(NDOM, sp, "-", marker=mk, color=col, lw=2.0, ms=6.5,
                   zorder=3, mec=SURFACE, mew=1.2,
                   label=f"{name} ({npar:,} params)")
            a.annotate(f"{name}  {sp[-1]:.1f}x", (NDOM[-1], sp[-1]),
                       xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=8.5, color=col,
                       fontweight="bold")
        a.axhline(1.0, color=MUTED, ls=":", lw=1.2, zorder=2)
        a.annotate("break-even", (NDOM[0], 1.0), xytext=(2, 5),
                   textcoords="offset points", fontsize=8.5, color=MUTED)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(1100, 6.0e4)
        a.set_xlabel("Number of domain points", fontsize=10, color=INK)
        a.set_ylabel("GPU speed-up over CPU", fontsize=10, color=INK)
        a.set_title(f"Speed-up, {dt}", fontsize=11.5, color=INK,
                    fontweight="bold")
        style(a)
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")

    # --- panel 3: the evidence for latency-bound ------------------------
    a = ax[2]
    for (npar, name), col, mk in zip(ARCHS, RAMP, MARKS):
        ms = [1000 * pick(rows, "cuda", "float32", npar, nd)["t_adam"] / 500
              for nd in NDOM]
        a.plot(NDOM, ms, "-", marker=mk, color=C_GPU, lw=2.0, ms=6.5, zorder=3,
               mec=SURFACE, mew=1.2,
               label="GPU, float32" if npar == ARCHS[0][0] else None)
        a.annotate(name, (NDOM[-1], ms[-1]), xytext=(8, 0),
                   textcoords="offset points", va="center", fontsize=8.5,
                   color=C_GPU)
        ms = [1000 * pick(rows, "cpu", "float32", npar, nd)["t_adam"] / 500
              for nd in NDOM]
        a.plot(NDOM, ms, "--", marker=mk, color=C_CPU, lw=2.0, ms=6.0,
               zorder=3, mec=SURFACE, mew=1.2,
               label="CPU, float32" if npar == ARCHS[0][0] else None)
        a.annotate(name, (NDOM[-1], ms[-1]), xytext=(8, 0),
                   textcoords="offset points", va="center", fontsize=8.5,
                   color=C_CPU)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1100, 4.5e4)
    a.set_xlabel("Number of domain points", fontsize=10, color=INK)
    a.set_ylabel("ms per Adam iteration", fontsize=10, color=INK)
    a.set_title("Evidence the GPU is latency bound, not throughput bound",
                fontsize=11.5, color=INK, fontweight="bold")
    a.legend(frameon=False, fontsize=9, loc="upper left")
    style(a)

    fig.suptitle(f"Axis E: {info['gpu']} (capability "
                 f"{info['capability'][0]}.{info['capability'][1]}) against CPU "
                 f"{info['num_threads']} threads, WSL2, 500 Adam + 500 L-BFGS",
                 fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p1 = os.path.join(OUTDIR, "dem_40_cpu_vs_gpu.png")
    fig.savefig(p1, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    # --- thread sweep, its own figure: different question, different axis
    fig, a = plt.subplots(figsize=(7.2, 4.8))
    fig.patch.set_facecolor(SURFACE)
    n = [r["num_threads"] for r in th]
    t = [r["t_total"] for r in th]
    sp = [t[0] / x for x in t]
    a.plot(n, sp, "-o", color=C_CPU, lw=2.2, ms=7, zorder=3, mec=SURFACE,
           mew=1.4, label="measured")
    a.plot(n, n, ":", color=MUTED, lw=1.4, zorder=2, label="ideal linear")
    for xi, yi in zip(n, sp):
        a.annotate(f"{yi:.2f}x", (xi, yi), xytext=(0, 10),
                   textcoords="offset points", ha="center", fontsize=9,
                   color=C_CPU, fontweight="bold")
    a.set_xticks(n)
    a.set_xlabel("Number of CPU threads", fontsize=10, color=INK)
    a.set_ylabel("Speed-up over 1 thread", fontsize=10, color=INK)
    a.set_title("CPU thread sweep, 5x64, 3,042 points, float64",
                fontsize=11.5, color=INK, fontweight="bold")
    a.legend(frameon=False, fontsize=9.5, loc="upper left")
    style(a)
    fig.tight_layout()
    p2 = os.path.join(OUTDIR, "dem_41_thread_cpu.png")
    fig.savefig(p2, dpi=170, facecolor=SURFACE)
    plt.close(fig)

    print(f"[E] {p1}")
    print(f"[E] {p2}")


if __name__ == "__main__":
    main()
