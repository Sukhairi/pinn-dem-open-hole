"""Figures and markdown report for the DEM ablation study.

Reads results_A/runs and results_B/runs, both written by the runners in this
folder, and produces in figures_dem/:

    abl_01_arsitektur.png    stage 1: error and cost over the depth x width grid
    abl_02_A_loss_opt.png    stage 2 of Ablation A: energy functional x optimizer
    abl_03_B_bc_opt.png      stage 2 of Ablation B: BC enforcement x optimizer
    abl_04_konvergensi.png   objective histories for both stage 2 sets

and, in this folder, LAPORAN_Ablation_DEM.md with the tables behind them.

Everything is local: no import and no path outside this folder.

Usage
-----
    python report_dem.py
    python report_dem.py --cmap turbo
"""

import argparse
import glob
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures_dem")
REPORT = os.path.join(HERE, "LAPORAN_Ablation_DEM.md")  # diperbarui oleh main()

# palette: the three optimizer hues are the validated categorical slots 1-3
C_OPT = {"adam": "#2a78d6", "lbfgs": "#eb6834", "adam_lbfgs": "#1baf7a"}
LS_OPT = {"adam": "-", "lbfgs": "--", "adam_lbfgs": ":"}
MK_OPT = {"adam": "o", "lbfgs": "s", "adam_lbfgs": "^"}
OPT_LAB = {"adam": "Adam", "lbfgs": "L-BFGS", "adam_lbfgs": "Adam + L-BFGS"}

A_LAB = {"energy": "Energi murni",
         "energy_bc": "Energi + BC natural",
         "energy_bc_data": "Energi + BC + data"}
B_LAB = {"hard": "BC keras (ansatz)",
         "soft": "BC lemah (penalti)",
         "hard_data": "BC keras + data"}

# label di atas dipakai tabel laporan; gambar selalu memakai salinan Inggris ini
A_LAB_EN = {"energy": "Pure energy",
            "energy_bc": "Energy + natural BC",
            "energy_bc_data": "Energy + BC + data"}
B_LAB_EN = {"hard": "Hard BC (ansatz)",
            "soft": "Soft BC (penalty)",
            "hard_data": "Hard BC + data"}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
         "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
         "#0d366b"]
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", _BLUE)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 120, "savefig.dpi": 200,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "grid.color": GRID, "axes.linewidth": 0.8,
})


# ----------------------------------------------------------------------
QUAD = "full"


def load_runs(which):
    d = os.path.join(HERE, f"results_{which}_{QUAD}", "runs")
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def hist(which, jid):
    f = os.path.join(HERE, f"results_{which}_{QUAD}", "runs", f"{jid}_hist.npy")
    if not os.path.exists(f):
        return None
    h = np.load(f, allow_pickle=True)
    return np.array([(float(a), float(b)) for a, b, _ in h])


def _order(rows, field, labels):
    """Stable, meaningful row order: variant in declared order, then optimizer."""
    vo = {v: i for i, v in enumerate(labels)}
    oo = {"adam": 0, "lbfgs": 1, "adam_lbfgs": 2}
    return sorted(rows, key=lambda r: (vo.get(r[field], 99),
                                       oo.get(r["optimizer"], 99)))


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------
# Figure 1: stage 1 architecture sweep
# ----------------------------------------------------------------------
def fig_arch(s1):
    depths = sorted({r["layers"] for r in s1})
    widths = sorted({r["neurons"] for r in s1})
    by = {(r["layers"], r["neurons"]): r for r in s1}

    metrics = [
        ("e_syy_fem", r"Relative $L_2$ error in $\sigma_{yy}$ [%]", 100.0, True),
        ("e_u_fem", r"Relative $L_2$ error in $u_x$ [%]", 100.0, True),
        ("scf_dem", "Predicted SCF", 1.0, False),
        ("wall_time", "Training wall time [s]", 1.0, False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.0))
    for ax, (key, lab, scale, logk) in zip(axes, metrics):
        M = np.full((len(depths), len(widths)), np.nan)
        for i, d in enumerate(depths):
            for j, w in enumerate(widths):
                r = by.get((d, w))
                if r is not None and r.get(key) is not None:
                    M[i, j] = r[key] * scale
        data = np.log10(M) if logk else M
        im = ax.imshow(data, cmap=CMAP_SEQ, aspect="auto", origin="lower")
        ax.set_xticks(range(len(widths)), [str(w) for w in widths])
        ax.set_yticks(range(len(depths)), [str(d) for d in depths])
        ax.set_xlabel("Width (neurons per layer)")
        ax.set_ylabel("Depth (hidden layers)")
        ax.set_title(lab + ("  (colour: log scale)" if logk else ""),
                     fontweight="bold", color=INK)
        for i in range(len(depths)):
            for j in range(len(widths)):
                if np.isnan(M[i, j]):
                    continue
                v = M[i, j]
                txt = f"{v:.0f}" if key == "wall_time" else (
                    f"{v:.3f}" if key == "scf_dem" else f"{v:.2f}")
                # pick ink that survives on both ends of the ramp
                frac = ((data[i, j] - np.nanmin(data)) /
                        max(np.nanmax(data) - np.nanmin(data), 1e-12))
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                        color="white" if frac > 0.55 else INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.outline.set_edgecolor(AXIS)
        cb.set_label(("log10 " if logk else "") + lab, color=INK_2, fontsize=7.5)

    fig.suptitle("Stage 1 ablation: architecture sweep with pure energy and "
                 "Adam + L-BFGS", fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG, "abl_01_arsitektur.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[report]", path)


# ----------------------------------------------------------------------
# Figure 2 / 3: stage 2 grids
# ----------------------------------------------------------------------
def fig_stage2(s2, key_field, labels, title, fname):
    variants = [v for v in labels if any(r[key_field] == v for r in s2)]
    optims = ["adam", "lbfgs", "adam_lbfgs"]
    by = {(r[key_field], r["optimizer"]): r for r in s2}

    metrics = [("e_syy_fem", r"$\sigma_{yy}$"), ("e_u_fem", r"$u_x$"),
               ("e_v_fem", r"$u_y$")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    x = np.arange(len(variants))
    width = 0.26
    for ax, (key, sym) in zip(axes, metrics):
        for k, o in enumerate(optims):
            vals = [100 * by[(v, o)][key] if (v, o) in by else np.nan
                    for v in variants]
            ax.bar(x + (k - 1) * width, vals, width * 0.92, label=OPT_LAB[o],
                   color=C_OPT[o], edgecolor=SURFACE, linewidth=1.2)
            for xi, val in zip(x + (k - 1) * width, vals):
                if np.isfinite(val):
                    ax.text(xi, val, f"{val:.2f}", ha="center", va="bottom",
                            fontsize=6.8, color=INK_2, rotation=90)
        ax.set_yscale("log")
        ax.set_xticks(x, [labels[v] for v in variants], rotation=12, ha="right")
        ax.set_ylabel(f"Relative $L_2$ error in {sym} [%]")
        ax.set_title(f"Error in {sym}", fontweight="bold", color=INK)
        ax.grid(True, axis="y", ls=":", alpha=0.7)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left")

    fig.suptitle(title, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG, fname)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[report]", path)


# ----------------------------------------------------------------------
# Figure 4: convergence
# ----------------------------------------------------------------------
def fig_conv(a2, b2):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    for ax, rows, which, labmap, keyf, title in (
            (axes[0], a2, "A", A_LAB_EN, "loss", "Ablation A: functional x optimizer"),
            (axes[1], b2, "B", B_LAB_EN, "bc", "Ablation B: BC enforcement x optimizer")):
        for r in rows:
            h = hist(which, r["job_id"])
            if h is None or len(h) < 2:
                continue
            o = r["optimizer"]
            ax.plot(h[:, 0], h[:, 1], color=C_OPT[o], ls=LS_OPT[o], lw=1.4,
                    alpha=0.9,
                    label=f"{labmap.get(r[keyf], r[keyf])} / {OPT_LAB[o]}")
        ax.set_xlabel("Equivalent iteration")
        ax.set_ylabel("Objective functional value")
        ax.set_title(title, fontweight="bold", color=INK)
        ax.grid(True, which="both", ls=":", alpha=0.6)
        ax.legend(fontsize=6.5, ncol=1, frameon=False)
    fig.suptitle("Stage 2 convergence history", fontweight="bold", color=INK,
                 y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG, "abl_04_konvergensi.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[report]", path)


# ----------------------------------------------------------------------
def write_report(a, b):
    s1 = [r for r in a if r["stage"] == "arch"]
    a2 = [r for r in a if r["stage"] == "lossopt"]
    a3 = [r for r in a if r["stage"] == "final"]
    b2 = [r for r in b if r["stage"] == "bcopt"]
    b3 = [r for r in b if r["stage"] == "final"]
    mirrored = [r for r in b if r.get("mirrored_from")]

    L = []
    A = L.append
    A("# Studi Ablasi Deep Energy Method pada Pelat Seperempat Berlubang\n")
    A("Laporan ini dibangkitkan oleh `report_dem.py` dari isi `results_A/runs` "
      "dan `results_B/runs`. Seluruh analisis berdiri sendiri di folder `DEM`: "
      "tidak ada skrip di sini yang mengimpor atau membaca berkas di luar "
      "folder ini.\n")

    if s1:
        r0 = s1[0]
        A("## 1. Pengaturan\n")
        A(md_table(["Besaran", "Nilai"], [
            ["Kuadratur domain", f"{r0['n_rho']} x {r0['n_theta']} "
                                 f"({r0['n_quad']} titik, pemetaan polar transfinit)"],
            ["Bobot penalti", f"w_nat = {r0.get('w_nat', '-')}, "
                              f"w_dir = {r0.get('w_dir', '-')}, "
                              f"w_data = {r0.get('w_data', '-')}"],
            ["Anggaran tahap 1", f"{r0['adam_iters']} Adam + "
                                 f"{r0['lbfgs_iters']} L-BFGS, "
                                 f"batas {r0['max_seconds']} s"],
            ["Jumlah konfigurasi tahap 1", str(len(s1))],
        ]))
        A("")

        A("## 2. Tahap 1: sapuan arsitektur\n")
        A("Fungsionalnya energi murni, optimizer Adam diikuti L-BFGS, BC "
          "Dirichlet ditegakkan eksak lewat ansatz jarak.\n")
        A(md_table(
            ["Lapis", "Lebar", "Parameter", "$\\Pi$ akhir",
             "$e_{u_x}$ [%]", "$e_{u_y}$ [%]", "$e_{\\sigma_{yy}}$ [%]",
             "SCF", "Waktu [s]"],
            [[r["layers"], r["neurons"], r["n_params"], f"{r['Pi_final']:.6e}",
              f"{100 * r['e_u_fem']:.3f}", f"{100 * r['e_v_fem']:.3f}",
              f"{100 * r['e_syy_fem']:.3f}", f"{r['scf_dem']:.4f}",
              f"{r['wall_time']:.0f}"]
             for r in sorted(s1, key=lambda r: (r["layers"], r["neurons"]))]))
        A("")
        best = min(s1, key=lambda r: r["e_syy_fem"])
        A(f"Konfigurasi terbaik menurut error $\\sigma_{{yy}}$ adalah "
          f"{best['layers']} lapis dengan {best['neurons']} neuron "
          f"({best['n_params']} parameter), dengan error "
          f"{100 * best['e_syy_fem']:.3f} persen dan SCF "
          f"{best['scf_dem']:.4f}.\n")
        A("![Sapuan arsitektur](figures_dem_QUADTAG/abl_01_arsitektur.png)\n")

    if a2:
        A("## 3. Tahap 2A: isi fungsional energi x optimizer\n")
        A("Sumbu ini menguji apakah menambahkan penegakan eksplisit pada syarat "
          "batas natural, yang secara variasional redundan, membeli akurasi "
          "atau justru hanya memperlambat konvergensi.\n")
        A(md_table(
            ["Fungsional", "Optimizer", "$\\Pi$ akhir", "$e_{u_x}$ [%]",
             "$e_{u_y}$ [%]", "$e_{\\sigma_{yy}}$ [%]", "SCF", "Waktu [s]"],
            [[A_LAB.get(r["loss"], r["loss"]), OPT_LAB.get(r["optimizer"]),
              f"{r['Pi_final']:.6e}", f"{100 * r['e_u_fem']:.3f}",
              f"{100 * r['e_v_fem']:.3f}", f"{100 * r['e_syy_fem']:.3f}",
              f"{r['scf_dem']:.4f}", f"{r['wall_time']:.0f}"]
             for r in _order(a2, 'loss', A_LAB)]))
        A("")
        A("![Tahap 2A](figures_dem_QUADTAG/abl_02_A_loss_opt.png)\n")
        A("Catatan yang perlu masuk pembahasan: bobot penalti dipertahankan "
          "tetap di seluruh ablasi mengikuti konvensi studi PINN. Karena "
          "$\\Pi$ berorde $0.5$ sementara residual penalti berorde $1$, baris "
          "yang memakai penalti secara efektif menjadi pencocokan kuadrat "
          "terkecil dengan energi sebagai regularisasi, bukan minimisasi energi "
          "dengan koreksi. Itu hasil yang jujur pada bobot tetap, tetapi "
          "sebaiknya dilengkapi satu sapuan sensitivitas bobot lewat kunci "
          "`w_nat`, `w_dir`, dan `w_data` di dalam JSON pekerjaan.\n")

    if b2:
        A("## 4. Tahap 2B: penegakan syarat batas Dirichlet x optimizer\n")
        A("Fungsionalnya tetap energi potensial total murni; yang berubah "
          "adalah cara $u_x(0,y) = 0$ dan $u_y(x,0) = 0$ ditegakkan. Kolom "
          "pelanggaran simetri dilaporkan supaya baris keras dan lemah dapat "
          "dibandingkan pada dasar yang sama.\n")
        A(md_table(
            ["Penegakan BC", "Optimizer", "$\\Pi$ akhir", "Pelanggaran simetri",
             "$e_{u_x}$ [%]", "$e_{u_y}$ [%]", "$e_{\\sigma_{yy}}$ [%]", "SCF"],
            [[B_LAB.get(r["bc"], r["bc"]), OPT_LAB.get(r["optimizer"]),
              f"{r['Pi_final']:.6e}", f"{r.get('dir_violation', 0.0):.3e}",
              f"{100 * r['e_u_fem']:.3f}", f"{100 * r['e_v_fem']:.3f}",
              f"{100 * r['e_syy_fem']:.3f}", f"{r['scf_dem']:.4f}"]
             for r in _order(b2, 'bc', B_LAB)]))
        A("")
        A("![Tahap 2B](figures_dem_QUADTAG/abl_03_B_bc_opt.png)\n")
        A("Satu catatan teoretis. Tanpa penalti Dirichlet, $\\Pi$ tidak "
          "terbatas ke bawah: translasi kaku ke arah $+y$ menaikkan "
          "$W_{\\text{ext}}$ secara linear tanpa biaya pada "
          "$U_{\\text{int}}$. Penalti bersifat kuadratik dalam perpindahan "
          "sehingga jumlahnya tetap terbatas ke bawah untuk setiap bobot "
          "positif. Yang diukur baris BC lemah bukan keterbatasan itu, "
          "melainkan pengondisian minimisasinya.\n")

    if mirrored:
        A("## 5. Catatan provenans tahap 1 Ablasi B\n")
        A(f"Sebanyak {len(mirrored)} rekaman tahap 1 pada `results_B` disalin "
          "dari `results_A`, bukan dihitung ulang, dan setiap rekaman salinan "
          "membawa penanda `mirrored_from`. Alasannya baris `bc = hard` pada "
          "Ablasi B dan baris `loss = energy` pada Ablasi A adalah konfigurasi "
          "yang sama persis: ansatz, fungsional, seed, kuadratur, dan anggaran "
          "identik, sehingga perhitungan ulang hanya akan mereproduksi angka "
          "yang sama. Untuk uji silang, jalankan "
          "`python run_ablation_dem.py mirror --run-b1`.\n")

    if a3 or b3:
        A("## 6. Lari produksi\n")
        rows = []
        for r in a3 + b3:
            rows.append([r.get("ablation", "-"), r["job_id"],
                         f"{r['layers']} x {r['neurons']}",
                         f"{r['n_quad']}", f"{r['Pi_final']:.6e}",
                         f"{100 * r['e_u_fem']:.4f}",
                         f"{100 * r['e_v_fem']:.4f}",
                         f"{100 * r['e_syy_fem']:.4f}", f"{r['scf_dem']:.4f}"])
        A(md_table(["Ablasi", "Job", "Arsitektur", "Titik kuadratur",
                    "$\\Pi$ akhir", "$e_{u_x}$ [%]", "$e_{u_y}$ [%]",
                    "$e_{\\sigma_{yy}}$ [%]", "SCF"], rows))
        A("")

    if a2 or b2:
        A("## 7. Konvergensi\n")
        A("![Konvergensi](figures_dem_QUADTAG/abl_04_konvergensi.png)\n")
        A("Nilai $\\Pi$ tidak dapat dipakai sebagai ukuran akurasi lintas "
          "baris ketika penalti ikut aktif, karena yang diminimumkan bukan "
          "lagi fungsional yang sama. Kolom `Pi_final` pada berkas hasil "
          "memisahkan energi murni dari total objektif justru untuk keperluan "
          "itu.\n")

    A("## 8. Cara menghasilkan ulang\n")
    A("Seluruh rantai dijalankan dari folder ini dengan satu perintah, dan "
      "setiap tahap memakai proses Python baru sehingga suntingan sumber "
      "selalu ikut terpakai.\n")
    A("```")
    A(f"python run_ablation_dem.py all --quad {QUAD}")
    A("```")
    A("")
    A("Setiap tahap dapat dilanjutkan: pekerjaan yang berkas hasilnya sudah "
      "ada akan dilewati, jadi rantai yang terputus diteruskan dengan "
      "mengulang perintah yang sama.\n")

    open(REPORT, "w", encoding="utf-8").write(
        "\n".join(L).replace("figures_dem_QUADTAG", f"figures_dem_{QUAD}"))
    print("[report]", REPORT)


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quad", default="full", choices=["matched", "full"])
    a = p.parse_args()
    global QUAD, REPORT, FIG
    QUAD = a.quad
    REPORT = os.path.join(HERE, f"LAPORAN_Ablation_DEM_{QUAD}.md")
    FIG = os.path.join(HERE, f"figures_dem_{QUAD}")

    os.makedirs(FIG, exist_ok=True)
    a = load_runs("A")
    b = load_runs("B")
    if not a and not b:
        raise SystemExit("Belum ada hasil di results_A/runs maupun "
                         "results_B/runs. Jalankan studinya lebih dulu:\n"
                         "    python run_ablation_dem.py all")

    s1 = [r for r in a if r["stage"] == "arch"]
    a2 = [r for r in a if r["stage"] == "lossopt"]
    b2 = [r for r in b if r["stage"] == "bcopt"]

    if s1:
        fig_arch(s1)
    if a2:
        fig_stage2(a2, "loss", A_LAB_EN,
                   "Ablation A stage 2: energy functional content x optimizer",
                   "abl_02_A_loss_opt.png")
    if b2:
        fig_stage2(b2, "bc", B_LAB_EN,
                   "Ablation B stage 2: Dirichlet BC enforcement x optimizer",
                   "abl_03_B_bc_opt.png")
    if a2 or b2:
        fig_conv(a2, b2)

    write_report(a, b)
    print(f"\n[report] {len(a)} rekaman Ablasi A, {len(b)} rekaman Ablasi B")


if __name__ == "__main__":
    main()
