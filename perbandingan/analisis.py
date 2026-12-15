"""Compare the PINN, VPINN and DEM ablation studies through quantities that do
not depend on how each method's hyperparameters are named.

Input : keluaran/hasil_gabungan.csv   (python kumpul_hasil.py)
Output: keluaran/
    tabel_robustness.csv        per method x axis: n, min / median / max e_syy,
                                max/min ratio, failure fraction, SCF within 1 %
    tabel_eta2.csv              one-way eta^2 of log10(e_syy) per method x axis x factor,
                                over all runs and over converged runs (e_syy < 100 %)
    tabel_spearman.csv          rank correlation of the final objective with e_syy
    tabel_atribusi.csv/.md      the 2 x 3 derivative-order x test-space table
    tabel_pareto.csv            non-dominated runs per method (e_syy vs wall time)
    fig_01_pareto.png, fig_02_eta2.png, fig_03_spearman.png
    LAPORAN_Perbandingan_Tiga_Metode.md

Data-driven runs are not part of this comparison (decision 2026-09-17).

Usage:  python analisis.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "keluaran")
METHODS = ["PINN", "VPINN", "DEM"]
# categorical slots 1-3 of the reference palette, validated all-pairs (light);
# slot 3 is below 3:1 contrast, so every mark also carries a marker shape and
# the figures always ship next to a table
COLOR = {"PINN": "#2a78d6", "VPINN": "#eb6834", "DEM": "#1baf7a"}
MARKER = {"PINN": "o", "VPINN": "s", "DEM": "^"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SCF_FEM = 3.2401
FAIL = 0.05

# factors whose effect is measured on each axis
FACTORS = {
    "capacity": ["layers", "neurons"],
    "objective_optimizer": ["objective", "optimizer"],
    "dirichlet": ["bc_mode", "optimizer"],
    "discretization": ["scheme", "n_eval_pts"],
    "discretization_optimizer": ["scheme", "optimizer"],
    "activation": ["act", "optimizer", "form"],
    "form": ["form", "optimizer"],
    "seed": ["seed"],
}


def load():
    df = pd.read_csv(os.path.join(OUT, "hasil_gabungan.csv"))
    df["scheme"] = df["disc_level"].astype(str).str.replace(r"_N\d+$", "", regex=True)
    df["log_e"] = np.log10(df["e_syy"].where(df["e_syy"] > 0))
    return df


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------
def robustness(df):
    rows = []
    for (m, a), g in df[df.method.isin(METHODS)].groupby(["method", "axis"]):
        e = g["e_syy"].astype(float)
        fin = e[np.isfinite(e)]
        rows.append(dict(
            method=m, axis=a, n=len(g), n_finite=len(fin),
            e_min_pct=100 * fin.min() if len(fin) else np.nan,
            e_median_pct=100 * fin.median() if len(fin) else np.nan,
            e_max_pct=100 * fin.max() if len(fin) else np.nan,
            ratio_max_min=fin.max() / fin.min() if len(fin) and fin.min() > 0 else np.nan,
            frac_fail=float(((~np.isfinite(e)) | (e > FAIL)).mean()),
            frac_scf_1pct=float((np.abs(g["scf"] - SCF_FEM) / SCF_FEM <= 0.01).mean()),
        ))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tabel_robustness.csv"), index=False)
    return t


def eta2(y, f):
    ok = np.isfinite(y) & f.notna()
    y, f = y[ok], f[ok].astype(str)
    if len(y) < 3 or f.nunique() < 2:
        return np.nan, len(y), f.nunique()
    ss_t = float(((y - y.mean()) ** 2).sum())
    if ss_t == 0:
        return np.nan, len(y), f.nunique()
    ss_b = float(sum(len(v) * (v.mean() - y.mean()) ** 2 for _, v in y.groupby(f)))
    return ss_b / ss_t, len(y), f.nunique()


def eta2_table(df):
    rows = []
    for (m, a), g in df[df.method.isin(METHODS)].groupby(["method", "axis"]):
        for fac in FACTORS.get(a, []):
            if fac not in g:
                continue
            e_all, n_all, k = eta2(g["log_e"], g[fac])
            conv = g[g["e_syy"] < 1.0]
            e_conv, n_conv, _ = eta2(conv["log_e"], conv[fac])
            if np.isnan(e_all) and np.isnan(e_conv):
                continue
            rows.append(dict(method=m, axis=a, factor=fac, levels=k, n=n_all,
                             eta2_all=e_all, n_conv=n_conv, eta2_conv=e_conv))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tabel_eta2.csv"), index=False)
    return t


def spearman_table(df):
    rows = []
    sub = df[df.method.isin(METHODS)]
    for m, g in sub.groupby("method"):
        groups = [("semua", g)] + list(g.groupby("axis"))
        for a, h in groups:
            h = h[np.isfinite(h["final_loss"]) & np.isfinite(h["e_syy"])]
            if len(h) < 4 or h["final_loss"].nunique() < 3:
                continue
            rho, p = spearmanr(h["final_loss"], h["e_syy"])
            rows.append(dict(method=m, axis=a, n=len(h), rho=rho, p_value=p))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tabel_spearman.csv"), index=False)
    return t


def pareto_table(df):
    rows = []
    for m, g in df[df.method.isin(METHODS)].groupby("method"):
        g = g[np.isfinite(g["e_syy"]) & np.isfinite(g["wall_time"])].sort_values("wall_time")
        best = np.inf
        for _, r in g.iterrows():
            if r["e_syy"] < best:
                best = r["e_syy"]
                rows.append(r)
    t = pd.DataFrame(rows)[["method", "axis", "job_id", "layers", "neurons", "optimizer",
                            "objective", "e_syy", "scf", "wall_time", "torch_threads"]]
    t.to_csv(os.path.join(OUT, "tabel_pareto.csv"), index=False)
    return t


# ----------------------------------------------------------------------
ATTR = [
    # (order, test space, label, candidates in preference order)
    (2, "kolokasi", "PINN bentuk kuat",
     [("PINN", "m1_strong_pde_bc_adam_lbfgs"), ("PINN", "s2_pde_bc_adam_lbfgs")]),
    (1, "kolokasi", "PINN bentuk campuran", [("PINN_mixed", "m1_mixed_pde_bc_adam_lbfgs")]),
    (2, "lemah", "VPINN V-1", [("VPINN", "s5_V1bc_area_adam_lbfgs")]),
    (1, "lemah", "VPINN V-2", [("VPINN", "s5_V2_adam_lbfgs")]),
    (1, "energi", "DEM",
     [("DEM", "s5_DEM_energy_adam_lbfgs"), ("DEM", "s2_energy_adam_lbfgs")]),
]


def attribution(df):
    rows = []
    for order, space, label, cands in ATTR:
        hit = None
        for m, jid in cands:
            h = df[(df.method == m) & (df.job_id == jid)]
            if len(h):
                hit = h.iloc[0]
                break
        base = dict(orde_turunan=order, ruang_uji=space, metode=label)
        if hit is None:
            rows.append(dict(base, job_id="(belum ada)"))
            continue
        rows.append(dict(base, job_id=hit["job_id"], sumber=hit["source"],
                         e_ux_pct=100 * hit["e_ux"], e_syy_pct=100 * hit["e_syy"],
                         scf=hit["scf"], wall_time_s=hit["wall_time"], n_fevals=hit["n_fevals"],
                         t_per_feval_ms=1e3 * hit["t_per_feval"] if pd.notna(hit["t_per_feval"]) else np.nan,
                         threads=hit["torch_threads"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tabel_atribusi.csv"), index=False)

    def get(label, col):
        r = t[t.metode == label]
        return float(r[col].iloc[0]) if len(r) and col in r and pd.notna(r[col].iloc[0]) else np.nan

    pairs = [("PINN bentuk kuat", "VPINN V-1", "titik vs integral berbobot (orde 2)"),
             ("PINN bentuk kuat", "PINN bentuk campuran", "orde 2 vs orde 1 (kolokasi)"),
             ("VPINN V-1", "VPINN V-2", "orde 2 vs orde 1 (lemah)"),
             ("VPINN V-2", "DEM", "norma residual vs energi (orde 1)")]
    prs = []
    for a, b, what in pairs:
        prs.append(dict(pasangan=f"{a} / {b}", yang_diisolasi=what,
                        rasio_e_syy=get(a, "e_syy_pct") / get(b, "e_syy_pct"),
                        rasio_t_per_feval=get(a, "t_per_feval_ms") / get(b, "t_per_feval_ms")))
    return t, pd.DataFrame(prs)


# ----------------------------------------------------------------------
def fig_pareto(df, par):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for m in METHODS:
        g = df[(df.method == m) & np.isfinite(df.e_syy) & np.isfinite(df.wall_time)
               & (df.e_syy > 0)]
        if not len(g):
            continue
        ax.scatter(g.wall_time, 100 * g.e_syy, s=18, marker=MARKER[m], color=COLOR[m],
                   alpha=0.55, linewidths=0.4, edgecolors=SURF, label=f"{m} ({len(g)} runs)")
        p = par[par.method == m].sort_values("wall_time")
        ax.step(p.wall_time, 100 * p.e_syy, where="post", color=COLOR[m], linewidth=2)
        last = p.iloc[-1]
        ax.annotate(m, (last.wall_time, 100 * last.e_syy), xytext=(4, -2),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training time [s] (thread count not uniform, see report)", fontsize=8, color=INK2)
    ax.set_ylabel(r"$e_{\sigma_{yy}}$ against FEM [%]", fontsize=9, color=INK2)
    ax.set_title("Error against cost, all ablation runs", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_01_pareto.png"), facecolor=SURF)
    plt.close(fig)


def fig_eta2(et):
    if et.empty:
        return
    et = et.copy()
    et["baris"] = et["axis"] + " : " + et["factor"]
    piv = et.pivot_table(index="baris", columns="method", values="eta2_conv")
    piv = piv.reindex(columns=[m for m in METHODS if m in piv.columns])
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(piv) + 1.2), dpi=200)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns, fontsize=8, color=INK)
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=7, color=INK)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.6 else INK)
            else:
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    ax.set_title(r"$\eta^2$ of $\log_{10} e_{\sigma_{yy}}$ (converged runs)", fontsize=9,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_02_eta2.png"), facecolor=SURF)
    plt.close(fig)


def fig_spearman(sp):
    s = sp[sp.axis != "semua"]
    if s.empty:
        return
    axes = sorted(s.axis.unique())
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    fig.patch.set_facecolor(SURF)
    style(ax)
    w = 0.8 / len(METHODS)
    for k, m in enumerate(METHODS):
        for i, a in enumerate(axes):
            r = s[(s.method == m) & (s.axis == a)]
            if len(r):
                x = i + (k - 1) * w
                ax.bar(x, r.rho.iloc[0], width=w - 0.02, color=COLOR[m],
                       label=m if i == 0 or m not in ax.get_legend_handles_labels()[1] else None)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(axes)), axes, rotation=25, ha="right", fontsize=7, color=INK)
    ax.set_ylim(-1, 1)
    ax.set_ylabel(r"Spearman $\rho$(final loss, $e_{\sigma_{yy}}$)", fontsize=8, color=INK2)
    ax.set_title("Does the final loss rank accuracy correctly?", fontsize=10, color=INK, loc="left")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, frameon=False, fontsize=8, labelcolor=INK, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_03_spearman.png"), facecolor=SURF)
    plt.close(fig)


# ----------------------------------------------------------------------
def md_table(t, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |\n| " + " | ".join("---" for _ in cols) + " |\n"
    body = ""
    for _, r in t.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, (float, np.floating)):
                cells.append("-" if not np.isfinite(v) else fmt.get(c, "{:.4g}").format(v))
            else:
                cells.append("-" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def report(df, rob, et, sp, att, prs, par):
    n = df[df.method.isin(METHODS)].groupby("method").size()
    L = []
    L.append("# Perbandingan Studi Ablasi PINN, VPINN, dan DEM\n")
    L.append("Dibuat otomatis oleh `perbandingan/analisis.py` dari `keluaran/hasil_gabungan.csv`. "
             "Data-driven tidak dimasukkan. Jangan menyunting berkas ini dengan tangan; "
             "jalankan ulang skrip setelah hasil baru masuk.\n")
    L.append("## 1. Cakupan\n")
    L.append(md_table(pd.DataFrame([dict(metode=m, run=int(n.get(m, 0))) for m in METHODS]),
                      ["metode", "run"]))
    L.append("\nBaris PINN campuran dan PINN jangkar waktu dari `Atribusi/` hanya dipakai di tabel atribusi.\n")
    L.append("## 2. Robustness per sumbu\n")
    L.append(f"Gagal: $e_{{\\sigma_{{yy}}}} > {100 * FAIL:.0f}$ % atau tidak berhingga. "
             f"SCF 1 %: $|SCF - {SCF_FEM}| / {SCF_FEM} \\le 0.01$.\n")
    L.append(md_table(rob, ["method", "axis", "n", "e_min_pct", "e_median_pct", "e_max_pct",
                            "ratio_max_min", "frac_fail", "frac_scf_1pct"],
                      {"e_min_pct": "{:.4f}", "e_median_pct": "{:.4f}", "e_max_pct": "{:.4g}",
                       "ratio_max_min": "{:.3g}", "frac_fail": "{:.2f}", "frac_scf_1pct": "{:.2f}"}))
    L.append("\n## 3. Bagian efek utama per faktor\n")
    L.append("$\\eta^2 = SS_{\\text{antar level}} / SS_{\\text{total}}$ pada $\\log_{10} e_{\\sigma_{yy}}$, "
             "satu arah, di dalam baris satu sumbu. Desainnya OFAT, jadi nilainya bersyarat pada level "
             "faktor lain yang dikunci. Kolom `eta2_conv` hanya memakai run dengan $e_{\\sigma_{yy}} < 100$ %, "
             "supaya satu run divergen tidak mendominasi jumlah kuadrat.\n")
    L.append(md_table(et, ["method", "axis", "factor", "levels", "n", "eta2_all", "n_conv", "eta2_conv"],
                      {"eta2_all": "{:.3f}", "eta2_conv": "{:.3f}"}))
    L.append("\n![eta2](fig_02_eta2.png)\n")
    L.append("## 4. Validitas loss sebagai kriteria seleksi\n")
    L.append("Spearman $\\rho$ antara loss akhir dan $e_{\\sigma_{yy}}$. Positif berarti loss yang lebih "
             "kecil memang berarti solusi yang lebih akurat. Loss berbeda definisi antar sumbu "
             "(misalnya dengan dan tanpa penalti), dan justru itu yang diuji.\n")
    L.append(md_table(sp, ["method", "axis", "n", "rho", "p_value"], {"rho": "{:+.3f}", "p_value": "{:.2g}"}))
    L.append("\n![spearman](fig_03_spearman.png)\n")
    L.append("## 5. Atribusi mekanisme (2 x 3)\n")
    L.append(md_table(att, [c for c in ["orde_turunan", "ruang_uji", "metode", "job_id", "e_ux_pct",
                                        "e_syy_pct", "scf", "wall_time_s", "n_fevals",
                                        "t_per_feval_ms", "threads"] if c in att],
                      {"e_ux_pct": "{:.4f}", "e_syy_pct": "{:.4f}", "scf": "{:.4f}",
                       "wall_time_s": "{:.0f}", "n_fevals": "{:.0f}", "t_per_feval_ms": "{:.2f}",
                       "threads": "{:.0f}"}))
    L.append("\n")
    L.append(md_table(prs, ["pasangan", "yang_diisolasi", "rasio_e_syy", "rasio_t_per_feval"],
                      {"rasio_e_syy": "{:.3g}", "rasio_t_per_feval": "{:.3g}"}))
    L.append("\nRasio waktu hanya sah bila kedua baris berasal dari mesin dan jumlah thread yang sama "
             "(kolom `threads`). Baris PINN dan DEM lama dijalankan satu thread per job; jangkar "
             "`m1_strong_*` dan `s5_DEM_energy_*` dijalankan ulang dengan runner baru untuk keperluan ini.\n")
    L.append("## 6. Error terhadap biaya\n")
    L.append("![pareto](fig_01_pareto.png)\n")
    L.append(md_table(par, ["method", "job_id", "optimizer", "objective", "e_syy", "scf", "wall_time",
                            "torch_threads"],
                      {"e_syy": "{:.3e}", "scf": "{:.4f}", "wall_time": "{:.0f}", "torch_threads": "{:.0f}"}))
    L.append("\nPeringatan: waktu PINN tahap 1-2 diukur dengan 1 thread per job dan beberapa job paralel, "
             "DEM sumbu A-B dengan 1 thread, DEM C-D dan VPINN dengan jumlah thread bawaan atau 6. "
             "Kurva Pareto karena itu menunjukkan bentuk, bukan rasio biaya. Untuk rasio biaya pakai "
             "`t_per_feval` di Bagian 5.\n")
    with open(os.path.join(OUT, "LAPORAN_Perbandingan_Tiga_Metode.md"), "w") as f:
        f.write("\n".join(L))


def main():
    df = load()
    rob = robustness(df)
    et = eta2_table(df)
    sp = spearman_table(df)
    par = pareto_table(df)
    att, prs = attribution(df)
    fig_pareto(df, par)
    fig_eta2(et)
    fig_spearman(sp)
    report(df, rob, et, sp, att, prs, par)
    print("keluaran ditulis ke", OUT)
    print(att.to_string(index=False))


if __name__ == "__main__":
    main()
