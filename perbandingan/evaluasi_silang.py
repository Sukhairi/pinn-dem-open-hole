"""Cross-evaluation matrix and error localisation for trained PINN, VPINN, DEM
(and mixed-PINN) networks.

Every network is scored with every yardstick, not only with its own loss:

    e_ux, e_uy, e_syy, SCF       nodal errors against FEM (stress from grad u)
    e_syy_near / e_syy_far       nodal e_syy for r < 1.5 R and r >= 1.5 R
    e_stt_arc                    relative L2 error of sigma_thetatheta on the FEM hole-arc nodes
    res_strong_cross             area mean of |div sigma|^2 on the DEM 40 x 40 rule   (PINN yardstick)
    L_V_matched, res_weak_cross  VPINN V-2 weak residual, matched and 18 x 18 hat spaces (VPINN yardstick)
    dPi                          Pi_cross - Pi*, energy on the DEM 81 x 81 rule        (DEM yardstick)
    trac_hole_rms, gap_test, gap_quad

For the mixed PINN the stress head is also scored (columns *_head).

Networks are discovered from the result folders; anything missing is skipped.
Output: keluaran/tabel_evaluasi_silang.csv, keluaran/fig_04_busur_lubang.png,
        keluaran/LAPORAN_Evaluasi_Silang.md

Usage:  python evaluasi_silang.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "keluaran")
sys.path.insert(0, os.path.join(ROOT, "Atribusi"))
sys.path.insert(0, os.path.join(ROOT, "VPINN"))

import dem_model as D                 # noqa: E402  (VPINN copy, sha-checked there)
import vpinn_model as V               # noqa: E402
try:
    import pinn_plate_hole as P       # noqa: E402  (Atribusi copy)
    import pinn_mixed as M            # noqa: E402
except ImportError:
    P = M = None

import matplotlib                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402

DIAG = dict(family="hat", n_er=9, n_et=9, p=1, Q=3, rho_power=2.0, norm="grad")
COLOR = {"PINN": "#2a78d6", "VPINN": "#eb6834", "DEM": "#1baf7a", "PINN_mixed": "#eda100"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def candidates():
    """(label, method, net factory, state-dict path, meta json path, kind)."""
    C = []
    rf = os.path.join(ROOT, "results", "fields")
    rr = os.path.join(ROOT, "results", "runs")
    for jid, label in (("s2_pde_bc_adam_lbfgs", "PINN pde_bc 5x64"),
                       ("s1_L7_W128", "PINN terbaik tanpa data 7x128"),
                       ("s3_produksi", "PINN produksi 5x64"),
                       ("s2_pde_adam_lbfgs", "PINN pde saja (trivial)")):
        C.append((label, "PINN", os.path.join(rf, f"{jid}_net.pt"), os.path.join(rr, f"{jid}.json"), "pinn"))
    fd = os.path.join(ROOT, "DEM", "figures_dem")
    C.append(("DEM produksi 5x64", "DEM", os.path.join(fd, "dem_net.pt"), os.path.join(fd, "dem_net.json"), "dem"))
    C.append(("DEM parsimoni 4x32", "DEM", os.path.join(fd, "dem_net_L4_W32.pt"),
              os.path.join(fd, "dem_net_L4_W32.json"), "dem"))
    vf = os.path.join(ROOT, "VPINN", "results_V_matched", "fields")
    vr = os.path.join(ROOT, "VPINN", "results_V_matched", "runs")
    for jid, label in (("s5_V2_adam_lbfgs", "VPINN V-2 5x64"), ("s5_V1bc_area_adam_lbfgs", "VPINN V-1 5x64"),
                       ("s4_h18", "VPINN V-2 ruang uji 18x18"), ("s4_fam_bub_nobc", "VPINN bubble tanpa BC"),
                       ("s5_DEM_energy_adam_lbfgs", "DEM jangkar (runner VPINN)")):
        C.append((label, "DEM" if "DEM" in jid else "VPINN", os.path.join(vf, f"{jid}_net.pt"),
                  os.path.join(vr, f"{jid}.json"), "dem"))
    mf = os.path.join(ROOT, "Atribusi", "results_M", "fields")
    mr = os.path.join(ROOT, "Atribusi", "results_M", "runs")
    C.append(("PINN campuran 5x64", "PINN_mixed", os.path.join(mf, "m1_mixed_pde_bc_adam_lbfgs_net.pt"),
              os.path.join(mr, "m1_mixed_pde_bc_adam_lbfgs.json"), "mixed"))
    C.append(("PINN kuat jangkar 5x64", "PINN", os.path.join(mf, "m1_strong_pde_bc_adam_lbfgs_net.pt"),
              os.path.join(mr, "m1_strong_pde_bc_adam_lbfgs.json"), "pinn"))
    return C


def build(kind, meta, pt):
    L, W = meta["layers"], meta["neurons"]
    if kind == "pinn":
        net = P.MLP(L, W) if P else D.DEMNet(L, W)     # identical architecture and init
    elif kind == "mixed":
        net = M.MixedMLP(L, W)
    else:
        net = D.DEMNet(L, W, act=meta.get("act", "tanh"), hard_bc=meta.get("bc_mode", "hard") == "hard")
    net.load_state_dict(torch.load(pt, map_location="cpu"))
    return net


def s_tt(sxx, syy, sxy, th):
    c, s = np.cos(th), np.sin(th)
    return sxx * s ** 2 + syy * c ** 2 - 2.0 * sxy * s * c


def pi_star():
    path = os.path.join(OUT, "hasil_gabungan.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        d = df[(df.method == "DEM") & (df.bc_mode == "hard") & (df.disc_type == "quadrature")
               & (df.e_syy < 0.005) & df.Pi.notna()]
        if len(d):
            return float(d.Pi.min())
    return -0.5354624


def main():
    if P is None:
        print("peringatan: folder Atribusi tidak ditemukan, jaringan PINN dibangun dengan DEMNet")
    ref = D.load_reference()
    nodes = ref["nodes"]
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    near, far = r < 1.5 * D.R_PHYS, r >= 1.5 * D.R_PHYS
    arc = np.abs(r - D.R_PHYS) < 1e-6 * D.R_PHYS
    th = np.arctan2(nodes[arc, 1], nodes[arc, 0])
    order = np.argsort(th)
    stt_fem = s_tt(ref["sxx_fem"][arc], ref["syy_fem"][arc], ref["sxy_fem"][arc], th)
    PI_STAR = pi_star()

    rows, curves = [], []
    for label, method, pt, js, kind in candidates():
        if not (os.path.exists(pt) and os.path.exists(js)):
            continue
        meta = _json(js)
        net = build(kind, meta, pt)
        disp = M.DisplacementHead(net) if kind == "mixed" else net
        err, p = D.evaluate(disp, ref)
        dg = V.diagnostics(disp, DIAG, form="V2")
        stt = s_tt(p[arc, 2], p[arc, 3], p[arc, 4], th)
        row = dict(label=label, method=method, source=os.path.relpath(pt, ROOT),
                   layers=meta["layers"], neurons=meta["neurons"],
                   e_ux=err["e_u_fem"], e_uy=err["e_v_fem"], e_syy=err["e_syy_fem"], scf=err["scf_dem"],
                   e_syy_near=D.rel_l2(p[near, 3], ref["syy_fem"][near]),
                   e_syy_far=D.rel_l2(p[far, 3], ref["syy_fem"][far]),
                   e_stt_arc=D.rel_l2(stt, stt_fem), n_arc=int(arc.sum()),
                   res_strong_cross=dg["res_strong_cross"], L_V_matched=dg["L_V_train"],
                   res_weak_cross=dg["res_weak_cross"], Pi_cross=dg["Pi_cross"],
                   dPi=dg["Pi_cross"] - PI_STAR, trac_hole_rms=dg["trac_hole_rms"],
                   gap_test=dg["gap_test"], gap_quad=dg["gap_quad"])
        if kind == "mixed":
            ph, _ = M.predict(net, nodes)
            row.update(e_syy_head=D.rel_l2(ph[:, 3], ref["syy_fem"]),
                       e_stt_arc_head=D.rel_l2(s_tt(ph[arc, 2], ph[arc, 3], ph[arc, 4], th), stt_fem))
            stt = s_tt(ph[arc, 2], ph[arc, 3], ph[arc, 4], th)
        rows.append(row)
        curves.append((label, method, th[order], stt[order] / D.SIG0))
        print(f"{label:32s} e_syy={100*row['e_syy']:8.4f}%  near={100*row['e_syy_near']:8.4f}%  "
              f"arc={100*row['e_stt_arc']:8.4f}%  dPi={row['dPi']:+.2e}  "
              f"L_V={row['L_V_matched']:.2e}  strong={row['res_strong_cross']:.2e}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tabel_evaluasi_silang.csv"), index=False)

    # figure: sigma_tt on the hole arc, FEM and the best network of each method
    best = {}
    for (label, method, x, y), row in zip(curves, rows):
        if "trivial" in label or "bubble" in label or "jangkar" in label:
            continue
        if method not in best or row["e_stt_arc"] < best[method][1]["e_stt_arc"]:
            best[method] = ((label, x, y), row)
    if best:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), dpi=200, sharex=True,
                                     gridspec_kw=dict(height_ratios=[2, 1.3]))
        fig.patch.set_facecolor(SURF)
        for ax in (a1, a2):
            ax.set_facecolor(SURF)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
        deg = np.degrees(th[order])
        fem = stt_fem[order] / D.SIG0
        a1.plot(deg, fem, color=INK, linewidth=2, label="FEM")
        for m, ((label, x, y), row) in best.items():
            a1.plot(np.degrees(x), y, color=COLOR[m], linewidth=2, linestyle="--", label=label)
            # absolute, not relative: sigma_tt crosses zero near 60 degrees and a
            # relative error there is a division artefact, not a model error
            a2.plot(np.degrees(x), y - fem, color=COLOR[m], linewidth=2, label=label)
        a1.set_ylabel(r"$\sigma_{\theta\theta}/\sigma_0$ on the hole arc", fontsize=8, color=INK2)
        a2.set_ylabel(r"$(\sigma_{\theta\theta}-\sigma_{\theta\theta}^{FEM})/\sigma_0$", fontsize=8, color=INK2)
        a2.set_xlabel(r"$\theta$ [degrees], 0 = SCF point", fontsize=8, color=INK2)
        a2.axhline(0, color=INK2, linewidth=0.8)
        a1.legend(frameon=False, fontsize=7, labelcolor=INK)
        a1.set_title("Tangential stress on the hole arc, best network per method",
                     fontsize=10, color=INK, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_04_busur_lubang.png"), facecolor=SURF)
        plt.close(fig)

    cols = [c for c in ["label", "e_ux", "e_syy", "e_syy_near", "e_syy_far", "e_stt_arc", "scf",
                        "res_strong_cross", "L_V_matched", "res_weak_cross", "dPi", "trac_hole_rms",
                        "gap_test", "e_syy_head"] if c in t]
    with open(os.path.join(OUT, "LAPORAN_Evaluasi_Silang.md"), "w") as f:
        f.write("# Evaluasi Silang Jaringan Terlatih\n\n")
        f.write("Dibuat otomatis oleh `perbandingan/evaluasi_silang.py`. Error dalam fraksi (0.001 = 0.1 %). "
                f"$\\hat\\Pi^* = {PI_STAR:.10f}$ (minimum DEM, kuadratur Gauss, Dirichlet keras). "
                "Setiap kolom residual adalah alat ukur milik satu metode: `res_strong_cross` milik PINN, "
                "`L_V_matched` dan `res_weak_cross` milik VPINN, `dPi` milik DEM. "
                f"Busur lubang: {int(arc.sum())} simpul FEM, dekat lubang: r < 1.5 R.\n\n")
        f.write("| " + " | ".join(cols) + " |\n| " + " | ".join("---" for _ in cols) + " |\n")
        for _, rw in t.iterrows():
            cells = []
            for c in cols:
                v = rw.get(c)
                if isinstance(v, (float, np.floating)):
                    cells.append("-" if not np.isfinite(v) else (f"{v:.4f}" if c == "scf" else f"{v:.3e}"))
                else:
                    cells.append(str(v))
            f.write("| " + " | ".join(cells) + " |\n")
        f.write("\n![busur](fig_04_busur_lubang.png)\n")
    print("ditulis:", os.path.join(OUT, "tabel_evaluasi_silang.csv"))


if __name__ == "__main__":
    main()
