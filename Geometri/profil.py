"""Profil sepanjang dua garis potong, DEM terhadap FEM terhadap analitik.

Ini berkas yang menghasilkan gambar pembanding yang diminta: sigma_yy, u_x dan
u_y sepanjang 0 < x < L, ditambah potongan kedua sepanjang 0 < y < H.

Mengapa dua potongan, bukan satu. Pada garis y = 0 syarat simetri memaksa
u_y = 0 secara identik, baik pada FEM maupun pada DEM, yang ansatz kerasnya
menulis v = y (1 + N_v). Jadi panel u_y pada potongan itu bukan pembanding
melainkan pemeriksaan: ia harus nol pada ketiga kurva, dan bila tidak, ada yang
salah. Informasi u_y yang sebenarnya ada pada potongan kedua, x = 0, tempat
u_x yang menjadi nol identik. Kedua potongan digambar supaya ketiga besaran
yang diminta punya satu panel yang berisi.

Cara nilai FEM diambil. Kedua garis potong adalah batas domain, dan mesh selalu
punya node tepat di atasnya. Node-node itu dipilih, diurutkan, lalu
diinterpolasi linear ke grid sampel. Untuk data P1 di sepanjang satu sisi lurus
interpolasi linear itu eksak, jadi tidak ada galat interpolasi yang masuk ke
dalam perbandingan. Tidak ada griddata, tidak ada scipy.

Grid sampelnya geometrik dari titik batas fitur ke tepi jauh, karena medannya
meluruh seperti (a/r)^2 dan grid seragam akan membuang hampir seluruh titiknya
di daerah yang sudah datar.

Yang digambar sebagai analitik. Untuk lingkaran, medan Kirsch lengkap. Untuk
ellips, hanya dua jangkar eksak: Kt puncak sigma_0 (1 + 2 a / b) sebagai satu
tanda pada batas, dan asimtot sigma_0 sebagai garis mendatar. Alasannya ada di
`analitik.py`. Selain itu ada dua nilai yang wajib nol pada setiap lubang mulus
dan digambar sebagai tanda: sigma_yy pada (0, b), karena normal di sana searah
y dan batasnya bebas traksi.

Perintah:

    python profil.py <kasus|kelompok> [--seed 0] [--tanpa-gambar]

Keluaran, di `profil/`:

    <kasus>_ligamen.csv    grid sampel dan ketiga kurva pada y = 0
    <kasus>_sumbu.csv      idem pada x = 0
    <kasus>_profil.png     enam panel
    ringkas_profil.csv     satu baris per kasus, besaran pokoknya

Bila hasil DEM untuk sebuah kasus belum ada, kasus itu tetap diproses dengan
FEM dan analitik saja, dan itu dinyatakan pada gambar. Jadi berkas ini bisa
dijalankan sebelum pelatihan selesai untuk memeriksa referensinya lebih dulu.
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G            # noqa: E402
import analitik as A              # noqa: E402

OUT = os.path.join(HERE, "profil")
N_SAMPEL = 400

# palet sama dengan laporan: DEM hijau, FEM tinta, analitik jingga
# Warna kurva sama dengan `peta.py` dan dengan gambar benchmark manuskrip:
# DEM biru, FEM tinta, analitik hijau.
WARNA = dict(dem="#1a3fd6", fem="#1a1a1a", ana="#0a7a34")
TINTA, TINTA2, TINTA3 = "#1a1a1a", "#555555", "#8a8a8a"
GARIS, PERMUKAAN = "#d8d8d8", "#fcfcfb"

GARIS_POTONG = {
    "ligamen": dict(nama="ligamen  y = 0", nama_en="ligament  y = 0", simbol="x"),
    "sumbu":   dict(nama="sumbu simetri  x = 0",
                    nama_en="symmetry axis  x = 0", simbol="y"),
}

# Label dua bahasa, kosakatanya sama dengan `peta.py` dan dengan gambar
# benchmark yang sudah ada di manuskrip berbahasa Inggris.
TEKS = {
    "id": dict(fem="FEM (FEniCSx)", ana="analitik (Kirsch)", dem="DEM",
               nol="nol identik menurut syarat simetri: panel pemeriksaan, "
                   "bukan pembanding.",
               terbesar="terbesar pada ketiga kurva: {v:.1e} mm, yaitu {r:.0e} kali",
               judul="Profil {n}",
               sub="Pelat kuadran L = H = {L:g} mm, fitur a = {a:g} mm searah x, "
                   "b = {b:g} mm searah y, E = {E:g} MPa, nu = {nu}, "
                   "sigma_0 = {s0:g} MPa, tegangan bidang.   ",
               err="Error DEM terhadap FEM sepanjang ligamen: sigma_yy "
                   "{es:.4f} %, u_x {eu:.4f} %.",
               belum="Hasil DEM belum ada."),
    "en": dict(fem="FEM", ana="Kirsch analytical", dem="DEM",
               nol="identically zero by symmetry: a check panel, not a comparison.",
               terbesar="largest over the three curves: {v:.1e} mm, i.e. {r:.0e} times",
               judul="Profiles, {n}",
               sub="Quarter plate L = H = {L:g} mm, feature a = {a:g} mm along x, "
                   "b = {b:g} mm along y, E = {E:g} MPa, nu = {nu}, "
                   "sigma_0 = {s0:g} MPa, plane stress.   ",
               err="DEM error against FEM along the ligament: sigma_yy "
                   "{es:.4f} %, u_x {eu:.4f} %.",
               belum="No DEM result yet."),
}


# ----------------------------------------------------------------------
def grid_sampel(g, potong):
    """Grid geometrik dari batas fitur ke tepi jauh, plus titik batas itu."""
    L = g.L
    s0 = (g.ah if potong == "ligamen" else g.bh) * L
    t = np.linspace(0.0, 1.0, N_SAMPEL)
    s = s0 * (L / s0) ** t
    if potong == "ligamen":
        return s, np.column_stack([s, np.zeros_like(s)])
    return s, np.column_stack([np.zeros_like(s), s])


def fem_pada_garis(ref, potong, s):
    """Nilai FEM diinterpolasi ke grid sampel dari node yang ada di garis itu."""
    xy = np.asarray(ref["nodes"], dtype=float)
    L = float(ref["L"])
    tol = 1e-8 * L
    if potong == "ligamen":
        sel = np.abs(xy[:, 1]) < tol
        koor = xy[sel, 0]
    else:
        sel = np.abs(xy[:, 0]) < tol
        koor = xy[sel, 1]
    if sel.sum() < 3:
        raise SystemExit(f"hanya {int(sel.sum())} node FEM pada garis "
                         f"'{potong}'; mesh tidak punya sisi di sana")
    urut = np.argsort(koor)
    koor = koor[urut]
    out = {}
    for kunci, nm in (("syy_fem", "syy"), ("ux_fem", "ux"), ("uy_fem", "uy"),
                      ("sxx_fem", "sxx")):
        v = np.asarray(ref[kunci], dtype=float)[sel][urut]
        out[nm] = np.interp(s, koor, v, left=np.nan, right=np.nan)
    out["n_node_garis"] = int(sel.sum())
    return out


def dem_pada_garis(net, D, case, xy_mm):
    """Nilai DEM pada titik-titik dalam mm, dikembalikan dalam MPa dan mm."""
    import torch
    L, s0 = case["L"], G.MAT["sigma0"]
    xh = torch.tensor(xy_mm / L, dtype=torch.float64, requires_grad=True)
    out = D.stresses(net, xh)
    sxx, syy, _ = [v.detach().cpu().numpy().ravel() for v in out[2:5]]
    u = net(torch.tensor(xy_mm / L, dtype=torch.float64)).detach().cpu().numpy()
    return dict(syy=syy * s0, sxx=sxx * s0,
                ux=u[:, 0] * D.U_REF, uy=u[:, 1] * D.U_REF)


def muat_dem(nama, seed, ansatz="log", tag=""):
    """Jaringan DEM terlatih, atau None bila hasilnya belum ada.

    torch diimpor setelah pemeriksaan keberadaan berkas, supaya berkas ini bisa
    dijalankan untuk memeriksa referensi FEM dan analitik pada lingkungan yang
    belum punya torch.
    """
    tag = ("" if ansatz == "log" else f"_{ansatz}") + (tag or "")
    p = os.path.join(HERE, "hasil_geometri", nama, f"{nama}{tag}_seed{seed}.pt")
    if not os.path.exists(p):
        return None, None, None
    import torch
    import jalankan_geometri as J
    case, g, q = J.siapkan(nama)
    net = G.JaringanGeometri.buat(g, J.MODEL["layers"], J.MODEL["neurons"],
                                  seed=seed, ansatz=ansatz, act=J.MODEL["act"])
    net.load_state_dict(torch.load(p, map_location="cpu"))
    net.eval()
    import dem_model as D
    return net, D, p


# ----------------------------------------------------------------------
def satu_kasus(nama, seed=0, ansatz="log", gambar=True, tag="", bahasa="id"):
    case = G.KASUS[nama]
    g = G.Geometri(case)
    L = case["L"]
    print(f"\n=== {nama}: {case['nama']} ===")

    # Kedua garis potong di sini didefinisikan oleh fitur yang berpusat di titik
    # asal. Pada kasus notch fiturnya ada di (L, 0) dan sumbu x = 0 tidak
    # memotongnya sama sekali, jadi potongannya harus didefinisikan ulang, bukan
    # dipaksakan. Kasus notch memang belum dikerjakan, jadi ia ditolak dengan
    # jelas alih-alih menghasilkan kurva yang tidak berarti.
    if case["kind"] != "hole":
        print("  dilewati: berkas ini baru mendukung kasus lubang. Garis "
              "potong untuk notch harus didefinisikan terhadap apeks di "
              "(L, 0), dan geometri notch sendiri belum final.")
        return None

    p_ref = os.path.join(HERE, "referensi", f"{nama}.npz")
    if not os.path.exists(p_ref):
        print(f"  referensi FEM belum ada: {p_ref}")
        print("  jalankan dulu: python referensi_fem.py solve " + nama)
        return None
    ref = np.load(p_ref)

    net, D, p_dem = muat_dem(nama, seed, ansatz, tag)
    print(f"  FEM  : {len(ref['nodes'])} node")
    print(f"  DEM  : {'belum ada, gambar hanya FEM dan analitik' if net is None else os.path.basename(p_dem)}")
    print(f"  ana  : {'Kirsch medan lengkap' if A.tersedia(nama) else 'hanya jangkar Kt dan asimtot'}")

    data, ringkas = {}, dict(kasus=nama, L=L, seed=seed)
    for potong in GARIS_POTONG:
        s, xy = grid_sampel(g, potong)
        d = dict(s=s)
        f = fem_pada_garis(ref, potong, s)
        for k in ("syy", "ux", "uy", "sxx"):
            d[k + "_fem"] = f[k]
        if net is not None:
            m = dem_pada_garis(net, D, case, xy)
            for k in ("syy", "ux", "uy", "sxx"):
                d[k + "_dem"] = m[k]
        a = A.medan(nama, xy[:, 0], xy[:, 1])
        if a is not None:
            for k in ("syy", "ux", "uy", "sxx"):
                d[k + "_ana"] = a[k]
        data[potong] = d

        p = os.path.join(OUT, f"{nama}_{potong}.csv")
        os.makedirs(OUT, exist_ok=True)
        kunci = ["s"] + [k for k in d if k != "s"]
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(kunci)
            for i in range(len(s)):
                w.writerow([f"{d[k][i]:.10g}" for k in kunci])
        print(f"  tersimpan: {p}   ({f['n_node_garis']} node FEM di garis)")

    # besaran pokok, dibaca pada titik batas fitur
    lg = data["ligamen"]
    ringkas["syy_fem_apeks"] = float(lg["syy_fem"][0])
    ringkas["kt_fem"] = float(lg["syy_fem"][0] / G.MAT["sigma0"])
    ringkas["kt_analitik"] = A.kt_ellips(case["a"], case["b"])
    if "syy_dem" in lg:
        ringkas["syy_dem_apeks"] = float(lg["syy_dem"][0])
        ringkas["kt_dem"] = float(lg["syy_dem"][0] / G.MAT["sigma0"])
        for nm, kunci in (("syy", "syy"), ("ux", "ux")):
            a, b = lg[kunci + "_dem"], lg[kunci + "_fem"]
            baik = np.isfinite(a) & np.isfinite(b)
            nb = np.linalg.norm(b[baik])
            ringkas["e_" + nm + "_ligamen"] = (
                float(np.linalg.norm(a[baik] - b[baik]) / nb) if nb > 0 else float("nan"))
    if "e_syy_ligamen" in ringkas:
        print("  error DEM terhadap FEM sepanjang ligamen: "
              f"sigma_yy {100 * ringkas['e_syy_ligamen']:.4f} %, "
              f"u_x {100 * ringkas['e_ux_ligamen']:.4f} %")
        print("  (error medan penuh pada tiga himpunan node: python banding.py "
              + nama + ")")
    else:
        print("  error DEM belum dapat dihitung: hasil DEM belum ada")
    print(f"  diagnostik, bukan kriteria: sigma_yy di apeks "
          f"{ringkas['syy_fem_apeks']:.4f} MPa (FEM)"
          + (f", {ringkas['syy_dem_apeks']:.4f} MPa (DEM)"
             if "syy_dem_apeks" in ringkas else ""))

    if gambar:
        buat_gambar(nama, case, g, data, ringkas, bahasa)
    return ringkas


# ----------------------------------------------------------------------
def buat_gambar(nama, case, g, data, ringkas, bahasa="id"):
    TX = TEKS[bahasa]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams.update({"figure.facecolor": PERMUKAAN, "axes.facecolor": PERMUKAAN,
                     "savefig.facecolor": PERMUKAAN, "font.family": "DejaVu Sans",
                     "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.labelsize": 10,
                     "axes.labelcolor": TINTA2, "axes.edgecolor": GARIS,
                     "axes.linewidth": 0.8, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "xtick.color": TINTA2,
                     "ytick.color": TINTA2, "legend.frameon": False,
                     "legend.fontsize": 9, "lines.linewidth": 2.0,
                     "figure.dpi": 160})

    L, s0 = case["L"], G.MAT["sigma0"]
    log_x = (L / max(case["a"], case["b"])) >= 20.0
    besaran = [("syy", "$\\sigma_{yy}$  [MPa]"),
               ("ux", "$u_x$  [mm]"), ("uy", "$u_y$  [mm]")]

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.4))
    for i, potong in enumerate(("ligamen", "sumbu")):
        d = data[potong]
        s = d["s"]
        for j, (kunci, lab) in enumerate(besaran):
            ax = axes[i, j]
            if kunci + "_ana" in d:
                ax.plot(s, d[kunci + "_ana"], color=WARNA["ana"], lw=2.4,
                        ls="--", label=TX["ana"], zorder=2)
            # FEM digambar tebal di bawah, DEM tipis di atasnya. Urutan
            # sebaliknya membuat kurva DEM menutupi FEM sepenuhnya ketika
            # keduanya berimpit, sehingga pembaca tidak dapat menilai
            # kecocokannya. Ini urutan yang sama dengan gambar benchmark yang
            # sudah ada di manuskrip.
            ax.plot(s, d[kunci + "_fem"], color=WARNA["fem"], lw=2.8,
                    label=TX["fem"], zorder=3)
            if kunci + "_dem" in d:
                ax.plot(s, d[kunci + "_dem"], color=WARNA["dem"], lw=1.5,
                        label=TX["dem"], zorder=5)
            # jangkar eksak
            if kunci == "syy" and potong == "ligamen":
                # Garis sigma_0 sebagai acuan medan jauh. Tidak ada tanda Kt:
                # yang dinilai adalah medannya terhadap FEM, bukan satu skalar
                # terhadap nilai pelat tak hingga.
                ax.axhline(s0, color=TINTA3, lw=0.9, ls=":", zorder=1)
            if kunci == "syy" and potong == "sumbu":
                ax.plot([s[0]], [0.0], marker="o", ms=8, mfc="none",
                        mec=WARNA["ana"], mew=2.0, ls="none",
                        label="bebas traksi: $\\sigma_{yy}(0,b)=0$", zorder=5)
                ax.axhline(s0, color=TINTA3, lw=0.9, ls=":", zorder=1)
            if log_x:
                ax.set_xscale("log")
            ax.set_xlim(s[0], s[-1])
            ax.set_xlabel(f"{GARIS_POTONG[potong]['simbol']}  [mm]")
            ax.set_title(lab, loc="left", pad=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(True, color=GARIS, lw=0.7)
            ax.set_axisbelow(True)
            if j == 0:
                ax.text(-0.22, 0.5,
                        GARIS_POTONG[potong]["nama_en" if bahasa == "en" else "nama"],
                        transform=ax.transAxes, rotation=90, va="center",
                        ha="center", fontsize=10.5, color=TINTA,
                        fontweight="bold")
            if (i, j) == (0, 0):
                ax.legend(loc="upper right")
        # Panel yang wajib nol. Skalanya dipaksa ke skala perpindahan fisik,
        # tidak dibiarkan otomatis. Tanpa itu matplotlib memperbesar sisa
        # pembulatan pada orde 1e-21 mm sampai memenuhi panel, sehingga derau
        # mesin terbaca seperti sinyal. Nilai mutlak terbesarnya dilaporkan
        # sebagai angka, yang merupakan cara yang jujur untuk menyatakannya.
        k_nol, nm_nol = ((2, "uy") if potong == "ligamen" else (1, "ux"))
        ax = axes[i, k_nol]
        skala = 0.02 * s0 * L / G.MAT["E"]
        ax.set_ylim(-skala, skala)
        puncak = max(float(np.nanmax(np.abs(d[nm_nol + "_" + k])))
                     for k in ("fem", "dem", "ana") if nm_nol + "_" + k in d)
        ax.text(0.5, 0.30,
                TX["nol"] + "\n"
                + TX["terbesar"].format(v=puncak,
                                        r=puncak / (s0 * L / G.MAT["E"]))
                + " $\\sigma_0 L / E$.",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
                color=TINTA3,
                bbox=dict(fc=PERMUKAAN, ec="none", alpha=0.85, pad=3))

    sub = (TX["sub"].format(L=L, a=case["a"], b=case["b"], E=G.MAT["E"],
                            nu=G.MAT["nu"], s0=s0)
           + (TX["err"].format(es=100 * ringkas["e_syy_ligamen"],
                               eu=100 * ringkas["e_ux_ligamen"])
              if "e_syy_ligamen" in ringkas else TX["belum"]))
    H = fig.get_size_inches()[1]
    nm_kasus = (case.get("nama_en", case["nama"]) if bahasa == "en"
                else case["nama"])
    fig.text(0.012, 1.0 - 0.30 / H, TX["judul"].format(n=nm_kasus), color=TINTA,
             fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.012, 1.0 - 0.58 / H, sub, color=TINTA2, fontsize=9.0,
             ha="left", va="top")
    fig.tight_layout(rect=[0.02, 0, 1, 1.0 - 0.95 / H])
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{nama}_profil{'_en' if bahasa == 'en' else ''}.png")
    fig.savefig(p, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  tersimpan: {p}")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kasus")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ansatz", default="log", choices=("log", "skala", "baku"))
    ap.add_argument("--tag", default="",
                    help="akhiran nama berkas hasil, misalnya _pendek")
    ap.add_argument("--bahasa", default="id", choices=("id", "en"))
    ap.add_argument("--tanpa-gambar", dest="gambar", action="store_false")
    args = ap.parse_args()

    baris = []
    for nama in G.perluas(args.kasus):
        r = satu_kasus(nama, args.seed, args.ansatz, args.gambar, args.tag,
                       args.bahasa)
        if r is not None:
            baris.append(r)
    if not baris:
        raise SystemExit("tidak ada kasus yang bisa diproses")
    os.makedirs(OUT, exist_ok=True)
    kunci = []
    for r in baris:
        for k in r:
            if k not in kunci:
                kunci.append(k)
    p = os.path.join(OUT, "ringkas_profil.csv")
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(kunci)
        for r in baris:
            w.writerow([r.get(k, "") for k in kunci])
    print(f"\ntersimpan: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
