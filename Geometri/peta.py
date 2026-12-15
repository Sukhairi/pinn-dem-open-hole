"""Peta medan: DEM terhadap FEM dan analitik, untuk setiap kasus lubang.

Tata letaknya sengaja sama dengan `DEM/plot_terpilih_vs_fem_vpinn.py`, yang
menghasilkan gambar perbandingan pada benchmark 6 mm dan sudah masuk manuskrip,
supaya gambar kasus studi terbaca sebagai kelanjutan gambar itu, bukan sebagai
jenis gambar yang lain. Satu gambar per besaran, dua baris:

    baris 1   DEM | FEM | analitik              satu skala warna bersama
    baris 2   DEM - FEM | profil 1D | perbesaran dekat fitur

Kolom analitik hanya muncul untuk lubang lingkaran, karena hanya di sana ada
medan tertutup yang layak dipakai. Untuk ellips, kolom itu dihilangkan dan
jangkar analitiknya, yaitu sigma_0 (1 + 2 a / b) di puncak, muncul sebagai satu
tanda pada panel profil. Alasannya ada di `analitik.py`.

Tiga hal yang berbeda dari berkas 6 mm, semuanya karena geometrinya berubah.

1. Fiturnya ellips, bukan lingkaran, jadi tutup fitur dan uji "di dalam fitur"
   memakai (x/a)^2 + (y/b)^2 < 1.

2. Referensi kasus studi tidak menyimpan konektivitas elemen, hanya koordinat
   node P1. Segitiganya karena itu dibangun ulang dengan Delaunay atas node
   yang sama, lalu segitiga yang jatuh di dalam fitur dibuang. Untuk himpunan
   titik yang berasal dari mesh segitiga yang sah, Delaunay mengembalikan
   triangulasi yang sah pula atas lambung cembungnya, dan satu-satunya bagian
   yang bukan domain adalah fitur yang dipotong itu. Tidak ada referensi yang
   perlu dibuat ulang.

3. Semua besaran dibaca pada node FEM yang sama, jadi selisih titik demi titik
   memang selisih di titik yang sama, bukan selisih yang sudah diinterpolasi.

Perintah:

    python peta.py <kasus|kelompok> [--seed 0] [--ansatz log] [--cmap jet]

Keluarannya di `peta/`: tiga gambar per kasus, `<kasus>_ux.png`,
`<kasus>_uy.png`, `<kasus>_syy.png`.
"""

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G            # noqa: E402
import analitik as A              # noqa: E402
import profil as P                # noqa: E402

OUT = os.path.join(HERE, "peta")

# palet dan warna kurva persis seperti berkas 6 mm, supaya kedua kumpulan
# gambar dapat diletakkan berdampingan tanpa terbaca sebagai dua gaya
PERMUKAAN, TINTA, TINTA2, SUMBU = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7"
C_FEM, C_ANA, C_DEM = "black", "#0a7a34", "#1a3fd6"
CMAP_DIFF = "bwr"

# Label dua bahasa. Manuskrip berbahasa Inggris dan gambar benchmark 6 mm yang
# sudah ada di dalamnya memakai kosakata di kolom "en", jadi gambar baru yang
# masuk ke manuskrip harus memakai kosakata yang sama persis, bukan
# terjemahannya sendiri.
TEKS = {
    "id": dict(fem="FEM (FEniCSx)", ana="analitik Kirsch", dem="DEM",
               selisih="Selisih titik demi titik", maks="maks |selisih|",
               sat_sel="selisih", profil="Profil 1D", zoom="Perbesaran dekat fitur",
               sp_y="sepanjang y = 0", sp_x="sepanjang x = 0",
               par="parameter", err="error", thd="terhadap FEM",
               jendela="peta", seluruh="seluruh domain",
               jend="jendela {W:g} mm dari domain {L:g} mm",
               potong="skala warna dipotong di {c:g} sigma_0 = {b:g} MPa, "
                      "puncak sebenarnya {h:.1f} MPa",
               belum="DEM belum ada"),
    "en": dict(fem="FEM", ana="Kirsch analytical", dem="DEM",
               selisih="Point-wise error", maks="max |difference|",
               sat_sel="difference", profil="1D profile", zoom="Zoom near the hole",
               sp_y="along y = 0", sp_x="along x = 0",
               par="params", err="error", thd="against FEM",
               jendela="map", seluruh="full domain",
               jend="{W:g} mm window of the {L:g} mm domain",
               potong="colour scale capped at {c:g} sigma_0 = {b:g} MPa, "
                      "true peak {h:.1f} MPa",
               belum="DEM not available"),
}

BESARAN = {
    "ux":  dict(sym="$u_x$", unit="mm", kunci="ux", fem="ux_fem", garis="y0"),
    "uy":  dict(sym="$u_y$", unit="mm", kunci="uy", fem="uy_fem", garis="x0"),
    "syy": dict(sym="$\\sigma_{yy}$", unit="MPa", kunci="syy",
                fem="syy_fem", garis="y0"),
}


# ----------------------------------------------------------------------
def triangulasi(xy, a, b):
    """Delaunay atas node FEM, segitiga di dalam fitur dibuang.

    Dua uji dipakai, bukan satu. Pusat massa di dalam fitur menangkap segitiga
    yang seluruhnya menutupi lubang. Titik tengah sisi di dalam fitur menangkap
    segitiga panjang yang melompati lubang sementara pusat massanya kebetulan
    jatuh di luar. Tanpa uji kedua, satu atau dua segitiga pelompat lolos dan
    menggambar kontur palsu melintasi lubang.
    """
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    t = tri.triangles
    x, y = xy[:, 0], xy[:, 1]

    def di_dalam(px, py):
        return (px / a) ** 2 + (py / b) ** 2 < 1.0 - 1e-12

    buang = di_dalam(x[t].mean(1), y[t].mean(1))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        buang |= di_dalam(0.5 * (x[t[:, i]] + x[t[:, j]]),
                          0.5 * (y[t[:, i]] + y[t[:, j]]))
    tri.set_mask(buang)
    return tri, int(buang.sum())


def tutup_fitur(ax, a, b, warna=PERMUKAAN):
    """Menutup seperempat ellips supaya tidak ada kontur yang bocor ke sana."""
    th = np.linspace(0.0, 0.5 * np.pi, 400)
    ax.fill(np.concatenate([[0.0], a * np.cos(th), [0.0]]),
            np.concatenate([[0.0], b * np.sin(th), [0.0]]),
            color=warna, zorder=3, lw=0)
    ax.plot(a * np.cos(th), b * np.sin(th), color=SUMBU, lw=0.9, zorder=4)


def _tick_cb(cb, lo, hi, n=8, gaya="fixed"):
    ticks = np.linspace(lo, hi, n)
    rentang = max(abs(lo), abs(hi)) or 1.0
    if gaya == "sig":
        fmt = "{:.3g}"
    elif rentang >= 10:
        fmt = "{:.1f}"
    elif rentang >= 1:
        fmt = "{:.3f}"
    else:
        fmt = "{:." + str(max(4, int(np.ceil(-np.log10(rentang))) + 4)) + "f}"
    cb.set_ticks(ticks)
    cb.set_ticklabels([fmt.format(t) for t in ticks])
    cb.outline.set_edgecolor(SUMBU)


def panel_medan(fig, ax, tri, v, levels, cmap, judul, sym, unit, a, b, W,
                gaya="fixed"):
    cf = ax.tricontourf(tri, v, levels=levels, cmap=cmap, extend="both")
    tutup_fitur(ax, a, b)
    ax.set_aspect("equal")
    ax.set_xlim(-0.02 * W, 1.02 * W)
    ax.set_ylim(-0.02 * W, 1.02 * W)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(judul, fontweight="bold", color=TINTA, fontsize=10.5)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(f"{sym} ({unit})", color=TINTA2, fontsize=9)
    _tick_cb(cb, levels[0], levels[-1], gaya=gaya)


def panel_selisih(fig, ax, tri, d, m, judul, unit, a, b, W, lab_sel="selisih"):
    cf = ax.tricontourf(tri, d, levels=np.linspace(-m, m, 41), cmap=CMAP_DIFF,
                        norm=TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m),
                        extend="both")
    tutup_fitur(ax, a, b)
    ax.set_aspect("equal")
    ax.set_xlim(-0.02 * W, 1.02 * W)
    ax.set_ylim(-0.02 * W, 1.02 * W)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(judul, fontweight="bold", color=TINTA, fontsize=10.5)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(f"{lab_sel} ({unit})", color=TINTA2, fontsize=9)
    _tick_cb(cb, -m, m, n=7, gaya="sig")


def panel_profil(ax, s, kurva, xlab, ylab, judul, xlim, jangkar=None,
                 log_x=False):
    for nm, (v, warna, ls, lw) in kurva.items():
        ax.plot(s, v, color=warna, ls=ls, lw=lw, label=nm)
    if jangkar is not None:
        ax.plot([jangkar[0]], [jangkar[1]], marker="o", ms=9, mfc="none",
                mec=C_ANA, mew=2.0, ls="none", label=jangkar[2])
    if log_x:
        ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(judul, fontweight="bold", color=TINTA, fontsize=10.5)
    ax.grid(True, ls=":", alpha=0.7)


def node_garis(xy, garis, L, bahasa="id"):
    TX = TEKS[bahasa]
    if garis == "y0":
        m = np.abs(xy[:, 1]) < 1e-8 * L
        s = xy[m, 0]
        lab = f"x (mm) {TX['sp_y']}"
    else:
        m = np.abs(xy[:, 0]) < 1e-8 * L
        s = xy[m, 1]
        lab = f"y (mm) {TX['sp_x']}"
    o = np.argsort(s)
    return m, o, s[o], lab


def rel_l2(a, b):
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float("nan")


# ----------------------------------------------------------------------
def satu_kasus(nama, seed=0, ansatz="log", cmap="jet", cap=0.0, tag="",
               bahasa="id"):
    TX = TEKS[bahasa]
    case = G.KASUS[nama]
    if case["kind"] != "hole":
        print(f"\n=== {nama} === dilewati: baru mendukung kasus lubang.")
        return
    a, b, L = case["a"], case["b"], case["L"]
    print(f"\n=== {nama}: {case['nama']} ===")

    p_ref = os.path.join(HERE, "referensi", f"{nama}.npz")
    if not os.path.exists(p_ref):
        print(f"  referensi FEM belum ada: {p_ref}")
        print(f"  jalankan dulu: python referensi_fem.py solve {nama}")
        return
    ref = np.load(p_ref)
    xy = np.asarray(ref["nodes"], dtype=float)
    tri, n_buang = triangulasi(xy, a, b)
    print(f"  FEM  : {len(xy)} node, {len(tri.triangles) - n_buang} segitiga "
          f"dipakai, {n_buang} dibuang karena jatuh di dalam fitur")

    net, D, p_dem = P.muat_dem(nama, seed, ansatz, tag)
    dem = None
    if net is not None:
        dem = P.dem_pada_garis(net, D, case, xy)
        n_par = sum(q.numel() for q in net.parameters())
        print(f"  DEM  : {os.path.basename(p_dem)}, {n_par} parameter")
    else:
        print("  DEM  : belum ada, gambar hanya FEM dan analitik")
        n_par = 0

    ana = A.medan(nama, xy[:, 0], xy[:, 1])
    print(f"  ana  : {'Kirsch medan lengkap' if ana is not None else 'hanya jangkar Kt'}")

    # Jendela tampilan peta. Pada L / fitur = 180 seluruh konsentrasi tegangan
    # tinggal di sudut selebar 3 mm dari pelat 180 mm, sehingga peta seluruh
    # domain hanya menghasilkan bujur sangkar berwarna tunggal. Itu bukan cacat
    # gambar melainkan temuan skala yang sudah terdokumentasi, tetapi ia membuat
    # peta tidak informatif. Karena itu peta digambar pada jendela dekat fitur
    # ketika rasionya besar, dan pada seluruh domain ketika rasionya kecil,
    # sehingga kasus 6 mm tetap tampil persis seperti gambar benchmark lama.
    fitur = max(a, b)
    W = L if L / fitur < 20.0 else min(L, 10.0 * fitur)
    dalam = (xy[:, 0] <= W) & (xy[:, 1] <= W)
    ket_jendela = (TX["seluruh"] if W >= L else TX["jend"].format(W=W, L=L))
    print(f"  peta : {ket_jendela}, {int(dalam.sum())} node di dalamnya")

    os.makedirs(OUT, exist_ok=True)
    for key, q in BESARAN.items():
        sym, unit, k = q["sym"], q["unit"], q["kunci"]
        v_fem = np.asarray(ref[q["fem"]], dtype=float)
        panel_atas = [(v_fem, f"{TX['fem']}: {sym}")]
        if dem is not None:
            panel_atas.insert(0, (dem[k], f"{TX['dem']}: {sym}"))
        if ana is not None:
            panel_atas.append((ana[k], f"{TX['ana']}: {sym}"))

        # Rentang warna dibaca di dalam jendela saja. Bila dibaca di seluruh
        # domain, medan perpindahan yang tumbuh ke tepi jauh akan menghabiskan
        # seluruh rentang dan jendela dekat fitur kembali tampak seragam.
        lo = min(float(v[dalam].min()) for v, _ in panel_atas)
        hi = max(float(v[dalam].max()) for v, _ in panel_atas)
        # Pemotongan skala warna, opsional, hanya untuk tegangan. Pada Kt yang
        # besar puncaknya menghabiskan skala: untuk Ellips A puncaknya 5 sigma_0
        # sementara hampir seluruh jendela berada antara 1 dan 1.5 sigma_0,
        # sehingga peta terbaca sebagai satu warna. Dengan cap, skala dipotong
        # di cap * sigma_0 dan daerah di atasnya masuk segitiga "extend", jadi
        # struktur medan transisi terlihat. Nilai puncak yang sebenarnya tetap
        # terbaca pada panel profil dan pada judul, jadi tidak ada informasi
        # yang hilang, hanya dipindah tempat bacanya.
        dipotong = ""
        if cap > 0.0 and unit == "MPa":
            batas = cap * G.MAT["sigma0"]
            if hi > batas:
                dipotong = "   [" + TX["potong"].format(c=cap, b=batas, h=hi) + "]"
                hi = batas
        if hi - lo < 1e-30:
            lo, hi = lo - 1.0, hi + 1.0
        levels = np.linspace(lo, hi, 26)

        panel_bawah = []
        if dem is not None:
            d = dem[k] - v_fem
            u_d = unit
            if unit == "mm":                  # nm terbaca lebih baik dari 1e-6 mm
                d, u_d = d * 1e6, "nm"
            panel_bawah.append((d, u_d, "DEM"))
        m = max([float(np.abs(d[dalam]).max()) for d, _, _ in panel_bawah]
                or [1.0])
        if m <= 0.0:
            m = 1.0

        ncol = max(len(panel_atas), len(panel_bawah) + 2)
        fig, axes = plt.subplots(2, ncol, figsize=(4.9 * ncol, 8.4),
                                 squeeze=False)
        fig.patch.set_facecolor(PERMUKAAN)
        gaya = "sig" if unit == "mm" else "fixed"
        for ax, (v, t) in zip(axes[0], panel_atas):
            panel_medan(fig, ax, tri, v, levels, cmap, t, sym, unit, a, b, W,
                        gaya)
        for ax in axes[0][len(panel_atas):]:
            ax.axis("off")

        for ax, (d, u_d, nm) in zip(axes[1], panel_bawah):
            panel_selisih(fig, ax, tri, d, m,
                          f"{TX['selisih']}: {nm} $-$ FEM\n"
                          f"{TX['maks']} = {np.abs(d[dalam]).max():.4g} {u_d}",
                          u_d, a, b, W, TX["sat_sel"])

        # profil dan perbesaran, dibaca pada node FEM yang sama
        mgar, urut, s, xlab = node_garis(xy, q["garis"], L, bahasa)
        kurva = {TX["fem"]: (v_fem[mgar][urut], C_FEM, "-", 2.6)}
        if ana is not None:
            kurva[TX["ana"]] = (ana[k][mgar][urut], C_ANA, "--", 1.8)
        if dem is not None:
            kurva[TX["dem"]] = (dem[k][mgar][urut], C_DEM, "-", 1.6)
        s0 = a if q["garis"] == "y0" else b
        lebar = a if q["garis"] == "y0" else b
        # Tidak ada tanda jangkar Kt. Untuk kasus ellips yang dinilai adalah
        # medannya terhadap FEM, bukan satu skalar di satu titik terhadap nilai
        # pelat tak hingga yang memang tidak berlaku pada pelat berhingga.
        jangkar = None
        i0 = len(panel_bawah)
        log_x = (L / s0) >= 20.0
        panel_profil(axes[1][i0], s, kurva, xlab, f"{sym} ({unit})",
                     f"{TX['profil']} {sym}", (s0, L), jangkar, log_x)
        axes[1][i0].legend(frameon=True, framealpha=0.9, fontsize=8.5)
        panel_profil(axes[1][i0 + 1], s, kurva, xlab, f"{sym} ({unit})",
                     f"{TX['zoom']}: {sym}", (s0, s0 + lebar),
                     jangkar)
        dekat = (s >= s0) & (s <= s0 + lebar)
        nilai = np.concatenate([v[dekat] for v, _, _, _ in kurva.values()])
        pad = 0.06 * (nilai.max() - nilai.min() + 1e-30)
        axes[1][i0 + 1].set_ylim(nilai.min() - pad, nilai.max() + pad)
        for ax in axes[1][i0 + 2:]:
            ax.axis("off")

        nm_kasus = (case.get("nama_en", case["nama"]) if bahasa == "en"
                    else case["nama"])
        judul = f"{sym}: {nm_kasus}"
        if dem is not None:
            judul += (f"   ({TX['dem']} {n_par} {TX['par']}, {TX['err']} "
                      f"{100 * rel_l2(dem[k], v_fem):.4f} % {TX['thd']}")
            if ana is not None:
                judul += (f"   |   {TX['ana']}, {TX['err']} "
                          f"{100 * rel_l2(ana[k], v_fem):.4f} %")
            judul += ")"
        elif ana is not None:
            judul += (f"   ({TX['ana']}, {TX['err']} "
                      f"{100 * rel_l2(ana[k], v_fem):.4f} % {TX['thd']}; {TX['belum']})")
        else:
            judul += f"   ({TX['belum']})"
        judul += f"   [{TX['jendela']}: {ket_jendela}]" + dipotong
        fig.suptitle(judul, fontsize=12.5, color=TINTA, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        akhiran = f"_cap{cap:g}" if dipotong else ""
        akhiran += "_en" if bahasa == "en" else ""
        p = os.path.join(OUT, f"{nama}_{key}{akhiran}.png")
        fig.savefig(p, dpi=150, facecolor=PERMUKAAN, bbox_inches="tight")
        plt.close(fig)
        print(f"  tersimpan: {p}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kasus")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ansatz", default="log", choices=("log", "skala", "baku"))
    ap.add_argument("--cmap", default="jet")
    ap.add_argument("--tag", default="",
                    help="akhiran nama berkas hasil, misalnya _pendek")
    ap.add_argument("--bahasa", default="id", choices=("id", "en"),
                    help="label gambar. Pakai en untuk gambar yang masuk "
                         "manuskrip berbahasa Inggris.")
    ap.add_argument("--cap", type=float, default=0.0,
                    help="potong skala warna tegangan di CAP kali sigma_0. "
                         "0 berarti tanpa pemotongan, yaitu perilaku baku dan "
                         "sama dengan gambar benchmark 6 mm.")
    args = ap.parse_args()
    for nama in G.perluas(args.kasus):
        satu_kasus(nama, args.seed, args.ansatz, args.cmap, args.cap,
                   args.tag, args.bahasa)
    return 0


if __name__ == "__main__":
    sys.exit(main())
