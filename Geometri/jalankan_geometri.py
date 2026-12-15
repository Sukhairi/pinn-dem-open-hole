"""Runner for the case studies: satu berkas yang Anda jalankan.

Model yang dilatih adalah model terpilih dari studi ablasi, tanpa perubahan:
bentuk energi (DEM), ansatz keras, 5 lapis 64 neuron, aktivasi tanh, Adam 4000
lalu L-BFGS 12000, float64. Yang berubah hanya geometrinya.

Delapan kasus. Lima pada pelat 180 mm:

    lingkaran   lubang lingkaran R = 1 mm
    ellipsA     ellips sumbu-x 1 mm, sumbu-y 0.5 mm      (Inglis Kt = 5)
    ellipsB     ellips sumbu-x 1 mm, sumbu-y 2 mm        (Inglis Kt = 2)
    unotch      U-notch tepi kanan, radius 1 mm
    vnotch      V-notch tepi kanan, sudut total 90 derajat

dan tiga pada pelat 6 mm, yaitu benchmark lama studi ablasi, dipakai atas saran
promotor sebagai pembanding kedua dengan fitur yang sama tetapi rasio L / a 6
alih-alih 180:

    lingkaran6  ellipsA6  ellipsB6

Nama kelompok boleh dipakai di posisi nama kasus: `besar`, `kecil`, `aktif`
(kecil lalu besar tanpa notch), `semua`.

Perintah:

    python jalankan_geometri.py check
        Uji kuadratur untuk kelima kasus terhadap bentuk tertutup luas dan
        momen pertama, plus uji medan seragam pada jaringan. Tidak melatih apa
        pun. Jalankan ini lebih dulu; bila ada yang GAGAL, jangan melatih.

    python jalankan_geometri.py ambang <kasus>
        Tangga jumlah titik untuk menetapkan ambang kuadratur pada geometri
        tersebut, dibaca dari celah kuadratur. Murah, dan wajib dijalankan pada
        setiap geometri baru sebelum sapuan penuh. Ambang yang sudah terukur:
        unotch memerlukan n_rho = 48, karena pada 24, 32 dan 40 celahnya masih
        +8.96e+03, +1.04e+04 dan +4.54e+02 sedangkan pada 48 celahnya -1.70e-08.
        Ambangnya adalah fungsi ketajaman fitur, jadi ia harus diukur, bukan
        diasumsikan.

    python jalankan_geometri.py run <kasus> [--seeds 0-4] [--cepat]
        Melatih model pada satu kasus. Satu berkas hasil per seed di
        hasil_geometri/<kasus>/. Aman diulang: seed yang hasilnya sudah ada
        dilewati. `--cepat` memakai anggaran eksplorasi untuk uji coba.

    python jalankan_geometri.py semua [kelompok] [--seeds 0-4]
        Beberapa kasus berurutan. Kelompok bakunya `aktif`, yaitu ketiga kasus
        6 mm lalu ketiga kasus 180 mm, tanpa notch.

    python jalankan_geometri.py jadwal <kasus>
        Sapuan enam sel: laju belajar {3e-3, 1e-3, 3e-4} kali panjang fase Adam
        {1200, 4000}. Wajib sebelum sapuan penuh pada rasio L/R = 180, karena
        jadwal yang diwarisi dari benchmark 6 mm terbukti gagal di sana.
        Kriterianya energi terendah, bukan SCF, karena energi terbatas di bawah
        dan tidak memerlukan referensi.

    python jalankan_geometri.py periksa_ref [kasus]
        Memvalidasi berkas referensi FEniCSx sebelum dipakai: kunci array,
        satuan panjang, satuan tegangan, satuan perpindahan, tidak ada node di
        dalam fitur yang dibuang, dan SCF terhadap pembanding analitik.
        Jalankan ini setiap kali sebuah referensi baru selesai dibuat.

    python jalankan_geometri.py ringkas
        Tabel ringkasan seluruh hasil yang sudah ada, dipimpin error medan
        terhadap FEM. SCF ada di dalamnya sebagai diagnostik, bukan kriteria.

    python banding.py <kasus|kelompok>
        Berkas terpisah. Tabel error medan terhadap FEM pada tiga himpunan
        node: seluruh node, node dekat fitur, dan node tepat di batas fitur.
        Ini kriteria penilaian untuk kasus ellips.

    python profil.py <kasus|kelompok> [--seed 0]
        Berkas terpisah. Profil sigma_yy, u_x dan u_y sepanjang ligamen y = 0
        dan sepanjang sumbu simetri x = 0, DEM terhadap FEM terhadap analitik,
        sebagai CSV dan gambar enam panel di `profil/`.

Referensi FEM bersifat opsional. Bila `referensi/<kasus>.npz` ada, error medan
terhadap FEM ikut dilaporkan; bila belum ada, run tetap berjalan dan melaporkan
besaran yang tidak memerlukan referensi: SCF dari busur fitur, tegangan pada
jarak tetap dari apeks, celah kuadratur, energi akhir, dan traksi pada fitur.
Itu cukup untuk menetapkan ambang titik dan memeriksa kewarasan sebelum
referensi tersedia.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G           # noqa: E402
import dem_model as D            # noqa: E402

OUT = os.path.join(HERE, "hasil_geometri")
REF = os.path.join(HERE, "referensi")

# Konfigurasi model terpilih, Bagian 9.7 manuskrip.
MODEL = dict(layers=5, neurons=64, act="tanh", optimizer="adam_lbfgs",
             adam_iters=4000, lbfgs_iters=12000, lr=3e-3,
             patience=100000, log_every=500, max_seconds=9000,
             ansatz="log")
MODEL_CEPAT = dict(MODEL, adam_iters=1500, lbfgs_iters=3000, max_seconds=2500)

# Aturan kuadratur produksi untuk kasus geometri. Blok dekat memikul sebagian
# besar titik karena di sanalah medannya bervariasi; dua persegi panjang jauh
# cukup dengan aturan kasar karena medannya mulus di sana.
QUAD = dict(n_rho=48, n_theta=48, n_far=24, rho_power=2.0, n_edge=240)

# `--cepat` HANYA memperpendek anggaran iterasi, tidak memperkasar aturan
# kuadratur. Alasannya terukur: pada kasus unotch, tangga `ambang` memberi celah
# kuadratur +8.96e+03, +1.04e+04 dan +4.54e+02 pada n_rho 24, 32 dan 40, lalu
# -1.70e-08 pada n_rho 48. Di bawah 48 energi diskretnya tidak terbatas di bawah
# dan run menghasilkan medan yang percaya diri tetapi salah. Aturan yang lebih
# kasar karena itu bukan versi yang lebih murah dari aturan produksi, melainkan
# aturan yang berbeda dan tidak sah.
QUAD_CEPAT = dict(QUAD)


def _t(a, grad=False):
    x = torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64)
    if grad:
        x.requires_grad_(True)
    return x


# ----------------------------------------------------------------------
def siapkan(nama, quad=None):
    """Konfigurasi dem_model untuk kasus ini dan bangun aturan kuadraturnya."""
    case = G.KASUS[nama]
    quad = QUAD if quad is None else quad
    D.configure(E=G.MAT["E"], nu=G.MAT["nu"], sigma0=G.MAT["sigma0"],
                R=case.get("a", case.get("rn")), L=case["L"])
    g, xy, w = G.domain_points(case, quad["n_rho"], quad["n_theta"],
                               quad["n_far"], quad["rho_power"])
    b = G.boundary_points(g, quad["n_edge"])
    q = dict(xy_dom=_t(xy, True), w_dom=_t(w).unsqueeze(1),
             xy_top=_t(b["xy_top"], True), w_top=_t(b["w_top"]).unsqueeze(1),
             xy_right=_t(b["xy_right"], True), w_right=_t(b["w_right"]).unsqueeze(1),
             xy_hole=_t(b["xy_hole"], True), w_hole=_t(b["w_hole"]).unsqueeze(1),
             n_hole=_t(b["n_hole"]),
             xy_left=_t(b["xy_left"], True), w_left=_t(b["w_left"]).unsqueeze(1),
             xy_bot=_t(b["xy_bot"], True), w_bot=_t(b["w_bot"]).unsqueeze(1),
             n_dom=len(w), n_rho=quad["n_rho"], n_theta=quad["n_theta"],
             n_edge=quad["n_edge"])
    return case, g, q


def _sigma(net, xy):
    """sigma_xx, sigma_yy, sigma_xy tak berdimensi pada titik-titik xy."""
    x = _t(xy, True)
    out = D.stresses(net, x)
    return [v.detach().cpu().numpy().ravel() for v in out[2:5]]


def besaran_titik(net, g):
    """SCF dari busur fitur dan tegangan pada jarak tetap dari apeks."""
    xy_arc, xy_probe = G.probe_points(g)
    _, syy_arc, _ = _sigma(net, xy_arc)
    _, syy_probe, _ = _sigma(net, xy_probe)
    k = int(np.argmax(syy_arc))
    return dict(scf_busur=float(syy_arc.max()),
                scf_busur_x=float(xy_arc[k, 0] * g.L),
                scf_busur_y=float(xy_arc[k, 1] * g.L),
                syy_probe=float(syy_probe[0]),
                probe_x=float(xy_probe[0, 0] * g.L),
                syy_apeks=float(syy_arc[0] if g.kind == "hole" else syy_arc[-1]))


def celah_kuadratur(net, case, quad):
    """Integrasi ulang jaringan terlatih pada aturan tiga kali lebih halus.

    Ini detektor energi diskret yang divergen, Bagian 9.3 manuskrip. Biayanya
    satu forward pass dan tidak ada pelatihan ulang.
    """
    g, xy, w = G.domain_points(case, 3 * quad["n_rho"], 3 * quad["n_theta"],
                               3 * quad["n_far"], quad["rho_power"])
    b = G.boundary_points(g, 3 * quad["n_edge"])
    qf = dict(xy_dom=_t(xy, True), w_dom=_t(w).unsqueeze(1),
              xy_top=_t(b["xy_top"], True), w_top=_t(b["w_top"]).unsqueeze(1))
    Pi, _, _ = D.Objective(qf).energy(net)
    return float(Pi.detach())


def traksi_fitur(net, q):
    """rms traksi pada batas fitur, yang pada DEM hanya dipenuhi variasional."""
    sxx, syy, sxy = D.stresses(net, q["xy_hole"])[2:5]
    nx, ny = q["n_hole"][:, 0:1], q["n_hole"][:, 1:2]
    tx = sxx * nx + sxy * ny
    ty = sxy * nx + syy * ny
    return float(torch.sqrt(torch.mean(tx ** 2 + ty ** 2)).detach())


def muat_referensi(nama):
    p = os.path.join(REF, f"{nama}.npz")
    return np.load(p) if os.path.exists(p) else None


def error_terhadap_fem(net, ref, case):
    """Error L2 relatif pada node FEM, definisi yang sama dengan studi ablasi."""
    L, s0, E = case["L"], G.MAT["sigma0"], G.MAT["E"]
    xy = ref["nodes"] / L
    sxx, syy, sxy = _sigma(net, xy)
    u_ref = D.U_REF
    pred = net(_t(xy)).detach().cpu().numpy()
    ux, uy = pred[:, 0] * u_ref, pred[:, 1] * u_ref

    def rel(a, b):
        nb = np.linalg.norm(b)
        return float(np.linalg.norm(a - b) / nb) if nb > 0 else float("nan")

    return dict(e_ux=rel(ux, ref["ux_fem"]), e_uy=rel(uy, ref["uy_fem"]),
                e_sxx=rel(sxx * s0, ref["sxx_fem"]),
                e_syy=rel(syy * s0, ref["syy_fem"]),
                e_sxy=rel(sxy * s0, ref["sxy_fem"]),
                scf_fem=float(ref["syy_fem"].max() / s0))


# ----------------------------------------------------------------------
def perintah_check(args):
    print("1. Kuadratur geometri terhadap bentuk tertutup\n")
    ok = G.selftest()
    print("\n2. Medan seragam pada setiap kasus")
    print("   Energi regangan medan uniaksial seragam sigma_yy = 1 harus sama")
    print("   dengan 0.5 * luas domain / (1) dalam satuan tak berdimensi.\n")
    for nama in G.KASUS:
        case, g, q = siapkan(nama, QUAD_CEPAT)
        net = _JaringanSeragam()
        U = D.Objective(q).energy(net)[1]
        luas = float(q["w_dom"].sum())
        # medan uniaksial: eps_yy = 1, eps_xx = -nu, energi = 0.5 * 1 * 1 * luas
        target = 0.5 * luas
        e = abs(float(U) - target) / target
        print(f"  {nama:10s} n_dom={q['n_dom']:6d}  luas={luas:.12f}  "
              f"U={float(U):.12f}  e={e:.2e}  {'OK' if e < 1e-12 else 'GAGAL'}")
        ok &= e < 1e-12
    print("\n3. Referensi FEM")
    for nama in G.KASUS:
        r = muat_referensi(nama)
        print(f"  {nama:10s} {'ada, ' + str(len(r['nodes'])) + ' node' if r is not None else 'belum ada'}")
    print("\nCHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


class _JaringanSeragam(torch.nn.Module):
    """u = -nu * x, v = y. Medan uniaksial eksak, dipakai sebagai uji integrasi."""

    def forward(self, xy):
        return torch.stack([-D.NU * xy[:, 0], xy[:, 1]], dim=1)



def perintah_periksa_ref(args):
    """Memvalidasi berkas referensi FEM sebelum dipakai menilai apa pun.

    Ketidakcocokan satuan adalah mode kegagalan yang paling mahal dalam proyek
    ini: studi PINN awal melaporkan lantai error perpindahan 65 % semata-mata
    karena solvernya mengasumsikan E = 200000 MPa sementara referensinya dibuat
    dengan E = 71000 MPa. Pemeriksaan di bawah menangkap kelas kesalahan itu
    sebelum satu pun angka error dilaporkan.
    """
    nama_list = G.perluas(args.kasus)
    ok_all = True
    for nama in nama_list:
        case = G.KASUS[nama]
        g = G.Geometri(case)
        L, s0 = case["L"], G.MAT["sigma0"]
        print(f"\n=== {nama}: {case['nama']} ===")
        ref = muat_referensi(nama)
        if ref is None:
            print(f"  belum ada: {os.path.join(REF, nama + '.npz')}")
            ok_all = False
            continue
        ok = True
        wajib = ("nodes", "ux_fem", "uy_fem", "sxx_fem", "syy_fem", "sxy_fem")
        hilang = [k for k in wajib if k not in ref]
        if hilang:
            print(f"  GAGAL kunci hilang: {hilang}")
            print(f"  kunci yang ada: {list(ref.keys())}")
            ok_all = False
            continue
        xy = np.asarray(ref["nodes"], dtype=float)
        n = len(xy)
        print(f"  node            : {n}")
        print(f"  rentang x       : {xy[:, 0].min():.4f} .. {xy[:, 0].max():.4f} mm")
        print(f"  rentang y       : {xy[:, 1].min():.4f} .. {xy[:, 1].max():.4f} mm")

        # 1. satuan panjang: node harus dalam mm pada kotak [0, L]
        e = max(abs(xy[:, 0].max() - L), abs(xy[:, 1].max() - L))
        b1 = e < 1e-6 * L
        print(f"  satuan panjang  : tepi terjauh {max(xy[:, 0].max(), xy[:, 1].max()):.6f} mm "
              f"terhadap L = {L} mm  {'OK' if b1 else 'GAGAL, node harus dalam mm'}")
        ok &= b1

        # 2. tidak ada node di dalam fitur yang dibuang
        if g.kind == "hole":
            d = (xy[:, 0] / (case["a"])) ** 2 + (xy[:, 1] / (case["b"])) ** 2
            dalam = int((d < 1.0 - 1e-9).sum())
        else:
            X, Y = xy[:, 0] - L, xy[:, 1]
            if case["profil"] == "U":
                dalam = int((np.hypot(X, Y) < case["rn"] - 1e-9).sum())
            else:
                dalam = int(((Y < X + case["rn"] - 1e-9) & (X > -case["rn"]) & (Y >= 0)).sum())
        b2 = dalam == 0
        print(f"  node dalam fitur: {dalam}  {'OK' if b2 else 'GAGAL, geometri mesh tidak cocok'}")
        ok &= b2

        if not b1:
            print("  (pemeriksaan satuan tegangan dan perpindahan dilewati: "
                  "ukuran domain tidak cocok, jadi 'jauh dari fitur' tidak "
                  "terdefinisi pada mesh ini)")
            print("  TIDAK LOLOS")
            ok_all = False
            continue

        # 3. satuan tegangan: sigma_yy jauh dari fitur harus mendekati sigma_0
        jauh = xy[:, 1] > 0.9 * L
        syy_jauh = float(np.median(np.asarray(ref["syy_fem"])[jauh]))
        b3 = abs(syy_jauh - s0) < 0.02 * s0
        print(f"  satuan tegangan : median sigma_yy pada y > 0.9 L = {syy_jauh:.4f} MPa "
              f"terhadap sigma_0 = {s0} MPa  {'OK' if b3 else 'GAGAL, tegangan harus dalam MPa'}")
        ok &= b3

        # 4. satuan perpindahan: uy di tepi atas harus mendekati sigma_0 L / E
        uy_top = float(np.median(np.asarray(ref["uy_fem"])[jauh]))
        uy_teori = s0 * L / G.MAT["E"]
        # Toleransi 25 persen, bukan 5 persen. Pemeriksaan ini dipasang untuk
        # menangkap kesalahan SATUAN, dan kesalahan satuan berukuran orde
        # besaran: kasus yang melatarinya adalah solver yang memakai
        # E = 200000 MPa terhadap referensi E = 71000 MPa, yaitu selisih 180
        # persen. Sementara itu sigma_0 L / E hanyalah perpindahan pelat utuh,
        # sehingga lubang yang besar menaikkannya secara fisik. Terukur pada
        # ketiga kasus 6 mm, dengan setengah sumbu searah beban b = 0.5, 1 dan
        # 2 mm: +1.8, +2.8 dan +11.3 persen. Angka ketiga itu benar, bukan
        # cacat, dan toleransi 5 persen menolaknya tanpa alasan.
        b4 = abs(uy_top - uy_teori) < 0.25 * uy_teori
        print(f"  satuan perpindah: median u_y pada y > 0.9 L = {uy_top:.6f} mm "
              f"terhadap sigma_0 L / E = {uy_teori:.6f} mm  "
              f"{'OK' if b4 else 'GAGAL, perpindahan harus dalam mm dan E harus 71000 MPa'}")
        ok &= b4

        # 5. SCF dan pembandingnya
        scf = float(np.asarray(ref["syy_fem"]).max() / s0)
        kt = case["kt_analitik"]
        nm_kt = G.nama_analitik(nama)
        print(f"  SCF FEM         : {scf:.4f}" +
              (f"  terhadap {nm_kt} {kt:.2f}, selisih {100 * abs(scf - kt) / kt:.2f} %"
               if kt is not None else "  (tanpa pembanding analitik)"))
        if kt is not None and abs(scf - kt) / kt > 0.10:
            print("                    PERINGATAN: selisih di atas 10 %. Periksa "
                  "kehalusan mesh di sekitar fitur sebelum dipakai.")
        k = int(np.argmax(np.asarray(ref["syy_fem"])))
        print(f"  lokasi SCF      : ({xy[k, 0]:.4f}, {xy[k, 1]:.4f}) mm, "
              f"apeks fitur ada di ({g.apex[0] * L:.4f}, {g.apex[1] * L:.4f}) mm")
        print(f"  {'LOLOS' if ok else 'TIDAK LOLOS'}")
        ok_all &= ok
    print("\nPERIKSA REFERENSI:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def perintah_ambang(args):
    """Tangga jumlah titik, dibaca dari celah kuadratur dan SCF."""
    nama = args.kasus
    print(f"Ambang jumlah titik untuk kasus '{nama}'. "
          f"Anggaran pendek, hanya untuk membaca celah.\n")
    print(f"{'n_rho':>6s} {'n_dom':>7s} {'Pi':>16s} {'Pi_halus':>16s} "
          f"{'celah':>11s} {'SCF':>9s} {'t[s]':>6s}")
    for nr in (24, 32, 40, 48, 64):
        quad = dict(QUAD, n_rho=nr, n_theta=nr, n_far=max(12, nr // 2))
        case, g, q = siapkan(nama, quad)
        net = G.JaringanGeometri.buat(g, MODEL["layers"], MODEL["neurons"],
                                      seed=0, ansatz=MODEL["ansatz"],
                                      act=MODEL["act"])
        t0 = time.time()
        D.train(net, D.Objective(q), optimizer="adam_lbfgs",
                adam_iters=800, lbfgs_iters=1500, lr=MODEL["lr"],
                patience=MODEL["patience"], log_every=100000, max_seconds=900)
        Pi = float(D.Objective(q).energy(net)[0].detach())
        Pf = celah_kuadratur(net, case, quad)
        p = besaran_titik(net, g)
        print(f"{nr:6d} {q['n_dom']:7d} {Pi:16.9f} {Pf:16.9f} "
              f"{Pf - Pi:+11.2e} {p['scf_busur']:9.4f} {time.time() - t0:6.0f}")
    print("\nAmbangnya adalah n_rho terkecil yang celahnya sudah di orde 1e-12")
    print("atau lebih kecil DAN SCF-nya sudah tidak bergerak lagi.")
    return 0



def perintah_jadwal(args):
    """Sapuan kecil laju belajar kali panjang fase Adam.

    Dipasang karena jadwal produksi yang diwarisi dari benchmark 6 mm terbukti
    salah untuk rasio L/R = 180. Pada kasus lingkaran dengan peta input
    log-radial, jadwal pendek (Adam 1200, L-BFGS 2000) memberi SCF 3.0864 dan
    3.1210 pada dua seed terhadap referensi FEM 3.0000, sedangkan jadwal
    produksi (Adam 4000, L-BFGS 12000) memberi SCF 1.0247, yaitu medan seragam.
    Menambah iterasi memperburuk, jadi yang perlu dicari adalah jadwalnya.

    Hipotesis yang diuji: laju belajar 3e-3 yang bertahan tinggi selama ribuan
    langkah Adam menghapus struktur halus di dekat fitur, dan L-BFGS kemudian
    hanya memoles medan seragam. Bila benar, laju yang lebih kecil pada fase
    Adam yang panjang akan mengembalikan SCF ke sekitar 3.
    """
    nama = args.kasus
    case, g, q = siapkan(nama)
    arc, probe = G.probe_points(g)
    ref = muat_referensi(nama)
    kt = G.KASUS[nama]["kt_analitik"]
    print(f"Sapuan jadwal untuk '{nama}'. Peta input: log-radial. "
          f"Kuadratur produksi, n_dom = {q['n_dom']}.")
    if kt is not None:
        print(f"Pembanding: {G.nama_analitik(nama)} {kt:.2f}" +
              (f", FEM {float(ref['syy_fem'].max() / G.MAT['sigma0']):.4f}"
               if ref is not None else ""))
    print(f"\n{'lr':>8s} {'adam':>6s} {'lbfgs':>6s} {'Pi':>16s} {'dPi_seragam':>12s} "
          f"{'celah':>10s} {'SCF':>8s} {'e_syy%':>8s} {'t[s]':>6s}")
    # energi medan seragam pada domain ini, sebagai garis dasar
    Pi_seragam = float(D.Objective(q).energy(_JaringanSeragam())[0].detach())
    hasil = []
    for lr in (3e-3, 1e-3, 3e-4):
        for n_adam, n_lb in ((1200, 2000), (4000, 12000)):
            net = G.JaringanGeometri.buat(g, MODEL["layers"], MODEL["neurons"],
                                          seed=0, ansatz="log", act=MODEL["act"])
            t0 = time.time()
            tr = D.train(net, D.Objective(q), optimizer="adam_lbfgs",
                         adam_iters=n_adam, lbfgs_iters=n_lb, lr=lr,
                         patience=MODEL["patience"], log_every=100000,
                         max_seconds=MODEL["max_seconds"])
            Pi = tr["parts"]["Pi"]
            Pf = celah_kuadratur(net, case, QUAD)
            p = besaran_titik(net, g)
            es = ""
            if ref is not None:
                es = f"{100 * error_terhadap_fem(net, ref, case)['e_syy']:8.4f}"
            print(f"{lr:8.1e} {n_adam:6d} {n_lb:6d} {Pi:16.9f} {Pi - Pi_seragam:+12.2e} "
                  f"{Pf - Pi:+10.1e} {p['scf_busur']:8.4f} {es:>8s} "
                  f"{time.time() - t0:6.0f}", flush=True)
            hasil.append((lr, n_adam, p["scf_busur"], Pi))
    terbaik = min(hasil, key=lambda r: r[3])
    print(f"\nEnergi terendah: lr = {terbaik[0]:.1e}, Adam {terbaik[1]}, "
          f"SCF {terbaik[2]:.4f}.")
    print("Energi terendah adalah kriteria yang benar di sini, karena ia "
          "terbatas di bawah dan tidak memerlukan referensi. Setel MODEL di "
          "berkas ini ke jadwal itu sebelum sapuan penuh.")
    return 0


def satu_run(nama, seed, quad, model, force=False):
    os.makedirs(os.path.join(OUT, nama), exist_ok=True)
    tag = "" if model.get("ansatz", "log") == "log" else f"_{model['ansatz']}"
    tag += model.get("tag", "")
    out_json = os.path.join(OUT, nama, f"{nama}{tag}_seed{seed}.json")
    if os.path.exists(out_json) and not force:
        print(f"[lewat] {nama} seed{seed}")
        return
    case, g, q = siapkan(nama, quad)
    net = G.JaringanGeometri.buat(g, model["layers"], model["neurons"],
                                  seed=seed, ansatz=model["ansatz"],
                                  act=model["act"])
    n_par = sum(p.numel() for p in net.parameters())
    t0 = time.time()
    tr = D.train(net, D.Objective(q), optimizer=model["optimizer"],
                 adam_iters=model["adam_iters"], lbfgs_iters=model["lbfgs_iters"],
                 lr=model["lr"], patience=model["patience"],
                 log_every=model["log_every"], max_seconds=model["max_seconds"])
    Pi = tr["parts"]["Pi"]
    Pf = celah_kuadratur(net, case, quad)
    rec = dict(kasus=nama, nama_kasus=case["nama"], seed=seed,
               geometri={k: v for k, v in case.items() if k != "nama"},
               n_params=n_par, n_dom=q["n_dom"], n_edge=quad["n_edge"],
               quad={k: v for k, v in quad.items()},
               model={k: v for k, v in model.items()},
               Pi_final=Pi, Pi_halus=Pf, Pi_selisih=Pf - Pi,
               final_loss=tr["final_loss"], iters=tr["iters"],
               trac_fitur_rms=traksi_fitur(net, q),
               wall_time=time.time() - t0)
    rec.update(besaran_titik(net, g))
    ref = muat_referensi(nama)
    if ref is not None:
        rec.update(error_terhadap_fem(net, ref, case))
    json.dump(rec, open(out_json, "w"), indent=1)
    torch.save(net.state_dict(), os.path.join(OUT, nama, f"{nama}{tag}_seed{seed}.pt"))
    ef = f"e_syy={100 * rec['e_syy']:.4f}%  " if "e_syy" in rec else ""
    print(f"[selesai] {nama} seed{seed}  Pi={Pi:+.9f} (celah {Pf - Pi:+.2e})  "
          f"SCF={rec['scf_busur']:.4f}  syy_probe={rec['syy_probe']:.4f}  "
          f"{ef}{rec['wall_time']:.0f}s", flush=True)


def perintah_run(args):
    quad = QUAD_CEPAT if args.cepat else QUAD
    model = dict(MODEL_CEPAT if args.cepat else MODEL, ansatz=args.ansatz)
    # Jadwal boleh ditimpa dari baris perintah. Ini diperlukan karena jadwal
    # pemenang berbeda antar rasio L / a: pada 6 mm jadwal produksi menang,
    # sedangkan pada 180 mm sapuan `jadwal` menunjukkan jadwal pendek yang
    # menang. Tanpa penimpa ini, menguji jadwal lain berarti menyunting berkas,
    # yang membuat hasilnya sulit ditelusuri.
    for k in ("adam_iters", "lbfgs_iters", "lr"):
        v = getattr(args, k, None)
        if v is not None:
            model[k] = v
    if any(getattr(args, k, None) is not None
           for k in ("adam_iters", "lbfgs_iters", "lr")):
        model["jadwal_ditimpa"] = True
    daftar = G.perluas(args.kasus)
    model["tag"] = getattr(args, "tag", "") or ""
    for nama in daftar:
        if len(daftar) > 1:
            print(f"\n=== {nama}: {G.KASUS[nama]['nama']} ===", flush=True)
        for s in _seeds(args.seeds):
            satu_run(nama, s, quad, model, force=args.force)
    return 0


def perintah_semua(args):
    """Kelompok kasus. Bakunya 'aktif', bukan seluruh KASUS.

    Kasus notch sengaja tidak masuk 'aktif': gambar geometrinya belum final,
    jadi melatihnya sekarang hanya menghasilkan angka yang harus dibuang.
    """
    args.kasus = getattr(args, "kasus", None) or "aktif"
    return perintah_run(args)


def _seeds(spec):
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in spec.split(",")]


def perintah_ringkas(args):
    rows = [json.load(open(f)) for f in
            sorted(glob.glob(os.path.join(OUT, "*", "*.json")))]
    if not rows:
        raise SystemExit("Belum ada hasil di hasil_geometri/")
    import statistics as st
    by = {}
    for r in rows:
        by.setdefault(r["kasus"], []).append(r)
    # Kolom dipimpin error medan terhadap FEM, bukan SCF. Untuk kasus ellips
    # tidak ada medan analitik lengkap dan Kt pelat tak hingga tidak berlaku
    # pada pelat berhingga, jadi satu skalar di satu titik bukan kriteria yang
    # sah. SCF tetap dilaporkan sebagai diagnostik, karena ia menangkap
    # kegagalan medan seragam yang error global bisa sembunyikan.
    hdr = ["kasus", "n", "e_syy med [%]", "e_ux med [%]", "celah maks",
           "SCF med (diag)", "rentang SCF", "syy(d) med", "t med [s]"]
    print("| " + " | ".join(hdr) + " |")
    print("| " + " | ".join("---" for _ in hdr) + " |")
    for nama in G.KASUS:
        rs = by.get(nama)
        if not rs:
            continue
        scf = [r["scf_busur"] for r in rs]
        pr = [r["syy_probe"] for r in rs]
        gap = max(abs(r["Pi_selisih"]) for r in rs)
        t = [r["wall_time"] for r in rs]
        es = [100 * r["e_syy"] for r in rs if "e_syy" in r]
        eu = [100 * r["e_ux"] for r in rs if "e_ux" in r]
        print(f"| {nama} | {len(rs)} | "
              f"{'-' if not es else f'{st.median(es):.4f}'} | "
              f"{'-' if not eu else f'{st.median(eu):.4f}'} | "
              f"{gap:.1e} | {st.median(scf):.4f} | "
              f"{min(scf):.4f} - {max(scf):.4f} | {st.median(pr):.4f} | "
              f"{st.median(t):.0f} |")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("ambang")
    p.add_argument("kasus")
    p = sub.add_parser("periksa_ref")
    p.add_argument("kasus", nargs="?", default="semua")
    p = sub.add_parser("jadwal")
    p.add_argument("kasus")
    for nm in ("run", "semua"):
        p = sub.add_parser(nm)
        if nm == "run":
            p.add_argument("kasus")
        else:
            p.add_argument("kasus", nargs="?", default="aktif")
        p.add_argument("--seeds", default="0-4")
        p.add_argument("--cepat", action="store_true")
        p.add_argument("--force", action="store_true")
        p.add_argument("--adam", dest="adam_iters", type=int, default=None,
                       help="timpa panjang fase Adam")
        p.add_argument("--lbfgs", dest="lbfgs_iters", type=int, default=None,
                       help="timpa panjang fase L-BFGS")
        p.add_argument("--lr", type=float, default=None,
                       help="timpa laju belajar fase Adam")
        p.add_argument("--tag", default="",
                       help="akhiran nama berkas hasil, supaya jadwal yang "
                            "berbeda tidak saling menimpa")
        p.add_argument("--ansatz", default="log",
                       choices=("log", "skala", "baku"),
                       help="log: input log-radial dan sudut ganda, baku untuk "
                            "case study. skala dan baku disediakan sebagai "
                            "kontrol yang menunjukkan kegagalannya pada rasio "
                            "L/R = 180.")
    sub.add_parser("ringkas")
    args = ap.parse_args()
    fn = dict(check=perintah_check, ambang=perintah_ambang, run=perintah_run,
              semua=perintah_semua, ringkas=perintah_ringkas,
              periksa_ref=perintah_periksa_ref, jadwal=perintah_jadwal)[args.cmd]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
