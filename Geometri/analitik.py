"""Medan analitik untuk kasus lubang, dipakai sebagai kurva pembanding ketiga.

Yang tersedia dalam bentuk tertutup, dan yang tidak, dibedakan tegas di sini.

Lingkaran. Kirsch memberi medan lengkap untuk lubang lingkaran berjari-jari R
pada pelat tak hingga yang ditarik sigma_0 searah y. Tegangannya

    sigma_rr    = (S/2)(1 - R^2/r^2) - (S/2)(1 - 4 R^2/r^2 + 3 R^4/r^4) cos 2t
    sigma_tt    = (S/2)(1 + R^2/r^2) + (S/2)(1 + 3 R^4/r^4) cos 2t
    tau_rt      = (S/2)(1 + 2 R^2/r^2 - 3 R^4/r^4) sin 2t

dengan t diukur dari sumbu x, sehingga t = 0 adalah ligamen dan sigma_tt di
sana adalah sigma_yy. Perpindahannya memakai kappa = (3 - nu)/(1 + nu) untuk
tegangan bidang. Ungkapan perpindahan di bawah tidak ditulis ulang dari
ingatan: ia disalin apa adanya dari `plate_with_hole_quad_export.py`, berkas
yang sudah dipakai dan diverifikasi dalam proyek ini.

Ellips. Tidak ada medan lengkap yang ditulis di sini. Yang dipakai hanya dua
angka yang eksak dan dapat diperiksa sendiri:

    tegangan lingkar di puncak, beta = 0:   sigma_yy = sigma_0 (1 + 2 a / b)
    asimtot jauh dari fitur:                sigma_yy -> sigma_0

dengan a setengah sumbu tegak lurus beban (searah x di sini) dan b setengah
sumbu searah beban. Medan lengkap ellips memerlukan pemetaan konform, dan
menuliskannya dari ingatan pernah menghasilkan kesalahan enam kali lipat dalam
proyek ini, jadi ia tidak dipakai. Untuk ellips, FEM adalah acuan medannya dan
kedua angka di atas adalah jangkarnya.

Penting soal keberlakuan. Kirsch adalah solusi pelat TAK HINGGA. Pada L/R = 180
ia berlaku sangat baik. Pada L/R = 6 pelatnya jelas berhingga: studi ablasi
mengukur SCF FEM 3.2401 terhadap Kirsch 3.00, yaitu 8 % di atasnya. Selisih itu
bukan kesalahan FEM maupun kesalahan Kirsch; ia adalah koreksi lebar berhingga.
Karena itu pada kasus 6 mm kurva Kirsch digambar sebagai pembanding asimtotik,
bukan sebagai kebenaran, dan yang dinilai tetap FEM.

Uji mandiri:

    python analitik.py            memeriksa Kirsch terhadap nilai yang
                                  diketahui dan terhadap referensi FEM yang
                                  sudah ada di referensi/.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G  # noqa: E402


# ----------------------------------------------------------------------
def kirsch_tegangan(x, y, R, sigma0):
    """sigma_xx, sigma_yy, sigma_xy Kirsch dalam MPa. Tarikan searah y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    r = np.maximum(r, R)                      # di dalam lubang tidak terdefinisi
    t = np.arctan2(y, x)
    c2, s2 = np.cos(2.0 * t), np.sin(2.0 * t)
    q2 = (R / r) ** 2
    q4 = q2 ** 2
    S = sigma0
    srr = 0.5 * S * (1.0 - q2) - 0.5 * S * (1.0 - 4.0 * q2 + 3.0 * q4) * c2
    stt = 0.5 * S * (1.0 + q2) + 0.5 * S * (1.0 + 3.0 * q4) * c2
    srt = 0.5 * S * (1.0 + 2.0 * q2 - 3.0 * q4) * s2
    c, s = np.cos(t), np.sin(t)
    sxx = srr * c * c - 2.0 * srt * s * c + stt * s * s
    syy = srr * s * s + 2.0 * srt * s * c + stt * c * c
    sxy = (srr - stt) * s * c + srt * (c * c - s * s)
    return sxx, syy, sxy


def kirsch_perpindahan(x, y, R, sigma0, E, nu):
    """u_x, u_y Kirsch dalam mm, tegangan bidang.

    Disalin dari `plate_with_hole_quad_export.py`, tidak ditulis ulang. Titik
    acuannya sama dengan solusi itu: perpindahan nol di titik asal, yang cocok
    dengan syarat simetri u_x(0, y) = 0 dan u_y(x, 0) = 0 pada model kuadran.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    r_safe = np.maximum(r, R)
    theta = np.arctan2(y, x)
    mu = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - nu) / (1.0 + nu)
    Gm = mu
    u_r = (sigma0 / (8.0 * Gm * r_safe)) * (
        (kappa - 1.0) * r_safe ** 2 + 2.0 * R ** 2
        - (2.0 * r_safe ** 2 + 2.0 * (kappa + 1.0) * R ** 2
           - 2.0 * R ** 4 / r_safe ** 2) * np.cos(2.0 * theta))
    u_t = (sigma0 / (8.0 * Gm * r_safe)) * (
        2.0 * r_safe ** 2 + 2.0 * (kappa - 1.0) * R ** 2
        + 2.0 * R ** 4 / r_safe ** 2) * np.sin(2.0 * theta)
    ux = u_r * np.cos(theta) - u_t * np.sin(theta)
    uy = u_r * np.sin(theta) + u_t * np.cos(theta)
    return ux, uy


def kt_ellips(a, b):
    """Kt puncak ellips, a tegak lurus beban dan b searah beban."""
    return 1.0 + 2.0 * a / b


# ----------------------------------------------------------------------
def tersedia(nama):
    """True bila kasus ini punya medan analitik lengkap, bukan hanya jangkar."""
    case = G.KASUS[nama]
    return case["kind"] == "hole" and abs(case["a"] - case["b"]) < 1e-12


def medan(nama, x, y):
    """sigma_yy, u_x, u_y analitik pada titik-titik (x, y) dalam mm.

    Mengembalikan None bila kasus ini tidak punya medan lengkap. Pemanggil
    wajib memeriksa, bukan mengasumsikan.
    """
    if not tersedia(nama):
        return None
    case = G.KASUS[nama]
    R = case["a"]
    m = G.MAT
    sxx, syy, sxy = kirsch_tegangan(x, y, R, m["sigma0"])
    ux, uy = kirsch_perpindahan(x, y, R, m["sigma0"], m["E"], m["nu"])
    return dict(sxx=sxx, syy=syy, sxy=sxy, ux=ux, uy=uy)


# ----------------------------------------------------------------------
def selftest():
    m = G.MAT
    S, E, nu = m["sigma0"], m["E"], m["nu"]
    R = 1.0
    ok = True

    def lapor(nm, dapat, harap, tol):
        nonlocal ok
        e = abs(dapat - harap)
        b = e < tol
        ok &= b
        print(f"  {nm:52s} {dapat:14.8f} vs {harap:14.8f}  "
              f"{e:8.2e}  {'OK' if b else 'GAGAL'}")

    print("1. Kirsch pada titik-titik yang nilainya diketahui\n")
    _, syy, _ = kirsch_tegangan([R], [0.0], R, S)
    lapor("sigma_yy di mahkota (R, 0), harus 3 sigma_0", syy[0], 3.0 * S, 1e-10)
    sxx, _, sxy = kirsch_tegangan([R], [0.0], R, S)
    lapor("sigma_xx di mahkota (R, 0), harus 0", sxx[0], 0.0, 1e-10)
    lapor("sigma_xy di mahkota (R, 0), harus 0", sxy[0], 0.0, 1e-10)
    # Di (0, R) arah lingkar adalah arah x, bukan arah y: vektor e_theta pada
    # theta = pi/2 adalah (-1, 0). Jadi nilai -sigma_0 yang terkenal itu muncul
    # pada sigma_xx, sementara sigma_yy di sana adalah sigma_rr, yaitu nol
    # karena batas lubang bebas traksi.
    sxx, syy, _ = kirsch_tegangan([0.0], [R], R, S)
    lapor("sigma_xx di puncak (0, R), harus -sigma_0", sxx[0], -S, 1e-10)
    lapor("sigma_yy di puncak (0, R), harus 0", syy[0], 0.0, 1e-10)
    sxx, syy, sxy = kirsch_tegangan([3000.0], [4000.0], R, S)
    lapor("sigma_yy jauh (3000, 4000), harus sigma_0", syy[0], S, 1e-3)
    lapor("sigma_xx jauh (3000, 4000), harus 0", sxx[0], 0.0, 1e-3)
    lapor("sigma_xy jauh (3000, 4000), harus 0", sxy[0], 0.0, 1e-3)

    # traksi bebas pada batas lubang, di 200 sudut
    t = np.linspace(0.0, 0.5 * math.pi, 200)
    xh, yh = R * np.cos(t), R * np.sin(t)
    sxx, syy, sxy = kirsch_tegangan(xh, yh, R, S)
    tx = sxx * np.cos(t) + sxy * np.sin(t)
    ty = sxy * np.cos(t) + syy * np.sin(t)
    lapor("rms traksi pada batas lubang, harus 0",
          float(np.sqrt(np.mean(tx ** 2 + ty ** 2))), 0.0, 1e-10)

    print("\n2. Perpindahan Kirsch terhadap medan seragam jauh dari lubang\n")
    ux, uy = kirsch_perpindahan([0.0], [5000.0], R, S, E, nu)
    lapor("u_y di (0, 5000), harus sigma_0 y / E", uy[0], S * 5000.0 / E, 1e-3)
    lapor("u_x di (0, 5000), harus 0", ux[0], 0.0, 1e-12)
    ux, uy = kirsch_perpindahan([5000.0], [0.0], R, S, E, nu)
    lapor("u_x di (5000, 0), harus -nu sigma_0 x / E",
          ux[0], -nu * S * 5000.0 / E, 1e-3)
    lapor("u_y di (5000, 0), harus 0", uy[0], 0.0, 1e-12)

    print("\n3. Kt ellips dari bentuk tertutup\n")
    for nm in ("lingkaran", "ellipsA", "ellipsB"):
        case = G.KASUS[nm]
        lapor(f"Kt {nm} = 1 + 2 a / b", kt_ellips(case["a"], case["b"]),
              case["kt_analitik"], 1e-12)

    print("\n4. Kirsch terhadap referensi FEM yang sudah ada\n")
    print("   Dibandingkan hanya pada anulus 3 R < r < 20 R, yaitu cukup jauh")
    print("   dari lubang agar mesh tidak jadi sumber selisih, dan cukup jauh")
    print("   dari tepi agar lebar berhingga belum terasa.\n")
    for nm in G.KASUS:
        if not tersedia(nm):
            continue
        p = os.path.join(HERE, "referensi", f"{nm}.npz")
        if not os.path.exists(p):
            print(f"  {nm:12s} referensi belum ada, dilewati")
            continue
        ref = np.load(p)
        xy = np.asarray(ref["nodes"], dtype=float)
        R = G.KASUS[nm]["a"]
        r = np.hypot(xy[:, 0], xy[:, 1])
        sel = (r > 3.0 * R) & (r < 20.0 * R)
        if sel.sum() < 50:
            print(f"  {nm:12s} hanya {int(sel.sum())} node di anulus, dilewati")
            continue
        _, syy_a, _ = kirsch_tegangan(xy[sel, 0], xy[sel, 1], R, S)
        syy_f = np.asarray(ref["syy_fem"])[sel]
        e = float(np.linalg.norm(syy_a - syy_f) / np.linalg.norm(syy_f))
        bts = 0.02 if G.KASUS[nm]["L"] > 100.0 else 0.10
        b = e < bts
        ok &= b
        print(f"  {nm:12s} n={int(sel.sum()):6d}  L2 rel sigma_yy = {100 * e:6.3f} %"
              f"  batas {100 * bts:.0f} %  {'OK' if b else 'GAGAL'}")

    print("\nANALITIK:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
