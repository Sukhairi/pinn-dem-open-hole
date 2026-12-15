"""Tabel error medan terhadap FEM, untuk kasus lubang.

Ini besaran penilaian untuk kasus ellips. SCF tidak dipakai sebagai pembanding
di sini, dan alasannya bukan selera. Untuk ellips tidak ada medan analitik
lengkap yang layak dipakai, dan nilai Kt pelat tak hingga tidak berlaku pada
pelat berhingga, sehingga membandingkan satu skalar di satu titik terhadap
sebuah jangkar yang memang tidak berlaku akan memberi angka yang rapi tetapi
tidak berarti. Yang dibandingkan adalah medannya terhadap FEM.

Error dihitung pada tiga himpunan node, bukan satu, dan itu yang membuat tabel
ini berguna pada rasio L / a yang besar.

    global   seluruh node FEM. Pada pelat 180 mm hampir seluruh node berada di
             medan jauh yang praktis seragam, jadi angka ini mudah terlihat
             kecil sekalipun daerah dekat fiturnya salah. Ia dilaporkan karena
             itulah definisi yang dipakai studi ablasi, bukan karena ia
             mendiskriminasi.

    dekat    node dengan jarak ternormalisasi (x/a)^2 + (y/b)^2 <= 100, yaitu
             di dalam sepuluh kali ukuran fitur. Di sanalah seluruh gangguan
             tegangan berada, jadi inilah angka yang benar-benar menilai.

    batas    node tepat pada batas fitur. Ini yang paling ketat: di sana
             traksinya harus nol dan tegangan lingkarnya maksimum, dan DEM
             hanya memenuhi keduanya secara variasional, tidak secara paksa.

Selain error relatif L2, selisih titik terbesar dilaporkan dalam satuan fisik,
karena error relatif pada besaran yang normanya didominasi medan jauh dapat
menyembunyikan selisih lokal yang besar.

Kolom analitik ikut dihitung bila kasusnya lingkaran. Ia bukan model yang
dinilai, melainkan tolok ukur: ia menunjukkan berapa besar error yang masih
tersisa antara dua solusi yang sama-sama benar, yaitu lantai yang tidak mungkin
ditembus oleh model mana pun pada mesh ini.

Perintah:

    python banding.py <kasus|kelompok> [--seed 0] [--ansatz log]

Keluaran: tabel markdown ke layar dan `banding/error_medan.csv`.
"""

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G            # noqa: E402
import analitik as A              # noqa: E402
import profil as P                # noqa: E402

OUT = os.path.join(HERE, "banding")

BESARAN = [("syy", "sigma_yy", "MPa", "syy_fem"),
           ("sxx", "sigma_xx", "MPa", "sxx_fem"),
           ("ux", "u_x", "mm", "ux_fem"),
           ("uy", "u_y", "mm", "uy_fem")]


def himpunan(xy, a, b):
    """Tiga himpunan node: seluruhnya, dekat fitur, dan tepat di batas fitur."""
    d = (xy[:, 0] / a) ** 2 + (xy[:, 1] / b) ** 2
    return {"global": np.ones(len(xy), dtype=bool),
            "dekat": d <= 100.0,
            "batas": np.abs(d - 1.0) < 1e-6}


def rel_l2(a, b):
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float("nan")


def satu_kasus(nama, seed=0, ansatz="log", tag=""):
    case = G.KASUS[nama]
    if case["kind"] != "hole":
        return []
    a, b, L = case["a"], case["b"], case["L"]
    p_ref = os.path.join(HERE, "referensi", f"{nama}.npz")
    if not os.path.exists(p_ref):
        print(f"\n=== {nama} === referensi FEM belum ada, dilewati")
        return []
    ref = np.load(p_ref)
    xy = np.asarray(ref["nodes"], dtype=float)
    him = himpunan(xy, a, b)

    print(f"\n=== {nama}: {case['nama']} ===")
    print(f"  node: global {int(him['global'].sum())}, "
          f"dekat {int(him['dekat'].sum())}, batas {int(him['batas'].sum())}")

    model = {}
    net, D, p_dem = P.muat_dem(nama, seed, ansatz, tag)
    if net is not None:
        model["DEM"] = P.dem_pada_garis(net, D, case, xy)
        print(f"  DEM : {os.path.basename(p_dem)}")
    else:
        print("  DEM : belum ada")
    ana = A.medan(nama, xy[:, 0], xy[:, 1])
    if ana is not None:
        model["analitik"] = ana
        print("  ana : Kirsch, dipakai sebagai lantai error")

    baris = []
    for nm, m in model.items():
        for kunci, sym, unit, k_fem in BESARAN:
            v_fem = np.asarray(ref[k_fem], dtype=float)
            v = m[kunci]
            r = dict(kasus=nama, L=L, model=nm, besaran=sym, satuan=unit)
            for hn, sel in him.items():
                if sel.sum() == 0:
                    r["e_" + hn] = float("nan")
                    r["maks_" + hn] = float("nan")
                    continue
                r["e_" + hn] = rel_l2(v[sel], v_fem[sel])
                r["maks_" + hn] = float(np.abs(v[sel] - v_fem[sel]).max())
            r["n_dekat"] = int(him["dekat"].sum())
            r["n_batas"] = int(him["batas"].sum())
            baris.append(r)
    return baris


def cetak_tabel(baris):
    if not baris:
        return
    hdr = ["kasus", "model", "besaran", "e global [%]", "e dekat [%]",
           "e batas [%]", "maks dekat", "satuan"]
    print("\n| " + " | ".join(hdr) + " |")
    print("| " + " | ".join("---" for _ in hdr) + " |")
    for r in baris:
        print(f"| {r['kasus']} | {r['model']} | {r['besaran']} | "
              f"{100 * r['e_global']:.4f} | {100 * r['e_dekat']:.4f} | "
              f"{100 * r['e_batas']:.4f} | {r['maks_dekat']:.4g} | "
              f"{r['satuan']} |")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kasus")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ansatz", default="log", choices=("log", "skala", "baku"))
    ap.add_argument("--tag", default="",
                    help="akhiran nama berkas hasil, misalnya _pendek")
    args = ap.parse_args()

    semua = []
    for nama in G.perluas(args.kasus):
        semua += satu_kasus(nama, args.seed, args.ansatz, args.tag)
    if not semua:
        raise SystemExit("tidak ada kasus yang bisa dinilai")
    cetak_tabel(semua)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "error_medan.csv")
    kunci = list(semua[0])
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(kunci)
        for r in semua:
            w.writerow([r.get(k, "") for k in kunci])
    print(f"\ntersimpan: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
