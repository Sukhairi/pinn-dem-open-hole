"""Grid Convergence Index (GCI), prosedur Roache / Celik et al. (2008).

Dipakai untuk melengkapi konvergensi mesh referensi benchmark (Section 10.1,
ancaman "A single-family convergence sequence with a reported convergence
index is still missing"). Menerima tiga titik (h, f) dari satu keluarga
elemen, urut dari paling halus ke paling kasar, dan mencetak orde konvergensi
teramati p, nilai ekstrapolasi Richardson, GCI pada mesh halus dan sedang, dan
rasio asimtotik sebagai cek bahwa ketiganya berada di rejim konvergen.

Definisi h di sini adalah ukuran elemen representatif (mis. LC_HOLE), bukan
jumlah elemen; rasio r21 = h2 / h1 dan r32 = h3 / h2 idealnya sama (di sini
r = 2 pada kedua tangga bila LC_HOLE/LC_FAR digandakan tiap level).

Pemakaian:

    python gci.py <h1> <f1> <h2> <f2> <h3> <f3>

    h1, f1   mesh paling halus (mis. 0.01, SCF-nya)
    h2, f2   mesh sedang       (mis. 0.02, SCF-nya)
    h3, f3   mesh paling kasar (mis. 0.04, SCF-nya)

Referensi: Celik, I.B., Ghia, U., Roache, P.J., et al. (2008), "Procedure for
Estimation and Reporting of Uncertainty Due to Discretization in CFD
Applications," ASME J. Fluids Eng., 130(7).
"""

import math
import sys

FS = 1.25  # faktor keamanan yang direkomendasikan untuk tiga mesh atau lebih


def gci(h1, f1, h2, f2, h3, f3):
    r21 = h2 / h1
    r32 = h3 / h2
    eps32 = f3 - f2
    eps21 = f2 - f1

    if eps21 == 0:
        raise SystemExit("f1 dan f2 identik, tidak bisa menaksir orde konvergensi")

    def s(p):
        return 1.0 if eps32 / eps21 > 0 else -1.0

    if abs(r21 - r32) < 1e-9:
        p = math.log(abs(eps32 / eps21)) / math.log(r21)
    else:
        p = 1.0
        for _ in range(100):
            q = math.log((r21 ** p - s(p)) / (r32 ** p - s(p)))
            p_new = (abs(math.log(abs(eps32 / eps21)) + q)) / math.log(r21)
            if abs(p_new - p) < 1e-12:
                p = p_new
                break
            p = p_new

    f_extrap = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    gci_fine = FS * abs(eps21 / f1) / (r21 ** p - 1)
    gci_medium = FS * abs(eps32 / f2) / (r32 ** p - 1)
    rasio_asimtotik = gci_medium / (r21 ** p * gci_fine)

    return dict(r21=r21, r32=r32, p=p, f_extrap=f_extrap,
                gci_fine=gci_fine, gci_medium=gci_medium,
                rasio_asimtotik=rasio_asimtotik)


def main():
    if len(sys.argv) != 7:
        print(__doc__)
        raise SystemExit(1)
    h1, f1, h2, f2, h3, f3 = (float(v) for v in sys.argv[1:7])
    r = gci(h1, f1, h2, f2, h3, f3)
    print(f"r21 = {r['r21']:.4f}   r32 = {r['r32']:.4f}")
    print(f"orde konvergensi teramati, p   = {r['p']:.4f}")
    print(f"ekstrapolasi Richardson, f_exact = {r['f_extrap']:.6f}")
    print(f"GCI mesh halus  [%] = {100 * r['gci_fine']:.4f}")
    print(f"GCI mesh sedang [%] = {100 * r['gci_medium']:.4f}")
    print(f"rasio asimtotik (idealnya ~1) = {r['rasio_asimtotik']:.4f}")
    print()
    print("Rejim konvergen (asimtotik) bila rasio di atas mendekati 1 dan p "
          "mendekati orde formal elemen (2 untuk elemen linear P1 dalam "
          "energi/tegangan, bisa lebih rendah untuk kuantitas titik seperti "
          "SCF). Laporkan p, f_extrap, dan GCI mesh halus sebagai indeks "
          "konvergensi di Section 3.3/10.1.")


if __name__ == "__main__":
    main()
