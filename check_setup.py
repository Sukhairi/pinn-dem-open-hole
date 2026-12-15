"""Pemeriksaan cepat sebelum menjalankan ablation yang makan waktu berjam-jam.

Menjalankan: python3 check_setup.py
Keluar dengan kode 1 bila ada yang tidak konsisten, sehingga aman dipakai
sebagai gerbang di depan drive.sh.
"""

import glob
import json
import os
import sys

import numpy as np

import pinn_plate_hole as P

KEYS = ("E", "nu", "sigma0", "R", "L")
REF = "results/reference_plate_hole.npz"
fail = []


def say(ok, msg):
    print(("OK    " if ok else "GAGAL ") + msg)
    if not ok:
        fail.append(msg)


print("=" * 68)
print("Pemeriksaan konsistensi sebelum ablation")
print("=" * 68)

# 1. berkas referensi ada dan memuat konstanta materialnya
say(os.path.exists(REF), f"berkas referensi {REF} ada")
if not os.path.exists(REF):
    sys.exit(1)
d = np.load(REF)
missing = [k for k in KEYS if k not in d.files]
say(not missing, f"referensi memuat konstanta material {list(KEYS)}"
    + (f" (hilang: {missing})" if missing else ""))
if missing:
    sys.exit(1)

rm = {k: float(d[k]) for k in KEYS}
print(f"      referensi: E={rm['E']:g} MPa  nu={rm['nu']:g}  "
      f"sigma0={rm['sigma0']:g} MPa  R={rm['R']:g}  L={rm['L']:g}")
print(f"      mesh: {len(d['elements'])} elemen x {d['elements'].shape[1]} simpul, "
      f"{len(d['nodes'])} node")

# 2. modul PINN mengadopsi material itu
P.load_reference(REF, verbose=False)
pm = dict(E=P.E_PHYS, nu=P.NU, sigma0=P.SIG0, R=P.R_PHYS, L=P.L_PHYS)
same = all(abs(pm[k] - rm[k]) <= 1e-9 * max(1.0, abs(rm[k])) for k in KEYS)
say(same, "pinn_plate_hole.py mengadopsi material dari referensi")

# 3. default modul juga sudah material yang sama, supaya skrip lain aman
import importlib
mod = importlib.reload(P)
dm = dict(E=mod.E_PHYS, nu=mod.NU, sigma0=mod.SIG0, R=mod.R_PHYS, L=mod.L_PHYS)
same_def = all(abs(dm[k] - rm[k]) <= 1e-9 * max(1.0, abs(rm[k])) for k in KEYS)
say(same_def, "default pinn_plate_hole.py sama dengan referensi "
    f"(E={dm['E']:g}, nu={dm['nu']:g})")

# 4. solver numpy cadangan memakai material yang sama
try:
    import fem_reference as FR
    fm = dict(E=FR.E, nu=FR.NU, sigma0=FR.SIGMA0, R=FR.R, L=FR.L)
    same_fem = all(abs(fm[k] - rm[k]) <= 1e-9 * max(1.0, abs(rm[k])) for k in KEYS)
    say(same_fem, f"fem_reference.py memakai material yang sama "
        f"(E={fm['E']:g}, nu={fm['nu']:g})")
except Exception as exc:
    say(False, f"fem_reference.py tidak dapat diperiksa ({exc})")

# 5. SCF acuan
x, y = d["nodes"][:, 0], d["nodes"][:, 1]
scf = float(np.max(d["syy_fem"][np.abs(y) < 1e-9]) / rm["sigma0"])
say(2.5 < scf < 4.0, f"SCF referensi = {scf:.4f} (wajar untuk plat berlubang)")

# 6. hasil lama yang tercemar material berbeda
old = []
for f in sorted(glob.glob("results/runs/*.json")):
    r = json.load(open(f))
    if "E" in r:
        if abs(r["E"] - rm["E"]) > 1e-9 * rm["E"]:
            old.append((os.path.basename(f), f"dilatih dengan E={r['E']:g}"))
    elif r.get("loss") != "pde" and r.get("e_v_fem", 0) > 0.2:
        # loss "pde" memang menghasilkan error mendekati 100 persen karena
        # solusinya trivial, jadi baris itu bukan tanda pencemaran material
        old.append((os.path.basename(f),
                    f"e_v={100*r['e_v_fem']:.1f}% dan tidak mencatat material"))
say(not old, f"tidak ada rekaman lama yang mencurigakan ({len(old)} ditemukan)")
for n, why in old[:20]:
    print(f"      curiga: results/runs/{n}  ({why})")
if len(old) > 20:
    print(f"      dan {len(old) - 20} lainnya")
if old:
    print("      Rekaman di atas kemungkinan dilatih terhadap material lain atau "
          "gagal konvergen.\n      Hapus berkas .json dan _hist.npy miliknya lalu "
          "jalankan ulang konfigurasinya.")

print("=" * 68)
if fail:
    print(f"ADA {len(fail)} MASALAH, jangan jalankan ablation dulu")
    sys.exit(1)
print("SEMUA KONSISTEN, aman menjalankan drive.sh")
