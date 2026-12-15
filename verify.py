"""Audit laporan terhadap datanya sendiri.

Setiap pemeriksaan bersifat relatif: tidak ada satupun angka acuan yang diketik
keras di dalam berkas ini. Yang diperiksa adalah apakah laporan konsisten
dengan results/runs/, dengan results/reference_plate_hole.npz, dan dengan
konstanta yang sedang berlaku di pinn_plate_hole.py.

Jalankan: python3 verify.py
Keluar dengan kode 1 bila ada ketidakcocokan.
"""

import glob
import json
import os
import re
import sys

import numpy as np

import pinn_plate_hole as P
import plot_results as PR

MD = "LAPORAN_Ablation_PINN_PlateHole.md"
REF = "results/reference_plate_hole.npz"
MAT_KEYS = ("E", "nu", "sigma0", "R", "L")

fail = []
n_ok = 0


def chk(ok, msg, detail=""):
    global n_ok
    if ok:
        n_ok += 1
    else:
        fail.append(msg)
        print(f"GAGAL  {msg}" + (f"   {detail}" if detail else ""))


def near(a, b, tol):
    return abs(a - b) <= tol


# ----------------------------------------------------------------------
# parser tabel markdown, dipetakan lewat nama kolom bukan posisi
# ----------------------------------------------------------------------
def parse_tables(md):
    tables, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        sep_ok = (i + 1 < len(lines) and lines[i + 1].startswith("|")
                  and set(lines[i + 1].replace("|", "").replace(" ", "")) <= set("-:"))
        if lines[i].startswith("|") and sep_ok:
            header = [c.strip() for c in lines[i].strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip("|").split("|")])
                j += 1
            tables.append((header, rows))
            i = j
        else:
            i += 1
    return tables


def find_table(tables, *must_contain):
    for header, rows in tables:
        joined = " ".join(header)
        if all(m in joined for m in must_contain):
            return header, rows
    return None, None


def col(header, *needles):
    for k, h in enumerate(header):
        if any(n in h for n in needles):
            return k
    return None


def num(s):
    return float(s.replace(",", "").strip())


# ----------------------------------------------------------------------
print("=" * 70)
print("Audit laporan terhadap data")
print("=" * 70)

if not os.path.exists(MD):
    print(f"GAGAL  {MD} belum ada, jalankan make_report.py lebih dulu")
    sys.exit(1)

md = open(MD, encoding="utf-8").read()
tables = parse_tables(md)
recs = {r["job_id"]: r for r in PR.load_runs()}
if not recs:
    print("GAGAL  results/runs kosong")
    sys.exit(1)
ref = PR.load_reference()
if hasattr(P, "load_reference"):
    P.load_reference(REF, verbose=False)      # adopsi material dari berkas referensi
print(f"       {len(recs)} rekaman run, {len(tables)} tabel dalam laporan")

# ----------------------------------------------------------------------
# 1. konsistensi material: referensi, modul, dan setiap rekaman
# ----------------------------------------------------------------------
rm = {k: float(ref[k]) for k in MAT_KEYS if k in ref}
chk(len(rm) == len(MAT_KEYS), "referensi memuat seluruh konstanta material")
pm = dict(E=P.E_PHYS, nu=P.NU, sigma0=P.SIG0, R=P.R_PHYS, L=P.L_PHYS)
for k in rm:
    chk(near(rm[k], pm[k], 1e-9 * max(1.0, abs(rm[k]))),
        f"modul PINN sepakat dengan referensi untuk {k}",
        f"referensi={rm[k]:g} modul={pm[k]:g}")

no_mat = [j for j, r in recs.items() if "E" not in r]
bad_mat = [j for j, r in recs.items()
           if "E" in r and not near(r["E"], rm.get("E", r["E"]), 1e-9 * rm.get("E", 1.0))]
chk(not bad_mat, "setiap rekaman dilatih dengan material referensi",
    f"menyimpang: {bad_mat[:6]}")
if no_mat:
    print(f"       catatan: {len(no_mat)} rekaman tidak mencatat material "
          f"(dibuat sebelum run_one.py versi terbaru): {sorted(no_mat)[:6]}")

# ----------------------------------------------------------------------
# 2. tabel Tahap 1 harus cocok baris per baris
# ----------------------------------------------------------------------
hdr, rows = find_table(tables, "Lapis", "Neuron", "Parameter")
s1 = [r for r in recs.values() if r["stage"] == "arch"]
chk(rows is not None, "tabel Tahap 1 ditemukan dalam laporan")
if rows:
    ci = dict(L=col(hdr, "Lapis"), W=col(hdr, "Neuron"), par=col(hdr, "Parameter"),
              loss=col(hdr, "Loss akhir"), eu=col(hdr, "u_x"), ev=col(hdr, "u_y"),
              es=col(hdr, "sigma_{yy}", "sigma"), scf=col(hdr, "SCF"),
              t=col(hdr, "Waktu"))
    chk(len(rows) == len(s1), "jumlah baris Tahap 1 sama dengan jumlah rekaman",
        f"tabel={len(rows)} rekaman={len(s1)}")
    for row in rows:
        jid = f"s1_L{int(num(row[ci['L']]))}_W{int(num(row[ci['W']]))}"
        r = recs.get(jid)
        if r is None:
            chk(False, f"{jid} ada di tabel tetapi tidak ada rekamannya")
            continue
        chk(int(num(row[ci["par"]])) == r["n_params"], f"{jid} jumlah parameter")
        chk(near(num(row[ci["loss"]]), r["final_loss"], 5e-3 * abs(r["final_loss"])),
            f"{jid} loss akhir", f"tabel={row[ci['loss']]} data={r['final_loss']:.3e}")
        for key, fld in (("eu", "e_u_fem"), ("ev", "e_v_fem"), ("es", "e_syy_fem")):
            if ci[key] is not None:
                chk(near(num(row[ci[key]]), 100 * r[fld], 6e-3),
                    f"{jid} {fld}", f"tabel={row[ci[key]]} data={100*r[fld]:.4f}")
        chk(near(num(row[ci["scf"]]), r["scf_pinn"], 6e-4), f"{jid} SCF")
        chk(near(num(row[ci["t"]]), r["wall_time"], 1.0), f"{jid} waktu")

# ----------------------------------------------------------------------
# 3. tabel Tahap 2 harus cocok baris per baris
# ----------------------------------------------------------------------
LKEY = {v: k for k, v in PR.LOSS_LAB.items()}
OKEY = {v: k for k, v in PR.OPT_LAB.items()}
hdr2, rows2 = find_table(tables, "Loss", "Optimizer", "Loss akhir")
s2 = [r for r in recs.values() if r["stage"] == "lossopt"]
if s2:
    chk(rows2 is not None, "tabel Tahap 2 ditemukan dalam laporan")
if rows2:
    ci = dict(l=col(hdr2, "Loss") if hdr2[0].startswith("Loss") else 0,
              o=col(hdr2, "Optimizer"), loss=col(hdr2, "Loss akhir"),
              eu=col(hdr2, "u_x"), ev=col(hdr2, "u_y"),
              es=col(hdr2, "sigma_{yy}", "sigma"), scf=col(hdr2, "SCF"),
              t=col(hdr2, "Waktu"))
    chk(len(rows2) == len(s2), "jumlah baris Tahap 2 sama dengan jumlah rekaman",
        f"tabel={len(rows2)} rekaman={len(s2)}")
    for row in rows2:
        lk, ok_ = LKEY.get(row[0]), OKEY.get(row[ci["o"]])
        if lk is None or ok_ is None:
            chk(False, f"label tidak dikenali pada baris Tahap 2: {row[:2]}")
            continue
        jid = f"s2_{lk}_{ok_}"
        r = recs.get(jid)
        if r is None:
            chk(False, f"{jid} ada di tabel tetapi tidak ada rekamannya")
            continue
        chk(near(num(row[ci["loss"]]), r["final_loss"], 5e-3 * abs(r["final_loss"])),
            f"{jid} loss akhir")
        for key, fld in (("eu", "e_u_fem"), ("ev", "e_v_fem"), ("es", "e_syy_fem")):
            if ci[key] is not None:
                chk(near(num(row[ci[key]]), 100 * r[fld], 6e-3), f"{jid} {fld}")
        chk(near(num(row[ci["scf"]]), r["scf_pinn"], 6e-4), f"{jid} SCF")

# ----------------------------------------------------------------------
# 4. klaim arsitektur terbaik pada Bagian 4
# ----------------------------------------------------------------------
m = re.search(r"terbaik pada tahap ini adalah \*\*(\d+) lapis x (\d+) neuron\*\*", md)
if s1:
    chk(m is not None, "laporan menyebut arsitektur terbaik Tahap 1")
if m and s1:
    best = min(s1, key=lambda r: r["e_syy_fem"])
    chk((int(m.group(1)), int(m.group(2))) == (best["layers"], best["neurons"]),
        "arsitektur terbaik yang ditulis sama dengan yang terbaik di data",
        f"laporan={m.group(1)}x{m.group(2)} data={best['layers']}x{best['neurons']}")

# ----------------------------------------------------------------------
# 5. model yang diplot, dan metriknya
# ----------------------------------------------------------------------
m = re.search(r"memakai run `([^`]+)`", md)
chk(m is not None, "laporan menyebut run yang dipakai untuk gambar medan")
if m:
    jid = m.group(1)
    r = recs.get(jid)
    chk(r is not None, f"run yang diplot ({jid}) ada rekamannya")
    if r:
        chk(r["loss"] not in ("pde_bc_data",),
            "run yang diplot tidak memakai data FEM di dalam lossnya",
            f"loss={r['loss']}")
        free = [x for x in recs.values() if x["loss"] not in ("pde", "pde_bc_data")
                and os.path.exists(f"results/fields/{x['job_id']}.npz")]
        if free:
            best_free = min(free, key=lambda x: x["e_syy_fem"])
            chk(best_free["job_id"] == jid,
                "run yang diplot adalah yang terbaik di antara model bebas data",
                f"laporan={jid} data={best_free['job_id']}")
        hdr3, rows3 = find_table(tables, "Metrik", "PINN vs FEM")
        if rows3:
            want = {"u_x": r["e_u_fem"], "u_y": r["e_v_fem"], "sigma_{yy}": r["e_syy_fem"]}
            for row in rows3:
                for key, v in want.items():
                    if key in row[0]:
                        chk(near(num(row[1].replace("%", "")), 100 * v, 6e-4),
                            f"metrik {key} pada Bagian 6",
                            f"tabel={row[1]} data={100*v:.4f}")

# ----------------------------------------------------------------------
# 6. SCF acuan yang disebut di laporan
# ----------------------------------------------------------------------
y = ref["nodes"][:, 1]
scf_ref = float(np.max(ref["syy_fem"][np.abs(y) < 1e-9]) / rm["sigma0"])
hits = re.findall(r"acuan FEM (\d+\.\d+)", md) + re.findall(r"FEM (\d+\.\d{4})", md)
chk(all(near(float(h), scf_ref, 6e-4) for h in hits) if hits else True,
    "setiap SCF acuan yang dikutip sama dengan yang dihitung dari referensi",
    f"dihitung={scf_ref:.4f} dikutip={sorted(set(hits))}")

# ----------------------------------------------------------------------
# 7. setiap gambar yang dirujuk benar-benar ada
# ----------------------------------------------------------------------
imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
missing_img = [p for p in imgs if not os.path.exists(p)]
chk(not missing_img, "seluruh gambar yang dirujuk ada di disk", f"hilang: {missing_img}")

# ----------------------------------------------------------------------
# 8. format keluaran
# ----------------------------------------------------------------------
bad = [(i + 1, ln) for i, ln in enumerate(md.split("\n"))
       if any(ord(c) > 127 for c in ln)]
chk(not bad, "laporan ASCII-safe", f"{len(bad)} baris bermasalah")
for i, ln in bad[:5]:
    print(f"       baris {i}: {ln[:80]!r}")
chk(chr(8212) not in md, "laporan tanpa em dash")

# ----------------------------------------------------------------------
print("=" * 70)
print(f"{n_ok} pemeriksaan lulus, {len(fail)} gagal")
if fail:
    print("SEBAGIAN GAGAL, jangan pakai laporan ini sebelum diperbaiki")
    sys.exit(1)
print("SELURUH PEMERIKSAAN LULUS")
