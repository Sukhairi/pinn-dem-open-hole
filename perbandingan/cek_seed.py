"""Does the Stage-1 anchor ranking survive a change of network seed?

Reads hasil_gabungan.csv, restricts to the capacity axis (so calibration or
activation runs at the same architecture do not leak in), groups every run at
each of the three anchor architectures by method, and reports the median and
range of e_syy and the SCF deviation across seed 0 (original) plus seeds 1-4
(new).
"""

import csv
import statistics as st

SCF_FEM = 3.2401
ANCHORS = [(4, 32), (5, 64), (7, 128)]

rows = list(csv.DictReader(open("keluaran/hasil_gabungan.csv")))


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return float("nan")


for layers, neurons in ANCHORS:
    print(f"\n=== anchor {layers}x{neurons} ===")
    for method in ("PINN", "DEM", "VPINN"):
        sub = [r for r in rows if r["method"] == method
               and r["axis"] == "capacity"
               and int(float(r["layers"])) == layers
               and int(float(r["neurons"])) == neurons]
        e = [num(r, "e_syy") for r in sub if num(r, "e_syy") == num(r, "e_syy")]
        d = [abs(num(r, "scf") - SCF_FEM) / SCF_FEM for r in sub
             if num(r, "scf") == num(r, "scf")]
        seeds = sorted(set(r.get("seed", "?") for r in sub))
        if not e:
            print(f"  {method:6s}  (belum ada data, cek hasil_gabungan.csv)")
            continue
        print(f"  {method:6s}  n={len(e):2d}  seeds={seeds}  "
              f"e_syy median={100*st.median(e):.4f}%  "
              f"range [{100*min(e):.4f}, {100*max(e):.4f}]%   "
              f"devSCF median={100*st.median(d):.3f}%  "
              f"range [{100*min(d):.3f}, {100*max(d):.3f}]%")
