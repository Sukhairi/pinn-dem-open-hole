"""Stage-1 model selection: which formulation carries the stage-2 ablation.

The study is staged. Stage 1 varies only architecture (layers, neurons) and
optimizer (Adam, L-BFGS, Adam then L-BFGS) for all three formulations under one
protocol. This script turns the stage-1 evidence into an explicit scorecard and
names the formulation that stage 2 (activation, collocation points, CPU versus
GPU) and the later geometries are run on.

Only stage-1 axes are read: axis == "capacity" (the 16-cell architecture grid,
one objective, one optimizer) and axis == "objective_optimizer" (the objective
composition by optimizer grid). Runs from later axes are deliberately excluded,
because using a stage-2 result to justify the stage-1 choice would make the
selection circular.

Statistics are medians over the 16-cell grid rather than the single best cell.
The best cell of a 16-run grid is the minimum of 16 noisy numbers, and on the
SCF it is not even a stable statistic: its sign flips between neighbouring
cells. The median answers the question the follow-up study actually asks, which
is how the formulation behaves when a new geometry forces a new architecture.

Criteria, with the direction stated (lower is better unless noted):

    K1 SCF          median |SCF - 3.2453| / 3.2453 over the capacity grid.
                    Primary: the SCF is the quantity this paper is about
    K2 stress       median e_syy over the capacity grid
    K3 displacement median e_ux over the capacity grid
    K4 cost         median wall time over the capacity grid, and ms per
                    objective-and-gradient evaluation from the controlled
                    anchors (6 threads, sequential, same machine)
    K5 robustness   max/min spread of e_syy over the capacity grid, and the
                    fraction of grid cells with e_syy > 5 %
    K6 selection    Spearman rho between the final objective and e_syy on the
                    capacity and objective axes (higher is better: it says a
                    lower objective really means a better field)
    K7 guarantee    whether the objective is bounded below by the exact
                    solution value when the essential BC is exact (yes/no)

Inputs : keluaran/hasil_gabungan.csv
Output : keluaran/tabel_seleksi.csv, keluaran/LAPORAN_Seleksi_Model.md

Usage:  python seleksi_model.py
"""

import csv
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "keluaran")
SCF_FEM = 3.2453   # unified P2 reference (was the P1 value 3.2401 before 2026-11-13)
FAIL = 0.05
STAGE1 = ("capacity", "objective_optimizer")

# the controlled cost anchors: same machine, 6 torch threads, run sequentially
ANCHOR = {"PINN": "m1_strong_pde_bc_adam_lbfgs", "VPINN": "s5_V2_adam_lbfgs",
          "DEM": "s5_DEM_energy_adam_lbfgs"}
BOUNDED = {"PINN": "no", "VPINN": "no", "DEM": "yes"}


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def finite(x):
    return isinstance(x, float) and math.isfinite(x)


def dev_scf(r):
    return abs(num(r, "scf") - SCF_FEM) / SCF_FEM


def rho_spearman(sub):
    xs = [(num(r, "final_loss"), num(r, "e_syy")) for r in sub]
    xs = [(a, b) for a, b in xs if finite(a) and finite(b)]
    if len(xs) < 4:
        return float("nan")
    ra = {v: i for i, v in enumerate(sorted(a for a, _ in xs))}
    rb = {v: i for i, v in enumerate(sorted(b for _, b in xs))}
    n = len(xs)
    d2 = sum((ra[a] - rb[b]) ** 2 for a, b in xs)
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def main():
    rows = load(os.path.join(OUT, "hasil_gabungan.csv"))
    out = []
    for m in ("PINN", "VPINN", "DEM"):
        # seed-robustness runs (Section 7.5) share axis=="capacity" with the
        # original 16-cell grid but must not be mixed into the Stage-1 scorecard,
        # which is defined on one seed per cell; keep only seed 0 here.
        mine = [r for r in rows if r["method"] == m and r["axis"] in STAGE1
                and r.get("seed", "0") in ("0", "", None)
                and finite(num(r, "e_syy")) and finite(num(r, "scf"))]
        cap = [r for r in mine if r["axis"] == "capacity"]
        obj = [r for r in mine if r["axis"] == "objective_optimizer"]
        cap_e = [num(r, "e_syy") for r in cap]
        cap_d = [dev_scf(r) for r in cap]
        cap_u = [num(r, "e_ux") for r in cap]
        cap_t = [num(r, "wall_time") for r in cap]
        best_scf = min(cap, key=dev_scf)
        best_e = min(cap, key=lambda r: num(r, "e_syy"))
        anchor = next((r for r in rows if r["job_id"] == ANCHOR[m]), None)

        out.append(dict(
            metode=m, n_grid=len(cap),
            K1_dev_scf_med_pct=100 * st.median(cap_d),
            K1_dev_scf_min_pct=100 * min(cap_d),
            K1_dev_scf_max_pct=100 * max(cap_d),
            K2_e_syy_med_pct=100 * st.median(cap_e),
            K2_e_syy_min_pct=100 * min(cap_e),
            K3_e_ux_med_pct=100 * st.median(cap_u),
            K4_t_med_s=st.median(cap_t),
            K4_ms_per_eval=1e3 * num(anchor, "t_per_feval") if anchor else float("nan"),
            K4_job=ANCHOR[m],
            K5_spread=max(cap_e) / min(cap_e),
            K5_fail=sum(1 for e in cap_e if e > FAIL) / len(cap_e),
            K6_rho_capacity=rho_spearman(cap), K6_rho_objective=rho_spearman(obj),
            K7_bounded_below=BOUNDED[m],
            job_scf=best_scf["job_id"], job_e_syy=best_e["job_id"],
        ))

    with open(os.path.join(OUT, "tabel_seleksi.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # ranking: 1 = best on that criterion. K6 is "higher is better"
    # K1 (SCF) is deliberately excluded from the rank sum: SCF is a pointwise
    # quantity best assessed on its own terms (Section 7.2, 9.2), not folded into
    # a formulation-selection rank sum together with field-error, cost and
    # robustness criteria that are all defined as grid medians. It is still
    # computed and reported in the scorecard table for reference, alongside K7.
    crit = [("K2_e_syy_med_pct", 1), ("K3_e_ux_med_pct", 1),
            ("K4_t_med_s", 1), ("K4_ms_per_eval", 1), ("K5_spread", 1), ("K5_fail", 1),
            ("K6_rho_capacity", -1), ("K6_rho_objective", -1)]
    def avg_ranks(k, sign):
        # 1 = best; tied values share the mean of the ranks they occupy (standard
        # treatment of ties, as in Demsar 2006), instead of being split by row order
        v = {r["metode"]: (sign * r[k] if finite(r[k]) else float("inf")) for r in out}
        return {m: 1 + sum(1 for n in v if v[n] < v[m]) + 0.5 * (sum(1 for n in v if v[n] == v[m]) - 1)
                for m in v}

    rank_table = {k: avg_ranks(k, sign) for k, sign in crit}
    ranks = {r["metode"]: 0.0 for r in out}
    for k, _ in crit:
        for m, q in rank_table[k].items():
            ranks[m] += q
    for k, _ in crit:
        print(f"  rank {k:22s} " + "  ".join(f"{m}={q:g}" for m, q in rank_table[k].items()))

    # Sensitivity: does DEM still win with each criterion removed in turn?
    print("\nSensitivity: rank sum with one criterion dropped at a time")
    sensitivity_lines = []
    for skip_k, _ in crit:
        sub_crit = [(k, s) for k, s in crit if k != skip_k]
        sub_ranks = {r["metode"]: 0.0 for r in out}
        for k, _ in sub_crit:
            for m, q in rank_table[k].items():
                sub_ranks[m] += q
        winner = min(sub_ranks, key=sub_ranks.get)
        print(f"  without {skip_k:22s} -> winner = {winner:6s} {sub_ranks}")
        sensitivity_lines.append((skip_k, winner, dict(sub_ranks)))

    lines = ["# Skor Seleksi Model, Tahap 1\n",
             "Dibuat otomatis oleh `perbandingan/seleksi_model.py` dari `hasil_gabungan.csv`; "
             "skrip ini tidak melatih apa pun.\n",
             "Hanya sumbu tahap 1 yang dibaca: grid arsitektur 16 sel dan grid objektif kali "
             "optimizer. Hasil dari sumbu tahap 2 sengaja tidak dipakai, supaya pemilihan tidak "
             "melingkar. Statistik yang dilaporkan adalah median grid, bukan sel terbaik.\n",
             "Kriteria biaya memakai jangkar terkendali (6 thread, berurutan, satu mesin). "
             "K1 (SCF) dan K7 (bounded below) dihitung dan ditampilkan untuk referensi tapi "
             "sengaja tidak masuk rank sum: K1 karena SCF adalah kuantitas pointwise yang "
             "dinilai sendiri, bukan digabung ke skor kombinasi, dan K7 karena itu properti "
             "struktural formulasi, bukan hasil ukur.\n"]
    hdr = ["metode", "K1 dev SCF med [%]", "K1 rentang", "K2 e_syy med [%]", "K2 terbaik [%]",
           "K3 e_ux med [%]", "K4 waktu med [s]", "K4 ms/eval", "K5 sebar", "K5 gagal",
           "K6 rho kapasitas", "K6 rho objektif", "K7 terbatas di bawah", "jumlah peringkat"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("| " + " | ".join("---" for _ in hdr) + " |")
    for r in out:
        lines.append("| " + " | ".join([
            r["metode"], f"{r['K1_dev_scf_med_pct']:.3f}",
            f"{r['K1_dev_scf_min_pct']:.3f} - {r['K1_dev_scf_max_pct']:.3f}",
            f"{r['K2_e_syy_med_pct']:.4f}", f"{r['K2_e_syy_min_pct']:.4f}",
            f"{r['K3_e_ux_med_pct']:.4f}", f"{r['K4_t_med_s']:.0f}",
            f"{r['K4_ms_per_eval']:.1f}", f"{r['K5_spread']:.1f}", f"{r['K5_fail']:.2f}",
            f"{r['K6_rho_capacity']:+.3f}", f"{r['K6_rho_objective']:+.3f}",
            r["K7_bounded_below"], str(ranks[r["metode"]])]) + " |")
    best = min(ranks, key=ranks.get)
    lines.append(f"\nJumlah peringkat terkecil: **{best}**. Angka ini ringkasan; argumennya ada "
                 "pada bagian pemilihan model di manuskrip.\n")

    lines.append("\n## Sensitivity: rank sum with one criterion dropped at a time\n")
    lines.append("Each row removes one numeric criterion from the eight-criterion rank sum and "
                 "reports which formulation still wins.\n")
    lines.append("| criterion dropped | winner | rank sums |")
    lines.append("| --- | --- | --- |")
    for skip_k, winner, sub_ranks in sensitivity_lines:
        rs = ", ".join(f"{m}={v}" for m, v in sub_ranks.items())
        lines.append(f"| {skip_k} | {winner} | {rs} |")
    with open(os.path.join(OUT, "LAPORAN_Seleksi_Model.md"), "w") as f:
        f.write("\n".join(lines))
    for r in out:
        print(f"{r['metode']:6s} devSCF_med={r['K1_dev_scf_med_pct']:6.3f}% "
              f"e_syy_med={r['K2_e_syy_med_pct']:7.4f}% (min {r['K2_e_syy_min_pct']:.4f} "
              f"{r['job_e_syy']}) e_ux_med={r['K3_e_ux_med_pct']:7.4f}% "
              f"t_med={r['K4_t_med_s']:5.0f}s {r['K4_ms_per_eval']:5.1f} ms/eval "
              f"sebar={r['K5_spread']:5.1f} gagal={r['K5_fail']:.2f} "
              f"rho_cap={r['K6_rho_capacity']:+.3f} rho_obj={r['K6_rho_objective']:+.3f} "
              f"peringkat={ranks[r['metode']]}")


if __name__ == "__main__":
    main()
