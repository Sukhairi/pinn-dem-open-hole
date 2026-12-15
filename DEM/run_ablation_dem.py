"""Run the whole DEM ablation study, end to end, inside this folder.

The DEM study is self-contained: every script here imports only dem_model, the
FEM reference is read from this folder, and every result is written under this
folder. Nothing reaches into the parent PINN project.

Pipeline
--------
    selftest   quadrature verification; the chain aborts if it does not PASS
    A1         Ablation A stage 1, architecture sweep, 16 jobs
    pick       choose the winning (layers, neurons) by e_syy_fem
    A2         Ablation A stage 2, energy functional x optimizer, 9 jobs
    A3         Ablation A stage 3, production run, 1 job
    mirror     copy A stage 1 into results_B as the bc = "hard" rows
    B2         Ablation B stage 2, BC enforcement x optimizer, 9 jobs
    B3         Ablation B stage 3, production run, 1 job
    summary    write ringkasan_ablation_A.csv and ringkasan_ablation_B.csv
    report     figures and LAPORAN_Ablation_DEM.md

Why "mirror" instead of running B stage 1
-----------------------------------------
Ablation B's bc = "hard" row and Ablation A's loss = "energy" row are the same
configuration: same ansatz, same functional, same seed, same quadrature, same
budget. Running B stage 1 would recompute 16 jobs and reproduce A's numbers bit
for bit. The mirror step copies them instead and stamps each copied record with
mirrored_from = "results_A", so the provenance stays visible in the result file.
Pass --run-b1 to compute them independently anyway, as a cross-check.

Every stage runs in a FRESH python process. That is deliberate: a long batch
started before a source edit keeps the old module in memory for its whole life,
which is exactly how a previous run of the PINN study produced a full set of
results against constants that had already been corrected on disk.

Usage
-----
    python run_ablation_dem.py all
    python run_ablation_dem.py all --layers 5 --neurons 64   (skip the pick)
    python run_ablation_dem.py A1
    python run_ablation_dem.py A2 A3
    python run_ablation_dem.py --from B2
    python run_ablation_dem.py report

Every stage is resumable: the runners skip jobs whose result file already
exists, so an interrupted chain is continued by repeating the same command.
Console output is mirrored into logs/NN_<step>.log.
"""

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
QUAD = "full"


def paths(q):
    return (os.path.join(HERE, f"results_A_{q}"),
            os.path.join(HERE, f"results_B_{q}"),
            os.path.join(HERE, f"winner_{q}.json"))

STEPS = ["selftest", "A1", "pick", "A2", "A3", "mirror", "B2", "B3",
         "summary", "report"]


# ----------------------------------------------------------------------
def _stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, log_name):
    """Run a command in a fresh process, mirroring output to console and log."""
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, f"{QUAD}_{log_name}")
    print(f"\n{'=' * 74}\n[{_stamp()}] {' '.join(cmd)}\n{'=' * 74}", flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== [{_stamp()}] {' '.join(cmd)} ===\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        proc.wait()
        log.write(f"=== exit {proc.returncode} ===\n")
    if proc.returncode != 0:
        raise SystemExit(f"[gagal] langkah '{log_name}' keluar dengan kode "
                         f"{proc.returncode}. Log: {log_path}")
    return proc.returncode


def py(*args):
    return [sys.executable] + list(args)


def read_winner(args):
    if args.layers and args.neurons:
        return args.layers, args.neurons
    _, _, winner = paths(QUAD)
    if os.path.exists(winner):
        w = json.load(open(winner))
        return w["layers"], w["neurons"]
    raise SystemExit("Pemenang tahap 1 belum ada. Jalankan langkah 'pick' "
                     "lebih dulu, atau berikan --layers dan --neurons.")


# ----------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------
def step_selftest(args):
    run(py("dem_model.py"), "00_selftest.log")
    # dem_model prints PASS/FAIL but exits 0 either way, so check the log
    log = open(os.path.join(LOGS, "00_selftest.log"), encoding="utf-8").read()
    if "PASS" not in log.rsplit("=== [", 1)[-1]:
        raise SystemExit("Uji kuadratur tidak PASS. Rantai dihentikan; "
                         "memeriksa dem_model.make_quadrature lebih dulu.")


def step_A1(args):
    run(py("ablation_A_loss.py", "gen", "1", "--quad", QUAD), "01_A1.log")
    run(py("ablation_A_loss.py", "run", f"jobs_A_{QUAD}_stage1.json"), "01_A1.log")


def step_pick(args):
    ra, _, winner = paths(QUAD)
    rows = [json.load(open(f)) for f in
            sorted(glob.glob(os.path.join(ra, "runs", "s1_*.json")))]
    if not rows:
        raise SystemExit("Tidak ada hasil tahap 1 di results_A/runs.")
    best = min(rows, key=lambda r: r["e_syy_fem"])

    # Selection rule. Plain argmin is the wrong instrument here: across the
    # whole stage-1 grid the final energy agrees to six significant digits and
    # the sigma_yy error moves by well under a tenth of a percentage point, so
    # the spread is dominated by where L-BFGS happened to stall rather than by
    # capacity. With a single network seed that difference cannot be resolved,
    # so argmin selects noise and then carries the largest, slowest
    # architecture through every later stage. The parsimony rule keeps the
    # configurations within --pick-tol of the best error and takes the one with
    # the fewest parameters.
    if args.pick_rule == "argmin":
        chosen = best
    else:
        cap = best["e_syy_fem"] * (1.0 + args.pick_tol)
        chosen = min([r for r in rows if r["e_syy_fem"] <= cap],
                     key=lambda r: r["n_params"])

    json.dump(dict(job_id=chosen["job_id"], layers=chosen["layers"],
                   neurons=chosen["neurons"], n_params=chosen["n_params"],
                   e_syy_fem=chosen["e_syy_fem"], e_u_fem=chosen["e_u_fem"],
                   e_v_fem=chosen["e_v_fem"], scf_dem=chosen["scf_dem"],
                   wall_time=chosen["wall_time"],
                   aturan=args.pick_rule, toleransi=args.pick_tol,
                   error_terbaik_di_grid=best["e_syy_fem"],
                   job_error_terbaik=best["job_id"],
                   dipilih_pada=_stamp(), dari=f"{len(rows)} konfigurasi"),
              open(winner, "w"), indent=1)
    print(f"\n[pick] aturan '{args.pick_rule}'"
          + (f", toleransi {100 * args.pick_tol:.0f} %"
             if args.pick_rule != "argmin" else ""))
    print(f"[pick] error terbaik di grid : {best['job_id']:12s} "
          f"{100 * best['e_syy_fem']:.4f} %  {best['n_params']:6d} par  "
          f"{best['wall_time']:.0f} s")
    print(f"[pick] dipilih               : {chosen['job_id']:12s} "
          f"{100 * chosen['e_syy_fem']:.4f} %  {chosen['n_params']:6d} par  "
          f"{chosen['wall_time']:.0f} s")
    print(f"[pick] disimpan ke {winner}")


def step_A2(args):
    L, W = read_winner(args)
    run(py("ablation_A_loss.py", "gen", "2", str(L), str(W), "--quad", QUAD), "02_A2.log")
    run(py("ablation_A_loss.py", "run", f"jobs_A_{QUAD}_stage2.json"), "02_A2.log")


def step_A3(args):
    L, W = read_winner(args)
    run(py("ablation_A_loss.py", "gen", "3", str(L), str(W), "--quad", QUAD), "03_A3.log")
    run(py("ablation_A_loss.py", "run", f"jobs_A_{QUAD}_stage3.json"), "03_A3.log")


def step_mirror(args):
    """Copy Ablation A stage 1 into results_B as the bc = "hard" rows."""
    if args.run_b1:
        run(py("ablation_B_bc.py", "gen", "1", "--quad", QUAD), "04_B1.log")
        run(py("ablation_B_bc.py", "run", f"jobs_B_{QUAD}_stage1.json"), "04_B1.log")
        return

    ra, rb, _ = paths(QUAD)
    src = os.path.join(ra, "runs")
    dst = os.path.join(rb, "runs")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(src, "s1_*.json"))):
        rec = json.load(open(f))
        out = os.path.join(dst, os.path.basename(f))
        if os.path.exists(out):
            continue
        rec["ablation"] = "B_bc"
        rec["bc"] = "hard"
        rec["loss"] = "hard"
        rec["dir_violation"] = 0.0        # hard ansatz satisfies it exactly
        rec["mirrored_from"] = os.path.basename(ra)
        rec["mirror_note"] = ("konfigurasi identik dengan baris loss=energy "
                              "pada Ablasi A: ansatz, fungsional, seed, "
                              "kuadratur dan anggaran sama persis")
        json.dump(rec, open(out, "w"), indent=1)
        hist = f.replace(".json", "_hist.npy")
        if os.path.exists(hist):
            import shutil
            shutil.copyfile(hist, os.path.join(dst, os.path.basename(hist)))
        n += 1
    print(f"[mirror] {n} rekaman tahap 1 disalin dari results_A ke results_B "
          f"dengan penanda mirrored_from")


def step_B2(args):
    L, W = read_winner(args)
    run(py("ablation_B_bc.py", "gen", "2", str(L), str(W), "--quad", QUAD), "05_B2.log")
    run(py("ablation_B_bc.py", "run", f"jobs_B_{QUAD}_stage2.json"), "05_B2.log")


def step_B3(args):
    L, W = read_winner(args)
    run(py("ablation_B_bc.py", "gen", "3", str(L), str(W), "--quad", QUAD), "06_B3.log")
    run(py("ablation_B_bc.py", "run", f"jobs_B_{QUAD}_stage3.json"), "06_B3.log")


def step_summary(args):
    run(py("ablation_A_loss.py", "summary", "--quad", QUAD), "07_summary.log")
    run(py("ablation_B_bc.py", "summary", "--quad", QUAD), "07_summary.log")


def step_report(args):
    run(py("report_dem.py", "--quad", QUAD), "08_report.log")


HANDLERS = {
    "selftest": step_selftest, "A1": step_A1, "pick": step_pick,
    "A2": step_A2, "A3": step_A3, "mirror": step_mirror,
    "B2": step_B2, "B3": step_B3, "summary": step_summary,
    "report": step_report,
}


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Penggerak rantai studi ablasi DEM, mandiri di folder ini.")
    p.add_argument("steps", nargs="*", default=[],
                   help="langkah yang dijalankan, atau 'all' untuk seluruh rantai. "
                        "Pilihan: " + ", ".join(STEPS))
    p.add_argument("--from", dest="from_step", default=None,
                   help="jalankan dari langkah ini sampai selesai")
    p.add_argument("--layers", type=int, default=None,
                   help="kedalaman pemenang, melewati langkah 'pick'")
    p.add_argument("--neurons", type=int, default=None,
                   help="lebar pemenang, melewati langkah 'pick'")
    p.add_argument("--quad", default="full", choices=["matched", "full"],
                   help="preset kuadratur: matched menyamakan jumlah titik "
                        "dengan studi PINN (1458 + 600), full memakai aturan "
                        "yang lebih kaya (3200 + 1000)")
    p.add_argument("--pick-rule", default="parsimony",
                   choices=["parsimony", "argmin"],
                   help="cara memilih pemenang tahap 1")
    p.add_argument("--pick-tol", type=float, default=0.15,
                   help="toleransi relatif aturan parsimoni terhadap error "
                        "terbaik di grid (default 0.15)")
    p.add_argument("--run-b1", action="store_true",
                   help="hitung ulang tahap 1 Ablasi B alih-alih menyalinnya "
                        "dari Ablasi A; hanya untuk uji silang")
    args = p.parse_args()

    global QUAD
    QUAD = args.quad

    if args.from_step:
        if args.from_step not in STEPS:
            raise SystemExit(f"Langkah tidak dikenal: {args.from_step}")
        todo = STEPS[STEPS.index(args.from_step):]
    elif not args.steps or args.steps == ["all"]:
        todo = list(STEPS)
    else:
        for s in args.steps:
            if s not in STEPS:
                raise SystemExit(f"Langkah tidak dikenal: {s}")
        todo = args.steps

    t0 = datetime.datetime.now()
    print(f"[{_stamp()}] rantai: {' -> '.join(todo)}")
    print(f"[{_stamp()}] folder kerja: {HERE}")
    print(f"[{_stamp()}] preset kuadratur: {QUAD}")
    for s in todo:
        HANDLERS[s](args)
    dt = datetime.datetime.now() - t0
    print(f"\n[{_stamp()}] selesai, {len(todo)} langkah, durasi {dt}")


if __name__ == "__main__":
    main()
