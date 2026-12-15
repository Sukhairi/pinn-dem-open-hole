"""Collect every PINN, VPINN and DEM ablation record into one tidy CSV.

Data-driven results are deliberately NOT collected here (decision 2026-09-17).
The mixed-form PINN of ``Atribusi/`` is collected with method "PINN_mixed"; it
enters only the attribution table, never the per-method ablation statistics.

Sources (relative to PINN_PlateHole/), all optional, missing folders are skipped
    results/runs/*.json                       PINN  tahap 1-3 (+ tahap 4 if present)
    DEM/results_{A,B,C,D}_matched/runs/*.json DEM   sumbu A-D
    VPINN/results_V_matched/runs/*.json       VPINN V1-V7
    Atribusi/results_M/runs/*.json            PINN strong anchors and PINN_mixed

Output: perbandingan/keluaran/hasil_gabungan.csv, one row per run.

Usage:  python kumpul_hasil.py
"""

import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTDIR = os.path.join(HERE, "keluaran")

# generic axis, shared by the three methods
AXIS = {
    ("PINN", "arch"): "capacity", ("PINN", "lossopt"): "objective_optimizer",
    ("PINN", "final"): "production", ("PINN", "collocation"): "discretization",
    ("DEM", "A:arch"): "capacity", ("DEM", "A:lossopt"): "objective_optimizer",
    ("DEM", "A:final"): "production", ("DEM", "B:bcopt"): "dirichlet",
    ("DEM", "C:points"): "discretization", ("DEM", "C:pointopt"): "discretization_optimizer",
    ("DEM", "D:act"): "activation", ("DEM", "D:actcap"): "activation_capacity",
    ("DEM", "D:actctl"): "activation_control", ("DEM", "D:actseed"): "seed",
    ("DEM", "D:final_cal"): "calibration",
    ("DEM", "D:cal_budget"): "calibration_budget",
    ("VPINN", "V1_arch"): "capacity", ("VPINN", "V2_lossopt"): "objective_optimizer",
    ("VPINN", "V3_bc"): "dirichlet", ("VPINN", "V4_test"): "discretization",
    ("VPINN", "V5_form"): "form", ("VPINN", "V6_act"): "activation",
    ("VPINN", "V7_seed"): "seed",
}

COLS = ["method", "variant", "study", "stage", "axis", "job_id", "layers", "neurons",
        "n_params", "act", "optimizer", "objective", "bc_mode", "form", "deriv_order",
        "disc_type", "disc_level", "n_eval_pts", "seed", "final_loss", "Pi",
        "e_ux", "e_uy", "e_syy", "e_syy_ana", "scf", "iters", "n_fevals", "wall_time",
        "t_per_feval", "torch_threads", "gap_test", "gap_quad", "Pi_cross",
        "res_strong_cross", "res_weak_cross", "trac_hole_rms", "quad", "source"]


def _seed_from_id(jid, default=0):
    m = re.search(r"_seed(\d+)$", jid)
    return int(m.group(1)) if m else default


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pinn_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "runs", "*.json"))):
        r = json.load(open(f))
        st = r.get("stage")
        if (("PINN", st)) not in AXIS:
            continue
        rows.append(dict(
            method="PINN", variant="strong", study="PINN", stage=st, axis=AXIS[("PINN", st)],
            job_id=r["job_id"], layers=r["layers"], neurons=r["neurons"],
            n_params=r["n_params"], act="tanh", optimizer=r["optimizer"],
            objective=r["loss"], bc_mode="hard", form="strong", deriv_order=2,
            disc_type="collocation", disc_level=r.get("scheme", "mixed"),
            n_eval_pts=r.get("n_int_actual", r.get("n_int")), seed=r.get("net_seed", 0),
            final_loss=r["final_loss"], Pi=None, e_ux=r["e_u_fem"], e_uy=r["e_v_fem"],
            e_syy=r["e_syy_fem"], e_syy_ana=r["e_syy_ana"], scf=r["scf_pinn"],
            iters=r["iters"], n_fevals=None, wall_time=r["wall_time"], t_per_feval=None,
            # run_one.py pins torch to one thread and drive.sh runs jobs in parallel
            torch_threads=1, quad="-", source=os.path.relpath(f, ROOT)))
    return rows


def dem_rows():
    rows = []
    for s in "ABCD":
        for f in sorted(glob.glob(os.path.join(ROOT, "DEM", f"results_{s}_matched", "runs", "*.json"))):
            r = json.load(open(f))
            st = r.get("stage")
            if s == "B" and ("mirrored_from" in r or st in ("arch", "final")):
                continue                              # copies of sumbu A
            key = ("DEM", f"{s}:{st}")
            if key not in AXIS:
                continue
            level = r.get("scheme", "gauss")
            if s == "C":
                level = f"{r['scheme']}_N{r.get('n_dom', r.get('n_quad'))}"
            rows.append(dict(
                method="DEM", variant="energy", study=f"DEM_{s}", stage=st, axis=AXIS[key],
                job_id=r["job_id"], layers=r["layers"], neurons=r["neurons"],
                n_params=r["n_params"], act=r.get("act", "tanh"), optimizer=r["optimizer"],
                objective=r.get("loss") if s == "A" else ("energy" if s != "B" else "energy"),
                bc_mode=r.get("bc", "hard"), form="energy", deriv_order=1,
                disc_type="quadrature" if level == "gauss" else "monte_carlo",
                disc_level=level, n_eval_pts=r.get("n_quad"),
                seed=_seed_from_id(r["job_id"], 0),
                # sumbu D re-integrates the trained net on a 3x finer rule; that energy
                # is the honest one (the training rule can alias, see LAPORAN_Sumbu_D)
                final_loss=r["final_loss"], Pi=r.get("Pi_halus", r.get("Pi_final")),
                e_ux=r["e_u_fem"],
                e_uy=r["e_v_fem"], e_syy=r["e_syy_fem"], e_syy_ana=r["e_syy_ana"],
                scf=r["scf_dem"], iters=r["iters"], n_fevals=None, wall_time=r["wall_time"],
                t_per_feval=None, torch_threads=1 if s in "AB" else None,
                quad=r.get("quad", "matched"), source=os.path.relpath(f, ROOT)))
    return rows


def unified_rows(folder, default_method):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, folder, "runs", "*.json"))):
        r = json.load(open(f))
        method = r.get("method", default_method)
        st = r["stage"]
        axis = AXIS.get((method, st)) or AXIS.get(("VPINN", st)) or r.get("axis")
        if st.startswith("M"):
            axis = "form" if st == "M1_core" else "objective_optimizer_mixed"
        level = r.get("disc_type")
        if r.get("family"):
            level = (f"{r['family']}_h{r['n_er']}x{r['n_et']}_p{r['p']}_Q{r['Q']}"
                     f"_rp{r['rho_power']}_{r['norm']}")
        rows.append(dict(
            method=method, variant=r.get("form"), study=folder.split("/")[0], stage=st,
            axis=axis, job_id=r["job_id"], layers=r["layers"], neurons=r["neurons"],
            n_params=r["n_params"], act=r.get("act", "tanh"), optimizer=r["optimizer"],
            objective=r.get("objective"), bc_mode=r.get("bc_mode", "hard"),
            form=r.get("form"),
            deriv_order=r.get("deriv_order", {"V1": 2, "V2": 1, "energy": 1}.get(r.get("form"))),
            disc_type=r.get("disc_type"), disc_level=level, n_eval_pts=r.get("n_eval_pts"),
            seed=r.get("seed", 0), final_loss=r["final_loss"],
            Pi=r.get("Pi_cross") if method == "DEM" else None,
            e_ux=r["e_ux"], e_uy=r["e_uy"], e_syy=r["e_syy"], e_syy_ana=r.get("e_syy_ana"),
            scf=r["scf"], iters=r["iters"], n_fevals=r.get("n_fevals"),
            wall_time=r["wall_time"], t_per_feval=r.get("t_per_feval"),
            torch_threads=r.get("torch_threads"), gap_test=r.get("gap_test"),
            gap_quad=r.get("gap_quad"), Pi_cross=r.get("Pi_cross"),
            res_strong_cross=r.get("res_strong_cross"), res_weak_cross=r.get("res_weak_cross"),
            trac_hole_rms=r.get("trac_hole_rms"), quad=r.get("quad", "matched"),
            source=os.path.relpath(f, ROOT)))
    return rows


def main():
    rows = pinn_rows() + dem_rows()
    rows += unified_rows("VPINN/results_V_matched", "VPINN")
    rows += unified_rows("Atribusi/results_M", "PINN_mixed")
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "hasil_gabungan.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    c = Counter((r["method"], r["axis"]) for r in rows)
    print(path, len(rows), "run")
    for (m, a), n in sorted(c.items(), key=lambda t: (t[0][0], str(t[0][1]))):
        print(f"  {m:11s} {str(a):28s} {n:3d}")
    return rows


if __name__ == "__main__":
    main()
