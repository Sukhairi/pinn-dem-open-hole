"""Generate the job list for the staged (OFAT) ablation study."""

import json
import sys

DEPTHS = [4, 5, 6, 7]
WIDTHS = [16, 32, 64, 128]
LOSSES = ["pde", "pde_bc", "pde_bc_data"]
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]

# common sampling / budget settings
ABL = dict(n_int=1500, n_bnd=120, n_data=200, pt_seed=1234, net_seed=0,
           lr=3e-3, patience=100000, log_every=200, save_field=True)


def stage1():
    jobs = {}
    for d in DEPTHS:
        for w in WIDTHS:
            jid = f"s1_L{d}_W{w}"
            jobs[jid] = dict(stage="arch", layers=d, neurons=w,
                             loss="pde_bc", optimizer="adam_lbfgs",
                             adam_iters=2500, lbfgs_iters=8000,
                             max_seconds=21600, **ABL)
    return jobs


def stage2(layers, neurons):
    jobs = {}
    for l in LOSSES:
        for o in OPTIMS:
            jid = f"s2_{l}_{o}"
            jobs[jid] = dict(stage="lossopt", layers=layers, neurons=neurons,
                             loss=l, optimizer=o,
                             adam_iters=3000, lbfgs_iters=6000,
                             max_seconds=10800, **ABL)
    return jobs


def stage3(layers, neurons):
    cfg = dict(ABL)
    cfg.update(n_int=3000, n_bnd=250, n_data=200)
    return {"s3_produksi": dict(stage="final", layers=layers, neurons=neurons,
                                loss="pde_bc", optimizer="adam_lbfgs",
                                adam_iters=4000, lbfgs_iters=12000,
                                max_seconds=21600, **cfg)}


SCHEMES_A = ["grid", "random", "sobol", "lhs", "hole", "mixed", "rar"]
DENSITIES_B = [400, 750, 3000, 6000]          # 1500 diwakili oleh s4a_mixed
FRACTIONS_C = [0.25, 0.50, 0.75, 1.00]        # 0.00 diwakili oleh s4a_random


def stage4(layers, neurons):
    """Ablation titik kolokasi pada arsitektur, loss, dan optimizer yang dikunci."""
    base = dict(stage="collocation", layers=layers, neurons=neurons,
                loss="pde_bc", optimizer="adam_lbfgs",
                adam_iters=2500, lbfgs_iters=8000, max_seconds=28800, **ABL)
    jobs = {}
    for sch in SCHEMES_A:                      # A: jenis sebaran, N tetap
        jobs[f"s4a_{sch}"] = {**base, "scheme": sch,
                              "near_frac": 0.35 if sch == "mixed" else 0.0}
    for n in DENSITIES_B:                      # B: kerapatan, anggaran iterasi tetap
        jobs[f"s4b_N{n}"] = {**base, "scheme": "mixed", "near_frac": 0.35, "n_int": n}
    for f in FRACTIONS_C:                      # C: fraksi titik dekat lubang
        jobs[f"s4c_f{int(round(100 * f)):03d}"] = {**base, "scheme": "mixed",
                                                   "near_frac": f}
    return jobs


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "1":
        jobs = stage1()
        out = "jobs_stage1.json"
    elif what == "4":
        L, W = int(sys.argv[2]), int(sys.argv[3])
        jobs = stage4(L, W)
        out = "jobs_stage4.json"
    else:
        L, W = int(sys.argv[2]), int(sys.argv[3])
        jobs = stage3(L, W)
        jobs.update(stage2(L, W))
        out = "jobs_stage23.json"
    json.dump(jobs, open(out, "w"), indent=1)
    print(out, len(jobs), "jobs")
    print(" ".join(jobs.keys()))
