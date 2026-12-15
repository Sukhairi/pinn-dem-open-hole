"""Ablation B for the Deep Energy Method: the boundary-condition enforcement axis.

Where Ablation A varies what is added to the energy functional, Ablation B keeps
the functional fixed at the pure total potential energy and varies how the
essential (Dirichlet) symmetry conditions ux(0, y) = 0 and uy(x, 0) = 0 are
imposed:

    hard        Distance-function ansatz uh = xh * N_u, vh = yh * N_v. The
                conditions hold pointwise and exactly, and the admissible space
                is a true subspace of the energy space. This is the DEM
                formulation used as the Ablation A baseline.

    soft        The raw network output is used and the symmetry conditions enter
                as a quadratic boundary penalty W_DIR * (mean ux(0,y)^2 +
                mean uy(x,0)^2). Note that without this penalty the functional
                would be unbounded below: a rigid translation in +y raises
                W_ext linearly at no cost in U_int. The penalty is quadratic in
                the displacement, so the sum stays bounded below for any
                positive weight, but the conditioning of the minimisation is
                what this row of the ablation measures.

    hard_data   Hard ansatz plus the sparse FEM displacement misfit
                W_DATA * mean(|u - u_obs|^2), with the same sensor count and
                sensor placement as the PINN study. This isolates the value of
                observations from the value of BC enforcement.

The architecture grid, optimizer grid, network family, budget accounting and
reported metrics are identical to Ablation A and to the PINN study.

Usage
-----
    python ablation_B_bc.py gen 1
    python ablation_B_bc.py run jobs_B_stage1.json
    python ablation_B_bc.py gen 2 <layers> <neurons>
    python ablation_B_bc.py run jobs_B_stage2.json
    python ablation_B_bc.py gen 3 <layers> <neurons>
    python ablation_B_bc.py run jobs_B_stage3.json
    python ablation_B_bc.py summary

Add ``--force`` to a run to recompute jobs whose result file already exists.
Results land in results_B/runs/<job_id>.json with the same schema as Ablation A.
"""

import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)

import dem_model as D

_TAG = "B"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_B")

# ----------------------------------------------------------------------
# Ablation grid
# ----------------------------------------------------------------------
DEPTHS = [4, 5, 6, 7]
WIDTHS = [16, 32, 64, 128]
BCS = ["hard", "soft", "hard_data"]
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]

ABL = dict(n_rho=40, n_theta=40, n_edge=200, n_data=200,
           net_seed=0, lr=3e-3, patience=100000, log_every=200,
           save_field=True)

# ----------------------------------------------------------------------
# Quadrature presets
# ----------------------------------------------------------------------
# "matched" makes the DEM point budget equal to the PINN study's, so wall-time
# and accuracy can be compared without a point-count advantage on either side:
#   PINN  1500 collocation points + 5 x 120 = 600 boundary points
#   DEM   2 x 27 x 27 = 1458 domain points + 5 x 120 = 600 edge points
# "full" is the richer rule the DEM formulation would normally use.
#   DEM   2 x 40 x 40 = 3200 domain points + 5 x 200 = 1000 edge points
# Results land in separate folders so the two studies never mix.
QUAD_PRESETS = {
    "matched": dict(n_rho=27, n_theta=27, n_edge=120),
    "full":    dict(n_rho=40, n_theta=40, n_edge=200),
}
QUAD = "full"


def set_quad(q):
    """Select the quadrature preset and point every output path at it."""
    global OUT, QUAD
    if q not in QUAD_PRESETS:
        raise SystemExit(f"preset kuadratur tidak dikenal: {q}. "
                         f"Pilihan: {', '.join(QUAD_PRESETS)}")
    QUAD = q
    ABL.update(QUAD_PRESETS[q])
    OUT = os.path.join(HERE, "results_%s_" % _TAG + q)
    return OUT


def jobs_name(stage):
    return f"jobs_{_TAG}_{QUAD}_stage{stage}.json"


BC_FLAGS = {
    "hard":      dict(hard_bc=True,  soft_dirichlet=False, use_data=False),
    "soft":      dict(hard_bc=False, soft_dirichlet=True,  use_data=False),
    "hard_data": dict(hard_bc=True,  soft_dirichlet=False, use_data=True),
}


def stage1():
    jobs = {}
    for d in DEPTHS:
        for w in WIDTHS:
            jobs[f"s1_L{d}_W{w}"] = dict(
                stage="arch", layers=d, neurons=w,
                bc="hard", optimizer="adam_lbfgs",
                adam_iters=2500, lbfgs_iters=8000, max_seconds=2700, quad=QUAD, **ABL)
    return jobs


def stage2(layers, neurons):
    jobs = {}
    for b in BCS:
        for o in OPTIMS:
            jobs[f"s2_{b}_{o}"] = dict(
                stage="bcopt", layers=layers, neurons=neurons,
                bc=b, optimizer=o,
                adam_iters=3000, lbfgs_iters=6000, max_seconds=1800, quad=QUAD, **ABL)
    return jobs


def stage3(layers, neurons):
    cfg = dict(ABL)
    cfg.update(n_rho=int(round(1.6 * ABL['n_rho'])),
               n_theta=int(round(1.6 * ABL['n_theta'])),
               n_edge=2 * ABL['n_edge'])
    return {"s3_produksi": dict(
        stage="final", layers=layers, neurons=neurons,
        bc="hard", optimizer="adam_lbfgs",
        adam_iters=4000, lbfgs_iters=12000, max_seconds=6000, quad=QUAD, **cfg)}


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def run_one(jobs, jid, ref, force=False):
    job = jobs[jid]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "fields"), exist_ok=True)
    out_json = os.path.join(OUT, "runs", f"{jid}.json")
    if os.path.exists(out_json) and not force:
        print(f"[skip] {jid}", flush=True)
        return

    flags = BC_FLAGS[job["bc"]]
    quad = D.make_quadrature(job["n_rho"], job["n_theta"], job["n_edge"])

    data = None
    if flags["use_data"]:
        xy_d, uv_d, _ = D.data_points(ref, job["n_data"], job["net_seed"] + 1234)
        data = (xy_d, uv_d)

    obj = D.Objective(quad, soft_natural=False,
                      soft_dirichlet=flags["soft_dirichlet"], data=data,
                      w_nat=job.get("w_nat"), w_dir=job.get("w_dir"),
                      w_data=job.get("w_data"))
    net = D.DEMNet(job["layers"], job["neurons"], seed=job["net_seed"],
                   hard_bc=flags["hard_bc"])
    n_par = sum(p.numel() for p in net.parameters())

    t0 = time.time()
    tr = D.train(net, obj,
                 optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"],
                 lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"],
                 patience=job["patience"],
                 log_every=job["log_every"],
                 max_seconds=job["max_seconds"])
    err, pred = D.evaluate(net, ref)

    # residual symmetry violation, reported for every row so that "hard" and
    # "soft" can be compared on the same footing
    with torch.no_grad():
        u_l = net(quad["xy_left"])[:, 0:1]
        v_b = net(quad["xy_bot"])[:, 1:2]
        dir_viol = float(torch.sqrt(torch.mean(u_l ** 2) + torch.mean(v_b ** 2)))

    rec = dict(job_id=jid, ablation="B_bc",
               **{k: job[k] for k in ("layers", "neurons", "bc", "optimizer",
                                      "adam_iters", "lbfgs_iters", "stage")},
               loss=job["bc"],                      # alias for shared plotting code
               n_params=n_par, max_seconds=job["max_seconds"],
               n_quad=quad["n_dom"], quad=job.get("quad", QUAD),
               w_nat=obj.w_nat, w_dir=obj.w_dir, w_data=obj.w_data, n_rho=job["n_rho"], n_theta=job["n_theta"],
               final_loss=tr["final_loss"], loss_parts=tr["parts"],
               Pi_final=tr["parts"]["Pi"], dir_violation=dir_viol,
               iters=tr["iters"], wall_time=time.time() - t0, **err)
    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(os.path.join(OUT, "runs", f"{jid}_hist.npy"),
            np.array(tr["history"], dtype=object), allow_pickle=True)

    if job["save_field"]:
        np.savez_compressed(os.path.join(OUT, "fields", f"{jid}.npz"), pred=pred,
                            history=np.array([(h[0], h[1]) for h in tr["history"]]))
        torch.save(net.state_dict(), os.path.join(OUT, "fields", f"{jid}_net.pt"))

    print(f"[done] {jid}  L={job['layers']} W={job['neurons']} bc={job['bc']} "
          f"{job['optimizer']}  Pi={tr['parts']['Pi']:.6e}  "
          f"e_u={err['e_u_fem']:.4f} e_v={err['e_v_fem']:.4f} "
          f"e_syy={err['e_syy_fem']:.4f}  SCF={err['scf_dem']:.3f}  "
          f"dir={dir_viol:.2e}  {time.time() - t0:.0f}s", flush=True)


def run_all(json_file, force=False):
    jobs = json.load(open(json_file))
    first = next(iter(jobs.values()))
    set_quad(first.get("quad", QUAD))
    print(f"[quad] preset '{QUAD}': n_rho={first['n_rho']} "
          f"n_theta={first['n_theta']} n_edge={first['n_edge']} -> {OUT}")
    ref = D.load_reference()
    total = len(jobs)
    for i, jid in enumerate(jobs, 1):
        print(f"\n--- [{i}/{total}] {jid} ---", flush=True)
        run_one(jobs, jid, ref, force=force)


def summary():
    rows = [json.load(open(f)) for f in
            sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    if not rows:
        print("no results in", OUT)
        return
    cols = ["job_id", "stage", "layers", "neurons", "bc", "optimizer",
            "n_params", "Pi_final", "dir_violation", "e_u_fem", "e_v_fem",
            "e_syy_fem", "e_syy_ana", "scf_dem", "iters", "wall_time"]
    path = os.path.join(OUT, f"ringkasan_ablation_B_{QUAD}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{path}  ({len(rows)} runs)")
    best = min(rows, key=lambda r: r["e_syy_fem"])
    print(f"best by e_syy_fem : {best['job_id']}  L={best['layers']} "
          f"W={best['neurons']}  e_syy={100*best['e_syy_fem']:.2f} %  "
          f"SCF={best['scf_dem']:.4f}")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]

    if cmd == "gen":
        what = sys.argv[2]
        q = "full"
        if "--quad" in sys.argv:
            q = sys.argv[sys.argv.index("--quad") + 1]
        set_quad(q)
        if what == "1":
            jobs, out = stage1(), jobs_name(1)
        elif what == "2":
            jobs, out = stage2(int(sys.argv[3]), int(sys.argv[4])), jobs_name(2)
        else:
            jobs, out = stage3(int(sys.argv[3]), int(sys.argv[4])), jobs_name(3)
        json.dump(jobs, open(os.path.join(HERE, out), "w"), indent=1)
        print(out, len(jobs), "jobs")
        print(" ".join(jobs))

    elif cmd == "run":
        run_all(sys.argv[2], force="--force" in sys.argv)

    elif cmd == "summary":
        q = "full"
        if "--quad" in sys.argv:
            q = sys.argv[sys.argv.index("--quad") + 1]
        set_quad(q)
        summary()

    else:
        print(__doc__)
        sys.exit(1)
