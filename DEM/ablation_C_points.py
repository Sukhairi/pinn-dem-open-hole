"""Ablation C for the Deep Energy Method: the collocation point distribution.

Ablations A and B hold the point set fixed at the transfinite polar Gauss rule.
This one holds the functional and the boundary treatment fixed at the baseline
(pure energy, hard Dirichlet ansatz) and varies where the domain points sit and
what weight each one carries.

The five schemes
----------------
    gauss             the deterministic transfinite polar Gauss-Legendre rule,
                      structured and near-uniform in the mapped coordinates.
                      This is the baseline used by ablations A and B.

    uniform_random    Monte-Carlo, uniform over the domain area by rejection
                      sampling, weights = Area / N. Unbiased.

    clustered         Monte-Carlo, denser near the hole. rho is drawn from
                      q(rho) = beta + (1-beta)(a+1)(1-rho)^a with a = 2 and a
                      uniform floor beta = 0.2, theta uniform. Each sample
                      carries the importance weight 1 / (N p(x)) so the
                      estimator stays unbiased.

    clustered_naive   the SAME points as "clustered" but with equal weights
                      Area / N, which is what carrying PINN collocation
                      intuition into DEM produces. Included deliberately: the
                      energy is an integral, so dropping the 1/p factor does not
                      merely add noise, it replaces Pi by a different functional
                      whose minimiser is not the elasticity solution.

    mixed             half the points uniform over the area, half clustered near
                      the hole, weighted by the mixture density. Unbiased.

Why the naive scheme is not a strawman
--------------------------------------
Before training anything, `python ablation_C_points.py check` integrates three
quantities with closed-form answers over each point set. Integrating a constant,
or the strain energy of a linear field whose energy density is constant, cannot
distinguish the schemes at all: any rule whose weights sum to the domain area
passes both. The discriminating probe is the integral of x^2 + y^2, which is
small near the hole and large in the far field. On that probe the naive scheme
misses by about 61 percent with a seed-to-seed scatter under 1 percent, which is
the signature of a systematic bias rather than of Monte-Carlo noise.

Stages
------
    stage 1   scheme x point count, at the architecture chosen by ablation A
    stage 2   scheme x optimizer, at a fixed point count
    stage 3   production run with the baseline scheme

Usage
-----
    python ablation_C_points.py check --quad matched
    python ablation_C_points.py gen 1 <layers> <neurons> --quad matched
    python ablation_C_points.py run jobs_C_matched_stage1.json
    python ablation_C_points.py gen 2 <layers> <neurons> --quad matched
    python ablation_C_points.py run jobs_C_matched_stage2.json
    python ablation_C_points.py summary --quad matched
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

_TAG = "C"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_C")

# ----------------------------------------------------------------------
# Ablation grid
# ----------------------------------------------------------------------
SCHEMES = list(D.POINT_SCHEMES)
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]
N_POINTS = [400, 800, 1458, 3200]

ABL = dict(n_edge=200, n_data=200, net_seed=0, pt_seed=0,
           lr=3e-3, patience=100000, log_every=200, save_field=False)

QUAD_PRESETS = {
    "matched": dict(n_dom=1458, n_edge=120),
    "full":    dict(n_dom=3200, n_edge=200),
}
QUAD = "full"


def set_quad(q):
    global OUT, QUAD
    if q not in QUAD_PRESETS:
        raise SystemExit(f"preset kuadratur tidak dikenal: {q}. "
                         f"Pilihan: {', '.join(QUAD_PRESETS)}")
    QUAD = q
    ABL["n_edge"] = QUAD_PRESETS[q]["n_edge"]
    OUT = os.path.join(HERE, f"results_C_{q}")
    return OUT


def jobs_name(stage):
    return f"jobs_{_TAG}_{QUAD}_stage{stage}.json"


def base_n():
    return QUAD_PRESETS[QUAD]["n_dom"]


# ----------------------------------------------------------------------
def stage1(layers, neurons):
    """Scheme x point count. Answers how many points each scheme needs."""
    jobs = {}
    for s in SCHEMES:
        for n in N_POINTS:
            jobs[f"s1_{s}_N{n}"] = dict(
                stage="points", layers=layers, neurons=neurons,
                scheme=s, n_dom=n, optimizer="adam_lbfgs",
                adam_iters=3000, lbfgs_iters=6000, max_seconds=1800,
                quad=QUAD, **ABL)
    return jobs


def stage2(layers, neurons):
    """Scheme x optimizer, at the preset point count."""
    jobs = {}
    for s in SCHEMES:
        for o in OPTIMS:
            jobs[f"s2_{s}_{o}"] = dict(
                stage="pointopt", layers=layers, neurons=neurons,
                scheme=s, n_dom=base_n(), optimizer=o,
                adam_iters=3000, lbfgs_iters=6000, max_seconds=1800,
                quad=QUAD, **ABL)
    return jobs


def stage3(layers, neurons):
    return {"s3_produksi": dict(
        stage="final", layers=layers, neurons=neurons,
        scheme="gauss", n_dom=int(round(2.56 * base_n())),
        optimizer="adam_lbfgs",
        adam_iters=4000, lbfgs_iters=12000, max_seconds=6000,
        quad=QUAD, **ABL)}


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def run_one(jobs, jid, ref, force=False):
    job = jobs[jid]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    out_json = os.path.join(OUT, "runs", f"{jid}.json")
    if os.path.exists(out_json) and not force:
        print(f"[skip] {jid}", flush=True)
        return

    quad = D.make_point_set(job["scheme"], job["n_dom"], job["n_edge"],
                            seed=job["pt_seed"])

    # the resampling schemes redraw their points during training, with a fresh
    # seed each time, so the run never sees the same sample locations twice
    resample_fn = None
    if job["scheme"] in D.RESAMPLED:
        counter = {"k": 0}

        def resample_fn():
            counter["k"] += 1
            return D.make_point_set(job["scheme"], job["n_dom"], job["n_edge"],
                                    seed=job["pt_seed"] + 10000 * counter["k"])
    diag = D.point_set_diagnostics(job["scheme"], job["n_dom"], job["n_edge"],
                                   seed=job["pt_seed"])

    obj = D.Objective(quad)                      # pure energy, no penalties
    net = D.DEMNet(job["layers"], job["neurons"], seed=job["net_seed"],
                   hard_bc=True)
    n_par = sum(p.numel() for p in net.parameters())

    t0 = time.time()
    tr = D.train(net, obj,
                 optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"],
                 lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"], patience=job["patience"],
                 log_every=job["log_every"], max_seconds=job["max_seconds"],
                 resample_fn=resample_fn,
                 resample_every=job.get("resample_every", 1))
    err, _ = D.evaluate(net, ref)

    rec = dict(job_id=jid, ablation="C_points",
               **{k: job[k] for k in ("layers", "neurons", "scheme", "optimizer",
                                      "adam_iters", "lbfgs_iters", "stage")},
               loss=job["scheme"],               # alias for shared plotting code
               n_params=n_par, n_dom=job["n_dom"], n_edge=job["n_edge"],
               n_quad=quad["n_dom"], quad=job["quad"],
               err_area=diag["err_area"], err_I=diag["err_I"],
               resampled=job["scheme"] in D.RESAMPLED,
               final_loss=tr["final_loss"], loss_parts=tr["parts"],
               Pi_final=tr["parts"]["Pi"],
               iters=tr["iters"], wall_time=time.time() - t0, **err)
    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(os.path.join(OUT, "runs", f"{jid}_hist.npy"),
            np.array(tr["history"], dtype=object), allow_pickle=True)

    print(f"[done] {jid}  {job['scheme']:16s} N={job['n_dom']:5d} "
          f"{job['optimizer']:12s} Pi={tr['parts']['Pi']:.6e}  "
          f"galat_I={diag['err_I']:.2e}  "
          f"e_u={err['e_u_fem']:.4f} e_syy={err['e_syy_fem']:.4f} "
          f"SCF={err['scf_dem']:.3f}  {time.time() - t0:.0f}s", flush=True)


def run_all(json_file, force=False):
    jobs = json.load(open(json_file))
    first = next(iter(jobs.values()))
    set_quad(first.get("quad", QUAD))
    print(f"[quad] preset '{QUAD}': n_edge={first['n_edge']} -> {OUT}")
    ref = D.load_reference()
    for i, jid in enumerate(jobs, 1):
        print(f"\n--- [{i}/{len(jobs)}] {jid} ---", flush=True)
        run_one(jobs, jid, ref, force=force)


def summary():
    rows = [json.load(open(f)) for f in
            sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    if not rows:
        print("no results in", OUT)
        return
    cols = ["job_id", "stage", "scheme", "n_dom", "optimizer", "layers",
            "neurons", "n_params", "err_area", "err_I", "Pi_final",
            "e_u_fem", "e_v_fem", "e_syy_fem", "scf_dem", "iters", "wall_time"]
    path = os.path.join(OUT, f"ringkasan_ablation_C_{QUAD}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{path}  ({len(rows)} runs)")
    best = min(rows, key=lambda r: r["e_syy_fem"])
    print(f"best by e_syy_fem : {best['job_id']}  {best['scheme']}  "
          f"N={best['n_dom']}  e_syy={100 * best['e_syy_fem']:.3f} %")


def check(n_dom=None, n_seeds=8):
    """Integration diagnostics for every scheme, before any training."""
    D.load_reference()
    n = n_dom or base_n()
    print(f"\nUji integrasi, N = {n} titik domain, rata-rata {n_seeds} seed\n")
    print(f"{'skema':18s} {'galat luas':>12s} {'galat U_lin':>12s} "
          f"{'galat I_r2':>12s} {'sb I_r2':>10s}")
    for s in SCHEMES:
        seeds = range(n_seeds) if s != "gauss" else [0]
        e = np.array([[D.point_set_diagnostics(s, n, ABL["n_edge"], seed=k)[m]
                       for m in ("err_area", "err_U", "err_I")] for k in seeds])
        m, sd = e.mean(0), e.std(0)
        print(f"{s:18s} {m[0]:12.3e} {m[1]:12.3e} {m[2]:12.3e} {sd[2]:10.1e}")
    print("\nCatatan: galat luas dan galat U_lin tidak dapat membedakan skema, "
          "karena\nkeduanya mengintegralkan besaran berdensitas konstan. "
          "Kolom galat I_r2 yang\nmembedakan, dan sebaran kecil pada "
          "clustered_naive menandakan bias sistematis,\nbukan derau.\n")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    q = "full"
    if "--quad" in sys.argv:
        q = sys.argv[sys.argv.index("--quad") + 1]

    if cmd == "check":
        set_quad(q)
        check()

    elif cmd == "gen":
        set_quad(q)
        what = sys.argv[2]
        L, W = int(sys.argv[3]), int(sys.argv[4])
        if what == "1":
            jobs, out = stage1(L, W), jobs_name(1)
        elif what == "2":
            jobs, out = stage2(L, W), jobs_name(2)
        else:
            jobs, out = stage3(L, W), jobs_name(3)
        json.dump(jobs, open(os.path.join(HERE, out), "w"), indent=1)
        print(out, len(jobs), "jobs")
        print(" ".join(jobs))

    elif cmd == "run":
        run_all(sys.argv[2], force="--force" in sys.argv)

    elif cmd == "summary":
        set_quad(q)
        summary()

    else:
        print(__doc__)
        sys.exit(1)
