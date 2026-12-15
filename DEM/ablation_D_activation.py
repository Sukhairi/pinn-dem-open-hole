"""Ablation D: activation function, on the variational (energy) formulation.

Why this axis belongs to DEM and not to the strong-form PINN
------------------------------------------------------------
The strong form needs div(sigma), so SECOND derivatives of the network with
respect to the coordinates. The energy form needs only the strains, so FIRST
derivatives. The admissible set of activations therefore differs, and ReLU is
the test case:

    strong form : sigma'' == 0 almost everywhere, so the PDE residual is
                  identically satisfied by a network that solves nothing
    energy form : piecewise-constant strain, which is exactly the P1 finite
                  element space with a partition the network learns

So a ReLU network is not a degenerate approximation on DEM; it is a familiar
one. This ablation measures what that costs in accuracy and, more importantly,
in the stress concentration factor, which is a pointwise quantity and therefore
the place where a piecewise-constant strain field should hurt most.

Stages
------
D1  9 activations x 3 optimizers, architecture fixed at the production choice.
D2  3 activations x {4x32, 7x128}, to separate the activation effect from
    capacity, plus the resampling control for the two ReLU variants.
D3  the winner at the production budget.

The D2 resampling control matters. A ReLU network has kinks, and with a FIXED
Gauss grid the optimiser can place a kink between two quadrature points, so the
computed energy is lower than the true energy of the field it represents. That
is the quadrature-overfitting mode already seen elsewhere in this study. The
control reruns the ReLU variants on a point set that is redrawn every iteration,
where a kink cannot hide, and reports the gap.

Usage
-----
    python ablation_D_activation.py gen 1 5 64 --quad matched
    python ablation_D_activation.py run jobs_D_matched_stage1.json
    python ablation_D_activation.py pick --quad matched
    python ablation_D_activation.py summary --quad matched
"""

import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(6)

import dem_model as D

HERE = os.path.dirname(os.path.abspath(__file__))
_TAG = "D"

ACTS = list(D.ACTIVATIONS)
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]
ARCHS_D2 = [(4, 32), (7, 128)]

ABL = dict(n_edge=120, net_seed=0, pt_seed=0,
           lr=3e-3, patience=100000, log_every=500)

QUAD_PRESETS = {
    "matched": dict(n_rho=27, n_theta=27, n_edge=120),
    "full":    dict(n_rho=40, n_theta=40, n_edge=200),
}
QUAD = "matched"
OUT = os.path.join(HERE, f"results_D_{QUAD}")


def set_quad(q):
    global OUT, QUAD
    if q not in QUAD_PRESETS:
        raise SystemExit(f"preset kuadratur tidak dikenal: {q}. "
                         f"Pilihan: {', '.join(QUAD_PRESETS)}")
    QUAD = q
    ABL["n_edge"] = QUAD_PRESETS[q]["n_edge"]
    OUT = os.path.join(HERE, f"results_D_{q}")
    return OUT


def jobs_name(stage):
    return f"jobs_{_TAG}_{QUAD}_stage{stage}.json"


def _quad_cfg():
    p = QUAD_PRESETS[QUAD]
    return dict(n_rho=p["n_rho"], n_theta=p["n_theta"])


# ----------------------------------------------------------------------
def stage1(layers, neurons):
    """Activation x optimizer, architecture and point budget fixed."""
    jobs = {}
    for a in ACTS:
        for o in OPTIMS:
            jobs[f"s1_{a}_{o}"] = dict(
                stage="act", layers=layers, neurons=neurons,
                act=a, optimizer=o, scheme="gauss",
                adam_iters=3000, lbfgs_iters=6000, max_seconds=2400,
                quad=QUAD, **_quad_cfg(), **ABL)
    return jobs


def stage2(acts, layers, neurons):
    """Capacity interaction, plus the resampling control for the ReLU family."""
    jobs = {}
    for a in acts:
        for (L, W) in ARCHS_D2:
            jobs[f"s2_{a}_L{L}_W{W}"] = dict(
                stage="actcap", layers=L, neurons=W,
                act=a, optimizer="adam_lbfgs", scheme="gauss",
                adam_iters=3000, lbfgs_iters=6000, max_seconds=2400,
                quad=QUAD, **_quad_cfg(), **ABL)
    for a in ("relu", "relu2", "siren"):
        n_dom = 2 * _quad_cfg()["n_rho"] * _quad_cfg()["n_theta"]
        jobs[f"s2ctl_{a}_resampled"] = dict(
            stage="actctl", layers=layers, neurons=neurons,
            act=a, optimizer="adam_lbfgs", scheme="uniform_resampled",
            n_dom=n_dom,
            adam_iters=3000, lbfgs_iters=6000, max_seconds=2400,
            quad=QUAD, **_quad_cfg(), **ABL)
        jobs[f"s2ctl_{a}_fixed"] = dict(
            stage="actctl", layers=layers, neurons=neurons,
            act=a, optimizer="adam_lbfgs", scheme="uniform_random",
            n_dom=n_dom,
            adam_iters=3000, lbfgs_iters=6000, max_seconds=2400,
            quad=QUAD, **_quad_cfg(), **ABL)
    return jobs


def stage3(act, layers, neurons):
    p = QUAD_PRESETS[QUAD]
    return {"s3_produksi": dict(
        stage="final", layers=layers, neurons=neurons,
        act=act, optimizer="adam_lbfgs", scheme="gauss",
        n_rho=int(round(1.6 * p["n_rho"])), n_theta=int(round(1.6 * p["n_theta"])),
        adam_iters=4000, lbfgs_iters=12000, max_seconds=6000,
        quad=QUAD, **{k: v for k, v in ABL.items() if k != "n_edge"},
        n_edge=2 * p["n_edge"])}


# ----------------------------------------------------------------------
def _build_points(job):
    """Fixed Gauss quadrature, or a Monte-Carlo point set for the controls."""
    scheme = job.get("scheme", "gauss")
    if scheme == "gauss":
        q = D.make_quadrature(job["n_rho"], job["n_theta"], job["n_edge"])
        return q, None
    q = D.make_point_set(scheme, job["n_dom"], job["n_edge"],
                         seed=job["pt_seed"])
    resample_fn = None
    if scheme in D.RESAMPLED:
        counter = {"k": 0}

        def resample_fn():
            counter["k"] += 1
            return D.make_point_set(scheme, job["n_dom"], job["n_edge"],
                                    seed=job["pt_seed"] + 10000 * counter["k"])
    return q, resample_fn


def run_one(jobs, jid, ref, force=False):
    job = jobs[jid]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    out_json = os.path.join(OUT, "runs", f"{jid}.json")
    if os.path.exists(out_json) and not force:
        print(f"[skip] {jid}", flush=True)
        return

    quad, resample_fn = _build_points(job)
    obj = D.Objective(quad)                      # pure energy, no penalties
    net = D.DEMNet(job["layers"], job["neurons"], seed=job["net_seed"],
                   hard_bc=True, act=job["act"])
    n_par = sum(p.numel() for p in net.parameters())

    t0 = time.time()
    tr = D.train(net, obj,
                 optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"],
                 lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"], patience=job["patience"],
                 log_every=job["log_every"], max_seconds=job["max_seconds"],
                 resample_fn=resample_fn)
    err, _ = D.evaluate(net, ref)

    # Quadrature-overfitting probe. With hard essential BCs the true Pi is
    # bounded below by the constrained minimum, so a trained Pi that sits below
    # it can only mean the rule did not see the field: a ReLU kink hiding
    # between nodes, or a high-frequency SIREN field aliasing against a fixed
    # grid. Re-integrating the SAME trained network on a 3x finer rule costs one
    # forward pass and measures that gap directly, without retraining.
    fine = D.make_quadrature(3 * job["n_rho"], 3 * job["n_theta"],
                             3 * job["n_edge"])
    Pi_fine, _, _ = D.Objective(fine).energy(net)
    Pi_fine = float(Pi_fine.detach())
    Pi_train = tr["parts"]["Pi"]

    rec = dict(job_id=jid, ablation="D_activation",
               **{k: job[k] for k in ("layers", "neurons", "act", "optimizer",
                                      "scheme", "adam_iters", "lbfgs_iters",
                                      "stage")},
               loss=job["act"],                  # alias for shared plotting code
               kelas=D.ACTIVATIONS[job["act"]]["cls"],
               n_params=n_par, n_quad=int(quad["n_dom"]),
               n_edge=job["n_edge"], quad=job["quad"],
               final_loss=tr["final_loss"], loss_parts=tr["parts"],
               device=tr.get("device", "unknown"),
               torch_threads=tr.get("torch_threads", None),

               Pi_final=Pi_train, Pi_halus=Pi_fine,
               Pi_selisih=Pi_fine - Pi_train,
               n_quad_halus=int(fine["n_dom"]),
               iters=tr["iters"], wall_time=time.time() - t0, **err)
    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(os.path.join(OUT, "runs", f"{jid}_hist.npy"),
            np.array(tr["history"], dtype=object), allow_pickle=True)

    print(f"[done] {jid:34s} {job['act']:14s} {job['optimizer']:12s} "
          f"Pi={Pi_train:+.8e} (halus {Pi_fine:+.8e}, "
          f"selisih {Pi_fine - Pi_train:+.2e})  "
          f"e_u={100*err['e_u_fem']:7.4f}%  e_syy={100*err['e_syy_fem']:7.4f}%  "
          f"SCF={err['scf_dem']:.4f}  {time.time() - t0:.0f}s", flush=True)


def run_all(json_file, force=False):
    jobs = json.load(open(json_file))
    first = next(iter(jobs.values()))
    set_quad(first.get("quad", QUAD))
    print(f"[quad] preset '{QUAD}' -> {OUT}", flush=True)
    ref = D.load_reference()
    for i, jid in enumerate(jobs, 1):
        print(f"\n--- [{i}/{len(jobs)}] {jid} ---", flush=True)
        run_one(jobs, jid, ref, force=force)


def _rows():
    return [json.load(open(f)) for f in
            sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]


def _finite(rows, key="e_syy_fem"):
    """Drop runs that diverged. A NaN compares false against everything, so
    min() over a list containing one would silently return whatever came first;
    a run that blew up must be excluded explicitly, not ranked."""
    return [r for r in rows if r.get(key) is not None
            and np.isfinite(r[key]) and r[key] < 1.0]


def summary():
    rows = _rows()
    if not rows:
        print("belum ada hasil di", OUT)
        return
    cols = ["job_id", "stage", "act", "kelas", "optimizer", "scheme", "layers",
            "neurons", "n_params", "n_quad", "Pi_final", "Pi_halus",
            "Pi_selisih", "e_u_fem", "e_v_fem",
            "e_syy_fem", "e_syy_ana", "scf_dem", "iters", "wall_time"]
    path = os.path.join(OUT, f"ringkasan_ablation_D_{QUAD}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{path}  ({len(rows)} run)")

    s1 = [r for r in rows if r["stage"] == "act"]
    if s1:
        print(f"\n{'aktivasi':15s} {'kelas':6s} " +
              "".join(f"{o:>14s}" for o in OPTIMS) + f"{'SCF terbaik':>13s}")
        for a in ACTS:
            sub = {r["optimizer"]: r for r in s1 if r["act"] == a}
            cells = "".join(f"{100*sub[o]['e_syy_fem']:13.4f}%" if o in sub
                            else f"{'-':>14s}" for o in OPTIMS)
            best = min(sub.values(), key=lambda r: abs(r["scf_dem"] - 3.2401),
                       default=None)
            scf = f"{best['scf_dem']:13.4f}" if best else f"{'-':>13s}"
            cls = D.ACTIVATIONS[a]["cls"]
            print(f"{a:15s} {cls:6s} {cells}{scf}")
        good = _finite(s1)
        print(f"\nkonvergen (e_syy < 100%) : {len(good)} dari {len(s1)}")
        b = min(good, key=lambda r: r["e_syy_fem"])
        print(f"terbaik e_syy : {b['job_id']}  {100*b['e_syy_fem']:.4f} %")
        b = min(good, key=lambda r: abs(r["scf_dem"] - 3.2401))
        print(f"terbaik SCF   : {b['job_id']}  {b['scf_dem']:.4f}  "
              f"(FEM 3.2401)")


def pick(tol=0.15):
    """Parsimony on wall time, the same rule used for the architecture axis."""
    rows = [r for r in _rows() if r["stage"] == "act"]
    if not rows:
        raise SystemExit(f"belum ada hasil tahap 1 di {OUT}")
    rows = _finite(rows)
    if not rows:
        raise SystemExit("tidak ada run tahap 1 yang konvergen")
    best = min(rows, key=lambda r: r["e_syy_fem"])
    thr = best["e_syy_fem"] * (1.0 + tol)
    ok = sorted([r for r in rows if r["e_syy_fem"] <= thr],
                key=lambda r: r["wall_time"])
    w = ok[0]
    rec = dict(job_id=w["job_id"], act=w["act"], optimizer=w["optimizer"],
               kelas=w["kelas"], e_syy_fem=w["e_syy_fem"],
               e_u_fem=w["e_u_fem"], scf_dem=w["scf_dem"],
               wall_time=w["wall_time"], aturan="parsimony", toleransi=tol,
               error_terbaik_di_grid=best["e_syy_fem"],
               job_error_terbaik=best["job_id"],
               dipilih_pada=time.strftime("%Y-%m-%d %H:%M:%S"),
               dari=f"{len(rows)} konfigurasi")
    path = os.path.join(HERE, f"winner_D_{QUAD}.json")
    json.dump(rec, open(path, "w"), indent=1)
    print(f"terbaik di grid : {best['job_id']}  {100*best['e_syy_fem']:.4f} %")
    print(f"ambang {100*tol:.0f}%      : {100*thr:.4f} %")
    print(f"lolos ambang    : {len(ok)} dari {len(rows)}")
    print(f"-> parsimoni    : {w['job_id']}  {w['wall_time']:.0f} s")
    print(path)
    return rec


# ----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    q = "matched"
    if "--quad" in sys.argv:
        q = sys.argv[sys.argv.index("--quad") + 1]
    set_quad(q)

    if cmd == "gen":
        what = sys.argv[2]
        L, W = int(sys.argv[3]), int(sys.argv[4])
        if what == "1":
            jobs, out = stage1(L, W), jobs_name(1)
        elif what == "2":
            acts = (sys.argv[5].split(",") if len(sys.argv) > 5
                    else ["tanh", "relu", "siren"])
            jobs, out = stage2(acts, L, W), jobs_name(2)
        else:
            act = sys.argv[5] if len(sys.argv) > 5 else "tanh"
            jobs, out = stage3(act, L, W), jobs_name(3)
        json.dump(jobs, open(os.path.join(HERE, out), "w"), indent=1)
        print(out, len(jobs), "job")
        print(" ".join(jobs))

    elif cmd == "run":
        run_all(sys.argv[2], force="--force" in sys.argv)

    elif cmd == "pick":
        t = 0.15
        if "--tol" in sys.argv:
            t = float(sys.argv[sys.argv.index("--tol") + 1])
        pick(t)

    elif cmd == "summary":
        summary()

    else:
        print(__doc__)
        sys.exit(1)
