"""Ablation study for the Variational PINN, mirrored from the PINN and DEM studies.

Axes (see RENCANA_Studi_VPINN_dan_Perbandingan_Empat_Metode.md, Bagian 4):

    V1  capacity            4 depths x 4 widths, weak, hat, V-2, adam_lbfgs     16
    V2  objective x optim   weak / weak_bc / weak_bc_data x 3 optimizers         9
    V2w penalty weight      w_bc 1e-4..1 x 2 optimizers, + data at w_bc 1e-3     12
    V3  Dirichlet           hard / soft / hard_data x lbfgs, adam_lbfgs          6
    V4  test space          family, h, p, Q, grading, normalisation             13
    V5  variational form    V-1 (+bc), V-1 without bc, V-2, DEM timing anchor    6
    V6  activation          tanh, gelu, sin, relu x V-1(+bc), V-2                8
    V7  seeds               5 extra seeds on a given configuration               5

Usage
-----
    python ablation_V.py check
    python ablation_V.py gen 1                      [--quad matched|full]
    python ablation_V.py gen 2 <layers> <neurons>   [--quad ...]
    python ablation_V.py gen 3|4|5|6 <layers> <neurons>
    python ablation_V.py gen 7 <layers> <neurons> [loss] [optimizer]
    python ablation_V.py run jobs_V_matched_stage1.json [--force] [--device cuda] [--threads 6]
    python ablation_V.py summary [--quad matched]

Every job is skipped if its result file exists (resume after interruption).
Results: results_V_<quad>/runs/<job_id>.json, one record per job, with the
unified column names used by the four-method comparison.
"""

import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch

import dem_model as D
import vpinn_model as V

HERE = os.path.dirname(os.path.abspath(__file__))
_TAG = "V"

DEPTHS = [4, 5, 6, 7]
WIDTHS = [16, 32, 64, 128]
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]

# Presets. "matched" = the DEM matched point budget: 2 x 27 x 27 = 1458 domain
# points = 9 rho x 18 theta elements x 3 x 3 Gauss points, 120 points per edge.
# rho_power = 2 grades the elements toward the hole. On the exact Kirsch field
# the Q = 3 element rule leaves a normalised ("grad") weak residual of 3.2e-4
# with uniform elements and 1.9e-6 with graded ones, same 1458 points
# (self_test [4b], 2026-09-17). Uniform elements remain an explicit V4 level.
# norm = "grad": R_k / int |grad v_k| dA is a stress average. The "area"
# normalisation scales like sigma / h, over-weights the small graded elements
# and stalled the first smoke run at e_syy = 76 %; it is kept as a V4 level.
QUAD_PRESETS = {
    "matched": dict(family="hat", n_er=9, n_et=9, p=1, Q=3, rho_power=2.0,
                    norm="grad", n_edge=120),
    "full":    dict(family="hat", n_er=10, n_et=10, p=1, Q=4, rho_power=2.0,
                    norm="grad", n_edge=200),
}
QUAD = "matched"
OUT = os.path.join(HERE, f"results_{_TAG}_{QUAD}")

COMMON = dict(n_data=200, net_seed=0, lr=3e-3, patience=100000, log_every=200,
              act="tanh", form="V2", save_field=True)

LOSS_FLAGS = {
    "weak":          dict(bc=None,      data=False),
    "weak_bc":       dict(bc="auto",    data=False),
    "weak_bc_data":  dict(bc="auto",    data=True),
}


def set_quad(q):
    global QUAD, OUT
    if q not in QUAD_PRESETS:
        raise SystemExit(f"preset tidak dikenal: {q}")
    QUAD = q
    OUT = os.path.join(HERE, f"results_{_TAG}_{q}")
    return OUT


def jobs_name(stage):
    return f"jobs_{_TAG}_{QUAD}_stage{stage}.json"


def base(**over):
    cfg = dict(COMMON)
    cfg.update(QUAD_PRESETS[QUAD])
    cfg.update(quad=QUAD, loss="weak", optimizer="adam_lbfgs", bc_mode="hard",
               adam_iters=3000, lbfgs_iters=6000, max_seconds=2700)
    cfg.update(over)
    return cfg


# ----------------------------------------------------------------------
# Job generators
# ----------------------------------------------------------------------
def stage1():
    return {f"s1_L{d}_W{w}": base(stage="V1_arch", axis="capacity", layers=d, neurons=w,
                                   adam_iters=2500, lbfgs_iters=8000)
            for d in DEPTHS for w in WIDTHS}


def stage2(L, W):
    return {f"s2_{l}_{o}": base(stage="V2_lossopt", axis="objective", layers=L, neurons=W,
                                 loss=l, optimizer=o)
            for l in LOSS_FLAGS for o in OPTIMS}


def stage2w(L, W):
    """Weight sensitivity of the redundant traction penalty.

    With w_bc = 10 (the value DEM and PINN use) the V-2 runs of stage 2 collapsed:
    the traction penalty is O(sigma^2) ~ 1e-3 at the true solution while the
    normalised weak residual there is ~2e-7, so the penalty outweighs equilibrium
    by five orders and the optimizer buys a traction-free surface at the cost of
    the solution (s2_weak_bc_*: e_syy = 71 %, hole traction 1.2e-04 against
    3.5e-02 for pure weak). DEM does not show this because its energy term is
    O(0.5). Commensurate weights are near w_bc = 5e-4; this axis brackets it.
    """
    J = {}
    for w in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        for o in ("lbfgs", "adam_lbfgs"):
            J[f"s2w_weak_bc_w{w:g}_{o}"] = base(stage="V2w_bcweight", axis="objective",
                                                layers=L, neurons=W, loss="weak_bc",
                                                optimizer=o, w_bc=w)
    for o in ("lbfgs", "adam_lbfgs"):
        J[f"s2w_weak_bc_data_w0.001_{o}"] = base(stage="V2w_bcweight", axis="objective",
                                                 layers=L, neurons=W, loss="weak_bc_data",
                                                 optimizer=o, w_bc=1e-3)
    return J


def stage3(L, W):
    jobs = {}
    for bcm, loss in (("hard", "weak"), ("soft", "weak"), ("hard", "weak_data")):
        for o in ("lbfgs", "adam_lbfgs"):
            tag = "hard_data" if loss == "weak_data" else bcm
            jobs[f"s3_{tag}_{o}"] = base(stage="V3_bc", axis="dirichlet", layers=L,
                                         neurons=W, loss=loss, bc_mode=bcm, optimizer=o)
    return jobs


def stage4(L, W):
    b = dict(stage="V4_test", axis="test_space", layers=L, neurons=W)
    p = QUAD_PRESETS[QUAD]
    J = {
        "s4_base_hat":       base(**b),
        # family: bubbles need the traction penalty; without it uh = 0 is exact
        "s4_fam_bub_bc":     base(**b, family="bub", loss="weak_bc"),
        "s4_fam_bub_nobc":   base(**b, family="bub"),
        "s4_fam_hatbub_p2":  base(**b, family="hat_bub", p=2),
        # h refinement of the test space at fixed Q (point count changes)
        "s4_h3":             base(**b, n_er=3, n_et=3),
        "s4_h6":             base(**b, n_er=6, n_et=6),
        "s4_h18":            base(**b, n_er=18, n_et=18),
        # p enrichment
        "s4_p1":             base(**b, family="hat_bub", p=1),
        "s4_p3":             base(**b, family="hat_bub", p=3),
        # quadrature order relative to the test degree
        "s4_Q2":             base(**b, Q=2),
        "s4_Q5":             base(**b, Q=5),
        # element grading and residual normalisation
        "s4_uniform_rho":    base(**b, rho_power=1.0),
        "s4_norm_none":      base(**b, norm="none"),
        "s4_norm_area":      base(**b, norm="area"),
    }
    return J


def stage5(L, W):
    b = dict(stage="V5_form", axis="form", layers=L, neurons=W)
    J = {}
    for o in ("lbfgs", "adam_lbfgs"):
        J[f"s5_V2_{o}"] = base(**b, form="V2", optimizer=o)
        J[f"s5_V1bc_{o}"] = base(**b, form="V1", loss="weak_bc", optimizer=o)
    J["s5_V1_nobc_adam_lbfgs"] = base(**b, form="V1")
    # V-1 residual R_k = int div(sigma) . v_k dA. Divided by int |grad v_k| dA it
    # scales like div(sigma) h, so the traction penalty swamps equilibrium: the
    # grad-normalised V-1 run satisfied the BCs to 2e-7 and still gave
    # e_syy = 71 % (s5_V1bc_lbfgs, 2026-09-17). Divided by int |v_k| dA it is a
    # div(sigma) average, the same units as the PINN residual. The grad jobs
    # above are kept as the normalisation control; these are the V-1 cells of
    # the attribution table.
    for o in ("lbfgs", "adam_lbfgs"):
        J[f"s5_V1bc_area_{o}"] = base(**b, form="V1", loss="weak_bc", optimizer=o, norm="area")
    J["s5_V1_area_nobc_adam_lbfgs"] = base(**b, form="V1", norm="area")
    # same-machine timing anchor for the attribution table: DEM energy with the
    # DEM matched rule, run through this runner
    J["s5_DEM_energy_adam_lbfgs"] = base(**b, method="DEM", form="energy")
    return J


def stage6(L, W):
    J = {}
    for act in ("tanh", "gelu", "sin", "relu"):
        J[f"s6_{act}_V2"] = base(stage="V6_act", axis="activation", layers=L, neurons=W,
                                 act=act, form="V2")
        J[f"s6_{act}_V1bc"] = base(stage="V6_act", axis="activation", layers=L, neurons=W,
                                   act=act, form="V1", loss="weak_bc", norm="area")
    return J


def stage7(L, W, loss="weak", opt="adam_lbfgs"):
    return {f"s7_{loss}_{opt}_seed{s}": base(stage="V7_seed", axis="seed", layers=L,
                                              neurons=W, loss=loss, optimizer=opt, net_seed=s)
            for s in range(1, 6)}


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def _resolve_bc(job):
    flag = LOSS_FLAGS.get(job["loss"], dict(bc=None, data=job["loss"].endswith("data")))
    bc = flag["bc"]
    if bc == "auto":
        # hat test functions already carry the load and the natural BCs: the
        # redundant penalty is the DEM energy_bc set. Bubbles and V-1 see no
        # boundary at all: they need the full PINN traction set.
        bc = "natural" if (job["family"] != "bub" and job["form"] == "V2") else "full"
    return bc, flag["data"]


def run_one(jobs, jid, ref, force=False, device="cpu", dtype="float64"):
    job = jobs[jid]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "fields"), exist_ok=True)
    out_json = os.path.join(OUT, "runs", f"{jid}.json")
    if os.path.exists(out_json) and not force:
        print(f"[skip] {jid}", flush=True)
        return

    bc, use_data = _resolve_bc(job)
    data = None
    if use_data:
        xy_d, uv_d, _ = D.data_points(ref, job["n_data"], job["net_seed"] + 1234)
        data = (xy_d, uv_d)
    hard = job["bc_mode"] == "hard"
    method = job.get("method", "VPINN")

    if method == "DEM":
        quad = D.make_quadrature(27, 27, job["n_edge"])
        obj = D.Objective(quad, data=data)
        n_eval, n_test = quad["n_dom"], 0
    else:
        ts = V.build_test_space(job["family"], job["n_er"], job["n_et"], job["p"],
                                job["Q"], job["rho_power"], job["norm"])
        obj = V.VObjective(ts, job["form"], bc=bc, soft_dirichlet=not hard,
                           data=data, n_edge=job["n_edge"], w_bc=job.get("w_bc"))
        n_eval, n_test = ts["n_q"], ts["K"]

    # count objective evaluations (L-BFGS line search calls it several times)
    calls = {"n": 0}
    raw_call = obj.__call__

    class Counted:
        def __call__(self, net, detail=False):
            calls["n"] += 1
            return raw_call(net, detail)

        def set_points(self, q):
            obj.set_points(q)

    net = D.DEMNet(job["layers"], job["neurons"], seed=job["net_seed"],
                   hard_bc=hard, act=job["act"])
    n_par = sum(p.numel() for p in net.parameters())

    t0 = time.time()
    tr = D.train(net, Counted(), optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"], lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"], patience=job["patience"], log_every=job["log_every"],
                 max_seconds=job["max_seconds"])
    wall = time.time() - t0
    err, pred = D.evaluate(net, ref)
    diag = V.diagnostics(net, job, form="V2" if method == "DEM" else job["form"])

    rec = dict(
        method=method, axis=job["axis"], stage=job["stage"], job_id=jid,
        layers=job["layers"], neurons=job["neurons"], n_params=n_par,
        act=job["act"], optimizer=job["optimizer"], objective=job["loss"],
        form=job["form"], bc_mode=job["bc_mode"], bc_penalty=bc,
        w_bc=getattr(obj, "w_bc", None),
        disc_type="test_space" if method != "DEM" else "gauss_quad",
        family=job["family"], n_er=job["n_er"], n_et=job["n_et"], p=job["p"],
        Q=job["Q"], rho_power=job["rho_power"], norm=job["norm"],
        n_eval_pts=n_eval, n_test=n_test, n_data=job["n_data"] if use_data else 0,
        data_noise=0.0, seed=job["net_seed"], quad=job["quad"],
        adam_iters=job["adam_iters"], lbfgs_iters=job["lbfgs_iters"],
        max_seconds=job["max_seconds"],
        final_loss=tr["final_loss"], loss_parts=tr["parts"],
        iters=tr["iters"], n_fevals=calls["n"], wall_time=wall,
        t_per_feval=wall / max(1, calls["n"]),
        device=device, dtype=dtype, torch_threads=torch.get_num_threads(),
        e_ux=err["e_u_fem"], e_uy=err["e_v_fem"], e_syy=err["e_syy_fem"],
        scf=err["scf_dem"],
        **err, **diag)
    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(os.path.join(OUT, "runs", f"{jid}_hist.npy"),
            np.array(tr["history"], dtype=object), allow_pickle=True)
    if job["save_field"]:
        np.savez_compressed(os.path.join(OUT, "fields", f"{jid}.npz"), pred=pred)
        torch.save(net.state_dict(), os.path.join(OUT, "fields", f"{jid}_net.pt"))

    print(f"[done] {jid}  {method} {job['form']} {job['family']} L={job['layers']} "
          f"W={job['neurons']} {job['loss']} {job['optimizer']}  loss={tr['final_loss']:.3e}  "
          f"e_u={100*err['e_u_fem']:.4f}% e_syy={100*err['e_syy_fem']:.4f}%  "
          f"SCF={err['scf_dem']:.4f}  Pi={diag['Pi_cross']:.7f}  "
          f"gap_test={diag['gap_test']:.2e} gap_quad={diag['gap_quad']:.2e}  "
          f"{wall:.0f}s  {calls['n']} feval", flush=True)


def run_all(json_file, force=False, device="cpu", dtype="float64"):
    jobs = json.load(open(json_file))
    first = next(iter(jobs.values()))
    set_quad(first.get("quad", QUAD))
    D.configure_backend(device, dtype)
    ref = D.load_reference()
    print(f"[preset] {QUAD} -> {OUT}  device={device} dtype={dtype} "
          f"threads={torch.get_num_threads()}", flush=True)
    for i, jid in enumerate(jobs, 1):
        print(f"\n--- [{i}/{len(jobs)}] {jid} ---", flush=True)
        run_one(jobs, jid, ref, force=force, device=device, dtype=dtype)


COLS = ["method", "axis", "stage", "job_id", "layers", "neurons", "n_params", "act",
        "optimizer", "objective", "form", "bc_mode", "bc_penalty", "w_bc", "disc_type", "family",
        "n_er", "n_et", "p", "Q", "rho_power", "norm", "n_eval_pts", "n_test", "n_data",
        "data_noise", "seed", "final_loss", "L_V_train", "gap_quad", "gap_test",
        "Pi_cross", "res_strong_cross", "res_weak_cross", "trac_hole_rms", "dir_max",
        "e_ux", "e_uy", "e_syy", "e_syy_ana", "scf", "iters", "n_fevals", "wall_time",
        "t_per_feval", "device", "dtype", "torch_threads"]


def summary():
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    if not rows:
        print("belum ada hasil di", OUT)
        return
    path = os.path.join(OUT, f"ringkasan_ablation_V_{QUAD}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{path}  ({len(rows)} run)")
    for st in sorted({r["stage"] for r in rows}):
        rr = [r for r in rows if r["stage"] == st and np.isfinite(r["e_syy"])]
        if rr:
            b = min(rr, key=lambda r: r["e_syy"])
            print(f"  {st:12s} terbaik: {b['job_id']:28s} e_syy={100*b['e_syy']:.4f} %  "
                  f"SCF={b['scf']:.4f}")


def check():
    D.load_reference()
    V.self_test()


if __name__ == "__main__":
    a = sys.argv
    if len(a) < 2:
        print(__doc__)
        sys.exit(1)
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if "--threads" in a:
        torch.set_num_threads(int(opt("--threads", "1")))
    cmd = a[1]
    if cmd == "check":
        check()
    elif cmd == "gen":
        set_quad(opt("--quad", "matched"))
        D.load_reference()
        st = a[2]
        pos = [x for x in a[3:] if not x.startswith("--") and x not in QUAD_PRESETS]
        if st == "1":
            jobs = stage1()
        else:
            L, W = int(pos[0]), int(pos[1])
            gens = {"2": stage2, "2w": stage2w, "3": stage3, "4": stage4,
                    "5": stage5, "6": stage6}
            jobs = gens[st](L, W) if st in gens else stage7(L, W, *pos[2:4])
        out = jobs_name(st)
        json.dump(jobs, open(os.path.join(HERE, out), "w"), indent=1)
        print(out, len(jobs), "job")
        print(" ".join(jobs))
    elif cmd == "run":
        run_all(a[2], force="--force" in a, device=opt("--device", "cpu"),
                dtype=opt("--dtype", "float64"))
    elif cmd == "run1":
        # one job per process, so a jobs file can be driven in parallel by
        # drive_v.sh exactly the way drive.sh drives the PINN study
        dev, dt = opt("--device", "cpu"), opt("--dtype", "float64")
        jobs = json.load(open(a[2]))
        set_quad(next(iter(jobs.values())).get("quad", QUAD))
        D.configure_backend(dev, dt)
        run_one(jobs, a[3], D.load_reference(), force="--force" in a,
                device=dev, dtype=dt)
    elif cmd == "summary":
        set_quad(opt("--quad", "matched"))
        summary()
    else:
        print(__doc__)
        sys.exit(1)
