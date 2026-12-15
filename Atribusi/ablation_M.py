"""Attribution runs: mixed-form PINN, plus strong-form PINN timing anchors.

Stages
------
    1  core of the 2 x 3 attribution table                                   5 job
         mixed  pde_bc       lbfgs, adam_lbfgs
         mixed  pde          adam_lbfgs          (trivial-solution check)
         strong pde_bc       lbfgs, adam_lbfgs   (same-machine re-timing of
                                                  PINN tahap 2, same jobs)
    2  rest of the PINN tahap-2 mirror for the mixed model                   6 job
         mixed  pde          adam, lbfgs
         mixed  pde_bc       adam
         mixed  pde_bc_data  adam, lbfgs, adam_lbfgs

Architecture 5 x 64, 1500 collocation points (scheme "mixed", seed 1234),
120 points per boundary segment, 3000 Adam + 6000 L-BFGS: identical to
``gen_jobs.py`` tahap 2.

Usage
-----
    python ablation_M.py check
    python ablation_M.py gen 1|2
    python ablation_M.py run jobs_M_stage1.json [--threads 6] [--force]
    python ablation_M.py summary

Results: results_M/runs/<job_id>.json with the unified columns of
``VPINN/ablation_V.py`` plus the mixed-only stress-head metrics.
"""

import csv
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

import pinn_plate_hole as P
import pinn_mixed as M
import dem_model as D
import vpinn_model as V

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_M")
REF = os.path.join(HERE, "reference_plate_hole.npz")

BASE = dict(layers=5, neurons=64, n_int=1500, n_bnd=120, n_data=200, pt_seed=1234,
            net_seed=0, lr=3e-3, patience=100000, log_every=200,
            adam_iters=3000, lbfgs_iters=6000, max_seconds=10800, save_field=True)
# test space used only by the post-training diagnostics, identical to the
# VPINN "matched" preset so gap / weak-residual numbers are comparable
DIAG = dict(family="hat", n_er=9, n_et=9, p=1, Q=3, rho_power=2.0, norm="grad")


def job(form, loss, opt, stage):
    return dict(BASE, form=form, loss=loss, optimizer=opt, stage=stage)


def stage1():
    return {
        "m1_mixed_pde_bc_lbfgs":       job("mixed", "pde_bc", "lbfgs", "M1_core"),
        "m1_mixed_pde_bc_adam_lbfgs":  job("mixed", "pde_bc", "adam_lbfgs", "M1_core"),
        "m1_mixed_pde_adam_lbfgs":     job("mixed", "pde", "adam_lbfgs", "M1_core"),
        "m1_strong_pde_bc_lbfgs":      job("strong", "pde_bc", "lbfgs", "M1_core"),
        "m1_strong_pde_bc_adam_lbfgs": job("strong", "pde_bc", "adam_lbfgs", "M1_core"),
    }


def stage2():
    J = {}
    for loss, opts in (("pde", ("adam", "lbfgs")), ("pde_bc", ("adam",)),
                       ("pde_bc_data", ("adam", "lbfgs", "adam_lbfgs"))):
        for o in opts:
            J[f"m2_mixed_{loss}_{o}"] = job("mixed", loss, o, "M2_lossopt")
    return J


def _load_refs():
    ref = P.load_reference(REF, verbose=False)
    D.load_reference(REF)
    return ref


def run_one(jobs, jid, ref, force=False):
    job = jobs[jid]
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "fields"), exist_ok=True)
    out_json = os.path.join(OUT, "runs", f"{jid}.json")
    if os.path.exists(out_json) and not force:
        print(f"[skip] {jid}", flush=True)
        return

    pts = P.make_points(job["n_int"], job["n_bnd"], seed=job["pt_seed"], scheme="mixed")
    data = None
    if job["loss"] == "pde_bc_data":
        # identical sensor set to run_one.py (seed = pt_seed)
        rng = np.random.default_rng(job["pt_seed"])
        nodes = ref["nodes"]
        r = np.hypot(nodes[:, 0], nodes[:, 1])
        near, far = np.where(r < 3.0 * P.R_PHYS)[0], np.where(r >= 3.0 * P.R_PHYS)[0]
        n = job["n_data"]
        idx = np.concatenate([rng.choice(near, n // 2, replace=False),
                              rng.choice(far, n - n // 2, replace=False)])
        data = (nodes[idx] / P.L_PHYS,
                np.column_stack([ref["ux_fem"][idx], ref["uy_fem"][idx]]) / P.U_REF)

    if job["form"] == "mixed":
        net = M.MixedMLP(job["layers"], job["neurons"], seed=job["net_seed"])
        loss_fn = M.MixedLossFn(pts, job["loss"], data=data)
        method = "PINN_mixed"
    else:
        net = P.MLP(job["layers"], job["neurons"], seed=job["net_seed"])
        loss_fn = P.LossFn(pts, job["loss"], data=data)
        method = "PINN"
    n_par = sum(p.numel() for p in net.parameters())

    calls = {"n": 0}

    def counted(n, detail=False):
        calls["n"] += 1
        return loss_fn(n, detail)

    t0 = time.time()
    tr = P.train(net, counted, optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"], lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"], patience=job["patience"], log_every=job["log_every"],
                 max_seconds=job["max_seconds"])
    wall = time.time() - t0

    extra = {}
    if job["form"] == "mixed":
        err, pred = M.evaluate(net, ref)
        disp = M.DisplacementHead(net)
        # stress-head checks on the DEM 40 x 40 rule and the hole arc
        q40 = D.make_quadrature(40, 40, 200)
        _, (c1, c2, c3) = M.residuals(net, q40["xy_dom"])
        extra["con_rms_cross"] = float(torch.sqrt(torch.mean(c1 ** 2 + c2 ** 2 + c3 ** 2)).detach())
        o = net(q40["xy_hole"])
        nx, ny = q40["n_hole"][:, 0:1], q40["n_hole"][:, 1:2]
        tx = o[:, 2:3] * nx + o[:, 4:5] * ny
        ty = o[:, 4:5] * nx + o[:, 3:4] * ny
        extra["trac_hole_rms_head"] = float(torch.sqrt(torch.mean(tx ** 2 + ty ** 2)).detach())
    else:
        err, pred = P.evaluate(net, ref)
        disp = net
    diag = V.diagnostics(disp, DIAG, form="V2")

    rec = dict(
        method=method, axis="form", stage=job["stage"], job_id=jid,
        layers=job["layers"], neurons=job["neurons"], n_params=n_par, act="tanh",
        optimizer=job["optimizer"], objective=job["loss"],
        form="strong_mixed" if job["form"] == "mixed" else "strong",
        deriv_order=1 if job["form"] == "mixed" else 2,
        bc_mode="hard", bc_penalty="full" if job["loss"] != "pde" else None,
        disc_type="collocation", n_eval_pts=len(pts["interior"]), n_test=0,
        n_data=job["n_data"] if job["loss"] == "pde_bc_data" else 0,
        data_noise=0.0, seed=job["net_seed"], pt_seed=job["pt_seed"],
        adam_iters=job["adam_iters"], lbfgs_iters=job["lbfgs_iters"],
        final_loss=tr["final_loss"], loss_parts=tr["parts"], iters=tr["iters"],
        n_fevals=calls["n"], wall_time=wall, t_per_feval=wall / max(1, calls["n"]),
        device="cpu", dtype="float64", torch_threads=torch.get_num_threads(),
        e_ux=err["e_u_fem"], e_uy=err["e_v_fem"], e_syy=err["e_syy_fem"],
        scf=err["scf_pinn"], **err, **diag, **extra)
    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(os.path.join(OUT, "runs", f"{jid}_hist.npy"),
            np.array(tr["history"], dtype=object), allow_pickle=True)
    if job["save_field"]:
        np.savez_compressed(os.path.join(OUT, "fields", f"{jid}.npz"), pred=pred)
        torch.save(net.state_dict(), os.path.join(OUT, "fields", f"{jid}_net.pt"))

    msg = (f"[done] {jid}  {method} {job['loss']} {job['optimizer']}  "
           f"loss={tr['final_loss']:.3e}  e_u={100*err['e_u_fem']:.4f}% "
           f"e_syy={100*err['e_syy_fem']:.4f}%  SCF={err['scf_pinn']:.4f}  "
           f"Pi={diag['Pi_cross']:.7f}  {wall:.0f}s  {calls['n']} feval")
    if job["form"] == "mixed":
        msg += (f"  [grad u: e_syy={100*err['e_syy_gradu_fem']:.4f}% "
                f"SCF={err['scf_gradu']:.4f}]")
    print(msg, flush=True)


def run_all(path, force=False):
    jobs = json.load(open(path))
    ref = _load_refs()
    print(f"[M] {len(jobs)} job -> {OUT}  threads={torch.get_num_threads()}", flush=True)
    for i, jid in enumerate(jobs, 1):
        print(f"\n--- [{i}/{len(jobs)}] {jid} ---", flush=True)
        run_one(jobs, jid, ref, force)


COLS = ["method", "axis", "stage", "job_id", "layers", "neurons", "n_params", "act",
        "optimizer", "objective", "form", "deriv_order", "bc_mode", "bc_penalty",
        "disc_type", "n_eval_pts", "n_test", "n_data", "seed", "final_loss",
        "L_V_train", "gap_quad", "gap_test", "Pi_cross", "res_strong_cross",
        "res_weak_cross", "trac_hole_rms", "trac_hole_rms_head", "con_rms_cross",
        "dir_max", "e_ux", "e_uy", "e_syy", "e_syy_gradu_fem", "e_head_vs_gradu",
        "scf", "scf_gradu", "iters", "n_fevals", "wall_time", "t_per_feval",
        "device", "dtype", "torch_threads"]


def summary():
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    if not rows:
        print("belum ada hasil di", OUT)
        return
    path = os.path.join(OUT, "ringkasan_ablation_M.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{path}  ({len(rows)} run)")
    for r in rows:
        print(f"  {r['job_id']:30s} e_syy={100*r['e_syy']:9.4f} %  SCF={r['scf']:.4f}  "
              f"t/feval={1e3*r['t_per_feval']:.1f} ms")


def check():
    """Checks with known answers, no training."""
    ok = True
    sha = hashlib.sha256(open(os.path.join(HERE, "pinn_plate_hole.py"), "rb").read()).hexdigest()
    print(f"[0] pinn_plate_hole.py sha256 cocok: {sha == M.PINN_SHA256}")
    shd = hashlib.sha256(open(os.path.join(HERE, "dem_model.py"), "rb").read()).hexdigest()
    print(f"    dem_model.py sha256 cocok: {shd == V.DEM_MODEL_SHA256}")
    ok &= sha == M.PINN_SHA256 and shd == V.DEM_MODEL_SHA256
    ref = _load_refs()

    # 1. hidden layers of MixedMLP and P.MLP start identical
    a, b = M.MixedMLP(5, 64, seed=0), P.MLP(5, 64, seed=0)
    same = all(torch.equal(la.weight, lb.weight) for la, lb in zip(a.layers[:-1], b.layers[:-1]))
    print(f"[1] lapisan tersembunyi MixedMLP == P.MLP pada inisialisasi: {same}")
    ok &= same

    # 2. exact Kirsch field through the mixed residuals: head = C : eps(u_Kirsch)
    class KirschMixed(torch.nn.Module):
        hard_bc = False

        def forward(self, xy):
            xy_ = xy if xy.requires_grad else xy.clone().requires_grad_(True)
            k = V.KirschField()(xy_)
            du = torch.autograd.grad(k[:, 0:1], xy_, torch.ones_like(k[:, 0:1]), create_graph=True)[0]
            dv = torch.autograd.grad(k[:, 1:2], xy_, torch.ones_like(k[:, 1:2]), create_graph=True)[0]
            exx, eyy, gxy = du[:, 0:1], dv[:, 1:2], du[:, 1:2] + dv[:, 0:1]
            return torch.cat([k, P.C1 * (exx + P.NU * eyy), P.C1 * (eyy + P.NU * exx),
                              P.C2 * gxy], dim=1)

    pts = P.make_points(1500, 120, seed=1234, scheme="mixed")
    lf = M.MixedLossFn(pts, "pde_bc")
    _, parts = lf(KirschMixed(), detail=True)
    print("[2] medan Kirsch eksak pada loss campuran:")
    for k in ("pde", "con", "hole", "sym", "dir", "top", "right"):
        print(f"      {k:5s} = {parts[k]:.3e}")
    zero = max(parts["pde"], parts["con"], parts["hole"], parts["sym"], parts["dir"])
    print(f"    suku yang harus nol (pde, con, hole, sym, dir): maks {zero:.3e}")
    # the strong LossFn on the same Kirsch displacement, for the same five terms
    _, ps = P.LossFn(pts, "pde_bc")(V.KirschField(), detail=True)
    print(f"    pembanding P.LossFn (bentuk kuat): pde={ps['pde']:.3e} top={ps['top']:.3e} "
          f"right={ps['right']:.3e}")
    ok &= zero < 1e-20

    # 3. trivial solution
    class Zero(torch.nn.Module):
        hard_bc = True

        def forward(self, xy):
            return 0.0 * torch.cat([xy, xy, xy[:, 0:1]], dim=1)

    l0, _ = M.MixedLossFn(pts, "pde")(Zero())
    print(f"[3] u = 0, sigma = 0 pada mode 'pde': loss = {float(l0):.3e} (harus 0)")
    ok &= float(l0) == 0.0

    # 4. displacement diagnostics accept the head view
    d = V.diagnostics(M.DisplacementHead(a), DIAG)
    print(f"[4] diagnostik via DisplacementHead berjalan: Pi_cross={d['Pi_cross']:.4e}")
    print("verdict:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    a = sys.argv
    if len(a) < 2:
        print(__doc__)
        sys.exit(1)
    if "--threads" in a:
        torch.set_num_threads(int(a[a.index("--threads") + 1]))
    cmd = a[1]
    if cmd == "check":
        check()
    elif cmd == "gen":
        jobs = stage1() if a[2] == "1" else stage2()
        out = f"jobs_M_stage{a[2]}.json"
        json.dump(jobs, open(os.path.join(HERE, out), "w"), indent=1)
        print(out, len(jobs), "job:", " ".join(jobs))
    elif cmd == "run":
        run_all(a[2], force="--force" in a)
    elif cmd == "summary":
        summary()
    else:
        print(__doc__)
        sys.exit(1)
