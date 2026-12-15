"""Run a single PINN configuration of the ablation study.

Usage:  python3 run_one.py jobs.json <job_id>

Writes results/runs/<job_id>.json  and, for jobs flagged save_field,
results/fields/<job_id>.npz containing the PINN prediction at every FEM node.
"""

import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(6)

import pinn_plate_hole as P


def load_reference(path="results/reference_plate_hole.npz"):
    # delegates to pinn_plate_hole so that the material constants stored in the
    # reference file are adopted before the model and the metrics use them
    return P.load_reference(path)


def data_points(ref, n_data, seed):
    """Sparse displacement observations taken from the FEM reference."""
    rng = np.random.default_rng(seed)
    nodes = ref["nodes"]
    x, y = nodes[:, 0], nodes[:, 1]
    r = np.hypot(x, y)
    # half the sensors clustered within 3R of the hole, half spread over the plate
    near = np.where(r < 3.0 * P.R_PHYS)[0]
    far = np.where(r >= 3.0 * P.R_PHYS)[0]
    idx = np.concatenate([rng.choice(near, n_data // 2, replace=False),
                          rng.choice(far, n_data - n_data // 2, replace=False)])
    xy = nodes[idx] / P.L_PHYS
    uv = np.column_stack([ref["ux_fem"][idx], ref["uy_fem"][idx]]) / P.U_REF
    return xy, uv, idx


def main():
    jobs = json.load(open(sys.argv[1]))
    jid = sys.argv[2]
    job = jobs[jid]

    os.makedirs("results/runs", exist_ok=True)
    os.makedirs("results/fields", exist_ok=True)
    out_json = f"results/runs/{jid}.json"
    if os.path.exists(out_json) and not job.get("force", False):
        print(f"[skip] {jid}")
        return

    ref = load_reference()
    scheme = job.get("scheme", "mixed")
    near_frac = job.get("near_frac", 0.35)
    pts = P.make_points(job["n_int"], job["n_bnd"], seed=job["pt_seed"],
                        scheme=scheme, near_frac=near_frac)

    data = None
    if job["loss"] == "pde_bc_data":
        xy_d, uv_d, idx_d = data_points(ref, job["n_data"], job["pt_seed"])
        data = (xy_d, uv_d)

    loss_fn = P.LossFn(pts, job["loss"], data=data)
    net = P.MLP(job["layers"], job["neurons"], seed=job["net_seed"])
    n_par = sum(p.numel() for p in net.parameters())

    on_step, rar_state = None, {"resamples": 0}
    if scheme == "rar":
        on_step, rar_state = P.make_rar_hook(
            loss_fn, job["n_int"], every=job.get("rar_every", 500),
            pool=job.get("rar_pool", 10000),
            replace_frac=job.get("rar_frac", 0.5), seed=job["pt_seed"])

    t0 = time.time()
    tr = P.train(net, loss_fn,
                 optimizer=job["optimizer"],
                 adam_iters=job["adam_iters"],
                 lbfgs_iters=job["lbfgs_iters"],
                 lr=job.get("lr", 1e-3),
                 patience=job.get("patience", 1500),
                 log_every=job.get("log_every", 100),
                 max_seconds=job.get("max_seconds", None),
                 on_step=on_step)
    err, pred = P.evaluate(net, ref)

    rec = dict(job_id=jid, **{k: job[k] for k in
                              ("layers", "neurons", "loss", "optimizer",
                               "adam_iters", "lbfgs_iters", "stage")},
               n_params=n_par, max_seconds=job.get("max_seconds"),
               n_int=job["n_int"], n_bnd=job["n_bnd"],
               net_seed=job.get("net_seed"), pt_seed=job.get("pt_seed"),
               E=P.E_PHYS, nu=P.NU, sigma0=P.SIG0,
               scheme=scheme, near_frac=near_frac,
               n_int_actual=len(pts["interior"]), rar_resamples=rar_state["resamples"],
               final_loss=tr["final_loss"], loss_parts=tr["parts"],
               iters=tr["iters"], wall_time=time.time() - t0, **err)
    
    rec["device"] = str(next(net.parameters()).device)
    rec["torch_threads"] = torch.get_num_threads()

    json.dump(rec, open(out_json, "w"), indent=1)
    np.save(f"results/runs/{jid}_hist.npy", np.array(tr["history"], dtype=object),
            allow_pickle=True)

    if job.get("save_field", False):
        np.savez_compressed(f"results/fields/{jid}.npz", pred=pred,
                            history=np.array([(h[0], h[1]) for h in tr["history"]]))
        torch.save(net.state_dict(), f"results/fields/{jid}_net.pt")

    print(f"[done] {jid}  L={job['layers']} W={job['neurons']} {job['loss']} "
          f"{job['optimizer']}  loss={tr['final_loss']:.3e}  "
          f"e_u={err['e_u_fem']:.4f} e_v={err['e_v_fem']:.4f} "
          f"e_syy={err['e_syy_fem']:.4f}  SCF={err['scf_pinn']:.3f}  "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
