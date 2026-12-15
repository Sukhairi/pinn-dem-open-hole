"""Stage-2 tuning of the strong-form PINN, mirroring the stage-2 tuning given to the energy form.

Answers pre-review comment B: the strong form had a point-distribution study in stage 1 (scheme, count,
near-hole fraction, RAR) but no tuning of the boundary weights or of the activation. This script adds both.

Axes screened at the stage-1 budget (5 x 64, 1500 mixed collocation points, 120 per boundary segment,
3000 Adam + 6000 L-BFGS, lr 3e-3), three network seeds per configuration, identical to the attribution runs
`Atribusi/results_M/runs/m1_strong_pde_bc_adam_lbfgs[_seed1|_seed2]`, which are the baseline (w = 10, tanh):

    w1     fixed boundary weight 1
    w100   fixed boundary weight 100
    lra    learning-rate annealing (Wang, Teng and Perdikaris 2021): during Adam, every 100 iterations
           lambda_hat = max|grad L_pde| / mean|grad L_bc|, lambda <- 0.9 lambda + 0.1 lambda_hat,
           start at 10; L-BFGS keeps the last lambda fixed so its curvature history stays consistent
    sin    sine activation (w = 10)
    gelu   GELU activation (w = 10)

Selection rule (fixed before the runs, same quantity used to tune the energy form): the configuration with the
lowest median all-node e_syy over the three seeds; it is carried forward only if that median is below the
baseline median (0.149 %). The selected configuration is then run at the production setting (3000 points,
250 per segment, 4000 Adam + 12000 L-BFGS), five seeds, one run at a time.

Usage (from PINN_PlateHole, environment with torch):
    python tune_pinn.py gen1                 # writes jobs_tune_stage1.json
    python tune_pinn.py run jobs_tune_stage1.json
    python tune_pinn.py select               # prints the table, writes jobs_tune_prod.json if a config wins
    python tune_pinn.py run jobs_tune_prod.json
    python tune_pinn.py summary
Results: results/runs_tune/<job_id>.json and results/fields_tune/<job_id>_net.pt
"""
import glob, json, math, os, statistics, sys, time
import numpy as np
import torch
import pinn_plate_hole as P

torch.set_num_threads(6)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "runs_tune"); FLD = os.path.join(HERE, "results", "fields_tune")
BASE = dict(layers=5, neurons=64, n_int=1500, n_bnd=120, pt_seed=1234, lr=3e-3, patience=100000,
            log_every=200, adam_iters=3000, lbfgs_iters=6000, max_seconds=10800, loss="pde_bc",
            optimizer="adam_lbfgs", scheme="mixed")
PROD = dict(n_int=3000, n_bnd=250, adam_iters=4000, lbfgs_iters=12000, max_seconds=21600)
CFG = {"w1": dict(act="tanh", weight="fixed", w=1.0), "w100": dict(act="tanh", weight="fixed", w=100.0),
       "lra": dict(act="tanh", weight="lra", w=10.0), "sin": dict(act="sin", weight="fixed", w=10.0),
       "gelu": dict(act="gelu", weight="fixed", w=10.0)}
BASELINE = [os.path.join(HERE, "Atribusi", "results_M", "runs", f"m1_strong_pde_bc_adam_lbfgs{s}.json") for s in ("", "_seed1", "_seed2")]
KREF = 3.2453


class ActMLP(P.MLP):
    """P.MLP with a selectable activation; identical Xavier initialisation and hard ansatz."""
    def __init__(self, n_layers, n_neurons, seed=0, act="tanh"):
        super().__init__(n_layers, n_neurons, seed=seed, hard_bc=True)
        self.act = {"tanh": torch.tanh, "sin": torch.sin, "gelu": torch.nn.functional.gelu}[act]

    def forward(self, xy):
        h = 2.0 * xy - 1.0
        for lin in self.layers[:-1]:
            h = self.act(lin(h))
        return self.layers[-1](h) * xy


def set_w(w):
    P.W_DIR = float(w); P.W_NEU = float(w)


def lra_hook(loss_fn, net, state, every=100, alpha=0.9):
    params = [p for p in net.parameters()]
    def hook(_net, it):
        if it == 0 or it % every:
            return
        w_old = (P.W_PDE, P.W_DIR, P.W_NEU)
        P.W_PDE, P.W_DIR, P.W_NEU = 1.0, 0.0, 0.0
        lp, _ = loss_fn(net)
        gp = torch.autograd.grad(lp, params, allow_unused=True)
        P.W_PDE, P.W_DIR, P.W_NEU = 0.0, 1.0, 1.0
        lb, _ = loss_fn(net)
        gb = torch.autograd.grad(lb, params, allow_unused=True)
        P.W_PDE = w_old[0]
        gmax = max(float(g.abs().max()) for g in gp if g is not None)
        gmean = float(torch.cat([g.abs().flatten() for g in gb if g is not None]).mean())
        lam = alpha * state["lam"] + (1 - alpha) * gmax / max(gmean, 1e-300)
        state["lam"] = lam; state["updates"] += 1; set_w(lam)
    return hook


def run_one(jid, job, ref, force=False):
    os.makedirs(OUT, exist_ok=True); os.makedirs(FLD, exist_ok=True)
    out = os.path.join(OUT, f"{jid}.json")
    if os.path.exists(out) and not force:
        print(f"[skip] {jid}", flush=True); return
    pts = P.make_points(job["n_int"], job["n_bnd"], seed=job["pt_seed"], scheme=job["scheme"])
    P.W_PDE = 1.0; set_w(job["w"])
    loss_fn = P.LossFn(pts, job["loss"])
    net = ActMLP(job["layers"], job["neurons"], seed=job["net_seed"], act=job["act"])
    state = {"lam": job["w"], "updates": 0}
    hook = lra_hook(loss_fn, net, state) if job["weight"] == "lra" else None
    t0 = time.time()
    tr = P.train(net, loss_fn, optimizer=job["optimizer"], adam_iters=job["adam_iters"], lbfgs_iters=job["lbfgs_iters"],
                 lr=job["lr"], patience=job["patience"], log_every=job["log_every"], max_seconds=job["max_seconds"], on_step=hook)
    wall = time.time() - t0
    err, pred = P.evaluate(net, ref)
    rec = dict(job_id=jid, **job, final_w=P.W_NEU, lra_updates=state["updates"], final_loss=tr["final_loss"],
               loss_parts=tr["parts"], iters=tr["iters"], wall_time=wall, torch_threads=torch.get_num_threads(), **err)
    rec["e_syy"] = err["e_syy_fem"]; rec["e_u"] = err["e_u_fem"]; rec["e_v"] = err["e_v_fem"]
    rec["dK_pct"] = abs(rec["scf_pinn"] - KREF) / KREF * 100
    json.dump(rec, open(out, "w"), indent=1)
    torch.save(net.state_dict(), os.path.join(FLD, f"{jid}_net.pt"))
    print(f"[done] {jid}  e_syy={100*rec['e_syy']:.4f}%  e_ux={100*rec['e_u']:.4f}%  SCF={rec['scf_pinn']:.4f}  "
          f"w_end={rec['final_w']:.3g}  {wall:.0f}s", flush=True)
    set_w(10.0); P.W_PDE = 1.0


def gen1():
    J = {f"t1_{c}_seed{s}": dict(BASE, **CFG[c], cfg=c, net_seed=s, stage="tune_screen") for c in CFG for s in (0, 1, 2)}
    json.dump(J, open("jobs_tune_stage1.json", "w"), indent=1); print(len(J), "jobs -> jobs_tune_stage1.json")


def _e(f):
    d = json.load(open(f)); return 100 * d["e_syy"], d.get("scf_pinn")


def select():
    base = [_e(f)[0] for f in BASELINE]; mb = statistics.median(base)
    print(f"{'config':8s} {'median e_syy':>13s} {'seeds':>30s}"); print(f"{'baseline':8s} {mb:13.4f} {str([round(x,4) for x in base]):>30s}")
    best = None
    for c in CFG:
        fs = sorted(glob.glob(os.path.join(OUT, f"t1_{c}_seed*.json")))
        if len(fs) < 3: print(f"{c:8s}  incomplete ({len(fs)}/3)"); continue
        es = [_e(f)[0] for f in fs]; m = statistics.median(es)
        print(f"{c:8s} {m:13.4f} {str([round(x,4) for x in es]):>30s}")
        if best is None or m < best[1]: best = (c, m)
    if best is None: return
    if best[1] >= mb:
        print(f"no configuration beats the baseline ({best[0]}: {best[1]:.4f} >= {mb:.4f}); no production runs needed"); return
    J = {f"t2_{best[0]}_seed{s}": dict(BASE, **PROD, **CFG[best[0]], cfg=best[0], net_seed=s, stage="tune_prod") for s in range(5)}
    json.dump(J, open("jobs_tune_prod.json", "w"), indent=1)
    print(f"selected {best[0]} (median {best[1]:.4f} < {mb:.4f}); 5 production jobs -> jobs_tune_prod.json")


def summary():
    for f in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        d = json.load(open(f))
        print(f"{d['job_id']:22s} e_syy={100*d['e_syy']:.4f}% e_u={100*d['e_u']:.4f}% dK={d['dK_pct']:.3f}% w_end={d['final_w']:.3g} {d['wall_time']:.0f}s")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "gen1": gen1()
    elif a[1] == "select": select()
    elif a[1] == "summary": summary()
    elif a[1] == "run":
        jobs = json.load(open(a[2])); ref = P.load_reference()
        ids = a[3:] if len(a) > 3 and not a[3].startswith("--") else list(jobs)
        for i, jid in enumerate(ids, 1):
            print(f"\n--- [{i}/{len(ids)}] {jid} ---", flush=True); run_one(jid, jobs[jid], ref, force="--force" in a)
