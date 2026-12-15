import json
import sys

DEPTHS = [3, 4, 5, 6]
WIDTHS = [8, 16, 32, 64, 128]
# Penyesuaian variasi loss untuk DEM
LOSSES = ["pure_energy", "energy_soft_bc", "energy_data"]
OPTIMS = ["adam", "lbfgs", "adam_lbfgs"]

ABL = dict(nx=80, ny=80, n_top=200, pt_seed=1234, net_seed=0,
           lr=3e-3, log_every=200)

def stage1():
    jobs = {}
    for d in DEPTHS:
        for w in WIDTHS:
            jid = f"s1_L{d}_W{w}"
            jobs[jid] = dict(stage="arch", layers=d, neurons=w,
                             loss="pure_energy", optimizer="adam_lbfgs",
                             adam_iters=2500, lbfgs_iters=8000,
                             max_seconds=2700, **ABL)
    return jobs

def stage2(layers, neurons):
    jobs = {}
    for l in LOSSES:
        for o in OPTIMS:
            jid = f"s2_{l}_{o}"
            jobs[jid] = dict(stage="lossopt", layers=layers, neurons=neurons,
                             loss=l, optimizer=o,
                             adam_iters=3000, lbfgs_iters=6000,
                             max_seconds=1800, **ABL)
    return jobs

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "1":
        jobs = stage1()
        out = "jobs_dem_stage1.json"
    else:
        L, W = int(sys.argv[2]), int(sys.argv[3])
        jobs = stage2(L, W)
        out = "jobs_dem_stage2.json"
    
    with open(out, "w") as f:
        json.dump(jobs, f, indent=2)
    print(f"Berhasil membuat {out} dengan {len(jobs)} pekerjaan.")