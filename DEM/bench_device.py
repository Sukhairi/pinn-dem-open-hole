"""CPU vs GPU benchmark for the DEM solver. Run this on ONE fixed machine.

This is a timing study, not an accuracy study, so the iteration budget is short
and fixed. Accuracy is still reported, because switching to float32 trades
precision for speed and the size of that trade is part of the result.

READ THE ACCURACY COLUMNS THE RIGHT WAY. With 500 Adam plus 500 L-BFGS steps
nothing here is converged, so e_syy_fem lands in the tens of percent and is NOT
comparable to the ablation tables. The only valid reading of those columns is
float64 against float32 WITHIN one row pair, at identical iteration count and
identical seed. For converged accuracy, use the ablation results.

Four measurement traps this script handles explicitly:

1. dtype. On a consumer NVIDIA card float64 runs at a small fraction of the
   float32 rate (1/64 on Ada, compute capability 8.9). Running the float64 code
   as-is and concluding "the GPU is slower" would measure the dtype, not the
   device. So dtype is a control axis, not a constant.
2. Asynchrony. CUDA kernels are queued, not executed, when the Python call
   returns. Every timed region is bracketed by torch.cuda.synchronize().
3. Warm-up. The first CUDA call pays context creation and kernel autotuning,
   one to three seconds. Warm-up iterations are run and discarded.
4. Kernel-launch overhead. A small network issues many tiny kernels per step,
   each costing a few microseconds to launch. That overhead is independent of
   problem size, so it dominates at small sizes and vanishes at large ones. The
   crossover is what the architecture and quadrature axes are here to find.

Adam and L-BFGS are timed SEPARATELY. They have very different launch patterns:
Adam is one forward, one backward, one fused update; L-BFGS adds a two-loop
recursion over the history plus a line search, so it issues far more small
kernels per step and suffers more from launch overhead.

Usage
-----
    python bench_device.py check                 # report the machine, no timing
    python bench_device.py run                   # the full grid, writes CSV
    python bench_device.py run --devices cpu     # one device only
    python bench_device.py threads               # CPU thread sweep
"""

import argparse
import csv
import json
import os
import platform
import time

import numpy as np
import torch

import dem_model as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "hasil_bench_E.csv")
META = os.path.join(HERE, "hasil_bench_E_mesin.json")

ARCHS = [(4, 32), (5, 64), (7, 128)]
# (n_rho, n_theta) -> n_dom = 2 * n_rho * n_theta
QUADS = [(27, 27, 120), (39, 39, 250), (80, 80, 400)]
DTYPES = ["float64", "float32"]

WARMUP = 50
ADAM_ITERS = 500
LBFGS_STEPS = 500          # outer L-BFGS steps, max_iter=1 each
LR = 3e-3


def machine_info():
    info = dict(
        torch=torch.__version__,
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        cpu=platform.processor() or platform.machine(),
        platform=platform.platform(),
        num_threads=torch.get_num_threads(),
        num_interop_threads=torch.get_num_interop_threads(),
    )
    if torch.cuda.is_available():
        info.update(
            gpu=torch.cuda.get_device_name(0),
            capability=list(torch.cuda.get_device_capability(0)),
            total_mem_GB=round(
                torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2),
            multi_processor_count=torch.cuda.get_device_properties(
                0).multi_processor_count,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
        )
    return info


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_adam(net, obj, iters, device):
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        loss, _ = obj(net)
        loss.backward()
        opt.step()
    sync(device)
    return time.perf_counter() - t0, float(loss.detach())


def time_lbfgs(net, obj, steps, device):
    opt = torch.optim.LBFGS(net.parameters(), max_iter=1, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss, _ = obj(net)
        loss.backward()
        return loss

    sync(device)
    t0 = time.perf_counter()
    last = None
    for _ in range(steps):
        last = opt.step(closure)
    sync(device)
    return time.perf_counter() - t0, float(last.detach())


def one_run(device, dtype, layers, neurons, n_rho, n_theta, n_edge, ref):
    """One cell of the grid. The backend is rebound BEFORE anything is built."""
    D.configure_backend(device, dtype)
    q = D.make_quadrature(n_rho, n_theta, n_edge)
    obj = D.Objective(q)
    net = D.DEMNet(layers, neurons, seed=0, hard_bc=True)

    # warm-up: context creation, kernel autotuning, allocator growth
    warm = torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(WARMUP):
        warm.zero_grad(set_to_none=True)
        loss, _ = obj(net)
        loss.backward()
        warm.step()
    sync(device)

    t_adam, _ = time_adam(net, obj, ADAM_ITERS, device)
    t_lbfgs, pi = time_lbfgs(net, obj, LBFGS_STEPS, device)

    err, _ = D.evaluate(net, ref)
    area = float(q["w_dom"].sum())
    area_exact = 1.0 - 0.25 * np.pi * D.RH ** 2

    return dict(
        device=device, dtype=dtype, layers=layers, neurons=neurons,
        n_params=sum(p.numel() for p in net.parameters()),
        n_rho=n_rho, n_theta=n_theta, n_edge=n_edge, n_dom=q["n_dom"],
        adam_iters=ADAM_ITERS, lbfgs_steps=LBFGS_STEPS,
        t_adam=t_adam, t_lbfgs=t_lbfgs, t_total=t_adam + t_lbfgs,
        adam_it_per_s=ADAM_ITERS / t_adam,
        lbfgs_it_per_s=LBFGS_STEPS / t_lbfgs,
        Pi_final=pi,
        err_area=abs(area - area_exact) / area_exact,
        e_u_fem=err["e_u_fem"], e_syy_fem=err["e_syy_fem"],
        scf_dem=err["scf_dem"],
        num_threads=torch.get_num_threads(),
    )


def run_grid(devices, dtypes, archs, quads):
    ref = D.load_reference()
    rows, n = [], len(devices) * len(dtypes) * len(archs) * len(quads)
    k = 0
    for device in devices:
        for dtype in dtypes:
            for (layers, neurons) in archs:
                for (n_rho, n_theta, n_edge) in quads:
                    k += 1
                    tag = (f"{device}/{dtype}/L{layers}_W{neurons}/"
                           f"{n_rho}x{n_theta}")
                    print(f"[{k}/{n}] {tag} ...", flush=True)
                    try:
                        r = one_run(device, dtype, layers, neurons,
                                    n_rho, n_theta, n_edge, ref)
                    except RuntimeError as e:
                        print(f"        GAGAL: {e}", flush=True)
                        rows.append(dict(device=device, dtype=dtype,
                                         layers=layers, neurons=neurons,
                                         n_rho=n_rho, n_theta=n_theta,
                                         error=str(e)[:200]))
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    print(f"        adam {r['adam_it_per_s']:8.1f} it/s   "
                          f"lbfgs {r['lbfgs_it_per_s']:7.1f} it/s   "
                          f"total {r['t_total']:6.1f} s   "
                          f"e_syy {100*r['e_syy_fem']:.4f} %", flush=True)
                    rows.append(r)
                    if device == "cuda":
                        torch.cuda.empty_cache()
    return rows


def thread_sweep(counts):
    """CPU only. Without this sweep a reviewer may assume the CPU number came
    from a single-threaded run, which would make any GPU speed-up meaningless."""
    ref = D.load_reference()
    rows = []
    for t in counts:
        torch.set_num_threads(t)
        print(f"[threads={t}] ...", flush=True)
        r = one_run("cpu", "float64", 5, 64, 39, 39, 250, ref)
        r["sweep"] = "threads"
        print(f"        adam {r['adam_it_per_s']:8.1f} it/s   "
              f"lbfgs {r['lbfgs_it_per_s']:7.1f} it/s   "
              f"total {r['t_total']:6.1f} s", flush=True)
        rows.append(r)
    return rows


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[bench] {path}  ({len(rows)} baris)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "run", "threads"])
    p.add_argument("--devices", default=None,
                   help="daftar dipisah koma, mis. cpu atau cpu,cuda")
    p.add_argument("--dtypes", default=",".join(DTYPES))
    p.add_argument("--threads", default="1,2,4,6",
                   help="untuk subperintah threads")
    p.add_argument("--quick", action="store_true",
                   help="hanya arsitektur 5x64 dan kuadratur 39x39")
    p.add_argument("--out", default=OUT)
    args = p.parse_args()

    info = machine_info()
    print(json.dumps(info, indent=1))
    json.dump(info, open(META, "w"), indent=1)

    if args.cmd == "check":
        if info["cuda_available"]:
            cap = info["capability"]
            ratio = "1/64" if cap[0] == 8 and cap[1] == 9 else "lihat spesifikasi"
            print(f"\nkapabilitas {cap[0]}.{cap[1]}, rasio FP64:FP32 {ratio}")
            print("float64 di GPU ini akan jauh lebih lambat daripada float32.")
            print("Itulah alasan dtype menjadi sumbu kendali, bukan konstanta.")
        return

    if args.cmd == "threads":
        rows = thread_sweep([int(t) for t in args.threads.split(",")])
        write_csv(rows, args.out.replace(".csv", "_threads.csv"))
        return

    devices = (args.devices.split(",") if args.devices
               else (["cpu", "cuda"] if info["cuda_available"] else ["cpu"]))
    archs = [(5, 64)] if args.quick else ARCHS
    quads = [(39, 39, 250)] if args.quick else QUADS
    rows = run_grid(devices, args.dtypes.split(","), archs, quads)
    write_csv(rows, args.out)


if __name__ == "__main__":
    main()
