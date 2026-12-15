"""
Physics-Informed Neural Network for 2D plane-stress elasticity on the quarter
plate with a circular hole (same problem as plate_with_hole_quad.py).

Non-dimensionalisation
----------------------
    xh = x / L,   yh = y / L                    with L = 6 mm  (domain extent)
    uh = u / U*,  U* = sigma_0 * L / E
    sh = sigma / sigma_0

so that plane-stress constitutive law becomes

    sh_xx = (eh_xx + nu * eh_yy) / (1 - nu^2)
    sh_yy = (eh_yy + nu * eh_xx) / (1 - nu^2)
    sh_xy = gh_xy / (2 (1 + nu))

with eh_xx = d uh / d xh etc., and equilibrium reads

    d sh_xx / d xh + d sh_xy / d yh = 0
    d sh_xy / d xh + d sh_yy / d yh = 0

All trainable quantities are then O(1), which is what makes the ablation across
very different widths and optimizers comparable.

Loss configurations
-------------------
    "pde"          : equilibrium residual only            (ill-posed by design)
    "pde_bc"       : equilibrium + all boundary conditions
    "pde_bc_data"  : equilibrium + boundary conditions + sparse FEM data
"""

import json
import math
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

# ----------------------------------------------------------------------
# Problem constants (physical)
# ----------------------------------------------------------------------
# Aluminium, used by every script in this study: fem_reference.py and
# plate_with_hole_quad_export.py (FEniCSx) are both set to the same values.
# These stay defaults only: whichever script wrote
# results/reference_plate_hole.npz stores its own E, nu, sigma0, R and L inside
# the file, and load_reference() below adopts them, so a reference built with
# other constants can never be scored against a model that assumed these.
# That guard matters because U* = sigma_0 * L / E, so a wrong E scales every
# predicted displacement by E_assumed / E_reference. It shows up as a large
# e_u_fem and e_v_fem while e_syy_fem stays small, since the non-dimensional
# stress of this traction driven problem contains neither E nor nu.
R_PHYS = 1.0
L_PHYS = 6.0
E_PHYS = 71000.0
NU = 0.33
SIG0 = 60.0

# non-dimensional counterparts
RH = R_PHYS / L_PHYS          # hole radius in xh
U_REF = SIG0 * L_PHYS / E_PHYS
C1 = 1.0 / (1.0 - NU ** 2)
C2 = 1.0 / (2.0 * (1.0 + NU))


def configure(E=None, nu=None, sigma0=None, R=None, L=None, verbose=False):
    """Rebind the material / geometry constants and every derived quantity."""
    global R_PHYS, L_PHYS, E_PHYS, NU, SIG0, RH, U_REF, C1, C2
    if E is not None:
        E_PHYS = float(E)
    if nu is not None:
        NU = float(nu)
    if sigma0 is not None:
        SIG0 = float(sigma0)
    if R is not None:
        R_PHYS = float(R)
    if L is not None:
        L_PHYS = float(L)
    RH = R_PHYS / L_PHYS
    U_REF = SIG0 * L_PHYS / E_PHYS
    C1 = 1.0 / (1.0 - NU ** 2)
    C2 = 1.0 / (2.0 * (1.0 + NU))
    if verbose:
        print(f"[pinn_plate_hole] E={E_PHYS:.6g} MPa  nu={NU:.4g}  "
              f"sigma0={SIG0:.6g} MPa  R={R_PHYS:.6g}  L={L_PHYS:.6g}  ->  "
              f"RH={RH:.6g}  U_REF={U_REF:.6e}")


def load_reference(path="results/reference_plate_hole.npz", verbose=True):
    """Load the FEM reference and adopt the material it was generated with.

    Call this before make_points(), MLP() or evaluate(), so that the model, the
    non-dimensionalisation and the error metrics all use the same constants.
    """
    d = np.load(path)
    ref = {k: d[k] for k in d.files}
    missing = [k for k in ("E", "nu", "sigma0", "R", "L") if k not in ref]
    if missing:
        raise ValueError(
            f"{path} tidak memuat konstanta {missing}. Tanpa itu modul ini akan "
            "diam-diam memakai nilai default dan seluruh metrik perpindahan "
            "menjadi salah. Buat ulang berkas referensi dengan fem_reference.py "
            "atau plate_with_hole_quad_export.py versi terbaru.")
    configure(E=ref["E"], nu=ref["nu"], sigma0=ref["sigma0"],
              R=ref["R"], L=ref["L"], verbose=verbose)
    return ref

# loss weights (kept fixed across the whole ablation)
W_PDE = 1.0
W_DIR = 10.0
W_NEU = 10.0
W_DATA = 10.0


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
class MLP(torch.nn.Module):
    """Fully connected tanh network, inputs mapped to [-1, 1]."""

    def __init__(self, n_layers, n_neurons, seed=0, hard_bc=True):
        super().__init__()
        self.hard_bc = hard_bc
        g = torch.Generator().manual_seed(seed)
        dims = [2] + [n_neurons] * n_layers + [2]
        layers = []
        for i in range(len(dims) - 1):
            lin = torch.nn.Linear(dims[i], dims[i + 1])
            # Xavier init with a reproducible generator
            bound = math.sqrt(6.0 / (dims[i] + dims[i + 1]))
            with torch.no_grad():
                lin.weight.uniform_(-bound, bound, generator=g)
                lin.bias.zero_()
            layers.append(lin)
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, xy):
        h = 2.0 * xy - 1.0                       # [0,1]^2 -> [-1,1]^2
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        out = self.layers[-1](h)
        if self.hard_bc:
            # distance-function ansatz: uh = xh * N_u, vh = yh * N_v enforces the
            # symmetry conditions ux(0, y) = 0 and uy(x, 0) = 0 exactly
            out = out * xy
        return out


# ----------------------------------------------------------------------
# Kinematics / kinetics by automatic differentiation
# ----------------------------------------------------------------------
def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True)[0]


def stresses(net, xy):
    """Return (uh, vh, sh_xx, sh_yy, sh_xy) and the first derivatives needed."""
    out = net(xy)
    uh, vh = out[:, 0:1], out[:, 1:2]
    du = _grad(uh, xy)
    dv = _grad(vh, xy)
    e_xx, e_xy_u = du[:, 0:1], du[:, 1:2]
    e_yx_v, e_yy = dv[:, 0:1], dv[:, 1:2]
    g_xy = e_xy_u + e_yx_v

    s_xx = C1 * (e_xx + NU * e_yy)
    s_yy = C1 * (e_yy + NU * e_xx)
    s_xy = C2 * g_xy
    return uh, vh, s_xx, s_yy, s_xy


def pde_residual(net, xy):
    uh, vh, s_xx, s_yy, s_xy = stresses(net, xy)
    d_xx = _grad(s_xx, xy)
    d_xy = _grad(s_xy, xy)
    d_yy = _grad(s_yy, xy)
    r1 = d_xx[:, 0:1] + d_xy[:, 1:2]
    r2 = d_xy[:, 0:1] + d_yy[:, 1:2]
    return r1, r2


# ----------------------------------------------------------------------
# Point sets
# ----------------------------------------------------------------------
SCHEMES = ("mixed", "random", "grid", "sobol", "lhs", "hole", "rar")


def outer_radius(theta):
    """Jarak dari titik asal ke tepi kotak satuan pada arah theta."""
    theta = np.asarray(theta, dtype=float)
    r = np.empty_like(theta)
    lo = theta <= np.pi / 4.0
    r[lo] = 1.0 / np.cos(theta[lo])
    r[~lo] = 1.0 / np.sin(theta[~lo])
    return r


def _reject_hole(c):
    return c[np.hypot(c[:, 0], c[:, 1]) > RH * 1.02]


def _uniform_random(n, rng):
    """Acak seragam dengan penolakan titik di dalam lubang."""
    if n <= 0:
        return np.zeros((0, 2))
    out = []
    while sum(len(p) for p in out) < n:
        out.append(_reject_hole(rng.random((4 * n, 2))))
    return np.concatenate(out)[:n]


def _near_hole(n, rng):
    """Awan terpusat pada RH <= r <= 3.5 RH."""
    if n <= 0:
        return np.zeros((0, 2))
    th = rng.random(n) * (np.pi / 2)
    rr = RH * (1.0 + 2.5 * rng.random(n) ** 1.5)
    p = np.column_stack([rr * np.cos(th), rr * np.sin(th)])
    return p[(p[:, 0] <= 1.0) & (p[:, 1] <= 1.0)]


def _graded(n, rng, power=2.5):
    """Menutupi seluruh domain tetapi kerapatannya menurun menjauhi lubang."""
    th = rng.random(n) * (np.pi / 2)
    rr = RH + (outer_radius(th) - RH) * rng.random(n) ** power
    return np.column_stack([rr * np.cos(th), rr * np.sin(th)])


def _lattice(n):
    """Kisi merata deterministik pada pusat sel, titik di dalam lubang dibuang."""
    k = int(np.ceil(np.sqrt(n / (1.0 - np.pi * RH ** 2 / 4.0))))
    while True:
        g = (np.arange(k) + 0.5) / k
        c = _reject_hole(np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2))
        if len(c) >= n:
            break
        k += 1
    return c[np.linspace(0, len(c) - 1, n).round().astype(int)]


def _qmc(n, kind, seed):
    """Barisan quasi-acak Sobol atau Latin hypercube, lubang ditolak."""
    from scipy.stats import qmc
    sobol = kind == "sobol"
    eng = (qmc.Sobol(2, scramble=True, seed=seed) if sobol
           else qmc.LatinHypercube(2, seed=seed))
    out, m = [], 0
    while m < n:
        if sobol:   # Sobol menuntut jumlah berpangkat dua agar seimbang
            c = eng.random_base2(int(np.ceil(np.log2(max(4 * n, 8)))))
        else:
            c = eng.random(4 * max(n, 8))
        c = _reject_hole(c)
        out.append(c)
        m += len(c)
    return np.concatenate(out)[:n]


def interior_points(n_int, seed=1234, scheme="mixed", near_frac=0.35):
    """Titik kolokasi interior menurut skema penyampelan yang diminta.

    scheme "mixed" dengan near_frac 0.35 mereproduksi persis himpunan titik yang
    dipakai seluruh run Tahap 1 sampai 3, karena urutan penarikan bilangan acak
    sengaja dipertahankan. "random" setara dengan "mixed" pada near_frac 0, dan
    "rar" memakai "random" sebagai himpunan awal sebelum diperbarui adaptif.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme '{scheme}' tidak dikenali, pilih dari {SCHEMES}")
    rng = np.random.default_rng(seed)
    if scheme in ("mixed", "random", "rar"):
        frac = 0.0 if scheme in ("random", "rar") else near_frac
        n_uni = int((1.0 - frac) * n_int)
        uni = _uniform_random(n_uni, rng)
        near = _near_hole(n_int - n_uni, rng)
        return np.vstack([uni, near]) if len(near) else uni
    if scheme == "grid":
        return _lattice(n_int)
    if scheme == "hole":
        return _graded(n_int, rng)
    return _qmc(n_int, scheme, seed)


def make_points(n_int=3000, n_bnd=250, seed=1234, scheme="mixed", near_frac=0.35):
    """All coordinates are non-dimensional, in the quarter domain [0,1]^2 \\ hole."""
    interior = interior_points(n_int, seed, scheme, near_frac)

    # boundaries
    t = np.linspace(0.0, np.pi / 2.0, n_bnd)
    hole = np.column_stack([RH * np.cos(t), RH * np.sin(t)])
    n_hole = np.column_stack([-np.cos(t), -np.sin(t)])      # outward from material

    s = np.linspace(RH, 1.0, n_bnd)
    left = np.column_stack([np.zeros_like(s), s])           # x = 0
    bottom = np.column_stack([s, np.zeros_like(s)])         # y = 0

    s2 = np.linspace(0.0, 1.0, n_bnd)
    right = np.column_stack([np.ones_like(s2), s2])         # x = 1
    top = np.column_stack([s2, np.ones_like(s2)])           # y = 1

    return dict(interior=interior, hole=hole, n_hole=n_hole,
                left=left, bottom=bottom, right=right, top=top)


def to_tensor(a, requires_grad=False):
    t = torch.tensor(np.asarray(a, dtype=np.float64))
    if requires_grad:
        t.requires_grad_(True)
    return t


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------
class LossFn:
    """All boundary segments are evaluated in a single batched autograd pass."""

    def __init__(self, pts, mode, data=None):
        self.mode = mode
        self.xy_i = to_tensor(pts["interior"], True)

        segs = ["hole", "left", "bottom", "right", "top"]
        arrs = [pts[s] for s in segs]
        self.slices = {}
        off = 0
        for s, a in zip(segs, arrs):
            self.slices[s] = slice(off, off + len(a))
            off += len(a)
        self.xy_b = to_tensor(np.vstack(arrs), True)
        self.nrm_h = to_tensor(pts["n_hole"])

        self.data = None
        if mode == "pde_bc_data" and data is not None:
            self.data = (to_tensor(data[0]), to_tensor(data[1]))

    def set_interior(self, xy):
        """Ganti titik kolokasi interior; dipakai penyampelan adaptif residual."""
        self.xy_i = to_tensor(xy, True)

    def __call__(self, net, detail=False):
        r1, r2 = pde_residual(net, self.xy_i)
        l_pde = torch.mean(r1 ** 2) + torch.mean(r2 ** 2)
        total = W_PDE * l_pde
        parts = {"pde": float(l_pde)} if detail else {}

        if self.mode == "pde":
            return total, parts

        uh, vh, sxx, syy, sxy = stresses(net, self.xy_b)
        sl = self.slices

        # Dirichlet symmetry: ux = 0 on x = 0, uy = 0 on y = 0
        l_dir = torch.mean(uh[sl["left"]] ** 2) + torch.mean(vh[sl["bottom"]] ** 2)

        # symmetry planes carry no shear
        l_sym = torch.mean(sxy[sl["left"]] ** 2) + torch.mean(sxy[sl["bottom"]] ** 2)

        # traction-free hole arc
        h = sl["hole"]
        nx, ny = self.nrm_h[:, 0:1], self.nrm_h[:, 1:2]
        tx = sxx[h] * nx + sxy[h] * ny
        ty = sxy[h] * nx + syy[h] * ny
        l_hole = torch.mean(tx ** 2) + torch.mean(ty ** 2)

        # traction-free right edge (n = +x)
        r = sl["right"]
        l_right = torch.mean(sxx[r] ** 2) + torch.mean(sxy[r] ** 2)

        # loaded top edge (n = +y): sh_yy = 1, sh_xy = 0
        t = sl["top"]
        l_top = torch.mean((syy[t] - 1.0) ** 2) + torch.mean(sxy[t] ** 2)

        l_neu = l_sym + l_hole + l_right + l_top
        total = total + W_DIR * l_dir + W_NEU * l_neu
        if detail:
            parts.update(dir=float(l_dir), neu=float(l_neu),
                         hole=float(l_hole), top=float(l_top),
                         sym=float(l_sym), right=float(l_right))

        if self.mode == "pde_bc_data" and self.data is not None:
            xy_d, uv_d = self.data
            out = net(xy_d)
            l_data = torch.mean((out - uv_d) ** 2)
            total = total + W_DATA * l_data
            if detail:
                parts["data"] = float(l_data)

        return total, parts


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train(net, loss_fn, optimizer="adam_lbfgs",
          adam_iters=8000, lbfgs_iters=1500, lr=1e-3,
          patience=2000, rtol=1e-4, log_every=250, verbose=False,
          max_seconds=None, on_step=None):
    history = []
    t0 = time.time()

    def record(it, val, phase):
        history.append((it, val, phase))

    it_global = 0

    if optimizer in ("adam", "adam_lbfgs"):
        n_adam = adam_iters if optimizer == "adam_lbfgs" else adam_iters + lbfgs_iters * 4
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=lr * 0.02)
        best, best_it = float("inf"), 0
        for it in range(n_adam):
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_fn(net)
            loss.backward()
            opt.step()
            sched.step()
            if on_step is not None:
                on_step(net, it)
            lv = float(loss)
            if it % log_every == 0 or it == n_adam - 1:
                record(it_global + it, lv, "adam")
                if verbose:
                    print(f"  adam {it:6d}  loss={lv:.4e}", flush=True)
            if lv < best * (1.0 - rtol):
                best, best_it = lv, it
            if it - best_it > patience:
                record(it_global + it, lv, "adam")
                break
            if max_seconds and time.time() - t0 > max_seconds:
                record(it_global + it, lv, "adam")
                break
        it_global += it + 1

    if optimizer in ("lbfgs", "adam_lbfgs"):
        n_lbfgs = lbfgs_iters if optimizer == "adam_lbfgs" else lbfgs_iters
        opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20,
                                history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-14,
                                line_search_fn="strong_wolfe")
        prev = float("inf")
        stall = 0
        n_outer = max(1, n_lbfgs // 20)
        for k in range(n_outer):
            def closure():
                opt.zero_grad(set_to_none=True)
                loss, _ = loss_fn(net)
                loss.backward()
                return loss
            loss = opt.step(closure)
            lv = float(loss)
            if not np.isfinite(lv):
                break
            if k % max(1, log_every // 20) == 0 or k == n_outer - 1:
                record(it_global + (k + 1) * 20, lv, "lbfgs")
                if verbose:
                    print(f"  lbfgs {k:5d}  loss={lv:.4e}", flush=True)
            if abs(prev - lv) <= 1e-13 * max(1.0, abs(prev)):
                stall += 1
                if stall >= 3:
                    record(it_global + (k + 1) * 20, lv, "lbfgs")
                    break
            else:
                stall = 0
            prev = lv
            if max_seconds and time.time() - t0 > max_seconds:
                record(it_global + (k + 1) * 20, lv, "lbfgs")
                break
        it_global += (k + 1) * 20

    final_loss, parts = loss_fn(net, detail=True)
    return dict(history=history, final_loss=float(final_loss), parts=parts,
                iters=it_global, wall_time=time.time() - t0)


# ----------------------------------------------------------------------
# Evaluation against FEM / analytic reference
# ----------------------------------------------------------------------
def predict(net, xy_phys, batch=8192):
    """xy_phys in mm -> (ux, uy, sxx, syy, sxy) in mm / MPa."""
    xh = np.asarray(xy_phys, dtype=np.float64) / L_PHYS
    out = []
    for i in range(0, len(xh), batch):
        t = to_tensor(xh[i:i + batch], True)
        uh, vh, sxx, syy, sxy = stresses(net, t)
        out.append(np.column_stack([
            uh.detach().numpy().ravel() * U_REF,
            vh.detach().numpy().ravel() * U_REF,
            sxx.detach().numpy().ravel() * SIG0,
            syy.detach().numpy().ravel() * SIG0,
            sxy.detach().numpy().ravel() * SIG0]))
    return np.vstack(out)


def rel_l2(a, b):
    d = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / d) if d > 0 else float("nan")


def evaluate(net, ref):
    p = predict(net, ref["nodes"])
    res = {}
    for tag in ("fem", "ana"):
        res[f"e_u_{tag}"] = rel_l2(p[:, 0], ref[f"ux_{tag}"])
        res[f"e_v_{tag}"] = rel_l2(p[:, 1], ref[f"uy_{tag}"])
        res[f"e_syy_{tag}"] = rel_l2(p[:, 3], ref[f"syy_{tag}"])
    x, y = ref["nodes"][:, 0], ref["nodes"][:, 1]
    hole = int(np.argmin(np.abs(x - R_PHYS) + np.abs(y)))
    res["scf_pinn"] = float(p[hole, 3] / SIG0)
    return res, p


# ----------------------------------------------------------------------
# Penyampelan adaptif berbasis residual (RAR)
# ----------------------------------------------------------------------
def make_rar_hook(loss_fn, n_int, every=500, pool=10000, replace_frac=0.5, seed=99):
    """Kait yang mengganti sebagian titik kolokasi dengan titik ber-residual tinggi.

    Setiap `every` iterasi Adam, `pool` kandidat acak dievaluasi, lalu
    `replace_frac` bagian dari himpunan kolokasi diganti oleh kandidat dengan
    residual PDE terbesar; sisanya dipertahankan secara acak sehingga cakupan
    domain tidak hilang.

    Kait ini sengaja hanya aktif pada fase Adam. L-BFGS membangun aproksimasi
    kelengkungan dari riwayat gradiennya, sehingga mengganti titik kolokasi di
    tengah fase L-BFGS akan membuat riwayat itu tidak konsisten dan merusak
    pencarian garisnya. Fase L-BFGS karena itu berjalan pada himpunan titik
    terakhir yang sudah tetap.
    """
    rng = np.random.default_rng(seed)
    state = {"resamples": 0}

    def hook(net, it):
        if it == 0 or it % every != 0:
            return
        cand = interior_points(pool, seed=int(rng.integers(1 << 30)), scheme="random")
        r1, r2 = pde_residual(net, to_tensor(cand, True))
        score = (r1 ** 2 + r2 ** 2).detach().numpy().ravel()
        k = min(int(replace_frac * n_int), len(cand))
        take = cand[np.argsort(-score)[:k]]
        old = loss_fn.xy_i.detach().numpy()
        n_keep = max(n_int - k, 0)
        keep = old[rng.choice(len(old), min(n_keep, len(old)), replace=False)]
        loss_fn.set_interior(np.vstack([keep, take]) if len(keep) else take)
        state["resamples"] += 1

    return hook, state
