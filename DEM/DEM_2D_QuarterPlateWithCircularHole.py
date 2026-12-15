"""
Deep Energy Method (DEM) for 2D plane-stress elasticity on the quarter
plate with a circular hole.

Formulation:
    Total Potential Energy: Pi(u) = U_int(u) - W_ext(u)
    - U_int = integral_{Domain} 1/2 * (sigma : epsilon) dOmega
    - W_ext = integral_{Top_Boundary} (sigma_0 * v) dGamma

Natural boundary conditions (traction-free hole, right edge, and loaded top edge)
are satisfied automatically through the energy functional. Dirichlet symmetry
conditions (ux=0 on x=0, uy=0 on y=0) are enforced via hard-coded distance functions.
"""

import math
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
device = torch.device("cpu")

# ----------------------------------------------------------------------
# Problem constants (physical & non-dimensional)
# ----------------------------------------------------------------------
R_PHYS = 1.0
L_PHYS = 6.0
E_PHYS = 200000.0
NU = 0.3
SIG0 = 60.0

RH = R_PHYS / L_PHYS          # hole radius in non-dimensional domain [0,1]^2
U_REF = SIG0 * L_PHYS / E_PHYS
C1 = 1.0 / (1.0 - NU ** 2)
C2 = 1.0 / (2.0 * (1.0 + NU))


# ----------------------------------------------------------------------
# Neural Network with Hard Boundary Conditions
# ----------------------------------------------------------------------
class DEMNet(nn.Module):
    def __init__(self, n_layers=5, n_neurons=64, seed=42):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [2] + [n_neurons] * n_layers + [2]
        layers = []
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            bound = math.sqrt(6.0 / (dims[i] + dims[i + 1]))
            with torch.no_grad():
                lin.weight.uniform_(-bound, bound, generator=g)
                lin.bias.zero_()
            layers.append(lin)
        self.layers = nn.ModuleList(layers)

    def forward(self, xy):
        h = 2.0 * xy - 1.0  # map [0,1] -> [-1,1]
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        out = self.layers[-1](h)
        # Hard BC ansatz: uh(0,y) = 0 and vh(x,0) = 0 enforced exactly
        return out * xy


# ----------------------------------------------------------------------
# Energy & Kinematics Computation
# ----------------------------------------------------------------------
def compute_energy(net, xy_domain, weights_domain, xy_top, weights_top):
    """Computes total potential energy Pi = U_int - W_ext."""
    xy_d = xy_domain.clone().requires_grad_(True)
    out = net(xy_d)
    uh, vh = out[:, 0:1], out[:, 1:2]

    du = torch.autograd.grad(uh, xy_d, grad_outputs=torch.ones_like(uh), create_graph=True)[0]
    dv = torch.autograd.grad(vh, xy_d, grad_outputs=torch.ones_like(vh), create_graph=True)[0]

    e_xx, e_xy_u = du[:, 0:1], du[:, 1:2]
    e_yx_v, e_yy = dv[:, 0:1], dv[:, 1:2]
    g_xy = e_xy_u + e_yx_v

    # Constitutive relation (Plane Stress)
    s_xx = C1 * (e_xx + NU * e_yy)
    s_yy = C1 * (e_yy + NU * e_xx)
    s_xy = C2 * g_xy

    # Strain energy density: 1/2 * (s_xx*e_xx + s_yy*e_yy + s_xy*g_xy)
    w_int = 0.5 * (s_xx * e_xx + s_yy * e_yy + s_xy * g_xy)
    U_int = torch.sum(w_int * weights_domain)

    # External work on top boundary (loaded with unit non-dimensional traction sh_yy = 1.0)
    out_top = net(xy_top)
    v_top = out_top[:, 1:2]
    W_ext = torch.sum(1.0 * v_top * weights_top)

    Pi = U_int - W_ext
    return Pi, U_int, W_ext


# ----------------------------------------------------------------------
# Quadrature & Domain Sampling
# ----------------------------------------------------------------------
def gauss_legendre_1d(x_lo, x_hi, n_points):
    xi, wi = np.polynomial.legendre.leggauss(n_points)
    half = 0.5 * (x_hi - x_lo)
    mid = 0.5 * (x_hi + x_lo)
    return half * xi + mid, half * wi


def generate_dem_quadrature(nx=100, ny=100, n_top=200):
    """Generates quadrature points and area/length weights for domain & top boundary."""
    # 2D Grid Quadrature over [0,1]^2 excluding circular hole r < RH
    x1d, wx = gauss_legendre_1d(0.0, 1.0, nx)
    y1d, wy = gauss_legendre_1d(0.0, 1.0, ny)
    Xg, Yg = np.meshgrid(x1d, y1d, indexing="ij")
    Wxg, Wyg = np.meshgrid(wx, wy, indexing="ij")

    X_flat = Xg.ravel()
    Y_flat = Yg.ravel()
    W_flat = (Wxg * Wyg).ravel()

    # Mask points inside circular hole
    r = np.hypot(X_flat, Y_flat)
    mask = r >= RH

    xy_domain = torch.tensor(np.column_stack([X_flat[mask], Y_flat[mask]]), dtype=torch.float64)
    w_domain = torch.tensor(W_flat[mask], dtype=torch.float64).unsqueeze(1)

    # 1D Top Boundary Quadrature (y = 1.0)
    xt, wt = gauss_legendre_1d(0.0, 1.0, n_top)
    yt = np.ones_like(xt)
    xy_top = torch.tensor(np.column_stack([xt, yt]), dtype=torch.float64)
    w_top = torch.tensor(wt, dtype=torch.float64).unsqueeze(1)

    return xy_domain, w_domain, xy_top, w_top


# ----------------------------------------------------------------------
# Optimization Pipeline (Adam + L-BFGS)
# ----------------------------------------------------------------------
def train_dem(net, xy_domain, w_domain, xy_top, w_top,
              adam_iters=4000, lbfgs_iters=12000, lr=0.003, max_seconds=3600.0):
    t0 = time.time()
    history = []

    # 1. Adam Phase
    optimizer_adam = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=adam_iters, eta_min=lr * 0.02)

    print("--- Phase 1: Adam Optimization ---")
    for it in range(adam_iters):
        optimizer_adam.zero_grad(set_to_none=True)
        loss, u_int, w_ext = compute_energy(net, xy_domain, w_domain, xy_top, w_top)
        loss.backward()
        optimizer_adam.step()
        scheduler.step()

        if it % 500 == 0 or it == adam_iters - 1:
            print(f"  Adam [{it:5d}/{adam_iters}] | Energy Pi: {loss.item():.6e} | U_int: {u_int.item():.6e} | W_ext: {w_ext.item():.6e}")
            history.append((it, loss.item()))

        if time.time() - t0 > max_seconds:
            print("[Adam] Stopped early due to max_seconds limit.")
            break

    # 2. L-BFGS Phase
    print("\n--- Phase 2: L-BFGS Optimization ---")
    optimizer_lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20,
                                          history_size=50, tolerance_grad=1e-12,
                                          tolerance_change=1e-14, line_search_fn="strong_wolfe")
    n_outer = max(1, lbfgs_iters // 20)
    prev_loss = float("inf")
    stall_count = 0

    for k in range(n_outer):
        def closure():
            optimizer_lbfgs.zero_grad(set_to_none=True)
            loss, _, _ = compute_energy(net, xy_domain, w_domain, xy_top, w_top)
            loss.backward()
            return loss

        loss = optimizer_lbfgs.step(closure)
        lv = float(loss)

        if k % 50 == 0 or k == n_outer - 1:
            print(f"  L-BFGS outer [{k:4d}/{n_outer}] | Energy Pi: {lv:.6e}")

        # Stall detection
        if abs(prev_loss - lv) <= 1e-13 * max(1.0, abs(prev_loss)):
            stall_count += 1
            if stall_count >= 3:
                print(f"  [L-BFGS] Stopped early due to loss stagnation at outer step {k}.")
                break
        else:
            stall_count = 0
        prev_loss = lv

        if time.time() - t0 > max_seconds:
            print("[L-BFGS] Stopped early due to max_seconds limit.")
            break

    total_time = time.time() - t0
    print(f"\n[Training Complete] Elapsed time: {total_time:.2f}s | Final Energy Pi: {prev_loss:.6e}")
    return history


# ----------------------------------------------------------------------
# Main Execution & Evaluation
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("[INFO] Initializing Deep Energy Method (DEM) Plate-with-Hole Model...")
    
    # 1. Setup Data & Network
    xy_domain, w_domain, xy_top, w_top = generate_dem_quadrature(nx=80, ny=80, n_top=200)
    net = DEMNet(n_layers=5, n_neurons=64, seed=42).to(device)

    # 2. Train Model
    train_dem(net, xy_domain, w_domain, xy_top, w_top,
              adam_iters=4000, lbfgs_iters=6000, lr=0.003)

    # 3. Evaluate Stress Concentration Factor (SCF) at (r=RH, theta=0)
    xy_scf = torch.tensor([[RH, 0.0]], dtype=torch.float64, requires_grad=True)
    out = net(xy_scf)
    uh, vh = out[:, 0:1], out[:, 1:2]
    du = torch.autograd.grad(uh, xy_scf, create_graph=False)[0]
    dv = torch.autograd.grad(vh, xy_scf, create_graph=False)[0]
    e_xx, e_yy = du[:, 0:1], dv[:, 1:2]
    s_yy_scf = C1 * (e_yy + NU * e_xx).item() * SIG0

    print("\n==================================================")
    print("DEM RESULTS SUMMARY")
    print("==================================================")
    print(f"Predicted sigma_yy at hole edge (x=R, y=0) : {s_yy_scf:.3f} MPa")
    print(f"Stress Concentration Factor (SCF)          : {s_yy_scf / SIG0:.4f}")
    print("Analytic Kirsch solution (infinite plate)   : 3.0000")
    print("==================================================")