"""Mixed-form (first-order) PINN for the quarter plate with a circular hole.

Purpose: the collocation cell of the FIRST-derivative row in the 2 x 3
attribution table (RENCANA_Studi_VPINN..., Bagian 3)

    derivative order | collocation          | weak (VPINN) | energy (DEM)
    2                | PINN (strong)        | VPINN V-1    | -
    1                | PINN mixed (here)    | VPINN V-2    | DEM

Comparing the strong PINN with this model changes ONLY the derivative order
while keeping pointwise collocation, the collocation set, the traction penalty
set, the loss weights and the optimizer schedule of ``pinn_plate_hole.py``.

Formulation (Rao, Sun and Liu 2021, mixed-variable PINN)
--------------------------------------------------------
One network, five outputs (uh, vh, sh_xx, sh_yy, sh_xy). Displacements carry
the same hard ansatz uh = xh N_u, vh = yh N_v. Stresses are free outputs.

    equilibrium   R_eq  = div(sh_net)                      first derivatives of sh_net
    constitutive  R_con = sh_net - C : eps(uh)             first derivatives of uh

    L = W_PDE <|R_eq|^2> + W_CON <|R_con|^2>
        + W_DIR L_dir + W_NEU (L_sym + L_hole + L_right + L_top)   ("pde_bc")
        + W_DATA L_data                                           ("pde_bc_data")

The traction conditions are evaluated on the stress OUTPUTS, so the boundary
terms need no differentiation at all. With mode "pde" (no traction terms) the
pair uh = 0, sh = 0 satisfies both residuals exactly, the same trivial solution
as the strong-form "pde" run.

Everything else (points, constants, data sampling, training loop) is imported
from the local, byte-identical copy of ``pinn_plate_hole.py``.
"""

import math

import numpy as np
import torch

import pinn_plate_hole as P

PINN_SHA256 = "0174e9e9d1286fae2822a18ae1ffd064ed9f697154b1902f9bd13069b169673f"

W_CON = 1.0          # constitutive residual, same weight as the equilibrium residual


class MixedMLP(torch.nn.Module):
    """P.MLP with five outputs. Same Xavier init from the same seeded generator,
    so the hidden layers of MixedMLP(L, W, seed) and P.MLP(L, W, seed) start
    from identical weights; only the last layer differs in shape."""

    def __init__(self, n_layers, n_neurons, seed=0, hard_bc=True):
        super().__init__()
        self.hard_bc = hard_bc
        g = torch.Generator().manual_seed(seed)
        dims = [2] + [n_neurons] * n_layers + [5]
        layers = []
        for i in range(len(dims) - 1):
            lin = torch.nn.Linear(dims[i], dims[i + 1])
            bound = math.sqrt(6.0 / (dims[i] + dims[i + 1]))
            with torch.no_grad():
                lin.weight.uniform_(-bound, bound, generator=g)
                lin.bias.zero_()
            layers.append(lin)
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, xy):
        h = 2.0 * xy - 1.0
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        out = self.layers[-1](h)
        if self.hard_bc:
            out = torch.cat([out[:, 0:1] * xy[:, 0:1], out[:, 1:2] * xy[:, 1:2],
                             out[:, 2:]], dim=1)
        return out


class DisplacementHead(torch.nn.Module):
    """View of a MixedMLP that returns only (uh, vh). Lets every displacement-
    based diagnostic (energy, weak residual, strong residual of C:eps(u)) score
    the mixed model with exactly the same code as PINN, VPINN and DEM."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.hard_bc = net.hard_bc

    def forward(self, xy):
        return self.net(xy)[:, 0:2]


def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True)[0]


def residuals(net, xy):
    """Equilibrium of the stress head and constitutive mismatch, at xy."""
    out = net(xy)
    uh, vh = out[:, 0:1], out[:, 1:2]
    sxx, syy, sxy = out[:, 2:3], out[:, 3:4], out[:, 4:5]
    du, dv = _grad(uh, xy), _grad(vh, xy)
    e_xx, e_yy, g_xy = du[:, 0:1], dv[:, 1:2], du[:, 1:2] + dv[:, 0:1]
    cxx = P.C1 * (e_xx + P.NU * e_yy)
    cyy = P.C1 * (e_yy + P.NU * e_xx)
    cxy = P.C2 * g_xy
    dsxx, dsyy, dsxy = _grad(sxx, xy), _grad(syy, xy), _grad(sxy, xy)
    r1 = dsxx[:, 0:1] + dsxy[:, 1:2]
    r2 = dsxy[:, 0:1] + dsyy[:, 1:2]
    return (r1, r2), (sxx - cxx, syy - cyy, sxy - cxy)


class MixedLossFn:
    """Same segments, normals, weights and modes as ``P.LossFn``."""

    def __init__(self, pts, mode, data=None):
        self.mode = mode
        self.xy_i = P.to_tensor(pts["interior"], True)
        segs = ["hole", "left", "bottom", "right", "top"]
        self.slices, off = {}, 0
        for s in segs:
            self.slices[s] = slice(off, off + len(pts[s]))
            off += len(pts[s])
        self.xy_b = P.to_tensor(np.vstack([pts[s] for s in segs]), False)
        self.nrm_h = P.to_tensor(pts["n_hole"])
        self.data = None
        if mode == "pde_bc_data" and data is not None:
            self.data = (P.to_tensor(data[0]), P.to_tensor(data[1]))

    def __call__(self, net, detail=False):
        (r1, r2), (c1, c2, c3) = residuals(net, self.xy_i)
        l_pde = torch.mean(r1 ** 2) + torch.mean(r2 ** 2)
        l_con = torch.mean(c1 ** 2) + torch.mean(c2 ** 2) + torch.mean(c3 ** 2)
        total = P.W_PDE * l_pde + W_CON * l_con
        parts = {"pde": float(l_pde), "con": float(l_con)} if detail else {}
        if self.mode == "pde":
            return total, parts

        out = net(self.xy_b)
        uh, vh = out[:, 0:1], out[:, 1:2]
        sxx, syy, sxy = out[:, 2:3], out[:, 3:4], out[:, 4:5]
        sl = self.slices
        l_dir = torch.mean(uh[sl["left"]] ** 2) + torch.mean(vh[sl["bottom"]] ** 2)
        l_sym = torch.mean(sxy[sl["left"]] ** 2) + torch.mean(sxy[sl["bottom"]] ** 2)
        h = sl["hole"]
        nx, ny = self.nrm_h[:, 0:1], self.nrm_h[:, 1:2]
        tx = sxx[h] * nx + sxy[h] * ny
        ty = sxy[h] * nx + syy[h] * ny
        l_hole = torch.mean(tx ** 2) + torch.mean(ty ** 2)
        r = sl["right"]
        l_right = torch.mean(sxx[r] ** 2) + torch.mean(sxy[r] ** 2)
        t = sl["top"]
        l_top = torch.mean((syy[t] - 1.0) ** 2) + torch.mean(sxy[t] ** 2)
        l_neu = l_sym + l_hole + l_right + l_top
        total = total + P.W_DIR * l_dir + P.W_NEU * l_neu
        if detail:
            parts.update(dir=float(l_dir), neu=float(l_neu), hole=float(l_hole),
                         top=float(l_top), sym=float(l_sym), right=float(l_right))
        if self.data is not None:
            xy_d, uv_d = self.data
            l_data = torch.mean((net(xy_d)[:, 0:2] - uv_d) ** 2)
            total = total + P.W_DATA * l_data
            if detail:
                parts["data"] = float(l_data)
        return total, parts


def predict(net, xy_phys, batch=8192):
    """(ux, uy, sxx, syy, sxy) from the stress HEAD, and (sxx, syy, sxy) from
    C : eps(u). Units mm and MPa."""
    xh = np.asarray(xy_phys, dtype=np.float64) / P.L_PHYS
    head, gradu = [], []
    for i in range(0, len(xh), batch):
        t = P.to_tensor(xh[i:i + batch], True)
        out = net(t)
        uh, vh = out[:, 0:1], out[:, 1:2]
        du, dv = _grad(uh, t), _grad(vh, t)
        e_xx, e_yy, g_xy = du[:, 0:1], dv[:, 1:2], du[:, 1:2] + dv[:, 0:1]
        c = [P.C1 * (e_xx + P.NU * e_yy), P.C1 * (e_yy + P.NU * e_xx), P.C2 * g_xy]
        o = out.detach().numpy()
        head.append(np.column_stack([o[:, 0] * P.U_REF, o[:, 1] * P.U_REF,
                                     o[:, 2] * P.SIG0, o[:, 3] * P.SIG0, o[:, 4] * P.SIG0]))
        gradu.append(np.column_stack([ci.detach().numpy().ravel() * P.SIG0 for ci in c]))
    return np.vstack(head), np.vstack(gradu)


def evaluate(net, ref):
    p, g = predict(net, ref["nodes"])
    res = {}
    for tag in ("fem", "ana"):
        res[f"e_u_{tag}"] = P.rel_l2(p[:, 0], ref[f"ux_{tag}"])
        res[f"e_v_{tag}"] = P.rel_l2(p[:, 1], ref[f"uy_{tag}"])
        res[f"e_syy_{tag}"] = P.rel_l2(p[:, 3], ref[f"syy_{tag}"])
        res[f"e_syy_gradu_{tag}"] = P.rel_l2(g[:, 1], ref[f"syy_{tag}"])
    x, y = ref["nodes"][:, 0], ref["nodes"][:, 1]
    hole = int(np.argmin(np.abs(x - P.R_PHYS) + np.abs(y)))
    res["scf_pinn"] = float(p[hole, 3] / P.SIG0)
    res["scf_gradu"] = float(g[hole, 1] / P.SIG0)
    # consistency of the two stress fields at the FEM nodes
    res["e_head_vs_gradu"] = P.rel_l2(p[:, 3], g[:, 1])
    return res, p
