"""Variational PINN (VPINN) core for 2D plane-stress elasticity on the quarter
plate with a circular hole.

This module is the Petrov-Galerkin counterpart of ``DEM/dem_model.py`` (Ritz)
and ``pinn_plate_hole.py`` (collocation). It reuses, unchanged, everything that
must be identical for the three studies to be comparable:

    * non-dimensionalisation, material constants read from the FEM npz,
    * network family ``dem_model.DEMNet`` (same init, same hard-BC ansatz),
    * kinematics / constitutive law ``dem_model.kinematics``,
    * optimizer schedule and budget accounting ``dem_model.train``,
    * evaluation metrics and SCF probe ``dem_model.evaluate``,
    * sparse data sampling ``dem_model.data_points``.

``dem_model.py`` in this folder is a byte-identical copy of ``DEM/dem_model.py``
(sha256 recorded in ``DEM_MODEL_SHA256``); ``self_test`` warns if it drifts.

Formulation
-----------
Find the network field uh such that, for every test function v_k in a FIXED
finite test space V_K,

    V-2 (one integration by parts, first derivatives of the network):
        R_k = int_Omega sh(uh) : eps(v_k) dA  -  int_{y=1} tbar . v_k dx

    V-1 (no integration by parts, second derivatives of the network):
        R_k = - int_Omega div(sh(uh)) . v_k dA

and minimise  L_V = (1/K) sum_k (R_k / s_k)^2,  s_k = int |grad v_k| dA ("grad",
default), int |v_k| dA ("area") or 1 ("none").

Test functions vanish only where the ansatz is essential: v_x = 0 on x = 0,
v_y = 0 on y = 0. With the "hat" family they do NOT vanish on the hole arc, the
right edge or the top edge, so V-2 contains the traction data and the natural
boundary conditions exactly as DEM does. With the "bub" family (hp-VPINN
Legendre bubbles) every test function vanishes on every element edge, the load
term disappears, and uh = 0 satisfies every equation: the strong-form trivial
solution of the PINN "pde" run comes back unless a boundary penalty is added.

Discretisation
--------------
The transfinite polar map of dem_model is reused,

    r(rho, theta) = (1 - rho) Rh(theta) + rho Rout(theta),   dA = r (Rout - Rh) drho dtheta,

and (rho, theta) is split into n_er x (2 n_et) elements, theta split at pi/4 so
the kink of Rout is always an element edge. Each element carries a Q x Q
Gauss-Legendre rule. Test-function gradients are mapped analytically through
the inverse Jacobian and stored once as dense matrices (K x Nq), so one loss
evaluation is one network pass, one first-derivative pass and four matrix-vector
products. ``Rh(theta)`` is a hook: a star-shaped hole (ellipse) only needs
``_r_hole`` and ``_dr_hole`` replaced.
"""

import math
import os
import time
import hashlib

import numpy as np
import torch

import dem_model as D

DEM_MODEL_SHA256 = "779a8666a5da9cdc586dd097f37f7bfc672da902a3c4012de0e678f1645a1497"

W_BC = 10.0     # traction penalty weight, same value as W_NAT / W_NEU elsewhere
W_DIR = 10.0
W_DATA = 10.0

FAMILIES = ("hat", "bub", "hat_bub")
FORMS = ("V1", "V2")


# ----------------------------------------------------------------------
# Geometry of the map
# ----------------------------------------------------------------------
def _r_hole(theta):
    return np.full_like(theta, D.RH)


def _dr_hole(theta):
    return np.zeros_like(theta)


def _r_out(theta):
    return D._r_outer(theta)


def _dr_out(theta):
    s, c = np.sin(theta), np.cos(theta)
    return np.where(theta <= 0.25 * np.pi, s / c ** 2, -c / s ** 2)


def _map(rho, th):
    """Physical coordinates, Jacobian determinant and inverse metric terms."""
    Rh, dRh = _r_hole(th), _dr_hole(th)
    Ro, dRo = _r_out(th), _dr_out(th)
    r = (1.0 - rho) * Rh + rho * Ro
    r_rho = Ro - Rh
    r_th = (1.0 - rho) * dRh + rho * dRo
    c, s = np.cos(th), np.sin(th)
    x_rho, x_th = r_rho * c, r_th * c - r * s
    y_rho, y_th = r_rho * s, r_th * s + r * c
    det = x_rho * y_th - x_th * y_rho                # = r * (Ro - Rh)
    rho_x, rho_y = y_th / det, -x_th / det
    th_x, th_y = -y_rho / det, x_rho / det
    return r * c, r * s, det, rho_x, rho_y, th_x, th_y


def _bubbles(p, xi):
    """Legendre bubbles B_j = P_{j+1} - P_{j-1}, j = 1..p, and derivatives."""
    from numpy.polynomial import legendre as Lg
    vals, ders = [], []
    for j in range(1, p + 1):
        c = np.zeros(j + 2)
        c[j + 1] = 1.0
        c[j - 1] -= 1.0
        vals.append(Lg.legval(xi, c))
        ders.append(Lg.legval(xi, Lg.legder(c)))
    return vals, ders


# ----------------------------------------------------------------------
# Test space
# ----------------------------------------------------------------------
def build_test_space(family="hat", n_er=9, n_et=9, p=1, Q=3, rho_power=1.0,
                     norm="grad"):
    """Element quadrature plus test-function matrices.

    Parameters
    ----------
    family : "hat" bilinear nodal functions on the (rho, theta) element grid,
             "bub" Legendre bubbles of degree 1..p per direction per element,
             "hat_bub" both (hierarchical p-enrichment of "hat").
    n_er, n_et : elements in rho, and in theta PER HALF (theta has 2 n_et).
    Q : Gauss points per direction per element. matched: 9, 9, 3 -> 1458 points,
        the same count as the DEM "matched" rule and the PINN collocation set.
    rho_power : rho nodes = linspace(0, 1)^rho_power, > 1 grades toward the hole.
    norm : "grad" divides R_k by int |grad v_k| dA, so R_k / s_k is a stress
           average and elements of any size weigh alike; "area" divides by
           int |v_k| dA, which scales like sigma / h and over-weights the small
           graded elements at the hole; "none" leaves R_k raw.
    """
    if family not in FAMILIES:
        raise ValueError(f"keluarga fungsi uji tidak dikenal: {family}")
    ne_t = 2 * n_et
    th_n = np.concatenate([np.linspace(0.0, 0.25 * np.pi, n_et + 1),
                           np.linspace(0.25 * np.pi, 0.5 * np.pi, n_et + 1)[1:]])
    rho_n = np.linspace(0.0, 1.0, n_er + 1) ** rho_power
    xi, wxi = np.polynomial.legendre.leggauss(Q)
    XI, ETA = np.meshgrid(xi, xi, indexing="ij")          # xi -> rho, eta -> theta
    WW = np.outer(wxi, wxi)
    XI, ETA, WW = XI.ravel(), ETA.ravel(), WW.ravel()
    nq_e = Q * Q
    n_el = n_er * ne_t
    Nq = n_el * nq_e

    use_hat = family in ("hat", "hat_bub")
    use_bub = family in ("bub", "hat_bub")
    n_nodes = (n_er + 1) * (ne_t + 1)

    XY = np.empty((Nq, 2))
    W = np.empty(Nq)
    # test-function matrices are assembled as sparse COO triplets: each test
    # function lives on at most four elements, so a dense K x Nq array would
    # waste memory quadratically under h-refinement
    H_r, H_c, H_v, H_x, H_y = [], [], [], [], []
    B_r, B_c, B_v, B_x, B_y = [], [], [], [], []
    if use_bub:
        n_b = n_el * p * p
        bvals_xi, bders_xi = _bubbles(p, XI)
        bvals_eta, bders_eta = _bubbles(p, ETA)

    e = 0
    for i in range(n_er):
        ra, rb = rho_n[i], rho_n[i + 1]
        hr = rb - ra
        for j in range(ne_t):
            ta, tb = th_n[j], th_n[j + 1]
            ht = tb - ta
            sl = slice(e * nq_e, (e + 1) * nq_e)
            rho = ra + 0.5 * (XI + 1.0) * hr
            th = ta + 0.5 * (ETA + 1.0) * ht
            x, y, det, rho_x, rho_y, th_x, th_y = _map(rho, th)
            XY[sl, 0], XY[sl, 1] = x, y
            W[sl] = det * WW * 0.25 * hr * ht

            if use_hat:
                for a in (0, 1):
                    sa = -1.0 if a == 0 else 1.0
                    for b in (0, 1):
                        sb = -1.0 if b == 0 else 1.0
                        Nxi = 0.5 * (1.0 + sa * XI)
                        Neta = 0.5 * (1.0 + sb * ETA)
                        N = Nxi * Neta
                        N_rho = (0.5 * sa) * Neta * (2.0 / hr)
                        N_th = Nxi * (0.5 * sb) * (2.0 / ht)
                        k = (i + a) * (ne_t + 1) + (j + b)
                        H_r.append(np.full(nq_e, k))
                        H_c.append(np.arange(sl.start, sl.stop))
                        H_v.append(N)
                        H_x.append(N_rho * rho_x + N_th * th_x)
                        H_y.append(N_rho * rho_y + N_th * th_y)
            if use_bub:
                m = 0
                for aa in range(p):
                    for bb in range(p):
                        k = e * p * p + m
                        N = bvals_xi[aa] * bvals_eta[bb]
                        N_rho = bders_xi[aa] * bvals_eta[bb] * (2.0 / hr)
                        N_th = bvals_xi[aa] * bders_eta[bb] * (2.0 / ht)
                        B_r.append(np.full(nq_e, k))
                        B_c.append(np.arange(sl.start, sl.stop))
                        B_v.append(N)
                        B_x.append(N_rho * rho_x + N_th * th_x)
                        B_y.append(N_rho * rho_y + N_th * th_y)
                        m += 1
            e += 1

    # load vector of the v_y test functions on the top edge (rho = 1, theta in
    # [pi/4, pi/2]); x = cot(theta), |dx/dtheta| = 1 / sin^2(theta). Bubbles
    # vanish there. Integrated with a richer 1D rule than the domain.
    b_top = np.zeros(n_nodes)
    if use_hat:
        xe, we = np.polynomial.legendre.leggauss(Q + 4)
        for j in range(n_et, ne_t):
            ta, tb = th_n[j], th_n[j + 1]
            ht = tb - ta
            th = ta + 0.5 * (xe + 1.0) * ht
            jac = 1.0 / np.sin(th) ** 2
            for b in (0, 1):
                sb = -1.0 if b == 0 else 1.0
                N = 0.5 * (1.0 + sb * xe)
                k = n_er * (ne_t + 1) + (j + b)
                b_top[k] += np.sum(N * jac * we) * 0.5 * ht

    import scipy.sparse as sp

    def _coo(r, c, v, nrow):
        return sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                             shape=(nrow, Nq)).tocsr()

    if use_hat:
        Hv, Hx, Hy = (_coo(H_r, H_c, vv, n_nodes) for vv in (H_v, H_x, H_y))
    if use_bub:
        Bv, Bx, By = (_coo(B_r, B_c, vv, n_b) for vv in (B_v, B_x, B_y))

    # assemble the two components
    rows_u, rows_v = [], []          # (value, dx, dy, load, on_outer, on_hole, tag)
    if use_hat:
        jj = np.arange(n_nodes) % (ne_t + 1)
        ii = np.arange(n_nodes) // (ne_t + 1)
        u_ok = jj != ne_t            # v_x = 0 on theta = pi/2  (x = 0)
        v_ok = jj != 0               # v_y = 0 on theta = 0     (y = 0)
        hat_outer = ii == n_er
        hat_hole = ii == 0
    Ku_parts, Kv_parts = [], []
    if use_hat:
        Ku_parts.append((Hv[u_ok], Hx[u_ok], Hy[u_ok], np.zeros(u_ok.sum()),
                         hat_outer[u_ok], hat_hole[u_ok]))
        Kv_parts.append((Hv[v_ok], Hx[v_ok], Hy[v_ok], b_top[v_ok],
                         hat_outer[v_ok], hat_hole[v_ok]))
    if use_bub:
        z = np.zeros(n_b, dtype=bool)
        Ku_parts.append((Bv, Bx, By, np.zeros(n_b), z, z))
        Kv_parts.append((Bv, Bx, By, np.zeros(n_b), z, z))

    def cat(parts, idx):
        if idx <= 2:
            return sp.vstack([pp[idx] for pp in parts]).tocsr()
        return np.concatenate([pp[idx] for pp in parts], axis=0)

    def _to_sparse_t(M):
        M = M.tocoo()
        idx = np.vstack([M.row, M.col]).astype(np.int64)
        return torch.sparse_coo_tensor(torch.from_numpy(idx),
                                       torch.as_tensor(M.data, dtype=D.DTYPE),
                                       size=M.shape, device=D.DEVICE,
                                       check_invariants=False).coalesce()

    ts = dict(family=family, n_er=n_er, n_et=n_et, p=p, Q=Q,
              rho_power=rho_power, norm=norm, n_q=Nq)
    area_w = W
    for tag, parts in (("u", Ku_parts), ("v", Kv_parts)):
        V, Gx, Gy = cat(parts, 0), cat(parts, 1), cat(parts, 2)
        load, outer, hole = cat(parts, 3), cat(parts, 4), cat(parts, 5)
        Wd = sp.diags(area_w)
        if norm == "area":          # int |v| dA   -> R/s scales like sigma / h
            s = abs(V) @ area_w
        elif norm == "grad":        # int |grad v| dA -> R/s scales like sigma
            s = (Gx.multiply(Gx) + Gy.multiply(Gy)).sqrt() @ area_w
        elif norm == "none":
            s = np.ones(V.shape[0])
        else:
            raise ValueError(f"normalisasi tidak dikenal: {norm}")
        ts[f"V_{tag}"] = _to_sparse_t(V @ Wd)                # weighted values
        ts[f"Gx_{tag}"] = _to_sparse_t(Gx @ Wd)              # weighted gradients
        ts[f"Gy_{tag}"] = _to_sparse_t(Gy @ Wd)
        ts[f"b_{tag}"] = D._to_t(load).unsqueeze(1)
        ts[f"s_{tag}"] = D._to_t(s).unsqueeze(1)
        ts[f"outer_{tag}"] = outer
        ts[f"hole_{tag}"] = hole
        ts[f"K_{tag}"] = V.shape[0]
    ts["K"] = ts["K_u"] + ts["K_v"]
    ts["xy_q"] = D._to_t(XY, True)
    ts["w_q"] = D._to_t(W).unsqueeze(1)
    ts["xy_q_np"], ts["w_q_np"] = XY, W
    return ts


# ----------------------------------------------------------------------
# Residuals
# ----------------------------------------------------------------------
def div_sigma(net, xy):
    _, _, s_xx, s_yy, s_xy = D.stresses(net, xy)
    d_xx = D._grad(s_xx, xy)
    d_xy = D._grad(s_xy, xy)
    d_yy = D._grad(s_yy, xy)
    return d_xx[:, 0:1] + d_xy[:, 1:2], d_xy[:, 0:1] + d_yy[:, 1:2]


def weak_residual(net, ts, form="V2"):
    """Normalised residual vectors (R_u, R_v), shapes (K_u, 1) and (K_v, 1)."""
    xy = ts["xy_q"]
    if form == "V2":
        _, _, s_xx, s_yy, s_xy = D.stresses(net, xy)
        mm = torch.sparse.mm
        Ru = mm(ts["Gx_u"], s_xx) + mm(ts["Gy_u"], s_xy)
        Rv = mm(ts["Gx_v"], s_xy) + mm(ts["Gy_v"], s_yy) - ts["b_v"]
    elif form == "V1":
        r1, r2 = div_sigma(net, xy)
        Ru = -torch.sparse.mm(ts["V_u"], r1)
        Rv = -torch.sparse.mm(ts["V_v"], r2)
    else:
        raise ValueError(form)
    return Ru / ts["s_u"], Rv / ts["s_v"]


def weak_loss(net, ts, form="V2"):
    Ru, Rv = weak_residual(net, ts, form)
    return (torch.sum(Ru ** 2) + torch.sum(Rv ** 2)) / ts["K"]


# ----------------------------------------------------------------------
# Objective, compatible with dem_model.train
# ----------------------------------------------------------------------
class VObjective:
    """Weak residual plus the optional penalty terms of the ablation.

    bc : None, "natural" (traction-free hole arc and right edge, the DEM
         energy_bc set) or "full" (the PINN L_bc traction set: symmetry shear,
         hole arc, right edge, loaded top edge).
    soft_dirichlet : penalty on ux(0, y) and uy(x, 0), needed with hard_bc=False.
    data : (xy, uv) non-dimensional displacement observations.
    """

    def __init__(self, ts, form="V2", bc=None, soft_dirichlet=False, data=None,
                 n_edge=120, w_bc=None, w_dir=None, w_data=None):
        self.ts = ts
        self.form = form
        self.bc = bc
        self.soft_dirichlet = soft_dirichlet
        self.w_bc = W_BC if w_bc is None else float(w_bc)
        self.w_dir = W_DIR if w_dir is None else float(w_dir)
        self.w_data = W_DATA if w_data is None else float(w_data)
        self.bq = D.make_quadrature(4, 4, n_edge)          # boundary rules only
        self.data = None
        if data is not None:
            self.data = (D._to_t(data[0]), D._to_t(data[1]))
        self.n_calls = 0

    def set_points(self, q_new):      # kept for signature compatibility
        raise NotImplementedError("VPINN tidak memakai resampling titik")

    def _traction(self, net, which):
        q = self.bq
        _, _, sxx_h, syy_h, sxy_h = D.stresses(net, q["xy_hole"])
        nx, ny = q["n_hole"][:, 0:1], q["n_hole"][:, 1:2]
        tx = sxx_h * nx + sxy_h * ny
        ty = sxy_h * nx + syy_h * ny
        l_hole = torch.mean(tx ** 2) + torch.mean(ty ** 2)
        _, _, sxx_r, _, sxy_r = D.stresses(net, q["xy_right"])
        l_right = torch.mean(sxx_r ** 2) + torch.mean(sxy_r ** 2)
        parts = dict(hole=l_hole, right=l_right)
        total = l_hole + l_right
        if which == "full":
            _, _, _, syy_t, sxy_t = D.stresses(net, q["xy_top"])
            l_top = torch.mean((syy_t - 1.0) ** 2) + torch.mean(sxy_t ** 2)
            _, _, _, _, sxy_l = D.stresses(net, q["xy_left"])
            _, _, _, _, sxy_b = D.stresses(net, q["xy_bot"])
            l_sym = torch.mean(sxy_l ** 2) + torch.mean(sxy_b ** 2)
            parts.update(top=l_top, sym=l_sym)
            total = total + l_top + l_sym
        return total, parts

    def __call__(self, net, detail=False):
        self.n_calls += 1
        lw = weak_loss(net, self.ts, self.form)
        total = lw
        parts = {"weak": float(lw.detach())} if detail else {}
        if self.bc is not None:
            l_bc, pb = self._traction(net, self.bc)
            total = total + self.w_bc * l_bc
            if detail:
                parts["bc"] = float(l_bc.detach())
                parts.update({k: float(v.detach()) for k, v in pb.items()})
        if self.soft_dirichlet:
            q = self.bq
            u_l = net(q["xy_left"])[:, 0:1]
            v_b = net(q["xy_bot"])[:, 1:2]
            l_dir = torch.mean(u_l ** 2) + torch.mean(v_b ** 2)
            total = total + self.w_dir * l_dir
            if detail:
                parts["dir"] = float(l_dir.detach())
        if self.data is not None:
            xy_d, uv_d = self.data
            l_data = torch.mean((net(xy_d) - uv_d) ** 2)
            total = total + self.w_data * l_data
            if detail:
                parts["data"] = float(l_data.detach())
        return total, parts


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------
_CACHE = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def diagnostics(net, cfg, form="V2"):
    """Post-training probes on the trained network, no retraining.

    gap_test  L_V on the h/2 test space (same Q) minus L_V on the training space.
              A net that satisfies its K equations but carries modes orthogonal
              to V_K shows up here (Petrov-Galerkin inf-sup failure).
    gap_quad  L_V on the training test space with 3Q Gauss points minus L_V on
              the training rule. The VPINN analogue of the DEM quadrature gap.
    Pi_cross  total potential energy on the DEM 81 x 81 rule. With hard Dirichlet
              it is bounded below by the true constrained minimum.
    res_strong_cross  area-mean of |div sigma|^2 on the DEM 40 x 40 rule.
    trac_hole_rms     rms traction on the hole arc (should be 0).
    dir_max   max |ux(0, y)|, |uy(x, 0)|.
    """
    base = dict(family=cfg["family"], n_er=cfg["n_er"], n_et=cfg["n_et"],
                p=cfg["p"], Q=cfg["Q"], rho_power=cfg["rho_power"], norm=cfg["norm"])
    out = {}
    ts0 = _cached(("ts",) + tuple(sorted(base.items())), lambda: build_test_space(**base))
    L0 = float(weak_loss(net, ts0, form).detach())
    bh = dict(base, n_er=2 * base["n_er"], n_et=2 * base["n_et"])
    tsh = _cached(("ts",) + tuple(sorted(bh.items())), lambda: build_test_space(**bh))
    bq = dict(base, Q=3 * base["Q"])
    tsq = _cached(("ts",) + tuple(sorted(bq.items())), lambda: build_test_space(**bq))
    Lh = float(weak_loss(net, tsh, form).detach())
    Lq = float(weak_loss(net, tsq, form).detach())
    out.update(L_V_train=L0, L_V_h2=Lh, L_V_Q3=Lq, gap_test=Lh - L0, gap_quad=Lq - L0)

    q81 = _cached("q81", lambda: D.make_quadrature(81, 81, 250))
    Pi, _, _ = D.Objective(q81).energy(net)
    out["Pi_cross"] = float(Pi.detach())

    q40 = _cached("q40", lambda: D.make_quadrature(40, 40, 200))
    r1, r2 = div_sigma(net, q40["xy_dom"])
    area = float(torch.sum(q40["w_dom"]))
    out["res_strong_cross"] = float(torch.sum((r1 ** 2 + r2 ** 2) * q40["w_dom"]).detach()) / area
    # weak residual of the V-2 form, hat family, matched grid: common yardstick
    tsc = _cached("ts_common", lambda: build_test_space("hat", 18, 18, 1, 3))
    out["res_weak_cross"] = float(weak_loss(net, tsc, "V2").detach())

    _, _, sxx, syy, sxy = D.stresses(net, q40["xy_hole"])
    nx, ny = q40["n_hole"][:, 0:1], q40["n_hole"][:, 1:2]
    tx, ty = sxx * nx + sxy * ny, sxy * nx + syy * ny
    out["trac_hole_rms"] = float(torch.sqrt(torch.mean(tx ** 2 + ty ** 2)).detach())
    u_l = net(q40["xy_left"])[:, 0]
    v_b = net(q40["xy_bot"])[:, 1]
    out["dir_max"] = float(torch.max(torch.cat([u_l.abs(), v_b.abs()])).detach())
    return out


# ----------------------------------------------------------------------
# Reference fields for verification
# ----------------------------------------------------------------------
class KirschField(torch.nn.Module):
    """Exact Kirsch displacement, uniaxial load along y, plane stress, in the
    non-dimensional units of this study (E = sigma0 = 1, lengths / L).

    Satisfies equilibrium, traction-free hole and symmetry exactly; misses the
    finite outer boundary (infinite-plate solution).
    """
    hard_bc = False

    def forward(self, xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        r = torch.sqrt(x ** 2 + y ** 2)
        th = torch.atan2(y, x)
        a = D.RH
        nu = D.NU
        mu = 1.0 / (2.0 * (1.0 + nu))
        kap = (3.0 - nu) / (1.0 + nu)
        c2, s2 = torch.cos(2 * th), torch.sin(2 * th)
        f = 1.0 / (4.0 * mu)
        ur = f * (r * (0.5 * (kap - 1.0) - c2) + a ** 2 / r * (1.0 - (1.0 + kap) * c2)
                  + a ** 4 / r ** 3 * c2)
        ut = -f * ((1.0 - kap) * a ** 2 / r - r - a ** 4 / r ** 3) * s2
        c, s = torch.cos(th), torch.sin(th)
        return torch.cat([ur * c - ut * s, ur * s + ut * c], dim=1)


class UniaxialField(torch.nn.Module):
    """uh = -nu x, vh = y: sigma_yy = 1 everywhere. Satisfies equilibrium, the
    top load and the traction-free right edge; violates the hole arc."""
    hard_bc = False

    def forward(self, xy):
        return torch.cat([-D.NU * xy[:, 0:1], xy[:, 1:2]], dim=1)


class ZeroField(torch.nn.Module):
    hard_bc = True

    def forward(self, xy):
        return 0.0 * xy


def load_net(pt_path, json_path):
    import json
    meta = json.load(open(json_path))
    net = D.DEMNet(meta["layers"], meta["neurons"], seed=0, hard_bc=True,
                   act=meta.get("act", "tanh"))
    net.load_state_dict(torch.load(pt_path, map_location=D.DEVICE))
    return net, meta


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
def self_test(verbose=True):
    """Checks with known answers. Returns a dict and prints PASS / FAIL lines."""
    here = os.path.dirname(os.path.abspath(__file__))
    res = {}
    lines = []

    def log(s):
        lines.append(s)
        if verbose:
            print(s, flush=True)

    sha = hashlib.sha256(open(os.path.join(here, "dem_model.py"), "rb").read()).hexdigest()
    log(f"[0] dem_model.py sha256 cocok dengan DEM: {sha == DEM_MODEL_SHA256}")
    res["sha_ok"] = sha == DEM_MODEL_SHA256

    # 1. quadrature probes on the element rule
    area_exact = 1.0 - 0.25 * np.pi * D.RH ** 2
    I_exact = 2.0 / 3.0 - np.pi * D.RH ** 4 / 8.0
    log("[1] kuadratur elemen: galat relatif luas dan I_r2")
    for Q in (2, 3, 5, 9):
        ts = build_test_space("hat", 9, 9, 1, Q)
        W, XY = ts["w_q_np"], ts["xy_q_np"]
        ea = abs(W.sum() - area_exact) / area_exact
        eI = abs(np.sum((XY ** 2).sum(1) * W) - I_exact) / I_exact
        log(f"    Q={Q}  Nq={ts['n_q']:5d}  err_area={ea:.3e}  err_I_r2={eI:.3e}")
        res[f"quad_Q{Q}"] = (ea, eI)

    # 2. partition of unity of the hat family (all nodes, before Dirichlet removal)
    ts = build_test_space("hat", 9, 9, 1, 3, rho_power=2.0)
    log(f"[2] ruang uji matched (rho_power 2, norm grad): Nq={ts['n_q']}  K_u={ts['K_u']}  K_v={ts['K_v']}  K={ts['K']}")
    log(f"    beban sisi atas: sum b_v = {float(ts['b_v'].sum()):.15f} (eksak 1)")
    res["load_sum"] = float(ts["b_v"].sum())

    # 3. trivial solution
    for fam in ("hat", "bub"):
        tsf = build_test_space(fam, 9, 9, 1, 3)
        Ru, Rv = weak_residual(ZeroField(), tsf, "V2")
        mx = float(torch.max(torch.cat([Ru.abs().ravel(), Rv.abs().ravel()])))
        L = float(weak_loss(ZeroField(), tsf, "V2"))
        log(f"[3] u = 0, keluarga {fam:4s}: max|R_k| = {mx:.3e}  L_V = {L:.3e}")
        res[f"trivial_{fam}"] = L

    # 4. Kirsch: zero residual for every test function that is zero on the
    #    outer boundary; uniaxial: zero for every one that is zero on the hole.
    log("[4] medan eksak (V-2, residual TIDAK dinormalisasi, max |R_k|)")
    for Q in (3, 5, 9):
        tsk = build_test_space("hat_bub", 9, 9, 2, Q, norm="none")
        for name, fld, mask_key in (("Kirsch  ", KirschField(), "outer"),
                                    ("uniaksial", UniaxialField(), "hole")):
            Ru, Rv = weak_residual(fld, tsk, "V2")
            Ru, Rv = Ru.detach().numpy().ravel(), Rv.detach().numpy().ravel()
            mu_, mv_ = tsk[f"{mask_key}_u"], tsk[f"{mask_key}_v"]
            keep = np.concatenate([Ru[~mu_], Rv[~mv_]])
            excl = np.concatenate([Ru[mu_], Rv[mv_]])
            log(f"    Q={Q} {name}: bebas batas {np.max(np.abs(keep)):.3e} "
                f"(n={keep.size})   menyentuh batas {np.max(np.abs(excl)):.3e} (n={excl.size})")
            res[f"{name.strip()}_Q{Q}"] = (float(np.max(np.abs(keep))), float(np.max(np.abs(excl))))
    # consistency error of the element rule on the exact Kirsch field, in the
    # normalised units the loss actually sees (stress average), uniform vs graded
    log("[4b] Kirsch, residual ternormalisasi (norm grad), fungsi uji bebas batas luar")
    for rp, Q in ((1.0, 3), (2.0, 3), (1.0, 5), (2.0, 5)):
        tsn = build_test_space("hat", 9, 9, 1, Q, rho_power=rp, norm="grad")
        Ru, Rv = weak_residual(KirschField(), tsn, "V2")
        Ru, Rv = Ru.detach().numpy().ravel(), Rv.detach().numpy().ravel()
        keep = np.concatenate([Ru[~tsn["outer_u"]], Rv[~tsn["outer_v"]]])
        log(f"    rho_power={rp} Q={Q} Nq={tsn['n_q']:5d}: max {np.max(np.abs(keep)):.3e}  "
            f"rms {np.sqrt(np.mean(keep ** 2)):.3e}")
        res[f"kirsch_norm_rp{rp}_Q{Q}"] = float(np.max(np.abs(keep)))
    # V-1 on Kirsch: div sigma = 0 pointwise, so every R_k must vanish
    tsk = build_test_space("hat", 9, 9, 1, 3, norm="none")
    Ru, Rv = weak_residual(KirschField(), tsk, "V1")
    m1 = float(torch.max(torch.cat([Ru.abs().ravel(), Rv.abs().ravel()])).detach())
    log(f"    V-1 Kirsch, semua fungsi uji: max|R_k| = {m1:.3e}")
    res["kirsch_V1"] = m1

    # 5. trained DEM network against a random network
    pt = os.path.join(here, "figures_dem", "dem_net.pt")
    js = os.path.join(here, "figures_dem", "dem_net.json")
    if os.path.exists(pt):
        net, meta = load_net(pt, js)
        rnd = D.DEMNet(meta["layers"], meta["neurons"], seed=0, hard_bc=True)
        for tag, n in (("DEM terlatih", net), ("acak      ", rnd)):
            L = float(weak_loss(n, ts, "V2").detach())
            L1 = float(weak_loss(n, ts, "V1").detach())
            log(f"[5] {tag} (5x64): L_V V-2 = {L:.3e}   L_V V-1 = {L1:.3e}")
            res[f"net_{tag.strip()}"] = (L, L1)
    return res, lines


if __name__ == "__main__":
    D.load_reference()
    self_test()
