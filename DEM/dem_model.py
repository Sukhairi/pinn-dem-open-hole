"""Deep Energy Method (DEM) core for 2D plane-stress elasticity on the quarter
plate with a circular hole.

This module is the DEM counterpart of ``pinn_plate_hole.py`` and deliberately
mirrors its conventions so that the two ablation studies are comparable:

    * identical non-dimensionalisation,
    * identical network family (tanh MLP, Xavier init from a seeded generator),
    * identical hard boundary-condition ansatz ``uh = xh * N_u``, ``vh = yh * N_v``,
    * identical optimizer schedule and budget accounting,
    * identical evaluation metrics against the FEM / Kirsch reference.

Formulation
-----------
Total potential energy of the quarter plate, in non-dimensional form,

    Pi(u) = U_int(u) - W_ext(u)

    U_int = integral_Omega 1/2 * (sh : eh) dOmega
    W_ext = integral_{y=1} sh_yy^bar * vh dGamma,   sh_yy^bar = 1

Natural boundary conditions (traction-free hole arc and right edge, prescribed
traction on the top edge) are variationally implied by Pi, so they are NOT
penalised in the baseline. The Dirichlet symmetry conditions ux(0, y) = 0 and
uy(x, 0) = 0 are essential and are enforced either exactly by the distance
ansatz (hard_bc=True) or weakly by a quadratic penalty (hard_bc=False).

Quadrature
----------
The previous version sampled a tensor-product Gauss grid on [0, 1]^2 and simply
discarded points with r < RH. Cells cut by the hole kept their full weight, so
the discrete energy carried a first-order geometric error concentrated exactly
where the stress concentration lives. This module instead uses an exact
transfinite polar map of the quarter annulus-like region:

    r(rho, theta) = (1 - rho) * RH + rho * Rout(theta),   rho in [0, 1]
    Rout(theta)   = 1 / cos(theta)  for theta <= pi/4
                  = 1 / sin(theta)  for theta >  pi/4

Every point of the domain lies on exactly one ray from the origin between the
hole arc and the square boundary, so the map is a bijection onto the domain and

    dA = r * (Rout(theta) - RH) * drho * dtheta

is the exact Jacobian. Gauss-Legendre nodes are used in rho and in theta, with
theta split at pi/4 so that the kink of Rout never falls inside a panel. The
resulting rule integrates the domain area to machine precision.
"""

import math
import time

import numpy as np
import torch

DEVICE = torch.device("cpu")
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)


def configure_backend(device="cpu", dtype="float64"):
    """Rebind the global tensor device and dtype.

    Every tensor in this module is built through ``_to_t`` or by a module
    created after ``torch.set_default_dtype``, so rebinding these two globals
    is enough to move the whole computation. Call it BEFORE building the
    quadrature or the network; moving them afterwards is not supported.

    Quadrature nodes and weights are always computed in float64 on the host
    and only cast on transfer, so a float32 run still integrates an exactly
    computed rule rather than a rule that was itself built in single
    precision.
    """
    global DEVICE, DTYPE
    DTYPE = {"float64": torch.float64, "float32": torch.float32,
             "double": torch.float64, "float": torch.float32}[str(dtype)]
    DEVICE = torch.device(device)
    torch.set_default_dtype(DTYPE)
    return DEVICE, DTYPE

# ----------------------------------------------------------------------
# Problem constants (physical)
# ----------------------------------------------------------------------
# These are only defaults. reference_plate_hole.npz stores the material and
# geometry actually used by the FEM run, and load_reference() overwrites the
# values below with them. Do not hardcode material properties here: the shipped
# reference was generated with E = 71000 MPa and nu = 0.33, while
# pinn_plate_hole.py assumes E = 200000 MPa and nu = 0.30. That mismatch scales
# every predicted displacement by E_assumed / E_reference = 2.817 and is the
# sole reason the PINN ablation reports a displacement error floor near 65 %.
R_PHYS = 1.0
L_PHYS = 6.0
E_PHYS = 71000.0
NU = 0.33
SIG0 = 60.0

RH = R_PHYS / L_PHYS
U_REF = SIG0 * L_PHYS / E_PHYS
C1 = 1.0 / (1.0 - NU ** 2)
C2 = 1.0 / (2.0 * (1.0 + NU))


def configure(E=None, nu=None, sigma0=None, R=None, L=None, verbose=False):
    """Rebind the material / geometry constants and every derived quantity.

    Called automatically by load_reference() so that the DEM model, the
    non-dimensionalisation and the error metrics always use the same material
    as the FEM reference they are scored against.
    """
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
        print(f"[dem_model] E={E_PHYS:.6g} MPa  nu={NU:.4g}  sigma0={SIG0:.6g} MPa  "
              f"R={R_PHYS:.6g}  L={L_PHYS:.6g}  ->  RH={RH:.6g}  U_REF={U_REF:.6e}")

# penalty weights, fixed across the whole ablation
W_NAT = 10.0    # weak enforcement of the natural (traction) boundary conditions
W_DIR = 10.0    # weak enforcement of the Dirichlet symmetry conditions
W_DATA = 10.0   # sparse displacement observations


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
# Activation axis. The smoothness class is the whole point of this axis.
#
# The strong form needs div(sigma), hence SECOND derivatives of the network with
# respect to the coordinates. The energy form needs only the strains, hence
# FIRST derivatives. So the admissible set differs, and ReLU is the test case:
# its second derivative vanishes almost everywhere, so div(sigma) == 0
# identically and the strong-form residual loses its meaning, while on DEM the
# same network gives piecewise-constant strain, which is exactly the P1 finite
# element space with a learned partition.
#
# "class" below is the smoothness of the activation itself, not of the network.
ACTIVATIONS = {
    "tanh":          dict(cls="C-inf", w0=1.0,  bias=0.0),
    "sin":           dict(cls="C-inf", w0=1.0,  bias=0.0),
    "siren":         dict(cls="C-inf", w0=30.0, bias=0.0),
    "gelu":          dict(cls="C-inf", w0=1.0,  bias=0.0),
    "silu":          dict(cls="C-inf", w0=1.0,  bias=0.0),
    "softplus":      dict(cls="C-inf", w0=1.0,  bias=0.0),
    "relu":          dict(cls="C0",    w0=1.0,  bias=0.01),
    "relu2":         dict(cls="C1",    w0=1.0,  bias=0.01),
    "adaptive_tanh": dict(cls="C-inf", w0=1.0,  bias=0.0),
}


class DEMNet(torch.nn.Module):
    """Fully connected network, inputs mapped to [-1, 1].

    ``n_layers`` counts hidden layers, so the parameter count matches
    ``pinn_plate_hole.MLP`` for the same (n_layers, n_neurons) pair. That match
    holds for every activation except ``adaptive_tanh``, which adds two trained
    scalars per hidden layer.

    ``act`` selects from ACTIVATIONS. The default "tanh" reproduces the original
    network bit for bit: the seeded generator draws only the weights, and the
    per-variant branches below are inert for "tanh".
    """

    def __init__(self, n_layers, n_neurons, seed=0, hard_bc=True, act="tanh"):
        super().__init__()
        if act not in ACTIVATIONS:
            raise ValueError(f"aktivasi '{act}' tidak dikenal; "
                             f"pilihan: {sorted(ACTIVATIONS)}")
        self.hard_bc = hard_bc
        self.act = act
        spec = ACTIVATIONS[act]
        self.w0 = spec["w0"]
        g = torch.Generator().manual_seed(seed)
        dims = [2] + [n_neurons] * n_layers + [2]
        layers = []
        for i in range(len(dims) - 1):
            lin = torch.nn.Linear(dims[i], dims[i + 1])
            if act == "siren":
                # SIREN init: the first layer spans the input range at frequency
                # w0, the hidden layers are scaled by 1/w0 so that pre-activations
                # keep unit variance. Xavier with w0=30 would saturate instantly.
                fan_in = dims[i]
                bound = (1.0 / fan_in if i == 0
                         else math.sqrt(6.0 / fan_in) / self.w0)
            else:
                bound = math.sqrt(6.0 / (dims[i] + dims[i + 1]))
            with torch.no_grad():
                lin.weight.uniform_(-bound, bound, generator=g)
                # a small positive bias keeps ReLU units alive at init; zero
                # bias plus the hard-BC factor xy kills a large fraction of them
                lin.bias.fill_(spec["bias"])
            layers.append(lin)
        self.layers = torch.nn.ModuleList(layers)
        if act == "adaptive_tanh":
            # Jagtap-style adaptive activation: a * tanh(b * x), one (a, b) pair
            # per hidden layer, both trained alongside the weights.
            self.act_a = torch.nn.Parameter(torch.ones(n_layers))
            self.act_b = torch.nn.Parameter(torch.ones(n_layers))
        self.to(DEVICE)

    def _activate(self, h, k):
        a = self.act
        if a == "tanh":
            return torch.tanh(h)
        if a in ("sin", "siren"):
            return torch.sin(self.w0 * h)
        if a == "gelu":
            return torch.nn.functional.gelu(h)
        if a == "silu":
            return torch.nn.functional.silu(h)
        if a == "softplus":
            return torch.nn.functional.softplus(h)
        if a == "relu":
            return torch.relu(h)
        if a == "relu2":
            return torch.relu(h) ** 2
        if a == "adaptive_tanh":
            return self.act_a[k] * torch.tanh(self.act_b[k] * h)
        raise AssertionError(a)

    def forward(self, xy):
        h = 2.0 * xy - 1.0
        for k, lin in enumerate(self.layers[:-1]):
            h = self._activate(lin(h), k)
        out = self.layers[-1](h)
        if self.hard_bc:
            out = out * xy
        return out


# ----------------------------------------------------------------------
# Kinematics / kinetics
# ----------------------------------------------------------------------
def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True)[0]


def kinematics(net, xy):
    """Return (uh, vh, e_xx, e_yy, g_xy, s_xx, s_yy, s_xy) at xy (requires_grad)."""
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
    return uh, vh, e_xx, e_yy, g_xy, s_xx, s_yy, s_xy


def stresses(net, xy):
    """Signature-compatible with pinn_plate_hole.stresses."""
    uh, vh, _, _, _, s_xx, s_yy, s_xy = kinematics(net, xy)
    return uh, vh, s_xx, s_yy, s_xy


# ----------------------------------------------------------------------
# Quadrature
# ----------------------------------------------------------------------
def _gl(a, b, n):
    xi, wi = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    return half * xi + mid, half * wi


def _r_outer(theta):
    """Radius of the boundary of [0, 1]^2 along the ray at angle theta."""
    return np.where(theta <= 0.25 * np.pi, 1.0 / np.cos(theta), 1.0 / np.sin(theta))


def _to_t(a, requires_grad=False):
    t = torch.tensor(np.ascontiguousarray(np.asarray(a, dtype=np.float64)),
                     dtype=DTYPE, device=DEVICE)
    if requires_grad:
        t.requires_grad_(True)
    return t


def make_quadrature(n_rho=40, n_theta=40, n_edge=200):
    """Exact transfinite polar quadrature for the domain plus boundary rules.

    Returns a dict of tensors. Domain points carry ``requires_grad`` because the
    energy density needs their gradients.
    """
    # ---- domain -------------------------------------------------------
    rho, w_rho = _gl(0.0, 1.0, n_rho)
    xs, ws = [], []
    for a, b in ((0.0, 0.25 * np.pi), (0.25 * np.pi, 0.5 * np.pi)):
        th, w_th = _gl(a, b, n_theta)
        TH, RHO = np.meshgrid(th, rho, indexing="ij")
        WTH, WRHO = np.meshgrid(w_th, w_rho, indexing="ij")
        Rout = _r_outer(TH)
        r = (1.0 - RHO) * RH + RHO * Rout
        jac = r * (Rout - RH)
        xs.append(np.column_stack([(r * np.cos(TH)).ravel(), (r * np.sin(TH)).ravel()]))
        ws.append((jac * WTH * WRHO).ravel())
    xy_dom = np.vstack(xs)
    w_dom = np.concatenate(ws)

    # ---- top edge y = 1, outward normal +y, prescribed sh_yy = 1 ------
    xt, wt = _gl(0.0, 1.0, n_edge)
    xy_top = np.column_stack([xt, np.ones_like(xt)])

    # ---- right edge x = 1, outward normal +x, traction free ----------
    yr, wr = _gl(0.0, 1.0, n_edge)
    xy_right = np.column_stack([np.ones_like(yr), yr])

    # ---- hole arc r = RH, outward normal points into the hole --------
    tha, wa = _gl(0.0, 0.5 * np.pi, n_edge)
    xy_hole = np.column_stack([RH * np.cos(tha), RH * np.sin(tha)])
    n_hole = np.column_stack([-np.cos(tha), -np.sin(tha)])
    w_hole = wa * RH                       # arc length element

    # ---- symmetry edges, used only by the soft-Dirichlet variant -----
    sl, wsl = _gl(RH, 1.0, n_edge)
    xy_left = np.column_stack([np.zeros_like(sl), sl])
    xy_bot = np.column_stack([sl, np.zeros_like(sl)])

    return dict(
        xy_dom=_to_t(xy_dom, True), w_dom=_to_t(w_dom).unsqueeze(1),
        xy_top=_to_t(xy_top, True), w_top=_to_t(wt).unsqueeze(1),
        xy_right=_to_t(xy_right, True), w_right=_to_t(wr).unsqueeze(1),
        xy_hole=_to_t(xy_hole, True), w_hole=_to_t(w_hole).unsqueeze(1),
        n_hole=_to_t(n_hole),
        xy_left=_to_t(xy_left, True), w_left=_to_t(wsl).unsqueeze(1),
        xy_bot=_to_t(xy_bot, True), w_bot=_to_t(wsl).unsqueeze(1),
        n_rho=n_rho, n_theta=n_theta, n_edge=n_edge,
        n_dom=len(xy_dom),
    )


# ----------------------------------------------------------------------
# Monte-Carlo point sets for the collocation-distribution ablation
# ----------------------------------------------------------------------
# The energy functional is an INTEGRAL, not an averaged residual. That is the
# whole difference from PINN collocation, and it has a hard consequence: a point
# set drawn from a non-uniform density p(x) integrates correctly only if each
# sample carries the importance weight
#
#     w_i = 1 / (N p(x_i))        so that   sum_i f(x_i) w_i  ->  integral f dA
#
# Scattering points more densely near the hole and then giving them equal
# weights, by analogy with PINN collocation, silently replaces Pi with a
# different functional whose minimiser is not the elasticity solution. The
# scheme "clustered_naive" does exactly that, deliberately, so the size of the
# bias can be measured rather than argued about.
#
# All schemes reuse the transfinite polar map of make_quadrature, so rho = 0 is
# the hole arc and rho = 1 the outer square boundary. Boundary rules stay
# Gauss-Legendre in every scheme, which isolates the domain point set as the
# only variable.

POINT_SCHEMES = ("gauss", "uniform_random", "clustered", "clustered_naive",
                 "hotspot", "mixed", "uniform_resampled", "mixed_resampled")

# schemes whose point set is redrawn during training
RESAMPLED = {"uniform_resampled": "uniform_random",
             "mixed_resampled": "mixed"}


def _rho_theta_of(x, y):
    """Inverse of the transfinite map: physical point -> (rho, theta, Jacobian)."""
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    Rout = _r_outer(th)
    rho = (r - RH) / (Rout - RH)
    jac = r * (Rout - RH)
    return rho, th, jac


def _sample_uniform_area(n, rng):
    """Uniform over the domain by rejection on the unit square."""
    out, got = [], 0
    while got < n:
        c = rng.random((max(4 * (n - got), 64), 2))
        c = c[np.hypot(c[:, 0], c[:, 1]) >= RH]
        out.append(c)
        got += len(c)
    return np.concatenate(out)[:n]


def _sample_clustered(n, rng, a=2.0, beta=0.2):
    """Denser near the hole, with a density bounded away from zero.

    rho ~ q(rho) = beta + (1 - beta) (a+1) (1-rho)^a on [0, 1], theta uniform.
    The uniform floor beta matters. A pure (1-rho)^a density vanishes at the
    outer boundary, so the importance weight 1/p diverges there and the
    estimator, though unbiased, has ruinous variance. Keeping q bounded below
    makes this a fair test of "put more points near the hole" instead of a test
    of a badly chosen proposal density.
    """
    n_u = int(rng.binomial(n, beta))
    rho = np.empty(n)
    rho[:n_u] = rng.random(n_u)
    u = rng.random(n - n_u)
    rho[n_u:] = 1.0 - (1.0 - u) ** (1.0 / (a + 1.0))
    th = rng.random(n) * (0.5 * np.pi)
    Rout = _r_outer(th)
    r = (1.0 - rho) * RH + rho * Rout
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def _sample_hotspot(n, rng, a=2.0, beta=0.2):
    """Denser near the STRESS PEAK, not merely near the hole.

    "clustered" packs points toward the hole arc but stays uniform in theta, so
    it spends the same effort on the whole arc. The sigma_yy peak of this
    problem sits at a single place, theta = 0 on the hole arc, i.e. (x, y) =
    (R, 0). This sampler therefore clusters in BOTH coordinates, using the same
    beta-floored form in rho and in t = 2 theta / pi:

        q(rho) = beta + (1 - beta) (a+1) (1-rho)^a
        q(t)   = beta + (1 - beta) (a+1) (1-t)^a

    The floor is applied as a MIXTURE with the uniform density, not as a floor
    inside each factor:

        p = beta * p_uniform + (1 - beta) * p_peak
        p_peak = (a+1)(1-rho)^a * (a+1)(1-t)^a * (2/pi) / jac,   rho, t in [0,1]

    Flooring each factor separately, the way _sample_clustered does for its one
    coordinate, leaves the product with an effective floor of beta^2. At
    beta = 0.2 that is 0.04, the weights 1/(N p) then span a factor of about
    170, and the area probe comes out 37 percent wrong at N = 4000 from variance
    alone. The mixture keeps p >= beta / area everywhere, so the weights span at
    most 1/beta and the estimator is usable at the sample sizes in this study.
    """
    n_u = int(rng.binomial(n, beta))
    xy_u = _sample_uniform_area(n_u, rng)

    m = n - n_u
    u1, u2 = rng.random(m), rng.random(m)
    rho = 1.0 - (1.0 - u1) ** (1.0 / (a + 1.0))
    t = 1.0 - (1.0 - u2) ** (1.0 / (a + 1.0))
    th = t * (0.5 * np.pi)
    Rout = _r_outer(th)
    r = (1.0 - rho) * RH + rho * Rout
    xy_p = np.column_stack([r * np.cos(th), r * np.sin(th)])
    return np.vstack([xy_u, xy_p])


def _density_peak(xy, a=2.0):
    """Product-clustered density in rho and theta, no floor. Integrates to 1."""
    rho, th, jac = _rho_theta_of(xy[:, 0], xy[:, 1])
    rho = np.clip(rho, 0.0, 1.0)
    t = np.clip(th / (0.5 * np.pi), 0.0, 1.0)
    q_rho = (a + 1.0) * (1.0 - rho) ** a
    q_t = (a + 1.0) * (1.0 - t) ** a
    return q_rho * q_t * (2.0 / np.pi) / jac


def _density_hotspot(xy, a=2.0, beta=0.2):
    """Mixture density of the hotspot sampler: beta uniform, 1-beta peaked."""
    area = 1.0 - 0.25 * np.pi * RH ** 2
    return beta / area + (1.0 - beta) * _density_peak(xy, a)


def _density_uniform(xy, area):
    return np.full(len(xy), 1.0 / area)


def _density_clustered(xy, a=2.0, beta=0.2):
    """Physical-space density of the clustered sampler, via the map Jacobian."""
    rho, th, jac = _rho_theta_of(xy[:, 0], xy[:, 1])
    rho = np.clip(rho, 0.0, 1.0)
    q_rho = beta + (1.0 - beta) * (a + 1.0) * (1.0 - rho) ** a
    return q_rho * (2.0 / np.pi) / jac


def make_point_set(scheme, n_dom, n_edge=200, seed=0, a=2.0, beta=0.2):
    """Domain point set and weights for one collocation scheme.

    Returns the same dict shape as make_quadrature, so Objective is unchanged.
    """
    if scheme not in POINT_SCHEMES:
        raise ValueError(f"skema titik tidak dikenal: {scheme}")
    scheme = RESAMPLED.get(scheme, scheme)      # same sampler, redrawn later

    area = 1.0 - 0.25 * np.pi * RH ** 2
    rng = np.random.default_rng(seed)

    if scheme == "gauss":
        n = max(2, int(round(np.sqrt(n_dom / 2.0))))
        return make_quadrature(n, n, n_edge)

    if scheme == "uniform_random":
        xy = _sample_uniform_area(n_dom, rng)
        w = np.full(n_dom, area / n_dom)

    elif scheme in ("clustered", "clustered_naive"):
        xy = _sample_clustered(n_dom, rng, a, beta)
        if scheme == "clustered":
            w = 1.0 / (n_dom * _density_clustered(xy, a, beta))
        else:
            w = np.full(n_dom, area / n_dom)      # deliberately biased

    elif scheme == "hotspot":
        xy = _sample_hotspot(n_dom, rng, a, beta)
        w = 1.0 / (n_dom * _density_hotspot(xy, a, beta))

    else:  # mixed: half uniform in area, half clustered, mixture-density weights
        n_u = n_dom // 2
        xy = np.vstack([_sample_uniform_area(n_u, rng),
                        _sample_clustered(n_dom - n_u, rng, a, beta)])
        f_u = n_u / n_dom
        p = (f_u * _density_uniform(xy, area)
             + (1.0 - f_u) * _density_clustered(xy, a, beta))
        w = 1.0 / (n_dom * p)

    q = make_quadrature(4, 4, n_edge)             # boundary rules only
    q["xy_dom"] = _to_t(xy, True)
    q["w_dom"] = _to_t(w).unsqueeze(1)
    q["n_dom"] = len(xy)
    q["scheme"] = scheme
    return q


def point_set_diagnostics(scheme, n_dom, n_edge=200, seed=0, a=2.0, beta=0.2):
    """Integrate three quantities with known answers, in increasing severity.

    area   integral of 1. Any rule whose weights sum to the area passes, the
           deliberately biased one included, so this is only a sanity check.
    U_lin  strain energy of a linear displacement field. Its energy density is
           CONSTANT, so this probe is blind to a weighting bias too; it is kept
           for continuity with the Gauss self-test.
    I_r2   integral of x^2 + y^2, small near the hole and large in the far
           field, closed form 2/3 - pi RH^4 / 8. This is the probe that exposes
           a rule which over-weights the near-hole region, which is exactly what
           equal weights on a hole-clustered point set do.
    """
    q = make_point_set(scheme, n_dom, n_edge, seed, a, beta)
    area_exact = 1.0 - 0.25 * np.pi * RH ** 2
    area_num = float(torch.sum(q["w_dom"]))

    av, bv = 0.37, -0.21

    class Linear(torch.nn.Module):
        hard_bc = False

        def forward(self, xy):
            return torch.cat([av * xy[:, 0:1], bv * xy[:, 1:2]], dim=1)

    _, U_int, _ = Objective(q).energy(Linear())
    s_xx = C1 * (av + NU * bv)
    s_yy = C1 * (bv + NU * av)
    U_exact = 0.5 * (s_xx * av + s_yy * bv) * area_exact

    xy = q["xy_dom"].detach().cpu().numpy()
    w = q["w_dom"].detach().cpu().numpy().ravel()
    I_num = float(np.sum((xy[:, 0] ** 2 + xy[:, 1] ** 2) * w))
    I_exact = 2.0 / 3.0 - np.pi * RH ** 4 / 8.0

    return dict(scheme=scheme, n_dom=q["n_dom"],
                err_area=abs(area_num - area_exact) / area_exact,
                err_U=abs(float(U_int.detach()) - U_exact) / abs(U_exact),
                err_I=abs(I_num - I_exact) / abs(I_exact))


# ----------------------------------------------------------------------
# Objective
# ----------------------------------------------------------------------
class Objective:
    """Total potential energy plus the optional penalty terms of the ablation.

    Parameters
    ----------
    soft_natural : add a weak residual on the traction-free hole arc and right
        edge. Variationally redundant, which is exactly what the ablation tests.
    soft_dirichlet : add a weak residual on ux(0, y) and uy(x, 0). Required when
        the network is built with ``hard_bc=False``.
    data : (xy, uv) pair of non-dimensional sparse displacement observations.
    """

    def __init__(self, quad, soft_natural=False, soft_dirichlet=False, data=None,
                 w_nat=None, w_dir=None, w_data=None):
        self.q = quad
        self.soft_natural = soft_natural
        self.soft_dirichlet = soft_dirichlet
        # The energy is O(0.5) in these units while the penalty residuals are
        # O(1), so the defaults of 10 make the penalties dominate the
        # functional. That is deliberate: the weights are held fixed across the
        # ablation exactly as in the PINN study. Override them per job to run a
        # weight sensitivity study.
        self.w_nat = W_NAT if w_nat is None else float(w_nat)
        self.w_dir = W_DIR if w_dir is None else float(w_dir)
        self.w_data = W_DATA if w_data is None else float(w_data)
        self.data = None
        if data is not None:
            self.data = (_to_t(data[0]), _to_t(data[1]))

    def set_points(self, q_new):
        """Swap the domain point set in place, keeping the boundary rules.

        Used by the resampling schemes: a DEM run on a FIXED Monte-Carlo point
        set can drive the discrete energy down by placing oscillations in the
        gaps between samples, because the functional only sees the samples.
        Redrawing the points during training removes that exploit, and the
        standard remedy in the DEM literature is exactly this.
        """
        self.q["xy_dom"] = q_new["xy_dom"]
        self.q["w_dom"] = q_new["w_dom"]
        self.q["n_dom"] = q_new["n_dom"]

    def energy(self, net):
        q = self.q
        _, _, e_xx, e_yy, g_xy, s_xx, s_yy, s_xy = kinematics(net, q["xy_dom"])
        w_int = 0.5 * (s_xx * e_xx + s_yy * e_yy + s_xy * g_xy)
        U_int = torch.sum(w_int * q["w_dom"])

        v_top = net(q["xy_top"])[:, 1:2]
        W_ext = torch.sum(v_top * q["w_top"])
        return U_int - W_ext, U_int, W_ext

    def __call__(self, net, detail=False):
        q = self.q
        Pi, U_int, W_ext = self.energy(net)
        total = Pi
        parts = {"Pi": float(Pi.detach()), "U_int": float(U_int.detach()),
                 "W_ext": float(W_ext.detach())} if detail else {}

        if self.soft_natural:
            _, _, sxx_h, syy_h, sxy_h = stresses(net, q["xy_hole"])
            nx, ny = q["n_hole"][:, 0:1], q["n_hole"][:, 1:2]
            tx = sxx_h * nx + sxy_h * ny
            ty = sxy_h * nx + syy_h * ny
            l_hole = torch.mean(tx ** 2) + torch.mean(ty ** 2)

            _, _, sxx_r, _, sxy_r = stresses(net, q["xy_right"])
            l_right = torch.mean(sxx_r ** 2) + torch.mean(sxy_r ** 2)

            l_nat = l_hole + l_right
            total = total + self.w_nat * l_nat
            if detail:
                parts.update(nat=float(l_nat.detach()),
                             hole=float(l_hole.detach()),
                             right=float(l_right.detach()))

        if self.soft_dirichlet:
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
# Training
# ----------------------------------------------------------------------
def train(net, obj, optimizer="adam_lbfgs",
          adam_iters=2500, lbfgs_iters=8000, lr=3e-3,
          patience=100000, rtol=1e-4, log_every=200, verbose=False,
          max_seconds=None, resample_fn=None, resample_every=1):
    """Budget accounting mirrors pinn_plate_hole.train exactly.

    For ``optimizer="adam"`` the L-BFGS budget is converted at 4 Adam steps per
    L-BFGS inner iteration so that the three optimizer settings cost a
    comparable amount of work.
    """
    history = []
    t0 = time.time()
    it_global = 0
    it = -1
    k = -1

    if optimizer in ("adam", "adam_lbfgs"):
        n_adam = adam_iters if optimizer == "adam_lbfgs" else adam_iters + lbfgs_iters * 4
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=lr * 0.02)
        best, best_it = float("inf"), 0
        for it in range(n_adam):
            if resample_fn is not None and it % resample_every == 0:
                obj.set_points(resample_fn())
            opt.zero_grad(set_to_none=True)
            loss, _ = obj(net)
            loss.backward()
            opt.step()
            sched.step()
            lv = float(loss.detach())
            if it % log_every == 0 or it == n_adam - 1:
                history.append((it_global + it, lv, "adam"))
                if verbose:
                    print(f"  adam {it:6d}  obj={lv:.6e}", flush=True)
            if lv < best - abs(best) * rtol:
                best, best_it = lv, it
            if it - best_it > patience:
                history.append((it_global + it, lv, "adam"))
                break
            if max_seconds and time.time() - t0 > max_seconds:
                history.append((it_global + it, lv, "adam"))
                break
        it_global += it + 1

    if optimizer in ("lbfgs", "adam_lbfgs"):
        opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20,
                                history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-14,
                                line_search_fn="strong_wolfe")
        prev = float("inf")
        stall = 0
        n_outer = max(1, lbfgs_iters // 20)
        for k in range(n_outer):
            if resample_fn is not None and k % resample_every == 0:
                obj.set_points(resample_fn())
            def closure():
                opt.zero_grad(set_to_none=True)
                loss, _ = obj(net)
                loss.backward()
                return loss
            loss = opt.step(closure)
            lv = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
            if not np.isfinite(lv):
                break
            if k % max(1, log_every // 20) == 0 or k == n_outer - 1:
                history.append((it_global + (k + 1) * 20, lv, "lbfgs"))
                if verbose:
                    print(f"  lbfgs {k:5d}  obj={lv:.6e}", flush=True)
            if abs(prev - lv) <= 1e-13 * max(1.0, abs(prev)):
                stall += 1
                if stall >= 3:
                    history.append((it_global + (k + 1) * 20, lv, "lbfgs"))
                    break
            else:
                stall = 0
            prev = lv
            if max_seconds and time.time() - t0 > max_seconds:
                history.append((it_global + (k + 1) * 20, lv, "lbfgs"))
                break
        it_global += (k + 1) * 20

    final_obj, parts = obj(net, detail=True)

    hasil_run = dict(history=history, final_loss=float(final_obj.detach()), parts=parts,
                     iters=it_global, wall_time=time.time() - t0)
    
    # 🔴 TAMBAHKAN DUA BARIS INI DI SINI (Sebelum return) 🔴
    # Mengacu pada variabel global DEVICE yang diset oleh configure_backend()
    hasil_run["device"] = str(DEVICE) 
    hasil_run["torch_threads"] = torch.get_num_threads()

    return hasil_run


    return dict(history=history, final_loss=float(final_obj.detach()), parts=parts,
                iters=it_global, wall_time=time.time() - t0)


# ----------------------------------------------------------------------
# Evaluation against the FEM / analytic reference
# ----------------------------------------------------------------------
def predict(net, xy_phys, batch=8192):
    """xy_phys in mm -> (ux, uy, sxx, syy, sxy) in mm / MPa."""
    xh = np.asarray(xy_phys, dtype=np.float64) / L_PHYS
    out = []
    for i in range(0, len(xh), batch):
        t = _to_t(xh[i:i + batch], True)
        uh, vh, sxx, syy, sxy = stresses(net, t)
        out.append(np.column_stack([
            uh.detach().cpu().numpy().ravel() * U_REF,
            vh.detach().cpu().numpy().ravel() * U_REF,
            sxx.detach().cpu().numpy().ravel() * SIG0,
            syy.detach().cpu().numpy().ravel() * SIG0,
            sxy.detach().cpu().numpy().ravel() * SIG0]))
    return np.vstack(out)


def rel_l2(a, b):
    d = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / d) if d > 0 else float("nan")


def evaluate(net, ref):
    """Same metric set and the same SCF probe node as the PINN study."""
    p = predict(net, ref["nodes"])
    res = {}
    for tag in ("fem", "ana"):
        res[f"e_u_{tag}"] = rel_l2(p[:, 0], ref[f"ux_{tag}"])
        res[f"e_v_{tag}"] = rel_l2(p[:, 1], ref[f"uy_{tag}"])
        res[f"e_syy_{tag}"] = rel_l2(p[:, 3], ref[f"syy_{tag}"])
    x, y = ref["nodes"][:, 0], ref["nodes"][:, 1]
    hole = int(np.argmin(np.abs(x - R_PHYS) + np.abs(y)))
    res["scf_dem"] = float(p[hole, 3] / SIG0)
    return res, p


def load_reference(path=None):
    import os
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        # deliberately local only: this folder is a self-contained study and
        # must not silently score itself against a reference living somewhere
        # else in the tree
        for cand in (os.path.join(here, "reference_plate_hole.npz"),
                     os.path.join(here, "results", "reference_plate_hole.npz")):
            if os.path.exists(cand):
                path = cand
                break
    if path is None:
        raise FileNotFoundError(
            "reference_plate_hole.npz tidak ditemukan di folder DEM. "
            "Salin berkas referensi FEM ke folder ini; studi DEM sengaja "
            "tidak membaca berkas di luar foldernya sendiri.")
    d = np.load(path)
    ref = {k: d[k] for k in d.files}
    configure(E=ref.get("E"), nu=ref.get("nu"), sigma0=ref.get("sigma0"),
              R=ref.get("R"), L=ref.get("L"), verbose=True)
    return ref


def data_points(ref, n_data, seed):
    """Sparse displacement observations taken from the FEM reference.

    Identical sampling strategy to run_one.py: half the sensors within 3R of the
    hole, half spread over the rest of the plate.
    """
    rng = np.random.default_rng(seed)
    nodes = ref["nodes"]
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    near = np.where(r < 3.0 * R_PHYS)[0]
    far = np.where(r >= 3.0 * R_PHYS)[0]
    idx = np.concatenate([rng.choice(near, n_data // 2, replace=False),
                          rng.choice(far, n_data - n_data // 2, replace=False)])
    xy = nodes[idx] / L_PHYS
    uv = np.column_stack([ref["ux_fem"][idx], ref["uy_fem"][idx]]) / U_REF
    return xy, uv, idx


# ----------------------------------------------------------------------
# Self-test: quadrature and energy assembly
# ----------------------------------------------------------------------
def self_test(n_rho=40, n_theta=40, n_edge=200, verbose=True):
    """Three checks with closed-form answers.

    1. Domain area against 1 - pi * RH^2 / 4.
    2. Strain energy of the linear field (uh, vh) = (a x, b y) against the
       analytic constant-strain energy density times the area.
    3. External work of vh = c y on the top edge against c.
    """
    q = make_quadrature(n_rho, n_theta, n_edge)
    area_num = float(torch.sum(q["w_dom"]))
    area_exact = 1.0 - 0.25 * np.pi * RH ** 2
    err_area = abs(area_num - area_exact) / area_exact

    a, b, c = 0.37, -0.21, 0.63

    class Linear(torch.nn.Module):
        hard_bc = False

        def forward(self, xy):
            return torch.cat([a * xy[:, 0:1], b * xy[:, 1:2]], dim=1)

    lin = Linear()
    obj = Objective(q)
    Pi, U_int, W_ext = obj.energy(lin)

    s_xx = C1 * (a + NU * b)
    s_yy = C1 * (b + NU * a)
    w_dens = 0.5 * (s_xx * a + s_yy * b)
    U_exact = w_dens * area_exact
    err_U = abs(float(U_int.detach()) - U_exact) / abs(U_exact)

    class TopOnly(torch.nn.Module):
        hard_bc = False

        def forward(self, xy):
            return torch.cat([torch.zeros_like(xy[:, 0:1]), c * xy[:, 1:2]], dim=1)

    _, _, W_c = Objective(q).energy(TopOnly())
    err_W = abs(float(W_c.detach()) - c) / c

    if verbose:
        print("DEM quadrature self-test")
        print(f"  points in domain          : {q['n_dom']}")
        print(f"  area   numeric / exact    : {area_num:.16f} / {area_exact:.16f}"
              f"   rel.err = {err_area:.3e}")
        print(f"  U_int  numeric / exact    : {float(U_int.detach()):.16f} / {U_exact:.16f}"
              f"   rel.err = {err_U:.3e}")
        print(f"  W_ext  numeric / exact    : {float(W_c.detach()):.16f} / {c:.16f}"
              f"   rel.err = {err_W:.3e}")
        ok = max(err_area, err_U, err_W) < 1e-12
        print("  verdict                   :", "PASS" if ok else "FAIL")
    return err_area, err_U, err_W


if __name__ == "__main__":
    self_test()
