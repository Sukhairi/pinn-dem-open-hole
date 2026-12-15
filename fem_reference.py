"""
Standalone plane-stress FEM reference (bilinear Q4, mapped structured mesh)
for the quarter plate with a central circular hole, plus the closed-form
Kirsch solution.

Problem definition follows plate_with_hole_quad.py:
    R       = 1.0 mm   hole radius
    L = H   = 6.0 mm   quarter-domain extent
    E       = 71000 MPa, nu = 0.33, plane stress (aluminium)
    sigma_0 = 60 MPa uniform traction on the top edge (y = H)
    ux = 0 on x = 0 (left symmetry), uy = 0 on y = 0 (bottom symmetry)
    hole arc and right edge (x = L) traction free

No dolfinx / gmsh dependency: the mesh is built by mapping the ray from the
origin at angle theta onto the hole arc (inner) and the outer square boundary,
with geometric grading in the radial direction.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# ----------------------------------------------------------------------
# 1. Problem parameters
# ----------------------------------------------------------------------
R = 1.0
L = 6.0 * R
H = 6.0 * R
E = 71000.0
NU = 0.33
SIGMA0 = 60.0
THICK = 1.0

MU = E / (2.0 * (1.0 + NU))
KAPPA = (3.0 - NU) / (1.0 + NU)


# ----------------------------------------------------------------------
# 2. Mapped structured quad mesh
# ----------------------------------------------------------------------
def outer_radius(theta):
    """Distance from origin to the square boundary along direction theta."""
    theta = np.asarray(theta, dtype=float)
    r = np.empty_like(theta)
    lower = theta <= np.pi / 4.0
    r[lower] = L / np.cos(theta[lower])
    r[~lower] = H / np.sin(theta[~lower])
    return r


def build_mesh(n_r=80, n_t=100, growth=1.03):
    """Return (nodes, elements) for the quarter plate with hole."""
    if n_t % 2 != 0:
        raise ValueError("n_t must be even so a node sits exactly on the corner")

    theta = np.linspace(0.0, np.pi / 2.0, n_t + 1)
    i = np.arange(n_r + 1)
    s = (growth ** i - 1.0) / (growth ** n_r - 1.0)          # graded in [0, 1]

    r_in = R * np.ones_like(theta)
    r_out = outer_radius(theta)

    # radial coordinate of every node: shape (n_r+1, n_t+1)
    rr = r_in[None, :] + s[:, None] * (r_out - r_in)[None, :]
    tt = np.broadcast_to(theta[None, :], rr.shape)

    x = rr * np.cos(tt)
    y = rr * np.sin(tt)
    nodes = np.column_stack([x.ravel(), y.ravel()])

    def nid(ii, jj):
        return ii * (n_t + 1) + jj

    elems = []
    for ii in range(n_r):
        for jj in range(n_t):
            elems.append([nid(ii, jj), nid(ii + 1, jj),
                          nid(ii + 1, jj + 1), nid(ii, jj + 1)])
    elements = np.array(elems, dtype=int)
    return nodes, elements, (n_r, n_t)


# ----------------------------------------------------------------------
# 3. Q4 element machinery
# ----------------------------------------------------------------------
GP = 1.0 / np.sqrt(3.0)
GAUSS = np.array([[-GP, -GP], [GP, -GP], [GP, GP], [-GP, GP]])
XI_NODE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def shape_derivs(xi, eta):
    dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    return np.vstack([dN_dxi, dN_deta])          # (2, 4)


def plane_stress_D():
    c = E / (1.0 - NU ** 2)
    return c * np.array([[1.0, NU, 0.0],
                         [NU, 1.0, 0.0],
                         [0.0, 0.0, (1.0 - NU) / 2.0]])


def element_B(coords, xi, eta):
    dN = shape_derivs(xi, eta)
    J = dN @ coords                               # (2, 2)
    detJ = np.linalg.det(J)
    dNxy = np.linalg.solve(J, dN)                 # (2, 4)
    B = np.zeros((3, 8))
    B[0, 0::2] = dNxy[0]
    B[1, 1::2] = dNxy[1]
    B[2, 0::2] = dNxy[1]
    B[2, 1::2] = dNxy[0]
    return B, detJ


def assemble(nodes, elements):
    D = plane_stress_D()
    n_dof = 2 * len(nodes)
    n_el = len(elements)
    rows = np.zeros(n_el * 64, dtype=int)
    cols = np.zeros(n_el * 64, dtype=int)
    vals = np.zeros(n_el * 64)

    for e, conn in enumerate(elements):
        coords = nodes[conn]
        ke = np.zeros((8, 8))
        for xi, eta in GAUSS:
            B, detJ = element_B(coords, xi, eta)
            ke += B.T @ D @ B * detJ * THICK
        dofs = np.empty(8, dtype=int)
        dofs[0::2] = 2 * conn
        dofs[1::2] = 2 * conn + 1
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        sl = slice(e * 64, (e + 1) * 64)
        rows[sl] = rr.ravel()
        cols[sl] = cc.ravel()
        vals[sl] = ke.ravel()

    K = coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return K


def top_edge_load(nodes, shape):
    """Consistent nodal forces for sigma_0 acting on y = H."""
    n_r, n_t = shape
    f = np.zeros(2 * len(nodes))
    j_corner = n_t // 2                            # theta = pi/4 -> corner (L, H)
    for jj in range(j_corner, n_t):
        n1 = n_r * (n_t + 1) + jj
        n2 = n_r * (n_t + 1) + jj + 1
        le = np.linalg.norm(nodes[n2] - nodes[n1])
        f[2 * n1 + 1] += 0.5 * SIGMA0 * le * THICK
        f[2 * n2 + 1] += 0.5 * SIGMA0 * le * THICK
    return f


def solve_fem(n_r=80, n_t=100, growth=1.03):
    nodes, elements, shape = build_mesh(n_r, n_t, growth)
    K = assemble(nodes, elements)
    f = top_edge_load(nodes, shape)

    tol = 1e-9
    fixed = []
    fixed += list(2 * np.where(np.abs(nodes[:, 0]) < tol)[0])        # ux on x = 0
    fixed += list(2 * np.where(np.abs(nodes[:, 1]) < tol)[0] + 1)    # uy on y = 0
    fixed = np.unique(np.array(fixed, dtype=int))
    free = np.setdiff1d(np.arange(2 * len(nodes)), fixed)

    u = np.zeros(2 * len(nodes))
    u[free] = spsolve(K[free][:, free].tocsc(), f[free])
    return nodes, elements, u


# ----------------------------------------------------------------------
# 4. Nodal stress recovery (Gauss -> node extrapolation, averaged)
# ----------------------------------------------------------------------
EXTRAP = None


def _extrap_matrix():
    """4x4 matrix mapping 2x2 Gauss-point values to Q4 nodal values."""
    a = np.sqrt(3.0)
    M = np.zeros((4, 4))
    for n, (xi, eta) in enumerate(XI_NODE):
        X, Y = a * xi, a * eta
        M[n] = 0.25 * np.array([(1 - X) * (1 - Y), (1 + X) * (1 - Y),
                                (1 + X) * (1 + Y), (1 - X) * (1 + Y)])
    return M


def nodal_stresses(nodes, elements, u):
    global EXTRAP
    if EXTRAP is None:
        EXTRAP = _extrap_matrix()
    D = plane_stress_D()
    acc = np.zeros((len(nodes), 3))
    cnt = np.zeros(len(nodes))

    for conn in elements:
        coords = nodes[conn]
        dofs = np.empty(8, dtype=int)
        dofs[0::2] = 2 * conn
        dofs[1::2] = 2 * conn + 1
        ue = u[dofs]
        sig_gp = np.zeros((4, 3))
        for g, (xi, eta) in enumerate(GAUSS):
            B, _ = element_B(coords, xi, eta)
            sig_gp[g] = D @ (B @ ue)
        sig_nd = EXTRAP @ sig_gp
        acc[conn] += sig_nd
        cnt[conn] += 1.0

    return acc / cnt[:, None]


# ----------------------------------------------------------------------
# 5. Kirsch analytical solution (infinite plate, remote sigma_0 along y)
# ----------------------------------------------------------------------
def kirsch(x, y):
    r = np.sqrt(x ** 2 + y ** 2)
    th = np.arctan2(y, x)
    r = np.maximum(r, R)
    a2 = (R / r) ** 2
    a4 = (R / r) ** 4
    c2 = np.cos(2.0 * th)
    s2 = np.sin(2.0 * th)

    s_rr = 0.5 * SIGMA0 * ((1.0 - a2) - (1.0 - 4.0 * a2 + 3.0 * a4) * c2)
    s_tt = 0.5 * SIGMA0 * ((1.0 + a2) + (1.0 + 3.0 * a4) * c2)
    t_rt = 0.5 * SIGMA0 * ((1.0 + 2.0 * a2 - 3.0 * a4) * s2)

    ct, st = np.cos(th), np.sin(th)
    s_xx = s_rr * ct ** 2 + s_tt * st ** 2 - 2.0 * t_rt * st * ct
    s_yy = s_rr * st ** 2 + s_tt * ct ** 2 + 2.0 * t_rt * st * ct
    s_xy = (s_rr - s_tt) * st * ct + t_rt * (ct ** 2 - st ** 2)

    u_r = (SIGMA0 / (8.0 * MU * r)) * (
        (KAPPA - 1.0) * r ** 2 + 2.0 * R ** 2
        - (2.0 * r ** 2 + 2.0 * (KAPPA + 1.0) * R ** 2 - 2.0 * R ** 4 / r ** 2) * c2
    )
    u_t = (SIGMA0 / (8.0 * MU * r)) * (
        2.0 * r ** 2 + 2.0 * (KAPPA - 1.0) * R ** 2 + 2.0 * R ** 4 / r ** 2
    ) * s2

    ux = u_r * ct - u_t * st
    uy = u_r * st + u_t * ct
    return ux, uy, s_xx, s_yy, s_xy


# ----------------------------------------------------------------------
# 6. Driver
# ----------------------------------------------------------------------
def build_reference(n_r=80, n_t=100, growth=1.03, out="results/reference_plate_hole.npz"):
    nodes, elements, u = solve_fem(n_r, n_t, growth)
    sig = nodal_stresses(nodes, elements, u)
    ux_f, uy_f = u[0::2], u[1::2]
    x, y = nodes[:, 0], nodes[:, 1]
    ux_a, uy_a, sxx_a, syy_a, sxy_a = kirsch(x, y)

    hole = np.argmin(np.abs(x - R) + np.abs(y))
    scf_fem = sig[hole, 1] / SIGMA0

    np.savez_compressed(
        out,
        nodes=nodes, elements=elements,
        ux_fem=ux_f, uy_fem=uy_f,
        sxx_fem=sig[:, 0], syy_fem=sig[:, 1], sxy_fem=sig[:, 2],
        ux_ana=ux_a, uy_ana=uy_a,
        sxx_ana=sxx_a, syy_ana=syy_a, sxy_ana=sxy_a,
        R=R, L=L, H=H, E=E, nu=NU, sigma0=SIGMA0,
    )
    return dict(n_nodes=len(nodes), n_elem=len(elements), scf_fem=float(scf_fem), out=out)


if __name__ == "__main__":
    import sys
    import time

    t0 = time.time()
    info = build_reference()
    print(f"nodes={info['n_nodes']}  elements={info['n_elem']}")
    print(f"SCF (sigma_yy/sigma_0 at x=R, y=0) = {info['scf_fem']:.4f}")
    print(f"reference written to {info['out']}  ({time.time() - t0:.1f} s)")
    sys.stdout.flush()
