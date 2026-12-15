import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Menghindari crash GUI pada WSL/Server
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

import gmsh
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gmshio

comm = MPI.COMM_WORLD

# ==========================================
# 1. PARAMETER GEOMETRI DAN MATERIAL
# ==========================================
R = 1.0          # Radius lubang (mm)
L = 6.0 * R      # Lebar domain 1/4 plat (mm)
H = 6.0 * R      # Tinggi domain 1/4 plat (mm)

E = 71000.0     # Modulus Elastisitas (MPa)
nu = 0.33         # Rasio Poisson
sigma_0 = 60.0   # Beban tarik pada batas atas (MPa)

# Parameter Elasticity (Plane Stress)
mu = E / (2.0 * (1.0 + nu))
lmbda_ps = (E * nu) / (1.0 - nu**2)

# ==========================================
# 2. GENERASI MESH SEGITIGA (GMSHIO)
# ==========================================
def generate_triangle_mesh():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("Quarter_Plate_Hole_Tri")

    # LC_HOLE dan LC_FAR (env var, faktor terhadap R) memungkinkan sapuan
    # konvergensi mesh satu keluarga tanpa menduplikasi berkas ini. Nilai
    # baku 0.01 dan 0.05 mereproduksi mesh referensi asli (83092 elemen)
    # bit demi bit, tidak berubah bila env var tidak diset.
    lc_hole = float(os.environ.get("LC_HOLE", "0.01")) * R  # Kerapatan mesh halus pada busur lubang
    lc_far  = float(os.environ.get("LC_FAR", "0.05")) * R   # Kerapatan mesh kasar di area jauh

    g = gmsh.model.geo
    p_center = g.addPoint(0, 0, 0, lc_hole)
    p1       = g.addPoint(R, 0, 0, lc_hole)
    p2       = g.addPoint(L, 0, 0, lc_far)
    p3       = g.addPoint(L, H, 0, lc_far)
    p4       = g.addPoint(0, H, 0, lc_far)
    p5       = g.addPoint(0, R, 0, lc_hole)

    c_hole   = g.addCircleArc(p1, p_center, p5)
    l_bottom = g.addLine(p1, p2)
    l_right  = g.addLine(p2, p3)
    l_top    = g.addLine(p3, p4)
    l_left   = g.addLine(p4, p5)

    cl = g.addCurveLoop([c_hole, -l_left, -l_top, -l_right, -l_bottom])
    s  = g.addPlaneSurface([cl])

    g.synchronize()

    # Physical Groups untuk Syarat Batas DOLFINx
    gmsh.model.addPhysicalGroup(2, [s], 1)        # Surface Domain
    gmsh.model.addPhysicalGroup(1, [l_bottom], 2) # Uy = 0
    gmsh.model.addPhysicalGroup(1, [l_top], 3)    # Traction sigma_yy
    gmsh.model.addPhysicalGroup(1, [l_left], 5)   # Ux = 0

    gmsh.model.mesh.generate(2)

    md = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    gmsh.finalize()
    return md.mesh, md.facet_tags

domain, facet_tags = generate_triangle_mesh()

# ==========================================
# 3. FORMULASI DAN SOLUSI FEM DI FENICSx
# ==========================================
# FEM_DEGREE selects the displacement element order. The default 1 reproduces
# the original T3 reference bit for bit; set FEM_DEGREE=2 to solve with P2 and
# test whether the PINN error floor is set by the reference discretisation.
# Stresses are always projected onto the P1 vertex nodes, so the exported node
# set is identical either way and every downstream script works unchanged.
FEM_DEGREE = int(os.environ.get("FEM_DEGREE", "1"))
REF_OUT = os.environ.get("REF_OUT", "reference_plate_hole_fenicsx.npz")

V = fem.functionspace(domain, ("Lagrange", FEM_DEGREE, (2,)))
V_scalar = fem.functionspace(domain, ("Lagrange", 1))

fdim = domain.topology.dim - 1

# Syarat Batas Topologis
Vy = V.sub(1)
dofs_y = fem.locate_dofs_topological(Vy, fdim, facet_tags.find(2))
bc_y = fem.dirichletbc(PETSc.ScalarType(0.0), dofs_y, Vy)

Vx = V.sub(0)
dofs_x = fem.locate_dofs_topological(Vx, fdim, facet_tags.find(5))
bc_x = fem.dirichletbc(PETSc.ScalarType(0.0), dofs_x, Vx)

bcs = [bc_y, bc_x]

def epsilon(u):
    return ufl.sym(ufl.grad(u))

def sigma(u):
    return 2.0 * mu * epsilon(u) + lmbda_ps * ufl.tr(epsilon(u)) * ufl.Identity(2)

u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)

T_top = fem.Constant(domain, PETSc.ScalarType((0.0, sigma_0)))
a = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L_form = ufl.inner(T_top, v) * ds(3)

# Solusi Sistem Persamaan Elasticity
problem = LinearProblem(
    a, L_form, bcs=bcs, 
    petsc_options_prefix="plate_main_", 
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
)
uh = problem.solve()

# Fungsi Proyeksi Medan Tegangan ke Node
def project_field(expr, space, prefix):
    p_u, p_v = ufl.TrialFunction(space), ufl.TestFunction(space)
    p_a = ufl.inner(p_u, p_v) * ufl.dx
    p_L = ufl.inner(expr, p_v) * ufl.dx
    prob = LinearProblem(
        p_a, p_L, 
        petsc_options_prefix=prefix, 
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    return prob.solve()

# Proyeksi Tegangan sigma_yy dan Von Mises
sig_tensor = sigma(uh)
sig_yy_fem = project_field(sig_tensor[1, 1], V_scalar, "proj_sigyy_")

s_xx = sig_tensor[0, 0]
s_yy = sig_tensor[1, 1]
s_xy = sig_tensor[0, 1]
vm_expr = ufl.sqrt(s_xx**2 - s_xx * s_yy + s_yy**2 + 3.0 * s_xy**2)
sig_vm_fem = project_field(vm_expr, V_scalar, "proj_sigvm_")

# ==========================================
# 4. SOLUSI ANALITIK KIRSCH (EXACT SOLUTION)
# ==========================================
coords = domain.geometry.x[:, :2]
x_coords, y_coords = coords[:, 0], coords[:, 1]

r = np.sqrt(x_coords**2 + y_coords**2)
theta = np.arctan2(y_coords, x_coords)
r_safe = np.maximum(r, R)

# Tegangan Polar Kirsch
sig_rr_ana = (sigma_0 / 2.0) * ((1.0 - (R / r_safe)**2) - (1.0 - 4.0 * (R / r_safe)**2 + 3.0 * (R / r_safe)**4) * np.cos(2.0 * theta))
sig_tt_ana = (sigma_0 / 2.0) * ((1.0 + (R / r_safe)**2) + (1.0 + 3.0 * (R / r_safe)**4) * np.cos(2.0 * theta))
tau_rt_ana = (sigma_0 / 2.0) * ((1.0 + 2.0 * (R / r_safe)**2 - 3.0 * (R / r_safe)**4) * np.sin(2.0 * theta))

# Konversi Tegangan ke Kartesian
sig_xx_ana = sig_rr_ana * np.cos(theta)**2 + sig_tt_ana * np.sin(theta)**2 - 2.0 * tau_rt_ana * np.sin(theta) * np.cos(theta)
sig_yy_ana = sig_rr_ana * np.sin(theta)**2 + sig_tt_ana * np.cos(theta)**2 + 2.0 * tau_rt_ana * np.sin(theta) * np.cos(theta)
tau_xy_ana = (sig_rr_ana - sig_tt_ana) * np.sin(theta) * np.cos(theta) + tau_rt_ana * (np.cos(theta)**2 - np.sin(theta)**2)

sig_vm_ana = np.sqrt(sig_xx_ana**2 - sig_xx_ana * sig_yy_ana + sig_yy_ana**2 + 3.0 * tau_xy_ana**2)

# Perpindahan Analitik Kirsch (Plane Stress)
kappa = (3.0 - nu) / (1.0 + nu)
G = mu

u_r_ana = (sigma_0 / (8.0 * G * r_safe)) * (
    (kappa - 1.0) * r_safe**2 + 2.0 * R**2 
    - (2.0 * r_safe**2 + 2.0 * (kappa + 1.0) * R**2 - 2.0 * R**4 / r_safe**2) * np.cos(2.0 * theta)
)

u_t_ana = (sigma_0 / (8.0 * G * r_safe)) * (
    2.0 * r_safe**2 + 2.0 * (kappa - 1.0) * R**2 + 2.0 * R**4 / r_safe**2
) * np.sin(2.0 * theta)

# Konversi Perpindahan ke Kartesian
ux_ana = u_r_ana * np.cos(theta) - u_t_ana * np.sin(theta)
uy_ana = u_r_ana * np.sin(theta) + u_t_ana * np.cos(theta)

# Data Ekstraksi FEM
# With FEM_DEGREE > 1 the solution carries edge dofs as well, so it is sampled
# onto the P1 vertices first. The exported node set is then identical to the P1
# case and every downstream script works unchanged, while the solution itself,
# and therefore the stress projected from it, is the higher-order one.
if FEM_DEGREE == 1:
    _u_nodal = uh
else:
    _V_p1 = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    _u_nodal = fem.Function(_V_p1)
    _u_nodal.interpolate(uh)

ux_fem = _u_nodal.x.array[0::2]
uy_fem = _u_nodal.x.array[1::2]
s_yy_fem_vals = sig_yy_fem.x.array
s_vm_fem_vals = sig_vm_fem.x.array

# Konstruksi Triangulasi Elemen Asli Mesh
num_cells = domain.topology.index_map(domain.topology.dim).size_local
cells = domain.topology.connectivity(domain.topology.dim, 0).array.reshape(num_cells, 3)
triang = mtri.Triangulation(x_coords, y_coords, cells)

# ==========================================
# 5. FUNGSI VISUALISASI
# ==========================================
def plot_problem_statement_and_mesh():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Subplot 1: Skematik Problem Statement
    ax1 = axes[0]
    ax1.set_title("Problem Statement (1/4 Symmetric Plate)", fontsize=11, fontweight='bold', pad=10)
    th = np.linspace(0, np.pi / 2, 100)
    ax1.plot(R * np.cos(th), R * np.sin(th), 'b-', lw=2.5, label="Hole Arc Boundary")
    ax1.plot([R, L], [0, 0], 'k-', lw=2, label="Bottom Symmetry ($U_y=0$)")
    ax1.plot([L, L], [0, H], 'k--', lw=1.5)
    ax1.plot([0, L], [H, H], 'k-', lw=2, label="Top Boundary (Traction)")
    ax1.plot([0, 0], [R, H], 'g-', lw=2, label="Left Symmetry ($U_x=0$)")

    for x_p in np.linspace(0.2 * L, 0.8 * L, 6):
        ax1.annotate("", xy=(x_p, H + 0.6), xytext=(x_p, H),
                     arrowprops=dict(arrowstyle="->", color="red", lw=1.8))

    

    ax1.text(L / 2, H + 0.7, r"$\sigma_{0} = 60$ MPa", color="red", fontsize=10, ha='center', fontweight='bold')

    ax1.set_xlim(-0.8, L + 0.8)
    ax1.set_ylim(-0.8, H + 1.2)
    ax1.set_aspect('equal')
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8)

    # Subplot 2: Grid Mesh Segitiga
    ax2 = axes[1]
    ax2.set_title("Triangle Mesh Grid (FEniCSx / Gmsh)", fontsize=11, fontweight='bold', pad=10)
    ax2.triplot(triang, 'k-', lw=0.4, alpha=0.7)
    ax2.set_xlim(-0.1, L + 0.1)
    ax2.set_ylim(-0.1, H + 0.1)
    ax2.set_aspect('equal')
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plate_problem_and_mesh.png", dpi=200)
    plt.close(fig)
    print("[SUKSES] Skematik dan mesh disimpan ke 'plate_problem_and_mesh.png'")

def plot_field_comparison(fem_val, ana_val, field_name, unit_str, cut_line, filename):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Kontur 2D FEM
    tc1 = axes[0].tricontourf(triang, fem_val, levels=30, cmap='jet')
    fig.colorbar(tc1, ax=axes[0], label=f"{field_name} ({unit_str})")
    axes[0].set_title(f"FEM {field_name}")
    axes[0].set_aspect('equal')
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")

    # 2. Kontur 2D Analitik
    tc2 = axes[1].tricontourf(triang, ana_val, levels=30, cmap='jet')
    fig.colorbar(tc2, ax=axes[1], label=f"{field_name} ({unit_str})")
    axes[1].set_title(f"Kirsch analytical {field_name}")
    axes[1].set_aspect('equal')
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("y (mm)")

    # 3. Profil Cutline 1D
    ax3 = axes[2]
    if cut_line == "x_axis":
        idx = np.where(np.isclose(y_coords, 0.0, atol=1e-3))[0]
        sort_idx = np.argsort(x_coords[idx])
        ax3.plot(x_coords[idx[sort_idx]], fem_val[idx[sort_idx]], 'ro-', label="FEM (FEniCSx)", ms=3)
        ax3.plot(x_coords[idx[sort_idx]], ana_val[idx[sort_idx]], 'k--', label="Kirsch analytical", lw=2)
        ax3.set_xlabel("Position along x-axis (y = 0) [mm]")
    else:
        idx = np.where(np.isclose(x_coords, 0.0, atol=1e-3))[0]
        sort_idx = np.argsort(y_coords[idx])
        ax3.plot(y_coords[idx[sort_idx]], fem_val[idx[sort_idx]], 'ro-', label="FEM (FEniCSx)", ms=3)
        ax3.plot(y_coords[idx[sort_idx]], ana_val[idx[sort_idx]], 'k--', label="Kirsch analytical", lw=2)
        ax3.set_xlabel("Position along y-axis (x = 0) [mm]")

    ax3.set_ylabel(f"{field_name} ({unit_str})")
    ax3.set_title(f"1D cut profile of {field_name}")
    ax3.grid(True, linestyle=":")
    ax3.legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"[SUKSES] Grafik {field_name} disimpan ke '{filename}'")

# ==========================================
# 6. EKSEKUSI PLOTTING
# ==========================================
if comm.rank == 0:
    # 1. Plot Skematik Problem & Mesh Grid
    plot_problem_statement_and_mesh()

    # 2. Plot Perbandingan Ux
    plot_field_comparison(ux_fem, ux_ana, r"$U_x$", "mm", cut_line="x_axis", filename="comparison_Ux.png")

    # 3. Plot Perbandingan Uy
    plot_field_comparison(uy_fem, uy_ana, r"$U_y$", "mm", cut_line="y_axis", filename="comparison_Uy.png")

    # 4. Plot Perbandingan Sigma yy
    plot_field_comparison(s_yy_fem_vals, sig_yy_ana, r"$\sigma_{yy}$", "MPa", cut_line="x_axis", filename="comparison_sigma_yy.png")

    # 5. Plot Perbandingan Von Mises
    plot_field_comparison(s_vm_fem_vals, sig_vm_ana, r"$\sigma_{\text{Von Mises}}$", "MPa", cut_line="x_axis", filename="comparison_sigma_vm.png")
# ==========================================
# 7. EKSPOR REFERENSI FEM UNTUK STUDI PINN
# ------------------------------------------
# Blok tambahan terhadap skrip asli. Jalankan di lingkungan dolfinx Anda.
# Menyimpan node, perpindahan, dan tegangan FEniCSx ke satu berkas .npz yang
# dapat langsung dipakai run_one.py sebagai referensi FEM alternatif.
# ==========================================
if comm.rank == 0:
    import numpy as _np

    _sig_xx_fem = project_field(sig_tensor[0, 0], V_scalar, "proj_sigxx_").x.array
    _sig_xy_fem = project_field(sig_tensor[0, 1], V_scalar, "proj_sigxy_").x.array

    _hole_idx = int(_np.argmin(_np.abs(x_coords - R) + _np.abs(y_coords)))
    _scf = float(s_yy_fem_vals[_hole_idx] / sigma_0)

    _np.savez_compressed(
        REF_OUT,
        nodes=_np.column_stack([x_coords, y_coords]),
        elements=cells,
        ux_fem=ux_fem,
        uy_fem=uy_fem,
        sxx_fem=_sig_xx_fem,
        syy_fem=s_yy_fem_vals,
        sxy_fem=_sig_xy_fem,
        vm_fem=s_vm_fem_vals,
        ux_ana=ux_ana,
        uy_ana=uy_ana,
        sxx_ana=sig_xx_ana,
        syy_ana=sig_yy_ana,
        sxy_ana=tau_xy_ana,
        vm_ana=sig_vm_ana,
        R=R, L=L, H=H, E=E, nu=nu, sigma0=sigma_0,
    )
    print(f"[SUKSES] Referensi FEM (P{FEM_DEGREE}) disimpan ke '{REF_OUT}'")
    print(f"[INFO]   Jumlah node = {len(x_coords)}, jumlah elemen = {len(cells)}")
    print(f"[INFO]   SCF FEM (sigma_yy/sigma_0 di x=R, y=0) = {_scf:.4f}")

# ==========================================
# 8. RASTERISASI MEDAN FEM KE GRID TERATUR 2D (UNTUK ML/CNN)
# ==========================================
if comm.rank == 0:
    from scipy.interpolate import NearestNDInterpolator

    # 1. Tentukan Resolusi Grid Target (misal: 128 x 128 piksel)
    Nx, Ny = 128, 128
    x_grid = np.linspace(0.0, L, Nx)
    y_grid = np.linspace(0.0, H, Ny)
    grid_x, grid_y = np.meshgrid(x_grid, y_grid)

    # 2. Buat Masking Lubang (1 = Material, 0 = Inside Hole Void)
    dist_origin = np.sqrt(grid_x**2 + grid_y**2)
    material_mask = (dist_origin >= R).astype(np.float32)

    # 3. Channel Geometri Jarak ke Tepi Lubang
    dist_to_hole = np.maximum(0.0, dist_origin - R)

    # 4. Interpolasi Medan Nodal FEM ke Grid 2D
    nodes_fem = np.column_stack([x_coords, y_coords])
    
    interp_syy = NearestNDInterpolator(nodes_fem, s_yy_fem_vals)
    interp_sxx = NearestNDInterpolator(nodes_fem, _sig_xx_fem)
    interp_sxy = NearestNDInterpolator(nodes_fem, _sig_xy_fem)
    interp_svm = NearestNDInterpolator(nodes_fem, s_vm_fem_vals)
    interp_ux  = NearestNDInterpolator(nodes_fem, ux_fem)
    interp_uy  = NearestNDInterpolator(nodes_fem, uy_fem)

    # Aplikasikan masking material (area di dalam lubang di-zero out)
    grid_syy = interp_syy(grid_x, grid_y) * material_mask
    grid_sxx = interp_sxx(grid_x, grid_y) * material_mask
    grid_sxy = interp_sxy(grid_x, grid_y) * material_mask
    grid_svm = interp_svm(grid_x, grid_y) * material_mask
    grid_ux  = interp_ux(grid_x, grid_y)  * material_mask
    grid_uy  = interp_uy(grid_x, grid_y)  * material_mask

    # 5. Susun Tensor Input & Target 2D (Shape: [Channels, Ny, Nx])
    load_channel = np.full_like(grid_x, sigma_0, dtype=np.float32)
    
    # Tensor Input ML  : [Mask, Jarak_Lubang, Beban]
    input_tensor = np.stack([material_mask, dist_to_hole, load_channel], axis=0)
    
    # Tensor Target ML : [sig_yy, sig_xx, sig_xy, sig_vm, ux, uy]
    target_tensor = np.stack([grid_syy, grid_sxx, grid_sxy, grid_svm, grid_ux, grid_uy], axis=0)

    # 6. Simpan Dataset Raster 2D ke format .npz
    np.savez_compressed(
        "plate_hole_grid2d_dataset.npz",
        input_tensor=input_tensor,
        target_tensor=target_tensor,
        grid_x=grid_x,
        grid_y=grid_y,
        R=R, L=L, H=H, sigma0=sigma_0
    )
    print(f"[SUKSES] Grid teratur 2D ({Nx}x{Ny}) disimpan ke 'plate_hole_grid2d_dataset.npz'")
    print(f"[INFO]   Input Tensor Shape  : {input_tensor.shape}")
    print(f"[INFO]   Target Tensor Shape : {target_tensor.shape}")