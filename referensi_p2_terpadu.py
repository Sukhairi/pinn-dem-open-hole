"""Satu pipeline referensi FEM P2 tunggal untuk SEMUA kasus lingkaran/elips.

Menutup item prioritas tertinggi di Section 10.3 paper v4: saat ini ada dua
referensi berbeda untuk geometri yang nominalnya sama (lingkaran L/a=6),
K_t,P1,benchmark = 3.2401 dari `plate_with_hole_quad_export.py` (P1, mesh
gmsh langsung) dipakai di Section 3-8, dan K_t,P2,transfer = 3.2541 dari
`Geometri/referensi_fem.py` (P2, OpenCASCADE) dipakai di Section 9. Skrip
ini menggantikan KEDUANYA dengan satu pipeline: elemen P2 di semua tempat,
satu generator geometri OpenCASCADE yang sama dipakai untuk lingkaran
maupun elips (lingkaran adalah kasus khusus a=b), dan satu skema penamaan
mesh sehingga studi konvergensi bisa dijalankan identik untuk setiap kasus.

Geometri: seperempat pelat persegi sisi L, lubang elips berpusat di titik
asal dengan semi-sumbu a (searah sumbu-x, tegak lurus beban) dan b (searah
sumbu-y, searah beban). a=b mereduksi ke lingkaran radius R=a. Simetri di
x=0 dan y=0 memotong domain penuh menjadi seperempat yang dimodelkan di
sini secara langsung (bukan menset BC simetri pada domain penuh).

BC: u_x=0 di x=0 (rol), u_y=0 di y=0 (rol), traksi sigma0 * e_y di y=L,
permukaan lubang dan sisi kanan x=L traction-free (alami, tidak diset).

Elemen: P2 (quadratic) Lagrange untuk perpindahan secara baku di seluruh
naskah revisi ini. P1 tetap bisa dipanggil lewat --order 1 semata-mata
sebagai pengecekan bahwa pipeline baru mereproduksi SCF = 3.2401 yang
sudah tercatat di paper (sanity check terhadap referensi P1 lama), bukan
untuk dipakai sebagai referensi baru.

Tegangan dipulihkan dengan proyeksi L2 ke ruang Lagrange kontinu berorde
(order - 1), lalu dibaca di titik probe lewat interpolasi titik dolfinx
(BoundingBoxTree). Titik probe puncak tegangan mengikuti solusi Inglis,
selalu (a, 0); titik sudut jauh untuk kuantitas mulus u_y selalu (0, L).

Subperintah (pola sama seperti referensi_fem.py yang sudah ada di proyek):

    python referensi_p2_terpadu.py mesh <kasus> [--factor-hole F] [--factor-far F]
    python referensi_p2_terpadu.py konvergensi <kasus> [--levels 3] [--r 2.0]
    python referensi_p2_terpadu.py solve <kasus> [--factor-hole F] [--factor-far F] [--order 2]
    python referensi_p2_terpadu.py solve semua

Kasus baku (a, b dalam mm, L dalam mm, materi Section 3.1: E=71000 MPa,
nu=0.33, sigma0=60 MPa, plane stress):

    lingkaran6    a=1.0 b=1.0  L=6      (K_t infinite-plate = 3.00)
    lingkaran12   a=1.0 b=1.0  L=12
    lingkaran24   a=1.0 b=1.0  L=24
    lingkaran48   a=1.0 b=1.0  L=48
    lingkaran180  a=1.0 b=1.0  L=180
    ellipsA6      a=1.0 b=0.5  L=6      (a/b=2, K_t = 5.00)
    ellipsB6      a=1.0 b=2.0  L=6      (a/b=0.5, K_t = 2.00)
    ellipsA180    a=1.0 b=0.5  L=180
    ellipsB180    a=1.0 b=2.0  L=180

Keluaran `solve`: `referensi_p2/<kasus>_p2.npz` dengan field:

    scf              float, K_t = sigma_yy(a,0) / sigma0
    uy_far_corner    float, u_y(0, L) dalam mm
    probe_sigma_yy   float, sigma_yy di titik probe (a, 0), MPa
    n_nodes, n_cells int
    order            int, orde elemen dipakai (2 baku)
    a, b, L          float, parameter geometri, mm
    E, nu, sigma0    float, parameter material
    factor_hole, factor_far  float, parameter ukuran mesh dipakai
    node_coords      (n_nodes, 2) float, koordinat node
    u                (n_nodes, 2) float, perpindahan nodal (u_x, u_y)
    sigma_yy_nodal   (n_nodes,) float, sigma_yy nodal (dari proyeksi L2)

Ketergantungan: dolfinx, gmsh (python API), mpi4py, petsc4py, numpy. Harus
dijalankan di environment "fenicsx-pinns" yang sudah dipakai untuk seluruh
pekerjaan Geometri/ lainnya, BUKAN dari sesi cloud ini (tidak ada dolfinx
di sana).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

# --- Parameter kasus baku ---------------------------------------------

KASUS = {
    "lingkaran6": dict(a=1.0, b=1.0, L=6.0),
    "lingkaran12": dict(a=1.0, b=1.0, L=12.0),
    "lingkaran24": dict(a=1.0, b=1.0, L=24.0),
    "lingkaran48": dict(a=1.0, b=1.0, L=48.0),
    "lingkaran180": dict(a=1.0, b=1.0, L=180.0),
    "ellipsA6": dict(a=1.0, b=0.5, L=6.0),
    "ellipsB6": dict(a=1.0, b=2.0, L=6.0),
    "ellipsA180": dict(a=1.0, b=0.5, L=180.0),
    "ellipsB180": dict(a=1.0, b=2.0, L=180.0),
}

E_MOD = 71000.0
NU = 0.33
SIGMA0 = 60.0

OUT_DIR = "referensi_p2"

# Urutan level konvergensi baku, halus -> kasar, rasio r=2 di setiap
# tangga, mengikuti pola yang sudah dipakai untuk referensi utama di
# Section 3.3 (faktor 0.01 / 0.02 / 0.04 terhadap ukuran fitur).
LEVELS_BAKU = [0.01, 0.02, 0.04]


# --- Geometri dan mesh (gmsh OpenCASCADE) -------------------------------

def bangun_mesh(a, b, L, factor_hole, factor_far, order=2, gui=False):
    """Bangun mesh seperempat-pelat-berlubang-elips lewat gmsh OCC dan
    kembalikan (dolfinx Mesh, cell_tags, facet_tags, tag dict)."""
    import gmsh
    from mpi4py import MPI
    from dolfinx.io import gmshio

    gmsh.initialize()
    gmsh.model.add("plate_hole_p2")
    occ = gmsh.model.occ

    rect = occ.addRectangle(0.0, 0.0, 0.0, L, L)
    # Elips penuh berpusat di titik asal; hanya seperempat pertama yang
    # beririsan dengan rect (domain x>=0, y>=0), jadi selisih Boolean
    # otomatis memberikan seperempat-pelat-berlubang yang benar tanpa
    # perlu memotong elips secara eksplisit.
    ellipse_curve = occ.addEllipse(0.0, 0.0, 0.0, max(a, b), min(a, b))
    if a < b:
        occ.rotate([(1, ellipse_curve)], 0, 0, 0, 0, 0, 1, np.pi / 2)
    loop = occ.addCurveLoop([ellipse_curve])
    disk = occ.addPlaneSurface([loop])
    out, _ = occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()

    surf_tag = out[0][1]

    # Klasifikasi tepi berdasarkan titik tengahnya, supaya tidak bergantung
    # pada urutan tag OCC yang tidak dijamin stabil antar versi gmsh.
    eps = 1e-6 * max(a, b, L)
    tag_kiri, tag_bawah, tag_atas, tag_kanan, tag_lubang = [], [], [], [], []
    for dim, tag in gmsh.model.getBoundary([(2, surf_tag)], oriented=False):
        com = occ.getCenterOfMass(dim, tag)
        x0, y0 = com[0], com[1]
        bbox = gmsh.model.getBoundingBox(dim, tag)
        xmin, ymin, _, xmax, ymax, _ = bbox
        panjang = ((xmax - xmin) ** 2 + (ymax - ymin) ** 2) ** 0.5
        if abs(x0) < eps and panjang > eps:
            tag_kiri.append(tag)
        elif abs(y0) < eps and panjang > eps:
            tag_bawah.append(tag)
        elif abs(y0 - L) < eps:
            tag_atas.append(tag)
        elif abs(x0 - L) < eps:
            tag_kanan.append(tag)
        else:
            tag_lubang.append(tag)

    TAG_KIRI, TAG_BAWAH, TAG_ATAS, TAG_KANAN, TAG_LUBANG = 1, 2, 3, 4, 5
    gmsh.model.addPhysicalGroup(1, tag_kiri, TAG_KIRI)
    gmsh.model.addPhysicalGroup(1, tag_bawah, TAG_BAWAH)
    gmsh.model.addPhysicalGroup(1, tag_atas, TAG_ATAS)
    gmsh.model.addPhysicalGroup(1, tag_kanan, TAG_KANAN)
    gmsh.model.addPhysicalGroup(1, tag_lubang, TAG_LUBANG)
    gmsh.model.addPhysicalGroup(2, [surf_tag], 1)

    # Medan ukuran mesh: halus dekat lubang (jarak < 2*min(a,b)), kasar
    # jauh darinya, transisi mulus di antaranya.
    lc_hole = factor_hole * min(a, b)
    lc_far = factor_far * L

    dist_field = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", tag_lubang)
    gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 200)

    thresh_field = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
    gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", lc_hole)
    gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", lc_far)
    gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", min(a, b) * 0.5)
    gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", min(a, b) * 4.0)
    gmsh.model.mesh.field.setAsBackgroundMesh(thresh_field)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    gmsh.model.mesh.generate(2)
    if order == 2:
        gmsh.model.mesh.setOrder(2)

    if gui:
        gmsh.fltk.run()

    msh, cell_tags, facet_tags = gmshio.model_to_mesh(
        gmsh.model, MPI.COMM_WORLD, 0, gdim=2
    )
    gmsh.finalize()

    tags = dict(kiri=TAG_KIRI, bawah=TAG_BAWAH, atas=TAG_ATAS,
                kanan=TAG_KANAN, lubang=TAG_LUBANG)
    return msh, cell_tags, facet_tags, tags


# --- Solve elastisitas linear plane-stress ------------------------------

def selesaikan(a, b, L, factor_hole, factor_far, order=2):
    """Bangun mesh, selesaikan elastisitas plane-stress, kembalikan dict
    hasil (SCF, u_y sudut jauh, jumlah node/elemen, dan medan nodal)."""
    import ufl
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx import fem, geometry
    from dolfinx.fem.petsc import LinearProblem

    msh, cell_tags, facet_tags, tags = bangun_mesh(
        a, b, L, factor_hole, factor_far, order=order
    )

    V = fem.functionspace(msh, ("Lagrange", order, (msh.geometry.dim,)))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    lmbda_ps = E_MOD * NU / (1.0 - NU ** 2)
    mu = E_MOD / (2.0 * (1.0 + NU))

    def eps(w):
        return ufl.sym(ufl.grad(w))

    def sigma(w):
        return lmbda_ps * ufl.tr(eps(w)) * ufl.Identity(2) + 2.0 * mu * eps(w)

    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    a_form = ufl.inner(sigma(u), eps(v)) * ufl.dx
    traksi = fem.Constant(msh, PETSc.ScalarType((0.0, SIGMA0)))
    L_form = ufl.inner(traksi, v) * ds(tags["atas"])

    fdim = msh.topology.dim - 1

    def dof_kiri(V_sub):
        facets = facet_tags.find(tags["kiri"])
        return fem.locate_dofs_topological(V_sub, fdim, facets)

    def dof_bawah(V_sub):
        facets = facet_tags.find(tags["bawah"])
        return fem.locate_dofs_topological(V_sub, fdim, facets)

    Vx, _ = V.sub(0).collapse()
    Vy, _ = V.sub(1).collapse()
    zero = fem.Constant(msh, PETSc.ScalarType(0.0))

    bc_kiri = fem.dirichletbc(
        zero, fem.locate_dofs_topological((V.sub(0), Vx), fdim,
                                           facet_tags.find(tags["kiri"])),
        V.sub(0),
    )
    bc_bawah = fem.dirichletbc(
        zero, fem.locate_dofs_topological((V.sub(1), Vy), fdim,
                                           facet_tags.find(tags["bawah"])),
        V.sub(1),
    )

    problem = LinearProblem(
        a_form, L_form, bcs=[bc_kiri, bc_bawah],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"},
    )
    uh = problem.solve()

    # Pemulihan tegangan: proyeksi L2 ke ruang Lagrange kontinu order-1
    # yang lebih rendah, cukup untuk pembacaan titik yang stabil.
    Vs = fem.functionspace(msh, ("Lagrange", max(order - 1, 1)))
    sig = sigma(uh)
    syy_expr = sig[1, 1]

    w = ufl.TrialFunction(Vs)
    q = ufl.TestFunction(Vs)
    a_proj = ufl.inner(w, q) * ufl.dx
    L_proj = ufl.inner(syy_expr, q) * ufl.dx
    proj_problem = LinearProblem(
        a_proj, L_proj,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"},
    )
    syy_h = proj_problem.solve()

    # Evaluasi titik: probe puncak tegangan (a, 0), sudut jauh (0, L).
    def eval_titik(fungsi, titik_xy):
        titik = np.array([[titik_xy[0], titik_xy[1], 0.0]], dtype=np.float64)
        tree = geometry.bb_tree(msh, msh.topology.dim)
        cell_candidates = geometry.compute_collisions_points(tree, titik)
        cells = geometry.compute_colliding_cells(msh, cell_candidates, titik)
        sel_cell = cells.links(0)[0]
        nilai = fungsi.eval(titik, np.array([sel_cell], dtype=np.int32))
        return nilai

    sigma_yy_probe = float(eval_titik(syy_h, (a, 0.0))[0])
    scf = sigma_yy_probe / SIGMA0

    uy_far = float(eval_titik(uh, (0.0, L))[1])

    n_nodes = msh.geometry.x.shape[0]
    n_cells = msh.topology.index_map(msh.topology.dim).size_local

    node_coords = msh.geometry.x[:, :2].copy()
    u_nodal = uh.x.array.reshape(-1, 2)[: node_coords.shape[0]].copy()
    syy_nodal = syy_h.x.array[: node_coords.shape[0]].copy()

    return dict(
        scf=scf, uy_far_corner=uy_far, probe_sigma_yy=sigma_yy_probe,
        n_nodes=int(n_nodes), n_cells=int(n_cells), order=order,
        a=a, b=b, L=L, E=E_MOD, nu=NU, sigma0=SIGMA0,
        factor_hole=factor_hole, factor_far=factor_far,
        node_coords=node_coords, u=u_nodal, sigma_yy_nodal=syy_nodal,
    )


# --- GCI (identik dengan gci.py yang sudah ada di proyek) ---------------

def gci(h1, f1, h2, f2, h3, f3, fs=1.25):
    import math

    r21 = h2 / h1
    r32 = h3 / h2
    eps32 = f3 - f2
    eps21 = f2 - f1
    if eps21 == 0:
        raise SystemExit("f1 dan f2 identik, tidak bisa menaksir orde konvergensi")
    if abs(r21 - r32) < 1e-9:
        p = math.log(abs(eps32 / eps21)) / math.log(r21)
    else:
        p = 1.0
        for _ in range(100):
            s = 1.0 if eps32 / eps21 > 0 else -1.0
            q = math.log((r21 ** p - s) / (r32 ** p - s))
            p_new = abs(math.log(abs(eps32 / eps21)) + q) / math.log(r21)
            if abs(p_new - p) < 1e-12:
                p = p_new
                break
            p = p_new
    f_extrap = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    gci_fine = fs * abs(eps21 / f1) / (r21 ** p - 1)
    gci_medium = fs * abs(eps32 / f2) / (r32 ** p - 1)
    rasio = gci_medium / (r21 ** p * gci_fine)
    return dict(r21=r21, r32=r32, p=p, f_extrap=f_extrap,
                gci_fine=gci_fine, gci_medium=gci_medium, rasio_asimtotik=rasio)


# --- Subperintah ---------------------------------------------------------

def cmd_mesh(kasus, factor_hole, factor_far, order):
    a, b, L = KASUS[kasus]["a"], KASUS[kasus]["b"], KASUS[kasus]["L"]
    msh, cell_tags, facet_tags, tags = bangun_mesh(
        a, b, L, factor_hole, factor_far, order=order
    )
    n_nodes = msh.geometry.x.shape[0]
    n_cells = msh.topology.index_map(msh.topology.dim).size_local
    print(f"[mesh] {kasus}: a={a} b={b} L={L} order={order} "
          f"factor_hole={factor_hole} factor_far={factor_far} "
          f"-> {n_nodes} node, {n_cells} elemen")


def cmd_konvergensi(kasus, levels, r, order):
    a, b, L = KASUS[kasus]["a"], KASUS[kasus]["b"], KASUS[kasus]["L"]
    faktor_halus_ke_kasar = [levels[0] * (r ** i) for i in range(len(levels))] \
        if isinstance(levels, (int, float)) else levels

    hasil = []
    for fh in faktor_halus_ke_kasar:
        ff = fh * 5.0  # jaga rasio lc_far/lc_hole tetap seperti baku 0.01/0.05
        res = selesaikan(a, b, L, fh, ff, order=order)
        hasil.append((fh, res))
        print(f"  factor_hole={fh:.5f}  n_cells={res['n_cells']:6d}  "
              f"SCF={res['scf']:.6f}  u_y(0,L)={res['uy_far_corner']:.8f}")

    hasil.sort(key=lambda t: t[0])  # halus -> kasar
    h1, r1 = hasil[0]
    h2, r2 = hasil[1]
    h3, r3 = hasil[2]

    print("\n[konvergensi SCF]")
    try:
        g = gci(h1, r1["scf"], h2, r2["scf"], h3, r3["scf"])
        print(f"  p={g['p']:.4f}  f_extrap={g['f_extrap']:.6f}  "
              f"GCI_halus={100*g['gci_fine']:.4f}%  rasio={g['rasio_asimtotik']:.4f}")
    except SystemExit as e:
        print(f"  GCI pada SCF gagal dihitung: {e}")

    print("\n[konvergensi u_y(0,L), besaran mulus]")
    g = gci(h1, r1["uy_far_corner"], h2, r2["uy_far_corner"], h3, r3["uy_far_corner"])
    print(f"  p={g['p']:.4f}  f_extrap={g['f_extrap']:.8f}  "
          f"GCI_halus={100*g['gci_fine']:.4f}%  rasio={g['rasio_asimtotik']:.4f}")

    print(
        "\nGunakan hasil ini untuk memilih factor_hole yang dipakai pada "
        "'solve': ambil level terhalus jika GCI_halus di bawah ~0.05% dan "
        "rasio asimtotik mendekati 1; jika belum, tambah satu level lebih "
        "halus (factor_hole / r) dan ulangi."
    )


def cmd_solve(kasus, factor_hole, factor_far, order):
    a, b, L = KASUS[kasus]["a"], KASUS[kasus]["b"], KASUS[kasus]["L"]
    res = selesaikan(a, b, L, factor_hole, factor_far, order=order)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{kasus}_p2.npz")
    np.savez(out_path, **res)

    ringkas = {k: v for k, v in res.items()
               if k not in ("node_coords", "u", "sigma_yy_nodal")}
    print(f"[solve] {kasus} -> {out_path}")
    print(json.dumps(ringkas, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="perintah", required=True)

    p_mesh = sub.add_parser("mesh")
    p_mesh.add_argument("kasus", choices=list(KASUS) + ["semua"])
    p_mesh.add_argument("--factor-hole", type=float, default=0.02)
    p_mesh.add_argument("--factor-far", type=float, default=0.10)
    p_mesh.add_argument("--order", type=int, default=2, choices=[1, 2])

    p_konv = sub.add_parser("konvergensi")
    p_konv.add_argument("kasus", choices=list(KASUS) + ["semua"])
    p_konv.add_argument("--levels", type=float, nargs="+", default=LEVELS_BAKU,
                         help="daftar factor_hole halus->kasar, baku 0.01 0.02 0.04")
    p_konv.add_argument("--r", type=float, default=2.0)
    p_konv.add_argument("--order", type=int, default=2, choices=[1, 2])

    p_solve = sub.add_parser("solve")
    p_solve.add_argument("kasus", choices=list(KASUS) + ["semua"])
    p_solve.add_argument("--factor-hole", type=float, default=0.01,
                          help="pakai nilai yang lolos syarat GCI dari 'konvergensi'")
    p_solve.add_argument("--factor-far", type=float, default=0.05)
    p_solve.add_argument("--order", type=int, default=2, choices=[1, 2])

    args = p.parse_args()
    kasus_list = list(KASUS) if args.kasus == "semua" else [args.kasus]

    for kasus in kasus_list:
        if args.perintah == "mesh":
            cmd_mesh(kasus, args.factor_hole, args.factor_far, args.order)
        elif args.perintah == "konvergensi":
            print(f"\n=== konvergensi {kasus} ===")
            cmd_konvergensi(kasus, args.levels, args.r, args.order)
        elif args.perintah == "solve":
            cmd_solve(kasus, args.factor_hole, args.factor_far, args.order)


if __name__ == "__main__":
    main()
