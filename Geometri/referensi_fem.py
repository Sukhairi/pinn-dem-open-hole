"""Referensi FEniCSx untuk kasus-kasus geometri.

Satu berkas untuk kelima kasus. Geometrinya dibangun dengan kernel OpenCASCADE
gmsh lalu dipotong secara boolean, sehingga lubang lingkaran, kedua ellips,
U-notch dan V-notch memakai satu jalur kode yang sama. Batasnya dikenali dari
pusat massa kurva setelah pemotongan, bukan dari nomor tag, supaya tidak ada
asumsi tentang urutan tag yang dihasilkan boolean.

Perhatian utama pada kasus ini adalah rasio ukuran. Fitur berukuran 1 mm berada
di dalam domain 180 mm, jadi mesh seragam tidak mungkin: pada kerapatan yang
cukup untuk fitur, pelat penuh akan menghasilkan ratusan juta elemen. Kerapatan
karena itu dikendalikan medan jarak gmsh, halus di fitur dan kasar di jauh.

Keluaran ditulis ke `referensi/<kasus>.npz` dengan kunci yang dibaca
`jalankan_geometri.py`:

    nodes                       (N, 2)  mm
    ux_fem, uy_fem              (N,)    mm
    sxx_fem, syy_fem, sxy_fem   (N,)    MPa

Material sama persis dengan studi ablasi: E = 71000 MPa, nu = 0.33,
sigma_0 = 60 MPa, plane stress.

Perintah:

    python referensi_fem.py mesh <kasus>      hanya membangun mesh dan
                                              melaporkan statistiknya. Tidak
                                              memerlukan dolfinx, jadi bisa
                                              dipakai memeriksa geometri lebih
                                              dulu.
    python referensi_fem.py solve <kasus>     mesh, selesaikan, tulis npz.
    python referensi_fem.py solve semua       kedelapan kasus.
    python referensi_fem.py solve kecil       hanya ketiga kasus pelat 6 mm.
    python referensi_fem.py solve besar       hanya kelima kasus pelat 180 mm.
    python referensi_fem.py konvergensi <kasus>
                                              tiga tingkat kehalusan, melaporkan
                                              SCF pada masing-masing. Wajib
                                              sebelum sebuah referensi dipakai
                                              menilai apa pun.

Opsi kehalusan lewat variabel lingkungan:
    LC_FITUR   panjang elemen target di fitur, mm      (default 0.02)
    LC_JAUH    panjang elemen target di tepi jauh, mm  (default L / 30)
    FEM_DEGREE orde elemen perpindahan                 (default 2)
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G  # noqa: E402

E_MAT, NU, SIG0 = G.MAT["E"], G.MAT["nu"], G.MAT["sigma0"]
REF_DIR = os.path.join(HERE, "referensi")

LC_FITUR = float(os.environ.get("LC_FITUR", "0.02"))
_LC_JAUH_ENV = os.environ.get("LC_JAUH")
FEM_DEGREE = int(os.environ.get("FEM_DEGREE", "2"))


def lc_jauh_baku(L):
    """Panjang elemen di tepi jauh, sebanding dengan ukuran domain.

    Pada domain 180 mm nilainya 6 mm, yaitu nilai baku yang dipakai membuat
    kelima referensi besar, jadi mesh-mesh itu tidak berubah. Pada domain 6 mm
    nilai tetap 6 mm akan sebesar domainnya sendiri, sehingga medan jaraknya
    tidak lagi mengendalikan apa pun; karena itu skalanya L / 30. Variabel
    lingkungan LC_JAUH, bila diisi, tetap menang atas keduanya.
    """
    return float(_LC_JAUH_ENV) if _LC_JAUH_ENV else L / 30.0

# tag kelompok fisik
TAG_DOMAIN, TAG_BOT, TAG_TOP, TAG_LEFT, TAG_RIGHT, TAG_FITUR = 1, 2, 3, 5, 6, 7


# ----------------------------------------------------------------------
def bangun_geometri(gmsh, nama, lc_fitur=None, lc_jauh=None):
    """Kotak dikurangi fitur, dengan kelompok fisik yang sudah dikenali.

    Mengembalikan daftar tag kurva fitur, yang dipakai medan jarak untuk
    penghalusan lokal.
    """
    case = G.KASUS[nama]
    L = case["L"]
    lc_fitur = LC_FITUR if lc_fitur is None else lc_fitur
    lc_jauh = lc_jauh_baku(L) if lc_jauh is None else lc_jauh
    occ = gmsh.model.occ

    kotak = occ.addRectangle(0.0, 0.0, 0.0, L, L)

    if case["kind"] == "hole":
        a, b = case["a"], case["b"]
        # occ.addDisk menuntut jari-jari mayor lebih besar dari minor, jadi
        # ellips yang lebih panjang searah y dibuat mendatar lalu diputar.
        if a >= b:
            d = occ.addDisk(0.0, 0.0, 0.0, a, b)
        else:
            d = occ.addDisk(0.0, 0.0, 0.0, b, a)
            occ.rotate([(2, d)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5 * math.pi)
        potong = [(2, d)]
    elif case["profil"] == "U":
        rn = case["rn"]
        d = occ.addDisk(L, 0.0, 0.0, rn, rn)
        potong = [(2, d)]
    else:
        rn = case["rn"]
        # segitiga (L - rn, 0), (L, 0), (L, rn)
        p = [occ.addPoint(L - rn, 0.0, 0.0), occ.addPoint(L, 0.0, 0.0),
             occ.addPoint(L, rn, 0.0)]
        ln = [occ.addLine(p[0], p[1]), occ.addLine(p[1], p[2]),
              occ.addLine(p[2], p[0])]
        cl = occ.addCurveLoop(ln)
        potong = [(2, occ.addPlaneSurface([cl]))]

    keluar, _ = occ.cut([(2, kotak)], potong)
    occ.synchronize()

    permukaan = [t for (d_, t) in keluar if d_ == 2]
    if len(permukaan) != 1:
        raise SystemExit(f"pemotongan menghasilkan {len(permukaan)} permukaan, "
                         "seharusnya 1; periksa definisi fitur")

    # kenali batas dari pusat massa, bukan dari nomor tag
    tol = 1e-7 * L
    bot, top, left, right, fitur = [], [], [], [], []
    for (dim, tag) in gmsh.model.getBoundary([(2, permukaan[0])], oriented=False):
        cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
        if abs(cy) < tol:
            bot.append(tag)
        elif abs(cy - L) < tol:
            top.append(tag)
        elif abs(cx) < tol:
            left.append(tag)
        elif abs(cx - L) < tol:
            right.append(tag)
        else:
            fitur.append(tag)
    if not fitur:
        raise SystemExit("tidak ada kurva fitur yang terdeteksi")

    gmsh.model.addPhysicalGroup(2, permukaan, TAG_DOMAIN)
    for tags, tg in ((bot, TAG_BOT), (top, TAG_TOP), (left, TAG_LEFT),
                     (right, TAG_RIGHT), (fitur, TAG_FITUR)):
        if tags:
            gmsh.model.addPhysicalGroup(1, tags, tg)

    # kerapatan: halus di fitur, kasar di jauh, transisi pada jarak 30 x fitur
    ukuran = case.get("a", case.get("rn"))
    f_jarak = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_jarak, "CurvesList", fitur)
    gmsh.model.mesh.field.setNumber(f_jarak, "Sampling", 400)
    f_amb = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_amb, "InField", f_jarak)
    gmsh.model.mesh.field.setNumber(f_amb, "SizeMin", lc_fitur)
    gmsh.model.mesh.field.setNumber(f_amb, "SizeMax", lc_jauh)
    gmsh.model.mesh.field.setNumber(f_amb, "DistMin", 0.5 * ukuran)
    # Jarak transisi tidak boleh melebihi domain: pada pelat 6 mm, 30 x 1 mm
    # sudah lima kali lebar domainnya, yang membuat seluruh pelat ikut
    # dihaluskan ke SizeMin. Dibatasi ke L supaya transisinya tetap berada di
    # dalam domain pada kedua ukuran pelat.
    gmsh.model.mesh.field.setNumber(f_amb, "DistMax", min(30.0 * ukuran, L))
    gmsh.model.mesh.field.setAsBackgroundMesh(f_amb)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    return bot, top, left, right, fitur


def buat_mesh(nama, lc_fitur=None, lc_jauh=None, simpan=None, diam=True):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0 if diam else 1)
    gmsh.model.add(nama)
    bangun_geometri(gmsh, nama, lc_fitur, lc_jauh)
    gmsh.model.mesh.generate(2)
    node_tags, coord, _ = gmsh.model.mesh.getNodes()
    xy = coord.reshape(-1, 3)[:, :2]
    tipe, _, simpul = gmsh.model.mesh.getElements(dim=2)
    n_el = sum(len(s) // 3 for t, s in zip(tipe, simpul) if t == 2)
    if simpan:
        gmsh.write(simpan)
    gmsh.finalize()
    return xy, n_el


def statistik_mesh(nama, xy, n_el):
    """Luas domain dari mesh terhadap bentuk tertutup, dan jarak node terdekat."""
    case = G.KASUS[nama]
    L = case["L"]
    g = G.Geometri(case)
    luas_exact = (1.0 - g.area_feature()) * L * L
    if case["kind"] == "hole":
        d = (xy[:, 0] / case["a"]) ** 2 + (xy[:, 1] / case["b"]) ** 2
        dalam = int((d < 1.0 - 1e-9).sum())
        r_min = float(np.sqrt(((xy - np.array([case["a"], 0.0])) ** 2).sum(1)).min())
    else:
        X, Y = xy[:, 0] - L, xy[:, 1]
        if case["profil"] == "U":
            dalam = int((np.hypot(X, Y) < case["rn"] - 1e-9).sum())
        else:
            dalam = int(((Y < X + case["rn"] - 1e-9) & (X > -case["rn"])
                         & (Y >= 0)).sum())
        apeks = np.array([L - case["rn"], 0.0])
        r_min = float(np.sqrt(((xy - apeks) ** 2).sum(1)).min())
    return dict(n_node=len(xy), n_el=n_el, luas_exact=luas_exact,
                node_dalam_fitur=dalam, jarak_node_ke_apeks=r_min,
                x_maks=float(xy[:, 0].max()), y_maks=float(xy[:, 1].max()))


# ----------------------------------------------------------------------
def selesaikan(nama, lc_fitur=None, lc_jauh=None, tulis=True):
    """Plane stress FEniCSx, ekspor sesuai kontrak npz."""
    import gmsh
    from mpi4py import MPI
    from petsc4py import PETSc
    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem

    # Nama submodul pembaca gmsh berbeda antar rilis dolfinx: yang lebih baru
    # memakai `gmshio`, yang dipasang di sini memakai `gmsh`. Keduanya dicoba
    # supaya berkas ini berjalan di kedua rilis tanpa disunting.
    try:
        from dolfinx.io import gmshio
    except ImportError:
        from dolfinx.io import gmsh as gmshio

    L = G.KASUS[nama]["L"]
    comm = MPI.COMM_WORLD
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(nama)
    bangun_geometri(gmsh, nama, lc_fitur, lc_jauh)
    gmsh.model.mesh.generate(2)
    md = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    gmsh.finalize()
    domain, facet_tags = md.mesh, md.facet_tags

    V = fem.functionspace(domain, ("Lagrange", FEM_DEGREE, (2,)))
    Vs = fem.functionspace(domain, ("Lagrange", 1))
    fdim = domain.topology.dim - 1

    bcs = []
    for tag, sub in ((TAG_BOT, 1), (TAG_LEFT, 0)):
        facets = facet_tags.find(tag)
        if len(facets) == 0:
            raise SystemExit(f"tidak ada facet untuk tag {tag}")
        dofs = fem.locate_dofs_topological(V.sub(sub), fdim, facets)
        bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V.sub(sub)))

    mu = E_MAT / (2.0 * (1.0 + NU))
    lmb = E_MAT * NU / (1.0 - NU ** 2)          # plane stress

    def eps(u):
        return ufl.sym(ufl.grad(u))

    def sig(u):
        return lmb * ufl.tr(eps(u)) * ufl.Identity(2) + 2.0 * mu * eps(u)

    opsi = {"ksp_type": "preonly", "pc_type": "lu"}

    def selesaikan_linear(bentuk_a, bentuk_L, bcs_, prefix):
        """LinearProblem yang bekerja di rilis dengan dan tanpa prefix wajib."""
        try:
            return LinearProblem(bentuk_a, bentuk_L, bcs=bcs_,
                                 petsc_options_prefix=prefix,
                                 petsc_options=opsi).solve()
        except TypeError:
            return LinearProblem(bentuk_a, bentuk_L, bcs=bcs_,
                                 petsc_options=opsi).solve()

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    t = fem.Constant(domain, PETSc.ScalarType((0.0, SIG0)))
    a = ufl.inner(sig(u), eps(v)) * ufl.dx
    Lf = ufl.dot(t, v) * ds(TAG_TOP)
    # Beban biaksial (biaksial.py): traksi sigma_xx = sx_rasio * sigma_0 di tepi kanan.
    # Kasus lain tidak memiliki sx_rasio, jadi bentuk lemahnya tidak berubah.
    sx = G.KASUS[nama].get("sx_rasio", 0.0)
    if sx:
        t_r = fem.Constant(domain, PETSc.ScalarType((sx * SIG0, 0.0)))
        Lf = Lf + ufl.dot(t_r, v) * ds(TAG_RIGHT)
    uh = selesaikan_linear(a, Lf, bcs, "geom_utama_")

    def proyeksi(ekspr, prefix):
        p, q = ufl.TrialFunction(Vs), ufl.TestFunction(Vs)
        return selesaikan_linear(ufl.inner(p, q) * ufl.dx,
                                 ufl.inner(ekspr, q) * ufl.dx, [], prefix)

    s = sig(uh)
    sxx = proyeksi(s[0, 0], "geom_sxx_").x.array.copy()
    syy = proyeksi(s[1, 1], "geom_syy_").x.array.copy()
    sxy = proyeksi(s[0, 1], "geom_sxy_").x.array.copy()

    xy = Vs.tabulate_dof_coordinates()[:, :2].copy()
    Vu = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    ui = fem.Function(Vu)
    ui.interpolate(uh)
    uv = ui.x.array.reshape(-1, 2)

    hasil = dict(nodes=xy, ux_fem=uv[:, 0].copy(), uy_fem=uv[:, 1].copy(),
                 sxx_fem=sxx, syy_fem=syy, sxy_fem=sxy,
                 E=E_MAT, nu=NU, sigma0=SIG0, L=L, H=L,
                 kasus=nama, fem_degree=FEM_DEGREE,
                 lc_fitur=LC_FITUR if lc_fitur is None else lc_fitur,
                 lc_jauh=lc_jauh_baku(L) if lc_jauh is None else lc_jauh)
    if tulis:
        os.makedirs(REF_DIR, exist_ok=True)
        p = os.path.join(REF_DIR, f"{nama}.npz")
        np.savez_compressed(p, **hasil)
        print(f"  ditulis: {p}")
    return hasil


# ----------------------------------------------------------------------
def perintah_mesh(nama):
    L = G.KASUS[nama]["L"]
    print(f"=== {nama}: {G.KASUS[nama]['nama']} ===")
    xy, n_el = buat_mesh(nama)
    st = statistik_mesh(nama, xy, n_el)
    print(f"  node                 : {st['n_node']}")
    print(f"  elemen segitiga      : {st['n_el']}")
    print(f"  x maks, y maks       : {st['x_maks']:.6f}, {st['y_maks']:.6f} mm "
          f"terhadap L = {L}")
    print(f"  node di dalam fitur  : {st['node_dalam_fitur']}  "
          f"{'OK' if st['node_dalam_fitur'] == 0 else 'GAGAL'}")
    print(f"  node terdekat ke apeks: {st['jarak_node_ke_apeks']:.6e} mm")
    print(f"  luas domain analitik : {st['luas_exact']:.6f} mm2")
    return st


def perintah_konvergensi(nama):
    """Tiga tingkat kehalusan; SCF harus mendatar sebelum referensi dipakai.

    Tangganya berpusat pada LC_FITUR, yaitu (2 x LC, LC, LC / 2), sehingga
    menyetel LC_FITUR menggeser seluruh tangga. Dengan nilai baku 0.02 mm
    tangganya 0.04, 0.02, 0.01 mm.
    """
    lc0 = LC_FITUR
    print(f"=== konvergensi mesh: {nama} ===")
    print(f"{'lc_fitur':>9s} {'node':>9s} {'SCF':>10s} {'selisih':>10s}")
    prev = None
    for lc in (2.0 * lc0, lc0, 0.5 * lc0):
        h = selesaikan(nama, lc_fitur=lc, tulis=False)
        scf = float(h["syy_fem"].max() / SIG0)
        d = "-" if prev is None else f"{100 * abs(scf - prev) / prev:.3f} %"
        print(f"{lc:9.4f} {len(h['nodes']):9d} {scf:10.4f} {d:>10s}")
        prev = scf
    kt = G.KASUS[nama]["kt_analitik"]
    if kt is not None:
        print(f"{G.nama_analitik(nama)} pelat tak hingga: {kt:.2f}")
    print("Referensi layak dipakai bila selisih antar tingkat terakhir "
          "di bawah 0.5 %.")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    cmd, nama = sys.argv[1], sys.argv[2]
    for n in G.perluas(nama):
        if cmd == "mesh":
            perintah_mesh(n)
        elif cmd == "solve":
            print(f"=== {n}: {G.KASUS[n]['nama']} ===")
            h = selesaikan(n)
            print(f"  node {len(h['nodes'])}, SCF FEM "
                  f"{float(h['syy_fem'].max() / SIG0):.4f}")
        elif cmd == "konvergensi":
            perintah_konvergensi(n)
        else:
            raise SystemExit(f"perintah tidak dikenal: {cmd}")


if __name__ == "__main__":
    main()
