"""Referensi FEM cadangan dengan scikit-fem, dipakai hanya bila FEniCSx tidak ada.

Ini BUKAN pengganti `referensi_fem.py`. Geometri dan meshnya dibangun oleh
fungsi yang sama persis, yaitu `referensi_fem.bangun_geometri`, yang hanya
memerlukan gmsh. Yang berbeda hanya solvernya: scikit-fem, P2 untuk
perpindahan dan proyeksi L2 ke P1 untuk tegangan, sama seperti kontrak npz
yang dipakai seluruh berkas lain.

Berkas ini ada karena satu alasan praktis: dolfinx tidak dapat dipasang di
lingkungan tempat analisis DEM dijalankan, sementara kedua kasus ellips 6 mm
menunggu referensi. Supaya hasilnya tetap dapat dipercaya, solver ini wajib
lulus uji silang terhadap referensi FEniCSx yang sudah ada sebelum dipakai
pada kasus yang belum punya referensi. Uji itu ada di perintah `silang`.

    python referensi_skfem.py silang <kasus>   bandingkan terhadap referensi
                                               FEniCSx yang sudah ada
    python referensi_skfem.py konvergensi <kasus>
    python referensi_skfem.py solve <kasus>    tulis referensi/<kasus>.npz
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import geom_model as G            # noqa: E402
import referensi_fem as RF        # noqa: E402

E_MAT, NU, SIG0 = G.MAT["E"], G.MAT["nu"], G.MAT["sigma0"]
REF_DIR = os.path.join(HERE, "referensi")


def mesh_gmsh(nama, lc_fitur=None, lc_jauh=None):
    """Mesh segitiga orde 1 dari geometri yang sama dengan referensi_fem."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(nama)
    RF.bangun_geometri(gmsh, nama, lc_fitur, lc_jauh)
    gmsh.model.mesh.generate(2)
    tag, coord, _ = gmsh.model.mesh.getNodes()
    xy = coord.reshape(-1, 3)[:, :2]
    urut = np.argsort(tag)
    peta = np.zeros(int(tag.max()) + 1, dtype=np.int64)
    peta[tag[urut]] = np.arange(len(tag))
    xy = xy[urut]
    tipe, _, simpul = gmsh.model.mesh.getElements(dim=2)
    tri = None
    for t, s in zip(tipe, simpul):
        if t == 2:
            tri = peta[np.asarray(s, dtype=np.int64)].reshape(-1, 3)
    gmsh.finalize()
    if tri is None:
        raise SystemExit("tidak ada elemen segitiga")
    return xy, tri


def selesaikan(nama, lc_fitur=None, lc_jauh=None, tulis=False):
    from skfem import (MeshTri, Basis, ElementTriP1, ElementTriP2,
                       ElementVector, BilinearForm, LinearForm, asm, condense,
                       solve, FacetBasis)
    from skfem.helpers import sym_grad, ddot, eye, trace

    case = G.KASUS[nama]
    L = case["L"]
    xy, tri = mesh_gmsh(nama, lc_fitur, lc_jauh)
    m = MeshTri(xy.T.copy(), tri.T.copy())

    e = ElementVector(ElementTriP2())
    basis = Basis(m, e)
    mu = E_MAT / (2.0 * (1.0 + NU))
    lam = E_MAT * NU / (1.0 - NU ** 2)          # tegangan bidang

    def sigma(u):
        eps = sym_grad(u)
        return 2.0 * mu * eps + eye(lam * trace(eps), 2)

    @BilinearForm
    def kaku(u, v, w):
        return ddot(sigma(u), sym_grad(v))

    tol = 1e-9 * L
    fb = FacetBasis(m, e, facets=m.facets_satisfying(lambda x: x[1] > L - tol))

    @LinearForm
    def beban(v, w):
        return SIG0 * v[1]

    K = asm(kaku, basis)
    f = asm(beban, fb)

    # u_x = 0 di x = 0, u_y = 0 di y = 0
    dkiri = basis.get_dofs(lambda x: np.abs(x[0]) < tol)
    dbawah = basis.get_dofs(lambda x: np.abs(x[1]) < tol)
    tetap = np.concatenate([dkiri.all("u^1"), dbawah.all("u^2")])
    u = solve(*condense(K, f, D=tetap))

    # Proyeksi L2 tegangan ke P1. Kedua basis dibuat dengan intorder yang sama,
    # karena skfem menolak merakit sebuah form dengan medan yang titik
    # integrasinya berbeda dari basisnya.
    ORDE = 4
    bq = Basis(m, e, intorder=ORDE)
    bp1 = Basis(m, ElementTriP1(), intorder=ORDE)
    uq = bq.interpolate(u)
    Mm = asm(BilinearForm(lambda p, q, w: p * q), bp1)
    komp = {}
    for nm, (i, j) in (("sxx", (0, 0)), ("syy", (1, 1)), ("sxy", (0, 1))):
        @LinearForm
        def rhs(v, w, i=i, j=j):
            return sigma(w["uh"])[i, j] * v
        komp[nm] = solve(Mm, asm(rhs, bp1, uh=uq))

    # Perpindahan di node P1 dibaca langsung dari dof simpul P2, bukan
    # diproyeksikan: untuk Lagrange P2 nilai di simpul memang dof-nya sendiri,
    # jadi pembacaan ini eksak dan tidak menambah galat proyeksi.
    uv = u[basis.nodal_dofs].T.copy()

    hasil = dict(nodes=m.p.T.copy(), ux_fem=uv[:, 0].copy(), uy_fem=uv[:, 1].copy(),
                 sxx_fem=komp["sxx"], syy_fem=komp["syy"], sxy_fem=komp["sxy"],
                 elements=m.t.T.copy(),
                 E=E_MAT, nu=NU, sigma0=SIG0, L=L, H=L, kasus=nama,
                 solver="scikit-fem P2", fem_degree=2,
                 lc_fitur=RF.LC_FITUR if lc_fitur is None else lc_fitur)
    if tulis:
        os.makedirs(REF_DIR, exist_ok=True)
        p = os.path.join(REF_DIR, f"{nama}.npz")
        np.savez_compressed(p, **hasil)
        print(f"  ditulis: {p}")
    return hasil


def perintah_silang(nama):
    """Uji silang terhadap referensi FEniCSx yang sudah ada untuk kasus ini."""
    p = os.path.join(REF_DIR, f"{nama}.npz")
    if not os.path.exists(p):
        raise SystemExit(f"tidak ada referensi FEniCSx untuk {nama}")
    ref = np.load(p)
    if str(ref.get("solver", "")) .startswith("scikit"):
        raise SystemExit(f"{nama} sudah berisi referensi scikit-fem, "
                         "uji silang perlu referensi FEniCSx")
    h = selesaikan(nama)
    print(f"=== uji silang {nama}: scikit-fem terhadap FEniCSx ===")
    print(f"  node FEniCSx {len(ref['nodes'])}, node scikit-fem {len(h['nodes'])}")
    a = float(np.asarray(h["syy_fem"]).max() / SIG0)
    b = float(np.asarray(ref["syy_fem"]).max() / SIG0)
    print(f"  SCF scikit-fem {a:.4f}  FEniCSx {b:.4f}  "
          f"selisih {100 * abs(a - b) / b:.3f} %")
    # bandingkan pada garis ligamen, satu-satunya tempat kedua mesh sebanding
    for nm, kunci in (("sigma_yy", "syy_fem"), ("u_x", "ux_fem")):
        out = []
        for d in (ref, h):
            xy = np.asarray(d["nodes"], float)
            s = np.abs(xy[:, 1]) < 1e-8 * float(d["L"])
            o = np.argsort(xy[s, 0])
            out.append((xy[s, 0][o], np.asarray(d[kunci])[s][o]))
        x = np.geomspace(max(out[0][0][0], out[1][0][0]) * 1.001,
                         float(ref["L"]) * 0.999, 300)
        va = np.interp(x, *out[0])
        vb = np.interp(x, *out[1])
        r = float(np.linalg.norm(vb - va) / np.linalg.norm(va))
        print(f"  {nm:9s} sepanjang ligamen, L2 relatif {100 * r:.4f} %")
    return 0


def perintah_konvergensi(nama):
    lc0 = RF.LC_FITUR
    print(f"=== konvergensi scikit-fem: {nama} ===")
    print(f"{'lc_fitur':>9s} {'node':>9s} {'SCF':>10s} {'selisih':>10s}")
    prev = None
    for lc in (2.0 * lc0, lc0, 0.5 * lc0):
        h = selesaikan(nama, lc_fitur=lc)
        scf = float(np.asarray(h["syy_fem"]).max() / SIG0)
        d = "-" if prev is None else f"{100 * abs(scf - prev) / prev:.3f} %"
        print(f"{lc:9.4f} {len(h['nodes']):9d} {scf:10.4f} {d:>10s}")
        prev = scf
    kt = G.KASUS[nama]["kt_analitik"]
    if kt is not None:
        print(f"{G.nama_analitik(nama)} pelat tak hingga: {kt:.2f}")
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    cmd, nama = sys.argv[1], sys.argv[2]
    for n in G.perluas(nama):
        if cmd == "silang":
            perintah_silang(n)
        elif cmd == "konvergensi":
            perintah_konvergensi(n)
        elif cmd == "solve":
            print(f"=== {n}: {G.KASUS[n]['nama']} ===")
            h = selesaikan(n, tulis=True)
            print(f"  node {len(h['nodes'])}, SCF "
                  f"{float(np.asarray(h['syy_fem']).max() / SIG0):.4f}")
        else:
            raise SystemExit(f"perintah tidak dikenal: {cmd}")


if __name__ == "__main__":
    main()
