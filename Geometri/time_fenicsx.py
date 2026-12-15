"""Waktu solve referensi FEniCSx P2 untuk paragraf 'Cost relative to the finite element reference'.

Mengulang persis `referensi_fem.selesaikan` (geometri, mesh, BC, P2, proyeksi tegangan L2 ke P1)
dengan pencatat waktu per tahap, tanpa menulis npz referensi. Mesh sama dengan referensi paper:
LC_FITUR = 0.01 mm, LC_JAUH = L/30 = 0.2 mm, 22 689 node P1.

Jalankan di environment fenicsx-pinns (WSL), dari folder Geometri:
    OMP_NUM_THREADS=1 python time_fenicsx.py lingkaran6 --ulang 5
Hasil dicetak dan ditulis ke referensi/waktu_fenicsx_<kasus>.json
"""
import argparse, json, os, platform, statistics, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("LC_FITUR", "0.01")
import geom_model as G          # noqa: E402
import referensi_fem as RF      # noqa: E402


def satu_run(nama, lc_fitur):
    import gmsh, ufl
    from mpi4py import MPI
    from petsc4py import PETSc
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    try:
        from dolfinx.io import gmshio
    except ImportError:
        from dolfinx.io import gmsh as gmshio

    T = {}
    t0 = time.perf_counter()
    L = G.KASUS[nama]["L"]
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.add(nama)
    RF.bangun_geometri(gmsh, nama, lc_fitur, None)
    gmsh.model.mesh.generate(2)
    md = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
    gmsh.finalize()
    domain, facet_tags = (md.mesh, md.facet_tags) if hasattr(md, "mesh") else (md[0], md[2])
    t1 = time.perf_counter(); T["mesh"] = t1 - t0

    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
    Vs = fem.functionspace(domain, ("Lagrange", 1))
    fdim = domain.topology.dim - 1
    bcs = []
    for tag, sub in ((RF.TAG_BOT, 1), (RF.TAG_LEFT, 0)):
        dofs = fem.locate_dofs_topological(V.sub(sub), fdim, facet_tags.find(tag))
        bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V.sub(sub)))
    mu = RF.E_MAT / (2.0 * (1.0 + RF.NU)); lmb = RF.E_MAT * RF.NU / (1.0 - RF.NU ** 2)
    eps = lambda u: ufl.sym(ufl.grad(u))
    sig = lambda u: lmb * ufl.tr(eps(u)) * ufl.Identity(2) + 2.0 * mu * eps(u)
    opsi = {"ksp_type": "preonly", "pc_type": "lu"}

    def lin(a, l, b, pre):
        try:
            return LinearProblem(a, l, bcs=b, petsc_options_prefix=pre, petsc_options=opsi).solve()
        except TypeError:
            return LinearProblem(a, l, bcs=b, petsc_options=opsi).solve()

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    t = fem.Constant(domain, PETSc.ScalarType((0.0, RF.SIG0)))
    uh = lin(ufl.inner(sig(u), eps(v)) * ufl.dx, ufl.dot(t, v) * ds(RF.TAG_TOP), bcs, "w_utama_")
    t2 = time.perf_counter(); T["assemble_solve"] = t2 - t1

    def proj(e, pre):
        p, q = ufl.TrialFunction(Vs), ufl.TestFunction(Vs)
        return lin(ufl.inner(p, q) * ufl.dx, ufl.inner(e, q) * ufl.dx, [], pre)
    s = sig(uh)
    syy = proj(s[1, 1], "w_syy_").x.array.copy()
    proj(s[0, 0], "w_sxx_"); proj(s[0, 1], "w_sxy_")
    t3 = time.perf_counter(); T["stress_recovery"] = t3 - t2
    T["total"] = t3 - t0
    T["n_nodes_P1"] = int(Vs.dofmap.index_map.size_global)
    T["n_dofs_P2"] = int(V.dofmap.index_map.size_global * 2)
    T["scf"] = float(syy.max() / RF.SIG0)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kasus", nargs="?", default="lingkaran6")
    ap.add_argument("--ulang", type=int, default=5)
    ap.add_argument("--lc", type=float, default=float(os.environ["LC_FITUR"]))
    a = ap.parse_args()
    satu_run(a.kasus, a.lc)          # pemanasan: JIT/kompilasi form FFCx tidak ikut dihitung
    runs = [satu_run(a.kasus, a.lc) for _ in range(a.ulang)]
    med = {k: statistics.median(r[k] for r in runs) for k in ("mesh", "assemble_solve", "stress_recovery", "total")}
    cpu = platform.processor()
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    out = dict(kasus=a.kasus, lc_fitur=a.lc, ulang=a.ulang, median_s=med,
               runs_total_s=[round(r["total"], 3) for r in runs],
               n_nodes_P1=runs[0]["n_nodes_P1"], n_dofs_P2=runs[0]["n_dofs_P2"], scf=runs[0]["scf"],
               cpu=cpu, omp_threads=os.environ.get("OMP_NUM_THREADS", "tidak diset"))
    print(json.dumps(out, indent=2))
    p = os.path.join(HERE, "referensi", f"waktu_fenicsx_{a.kasus}.json")
    json.dump(out, open(p, "w"), indent=2); print("ditulis:", p)


if __name__ == "__main__":
    main()
