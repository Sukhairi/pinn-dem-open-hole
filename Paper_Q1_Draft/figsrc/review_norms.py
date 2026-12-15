"""Pre-review comment D: nodal versus area-weighted relative L2 errors and the relative energy-norm error
on the P2 reference mesh (circle, L/R=6), five seeds per formulation. Area weights are lumped from a
Delaunay triangulation of the FEM nodes with the hole masked (one third of each triangle area per vertex)."""
import os, json, statistics as st
import numpy as np
import numpy_dem as N, make_paper_figures as M
from fig_field_comparison import mlp_fields
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
r = M.ref("lingkaran6"); xy = r["nodes"]; tri = M.tri_masked(xy, 1.0, 1.0)
T = tri.triangles[~tri.mask]; x, y = xy[:, 0], xy[:, 1]
A = 0.5 * np.abs((x[T[:, 1]] - x[T[:, 0]]) * (y[T[:, 2]] - y[T[:, 0]]) - (x[T[:, 2]] - x[T[:, 0]]) * (y[T[:, 1]] - y[T[:, 0]]))
w = np.zeros(len(xy)); [np.add.at(w, T[:, k], A / 3) for k in range(3)]
E, nu = 71000.0, 0.33
print("area of triangulation", A.sum(), "exact", 36 - np.pi / 4)
def eps(s):  # plane-stress compliance
    return (s["sxx"] - nu * s["syy"]) / E, (s["syy"] - nu * s["sxx"]) / E, 2 * (1 + nu) * s["sxy"] / E
fem = dict(ux=r["ux_fem"], uy=r["uy_fem"], sxx=r["sxx_fem"], syy=r["syy_fem"], sxy=r["sxy_fem"])
def metrics(f):
    out = {}
    for q in ("ux", "uy", "syy"):
        d = f[q] - fem[q]
        out[q + "_nodal"] = 100 * np.linalg.norm(d) / np.linalg.norm(fem[q])
        out[q + "_area"] = 100 * np.sqrt((w * d ** 2).sum() / (w * fem[q] ** 2).sum())
    ds = {k: f[k] - fem[k] for k in ("sxx", "syy", "sxy")}
    e1, e2, g = eps(ds); f1, f2, fg = eps(fem)
    num = (w * (ds["sxx"] * e1 + ds["syy"] * e2 + ds["sxy"] * g)).sum()
    den = (w * (fem["sxx"] * f1 + fem["syy"] * f2 + fem["sxy"] * fg)).sum()
    out["energy"] = 100 * np.sqrt(num / den)
    return out
sets = {"PINN": [os.path.join(ROOT, "results", "fields", f"s3_produksi{'' if s == 0 else f'_seed{s}'}_net.pt") for s in range(5)],
        "VPINN": [os.path.join(ROOT, "VPINN", "results_V_matched", "fields", f"s1_L5_W64{'' if s == 0 else f'_seed{s}'}_net.pt") for s in range(5)],
        "DEM": list(range(5))}
res = {}
for k, items in sets.items():
    rows = [metrics(N.fields("lingkaran6", s, "log", xy_mm=xy) if k == "DEM" else mlp_fields(p, xy)) for s, p in enumerate(items)]
    res[k] = {m: st.median(rw[m] for rw in rows) for m in rows[0]}
    res[k + "_range"] = {m: (min(rw[m] for rw in rows), max(rw[m] for rw in rows)) for m in rows[0]}
for k in ("PINN", "VPINN", "DEM"):
    print(k, {m: round(v, 4) for m, v in res[k].items()})
json.dump(res, open(os.path.join(ROOT, "Paper_Q1_Draft", "review_data", "norms.json"), "w"), indent=1)
