"""Evaluation (inference) time of the trained networks on the 22,689 nodes of the P2 reference mesh
(circular hole, L/R = 6), stresses included (four extra passes, central differences).
Used for the paragraph 'Cost relative to the finite element reference' of the paper.
Run from this folder:  python3 time_inference.py
"""
import os, time
import numpy as np
import numpy_dem as N, geom_model as G
from fig_field_comparison import MLP, mlp_fields, PINN_PT, VPINN_PT
r = np.load(os.path.join(N.GEO, "referensi", "lingkaran6.npz")); xy = r["nodes"]

def med(f, n=7):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))

g, _, _ = G.domain_points(G.KASUS["lingkaran6"], 8, 8, 4, 2.0)
dem = N.Net(os.path.join(N.GEO, "hasil_geometri", "lingkaran6", "lingkaran6_seed0.pt"), g, "log")
print("PINN  fields on nodes [s]:", med(lambda: mlp_fields(PINN_PT, xy)))
print("VPINN fields on nodes [s]:", med(lambda: mlp_fields(VPINN_PT, xy)))
print("DEM   fields on nodes [s]:", med(lambda: N.fields("lingkaran6", 0, "log", xy_mm=xy)))
print("DEM   forward pass only [s]:", med(lambda: dem(xy / 6.0)))
