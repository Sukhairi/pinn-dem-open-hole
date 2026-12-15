import sys, numpy as np, csv
sys.path.insert(0, ".")
import numpy_dem as N, geom_model as G
G_dir = N.GEO
ref = np.load(f"{G_dir}/referensi/lingkaran6.npz")
xy = ref["nodes"]
f = N.fields("lingkaran6", 0, "log", xy_mm=xy)
rl2 = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
print("lingkaran6 log s0  e_syy %.4f %%  e_ux %.4f %%" % (100*rl2(f["syy"], ref["syy_fem"]), 100*rl2(f["ux"], ref["ux_fem"])))
f2 = N.fields("lingkaran6", 0, "baku", xy_mm=xy)
print("lingkaran6 baku s0 e_syy %.4f %%" % (100*rl2(f2["syy"], ref["syy_fem"])))
# profile csv
rows = list(csv.DictReader(open(f"{G_dir}/profil/lingkaran6_ligamen.csv")))
s = np.array([float(r["s"]) for r in rows]); sd = np.array([float(r["syy_dem"]) for r in rows])
for an in ("log", "baku"):
    ff = N.fields("lingkaran6", 0, an, xy_mm=np.c_[s, np.zeros_like(s)])
    print(an, "max abs diff vs profile csv syy_dem: %.3e MPa" % np.abs(ff["syy"] - sd).max())
