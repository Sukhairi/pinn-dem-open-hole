"""Numbers added in revision 1 of the JoAAA manuscript, recomputed from the archived run records.

Writes to Paper_Q1_Draft/revision_data/ (created if absent):
  production_per_seed.csv      Table 3 per seed and Table S16; two one-sided tests against +-1 % (printed)
  thresholds_validation.txt    Table S17: confusion matrices and AUC of the gap and traction checks, held-out tests
  near_hole_energy_share.csv   Section 5.2: strain-energy share within r < 1.5R, 2R, 3R from the FEM references
  ratio_sweep_summary.csv      Table 5 and Table S18: per-seed SCF deviation of the domain-ratio sweep
  biaxial_runs.csv             Table 4 and Table S20 (needs the biaxial records in Geometri/hasil_geometri/biaksial6/)

Usage (from any folder):  python revision_analysis.py
Needs numpy, pandas, scipy and scikit-learn.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Delaunay
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]            # archive root (this file is in Paper_Q1_Draft/figsrc/)
OUT = ROOT / "Paper_Q1_Draft" / "revision_data"
OUT.mkdir(parents=True, exist_ok=True)
K_REF = 3.2453                                        # P2 reference SCF at L/R = 6
E, NU, S0 = 71000.0, 0.33, 60.0

# ---------------------------------------------------------------- production runs, per seed, TOST
rows = []
for s in range(5):
    r = json.load(open(ROOT / f"DEM/results_D_matched/runs/sS_tanh_seed{s}.json"))
    rows.append(("DEM", s, r["scf_dem"], r))
    f = "results/runs/s3_produksi.json" if s == 0 else f"results/runs/s3_produksi_seed{s}_solo.json"
    r = json.load(open(ROOT / f)); rows.append(("PINN-tanh", s, r["scf_pinn"], r))
    r = json.load(open(ROOT / f"results/runs_tune/t2_gelu_seed{s}.json")); rows.append(("PINN-GELU", s, r["scf_pinn"], r))
P = pd.DataFrame([dict(method=m, seed=s, Kt=kt, dK_signed=100 * (kt - K_REF) / K_REF, dK=100 * abs(kt - K_REF) / K_REF,
                       e_syy=100 * r["e_syy_fem"], e_ux=100 * r["e_u_fem"], wall=r["wall_time"]) for m, s, kt, r in rows])
P = P.sort_values(["method", "seed"]); P.to_csv(OUT / "production_per_seed.csv", index=False)


def tost_one(x, margin=1.0):
    x = np.asarray(x); n = len(x); se = x.std(ddof=1) / np.sqrt(n); mu = x.mean()
    return mu, max(1 - stats.t.cdf((mu + margin) / se, n - 1), stats.t.cdf((mu - margin) / se, n - 1))


print("== production runs, signed dK [%] against", K_REF)
for m in ("DEM", "PINN-tanh", "PINN-GELU"):
    mu, p = tost_one(P[P.method == m].dK_signed); print(f"  {m:10s} mean {mu:+.4f}  TOST p = {p:.2e}")
a = P[P.method == "DEM"].dK_signed.values; b = P[P.method == "PINN-GELU"].dK_signed.values
d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / 5, b.var(ddof=1) / 5; se = np.sqrt(va + vb)
dfw = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
p2 = max(1 - stats.t.cdf((d + 1) / se, dfw), stats.t.cdf((d - 1) / se, dfw)); h = stats.t.ppf(0.95, dfw) * se
print(f"  DEM - PINN-GELU {d:+.3f} %, 90 % interval [{d - h:.3f}, {d + h:.3f}], TOST p = {p2:.2e}")

# ---------------------------------------------------------------- checks of the energy form
D = pd.read_csv(ROOT / "Paper_Q1_Draft/review_data/runs_gap_traction_dump.csv")
D["scf_ref"] = D.scf_fem.fillna(K_REF)
D["dK"] = 100 * (D.scf - D.scf_ref).abs() / D.scf_ref
D["rgap"] = D.gap.abs() / D.Pi.abs()
D["transfer"] = D.trac.notna()
D["fail"] = (D.dK > 1.0) | D.scf.isna()
RATIO = {"lingkaran6": 6, "lingkaran12": 12, "lingkaran24": 24, "lingkaran48": 48, "lingkaran": 180}
PISTAR = {}
for c, L in RATIO.items():                             # admissible minimum: -W/2 from the FEM work of the load
    r = np.load(ROOT / f"Geometri/referensi/{c}.npz"); xy = r["nodes"]; top = np.isclose(xy[:, 1], L, atol=1e-9)
    o = np.argsort(xy[top, 0])
    PISTAR[c] = -0.5 * np.trapezoid(r["uy_fem"][top][o] / (S0 * L / E), xy[top, 0][o] / L)
PISTAR["lingkaran6_ablation"] = PISTAR["lingkaran6"]
for c in ("ellipsA6", "ellipsB6", "ellipsA", "ellipsB"):  # no stored energy: median of the runs within 1 %
    g = D[(D.case == c) & ~D.fail]; PISTAR[c] = (g if len(g) else D[D.case == c]).Pi.median()
D["below"] = ((D.Pi - D.case.map(PISTAR)) / D.case.map(PISTAR).abs() < -1e-4) | D.Pi.isna()
D["gflag"] = D.rgap > 1e-6


def cm(flag, lab):
    return f"TP {int((flag & lab).sum())}  FN {int((~flag & lab).sum())}  FP {int((flag & ~lab).sum())}  TN {int((~flag & ~lab).sum())}"


T = D[D.transfer].copy()
T["ratio"] = T.case.map({**RATIO, "ellipsA6": 6, "ellipsB6": 6, "ellipsA": 180, "ellipsB": 180})
A = D[~D.transfer]
g_hi = A[~A.fail & ~A.below].rgap.max(); g_lo = A[A.below & A.rgap.notna()].rgap.min(); thr_g = np.sqrt(g_hi * g_lo)
tr, te = T[T.ratio == 6], T[T.ratio > 6]
thr_t = tr[~tr.fail & ~tr.below].trac.max()
lines = [
    f"runs {len(D)}, failures (dK > 1 % or no finite field) {int(D.fail.sum())}",
    f"gap > 1e-6, all runs, label failure:   {cm(D.gflag, D.fail)}  AUC {roc_auc_score(D.fail, D.rgap.fillna(1e9)):.3f}",
    f"gap > 1e-6, all runs, label exploited: {cm(D.gflag, D.below)}  AUC {roc_auc_score(D.below, D.rgap.fillna(1e9)):.3f}",
    f"gap threshold fixed on stage 2: max sound {g_hi:.2e}, min exploited {g_lo:.2e}, threshold {thr_g:.2e}",
    f"  tested on {len(T)} transfer runs, label exploited: {cm(T.rgap > thr_g, T.below)}",
    f"traction > 0.091, {len(T)} transfer runs: {cm(T.trac > 0.091, T.fail)}  AUC {roc_auc_score(T.fail, T.trac):.3f}",
    f"traction threshold fixed at L/a = 6 ({len(tr)} runs): {thr_t:.4f}",
    f"  tested on {len(te)} held-out runs: {cm(te.trac > thr_t, te.fail)}  AUC {roc_auc_score(te.fail, te.trac):.3f}",
    f"  traction > 0.091 on the same held-out runs: {cm(te.trac > 0.091, te.fail)}",
]
(OUT / "thresholds_validation.txt").write_text("\n".join(lines) + "\n")
print("== checks\n  " + "\n  ".join(lines))

# ---------------------------------------------------------------- near-hole strain-energy share
def share(name, L, R=1.0):
    r = np.load(ROOT / f"Geometri/referensi/{name}.npz"); xy = r["nodes"]
    sx, sy, txy = r["sxx_fem"], r["syy_fem"], r["sxy_fem"]
    w = (sx ** 2 + sy ** 2 - 2 * NU * sx * sy + 2 * (1 + NU) * txy ** 2) / (2 * E)
    tri = Delaunay(xy).simplices; Pt = xy[tri]; cen = Pt.mean(1)
    keep = np.hypot(cen[:, 0], cen[:, 1]) > R * 1.0005; tri, Pt, cen = tri[keep], Pt[keep], cen[keep]
    area = 0.5 * np.abs((Pt[:, 1, 0] - Pt[:, 0, 0]) * (Pt[:, 2, 1] - Pt[:, 0, 1]) - (Pt[:, 2, 0] - Pt[:, 0, 0]) * (Pt[:, 1, 1] - Pt[:, 0, 1]))
    we = w[tri].mean(1) * area; rc = np.hypot(cen[:, 0], cen[:, 1])
    out = dict(case=name, L=L, area=area.sum(), area_exact=L * L - np.pi * R * R / 4)
    for k in (1.5, 2, 3):
        out[f"share_r<{k}R"] = we[rc < k * R].sum() / we.sum()
    out["share_2R_times_(L/R)^2"] = out["share_r<2R"] * L ** 2
    return out


cases = list(RATIO.items()) + ([("biaksial6", 6)] if (ROOT / "Geometri/referensi/biaksial6.npz").exists() else [])
S = pd.DataFrame([share(c, L) for c, L in cases]); S.to_csv(OUT / "near_hole_energy_share.csv", index=False)
print("== energy share within r < 2R\n" + S[["case", "share_r<2R", "share_2R_times_(L/R)^2"]].to_string(index=False))

# ---------------------------------------------------------------- domain-ratio sweep, short schedule
Rr = D[D.file.str.contains(r"lingkaran\d*/lingkaran\d*_pendek_seed\d", regex=True)].copy()
Rr["L"] = Rr.case.map(RATIO); Rr["sdK"] = 100 * (Rr.scf - Rr.scf_fem) / Rr.scf_fem
Rr[["L", "seed", "scf", "scf_fem", "sdK", "dK", "e_syy", "trac"]].sort_values(["L", "seed"]).to_csv(OUT / "ratio_sweep_summary.csv", index=False)
print("== ratio sweep: median dK and seeds within 1 %")
print(Rr.groupby("L").agg(dK_med=("dK", "median"), within=("dK", lambda x: int((x <= 1).sum()))).to_string())

# ---------------------------------------------------------------- biaxial runs
bdir = ROOT / "Geometri/hasil_geometri/biaksial6"
brows = []
for f in sorted(glob.glob(str(bdir / "biaksial6_*seed*.json"))):
    if "_cepat_" in f:
        continue
    r = json.load(open(f)); pinn = "pinn" in Path(f).name
    kt = r["scf_crown"] if pinn else r["scf_busur"]; kf = r["scf_fem_crown"] if pinn else r["scf_fem"]
    brows.append(dict(method="PINN-GELU" if pinn else "DEM", seed=r["seed"], Kt=kt, Kt_fem=kf, sdK=100 * (kt - kf) / kf,
                      e_syy=100 * r["e_syy"], e_ux=100 * r["e_ux"], trac=r["trac_fitur_rms"],
                      rgap=abs(r["Pi_selisih"] / r["Pi_final"]) if "Pi_selisih" in r else np.nan, wall=r["wall_time"]))
if brows:
    B = pd.DataFrame(brows).sort_values(["method", "seed"]); B.to_csv(OUT / "biaxial_runs.csv", index=False)
    print("== biaxial: median |dK| [%], median wall [s]")
    print(B.assign(adK=B.sdK.abs()).groupby("method").agg(dK=("adK", "median"), dK_max=("adK", "max"), wall=("wall", "median")).to_string())
print(f"written to {OUT}")
