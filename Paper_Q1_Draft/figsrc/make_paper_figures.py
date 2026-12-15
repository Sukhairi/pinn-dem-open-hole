"""Regenerate every result figure of main.tex from stored data.

Run from this folder:  python3 make_paper_figures.py [all|mesh|maps|profiles|gap|seeds|scale|ratio|capacity]
Needs numpy, matplotlib, scipy-free. Torch is NOT needed (numpy_dem.py reads the .pt files).
Writes vector PDFs to ../figures/ and the numbers quoted in captions to ../figures/figure_numbers.json.
"""
import csv, glob, json, os, sys
import numpy as np
from style import *
import numpy_dem as N
import geom_model as G
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

GEO = N.GEO
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
NUMS = os.path.join(OUT, "figure_numbers.json")
CASES = [("lingkaran6", "Circular hole", 1.0, 1.0), ("ellipsA6", "Ellipse A, $a/b=2$", 1.0, 0.5),
         ("ellipsB6", "Ellipse B, $a/b=0.5$", 1.0, 2.0)]
K_FEM_P2 = {"lingkaran6": 3.2448}

def nums(update=None):
    d = json.load(open(NUMS)) if os.path.exists(NUMS) else {}
    if update: d.update(update); json.dump(d, open(NUMS, "w"), indent=1)
    return d

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name + ".pdf"); fig.savefig(p); plt.close(fig); print("wrote", p)

def ref(case): return np.load(f"{GEO}/referensi/{case}.npz")
rl2 = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))

def tri_masked(xy, a, b):
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1]); t = tri.triangles
    x, y = xy[:, 0], xy[:, 1]
    inside = lambda px, py: (px / a) ** 2 + (py / b) ** 2 < 1 - 1e-12
    m = inside(x[t].mean(1), y[t].mean(1))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m |= inside(0.5 * (x[t[:, i]] + x[t[:, j]]), 0.5 * (y[t[:, i]] + y[t[:, j]]))
    tri.set_mask(m); return tri

def hole_patch(ax, a, b):
    th = np.linspace(0, np.pi / 2, 200)
    ax.fill(np.r_[0, a * np.cos(th), 0], np.r_[0, b * np.sin(th), 0], color="white", zorder=3, lw=0)
    ax.plot(a * np.cos(th), b * np.sin(th), color="0.35", lw=0.6, zorder=4)

# ---------------------------------------------------------------- mesh
def fig_mesh():
    r = ref("lingkaran6"); xy = r["nodes"]; tri = tri_masked(xy, 1, 1)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.3))
    for ax, lim in zip(axs, (6.0, 2.0)):
        ax.triplot(tri, color="0.25", lw=0.12 if lim > 3 else 0.3, rasterized=True)
        hole_patch(ax, 1, 1)
        ax.set_xlim(-0.05 * lim, lim); ax.set_ylim(-0.05 * lim, lim); ax.set_aspect("equal")
        ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
    panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
    save(fig, "fig_mesh_reference"); nums({"mesh_nodes": int(len(xy))})

# ---------------------------------------------------------------- maps
def fig_maps():
    cap = {"lingkaran6": None, "ellipsA6": 180.0, "ellipsB6": None}
    fig, axs = plt.subplots(3, 3, figsize=(W2, 7.0), constrained_layout=True)
    out = {}
    for row, (case, title, a, b) in enumerate(CASES):
        r = ref(case); xy = r["nodes"]; tri = tri_masked(xy, a, b)
        f = N.fields(case, 0, "log", xy_mm=xy)
        fem, dem = r["syy_fem"], f["syy"]; d = dem - fem
        hi = max(fem.max(), dem.max()) if cap[case] is None else cap[case]
        lo = min(fem.min(), dem.min()); lo = 10.0 * np.floor(lo / 10.0); lev = lo + (hi - lo) * np.linspace(0, 1, 28) ** 1.7
        out[case] = dict(e_syy_pct=100 * rl2(dem, fem), e_ux_pct=100 * rl2(f["ux"], r["ux_fem"]),
                         max_abs_diff_MPa=float(np.abs(d).max()), peak_fem_MPa=float(fem.max()),
                         peak_dem_MPa=float(dem.max()))
        for col, (v, t) in enumerate(((dem, "DEM"), (fem, "FEM"))):
            ax = axs[row, col]
            cf = ax.tricontourf(tri, v, levels=lev, cmap="viridis", extend="max" if cap[case] else "neither"); cf.set_edgecolor("face"); cf.set_rasterized(True)
            hole_patch(ax, a, b); ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
            ax.set_title(t if row == 0 else "", fontsize=8.5)
            ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
        cb = fig.colorbar(cf, ax=axs[row, :2], fraction=0.035, pad=0.02, shrink=0.9)
        cb.set_label(r"$\sigma_{yy}$ [MPa]"); cb.set_ticks(lev[::5].round(0)); cb.set_ticklabels([f"{v:.0f}" for v in lev[::5]])
        m = float(np.abs(d).max())
        ax = axs[row, 2]
        cd = ax.tricontourf(tri, d, levels=np.linspace(-m, m, 41), cmap="RdBu_r"); cd.set_edgecolor("face"); cd.set_rasterized(True)
        hole_patch(ax, a, b); ax.set_aspect("equal"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
        ax.set_title("DEM $-$ FEM" if row == 0 else "", fontsize=8.5)
        ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
        cb2 = fig.colorbar(cd, ax=ax, fraction=0.046, pad=0.04); cb2.set_label(r"$\Delta\sigma_{yy}$ [MPa]")
        cb2.locator = matplotlib.ticker.MaxNLocator(5, symmetric=True); cb2.update_ticks()
        axs[row, 0].text(-0.42, 0.5, title, rotation=90, transform=axs[row, 0].transAxes, va="center", ha="center", fontsize=8.5, fontweight="bold")
    for k, ax in enumerate(axs.flat): panel_label(ax, f"({'abcdefghi'[k]})", dx=-0.0, dy=1.02) if False else None
    save(fig, "fig_maps_syy"); nums({"maps": out})

# ---------------------------------------------------------------- profiles
def fig_profiles():
    fig, axs = plt.subplots(3, 4, figsize=(W2, 5.6), gridspec_kw=dict(wspace=0.42, hspace=0.5))
    chk = {}
    for row, (case, title, a, b) in enumerate(CASES):
        for k, (fn, xl, cols) in enumerate((("ligamen", "$x$ [mm]  ($y=0$)", (("syy", r"$\sigma_{yy}$ [MPa]"), ("ux", "$u_x$ [mm]"))),
                                            ("sumbu", "$y$ [mm]  ($x=0$)", (("syy", r"$\sigma_{yy}$ [MPa]"), ("uy", "$u_y$ [mm]"))))):
            rows = list(csv.DictReader(open(f"{GEO}/profil/{case}_{fn}.csv")))
            s = np.array([float(q["s"]) for q in rows])
            for j, (key, yl) in enumerate(cols):
                ax = axs[row, 2 * k + j]
                ax.plot(s, [float(q[key + "_fem"]) for q in rows], color=C_FEM, lw=1.6, label="FEM")
                ax.plot(s, [float(q[key + "_dem"]) for q in rows], color=C_DEM, lw=1.0, ls=(0, (4, 2)), label="DEM")
                if case == "lingkaran6" and fn == "ligamen" and key + "_ana" in rows[0]:
                    ax.plot(s, [float(q[key + "_ana"]) for q in rows], color=C_ANA, lw=0.9, ls=":", label="Kirsch")
                ax.set_xlabel(xl); ax.set_ylabel(yl)
                if key in ("ux", "uy"): ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
                if row == 0 and k == 0 and j == 0: ax.legend(loc="upper right")
        axs[row, 0].text(-0.55, 0.5, title, rotation=90, transform=axs[row, 0].transAxes, va="center", ha="center", fontsize=8.5, fontweight="bold")
        # consistency check of stored CSV against the numpy port
        rows = list(csv.DictReader(open(f"{GEO}/profil/{case}_ligamen.csv"))); s = np.array([float(q["s"]) for q in rows])
        f = N.fields(case, 0, "log", xy_mm=np.c_[s, np.zeros_like(s)])
        chk[case] = float(np.abs(f["syy"] - np.array([float(q["syy_dem"]) for q in rows])).max())
    save(fig, "fig_profiles"); nums({"profile_csv_vs_port_max_abs_MPa": chk}); print("profile check", chk)

# ---------------------------------------------------------------- gap and seeds
def all_runs():
    res = []
    for case in ("ellipsA6", "ellipsB6"):
        r = ref(case); xy = r["nodes"]
        for an in ("baku", "log"):
            for sd in range(5):
                suf = "" if an == "log" else f"_{an}"
                j = json.load(open(f"{GEO}/hasil_geometri/{case}/{case}{suf}_seed{sd}.json"))
                f = N.fields(case, sd, an, xy_mm=xy)
                res.append(dict(case=case, ansatz=an, seed=sd, e_syy=100 * rl2(f["syy"], r["syy_fem"]),
                                gap=float(j["Pi_selisih"]), json_e_syy=100 * j["e_syy"]))
    return res

def fig_gap_and_seeds():
    runs = all_runs(); nums({"runs": runs})
    # ---- gap figure
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(wspace=0.32))
    r = ref("ellipsA6"); xy = r["nodes"]; m = (np.abs(xy[:, 1]) < 1e-9) & (xy[:, 0] <= 3.0); o = np.argsort(xy[m, 0])
    pts = xy[m][o]; fem = r["syy_fem"][m][o]
    for (an, sd, col, lab, ls) in (("log", 0, C_DEM, "log map (seed 0)", "-"), ("baku", 0, C_ANA, "standard map, passing (seed 0)", "--"),
                                  ("baku", 1, C_BAD, "standard map, exploited (seed 1)", "-")):
        f = N.fields("ellipsA6", sd, an, xy_mm=pts)
        axs[0].semilogy(pts[:, 0], np.maximum(np.abs(f["syy"] - fem) / 60.0, 1e-7), color=col, ls=ls, lw=1.2, label=lab)
    axs[0].set_xlabel("$x$ [mm]  (ligament, $y=0$)"); axs[0].set_ylabel(r"$|\Delta\sigma_{yy}|/\sigma_0$"); axs[0].legend(loc="upper right")
    panel_label(axs[0], "(a)")
    for case, mk in (("ellipsA6", "o"), ("ellipsB6", "s")):
        for an, fc in (("baku", None), ("log", None)):
            sel = [q for q in runs if q["case"] == case and q["ansatz"] == an]
            col = C_BAD if an == "baku" else C_DEM
            axs[1].scatter([max(abs(q["gap"]), 1e-16) for q in sel], [q["e_syy"] for q in sel], marker=mk, s=22,
                           facecolor=col if an == "baku" else "none", edgecolor=col, lw=0.9, zorder=3,
                           label=f"{'Ellipse A' if case=='ellipsA6' else 'Ellipse B'}, {'standard' if an=='baku' else 'log'} map")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel(r"quadrature gap $|\hat\Pi_{h/3}-\hat\Pi_h|$ (floored at $10^{-16}$)"); axs[1].set_ylabel(r"$e_{\sigma_{yy}}$ [%]")
    axs[1].legend(loc="lower right", fontsize=6.5); panel_label(axs[1], "(b)")
    save(fig, "fig_quadrature_gap_real")
    # ---- seeds figure
    fig, ax = plt.subplots(figsize=(W1 * 1.55, 2.7))
    rows = [("ellipsA6", "baku", "Ellipse A, standard map"), ("ellipsA6", "log", "Ellipse A, log map"),
            ("ellipsB6", "baku", "Ellipse B, standard map"), ("ellipsB6", "log", "Ellipse B, log map")]
    for i, (c, an, lab) in enumerate(rows[::-1]):
        sel = [q for q in runs if q["case"] == c and q["ansatz"] == an]
        for q in sel:
            bad = q["e_syy"] > 1.0
            ax.scatter(q["e_syy"], i, s=24, marker="o", facecolor=C_BAD if bad else "none", edgecolor=C_BAD if bad else C_DEM, lw=1.0, zorder=3)
    ax.set_yticks(range(4)); ax.set_yticklabels([r[2] for r in rows[::-1]]); ax.set_xscale("log")
    ax.set_xlabel(r"$e_{\sigma_{yy}}$ [%], one marker per seed"); ax.set_ylim(-0.6, 3.6)
    ax.scatter([], [], s=24, facecolor="none", edgecolor=C_DEM, label="$e_{\\sigma_{yy}}\\leq 1\\,\\%$"); ax.scatter([], [], s=24, color=C_BAD, label="$e_{\\sigma_{yy}}>1\\,\\%$ (exploited)")
    ax.legend(loc="lower right", fontsize=6.5); ax.grid(axis="x", lw=0.3, alpha=0.5)
    save(fig, "fig_seed_robustness_real")

# ---------------------------------------------------------------- scale
def fig_scale_ratio():
    """Area-fraction plot and domain-ratio sweep. L/a=180 and the sweep use five seeds of the short schedule
    (median, bars from minimum to maximum); the area-fraction points at L/a=6 are the transfer configuration, seed 0."""
    fr = lambda a, b, L: np.pi * a * b / 4.0 / L ** 2
    pts = []
    for case, lab, a, b in CASES:
        r = ref(case); f = N.fields(case, 0, "log", xy_mm=r["nodes"]); e = 100 * rl2(f["syy"], r["syy_fem"]); pts.append((lab, fr(a, b, 6.0), e, e, e, 6))
    for tag, lab, a, b in (("lingkaran", "Circular hole", 1, 1), ("ellipsA", "Ellipse A, $a/b=2$", 1, .5), ("ellipsB", "Ellipse B, $a/b=0.5$", 1, 2)):
        es = [100 * json.load(open(f"{GEO}/hasil_geometri/{tag}/{tag}_pendek_seed{s}.json"))["e_syy"] for s in range(5)]
        pts.append((lab, fr(a, b, 180.0), float(np.median(es)), min(es), max(es), 180))
    fig, ax = plt.subplots(figsize=(W2 / 2, 2.6))
    mk = {"Circular hole": "o", "Ellipse A, $a/b=2$": "^", "Ellipse B, $a/b=0.5$": "s"}
    for lab, x, y, lo, hi, L in pts:
        c = C_DEM if L == 6 else C_BAD
        if hi > lo: ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=c, lw=0.7, capsize=2, zorder=2)
        ax.scatter(x, y, marker=mk[lab], s=30, color=c, edgecolor="black", linewidth=0.4, zorder=3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=mk[k], color="0.5", mec="black", mew=0.4, ms=5, label=k.replace("Circular hole", "circle")) for k in mk]
    h += [Line2D([], [], ls="", marker="o", color=C_DEM, ms=5, label="$L/a=6$"), Line2D([], [], ls="", marker="o", color=C_BAD, ms=5, label="$L/a=180$ (short, 5 seeds)")]
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("feature area fraction $A_{\\rm hole}/A_{\\rm domain}$"); ax.set_ylabel(r"$e_{\sigma_{yy}}$ [%]")
    ax.legend(handles=h, loc="upper right", ncol=1, fontsize=6.5); ax.set_xlim(6e-6, 1e-1); ax.set_ylim(3e-2, 60)
    save(fig, "fig_error_vs_area_fraction"); nums({"area_fraction_points": [list(p) for p in pts]})
    # ---- domain ratio, five seeds of the short schedule at every ratio
    L_a = np.array([6, 12, 24, 48, 180])
    case = {6: "lingkaran6", 12: "lingkaran12", 24: "lingkaran24", 48: "lingkaran48", 180: "lingkaran"}
    out = dict(L_a=L_a.tolist())
    agg = {k: [] for k in ("scf", "fw", "sol", "tot", "esyy", "gap")}
    for l in L_a:
        js = [json.load(open(f"{GEO}/hasil_geometri/{case[int(l)]}/{case[int(l)]}_pendek_seed{s}.json")) for s in range(5)]
        scf = np.array([j["scf_busur"] for j in js]); kfem = js[0]["scf_fem"]
        agg["scf"].append(scf); agg["fw"].append(abs(kfem - 3.0) / 3.0 * 100)
        agg["sol"].append(np.abs(scf - kfem) / kfem * 100); agg["tot"].append(np.abs(scf - 3.0) / 3.0 * 100)
        agg["esyy"].append(np.array([100 * j["e_syy"] for j in js])); agg["gap"].append(max(abs(j["Pi_selisih"]) for j in js))
        out.setdefault("scf_fem", []).append(kfem)
    med = lambda a: np.array([np.median(x) for x in a]); lo = lambda a: np.array([x.min() for x in a]); hi = lambda a: np.array([x.max() for x in a])
    fw = np.array(agg["fw"])
    fig, ax = plt.subplots(figsize=(W2 / 2, 2.6))
    ax.plot(L_a, fw, "o-", color=OI["blue"], label="finite-width effect")
    for key, m, c, lab, lw in (("sol", "s-", OI["orange"], "solver error", 1.2), ("tot", "^-", OI["green"], r"total vs $K_t=3$", 1.8)):
        y = np.maximum(med(agg[key]), 1e-2)
        ax.errorbar(L_a, y, yerr=[y - np.maximum(lo(agg[key]), 1e-2), hi(agg[key]) - y], fmt=m, color=c, lw=lw, capsize=2, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(L_a); ax.set_xticklabels([str(v) for v in L_a]); ax.minorticks_off()
    ax.set_xlabel("$L/a$"); ax.set_ylabel("error [%], median of 5 seeds"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5, handlelength=1.6, columnspacing=0.8)
    save(fig, "fig_domain_ratio")
    for k in ("scf", "sol", "tot", "esyy"):
        out[k + "_median"] = med(agg[k]).tolist(); out[k + "_min"] = lo(agg[k]).tolist(); out[k + "_max"] = hi(agg[k]).tolist()
    out["finite_width_pct"] = fw.tolist(); out["max_abs_gap"] = agg["gap"]
    nums({"ratio": out}); print(json.dumps(out, indent=0))

# ---------------------------------------------------------------- capacity
def fig_capacity():
    rows = list(csv.DictReader(open(f"{GEO}/../perbandingan/keluaran/tabel_capacity_3metode.csv")))
    KREF = 3.2453
    meth = ["PINN", "VPINN", "DEM"]; layers = [4, 5, 6, 7]; neu = [16, 32, 64, 128]
    get = lambda m, key: np.array([[float([r for r in rows if r["method"] == m and int(r["layers"]) == L and int(r["neurons"]) == W][0][key]) for W in neu] for L in layers])
    fig, axs = plt.subplots(3, 3, figsize=(W2, 6.1), gridspec_kw=dict(wspace=0.12, hspace=0.42))
    spec = [("e_syy_pct", r"$e_{\sigma_{yy}}$ [%]", "viridis", True), ("dev", r"$|K_t-K_t^{\rm ref}|/K_t^{\rm ref}$ [%]", "viridis", True), ("wall_time_s", "training wall time [s]", "magma_r", True)]
    cols = {"PINN": C_PINN, "VPINN": C_VPINN, "DEM": C_DEMF}
    stats = {}
    for r_i, (key, lab, cmap, lg) in enumerate(spec):
        data = {m: (100 * np.abs(get(m, "scf") - KREF) / KREF if key == "dev" else get(m, key)) for m in meth}
        vmin = min(d.min() for d in data.values()); vmax = max(d.max() for d in data.values()); vmin = max(vmin, 1e-3)
        for c_i, m in enumerate(meth):
            ax = axs[r_i, c_i]; g = data[m]
            im = ax.imshow(g, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), aspect="auto")
            ax.set_xticks(range(4)); ax.set_xticklabels(neu); ax.set_yticks(range(4)); ax.set_yticklabels(layers)
            for i in range(4):
                for j in range(4):
                    v = g[i, j]; dark = np.log(v / vmin) / np.log(vmax / vmin) < 0.55 if cmap == "viridis" else np.log(v / vmin) / np.log(vmax / vmin) > 0.55
                    txt = f"{v:.0f}" if key == "wall_time_s" else f"{v:.3f}" if v < 10 else f"{v:.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if dark else "black")
            if r_i == 0: ax.set_title(m, color=cols[m], fontweight="bold")
            if c_i == 0: ax.set_ylabel("hidden layers")
            else: ax.set_yticklabels([])
            if r_i == 2: ax.set_xlabel("neurons per layer")
            stats[f"{key}_{m}_span"] = float(g.max() - g.min())
        cb = fig.colorbar(im, ax=axs[r_i, :], fraction=0.02, pad=0.015); cb.set_label(lab)
    save(fig, "fig_stage1_capacity"); nums({"capacity": stats, "capacity_ref": KREF})

if __name__ == "__main__":
    what = sys.argv[1:] or ["all"]
    T = dict(mesh=fig_mesh, maps=fig_maps, profiles=fig_profiles, gap=fig_gap_and_seeds, scale=fig_scale_ratio, capacity=fig_capacity)
    for k in (T if "all" in what else what): T[k]()
