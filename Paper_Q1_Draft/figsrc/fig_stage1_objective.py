"""Stage-1 objective x optimizer axis, three formulations. Reads perbandingan/keluaran/hasil_gabungan.csv."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
from matplotlib.colors import LogNorm
CSV = sys.argv[1]; OUT = sys.argv[2]
d = pd.read_csv(CSV); d = d[d.axis == "objective_optimizer"]
opts = ["adam", "lbfgs", "adam_lbfgs"]; olab = ["Adam", "L-BFGS", "A + L"]
spec = [("PINN", "Strong-form PINN", ["pde", "pde_bc", "pde_bc_data"], ["PDE", "PDE + BC", "PDE + BC + data"]),
        ("VPINN", "VPINN", ["weak", "weak_bc", "weak_bc_data"], ["weak", "weak + BC", "weak + BC + data"]),
        ("DEM", "DEM", ["energy", "energy_bc", "energy_bc_data"], ["energy", "energy + BC", "energy + BC + data"])]
fig, ax = plt.subplots(2, 3, figsize=(W2, 4.3), gridspec_kw=dict(wspace=0.18, hspace=0.6))
for c, (m, title, ob, ol) in enumerate(spec):
    for r, (col, scale, fmt, lab) in enumerate((("e_syy", 100.0, "{:.2f}", r"$e_{\sigma_{yy}}$ [%]"), ("wall_time", 1.0, "{:.0f}", "wall time [s]"))):
        M = np.full((3, 3), np.nan)
        for i, o in enumerate(ob):
            for j, p in enumerate(opts):
                q = d[(d.method == m) & (d.objective == o) & (d.optimizer == p)]
                if len(q): M[i, j] = q[col].iloc[0] * scale
        a = ax[r, c]
        im = a.imshow(M, cmap="viridis_r" if r == 0 else "cividis", norm=LogNorm(vmin=np.nanmin(M), vmax=np.nanmax(M)), aspect="auto")
        for i in range(3):
            for j in range(3):
                if np.isfinite(M[i, j]):
                    v = M[i, j]; dark = np.log(v/np.nanmin(M))/np.log(np.nanmax(M)/np.nanmin(M)+1e-12)
                    a.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color="white" if (dark > 0.5) == (r == 0) else "black")
        a.set_xticks(range(3)); a.set_xticklabels(olab, rotation=0, ha="center", fontsize=7)
        a.set_yticks(range(3)); a.set_yticklabels(['objective only', '+ boundary term', '+ boundary + data'] if c == 0 else [], fontsize=7)
        if c > 0: a.tick_params(axis='y', length=0)
        for s in a.spines.values(): s.set_visible(False)
        if r == 0: a.set_title(title)
        if c == 2: a.text(1.04, 0.5, lab, transform=a.transAxes, rotation=90, va='center', fontsize=7)
        panel_label(a, "(" + "abcdef"[r*3 + c] + ")", dx=-0.02 if c == 0 else 0.0, dy=1.1 if r == 0 else 1.04)
fig.savefig(OUT); print("saved", OUT)
