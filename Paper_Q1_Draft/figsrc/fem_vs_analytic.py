"""FEM (FEniCSx P2) against Kirsch and Inglis. Needs only numpy and matplotlib."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
GEO = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "fig_fem_vs_analytic.pdf"
E, NU, S0 = 71000.0, 0.33, 60.0

def kirsch(x, y, R=1.0):
    r = np.maximum(np.hypot(x, y), R); t = np.arctan2(y, x)
    c2, s2 = np.cos(2*t), np.sin(2*t); q2 = (R/r)**2; q4 = q2**2
    srr = .5*S0*(1-q2) - .5*S0*(1-4*q2+3*q4)*c2
    stt = .5*S0*(1+q2) + .5*S0*(1+3*q4)*c2
    srt = .5*S0*(1+2*q2-3*q4)*s2
    c, s = np.cos(t), np.sin(t)
    syy = srr*s*s + 2*srt*s*c + stt*c*c
    mu = E/(2*(1+NU)); k = (3-NU)/(1+NU); rs = r
    ur = (S0/(8*mu*rs))*((k-1)*rs**2 + 2*R**2 - (2*rs**2 + 2*(k+1)*R**2 - 2*R**4/rs**2)*c2)
    ut = (S0/(8*mu*rs))*(2*rs**2 + 2*(k-1)*R**2 + 2*R**4/rs**2)*s2
    return syy, ur*c - ut*s

def lig(case, xmax=6.0):
    d = np.load(f"{GEO}/{case}.npz"); n = d["nodes"]
    m = (np.abs(n[:, 1]) < 1e-9) & (n[:, 0] >= 1.0 - 1e-9) & (n[:, 0] <= xmax)
    o = np.argsort(n[m, 0]); return n[m][o, 0], d["syy_fem"][m][o], d["ux_fem"][m][o]

x, sf, uf = lig("lingkaran"); sa, ua = kirsch(x, 0*x)
x6, sf6, _ = lig("lingkaran6", 3.0); sa6, _ = kirsch(x6, 0*x6)
xa, sfa, _ = lig("ellipsA"); xb, sfb, _ = lig("ellipsB")
ann = (x >= 3) & (x <= 6)
print("circle L/R=180: peak FEM %.4f  Kirsch 3.0000  rel %.3f%%" % (sf.max()/S0, 100*abs(sf.max()/S0-3)/3))
print("annulus 3R<r<6R  max |syy err|/S0 = %.3f%%   rms %.3f%%" % (100*np.abs(sf-sa)[ann].max()/S0, 100*np.sqrt(np.mean((sf-sa)[ann]**2))/S0))
print("ux rel err (r>=2): max %.3f%%" % (100*np.abs((uf-ua)/np.maximum(np.abs(ua),1e-12))[x >= 2].max()))
for nm, v, kt in (("ellipsA", sfa, 5.0), ("ellipsB", sfb, 2.0)):
    print(nm, "peak FEM %.4f  Inglis %.4f  rel %.3f%%" % (v.max()/S0, kt, 100*abs(v.max()/S0-kt)/kt))
print("circle L/R=6 peak FEM %.4f vs Kirsch 3.0" % (sf6.max()/S0))

# Three panels: (a) ligament stress, FEM at L/R=180 and L/R=6 against Kirsch; (b) stress error at
# L/R=180; (c) peak factor against Kirsch/Inglis. The ux, ellipse-profile and L/R=6-only panels of
# the earlier six-panel version are dropped (fem_vs_analytic_6panel_old.py).
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(wspace=0.42))
a = ax[0]
k = max(1, len(x) // 45)
a.plot(x, sa/S0, color=C_ANA, lw=1.6, label="Kirsch (infinite plate)", zorder=2)
a.plot(x[::k], sf[::k]/S0, "o", color="black", ms=2.6, mfc="white", mew=0.7, label="FEM, $L/R=180$", zorder=3)
x6f, sf6f, _ = lig("lingkaran6", 6.0)
a.plot(x6f, sf6f/S0, color=C_DEM, lw=1.2, ls="--", label="FEM, $L/R=6$", zorder=2)
a.set_xlim(1, 6); a.set_ylim(0.9, 3.4)
a.set_xlabel("$x/R$  ($y=0$)"); a.set_ylabel(r"$\sigma_{yy}/\sigma_0$"); a.legend(loc="upper right"); panel_label(a, "(a)")
a = ax[1]
a.semilogy(x[1:], np.maximum(np.abs(sf-sa)[1:]/S0*100, 1e-6), color="black", lw=1.0)
a.axvspan(3, 6, color=OI["sky"], alpha=0.25, lw=0)
a.text(4.5, 0.04, "annulus\n$3R<r<6R$", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
a.set_ylim(1e-4, 1e-1); a.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
a.set_xlim(1, 6); a.set_xlabel("$x/R$  ($y=0$),  $L/R=180$"); a.set_ylabel(r"$|\sigma_{yy}^{\mathrm{FEM}}-\sigma_{yy}^{\mathrm{Kirsch}}|/\sigma_0$ [%]")
panel_label(a, "(b)")
a = ax[2]
lab = ["Circle\n180", "Ell. A\n180", "Ell. B\n180", "Circle\n6"]
fem = [sf.max()/S0, sfa.max()/S0, sfb.max()/S0, sf6.max()/S0]; ana = [3.0, 5.0, 2.0, 3.0]; xx = np.arange(4)
a.bar(xx-0.2, ana, 0.38, color=C_ANA, label="Kirsch / Inglis")
a.bar(xx+0.2, fem, 0.38, color="0.25", label="FEM (P2)")
for xi, f_, a_ in zip(xx, fem, ana):
    a.text(xi, max(f_, a_)+0.18, f"{100*(f_-a_)/a_:+.3f}%" if abs(f_-a_)/a_ < 0.01 else f"{100*(f_-a_)/a_:+.2f}%", ha="center", va="bottom", fontsize=6.5)
a.set_xticks(xx); a.set_xticklabels(lab, fontsize=7); a.set_xlabel("plate size $L/R$ or $L/a$"); a.set_ylabel(r"$K_t$"); a.set_ylim(0, 6.4)
a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, handlelength=1.0, columnspacing=1.0)
panel_label(a, "(c)", dy=1.12)
fig.savefig(OUT); print("saved", OUT)
