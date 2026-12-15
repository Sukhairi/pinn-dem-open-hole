"""Stress and displacement fields of the biaxial 2:1 case (Fig_biaxial_fields.pdf).

Reads biax_fields.npz, which holds the finite element fields at the 9332 reference nodes and the DEM (seed 3) and
PINN-GELU (seed 2) predictions at the same nodes, along the ligament y = 0 and on the hole edge. Columns of each
field array: ux [mm], uy [mm], sxx, syy, sxy [MPa].

Usage:  python fig_biaxial_fields.py [biax_fields.npz] [output.pdf]
(default input: ../revision_data/biax_fields.npz)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import LogNorm

here = Path(__file__).parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "revision_data" / "biax_fields.npz"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "Fig_biaxial_fields.pdf"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})

Z = np.load(src)
xy, FEM, DEM, PINN = Z["xy"], Z["FEM"], Z["DEM"], Z["PINN"]
s0, lam = 60.0, 0.5
tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
cen = xy[tri.triangles].mean(1)
tri.set_mask(np.hypot(cen[:, 0], cen[:, 1]) < 1.0005)          # drop triangles inside the hole


def hoop(F, t):
    return (F[:, 2] * np.sin(t) ** 2 + F[:, 3] * np.cos(t) ** 2 - 2 * F[:, 4] * np.sin(t) * np.cos(t)) / s0


th, xl = Z["th"], Z["xl"]
kir_lig = 1 + 0.5 / xl ** 2 + 1.5 / xl ** 4 + lam / 2 * (1 / xl ** 2 - 3 / xl ** 4)   # Kirsch, a = 1 mm
kir_hole = (1 + lam) + 2 * (1 - lam) * np.cos(2 * th)
C = dict(FEM="#000000", DEM="#009E73", PINN="#0072B2", Kirsch="#6B6B6B")
maps = [(FEM[:, 3] / s0, r"$\sigma_{yy}/\sigma_0$", "viridis"), (FEM[:, 2] / s0, r"$\sigma_{xx}/\sigma_0$", "viridis"),
        (1e3 * FEM[:, 0], r"$u_x$ [$\mu$m]", "cividis"), (1e3 * FEM[:, 1], r"$u_y$ [$\mu$m]", "cividis")]

fig = plt.figure(figsize=(7.2, 4.7))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.1], hspace=0.38)
g1 = gs[0].subgridspec(1, 4, wspace=0.65)
g2 = gs[1].subgridspec(1, 5, width_ratios=[1.3, 1.3, 1, 1, 0.07], wspace=0.55)
axes = []
for j, (val, lab, cm) in enumerate(maps):
    ax = fig.add_subplot(g1[j]); axes.append(ax)
    tc = ax.tricontourf(tri, val, levels=40, cmap=cm)
    ax.set_aspect("equal"); ax.set_xticks([0, 3, 6]); ax.set_yticks([0, 3, 6]); ax.set_xlabel("$x$ [mm]")
    if j == 0:
        ax.set_ylabel("$y$ [mm]")
    cb = fig.colorbar(tc, ax=ax, shrink=0.85, pad=0.04, aspect=15)
    cb.set_ticks(np.round(np.linspace(val.min(), val.max(), 4), 1 if j < 2 else 2))
    ax.set_title(lab, fontsize=9)
axe = fig.add_subplot(g2[0]); axes.append(axe)
m3, lf_s, lf = xl <= 3, Z["lig_FEM_s"], Z["lig_FEM"]
mf = lf_s <= 3
h_k, = axe.plot(xl[m3], kir_lig[m3], color=C["Kirsch"], lw=1.0, ls=":")
h_f, = axe.plot(lf_s[mf], lf[mf, 3] / s0, color=C["FEM"], lw=1.4)
h_d, = axe.plot(xl[m3], Z["lig_DEM"][m3, 3] / s0, color=C["DEM"], lw=1.0, ls="--")
h_p, = axe.plot(xl[m3], Z["lig_PINN"][m3, 3] / s0, color=C["PINN"], lw=1.0, ls="-.")
axe.set_xlabel("$x$ along $y=0$ [mm]"); axe.set_ylabel(r"$\sigma_{yy}/\sigma_0$")
axf = fig.add_subplot(g2[1]); axes.append(axf)
tf, hf = Z["hole_FEM_th"], Z["hole_FEM"]
axf.plot(np.degrees(th), kir_hole, color=C["Kirsch"], lw=1.0, ls=":")
axf.plot(np.degrees(tf), hoop(hf, tf), color=C["FEM"], lw=1.4)
axf.plot(np.degrees(th), hoop(Z["hole_DEM"], th), color=C["DEM"], lw=1.0, ls="--")
axf.plot(np.degrees(th), hoop(Z["hole_PINN"], th), color=C["PINN"], lw=1.0, ls="-.")
axf.set_xticks([0, 45, 90]); axf.set_xlabel(r"$\theta$ on hole edge [deg]"); axf.set_ylabel(r"$\sigma_{\theta\theta}/\sigma_0$")
norm = LogNorm(vmin=1e-5, vmax=1e-2)
for i, (F, nm) in enumerate([(DEM, "DEM"), (PINN, "PINN")]):
    a = fig.add_subplot(g2[2 + i]); axes.append(a)
    e = np.clip(np.abs(F[:, 3] - FEM[:, 3]) / s0, 1e-5, 1e-2)
    tc = a.tricontourf(tri, e, levels=np.logspace(-5, -2, 25), cmap="magma", norm=norm)
    a.set_aspect("equal"); a.set_xticks([0, 3, 6]); a.set_yticks([0, 3, 6] if i == 0 else []); a.set_xlabel("$x$ [mm]")
    a.set_title(f"{nm} $-$ FEM", fontsize=9)
cax = fig.add_subplot(g2[4])
cb = fig.colorbar(tc, cax=cax, ticks=[1e-5, 1e-4, 1e-3, 1e-2]); cb.set_label(r"$|\Delta\sigma_{yy}|/\sigma_0$", fontsize=8)
p = cax.get_position(); cax.set_position([p.x0, p.y0 + p.height * 0.2, p.width, p.height * 0.6])
fig.legend([h_f, h_d, h_p, h_k], ["FEM (reference)", "DEM (energy form)", "PINN, GELU (strong form)",
                                  "Kirsch, infinite plate"], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4)
for a, l in zip(axes, "abcdefgh"):
    dx = -0.22 if a in (axe, axf) else -0.45
    a.text(dx, 1.04, l, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.savefig(out)
print(f"written {out}")
