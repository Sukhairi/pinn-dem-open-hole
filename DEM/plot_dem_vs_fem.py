"""Figures comparing the DEM solution against the FEM reference and the Kirsch
analytic solution for the quarter plate with a circular hole.

Produces, in figures_dem/:

    dem_10_ux.png           ux   as DEM / FEM / Kirsch / pointwise error / 1D profile
    dem_11_uy.png           uy   in the same five-panel layout
    dem_12_syy.png          sigma_yy in the same five-panel layout

    dem_01_medan.png        all three fields stacked as one 3x3 comparison
    dem_02_error.png        signed difference DEM - FEM for the same three fields
    dem_03_garis_y0.png     stress along the ligament y = 0 with the near-hole
                            zoom, the SCF, and the sigma_xy symmetry check
    dem_garis_y0.csv        the line data behind dem_03, for the manuscript

The three dem_1x figures are the primary deliverable and follow the house layout
of one row per quantity. The dem_0x figures stay because they carry material the
row layout has no room for.

The trained network is cached in figures_dem/dem_net.pt together with its error
metrics, so re-running only redraws. Pass --retrain to force a new training run.

Usage
-----
    python plot_dem_vs_fem.py
    python plot_dem_vs_fem.py --retrain --layers 5 --neurons 64

Colour
------
Field maps use a full-spectrum blue -> cyan -> green -> yellow -> red ramp, the
convention in FEM post-processors. The default is "turbo" rather than the classic
"jet": it covers the same range but its lightness rises monotonically, so it does
not plant bright bands at cyan and yellow that a reader mistakes for features in
the field. Pass --cmap jet for the classic look, or --cmap skill for the earlier
single-hue sequential plus blue/gray/red diverging scheme.

The sigma_yy row is clipped at --stress-cap multiples of sigma_0 (default 2).
The field spans about -5 to 195 MPa, but everything outside r = 3R sits within a
few MPa of sigma_0, so on the full range the whole plate collapses to one flat
hue. Each panel is annotated with its own true peak and the colourbar arrow marks
the clipped zone; figure 3 carries the exact profile.

Curves are saturated blue / red / green. Pure #0000ff / #ff0000 / #008000 fails
colour-vision separation (deutan dE 4.7 between red and green), so the steps used
here are pulled apart until every pair clears the floor: worst all-pairs deutan
dE 9.1, normal-vision dE 31.9, all three above 3:1 on the surface. Dash pattern
and marker carry identity as well, so the figure survives greyscale printing.
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import dem_model as D

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures_dem")

# ----------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Curve colours: saturated blue / red / green, the convention in computational
# mechanics plots. Pure #0000ff / #ff0000 / #008000 fails colour-vision
# separation (deutan dE 4.7 between the red and the green), so the steps below
# are pulled apart until every pair clears the CVD floor: worst all-pairs
# deutan dE 9.1, normal-vision dE 31.9, all three above 3:1 against the surface.
# Dash pattern and marker still carry identity as well, so the plot survives
# greyscale printing.
C_DEM = "#1a3fd6"      # blue
C_FEM = "#d81b1b"      # red
C_ANA = "#0a7a34"      # green

# the per-quantity figures follow the house layout: FEM black,
# analytic blue dashed, the neural solution red solid
C_DEM_1D = "#d81b1b"   # red
C_ANA_1D = "#1a3fd6"   # blue

# sequential ramp, one hue light to dark (steps 100 to 700 of the blue ramp)
_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
         "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
         "#0d366b"]
# red arm of the diverging pair, anchored on the documented red #e34948
_RED = ["#fbd7d7", "#f6b9b9", "#f09393", "#ea6d6d", "#e34948", "#c53433",
        "#a02827", "#7c1e1d", "#5c1615"]
_NEUTRAL = "#f0efec"

CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", _BLUE)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", _BLUE[::-1] + [_NEUTRAL] + _RED)

# Signed differences read best on a saturated blue / white / red ramp: white
# pins the zero and the two arms are unmistakable.
CMAP_DIFF = LinearSegmentedColormap.from_list(
    "diff_bwr", ["#08199c", "#1a3fd6", "#6d93ee", "#c3d3f8", "#ffffff",
                 "#fac9c9", "#ef7b7b", "#d81b1b", "#8f0f0f"])

# Field colourmaps. "turbo" is the default: it sweeps the full blue -> cyan ->
# green -> yellow -> red range that FEM post-processors use, but unlike the
# classic jet its lightness rises monotonically, so it does not invent bright
# bands at cyan and yellow that readers mistake for features in the field.
# "jet" is available for houses that require the classic look, and "skill" keeps
# the earlier single-hue sequential plus blue/gray/red diverging scheme.
FIELD_CMAPS = {"turbo": "turbo", "jet": "jet"}

SERIES = [
    ("DEM", C_DEM, "-", "o"),
    ("FEM", C_FEM, "--", "s"),
    ("Kirsch", C_ANA, ":", "^"),
]

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.linewidth": 0.8,
    "lines.linewidth": 2.0,
})


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def get_net(ref, layers, neurons, n_rho, n_theta, n_edge,
            adam_iters, lbfgs_iters, retrain=False):
    os.makedirs(FIG, exist_ok=True)
    ckpt = os.path.join(FIG, "dem_net.pt")
    meta = os.path.join(FIG, "dem_net.json")
    net = D.DEMNet(layers, neurons, seed=0, hard_bc=True)

    if os.path.exists(ckpt) and not retrain:
        net.load_state_dict(torch.load(ckpt))
        info = json.load(open(meta)) if os.path.exists(meta) else {}
        print(f"[plot] memuat jaringan tersimpan dari {ckpt}")
        return net, info

    print(f"[plot] melatih DEM L={layers} W={neurons}, "
          f"kuadratur {n_rho}x{n_theta}, adam={adam_iters}, lbfgs={lbfgs_iters}")
    quad = D.make_quadrature(n_rho, n_theta, n_edge)
    obj = D.Objective(quad)
    t0 = time.time()
    tr = D.train(net, obj, optimizer="adam_lbfgs", adam_iters=adam_iters,
                 lbfgs_iters=lbfgs_iters, lr=3e-3, patience=100000,
                 log_every=500, verbose=True)
    err, _ = D.evaluate(net, ref)
    info = dict(layers=layers, neurons=neurons, n_rho=n_rho, n_theta=n_theta,
                n_edge=n_edge, adam_iters=adam_iters, lbfgs_iters=lbfgs_iters,
                n_params=sum(p.numel() for p in net.parameters()),
                Pi_final=tr["parts"]["Pi"], wall_time=time.time() - t0, **err)
    torch.save(net.state_dict(), ckpt)
    json.dump(info, open(meta, "w"), indent=1)
    print("[plot] " + "  ".join(f"{k}={v:.5g}" for k, v in err.items()))
    return net, info


def triangulation(ref):
    """Build a Triangulation from the reference mesh, tri or quad."""
    nodes, el = ref["nodes"], ref["elements"]
    if el.shape[1] == 3:
        tris = el
    elif el.shape[1] == 4:
        tris = np.vstack([el[:, [0, 1, 2]], el[:, [0, 2, 3]]])
    else:
        raise ValueError(f"unsupported element with {el.shape[1]} nodes")
    return mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)


def _stroke(cs, effects):
    """Apply path effects to a contour set on both matplotlib APIs.

    Matplotlib 3.8 turned ContourSet into a single Collection and 3.10 removed
    the old .collections list, so try the artist first and fall back.
    """
    try:
        cs.set_path_effects(effects)
    except AttributeError:
        for c in cs.collections:
            c.set_path_effects(effects)


def hole_patch(ax, R, color=SURFACE):
    """Mask the hole so no contour bleeds across it."""
    th = np.linspace(0.0, 0.5 * np.pi, 200)
    ax.fill(np.concatenate([[0.0], R * np.cos(th), [0.0]]),
            np.concatenate([[0.0], R * np.sin(th), [0.0]]),
            color=color, zorder=3, lw=0)
    ax.plot(R * np.cos(th), R * np.sin(th), color=AXIS, lw=0.8, zorder=4)


# ----------------------------------------------------------------------
# Figure 1: field comparison
# ----------------------------------------------------------------------
def fig_fields(ref, pred, info, cmap_name="turbo", stress_cap=2.0):
    tri = triangulation(ref)
    R, L = D.R_PHYS, D.L_PHYS

    # Colour by the job of the data, not by habit. ux <= 0 everywhere and
    # uy >= 0 everywhere, so both are single-signed magnitudes and take a
    # one-hue sequential ramp; a diverging map there would waste half its range
    # on a sign that never occurs. sigma_yy genuinely changes sign (compression
    # at the hole crown), so it takes the diverging pair with a neutral zero.
    # The last entry is the upper bound of the colour scale, or None for "use
    # the data range".
    cap = stress_cap * D.SIG0 if stress_cap else None
    rows = [
        (r"$u_x$ [mm]", pred[:, 0], ref["ux_fem"], ref["ux_ana"], "seq_neg", None),
        (r"$u_y$ [mm]", pred[:, 1], ref["uy_fem"], ref["uy_ana"], "seq", None),
        (r"$\sigma_{yy}$ [MPa]", pred[:, 3], ref["syy_fem"], ref["syy_ana"],
         "div", cap),
    ]
    titles = ["DEM", "FEM (reference)", "Kirsch (infinite plate)"]

    fig, axes = plt.subplots(3, 3, figsize=(11.0, 10.4))
    for i, (lab, a_dem, a_fem, a_ana, kind, vcap) in enumerate(rows):
        vals = [a_dem, a_fem, a_ana]
        lo = min(v.min() for v in vals)
        hi = max(v.max() for v in vals)
        peak = hi
        # Capping matters for sigma_yy: the field runs from about -5 MPa to
        # 195 MPa, but everything outside r = 3R sits within a few MPa of
        # sigma_0 = 60. On the full range that far field collapses into a single
        # flat hue. Clipping the scale at a round multiple of sigma_0 spends the
        # colour range where the data actually lives and marks the clipped zone
        # with the colourbar's own arrow. The true peaks stay in figure 3.
        clipped = vcap is not None and vcap < hi
        cb_lab = lab
        if clipped:
            hi = vcap
            cb_lab = lab + f"   (scale clipped at {vcap:.0f} MPa)"
        if cmap_name in FIELD_CMAPS:
            # full-spectrum ramp: one linear scale over the plotted range, so the
            # far field, the compressive lobe and the concentration each land on
            # a clearly different hue instead of three shades of the same pink
            norm = None
            cmap = FIELD_CMAPS[cmap_name]
            levels = np.linspace(lo, hi, 61)
        elif kind == "div":
            norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
            cmap = CMAP_DIV
            levels = np.concatenate([np.linspace(lo, 0.0, 9)[:-1],
                                     np.linspace(0.0, hi, 33)])
        elif kind == "seq_neg":
            norm = None
            cmap, levels = CMAP_SEQ.reversed(), np.linspace(lo, hi, 41)
        else:
            norm = None
            cmap, levels = CMAP_SEQ, np.linspace(lo, hi, 41)

        for j, v in enumerate(vals):
            ax = axes[i, j]
            cf = ax.tricontourf(tri, v, levels=levels, cmap=cmap, norm=norm,
                                extend="both")
            # isolines get a thin white halo so they stay readable over both the
            # dark blue and the dark red ends of a full-spectrum ramp
            halo = [pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()]
            if kind == "div":
                # physically meaningful isolines beat evenly spaced ones here:
                # zero marks the compressive lobe at the hole crown, 2*sigma_0
                # and 3*sigma_0 bracket the concentration. The sigma_0 isoline
                # itself is deliberately omitted: the far field sits right on
                # that value, so it wanders over the whole plate and its FEM
                # counterpart is ragged from nodal stress recovery.
                # multiples of sigma_0 / 2, minus sigma_0 itself: the far field
                # sits exactly on sigma_0, so that one isoline wanders over the
                # whole plate and is ragged in the FEM panel from nodal stress
                # recovery. The rest are localised and show the gradient that a
                # flat far-field colour cannot.
                iso = [t for t in (0.0, 0.5 * D.SIG0, 1.5 * D.SIG0,
                                   2.0 * D.SIG0, 3.0 * D.SIG0)
                       if lo < t <= min(hi, peak)]
                cs = ax.tricontour(tri, v, levels=iso, colors="black",
                                   linewidths=0.9)
                _stroke(cs, halo)
                ax.clabel(cs, fmt=lambda t: f"{t:.0f}", fontsize=6.5,
                          inline=True, colors="black")
            else:
                n_iso = 8 if cmap_name in FIELD_CMAPS else 6
                cs = ax.tricontour(tri, v, levels=levels[::len(levels) // n_iso],
                                   colors="black", linewidths=0.45,
                                   alpha=0.55 if cmap_name in FIELD_CMAPS else 0.35)
                if cmap_name in FIELD_CMAPS:
                    _stroke(cs, halo)
            hole_patch(ax, R)
            ax.set_aspect("equal")
            ax.set_xlim(-0.15, L + 0.15)
            ax.set_ylim(-0.15, L + 0.15)
            ax.set_xlabel("$x$ [mm]")
            ax.set_ylabel("$y$ [mm]")
            if j == 0:
                ax.text(-0.36, 0.5, lab, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontweight="bold",
                        fontsize=11, color=INK)
            if i == 0:
                ax.set_title(titles[j], fontweight="bold", color=INK, pad=8)
            if clipped:
                ax.text(0.975, 0.965, f"peak {v.max():.1f} MPa",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=7.8, color=INK, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.28", fc="white",
                                  ec=AXIS, lw=0.6, alpha=0.92))
        cb = fig.colorbar(cf, ax=axes[i, :].tolist(), fraction=0.024, pad=0.015)
        cb.set_label(cb_lab, color=INK_2)
        cb.outline.set_edgecolor(AXIS)
        cb.locator = mticker.MaxNLocator(nbins=9)
        cb.update_ticks()
        if kind == "div" and lo < 0.0 < hi:
            cb.ax.axhline(0.0, color="black", lw=0.9)

    fig.suptitle(
        f"Field comparison: DEM, FEM and Kirsch    "
        f"(DEM: {info.get('layers','?')} layers x {info.get('neurons','?')} neurons, "
        f"{info.get('n_params','?')} parameters)",
        fontweight="bold", color=INK, y=0.985)
    path = os.path.join(FIG, "dem_01_medan.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[plot]", path)


# ----------------------------------------------------------------------
# Figure 2: DEM minus FEM
# ----------------------------------------------------------------------
def fig_error(ref, pred, info):
    tri = triangulation(ref)
    R, L = D.R_PHYS, D.L_PHYS

    # displacement differences are reported in nanometres (1 nm = 1e-6 mm) so the
    # colourbar carries plain numbers instead of a detached 1e-7 exponent
    items = [
        (r"$u_x$", "nm", 1e6 * (pred[:, 0] - ref["ux_fem"]), info.get("e_u_fem")),
        (r"$u_y$", "nm", 1e6 * (pred[:, 1] - ref["uy_fem"]), info.get("e_v_fem")),
        (r"$\sigma_{yy}$", "MPa", pred[:, 3] - ref["syy_fem"],
         info.get("e_syy_fem")),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
    for ax, (sym, unit, diff, rel) in zip(axes, items):
        peak = np.abs(diff).max()
        # scale on the 99.5th percentile so one node does not flatten the field
        m = float(np.percentile(np.abs(diff), 99.5))
        levels = np.linspace(-m, m, 41)
        cf = ax.tricontourf(tri, diff, levels=levels, cmap=CMAP_DIFF,
                            norm=TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m),
                            extend="both")
        hole_patch(ax, R)
        ax.set_aspect("equal")
        ax.set_xlim(-0.15, L + 0.15)
        ax.set_ylim(-0.15, L + 0.15)
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("$y$ [mm]")
        sub = f"relative $L_2$ error = {100 * rel:.3f} %" if rel is not None else ""
        ax.set_title(f"{sym}: DEM $-$ FEM\n"
                     f"max $|{{\\Delta}}|$ = {peak:.3g} {unit}"
                     + (f",  {sub}" if sub else ""),
                     fontweight="bold", color=INK, pad=8)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(f"difference [{unit}]   (p99.5 scale)", color=INK_2)
        cb.ax.axhline(0.0, color=INK_2, lw=0.8)
        cb.outline.set_edgecolor(AXIS)

    fig.suptitle("Signed difference between DEM and the FEM reference",
                 fontweight="bold", color=INK, y=1.0)
    fig.tight_layout()
    path = os.path.join(FIG, "dem_02_error.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[plot]", path)


# ----------------------------------------------------------------------
# Figure 3: stress along the ligament y = 0
# ----------------------------------------------------------------------
def line_data(ref, net):
    """Nodal FEM / Kirsch values on y = 0, plus a dense DEM evaluation."""
    n = ref["nodes"]
    m = np.abs(n[:, 1]) < 1e-9
    xs = n[m, 0]
    o = np.argsort(xs)
    xs = xs[o]
    fem = {k: ref[f"{k}_fem"][m][o] for k in ("sxx", "syy", "sxy")}
    ana = {k: ref[f"{k}_ana"][m][o] for k in ("sxx", "syy", "sxy")}

    dem_nodal = D.predict(net, np.column_stack([xs, np.zeros_like(xs)]))
    xd = np.linspace(D.R_PHYS, D.L_PHYS, 1200)
    dem_dense = D.predict(net, np.column_stack([xd, np.zeros_like(xd)]))
    return xs, fem, ana, dem_nodal, xd, dem_dense


def fig_line(ref, net, info):
    R, L, S0 = D.R_PHYS, D.L_PHYS, D.SIG0
    xs, fem, ana, dem_n, xd, dem_d = line_data(ref, net)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4))

    def shade_hole(ax):
        ax.axvspan(0.0, R, color=GRID, alpha=0.75, lw=0, zorder=0)
        ax.text(R / 2, ax.get_ylim()[1], "hole", ha="center", va="top",
                color=MUTED, fontsize=7.5, rotation=90)

    # (a) sigma_yy over the full ligament.
    # DEM and FEM agree to well under a line width here, so FEM is drawn as a
    # wide band and DEM as a thin stroked line on top: the overlap is the
    # result, and it has to stay visible rather than hide one curve under the
    # other.
    ax = axes[0, 0]
    ax.plot(xs, fem["syy"], color=C_FEM, ls="-", lw=5.6, alpha=0.60,
            solid_capstyle="round", label="FEM (reference)", zorder=3)
    ax.plot(xs, ana["syy"], color=C_ANA, ls=":", lw=2.2,
            label="Kirsch (infinite plate)", zorder=4)
    ax.plot(xd, dem_d[:, 3], color=C_DEM, ls="-", lw=1.7, label="DEM", zorder=5,
            path_effects=[pe.Stroke(linewidth=3.3, foreground=SURFACE),
                          pe.Normal()])
    ax.axhline(S0, color=MUTED, lw=0.9, ls="-.", zorder=2)
    ax.annotate(r"$\sigma_0 = %g$ MPa" % S0, xy=(L * 0.62, S0), xytext=(0, 6),
                textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_xlim(0, L)
    ax.set_xlabel("$x$ [mm]   (along $y = 0$)")
    ax.set_ylabel(r"$\sigma_{yy}$ [MPa]")
    ax.set_title(r"(a) $\sigma_{yy}$ along the ligament $y = 0$",
                 fontweight="bold", color=INK)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=False, loc="upper right")
    shade_hole(ax)

    # (b) zoom on the stress concentration
    ax = axes[0, 1]
    sel = xd <= 2.0 * R
    seln = xs <= 2.0 * R
    ax.plot(xd[sel] / R, dem_d[sel, 3] / S0, color=C_DEM, ls="-",
            marker="o", markevery=90, ms=5, label="DEM", zorder=5)
    ax.plot(xs[seln] / R, fem["syy"][seln] / S0, color=C_FEM, ls="--",
            marker="s", markevery=14, ms=5, label="FEM", zorder=4)
    ax.plot(xs[seln] / R, ana["syy"][seln] / S0, color=C_ANA, ls=":",
            marker="^", markevery=14, ms=5, label="Kirsch", zorder=3)
    ax.axhline(3.0, color=MUTED, lw=0.9, ls="-.")
    ax.annotate("SCF Kirsch = 3", xy=(1.55, 3.0), xytext=(0, 5),
                textcoords="offset points", color=MUTED, fontsize=8)
    scf = {"DEM": dem_d[0, 3] / S0, "FEM": fem["syy"][0] / S0,
           "Kirsch": ana["syy"][0] / S0}
    ax.set_xlabel("$x / R$")
    ax.set_ylabel(r"$\sigma_{yy} / \sigma_0$")
    ax.set_title("(b) Zoom on the stress concentration: SCF "
                 + ", ".join(f"{k} {v:.4f}" for k, v in scf.items()),
                 fontweight="bold", color=INK)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=False)

    # (c) difference against FEM along the line
    ax = axes[1, 0]
    ax.plot(xs, dem_n[:, 3] - fem["syy"], color=C_DEM, ls="-",
            label=r"DEM $-$ FEM", zorder=4)
    ax.plot(xs, ana["syy"] - fem["syy"], color=C_ANA, ls=":",
            label=r"Kirsch $-$ FEM", zorder=3)
    ax.axhline(0.0, color=AXIS, lw=0.9)
    ax.set_xlim(0, L)
    ax.set_xlabel("$x$ [mm]   (along $y = 0$)")
    ax.set_ylabel(r"difference in $\sigma_{yy}$ [MPa]")
    rmse = float(np.sqrt(np.mean((dem_n[:, 3] - fem["syy"]) ** 2)))
    ax.set_title(f"(c) Difference from FEM along $y = 0$   "
                 f"(RMSE DEM = {rmse:.4f} MPa)",
                 fontweight="bold", color=INK)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=False)
    shade_hole(ax)

    # (d) the other two stress components on the same line
    ax = axes[1, 1]
    ax.plot(xs, fem["sxx"], color=C_FEM, ls="-", lw=5.6, alpha=0.60,
            solid_capstyle="round", label=r"$\sigma_{xx}$ FEM", zorder=3)
    ax.plot(xs, ana["sxx"], color=C_ANA, ls=":", lw=2.2,
            label=r"$\sigma_{xx}$ Kirsch", zorder=4)
    ax.plot(xd, dem_d[:, 2], color=C_DEM, ls="-", lw=1.7,
            label=r"$\sigma_{xx}$ DEM", zorder=5,
            path_effects=[pe.Stroke(linewidth=3.3, foreground=SURFACE),
                          pe.Normal()])
    ax.plot(xd, dem_d[:, 4], color=INK_2, ls="-", lw=1.1, alpha=0.7,
            label=r"$\sigma_{xy}$ DEM (symmetry check, must be 0)", zorder=2)
    ax.axhline(0.0, color=AXIS, lw=0.9)
    ax.set_xlim(0, L)
    ax.set_xlabel("$x$ [mm]   (along $y = 0$)")
    ax.set_ylabel("stress [MPa]")
    ax.set_title(r"(d) $\sigma_{xx}$ and the symmetry check $\sigma_{xy} = 0$",
                 fontweight="bold", color=INK)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=False, fontsize=7.8)
    shade_hole(ax)

    fig.suptitle("Stresses along the ligament $y = 0$, $0 < x < L$",
                 fontweight="bold", color=INK, y=0.995)
    fig.tight_layout()
    path = os.path.join(FIG, "dem_03_garis_y0.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[plot]", path)

    # export the line data
    csv_path = os.path.join(FIG, "dem_garis_y0.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_mm", "syy_dem_MPa", "syy_fem_MPa", "syy_kirsch_MPa",
                    "sxx_dem_MPa", "sxx_fem_MPa", "sxx_kirsch_MPa",
                    "sxy_dem_MPa", "diff_dem_minus_fem_MPa"])
        for i, x in enumerate(xs):
            w.writerow([f"{x:.6f}", f"{dem_n[i,3]:.6f}", f"{fem['syy'][i]:.6f}",
                        f"{ana['syy'][i]:.6f}", f"{dem_n[i,2]:.6f}",
                        f"{fem['sxx'][i]:.6f}", f"{ana['sxx'][i]:.6f}",
                        f"{dem_n[i,4]:.6e}",
                        f"{dem_n[i,3]-fem['syy'][i]:.6f}"])
    print("[plot]", csv_path)
    return scf, rmse


# ----------------------------------------------------------------------
# Per-quantity panel row: DEM / FEM / Kirsch / pointwise error / 1D profile
# ----------------------------------------------------------------------
QUANTITIES = {
    "ux": dict(comp=0, unit="mm", sym=r"$u_x$", fem="ux_fem", ana="ux_ana",
               along="y0", file="dem_10_ux.png"),
    "uy": dict(comp=1, unit="mm", sym=r"$u_y$", fem="uy_fem", ana="uy_ana",
               along="x0", file="dem_11_uy.png"),
    "syy": dict(comp=3, unit="MPa", sym=r"$\sigma_{yy}$", fem="syy_fem",
                ana="syy_ana", along="y0", file="dem_12_syy.png"),
}


def _profile_nodes(ref, along):
    """Nodes lying exactly on the sampling line, sorted by the running coordinate.

    "y0" is the bottom symmetry edge y = 0, running in x from R to L.
    "x0" is the left symmetry edge x = 0, running in y from R to L.
    """
    n = ref["nodes"]
    if along == "y0":
        m = np.abs(n[:, 1]) < 1e-9
        s = n[m, 0]
        label = "x (mm) along y = 0"
    else:
        m = np.abs(n[:, 0]) < 1e-9
        s = n[m, 1]
        label = "y (mm) along x = 0"
    o = np.argsort(s)
    return m, o, s[o], label


def _cb_ticks(cb, lo, hi, n=8, style="fixed"):
    """Explicit colourbar ticks inside [lo, hi].

    MaxNLocator happily places a tick out on the extend triangle, where the
    label collides with its neighbour; pinning the ticks to the data range
    avoids that and keeps the three panels of a row labelled identically.
    """
    ticks = np.linspace(lo, hi, n)
    span = max(abs(lo), abs(hi)) or 1.0
    if style == "sig":
        fmt = "{:.3g}"
    elif span >= 10:
        fmt = "{:.1f}"
    elif span >= 1:
        fmt = "{:.3f}"
    else:
        dec = max(4, int(np.ceil(-np.log10(span))) + 4)
        fmt = "{:." + str(dec) + "f}"
    cb.set_ticks(ticks)
    cb.set_ticklabels([fmt.format(t) for t in ticks])
    cb.outline.set_edgecolor(AXIS)


def fig_quantity(ref, pred, net, key, cmap_name="jet", n_levels=26):
    """One figure per field quantity, laid out as five panels in a row."""
    q = QUANTITIES[key]
    tri = triangulation(ref)
    R, L = D.R_PHYS, D.L_PHYS
    unit, sym = q["unit"], q["sym"]

    a_dem = pred[:, q["comp"]]
    a_fem = ref[q["fem"]]
    a_ana = ref[q["ana"]]

    # one shared colour scale across the three field panels, otherwise the three
    # maps cannot be compared by eye at all
    lo = min(v.min() for v in (a_dem, a_fem, a_ana))
    hi = max(v.max() for v in (a_dem, a_fem, a_ana))
    levels = np.linspace(lo, hi, n_levels)
    cmap = FIELD_CMAPS.get(cmap_name, "jet")

    fig, axes = plt.subplots(1, 5, figsize=(19.6, 3.9))

    for ax, v, title in zip(axes[:3], (a_dem, a_fem, a_ana),
                            (f"DEM: {sym}", f"FEM: {sym}",
                             f"Kirsch analytical: {sym}")):
        cf = ax.tricontourf(tri, v, levels=levels, cmap=cmap, extend="both")
        hole_patch(ax, R)
        ax.set_aspect("equal")
        ax.set_xlim(-0.1, L + 0.1)
        ax.set_ylim(-0.1, L + 0.1)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title, fontweight="bold", color=INK)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(f"{sym} ({unit})", color=INK_2)
        _cb_ticks(cb, lo, hi)

    # pointwise error: signed, symmetric about zero, white pinned to no error
    ax = axes[3]
    diff = a_dem - a_fem
    dunit = unit
    if unit == "mm":
        diff = diff * 1e6
        dunit = "nm"
    m = float(np.abs(diff).max())
    dlev = np.linspace(-m, m, 41)
    cf = ax.tricontourf(tri, diff, levels=dlev, cmap=CMAP_DIFF,
                        norm=TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m),
                        extend="both")
    hole_patch(ax, R)
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, L + 0.1)
    ax.set_ylim(-0.1, L + 0.1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Pointwise error: DEM $-$ FEM",
                 fontweight="bold", color=INK)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(f"difference ({dunit})", color=INK_2)
    _cb_ticks(cb, -m, m, n=7, style="sig")

    # 1D profile along the symmetry line
    ax = axes[4]
    mask, order, s_nod, xlab = _profile_nodes(ref, q["along"])
    fem_line = a_fem[mask][order]
    ana_line = a_ana[mask][order]
    s_dense = np.linspace(R, L, 800)
    if q["along"] == "y0":
        xy = np.column_stack([s_dense, np.zeros_like(s_dense)])
    else:
        xy = np.column_stack([np.zeros_like(s_dense), s_dense])
    dem_line = D.predict(net, xy)[:, q["comp"]]

    ax.plot(s_nod, fem_line, color="black", ls="-", lw=2.6, label="FEM", zorder=3)
    ax.plot(s_nod, ana_line, color=C_ANA_1D, ls="--", lw=1.8,
            label="Kirsch analytical", zorder=4)
    ax.plot(s_dense, dem_line, color=C_DEM_1D, ls="-", lw=1.5, label="DEM",
            zorder=5)
    ax.set_xlim(R, L)
    ax.set_xlabel(xlab)
    ax.set_ylabel(f"{sym} ({unit})")
    ax.set_title(f"1D profile of {sym}", fontweight="bold", color=INK)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(frameon=True, framealpha=0.9, fontsize=8)

    fig.tight_layout()
    path = os.path.join(FIG, q["file"])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("[plot]", path)

    rel = D.rel_l2(a_dem, a_fem)
    return dict(key=key, max_abs_err=m, unit=dunit, rel_l2_fem=rel)


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--from-winner", default=None, choices=["matched", "full"],
                   help="ambil arsitektur dan preset kuadratur dari "
                        "winner_<preset>.json hasil tahap 1 ablasi, sehingga "
                        "satu model terbaik dapat dijalankan ulang tanpa "
                        "mengulang ablasinya")
    p.add_argument("--cmap", default="jet",
                   choices=["turbo", "jet", "skill"],
                   help="peta warna medan: turbo (default, pelangi "
                        "dengan kecerahan monoton), jet (pelangi klasik), "
                        "skill (sekuensial satu warna + divergen)")
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--n-rho", type=int, default=48)
    p.add_argument("--n-theta", type=int, default=48)
    p.add_argument("--n-edge", type=int, default=300)
    p.add_argument("--stress-cap", type=float, default=2.0,
                   help="batas atas skala warna sigma_yy sebagai kelipatan "
                        "sigma_0; 0 berarti pakai rentang penuh data")
    p.add_argument("--adam-iters", type=int, default=2000)
    p.add_argument("--lbfgs-iters", type=int, default=5000)
    args = p.parse_args()

    # A single best model can be re-run on its own: the ablation only exists to
    # choose (layers, neurons) and the quadrature preset, and both are recorded
    # in winner_<preset>.json. Nothing here re-runs the sweep.
    if args.from_winner:
        wf = os.path.join(HERE, f"winner_{args.from_winner}.json")
        if not os.path.exists(wf):
            raise SystemExit(f"{wf} tidak ada. Jalankan tahap 1 ablasi dan "
                             f"langkah 'pick' lebih dulu, atau berikan "
                             f"--layers dan --neurons secara manual.")
        w = json.load(open(wf))
        args.layers, args.neurons = w["layers"], w["neurons"]
        preset = {"matched": (27, 27, 120), "full": (40, 40, 200)}[args.from_winner]
        args.n_rho, args.n_theta, args.n_edge = preset
        print(f"[winner] {args.from_winner}: {w['job_id']}  "
              f"{args.layers} lapis x {args.neurons} neuron, "
              f"{w['n_params']} parameter, aturan '{w.get('aturan', '-')}'")
        print(f"[winner] kuadratur {args.n_rho}x{args.n_theta}, "
              f"n_edge={args.n_edge}")

    os.makedirs(FIG, exist_ok=True)
    ref = D.load_reference()
    net, info = get_net(ref, args.layers, args.neurons, args.n_rho,
                        args.n_theta, args.n_edge, args.adam_iters,
                        args.lbfgs_iters, retrain=args.retrain)
    pred = D.predict(net, ref["nodes"])

    fig_fields(ref, pred, info, cmap_name=args.cmap,
               stress_cap=args.stress_cap)
    fig_error(ref, pred, info)
    scf, rmse = fig_line(ref, net, info)
    for key in QUANTITIES:
        fig_quantity(ref, pred, net, key, cmap_name=args.cmap)

    print("\nRingkasan")
    print(f"  error relatif L2 vs FEM : u_x {100*info['e_u_fem']:.4f} %, "
          f"u_y {100*info['e_v_fem']:.4f} %, "
          f"sigma_yy {100*info['e_syy_fem']:.4f} %")
    print(f"  error relatif L2 vs Kirsch : u_x {100*info['e_u_ana']:.4f} %, "
          f"u_y {100*info['e_v_ana']:.4f} %, "
          f"sigma_yy {100*info['e_syy_ana']:.4f} %")
    print("  SCF : " + ", ".join(f"{k} {v:.4f}" for k, v in scf.items()))
    print(f"  RMSE sigma_yy sepanjang y=0 (DEM vs FEM) : {rmse:.4f} MPa")


if __name__ == "__main__":
    main()
