"""Shared journal style: vector PDF, embedded TrueType, Okabe-Ito palette, English labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", pink="#CC79A7")
C_FEM, C_DEM, C_ANA, C_BAD = "black", OI["blue"], OI["green"], OI["verm"]
C_PINN, C_VPINN, C_DEMF = OI["blue"], OI["orange"], OI["green"]   # same as pipeline figure
W2, W1 = 7.1, 3.46      # double and single column width in inches (about 18 and 8.8 cm)

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False,
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

def panel_label(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
