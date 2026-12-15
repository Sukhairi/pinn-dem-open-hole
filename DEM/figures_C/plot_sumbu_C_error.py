import numpy as np
import matplotlib.pyplot as plt

# e_syy_fem [%] at N=1458, adam_lbfgs (stage 1 matched schedule), from ringkasan_ablation_C_matched.csv
data = {
    "gauss": 0.0011,
    "uniform_resampled": 0.1408,
    "mixed_resampled": 0.1046,
    "uniform_random": 3369.15,
    "mixed": 1472.51,
    "hotspot": 2739.10,
    "clustered": 899.08,
    "clustered_naive": 311313.67,
}
labels = list(data.keys())
vals = list(data.values())
colors = ["#2e7d32" if v < 1 else "#c62828" for v in vals]

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.barh(labels, vals, color=colors)
ax.set_xscale("log")
ax.set_xlabel("Stress error e_syy against FEM (%), log scale")
ax.set_title("Axis C: stress error per collocation point scheme\n(N=1458, Adam+L-BFGS, architecture 5x64)")
ax.axvline(1.0, color="gray", ls="--", lw=1)
for b, v in zip(bars, vals):
    ax.text(v*1.15, b.get_y()+b.get_height()/2, f"{v:g}%", va="center", fontsize=9)
ax.set_xlim(1e-4, 1e7)
fig.tight_layout()
fig.savefig("sumbu_C_error_bar.png", dpi=150, bbox_inches="tight")
print("saved")
