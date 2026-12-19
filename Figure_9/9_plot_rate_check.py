"""Paper Fig. 9: off-axis response with slower triplet recombination.

Change in singlet yield Delta Phi_alpha = Phi_S(P_alpha = 1) - Phi_S(0),
Eq. (12), for complete polarisation along x, y and z (panels a to c), with the
field off-axis at theta = phi = pi/4, k_S = 1 us^-1 and k_T = 1, 0.5 and
0.1 us^-1. All curves are propagated yields at the same 5000 fields.

Input:  Figure_3/figure3_data.npz (k_T = 1, written by Figure_3/3_generate_off_axis.py)
        Figure_9/figure9_half_triplet.npz and Figure_9/figure9_slow_triplet.npz
        (written by 9_generate_rate_check.py)
Output: Figure_9/figure9.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)

# 5000-point data: equal-rate baseline from Fig. 3, reduced triplet rates from
# 9_generate_rate_check.py. Entries are (file, key prefix).
FILES = {
    "baseline":     ("Figure_3/figure3_data.npz", ""),
    "half_triplet": ("Figure_9/figure9_half_triplet.npz", "half_triplet_"),
    "slow_triplet": ("Figure_9/figure9_slow_triplet.npz", "slow_triplet_"),
}
loaded = {rate: (np.load(path), prefix) for rate, (path, prefix) in FILES.items()}
B0_values = loaded["baseline"][0]["B0_values"]
for rate, (d, _) in loaded.items():
    assert np.allclose(d["B0_values"], B0_values), f"field grid mismatch for {rate}"

AXES = ["Px", "Py", "Pz"]
AXIS_TITLES = {
    "Px": r"$\Delta\Phi_x$",
    "Py": r"$\Delta\Phi_y$",
    "Pz": r"$\Delta\Phi_z$",
}
RATES = ["baseline", "half_triplet", "slow_triplet"]
RATE_LABELS = {
    "baseline": r"$k_T=1.0$",
    "half_triplet": r"$k_T=0.5$",
    "slow_triplet": r"$k_T=0.1$",
}

# Baseline in black, reduced rates on a green ramp (darker = slower)
greens = sns.color_palette("Greens", as_cmap=True)
RATE_COLORS = {
    "baseline": "black",
    "half_triplet": greens(0.5),
    "slow_triplet": greens(0.95),
}
RATE_STYLES = {
    "baseline": "--",
    "half_triplet": "-",
    "slow_triplet": "-",
}

fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)

for ax, axis_key in zip(axes, AXES):
    for rate in RATES:
        d, prefix = loaded[rate]
        # Delta Phi_alpha, Eq. (12)
        delta_phi = d[f"{prefix}{axis_key}"] - d[f"{prefix}P0"]
        ax.plot(B0_values, delta_phi, label=RATE_LABELS[rate],
                color=RATE_COLORS[rate], linestyle=RATE_STYLES[rate], linewidth=1.4)

    ax.axhline(0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
    ax.set_xlim(B0_values.min(), B0_values.max())
    ax.set_xlabel(r"$B_0$ (mT)")
    ax.set_title(AXIS_TITLES[axis_key])

axes[0].set_ylabel(r"$\Delta\Phi_S$")
axes[-1].legend(frameon=False, fontsize=8)

sns.despine(fig=fig)
fig.tight_layout(w_pad=0.8)
#fig.savefig("Figure_9/figure9.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig("Figure_9/figure9.pdf", bbox_inches="tight", pad_inches=0.02)
print("Saved figure9.pdf")