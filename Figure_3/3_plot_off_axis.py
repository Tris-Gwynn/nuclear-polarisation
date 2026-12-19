"""Paper Fig. 3: change in singlet yield for an off-axis field.

Plots Delta Phi_alpha = Phi_S(P_alpha = 1) - Phi_S(0), Eq. (12), for complete
polarisation along x, y and z, with the field at theta = phi = pi/4.

The figure is written in two layouts with identical content: a single-column
version for the paper and a wide version for the thesis.

Input:  Figure_3/figure3_data.npz, written by 3_generate_off_axis.py
Output: Figure_3/figure3.pdf (paper, single column)
        Figure_3/figure3_wide.pdf (thesis)
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)
palette = sns.color_palette("bright")

OFFAXIS_FILE = "Figure_3/figure3_data.npz"

# Output layouts: figure size (inches) and output path without extension
LAYOUTS = {
    "paper":  {"figsize": (5, 3),  "out": "Figure_3/figure3"},
    "thesis": {"figsize": (10, 3), "out": "Figure_3/figure3_wide"},
}

offaxis = np.load(OFFAXIS_FILE)
B0_values = offaxis["B0_values"]
# Unpolarised yield, subtracted from each curve to give Delta Phi_alpha (Eq. 12)
p0 = offaxis["P0"]

# (data key, legend label, colour)
COMPONENTS = [
    ("Px", r"$\Delta\Phi_x$", palette[3]),
    ("Py", r"$\Delta\Phi_y$", palette[2]),
    ("Pz", r"$\Delta\Phi_z$", palette[0]),
]

for layout, settings in LAYOUTS.items():
    fig, ax = plt.subplots(figsize=settings["figsize"])

    for key, label, color in COMPONENTS:
        ax.plot(B0_values, offaxis[key] - p0, label=label, color=color, linewidth=1.4)

    ax.axhline(0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=0)

    ax.set_xlim(B0_values.min(), B0_values.max())
    ax.set_xlabel(r"$B_0$ (mT)")
    ax.set_ylabel(r"$\Delta\Phi_\alpha$")
    ax.set_title(r"Off-axis field, $(\theta,\phi)=(\pi/4,\pi/4)$")
    ax.legend(frameon=False)

    sns.despine(fig=fig)
    fig.tight_layout()
    #fig.savefig(f"{settings['out']}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{settings['out']}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {settings['out']}.pdf ({layout})")