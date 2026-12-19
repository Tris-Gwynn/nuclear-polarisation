"""Paper Fig. 8: transverse polarisation of two nuclei with the field on axis.

Change in singlet yield Delta Phi_S for complete polarisation along x or y of
both nuclei, with the field along the hyperfine z axis, for A2 = lambda A1 on
(a, b) the donor and (c, d) the acceptor. Yields are infinite-time values from
the closed form, Eq. (27).

Input:  Figure_8/figure8_data.npz, written by 8_generate_two_nucleus_checks.py
Output: Figure_8/figure8.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)

INPUT_FILE = "Figure_8/figure8_data.npz"   # stored curves are Delta Phi_S
data = np.load(INPUT_FILE)
B0_values = data["B0_values"]

LAMBDA_VALUES = [0.00, 0.25, 0.50, 0.75, 1.00]
CONFIGS = [("donor", "Donor"), ("acceptor", "Acceptor")]
# (preparation key, polarisation axis label): one column per transverse axis
COMPONENTS = [("Px", "x"), ("Py", "y")]

# Same lambda colouring as Figs. 7 and 8: lambda = 0 black dashed, lambda > 0 on a blue ramp
blues = sns.color_palette("Blues", as_cmap=True)
ramp = [blues(v) for v in np.linspace(0.35, 1.0, len(LAMBDA_VALUES) - 1)]
lambda_colors = ["black"] + ramp
lambda_styles = ["--"] + ["-"] * (len(LAMBDA_VALUES) - 1)

fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, sharey=True)
panel_labels = iter("abcd")

for row, (config, config_name) in enumerate(CONFIGS):
    for col, (prep, axis_name) in enumerate(COMPONENTS):
        ax = axes[row, col]
        for lam, color, ls in zip(LAMBDA_VALUES, lambda_colors, lambda_styles):
            ax.plot(B0_values, data[f"{config}_lambda_{lam:.2f}_z_{prep}"],
                    color=color, linestyle=ls, linewidth=1.4,
                    label=rf"$\lambda={lam:.2f}$")
        ax.axhline(0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
        ax.set_title(rf"({next(panel_labels)}) {config_name}, $\Delta\Phi_{axis_name}$")
        if col == 0:
            ax.set_ylabel(r"$\Delta\Phi_S$")
        if row == len(CONFIGS) - 1:
            ax.set_xlabel(r"$B_0$ (mT)")

axes[0, 0].set_xlim(B0_values.min(), B0_values.max())
axes[1, 0].legend(frameon=False, fontsize=7)

sns.despine(fig=fig)
fig.tight_layout()
#fig.savefig("Figure_8/figure8.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig("Figure_8/figure8.pdf", bbox_inches="tight", pad_inches=0.02)
print("Saved figure8.pdf")