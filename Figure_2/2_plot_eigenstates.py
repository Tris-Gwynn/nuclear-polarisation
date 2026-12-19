"""Paper Fig. 2: singlet yield for B || z with the nucleus prepared along +z, 0, -z.

Plots Phi_S(B0) for Pz = +1, 0 and -1. Dotted vertical lines mark the
singlet-connected eigenstate crossings for B || z, the same fields as in
Fig. 1, labelled by their field value in mT.

The figure is written in two layouts with identical content: a single-column
version for the paper and a wide version for the thesis.

Input:  Figure_2/figure2_data.npz, written by 2_generate_eigenstate.py
        Figure_1/crossings_z.csv, written by 1_eigen_search.py
Output: Figure_2/figure2.pdf, Figure_2/figure2.png (paper, single column)
        Figure_2/figure2_wide.pdf, Figure_2/figure2_wide.png (thesis)
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)
palette = sns.color_palette("bright")

INPUT_FILE = "Figure_2/figure2_data.npz"
CROSSINGS_FILE = "Figure_1/crossings_z.csv"

# Output layouts: figure size (inches) and output path without extension
LAYOUTS = {
    "paper":  {"figsize": (5, 3),  "out": "Figure_2/figure2"},
    "thesis": {"figsize": (10, 3), "out": "Figure_2/figure2_wide"},
}

data = np.load(INPUT_FILE)
B0_values = data["B0_values"]


# Fields (mT) of the singlet-connected eigenstate crossings, written by
# 1_eigen_search.py. Crossings with S_ij = 0 do not contribute and are omitted.
def load_crossings(path):
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))
    return [float(r["B0_refined"]) for r in rows if r["kind"] == "connected"]


RESONANCE_B0 = load_crossings(CROSSINGS_FILE)

# Lines whose field label goes at the top of the panel, as positions in
# RESONANCE_B0 (ordered by field, counting from 0). All other labels go at the
# bottom. The 0.1292 mT label sits at the top, where the curves leave room.
LABEL_TOP = [0]

# Lines whose field label goes left of the line instead of right, as positions
# in RESONANCE_B0 (counting from 0).
LABEL_LEFT = []

# (data key, legend label, colour, line style)
CURVES = [
    ("curve_plus",  r"$P_z=+1$", palette[3], "-"),
    ("curve_zero",  r"$P_z=0$",  "0.15",     "--"),
    ("curve_minus", r"$P_z=-1$", palette[4], "-"),
]

for layout, settings in LAYOUTS.items():
    fig, ax = plt.subplots(figsize=settings["figsize"])

    for key, label, color, ls in CURVES:
        ax.plot(B0_values, data[key], label=label, color=color,
                linestyle=ls, linewidth=1.4)

    for n, B0_res in enumerate(RESONANCE_B0):
        ax.axvline(B0_res, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
        # Field value of the crossing in mT, to four decimals as in Table I.
        # Label at the bottom of the panel unless listed in LABEL_TOP.
        top = n in LABEL_TOP
        left = n in LABEL_LEFT
        ax.annotate(f"{B0_res:.4f}", xy=(B0_res, 1.0 if top else 0.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(-2 if left else 2, -2 if top else 2), textcoords="offset points",
                    rotation=90, ha="right" if left else "left", va="top" if top else "bottom",
                    fontsize=7, color="0.4")

    ax.set_xlim(B0_values.min(), B0_values.max())
    ax.set_xlabel(r"$B_0$ (mT)")
    ax.set_ylabel(r"$\Phi_S$")
    ax.set_title(r"Resonance switching, $B \parallel z$")
    ax.legend(frameon=False)

    sns.despine(fig=fig)
    fig.tight_layout()
    #fig.savefig(f"{settings['out']}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{settings['out']}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {settings['out']}.pdf ({layout})")