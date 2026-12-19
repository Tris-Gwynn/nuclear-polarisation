"""Paper Fig. 1.

Change in singlet yield, Delta Phi_alpha = Phi_S(P_alpha = 1) - Phi_S(0)
(Eq. 12), for complete polarisation of a single spin-1/2 nucleus along each
Cartesian axis alpha, as a function of field strength B0. The field lies along
the hyperfine principal axis x (left panel), y (centre) or z (right). Dotted
vertical lines mark the singlet-connected eigenstate crossings, labelled by
their field value in mT.

Reads Figure_1/figure1_data.npz written by 1_generate_orientation_sweep.py.
Reads Figure_1/crossings_<axis>.csv written by 1_eigen_search.py.

Display detail: the x and z curves are shifted vertically by +0.0005 and
-0.0005 (last entry of COMPONENTS), so that curves that are identically zero
on an axis do not hide one another. The plotted curves therefore differ from
Delta Phi_alpha by that constant.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)
palette = sns.color_palette("bright")

INPUT_FILE = "Figure_1/figure1_data.npz"

data = np.load(INPUT_FILE)
B0_values = data["B0_values"]


# Fields (mT) of the singlet-connected eigenstate crossings, written by
# 1_eigen_search.py. Crossings with S_ij = 0 do not contribute and are omitted.
def load_crossings(axis):
    rows = np.atleast_1d(np.genfromtxt(f"Figure_1/crossings_{axis}.csv", delimiter=",",
                                       names=True, dtype=None, encoding="utf-8"))
    return [float(r["B0_refined"]) for r in rows if r["kind"] == "connected"]


RESONANCE_Bx = load_crossings("x")
RESONANCE_By = load_crossings("y")
RESONANCE_Bz = load_crossings("z")

ORIENTATIONS = ["Bx", "By", "Bz"]
ORIENTATION_TITLES = {
    "Bx": r"$B \parallel x$",
    "By": r"$B \parallel y$",
    "Bz": r"$B \parallel z$",
}
ORIENTATION_RESONANCES = {
    "Bx": RESONANCE_Bx,
    "By": RESONANCE_By,
    "Bz": RESONANCE_Bz,
}

# Lines whose field label goes at the top of the panel, given as positions in
# the list of crossings for that orientation (ordered by field, counting from
# 0). All other labels go at the bottom.
LABEL_TOP = {"Bz": [0]}

# Lines whose field label goes left of the line instead of right, as positions
# in the list of crossings for that orientation (counting from 0). For B || z
# the 0.3515 mT label would otherwise sit on the 0.3870 mT peak.
LABEL_LEFT = {"Bz": [1]}

# (data key, legend label, colour, vertical display offset), see the note on
# the offsets in the module docstring.
COMPONENTS = [
    ("Px", r"$\Delta\Phi_x$", palette[3], +0.0005),
    ("Py", r"$\Delta\Phi_y$", palette[2], 0.0),
    ("Pz", r"$\Delta\Phi_z$", palette[0], -0.0005),
]

fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)

for ax, orient in zip(axes, ORIENTATIONS):
    # Unpolarised yield for this field direction, subtracted from each curve
    # to give Delta Phi_alpha (Eq. 12).
    p0 = data[f"{orient}_P0"]
    for key, label, color, offset in COMPONENTS:
        ax.plot(B0_values, data[f"{orient}_{key}"] - p0 + offset,
                label=label, color=color, linewidth=1.4)

    ax.axhline(0.0, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
    for n, B0_res in enumerate(ORIENTATION_RESONANCES[orient]):
        ax.axvline(B0_res, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
        # Field value of the crossing in mT, to four decimals as in Table I.
        # Label at the bottom of the panel unless listed in LABEL_TOP.
        top = n in LABEL_TOP.get(orient, [])
        left = n in LABEL_LEFT.get(orient, [])
        ax.annotate(f"{B0_res:.4f}", xy=(B0_res, 1.0 if top else 0.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(-2 if left else 2, -2 if top else 2), textcoords="offset points",
                    rotation=90, ha="right" if left else "left", va="top" if top else "bottom",
                    fontsize=7, color="0.4")

    ax.set_xlim(B0_values.min(), B0_values.max())
    ax.set_xlabel(r"$B_0$ (mT)")
    ax.set_title(ORIENTATION_TITLES[orient])

sns.despine(fig=fig)
axes[0].set_ylabel(r"$\Delta\Phi_\alpha$")
axes[-1].legend(frameon=False, fontsize=8)

fig.tight_layout(w_pad=0.8)
#fig.savefig("Figure_1/figure1.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig("Figure_1/figure1.pdf", bbox_inches="tight", pad_inches=0.02)
print("Saved figure1.pdf")