"""Paper Fig. 4: integrated response eta_alpha over all field directions.

eta_alpha(n) = int_0^{1 mT} |Delta Phi_alpha(B0 n)| dB0, Eq. (31), as a
function of field direction (theta, phi) in the hyperfine principal-axis frame,
one panel per polarisation direction alpha = x, y, z, on a shared colour scale.
Circles mark the principal axes and the triangle marks theta = phi = pi/4
(Fig. 3).

Input:  Figure_4_5/orientation_map.npz, written by 4_generate_orientation_map.py
Output: Figure_4_5/figure4.pdf
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)

INPUT_FILE = "Figure_4_5/orientation_map.npz"
OUTPUT_STEM = "Figure_4_5/figure4"

d = np.load(INPUT_FILE)
thetas = np.degrees(d["thetas"].astype(float))
phis = np.degrees(d["phis"].astype(float))
A = d["area_abs"].astype(float)                    # eta_alpha, shape (N_theta, N_phi, 3)

# Pixel edges, so each grid point sits at the centre of its pixel
dth, dph = thetas[1] - thetas[0], phis[1] - phis[0]
extent = [phis[0] - dph / 2, phis[-1] + dph / 2, thetas[-1] + dth / 2, thetas[0] - dth / 2]

# Principal axes as ((phi, theta) in degrees, label)
AXIS_MARKS = [((0, 0), "z"), ((0, 180), "z"), ((0, 90), "x"), ((180, 90), "x"), ((90, 90), "y"), ((270, 90), "y")]
# Off-axis direction of Fig. 3, (phi, theta) in degrees
OFFAXIS = (45, 45)

fig, axes = plt.subplots(3, 1, figsize=(5, 7.6), sharex=True, constrained_layout=True)
for k, (ax, name) in enumerate(zip(axes, ("x", "y", "z"))):
    im = ax.imshow(A[:, :, k], extent=extent, aspect="equal", cmap="Blues",
                   vmin=0, vmax=A.max(), interpolation="nearest")
    for (ph, th), lab in AXIS_MARKS:
        ax.plot(ph, th, "o", ms=5, mfc="white", mec="black", mew=0.8, clip_on=False)
        ax.annotate(lab, (ph, th), xytext=(4, 4 if th == 180 else -4), textcoords="offset points", fontsize=9)
    ax.plot(*OFFAXIS, "^", ms=6, mfc="white", mec="black", mew=0.8)
    ax.set_title(rf"$\eta_{name}$")
    ax.set_ylabel(r"$\theta$ (deg)")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])           # stop markers padding the axes
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 45, 90, 135, 180])

axes[-1].set_xlabel(r"$\phi$ (deg)")
cb = fig.colorbar(im, ax=axes, location="bottom", shrink=0.8, pad=0.02, aspect=40)
cb.locator = plt.MaxNLocator(5)
cb.update_ticks()
cb.set_label(r"$\eta_\alpha$ (mT)")

#fig.savefig(OUTPUT_STEM + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUTPUT_STEM + ".pdf", bbox_inches="tight", pad_inches=0.02)
print(f"Saved {OUTPUT_STEM}")