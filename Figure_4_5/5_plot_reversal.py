"""Paper Fig. 5: field-reversal asymmetry eta_alpha(n) - eta_alpha(-n).

Asymmetry of the integrated response of Fig. 4, Eq. (31), under reversal of
the field direction, over the upper hemisphere, one panel per polarisation
direction, on a shared diverging colour scale. The asymmetry is odd under
n -> -n, so the lower hemisphere carries no extra information. It vanishes on
the three principal planes (Sec. III D).

The script also prints max |eta_alpha(n) - eta_alpha(-n)| / max eta_alpha for
each alpha, quoted in Sec. III D (approximately 21%, 20% and 39%).

Input:  Figure_4_5/orientation_map.npz, written by 4_generate_orientation_map.py
Output: Figure_4_5/figure5.pdf
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(context="paper", style="ticks", font_scale=1.1)

INPUT_FILE = "Figure_4_5/orientation_map.npz"
OUTPUT_STEM = "Figure_4_5/figure5"

d = np.load(INPUT_FILE)
thetas = np.degrees(d["thetas"].astype(float))
phis = np.degrees(d["phis"].astype(float))
A = d["area_abs"].astype(float)                    # eta_alpha, shape (N_theta, N_phi, 3)
Nt, Np = len(thetas), len(phis)

# -n has theta -> 180 - theta and phi -> phi + 180
D = A - A[Nt - 1 - np.arange(Nt)][:, (np.arange(Np) + Np // 2) % Np]
upper = thetas <= 90.0
Du, tu = D[upper], thetas[upper]
vmax = np.abs(Du).max()

print("max |D| / max A per polarisation:", np.round(np.abs(Du).reshape(-1, 3).max(0) / A.reshape(-1, 3).max(0), 3))

# Pixel edges, so each grid point sits at the centre of its pixel
dth, dph = tu[1] - tu[0], phis[1] - phis[0]
extent = [phis[0] - dph / 2, phis[-1] + dph / 2, tu[-1] + dth / 2, tu[0] - dth / 2]

# Principal axes in the upper hemisphere as ((phi, theta) in degrees, label)
AXIS_MARKS = [((0, 0), "z"), ((0, 90), "x"), ((180, 90), "x"), ((90, 90), "y"), ((270, 90), "y")]

fig, axes = plt.subplots(3, 1, figsize=(5, 7.6), sharex=True, constrained_layout=True)
for k, (ax, name) in enumerate(zip(axes, ("x", "y", "z"))):
    im = ax.imshow(Du[:, :, k], extent=extent, aspect=2, cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    for (ph, th), lab in AXIS_MARKS:
        ax.plot(ph, th, "o", ms=5, mfc="white", mec="black", mew=0.8, clip_on=False)
        ax.annotate(lab, (ph, th), xytext=(4, 4), textcoords="offset points", fontsize=9)
    # Off-axis direction of Fig. 3, theta = phi = 45 degrees
    ax.plot(45, 45, "^", ms=6, mfc="white", mec="black", mew=0.8)
    ax.set_title(rf"$\eta_{name}$")
    ax.set_ylabel(r"$\theta$ (deg)")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])           # stop markers padding the axes
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 30, 60, 90])

axes[-1].set_xlabel(r"$\phi$ (deg)")
cb = fig.colorbar(im, ax=axes, location="bottom", shrink=0.8, pad=0.02, aspect=40)
cb.locator = plt.MaxNLocator(5)
cb.update_ticks()
cb.set_label(r"$\eta_\alpha(\hat{\mathbf{n}})-\eta_\alpha(-\hat{\mathbf{n}})$ (mT)")

#fig.savefig(OUTPUT_STEM + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUTPUT_STEM + ".pdf", bbox_inches="tight", pad_inches=0.02)
print(f"Saved {OUTPUT_STEM}")