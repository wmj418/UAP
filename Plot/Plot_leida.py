from math import pi
import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Data
# -----------------------
labels = ['A model', 'B model', 'C model', 'D model', 'E model']
num_vars = len(labels)

data_red   = [4, 4, 5, 3, 5]
data_green = [3, 4, 2, 5, 3]
data_blue  = [4, 2, 4, 3, 3]

def close(vals):
    return vals + vals[:1]

data_red = close(data_red)
data_green = close(data_green)
data_blue = close(data_blue)

angles = np.linspace(0, 2*np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]

# -----------------------
# Figure (CVPR style)
# -----------------------
plt.rcParams.update({
    "font.size": 12,
    "font.family": "sans-serif"
})

fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))

# ⭐ make radar upright + clockwise
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# -----------------------
# Colors
# -----------------------
colors = {
    "red":   "#E41A1C",
    "green": "#4DAF4A",
    "blue":  "#377EB8"
}

# -----------------------
# Plot
# -----------------------
ax.plot(angles, data_red,   color=colors["red"],   linewidth=2.8, marker='o', markersize=5)
ax.fill(angles, data_red,   color=colors["red"],   alpha=0.10)

ax.plot(angles, data_green, color=colors["green"], linewidth=2.8, marker='s', markersize=5)
ax.fill(angles, data_green, color=colors["green"], alpha=0.10)

ax.plot(angles, data_blue,  color=colors["blue"],  linewidth=2.8, marker='^', markersize=5)
ax.fill(angles, data_blue,  color=colors["blue"],  alpha=0.10)

# -----------------------
# Axis labels
# -----------------------
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=12)
ax.tick_params(axis='x', pad=18)

# -----------------------
# Radial ticks (no numbers)
# -----------------------
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels([])
ax.set_ylim(0, 5.3)

# -----------------------
# Grid styling
# -----------------------
ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.6)
ax.spines['polar'].set_linewidth(1.2)
ax.spines['polar'].set_alpha(0.8)

# -----------------------
# SAVE FIGURE (SVG + high quality)
# -----------------------
plt.tight_layout()

plt.savefig("radar_cvpr.svg", format="svg", bbox_inches="tight")
plt.savefig("radar_cvpr.png", dpi=600, bbox_inches="tight")

plt.show()