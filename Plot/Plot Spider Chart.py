import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['AlexNet', 'VGG19', 'ResNet152']
gauss = [45.94, 94.52, 64.47]
jigsaw = [47.36, 91.13, 52.22]
perlin = [53.63, 94.00, 49.06]

# Radar setup
labels = models
num_vars = len(labels)

angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]  # close the loop

def close(values):
    return values + values[:1]

gauss_c = close(gauss)
jigsaw_c = close(jigsaw)
perlin_c = close(perlin)

# Colors (color-blind friendly)
colors = {
    'Gauss': '#f2ab85',
    'Jigsaw': '#8ed973',
    'Perlin': '#a6cbed'
}

plt.figure(figsize=(6.5, 6.5))
ax = plt.subplot(111, polar=True)

# Plot
ax.plot(angles, gauss_c, label='Gauss', color=colors['Gauss'], linewidth=2)
ax.fill(angles, gauss_c, color=colors['Gauss'], alpha=0.25)

ax.plot(angles, jigsaw_c, label='Jigsaw', color=colors['Jigsaw'], linewidth=2)
ax.fill(angles, jigsaw_c, color=colors['Jigsaw'], alpha=0.25)

ax.plot(angles, perlin_c, label='Perlin', color=colors['Perlin'], linewidth=2)
ax.fill(angles, perlin_c, color=colors['Perlin'], alpha=0.25)

# Axis & ticks
ax.set_thetagrids(np.degrees(angles[:-1]), labels)
ax.set_ylim(0, 100)
ax.set_rlabel_position(0)
ax.tick_params(labelsize=11)

# Title & legend
plt.title('Transferability of UAPs Trained on VGG19', pad=18)
leg = plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True)
leg.get_frame().set_alpha(0.9)
leg.get_frame().set_linewidth(0.0)

plt.tight_layout()
plt.show()
