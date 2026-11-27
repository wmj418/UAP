import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['AlexNet', 'VGG19', 'ResNet152']
gauss = [45.94, 94.52, 64.47]
jigsaw = [47.36, 91.13, 52.22]
perlin = [53.63, 94.00, 49.06]

x = np.arange(len(models))
width = 0.25

# Colors (color-blind friendly)
colors = {
    'Gauss': '#f2ab85',
    'Jigsaw': '#8ed973',
    'Perlin': '#a6cbed'
}

plt.figure(figsize=(6, 6))
plt.bar(x - width, gauss, width, label='Gauss', color=colors['Gauss'])
plt.bar(x, jigsaw, width, label='Jigsaw', color=colors['Jigsaw'])
plt.bar(x + width, perlin, width, label='Perlin', color=colors['Perlin'])

plt.xticks(x, models)
plt.ylabel('Fooling Rate (%)')
plt.xlabel('Target Models')
plt.title('Transferability of UAPs Trained on VGG19')

plt.legend(title='Prior Type')
plt.tight_layout()
plt.show()
