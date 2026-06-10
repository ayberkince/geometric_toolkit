#!/usr/bin/env python3
"""Combine the three result images into a single three-panel figure."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import os

output_dir = "output"
images = {
    "rotation_example.png": "(a) Rotation Invariance",
    "noise_sensitivity.png": "(b) Noise Sensitivity (β₁ decay)",
    "laplacian_spectrum.png": "(c) Laplacian Spectrum Invariance"
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (filename, title) in zip(axes, images.items()):
    path = os.path.join(output_dir, filename)
    if os.path.exists(path):
        img = Image.open(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
    else:
        ax.text(0.5, 0.5, f"Missing:\n{filename}", ha='center', va='center')
        ax.set_title(title, fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "composite_figure.png"), dpi=200, bbox_inches='tight')
plt.close()
print("Saved composite figure to output/composite_figure.png")