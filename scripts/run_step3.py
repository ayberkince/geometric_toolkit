#!/usr/bin/env python3
"""Run spectral invariance test and plot eigenvalues."""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.geometry.pointcloud import load_xyz, normalize_points
from src.experiments.spectral_invariance import test_spectral_invariance

def plot_spectra(results, save_path="output/laplacian_spectrum.png"):
    """Plot original and rotated eigenvalues as bar groups."""
    spec_orig = results['original_spectrum']
    rotated_spectra = results['rotated_spectra']
    n_vals = len(spec_orig)
    n_rots = len(rotated_spectra)
    
    # Create a bar chart: one group per eigenvalue index, with original and multiple rotations
    x = np.arange(n_vals)
    width = 0.8 / (n_rots + 1)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    # Original bars
    ax.bar(x - width*(n_rots/2), spec_orig, width, label='Original', color='blue')
    # Rotated bars (slightly offset)
    for i, spec_rot in enumerate(rotated_spectra):
        offset = width * (i - (n_rots-1)/2)
        ax.bar(x + offset, spec_rot, width, label=f'Rotation {i+1}', alpha=0.7)
    
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Laplacian eigenvalue')
    ax.set_title('Graph Laplacian Spectrum Invariance under Rotation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved spectrum plot to {save_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_step3.py <pointcloud.xyz>")
        sys.exit(1)
    
    filename = sys.argv[1]
    points = load_xyz(filename)
    print(f"Loaded {points.shape[0]} points from {filename}")
    
    # Normalize (important for consistent k-NN distances)
    points = normalize_points(points)
    
    # Run invariance test
    results = test_spectral_invariance(points, num_rotations=3, k=10, n_eigenvalues=5)
    
    print("Original spectrum (first 5 eigenvalues):")
    print(np.round(results['original_spectrum'], 6))
    print(f"\nMax relative difference across rotations: {results['max_relative_diff']:.2e}")
    if results['invariant']:
        print("✅ PASS: Laplacian eigenvalues are rotation-invariant (numerically).")
    else:
        print("⚠️ WARNING: Eigenvalues changed beyond tolerance. Check numerical stability.")
    
    plot_spectra(results)