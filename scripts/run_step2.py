#!/usr/bin/env python3
import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.geometry.pointcloud import load_xyz, normalize_points
from src.experiments.noise_sensitivity import noise_sensitivity_curve

def plot_noise_sensitivity(results, save_path="output/noise_sensitivity.png"):
    sigma = results['sigma']
    beta1_mean = results['beta1_mean']
    beta1_std = results['beta1_std']
    
    plt.figure(figsize=(8,5))
    plt.errorbar(sigma, beta1_mean, yerr=beta1_std, fmt='o-', capsize=3, color='darkred')
    plt.axhline(y=2, color='gray', linestyle='--', label='True β₁ (no noise)')
    plt.xlabel('Noise std dev σ')
    plt.ylabel('β₁ (number of holes)')
    plt.title('Topological Robustness: Torus under Gaussian Noise')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.close()  # avoid display issues on headless Linux

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_step2.py <pointcloud.xyz>")
        sys.exit(1)
    
    filename = sys.argv[1]
    points = load_xyz(filename)
    print(f"Loaded {points.shape[0]} points")
    
    points = normalize_points(points)
    
    sigma_values = np.arange(0, 0.31, 0.02).tolist()
    print(f"Testing noise levels: {sigma_values}")
    
    results = noise_sensitivity_curve(points, sigma_values, 
                                      persistence_threshold=0.25,
                                      n_repeats=3)
    
    plot_noise_sensitivity(results)