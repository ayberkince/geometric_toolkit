"""Sweep noise levels and measure Betti numbers."""

import numpy as np
from src.geometry.topology import compute_betti
from src.geometry.noise import add_gaussian_noise

def noise_sensitivity_curve(points: np.ndarray, sigma_values: list, 
                            persistence_threshold: float = 0.25,
                            n_repeats: int = 3) -> dict:
    """
    For each noise level, compute mean and std of Betti numbers over repeats.
    """
    results = {
        'sigma': sigma_values,
        'beta0_mean': [], 'beta0_std': [],
        'beta1_mean': [], 'beta1_std': [],
        'beta2_mean': [], 'beta2_std': []
    }
    
    for sigma in sigma_values:
        betti_list = {0: [], 1: [], 2: []}
        for _ in range(n_repeats):
            noisy_pts = add_gaussian_noise(points, sigma)
            # Use correct keyword argument
            betti = compute_betti(noisy_pts, persistence_threshold=persistence_threshold)
            for d in [0,1,2]:
                betti_list[d].append(betti[d])
        
        for d in [0,1,2]:
            mean_val = np.mean(betti_list[d])
            std_val = np.std(betti_list[d])
            results[f'beta{d}_mean'].append(mean_val)
            results[f'beta{d}_std'].append(std_val)
        
        print(f"σ={sigma:.3f}: β₁ = {results['beta1_mean'][-1]:.1f} ± {results['beta1_std'][-1]:.2f}")
    
    return results