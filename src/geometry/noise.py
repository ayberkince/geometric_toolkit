import numpy as np

"""
Geometric Perturbation Module
-----------------------------
Provides utilities for simulating sensor noise to assess the robustness 
of topological and spectral signatures under additive Gaussian perturbation.
"""

def add_gaussian_noise(points: np.ndarray, sigma: float) -> np.ndarray:
    """
    Role: Signal perturbation.
    Adds i.i.d. Gaussian noise to each coordinate.
    
    Args:
        points: (N, 3) array, assumed normalized (centered, unit sphere).
        sigma: Standard deviation of noise (relative to normalized scale).
        
    Returns:
        points with noise: (N, 3) array.
    """
    noise = np.random.normal(0, sigma, size=points.shape)
    return points + noise

def compute_snr(points: np.ndarray, sigma: float) -> float:
    """
    Role: Diagnostic metric.
    Calculates the Signal-to-Noise Ratio (SNR) in decibels (dB). 
    Used to quantify the noise level relative to the intrinsic signal 
    of the normalized geometry.
    """
    signal = np.mean(np.linalg.norm(points, axis=1))
    if sigma > 0:
        return 20 * np.log10(signal / sigma)
    return np.inf

# =============================================================================
# MODULE OVERVIEW: GEOMETRIC PERTURBATION
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- add_gaussian_noise(): Simulates environmental/sensor jitter on the manifold.
- compute_snr(): Provides a decibel-scale metric to characterize the 
  noise floor of the experiment.

GLOBAL OBJECTIVE:
This module allows us to evaluate 'Topological Robustness'. By adding controlled
Gaussian noise, we can track how the persistence of homological features 
(Betti numbers) degrades as the Signal-to-Noise Ratio decreases. This is 
essential for identifying the operational limits of your 3D diagnostic tools 
in real-world, non-ideal environments.
"""