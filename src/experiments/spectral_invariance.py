"""Test rotation invariance of Laplacian eigenvalues."""

import numpy as np
from src.geometry.laplacian import compute_laplacian_spectrum
from src.geometry.rotations import random_rotation_matrix, apply_rotation

def test_spectral_invariance(points: np.ndarray, num_rotations: int = 5,
                             k: int = 10, n_eigenvalues: int = 5) -> dict:
    spec_orig = compute_laplacian_spectrum(points, k=k, n_eigenvalues=n_eigenvalues)
    rotated_spectra = []
    max_diff = 0.0
    for _ in range(num_rotations):
        rot = random_rotation_matrix()
        points_rot = apply_rotation(points, rot)
        spec_rot = compute_laplacian_spectrum(points_rot, k=k, n_eigenvalues=n_eigenvalues)
        rotated_spectra.append(spec_rot)
        # Use absolute difference scaled by mean of original spectrum
        scale = np.mean(np.abs(spec_orig)) + 1e-8
        diff = np.max(np.abs(spec_rot - spec_orig) / scale)
        max_diff = max(max_diff, diff)
    return {
        'original_spectrum': spec_orig,
        'rotated_spectra': rotated_spectra,
        'max_relative_diff': max_diff,
        'invariant': max_diff < 1e-2   # relaxed tolerance for numerical stability
    }