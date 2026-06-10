#!/usr/bin/env python3
"""
Torus Point Cloud Generation
----------------------------
Generates a synthetic torus manifold for testing topological 
stability and geometric invariance.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def generate_torus(n_points: int = 800, R: float = 2.0, r: float = 0.8) -> np.ndarray:
    """
    Role: Manifold synthesis.
    Generates a synthetic point cloud sampled from a torus manifold, 
    defined by major radius R and minor radius r.
    """
    theta = np.random.uniform(0, 2 * np.pi, n_points)
    phi = np.random.uniform(0, 2 * np.pi, n_points)
    
    x = (R + r * np.cos(phi)) * np.cos(theta)
    y = (R + r * np.cos(phi)) * np.sin(theta)
    z = r * np.sin(phi)
    
    return np.column_stack([x, y, z])

if __name__ == "__main__":
    points = generate_torus()
    
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    out_path = "data/torus.xyz"
    
    np.savetxt(out_path, points, delimiter=',')
    print(f"Saved torus with {points.shape[0]} points to {out_path}")

# =============================================================================
# MODULE OVERVIEW: DATA GENERATION
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- generate_torus(): Parameterized generator for 3D point sets on a torus.

GLOBAL OBJECTIVE:
This module provides controlled input data for geometric pipelines. By using a 
synthetic manifold with known topological characteristics (e.g., specific Betti
numbers), we establish a baseline to validate that our topological and spectral
diagnostic tools are functioning correctly before applying them to noisier, 
real-world data.
"""