#!/usr/bin/env python3
"""
Main Entry Point: Geometric Invariance Experiment
-------------------------------------------------
Orchestrates the loading, subsampling, invariance testing, and 
visualization of 3D point cloud data.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.geometry.pointcloud import load_xyz
from src.experiments.invariance_test import test_rotation_invariance, print_test_result
from src.visualization.plot_2d import plot_original_vs_rotated
from src.geometry.rotations import random_rotation_matrix, apply_rotation

if __name__ == "__main__":
    # Role: CLI input handling
    if len(sys.argv) < 2:
        print("Usage: python run_step1.py <pointcloud.xyz>")
        sys.exit(1)
    
    filename = sys.argv[1]
    points = load_xyz(filename)
    print(f"Loaded {points.shape[0]} points from {filename}")
    
    # Role: Resource management (subsampling for computational efficiency)
    if points.shape[0] > 1500:
        print("Subsampling to 800 points for topological consistency.")
        idx = np.random.choice(points.shape[0], 800, replace=False)
        points = points[idx]
    
    # Role: Invariance experiment orchestration
    result = test_rotation_invariance(points, num_rotations=1, normalize=True)
    print_test_result(result)
    
    # Role: Diagnostic visualization
    print("\nGenerating diagnostic rotation figure...")
    os.makedirs('output', exist_ok=True)
    rotated = apply_rotation(points, random_rotation_matrix())
    plot_original_vs_rotated(points, rotated, save_path="output/rotation_example.png")
    print("Saved visualization to output/rotation_example.png")

# =============================================================================
# MODULE OVERVIEW: MAIN EXPERIMENT ORCHESTRATOR
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- CLI Integration: Accepts point cloud file paths for rapid experimentation.
- Subsampling: Maintains consistent computational cost for topological analysis.
- Experiment Runner: Coordinates data loading, rotation testing, and visualization.

GLOBAL OBJECTIVE:
This script serves as the primary gateway to your research toolkit. It provides 
a standardized workflow to empirically prove the stability of your geometric 
features. By combining data ingestion with automated verification (testing and 
plotting), it demonstrates a professional approach to reproducible research in 
geometric deep learning.
"""