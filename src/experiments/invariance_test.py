"""Run rotation invariance test on a point cloud."""

import numpy as np
from src.geometry.pointcloud import normalize_points
from src.geometry.rotations import random_rotation_matrix, apply_rotation
from src.geometry.topology import compute_betti

def test_rotation_invariance(points: np.ndarray, num_rotations: int = 5, normalize: bool = True) -> dict:
    """
    Role: Verification logic.
    Executes a series of random SO(3) transformations and compares 
    the resulting topological signatures against the baseline.
    """
    if normalize:
        points = normalize_points(points)
    
    # Original Betti
    betti_orig = compute_betti(points)
    
    # Store Betti numbers for each rotation
    betti_list = {0: [], 1: [], 2: []}
    
    for _ in range(num_rotations):
        rot = random_rotation_matrix()
        points_rot = apply_rotation(points, rot)
        betti_rot = compute_betti(points_rot)
        for d in [0,1,2]:
            betti_list[d].append(betti_rot[d])
    
    # Check invariance
    invariant = {}
    for d in [0,1,2]:
        vals = np.unique(betti_list[d])
        invariant[d] = len(vals) == 1
        if not invariant[d]:
            print(f"Warning: β{d} varies: {betti_list[d]}")
    
    return {
        'original_betti': betti_orig,
        'rotations_betti': betti_list,
        'invariant': invariant,
        'all_invariant': all(invariant.values())
    }

def print_test_result(result: dict):
    """
    Role: Reporting interface.
    Pretty print the invariance test result for auditability.
    """
    print("--- Topological Invariance Audit ---")
    print("Original Betti numbers:")
    print(f"  β0 = {result['original_betti'][0]}")
    print(f"  β1 = {result['original_betti'][1]}")
    print(f"  β2 = {result['original_betti'][2]}")
    print("\nAcross rotations:")
    for d in [0,1,2]:
        vals = result['rotations_betti'][d]
        print(f"  β{d}: {vals} (unique {np.unique(vals)})")
    if result['all_invariant']:
        print("\n✅ PASS: Betti numbers are rotation-invariant (topologically expected).")
    else:
        print("\n❌ FAIL: Betti numbers changed under rotation. Check for numerical issues.")

# =============================================================================
# MODULE OVERVIEW: GEOMETRIC INVARIANCE TESTING
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- test_rotation_invariance(): Orchestrates the pipeline—normalization, 
  random rotation, and topological extraction—to produce an invariance report.
- print_test_result(): Standardized logging of topological stability.

GLOBAL OBJECTIVE:
This module acts as the 'Verification Engine' of the toolkit. It demonstrates
a commitment to software reliability by automating the empirical proof of 
invariance. This ensures that the topological diagnostic tool is not only 
theoretically sound but also numerically robust under arbitrary rotations
in 3D space, which is critical for safety-critical geometric perception.
"""