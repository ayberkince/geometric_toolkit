#!/usr/bin/env python3
"""
Mesh Sampling Utility
---------------------
Provides a command-line interface to convert surface mesh data (.off) 
into normalized point cloud data (.xyz) for geometric analysis.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.geometry.pointcloud import load_off_and_sample, save_xyz

if __name__ == "__main__":
    # Role: CLI input handling
    if len(sys.argv) < 2:
        print("Usage: python sample_mesh.py <input.off> [output.xyz] [n_points]")
        sys.exit(1)
        
    infile = sys.argv[1]
    outfile = sys.argv[2] if len(sys.argv) > 2 else infile.replace('.off', '.xyz')
    n_points = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    
    # Role: Data processing (Mesh surface discretization)
    points = load_off_and_sample(infile, n_points)
    save_xyz(points, outfile)
    
    print(f"Sampled {n_points} points from {infile} -> {outfile}")

# =============================================================================
# MODULE OVERVIEW: MESH SAMPLING UTILITY
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- load_off_and_sample(): Discretizes a continuous manifold surface into 
  a uniform point distribution.
- save_xyz(): Exports the discretized point set for integration into the 
  diagnostic pipeline.

GLOBAL OBJECTIVE:
This module enables the conversion of standard 3D CAD/mesh datasets into the 
point-cloud format required for topological and spectral analysis. By 
maintaining a consistent point count (n_points), we ensure that downstream 
homological computations (like Betti number calculation) are consistent 
across different geometric inputs, reducing sampling-induced variance.
"""