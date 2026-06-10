import matplotlib.pyplot as plt
import numpy as np

"""
Geometric Visualization Module
------------------------------
Provides utilities for projecting 3D point sets into 2D manifolds for 
visual inspection and diagnostic verification.
"""

def plot_xy_projection(points: np.ndarray, title: str = "", ax=None, save_path: str = None):
    """
    Role: Projection interface.
    Projects 3D points onto the XY-plane and renders a 2D scatter plot.
    Useful for quick qualitative assessment of point cloud density and structure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    
    ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.6, c='blue')
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title)
    ax.set_aspect('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return ax

def plot_original_vs_rotated(original: np.ndarray, rotated: np.ndarray, save_path: str = None):
    """
    Role: Invariance verification.
    Renders side-by-side XY projections to visually confirm that the 
    geometric structure of the point cloud is preserved under rotation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_xy_projection(original, "Original", ax=axes[0])
    plot_xy_projection(rotated, "Rotated", ax=axes[1])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

# =============================================================================
# MODULE OVERVIEW: GEOMETRIC VISUALIZATION
# =============================================================================
"""
LOCAL FUNCTIONAL ROLES:
- plot_xy_projection(): Projects 3D spatial data into a 2D plane for debugging.
- plot_original_vs_rotated(): Facilitates side-by-side comparison to verify
  that transformations (rotations) do not distort the underlying manifold.

GLOBAL OBJECTIVE:
The primary goal of this module is to provide visual 'sanity checks' for 
geometric operations. While Betti numbers and spectral eigenvalues are 
mathematically rigorous, visualization is the final step in ensuring that 
data processing (e.g., normalization, sampling, or rotation) hasn't 
corrupted the manifold's integrity before feeding it into the analysis pipeline.
"""