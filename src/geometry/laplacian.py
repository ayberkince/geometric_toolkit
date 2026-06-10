"""Build k‑NN graph and compute Laplacian eigenvalues."""

import numpy as np
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh, eigs

def compute_laplacian_spectrum(points: np.ndarray, k: int = 10, 
                               n_eigenvalues: int = 5) -> np.ndarray:
    """
    Compute smallest non‑zero eigenvalues of the graph Laplacian.
    
    Args:
        points: (N, 3) point cloud
        k: number of nearest neighbors for graph construction
        n_eigenvalues: number of eigenvalues to return (starting from smallest positive)
    
    Returns:
        array of eigenvalues (length n_eigenvalues), sorted ascending.
    """
    N = points.shape[0]
    # Build k‑NN graph (symmetric, unweighted)
    adjacency = kneighbors_graph(points, k, mode='connectivity', include_self=False)
    adjacency = adjacency.maximum(adjacency.T)  # ensure symmetry
    lap = laplacian(adjacency, normed=False)
    
    # We need the smallest n_eigenvalues+1 because the smallest is 0 (for a connected graph)
    # But if graph is disconnected, we get multiple zeros. So request extra.
    n_to_compute = min(n_eigenvalues + 5, N-1)  # cannot request more than N-1 non-zero eigenvalues
    
    try:
        # For symmetric matrices, use eigsh (faster, more stable)
        eigenvalues = eigsh(lap, k=n_to_compute, which='SM', return_eigenvectors=False)
    except Exception as e:
        print(f"Warning: eigsh failed ({e}), falling back to eigs.")
        eigenvalues = eigs(lap, k=n_to_compute, which='SM', return_eigenvectors=False)
        eigenvalues = np.real(eigenvalues)
    
    # Sort and filter out eigenvalues that are effectively zero (numerical tolerance)
    eigenvalues = np.sort(eigenvalues)
    eigenvalues = eigenvalues[eigenvalues > 1e-8]
    
    # Take the first n_eigenvalues
    if len(eigenvalues) < n_eigenvalues:
        # Should not happen for a well‑connected graph; pad with zeros as fallback
        eigenvalues = np.pad(eigenvalues, (0, n_eigenvalues - len(eigenvalues)), constant_values=0.0)
    return eigenvalues[:n_eigenvalues]