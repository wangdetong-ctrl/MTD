"""Use ADMM to decompose the superpixel feature difference matrix into low-rank and row-sparse components."""
import numpy as np


def group_shrink(matrix, threshold):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Perform division only for rows exceeding the threshold; zero vectors remain unchanged.
    scale = np.zeros_like(norms)
    keep = norms > threshold
    scale[keep] = 1.0 - threshold / norms[keep]
    return matrix * scale


def rpca_admm(matrix, lam=0.5, tol=1e-5, max_iter=50, rho=1.5):
    d = np.asarray(matrix, dtype=np.float64)
    if d.ndim != 2 or min(d.shape) == 0 or not np.isfinite(d).all():
        raise ValueError("RPCA input must be a nonempty finite matrix.")
    if lam <= 0 or tol <= 0 or max_iter < 1 or rho < 1:
        raise ValueError("Invalid RPCA settings.")
    norm_d = np.linalg.norm(d, "fro")
    sparse, dual = np.zeros_like(d), np.zeros_like(d)
    if norm_d == 0:
        return sparse
    mu = 1.25 / np.linalg.norm(d, 2)
    mu_max = mu * 1e7
    for _ in range(max_iter):
        u, values, vh = np.linalg.svd(d - sparse + dual / mu, full_matrices=False)
        low = (u * np.maximum(values - 1.0 / mu, 0.0)) @ vh
        sparse = group_shrink(d - low + dual / mu, lam / mu)
        error = d - low - sparse
        dual += mu * error
        if np.linalg.norm(error, "fro") / norm_d < tol:
            break
        mu = min(mu * rho, mu_max)
    return sparse
