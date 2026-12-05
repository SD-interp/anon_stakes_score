"""Weighted PCA of the training activations."""
import numpy as np
from scipy.linalg import eigh

CHUNK_ROWS = 2048


def fit(X, weights, n_components):
    """(mean, components): the weighted mean and the leading eigenvectors (d x k) of the
    weighted covariance, largest variance first."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    mean = sum(w[i:i + CHUNK_ROWS] @ X[i:i + CHUNK_ROWS] for i in range(0, len(X), CHUNK_ROWS))
    covariance = np.zeros((X.shape[1], X.shape[1]))
    for i in range(0, len(X), CHUNK_ROWS):
        block = (X[i:i + CHUNK_ROWS] - mean) * np.sqrt(w[i:i + CHUNK_ROWS])[:, None]
        covariance += block.T @ block
    d = covariance.shape[0]
    _, components = eigh(covariance, subset_by_index=[d - n_components, d - 1], driver='evr')
    return mean, components[:, ::-1].copy()


def total_variance(X, weights, mean):
    """Weighted total variance sum_i w_i |x_i - mean|^2, the weights normalised."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    return float(sum(w[i:i + CHUNK_ROWS] @ np.sum((X[i:i + CHUNK_ROWS] - mean) ** 2, axis=1)
                     for i in range(0, len(X), CHUNK_ROWS)))


def transform(X, mean, components):
    """Principal coordinates (X - mean) @ components."""
    return np.concatenate([(X[i:i + CHUNK_ROWS] - mean) @ components
                           for i in range(0, len(X), CHUNK_ROWS)])
