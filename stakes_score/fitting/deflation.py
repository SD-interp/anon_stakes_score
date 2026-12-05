"""Template-noise deflation of the principal coordinates.

Solves W v = lambda B_s v, with W the scatter of each (task, template) mean deviation from its
task mean and B_s the between-task scatter B, shrunk. Components are removed largest lambda
first by the oblique map z -> z - (z F) P^T, while the between-task variance kept stays at or
above `min_between_task`.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh


def _group_means(Y, codes, w):
    G = sparse.csr_matrix((w, (np.arange(len(codes)), codes)), shape=(len(codes), codes.max() + 1))
    mass = np.asarray(G.sum(axis=0)).ravel()
    return np.asarray(G.T @ Y) / mass[:, None], mass


def _scatters(Z, w, rows):
    """(W, B): template-noise and between-task scatter of Z under weights w."""
    tasks, _ = pd.factorize(rows['task'])
    groups, _ = pd.factorize(pd.MultiIndex.from_arrays([rows['task'], rows['template']]))
    task_means, task_mass = _group_means(Z, tasks, w)
    noise, noise_mass = _group_means(Z - task_means[tasks], groups, w)
    centred = task_means - w @ Z
    W = (noise * noise_mass[:, None]).T @ noise
    B = (centred * task_mass[:, None]).T @ centred
    return (W + W.T) / 2, (B + B.T) / 2


def fit(Z, weights, rows, min_between_task, shrinkage, n_removed=None):
    """(filters F, patterns P, every lambda in descending order).

    `n_removed`, if given, removes that many components in place of the `min_between_task`
    criterion.
    """
    w = np.asarray(weights, np.float64) / np.sum(weights)
    W, B = _scatters(Z, w, rows)
    k = Z.shape[1]
    signal = B + shrinkage * np.trace(B) / k * np.eye(k)
    ratios, V = eigh(W, signal)
    ratios, V = ratios[::-1], V[:, ::-1]
    A = signal @ V
    if n_removed is not None:
        return V[:, :n_removed].copy(), A[:, :n_removed].copy(), ratios.copy()
    m = 0
    for trial in range(1, k):
        F, P = V[:, :trial], A[:, :trial]
        BF = B @ F
        removed = 2 * np.trace(P.T @ BF) - np.trace((F.T @ BF) @ (P.T @ P))
        if 1 - removed / np.trace(B) < min_between_task:
            break
        m = trial
    return V[:, :m].copy(), A[:, :m].copy(), ratios.copy()


def scatters(Z, weights, rows):
    """(W, B): template-noise and between-task scatter of Z under the normalised weights."""
    return _scatters(Z, np.asarray(weights, np.float64) / np.sum(weights), rows)


def transform(Z, filters, patterns):
    """Deflated coordinates z - (z F) P^T."""
    return Z - (Z @ filters) @ patterns.T
