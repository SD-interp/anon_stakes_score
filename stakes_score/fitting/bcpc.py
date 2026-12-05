"""Between-class PCA (BCPC) of the stakes classes, the curve through the class centroids, and
each row's arc length along it under a whitened closest-point readout.

The BCPC keeps its leading `n_components` directions. The curve is a vector polynomial with one
degree and one bending penalty per BCPC (or one shared). Past the very_low and catastrophic
centroids it continues either as the same polynomial, until it reaches the furthest row or turns
back, and then a straight ray (`extension='polynomial'`), or as a straight ray along the end
tangent from the end centroid itself (`extension='ray'`), so it cannot bend beyond them.
"""
from dataclasses import dataclass

import numpy as np

from ..corpora.training.task_set import STAKES_LEVELS
from . import curve as curves

N_CLASSES = len(STAKES_LEVELS)
LOW, HIGH = STAKES_LEVELS.index('very_low'), STAKES_LEVELS.index('catastrophic')


@dataclass
class Bcpc:
    mean: np.ndarray            # (d,) equally weighted mean of the class means
    components: np.ndarray      # (d, n_components), each signed so catastrophic scores positive
    centroids: np.ndarray       # (N_CLASSES, n_components) class centroids in BCPC scores
    curve: curves.Curve
    transform: np.ndarray       # readout whitening A: closest points are found after x -> x @ A.T
    reach: tuple                # parameter range of the readout's end rays

    def scores(self, X):
        return (X - self.mean) @ self.components

    def arc_length(self, scores):
        return self.curve.arc_length(self.curve.parameters(scores, self.transform, self.reach))

    @classmethod
    def from_arrays(cls, arrays):
        """The model saved by `arrays`."""
        polynomial = curves.Polynomial(arrays['curve_coefficients'], tuple(arrays['curve_domain']))
        curve = curves.Curve(polynomial, arrays['centroids'][LOW])
        return cls(arrays['mean'], arrays['components'], arrays['centroids'], curve,
                   arrays['readout_transform'], tuple(float(u) for u in arrays['readout_reach']))

    def arrays(self):
        return dict(mean=self.mean, components=self.components, centroids=self.centroids,
                    curve_coefficients=self.curve.polynomial.coefficients,   # power basis
                    curve_domain=np.asarray(self.curve.polynomial.domain),
                    readout_transform=self.transform, readout_reach=np.asarray(self.reach))


def _whitening(curve, scores, w, shrinkage, iterations):
    """(A, reach): A = W^(-1/2), W the shrunk weighted second moment of the rows' residuals from
    their closest points, each round taking the closest points in the previous round's metric."""
    transform, reach = None, curve.reach(scores)
    m = scores.shape[1]
    for _ in range(iterations):
        residual = scores - curve.points_at(curve.parameters(scores, transform, reach))
        covariance = (w[:, None] * residual).T @ residual
        covariance = (1 - shrinkage) * covariance + shrinkage * np.trace(covariance) / m * np.eye(m)
        values, vectors = np.linalg.eigh(covariance)
        transform = (vectors / np.sqrt(values)) @ vectors.T
        reach = curve.reach(scores, transform)
    return transform, reach


def fit(X, classes, weights, n_components, curve_degree, smoothing, readout_shrinkage,
        readout_iterations, extension='polynomial'):
    """Fit on rows X with class indices `classes` (0 = very_low) and row weights. `curve_degree`
    and `smoothing` are one value, or one per BCPC; `extension` is 'polynomial' or 'ray'."""
    if extension not in ('polynomial', 'ray'):
        raise ValueError(f'Unknown extension {extension!r}.')
    if not 1 <= n_components <= N_CLASSES - 1:
        raise ValueError(f'n_components must be between 1 and {N_CLASSES - 1}.')
    w = np.asarray(weights, np.float64) / np.sum(weights)
    onehot = np.zeros((len(X), N_CLASSES))
    onehot[np.arange(len(X)), classes] = w
    means = (onehot.T @ X) / onehot.sum(axis=0)[:, None]
    class_weights = np.full(N_CLASSES, 1.0 / N_CLASSES)
    mean = class_weights @ means
    centred = means - mean
    _, _, vt = np.linalg.svd(np.sqrt(class_weights)[:, None] * centred, full_matrices=False)
    components = vt[:n_components].T
    signs = np.sign(centred[HIGH] @ components)
    components = components * np.where(signs == 0, 1.0, signs)

    scores = (X - mean) @ components
    centroids = np.stack([np.average(scores[classes == c], axis=0, weights=w[classes == c])
                          for c in range(N_CLASSES)])
    coefficients = curves.fit_polynomial(centroids, class_weights, curve_degree, smoothing)
    low, high = (curves.end_extensions(coefficients, scores) if extension == 'polynomial'
                 else (0.0, 0.0))
    curve = curves.Curve(curves.Polynomial(coefficients, (-low, 1.0 + high)), centroids[LOW])
    transform, reach = _whitening(curve, scores, w, readout_shrinkage, readout_iterations)

    model = Bcpc(mean, components, centroids, curve, transform, reach)
    class_arc = model.arc_length(centroids)
    if class_arc[HIGH] <= class_arc[LOW]:
        raise ValueError('The catastrophic centroid does not lie beyond very_low on the curve.')
    return model
