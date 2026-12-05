"""Polynomial curve through the class centroids, continued past each end by a straight ray along
its end tangent, with closest-point arc length along it."""
import numpy as np
from scipy.integrate import quad

GRID_POINTS = 4097              # closest-point search grid on the curve's domain
NEWTON_STEPS = 8
CHUNK_ROWS = 2048
POLY_GRID = np.linspace(-0.25, 1.25, 4001)   # closest-position search grid of the polynomial fit
POLY_MAX_ITERATIONS = 200
POLY_TOLERANCE = 1e-8
EXTENSION_SEARCH_POINTS = 257
EXTENSION_MAX_DOUBLINGS = 30


class Polynomial:
    """The vector polynomial f(u) = sum_j coefficients[j] u^j on `domain` (low, high).

    Called with a scalar it gives one point, with an array one point per row; it evaluates the
    same polynomial outside its domain. `derivative(order)` is the derivative polynomial.
    """

    def __init__(self, coefficients, domain):
        self.coefficients = np.atleast_2d(np.asarray(coefficients, np.float64))
        low, high = (float(u) for u in domain)
        if not low < high:
            raise ValueError(f'The domain {domain} is empty.')
        self.domain = (low, high)

    @property
    def degree(self):
        return len(self.coefficients) - 1

    def __call__(self, u):
        u = np.asarray(u, np.float64)
        points = np.vander(np.atleast_1d(u).ravel(), self.degree + 1, increasing=True) @ self.coefficients
        return points[0] if u.ndim == 0 else points

    def derivative(self, order=1):
        coefficients = self.coefficients
        for _ in range(order):
            coefficients = (coefficients[1:] * np.arange(1, len(coefficients))[:, None]
                            if len(coefficients) > 1 else np.zeros_like(coefficients[:1]))
        return Polynomial(coefficients, self.domain)

    def mapped(self, transform):
        """The polynomial mapped by the linear map x -> x @ transform.T, on the same domain."""
        return Polynomial(self.coefficients @ np.asarray(transform, np.float64).T, self.domain)

    def on(self, domain):
        """The same polynomial on another domain."""
        return Polynomial(self.coefficients, domain)


def _powers(s, degree, order=0):
    """Rows d^order/ds^order of (1, s, ..., s^degree)."""
    s = np.atleast_1d(np.asarray(s, float))[:, None]
    powers = np.arange(degree + 1)
    factor = np.ones(degree + 1)
    for step in range(order):
        factor = factor * np.clip(powers - step, 0, None)
    return s ** np.clip(powers - order, 0, None) * factor


def _closest_positions(coefficients, Z):
    """Each row's closest position on the polynomial: grid search, then Newton steps."""
    degree = len(coefficients) - 1
    distance = ((Z[:, None, :] - (_powers(POLY_GRID, degree) @ coefficients)[None]) ** 2).sum(-1)
    s = POLY_GRID[distance.argmin(1)]
    for _ in range(NEWTON_STEPS):
        offset = _powers(s, degree) @ coefficients - Z
        first = _powers(s, degree, 1) @ coefficients
        second = _powers(s, degree, 2) @ coefficients
        slope = (first ** 2).sum(1) + (offset * second).sum(1)
        step = np.where(slope > 0, (offset * first).sum(1) / np.where(slope > 0, slope, 1), 0.0)
        s = np.clip(s - step, POLY_GRID[0], POLY_GRID[-1])
    return s


def _bending_rows(degree):
    """R with |R c|^2 = integral over [0, 1] of |f''(s)|^2 for f(s) = sum_j c_j s^j."""
    j = np.arange(degree + 1)
    factor = j * (j - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        gram = np.where((j[:, None] >= 2) & (j[None, :] >= 2),
                        np.outer(factor, factor) / (j[:, None] + j[None, :] - 3), 0.0)
    values, vectors = np.linalg.eigh(gram)
    return np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T


def per_coordinate(value, dimensions):
    """`value` as one entry per coordinate: a scalar is used for all `dimensions`."""
    values = np.atleast_1d(np.asarray(value))
    if values.size == 1:
        values = np.repeat(values, dimensions)
    if values.shape != (dimensions,):
        raise ValueError(f'Need one value or {dimensions}, one per coordinate; got {value!r}.')
    return values


def fit_polynomial(Z, mass, degree, smoothing):
    """Coefficients (max degree + 1, k) of the principal polynomial curve through the rows of Z.

    `degree` and `smoothing` are one value for every coordinate or one per column of Z:
    coordinate k is a polynomial of degree at most degree_k in s, and its squared second
    derivative over [0, 1] is penalised by smoothing_k * sum(mass). Coefficients above a
    coordinate's degree are zero. Alternates a weighted least-squares fit at fixed positions
    with moving every point to its closest position, rescaled to [0, 1]; the affine rescaling
    keeps every coordinate's degree. Positions start at the weighted first principal component.
    """
    Z, mass = np.asarray(Z, float), np.asarray(mass, float)
    degrees = per_coordinate(degree, Z.shape[1]).astype(int)
    smoothing = per_coordinate(smoothing, Z.shape[1]).astype(float)
    top = int(degrees.max())
    if degrees.min() < 1 or top > len(Z) - 2:
        raise ValueError(f'Degrees must be between 1 and {len(Z) - 2} for {len(Z)} points.')
    if not np.all(np.isfinite(smoothing)) or np.any(smoothing < 0):
        raise ValueError('smoothing must be finite and nonnegative.')
    smoothed = bool(smoothing.any())
    root = np.sqrt(mass)[:, None]
    bending = _bending_rows(top)        # zero-padded coefficients make this exact per coordinate
    normalized = mass / mass.sum()
    _, _, vt = np.linalg.svd(root * (Z - normalized @ Z), full_matrices=False)
    t = Z @ vt[0]
    s = (t - t.min()) / (t.max() - t.min())
    previous = np.inf
    for _ in range(POLY_MAX_ITERATIONS):
        design = root * _powers(s, top)
        coefficients = np.zeros((top + 1, Z.shape[1]))
        # Coordinates sharing a degree and a factor share one penalised solve.
        for q, factor in sorted(set(zip(degrees.tolist(), smoothing.tolist()))):
            columns = (degrees == q) & (smoothing == factor)
            if factor > 0:
                rows = np.sqrt(factor * mass.sum()) * _bending_rows(q)
                coefficients[:q + 1, columns] = np.linalg.lstsq(
                    np.vstack([design[:, :q + 1], rows]),
                    np.vstack([root * Z[:, columns], np.zeros((len(rows), columns.sum()))]),
                    rcond=None)[0]
            else:
                coefficients[:q + 1, columns] = np.linalg.lstsq(design[:, :q + 1], root * Z[:, columns],
                                                                rcond=None)[0]
        objective = float(mass @ ((Z - _powers(s, top) @ coefficients) ** 2).sum(1)
                          + mass.sum() * smoothing @ np.sum((bending @ coefficients) ** 2, axis=0))
        change = abs(previous - objective) if smoothed else previous - objective
        if change <= POLY_TOLERANCE * objective:
            break
        previous = objective
        s = _closest_positions(coefficients, Z)
        if np.ptp(s) <= 0:
            raise ValueError('Every point moved to the same point of the curve.')
        s = (s - s.min()) / np.ptp(s)
    return coefficients


def closest_on_curve(curve, points):
    """Parameter of each point's closest point on a `Polynomial` within its domain: nearest grid
    node, then Newton steps kept within one grid spacing of it; the node is kept if they do not
    improve on it."""
    first, second = curve.derivative(), curve.derivative(2)
    grid = np.linspace(*curve.domain, GRID_POINTS)
    nodes = curve(grid)
    norms = np.sum(nodes ** 2, axis=1)
    parameters = np.empty(len(points))
    for start in range(0, len(points), CHUNK_ROWS):
        x = points[start:start + CHUNK_ROWS]
        nearest = np.argmin(norms[None, :] - 2 * x @ nodes.T, axis=1)
        lower = grid[np.maximum(nearest - 1, 0)]
        upper = grid[np.minimum(nearest + 1, len(grid) - 1)]
        u = grid[nearest]
        for _ in range(NEWTON_STEPS):
            residual = curve(u) - x
            d1, d2 = first(u), second(u)
            gradient = np.sum(residual * d1, axis=1)
            curvature = np.sum(d1 * d1, axis=1) + np.sum(residual * d2, axis=1)
            step = np.where(curvature > 0, gradient / np.where(curvature > 0, curvature, 1.0), 0.0)
            u = np.clip(u - step, lower, upper)
        refined = np.sum((curve(u) - x) ** 2, axis=1)
        node = np.sum((nodes[nearest] - x) ** 2, axis=1)
        parameters[start:start + len(x)] = np.where(refined <= node, u, grid[nearest])
    return parameters


def end_extensions(coefficients, scores):
    """How far past each end of [0, 1] the polynomial must run to reach the furthest row.

    Each end is followed outward until it advances along the end tangent as far as the furthest
    row, or until it turns back. Rows are then placed at their closest point on the curve so
    continued, and each extension is how far past its end the furthest one falls.
    """
    curve = Polynomial(coefficients, (0.0, 1.0))
    first = curve.derivative()
    bounds = []
    for end, sign in ((0.0, -1.0), (1.0, 1.0)):
        point, velocity = curve(end), first(end)
        direction = sign * velocity / np.linalg.norm(velocity)
        furthest = float(np.max((scores - point) @ direction))
        reach = 0.0
        if furthest > 0:
            reach = 0.5
            for _ in range(EXTENSION_MAX_DOUBLINGS):
                offset = np.linspace(0.0, reach, EXTENSION_SEARCH_POINTS)
                u = end + sign * offset
                turned = np.flatnonzero(first(u[1:]) @ velocity <= 0)
                if len(turned):
                    reach = float(offset[1 + turned[0]])
                    break
                if (curve(u[-1]) - point) @ direction >= furthest:
                    break
                reach *= 2
            else:
                raise ValueError('The curve does not reach the furthest row.')
        bounds.append(reach)
    if not any(bounds):
        return 0.0, 0.0
    u = closest_on_curve(curve.on((-bounds[0], 1.0 + bounds[1])), scores)
    return float(max(-u.min(), 0.0)), float(max(u.max() - 1.0, 0.0))


class Curve:
    """A `Polynomial` on its domain, continued past each end by a ray along its end tangent.
    Arc length starts at the end nearest `zero_point`."""

    def __init__(self, polynomial, zero_point):
        self.polynomial = polynomial
        self.derivative = polynomial.derivative()
        self.edges = np.array(polynomial.domain)
        self.end_points = polynomial(self.edges)
        self.end_velocities = self.derivative(self.edges)
        self.end_speeds = np.linalg.norm(self.end_velocities, axis=1)
        if np.any(self.end_speeds == 0):
            raise ValueError('The curve has zero speed at an end; its tangent ray is undefined.')
        self.total_length = quad(self._speed, *self.edges, epsabs=1e-8, epsrel=1e-8)[0]
        distances = np.linalg.norm(self.end_points - zero_point, axis=1)
        self.reverse = bool(distances[1] < distances[0])

    def _speed(self, u):
        return float(np.linalg.norm(self.derivative(u)))

    def parameters(self, points, transform=None, reach=(-np.inf, np.inf)):
        """Each point's closest parameter on the extended curve, in the metric of `transform` (A,
        mapping x to x @ A.T), with the rays no longer than `reach` (low, high)."""
        polynomial, ends, velocities = self.polynomial, self.end_points, self.end_velocities
        points = np.asarray(points, np.float64)
        if transform is not None:
            polynomial = polynomial.mapped(transform)
            points, ends, velocities = (a @ transform.T for a in (points, ends, velocities))
        u = closest_on_curve(polynomial, points)
        best = np.sum((polynomial(u) - points) ** 2, axis=1)
        limits = np.asarray(reach) - self.edges
        for end, outward in ((0, np.minimum), (1, np.maximum)):
            v = velocities[end]
            offset = outward((points - ends[end]) @ v / (v @ v), 0.0)
            offset = np.clip(offset, *((limits[0], 0.0) if end == 0 else (0.0, limits[1])))
            distance = np.sum((ends[end] + offset[:, None] * v - points) ** 2, axis=1)
            closer = (offset != 0) & (distance < best)
            u[closer] = self.edges[end] + offset[closer]
            best[closer] = distance[closer]
        return u

    def reach(self, points, transform=None):
        """(low, high): the parameter range the points' closest points span, edges included."""
        u = self.parameters(points, transform)
        return float(min(u.min(), self.edges[0])), float(max(u.max(), self.edges[1]))

    def points_at(self, parameters):
        """Points of the extended curve."""
        u = np.atleast_1d(np.asarray(parameters, np.float64))
        points = self.polynomial(np.clip(u, *self.edges))
        for end, beyond in ((0, u < self.edges[0]), (1, u > self.edges[1])):
            points[beyond] += (u[beyond] - self.edges[end])[:, None] * self.end_velocities[end]
        return points

    def arc_length(self, parameters):
        """Oriented arc length at parameters of the extended curve (8-point Gauss-Legendre)."""
        grid = np.linspace(*self.edges, GRID_POINTS)
        nodes, gauss_weights = np.polynomial.legendre.leggauss(8)

        def length(start, stop):
            half = (stop - start) / 2
            u = (start + stop)[:, None] / 2 + half[:, None] * nodes[None, :]
            speed = np.linalg.norm(self.derivative(u.ravel()), axis=1).reshape(u.shape)
            return half * (speed @ gauss_weights)

        cumulative = np.r_[0.0, np.cumsum(length(grid[:-1], grid[1:]))]
        parameters = np.atleast_1d(np.asarray(parameters, np.float64))
        u = np.clip(parameters, grid[0], grid[-1])
        interval = np.clip(np.searchsorted(grid, u, side='right') - 1, 0, len(grid) - 2)
        rays = (np.minimum(parameters - self.edges[0], 0.0) * self.end_speeds[0]
                + np.maximum(parameters - self.edges[1], 0.0) * self.end_speeds[1])
        lengths = cumulative[interval] + length(grid[interval], u) + rays
        return self.total_length - lengths if self.reverse else lengths
