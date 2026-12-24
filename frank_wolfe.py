"""Piecewise septic trajectories through timed waypoints."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from scipy.optimize import linprog

from path_planner import _segment_clear
from trajectory_generator import _bezier_matrix, _certify, _corridor_planes, _stop_at_waypoints


def _minimum_snap(times, points, bounds=None, cylinders=None):
    # Three copies of each interior knot give degree-seven splines C4 continuity.
    knots = np.r_[[times[0]] * 8, np.repeat(times[1:-1], 3), [times[-1]] * 8]
    spans = times
    if bounds is not None:
        # Extra knots let the corridor problem represent the safe stop profile.
        middle = (times[:-1] + times[1:]) / 2
        knots = np.sort(np.r_[knots, np.repeat(middle, 2)])
        spans = np.sort(np.r_[times, middle])
    basis = BSpline(knots, np.eye(len(knots) - 8), 7)
    constraints = np.vstack([basis(times), basis.derivative()(times[[0, -1]])])
    values = np.vstack([points, np.zeros((2, 3))])
    coefficients = np.linalg.lstsq(constraints, values, rcond=None)[0]

    # Snap is cubic on each span. Four-point Gauss quadrature integrates its
    # squared norm (degree six) exactly, up to floating-point precision.
    nodes, weights = leggauss(4)
    half_widths = np.diff(spans) / 2
    midpoints = (spans[1:] + spans[:-1]) / 2
    sample_times = midpoints[:, None] + half_widths[:, None] * nodes
    weighted_snap = basis.derivative(4)(sample_times.ravel())
    weighted_snap *= np.sqrt(half_widths[:, None] * weights).reshape(-1, 1)

    free = null_space(constraints)
    if bounds is not None:
        return _corridor_solution(
            times, points, bounds, cylinders, spans, basis, free, coefficients, weighted_snap
        )
    correction = np.linalg.lstsq(
        weighted_snap @ free, -weighted_snap @ coefficients, rcond=None
    )[0]
    return BSpline(knots, coefficients + free @ correction, 7)


def _corridor_solution(
    times, points, bounds, cylinders, spans, basis, free, coefficients, weighted_snap
):
    """Reduce integrated snap with feasible conditional-gradient iterations."""
    blocks, limits = [], []
    u, bernstein = _bezier_matrix()
    for index, (a, b) in enumerate(zip(points, points[1:])):
        planes = _corridor_planes(a, b, bounds, cylinders)
        if planes is None:
            return None
        normals, offsets = planes
        for span_index in range(2 * index, 2 * index + 2):
            left, right = spans[span_index : span_index + 2]
            control = np.linalg.solve(bernstein, basis(left + (right - left) * u))
            projected = control @ free
            blocks.append(
                np.einsum("ij,kd->ikjd", projected, normals).reshape(8 * len(normals), -1)
            )
            limits.append((offsets - (control @ coefficients) @ normals.T).ravel())

    constraints = np.vstack(blocks)
    limits = np.concatenate(limits)
    # The stop profile is a feasible initial iterate and preserves all equalities.
    initial_times = np.unique(
        np.concatenate([left + (right - left) * u for left, right in zip(spans, spans[1:])])
    )
    stopped = _stop_at_waypoints(times, points)(initial_times)
    initial = np.linalg.lstsq(
        basis(initial_times) @ free, stopped - basis(initial_times) @ coefficients, rcond=None
    )[0]
    variables = initial.ravel()
    if np.max(constraints @ variables - limits) > 1e-8:
        return None

    operator = weighted_snap @ free
    constant = weighted_snap @ coefficients
    for _ in range(16):
        residual = operator @ variables.reshape(-1, 3) + constant
        gradient = (operator.T @ residual).ravel()
        scale = np.max(np.abs(gradient))
        if scale < 1e-12:
            break
        result = linprog(
            gradient / scale, A_ub=constraints, b_ub=limits, bounds=(None, None), method="highs"
        )
        if not result.success:
            break
        delta = result.x - variables
        change = operator @ delta.reshape(-1, 3)
        slope = np.sum(residual * change)
        if slope >= -1e-10:
            break
        variables += min(1.0, -slope / np.sum(change**2)) * delta

    if np.max(constraints @ variables - limits) > 1e-8:
        return None
    return BSpline(basis.t, coefficients + free @ variables.reshape(-1, 3), 7)


def plan_trajectory(env, path, nominal_speed=1.0):
    """Return waypoint times, a callable (t, nu=0), and the selected method."""
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Path must be a nonempty N-by-3 array.")
    if not np.isfinite(nominal_speed) or nominal_speed <= 0:
        raise ValueError("Nominal speed must be positive and finite.")
    if any(env.is_outside(point) or env.is_collide(point) for point in points):
        raise ValueError("Path contains an invalid waypoint.")

    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, lengths > 0]]
    if len(points) == 1:

        def stationary(t, nu=0):
            value = points[0] if nu == 0 else np.zeros(3)
            return np.broadcast_to(value, np.shape(t) + (3,))

        return np.array([0.0]), stationary, "stationary"

    cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)
    if any(not _segment_clear(a, b, cylinders) for a, b in zip(points, points[1:])):
        raise ValueError("Path contains a segment that intersects an obstacle.")
    times = np.r_[0.0, np.cumsum(lengths[lengths > 0] / nominal_speed)]
    spline = _minimum_snap(times, points)
    if np.allclose(spline(times), points, rtol=0, atol=1e-8) and _certify(
        spline, times, np.asarray(env.space_size), cylinders
    ):
        return times, spline, "C4 spline"
    spline = _minimum_snap(times, points, np.asarray(env.space_size), cylinders)
    if spline is not None and np.allclose(spline(times), points, rtol=0, atol=1e-8):
        if _certify(spline, np.unique(spline.t), np.asarray(env.space_size), cylinders):
            return times, spline, "Frank-Wolfe (FW)"
    return times, _stop_at_waypoints(times, points), "C4 waypoint stops"
