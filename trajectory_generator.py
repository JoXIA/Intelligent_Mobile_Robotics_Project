"""Piecewise septic trajectories through timed waypoints."""

from math import comb

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import null_space
from scipy.optimize import minimize

from path_planner import _segment_clear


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
    correction = np.linalg.lstsq(weighted_snap @ free,
                                 -weighted_snap @ coefficients, rcond=None)[0]
    return BSpline(knots, coefficients + free @ correction, 7)


# A nonnegative degree-six speed profile with fourfold zeros at both ends.
# Its normalized integral is a piecewise degree-seven progress function.
_SPEED = BSpline([0] * 7 + [.5, .5] + [1] * 7, np.eye(9)[4], 6)
_PROGRESS = _SPEED.antiderivative()
_PROGRESS_SCALE = _PROGRESS(1.0) - _PROGRESS(0.0)


def _stop_at_waypoints(times, points):
    """Traverse each clear edge monotonically, with derivatives 1–4 zero at joins."""
    def evaluate(t, nu=0):
        t = np.asarray(t)
        segment = np.clip(np.searchsorted(times, t, side="right") - 1,
                          0, len(times) - 2)
        duration = times[segment + 1] - times[segment]
        u = np.clip((t - times[segment]) / duration, 0, 1)
        if nu == 0:
            fraction = (_PROGRESS(u) - _PROGRESS(0.0)) / _PROGRESS_SCALE
            return points[segment] + fraction[..., None] * np.diff(points, axis=0)[segment]
        scale = _PROGRESS(u, nu=nu) / (_PROGRESS_SCALE * duration ** nu)
        return scale[..., None] * np.diff(points, axis=0)[segment]

    return evaluate


def _corridor_planes(a, b, bounds, cylinders):
    """Return half spaces containing the edge and separating nearby cylinders."""
    low = np.maximum(np.minimum(a, b) - 0.5, 0)
    high = np.minimum(np.maximum(a, b) + 0.5, bounds)
    normals = [*np.eye(3), *-np.eye(3)]
    limits = [*high, *-low]
    edge = (b - a)[:2]
    squared_length = edge @ edge
    for x, y, height, radius in cylinders:
        center = np.array([x, y])
        radius += 0.2
        gap = np.maximum(np.maximum(low[:2] - center, center - high[:2]), 0)
        if low[2] > height or gap @ gap > radius ** 2:
            continue

        parameter = np.clip((center - a[:2]) @ edge / squared_length, 0, 1) if squared_length else 0
        offset = a[:2] + parameter * edge - center
        distance = np.linalg.norm(offset)
        if distance > radius:
            direction = offset / distance
            normals.append(np.r_[-direction, 0])
            limits.append(-direction @ center - (distance + radius) / 2)
        elif min(a[2], b[2]) > height:
            normals.append(np.array([0, 0, -1]))
            limits.append(-(height + min(a[2], b[2])) / 2)
        else:
            return None
    return np.asarray(normals), np.asarray(limits)


def _bezier_matrix():
    u = np.linspace(0, 1, 8)
    return u, np.column_stack([comb(7, i) * u ** i * (1 - u) ** (7 - i)
                               for i in range(8)])


def _corridor_solution(times, points, bounds, cylinders, spans, basis, free,
                       coefficients, weighted_snap):
    """Reduce integrated snap with feasible conditional-gradient iterations."""
    blocks, limits = [], []
    u, bernstein = _bezier_matrix()
    for index, (a, b) in enumerate(zip(points, points[1:])):
        planes = _corridor_planes(a, b, bounds, cylinders)
        if planes is None:
            return None
        normals, offsets = planes
        for span_index in range(2 * index, 2 * index + 2):
            left, right = spans[span_index:span_index + 2]
            control = np.linalg.solve(bernstein, basis(left + (right - left) * u))
            projected = control @ free
            blocks.append(np.einsum("ij,kd->ikjd", projected, normals).reshape(
                8 * len(normals), -1))
            limits.append((offsets - (control @ coefficients) @ normals.T).ravel())

    constraints = np.vstack(blocks)
    limits = np.concatenate(limits)
    # QR maps the quadratic cost to squared distance from the unconstrained fit.
    operator = weighted_snap @ free
    optimum = np.linalg.lstsq(operator, -weighted_snap @ coefficients, rcond=None)[0]
    inverse = np.linalg.inv(np.linalg.qr(operator, mode="r"))
    center = coefficients + free @ optimum
    margins = limits - constraints @ optimum.ravel()
    transform = free @ inverse
    # At an interior boundary contact the normal velocity must vanish.
    # Eliminate it explicitly to avoid nearly opposite active inequalities.
    maps = []
    for axis in range(3):
        contact = (points[1:-1, axis] == 0) | (points[1:-1, axis] == bounds[axis])
        velocity = basis(times[1:-1][contact], nu=1)
        rows = velocity @ transform
        projector = np.eye(len(optimum))
        if len(rows):
            pinv = np.linalg.pinv(rows)
            shift = -pinv @ (velocity @ center[:, axis])
            center[:, axis] += transform @ shift
            margins -= constraints[:, axis::3] @ (inverse @ shift)
            projector -= pinv @ rows
        maps.append(inverse @ projector)
    selected = np.zeros(len(limits), dtype=bool)
    correction = np.zeros_like(optimum)
    for _ in range(24):
        offsets = np.column_stack([mapping @ correction[:, i] for i, mapping in enumerate(maps)])
        violation = constraints @ offsets.ravel() - margins
        if violation.max() <= 2e-10:
            return BSpline(basis.t, center + free @ offsets, 7)
        # Solve only for planes violated by a candidate, then recheck all planes.
        selected |= violation > 2e-10
        rows = constraints[selected].reshape(-1, len(free.T), 3)
        matrix = np.stack([rows[:, :, i] @ mapping for i, mapping in enumerate(maps)], axis=2).reshape(len(rows), -1)
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms < 1e-13):
            return None
        matrix /= norms[:, None]
        rhs = margins[selected] / norms
        # The minimum-norm displacement lies in the span of the selected normals.
        directions = np.linalg.qr(matrix.T, mode="reduced")[0]
        reduced = matrix @ directions
        scale = max(1.0, np.max(np.abs(rhs)))
        rhs /= scale
        result = minimize(lambda x: 0.5 * (x @ x), np.zeros(reduced.shape[1]),
                          jac=lambda x: x, method="SLSQP",
                          constraints={"type": "ineq", "fun": lambda x: rhs - reduced @ x,
                                       "jac": lambda x: -reduced},
                          options={"ftol": 1e-13, "maxiter": 200})
        if not np.all(np.isfinite(result.x)):
            return None
        correction = (scale * (directions @ result.x)).reshape(optimum.shape)
    return None


def _clear_control_polygon(control, bounds, cylinders, depth=0):
    """Certify an entire Bézier span with convex-hull bounds and subdivision."""
    low, high = control.min(axis=0), control.max(axis=0)
    centers = cylinders[:, :2]
    clearance = np.maximum(np.maximum(low[:2] - centers, centers - high[:2]), 0)
    relevant = (low[2] <= cylinders[:, 2]) & (
        np.sum(clearance ** 2, axis=1) <= (cylinders[:, 3] + 0.2) ** 2
    )
    if not np.any(relevant) and np.all(low >= -1e-9) and np.all(high <= bounds + 1e-9):
        return True
    if depth == 12:
        return False

    left, right = [control[0]], [control[-1]]
    while len(control) > 1:
        control = (control[:-1] + control[1:]) / 2
        left.append(control[0])
        right.append(control[-1])
    return (_clear_control_polygon(np.array(left), bounds, cylinders[relevant], depth + 1)
            and _clear_control_polygon(np.array(right[::-1]), bounds,
                                       cylinders[relevant], depth + 1))


def _certify(spline, times, bounds, cylinders):
    u, bernstein = _bezier_matrix()
    for start, end in zip(times, times[1:]):
        control = np.linalg.solve(bernstein, spline(start + (end - start) * u))
        if not _clear_control_polygon(control, bounds, cylinders):
            return False
    return True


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
    if (np.allclose(spline(times), points, rtol=0, atol=1e-8)
            and _certify(spline, times, np.asarray(env.space_size), cylinders)):
        return times, spline, "C4 spline"
    spline = _minimum_snap(times, points, np.asarray(env.space_size), cylinders)
    if spline is not None and np.allclose(spline(times), points, rtol=0, atol=1e-8):
        if _certify(spline, np.unique(spline.t), np.asarray(env.space_size), cylinders):
            return times, spline, "Constraint generation (CG)"
    return times, _stop_at_waypoints(times, points), "C4 waypoint stops"


def plot_trajectory(times, trajectory, path, method, env):
    samples = np.unique(np.r_[np.linspace(0, times[-1], 2000), times])
    positions, snap = trajectory(samples), trajectory(samples, nu=4)
    path = np.asarray(path)
    waypoints = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
    cubic_positions = None
    speed = np.linalg.norm(trajectory(samples, nu=1), axis=1)
    if len(times) > 1:
        cubic = CubicSpline(times, waypoints, bc_type="clamped")
        cubic_positions = cubic(samples)
        cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)
        cubic_clear = _certify(cubic, times, np.asarray(env.space_size), cylinders)

        joins = times[1:-1]
        planned_stops = np.count_nonzero(np.linalg.norm(trajectory(joins, nu=1), axis=1) < 1e-8)
        cubic_stops = np.count_nonzero(np.linalg.norm(cubic(joins, nu=1), axis=1) < 1e-8)
        jerk_jumps = cubic(joins, nu=3) - cubic(np.nextafter(joins, -np.inf), nu=3)
        max_jerk_jump = np.max(np.linalg.norm(jerk_jumps, axis=1), initial=0.0)
        print(f"{method}: {planned_stops}/{len(joins)} interior waypoint stops")
        print(f"Cubic spline: {cubic_stops}/{len(joins)} interior waypoint stops, "
              f"max third-derivative jump {max_jerk_jump:.3g} m/s^3, "
              f"safety {'certified' if cubic_clear else 'not certified'}")

    fig = plt.figure(figsize=(10, 9), layout="constrained")
    grid = fig.add_gridspec(4, 2)
    speed_ax = fig.add_subplot(grid[3, :])
    axes = [(fig.add_subplot(grid[row, 0], sharex=speed_ax),
             fig.add_subplot(grid[row, 1], sharex=speed_ax)) for row in range(3)]
    speed_ax.plot(samples, speed, label=method)
    if cubic_positions is not None:
        speed_ax.plot(samples, np.linalg.norm(cubic(samples, nu=1), axis=1),
                      "--", color="tab:purple", label="Cubic spline")
        if method != "C4 waypoint stops":
            prior = _stop_at_waypoints(times, waypoints)
            speed_ax.plot(samples, np.linalg.norm(prior(samples, nu=1), axis=1),
                          ":", color="0.45", label="C4 waypoint stops")
    speed_ax.set(xlabel="Time (s)", ylabel="Speed (m/s)")
    speed_ax.legend()
    fig.suptitle(f"Trajectory | {method}")
    for index, coordinate in enumerate("xyz"):
        position_ax, snap_ax = axes[index]
        position_ax.plot(samples, positions[:, index], label=method)
        if cubic_positions is not None:
            position_ax.plot(samples, cubic_positions[:, index], "--",
                             color="tab:purple", label="Cubic spline")
        position_ax.scatter(times, waypoints[:, index], s=14, color="tab:orange",
                            label="Waypoints")
        position_ax.set_ylabel(f"{coordinate} (m)")
        snap_ax.plot(samples, snap[:, index], color="tab:green")
        snap_ax.set_ylabel(f"{coordinate} (4th derivative, m/s^4)")
    axes[0][0].legend()
    for row in axes:
        for axis in row:
            axis.tick_params(labelbottom=False)
    return fig
