"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""

from heapq import heappop, heappush
from itertools import product
from math import dist

import numpy as np


NEIGHBORS = tuple(delta for delta in product((-1, 0, 1), repeat=3)
                  if delta != (0, 0, 0))


def _segment_clear(start, end, cylinders):
    """Check the complete segment against the safety-expanded cylinders."""
    centers = cylinders[:, :2]
    heights = cylinders[:, 2]
    radii = cylinders[:, 3] + 0.2  # FlightEnvironment.is_collide default
    start = np.asarray(start)
    direction = np.asarray(end) - start

    # Restrict each segment to the portion within the cylinder's height.
    if direction[2] == 0:
        active = heights >= start[2]
        centers, radii = centers[active], radii[active]
        lower, upper = 0.0, 1.0
    else:
        at_ground = -start[2] / direction[2]
        at_top = (heights - start[2]) / direction[2]
        lower = np.maximum(0.0, np.minimum(at_ground, at_top))
        upper = np.minimum(1.0, np.maximum(at_ground, at_top))

    offset = start[:2] - centers
    horizontal = direction[:2]
    speed_squared = horizontal @ horizontal
    closest = -(offset @ horizontal) / speed_squared if speed_squared else 0.0
    parameter = np.clip(closest, lower, upper)
    separation = offset + np.asarray(parameter)[..., None] * horizontal
    squared_distance = np.sum(separation ** 2, axis=1)
    return not np.any((lower <= upper) & (squared_distance <= radii ** 2))


def plan_path(env, start, goal, resolution=0.5):
    """Return the shortest path on a 26-neighbor grid as an N-by-3 array."""
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Grid resolution must be positive and finite.")

    start, goal = tuple(start), tuple(goal)
    for label, point in (("Start", start), ("Goal", goal)):
        if len(point) != 3 or not np.all(np.isfinite(point)):
            raise ValueError(f"{label} must contain three finite coordinates.")
        if env.is_outside(point) or env.is_collide(point):
            raise ValueError(f"{label} is outside the map or inside an obstacle.")
    if start == goal:
        return np.asarray([start], dtype=float)

    # Include endpoint coordinates exactly, even when they fall between grid lines.
    axes = [
        sorted(set(np.arange(0, bound, resolution)) | {bound, origin, target})
        for bound, origin, target in zip(env.space_size, start, goal)
    ]
    start_node = tuple(axis.index(value) for axis, value in zip(axes, start))
    goal_node = tuple(axis.index(value) for axis, value in zip(axes, goal))
    shape = tuple(map(len, axes))
    cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)

    frontier = [(dist(start, goal), 0.0, start_node)]
    best_cost = {start_node: 0.0}
    parent = {}
    checked_edges = {}
    while frontier:
        _, cost, node = heappop(frontier)
        if cost > best_cost[node]:
            continue
        point = tuple(axis[index] for axis, index in zip(axes, node))
        if node == goal_node:
            path = [point]
            while node != start_node:
                node = parent[node]
                path.append(tuple(axis[index] for axis, index in zip(axes, node)))
            return np.asarray(path[::-1], dtype=float)

        for dx, dy, dz in NEIGHBORS:
            neighbor = (node[0] + dx, node[1] + dy, node[2] + dz)
            if not all(0 <= index < size for index, size in zip(neighbor, shape)):
                continue
            candidate = tuple(axis[index] for axis, index in zip(axes, neighbor))
            new_cost = cost + dist(point, candidate)
            if new_cost >= best_cost.get(neighbor, float("inf")):
                continue
            edge = (node, neighbor) if node < neighbor else (neighbor, node)
            if edge not in checked_edges:
                checked_edges[edge] = _segment_clear(point, candidate, cylinders)
            if checked_edges[edge]:
                best_cost[neighbor] = new_cost
                parent[neighbor] = node
                heappush(frontier, (new_cost + dist(candidate, goal), new_cost, neighbor))

    raise RuntimeError("No collision-free path exists on the current grid.")
