from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

import frank_wolfe
from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_generator import plan_trajectory


def metrics(curve, times, samples, orders=4):
    minimum = np.linalg.norm(curve(times[1:-1], nu=1), axis=1).min()
    peaks = [np.linalg.norm(curve(samples, nu=k), axis=1).max() for k in range(1, orders + 1)]
    return np.round([minimum, *peaks], 4)


def run(seed, output):
    np.random.seed(seed)
    start, goal = (1, 2, 0), (18, 18, 3)
    for _ in range(20):
        env = FlightEnvironment(50)
        if not env.is_collide(start) and not env.is_collide(goal):
            break
    else:
        raise RuntimeError(f"No valid map for seed {seed}")
    begin = perf_counter()
    path = plan_path(env, start, goal)
    search_ms = 1000 * (perf_counter() - begin)
    begin = perf_counter()
    times, curve, method = plan_trajectory(env, path)
    planning_ms = 1000 * (perf_counter() - begin)
    samples = np.linspace(0, times[-1], 4000)
    cubic = CubicSpline(times, path, bc_type="clamped")
    height = cubic(samples)[:, 2]
    error = np.linalg.norm(curve(times) - path, axis=1).max()
    print(
        f"seed={seed} {method} A*={search_ms:.2f} ms trajectory={planning_ms:.2f} ms "
        f"length={times[-1]:.3f} m error={error:.3g} m",
        metrics(curve, times, samples),
    )
    print(
        f"Cubic min z={height.min():.6f} m at {samples[height.argmin()]:.4f} s, "
        f"below ground={np.count_nonzero(height < -1e-9)}/4000",
        metrics(cubic, times, samples, 3),
    )
    joins = times[1:-1]
    for order in range(1, 5):
        np.testing.assert_allclose(
            curve(joins, nu=order), curve(np.nextafter(joins, -np.inf), nu=order), atol=1e-6
        )
    if seed == 42:
        fw_times, fw, fw_method = frank_wolfe.plan_trajectory(env, path)
        np.testing.assert_allclose(times, fw_times)
        print(fw_method, metrics(fw, times, samples))
        plot_results(
            output,
            env,
            path,
            times,
            samples,
            curve,
            cubic,
            fw,
            "CG" if method == "Constraint generation (CG)" else method,
            "FW" if fw_method == "Frank-Wolfe (FW)" else fw_method,
        )


def plot_results(output, env, path, times, samples, curve, cubic, fw, method, fw_method):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.18})
    fig, ax = plt.subplots(2, 1, figsize=(4, 3.3), layout="constrained")
    for axis, xlim, ylim in [
        (ax[0], (0, 6), (-0.1, 1.2)),
        (ax[1], (3.45, 4.29), (-0.038, 0.018)),
    ]:
        axis.axhspan(ylim[0], 0, color="#ffe5d9")
        axis.plot(samples, cubic(samples)[:, 2], "--", label="Cubic", color="#a54828")
        axis.plot(samples, curve(samples)[:, 2], label=method, color="#126294")
        axis.scatter(times, path[:, 2], s=12, color="black", zorder=3)
        axis.set(xlim=xlim, ylim=ylim, ylabel="z (m)")
    ax[0].legend(fontsize=7)
    ax[-1].set_xlabel("Time (s)")
    fig.savefig(output / "height.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(4, 4.1), layout="constrained")
    for axis, k, label in zip(
        axes, [1, 2, 4], ["Speed (m/s)", "Acceleration (m/s^2)", "4th derivative (m/s^4)"]
    ):
        for g, name, color in [
            (fw, fw_method, "#c88042"),
            (cubic, "Cubic", "#80568b"),
            (curve, method, "#006d77"),
        ]:
            if k == 4 and g is cubic:
                continue
            axis.plot(
                samples,
                np.linalg.norm(g(samples, nu=k), axis=1),
                label=name,
                color=color,
                lw=0.9,
            )
        axis.set_ylabel(label)
    axes[0].legend(ncol=3, fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(4, 3.5), layout="constrained")
    for i, axis in enumerate(axes):
        axis.plot(samples, curve(samples)[:, i], color="#006d77")
        axis.scatter(times, path[:, i], s=10, color="#bf6926")
        axis.set_ylabel("xyz"[i] + " (m)")
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(output / "positions.pdf")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(4, 3.4), layout="constrained")
    for x, y, h, r in env.cylinders:
        axis.add_patch(plt.Circle((x, y), r + 0.2, color="#c6d8e0"))
        axis.add_patch(plt.Circle((x, y), r, color="#557483"))
    axis.plot(*path[:, :2].T, "o", ms=2.6, color="#bf6926", label="A*")
    axis.plot(*curve(samples)[:, :2].T, color="#006d77", lw=1, label=method)
    axis.set(xlim=(0, 20), ylim=(0, 20), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    axis.legend(fontsize=7)
    fig.savefig(output / "map.pdf")
    plt.close(fig)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    print(
        "SI units: [minimum interior speed, peak speed, acceleration, third derivative, fourth derivative (except Cubic)]"
    )
    for seed in (42, *range(9)):
        run(seed, output)
