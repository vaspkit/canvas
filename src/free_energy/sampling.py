"""One-dimensional enhanced sampling for a tabulated Cartesian potential."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline


def sample(p, kt):
    """Sample a reflecting interval with symmetric Metropolis proposals."""
    table = np.asarray(p["potential_curve"])
    if (
        table.ndim != 2
        or table.shape[1] != 2
        or len(table) < 4
        or table.dtype.kind not in "iuf"
        or not np.isfinite(table).all()
        or np.any(np.diff(table[:, 0]) <= 0)
    ):
        raise ValueError("Supply at least four ordered [coordinate, energy_ev] pairs.")
    curve = CubicSpline(*table.T, extrapolate=False)
    edges = np.asarray(p["bin_edges"])
    if (
        edges.ndim != 1
        or len(edges) < 3
        or edges.dtype.kind not in "iuf"
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or edges[0] < table[0, 0]
        or edges[-1] > table[-1, 0]
    ):
        raise ValueError("Increasing bin edges must stay inside the potential curve.")
    centers = (edges[:-1] + edges[1:]) / 2
    steps, seed = p["sampling_steps"], p["sampling_seed"]
    width = p["proposal_width"]
    if type(steps) is not int or steps < 1 or type(seed) is not int or seed < 0:
        raise ValueError(
            "Use positive integer sampling_steps and nonnegative sampling_seed."
        )
    if not 0 < width <= (edges[-1] - edges[0]):
        raise ValueError("Use a positive proposal_width within the sampling interval.")
    rng = np.random.default_rng(seed)

    def move(x, bias):
        y = x + rng.uniform(-width, width)
        if edges[0] <= y <= edges[-1]:
            change = curve(y) - curve(x) + bias(y) - bias(x)
            if change <= 0 or rng.random() < np.exp(-change / kt):
                return y
        return x

    if p["estimator"] == "sample_umbrella":
        windows = []
        for row in p["windows"]:
            if not isinstance(row, dict) or set(row) != {"center", "stiffness"}:
                raise ValueError("Provide center and stiffness for each new window.")
            c, k = row["center"], row["stiffness"]
            if not edges[0] <= c <= edges[-1] or not 0 < k < np.inf:
                raise ValueError("Use an interior center and positive stiffness.")
            x = c
            samples = []
            for i in range(steps + steps // 5):
                x = move(x, lambda y: 0.5 * k * (y - c) ** 2)
                if i >= steps // 5:
                    samples.append(float(x))
            if np.ptp(samples) == 0:
                raise ValueError("No umbrella motion. Check proposal_width and steps.")
            windows.append(dict(row, samples=samples))
        return windows
    meta = p["estimator"] == "metadynamics"
    height, spread, pace = p["hill_height_ev"], p["hill_width"], p["bias_interval"]
    if type(pace) is not int or not 1 <= pace <= steps:
        raise ValueError("Use a bias_interval between one and sampling_steps.")
    if meta and not (0 < spread < np.inf and 0 < height < np.inf):
        raise ValueError("Metadynamics needs positive hill_width and hill_height_ev.")
    bias = np.zeros(len(centers))
    counts = np.zeros(len(centers), int)
    sums = np.zeros(len(centers))

    def current(y):
        return np.interp(y, centers, bias)

    x = centers[len(centers) // 2]
    start = 0
    hills = []
    gamma = p.get("bias_factor", 0.)
    checkpoint = p.get("hill_checkpoint", "")
    if checkpoint:
        from canvas.io.checkpoint import (
            atomic_dump_json, calculation_identity, load_checkpoint,
            validate_checkpoint_identity,
        )

        controls = {k: v for k, v in p.items()
                    if k not in ("hill_checkpoint", "resume_hills")}
        identity = calculation_identity([], None, controls, "metadynamics")
        if p["resume_hills"]:
            state = load_checkpoint(checkpoint)
            if not state:
                raise ValueError("Missing hills checkpoint")
            validate_checkpoint_identity(state, identity)
            start, x, hills = state["step"], state["x"], state["hills"]
            rng.bit_generator.state = state["rng"]
            counts[:] = state["counts"]
            bias[:] = state["bias"]
    for step in range(start + 1, steps + 1):
        x = move(x, current)
        i = min(np.searchsorted(edges, x, side="right") - 1, len(centers) - 1)
        counts[i] += 1
        sums[i] += curve(x, 1)
        if step % pace == 0:
            if meta:
                # Delta T = (gamma - 1) T. Use the pre-deposition bias
                # evaluated by the same grid interpolation as the MC walk.
                weight = height
                if gamma:
                    weight *= np.exp(-current(x)/(kt*(gamma-1)))
                hills.append([step, float(x), spread, float(weight)])
                bias += weight * np.exp(-0.5 * ((centers - x) / spread) ** 2)
                if checkpoint:
                    atomic_dump_json(dict(
                        calculation_identity=identity, step=step, x=float(x),
                        rng=rng.bit_generator.state, hills=hills,
                        counts=counts.tolist(), bias=bias.tolist(),
                    ), checkpoint)
            else:
                gradient = sums / np.maximum(counts, pace)
                bias[:] = -cumulative_trapezoid(gradient, centers, initial=0)
    if np.any(counts == 0):
        raise ValueError(
            "Unsampled bins. Increase sampling_steps or adjust proposal_width."
        )
    pmf = -bias if meta else cumulative_trapezoid(sums / counts, centers, initial=0)
    extra = {}
    if meta:
        if gamma:
            pmf *= gamma/(gamma-1)
        extra = dict(hills=hills, bias_factor=gamma,
                     hill_fields=["step", "center", "width", "height_eV"])
    return dict(
        **extra,
        bin_edges=edges.tolist(),
        counts=counts.tolist(),
        bias_ev=bias.tolist(),
        pmf_ev=(pmf - pmf.min()).tolist(),
        sampling_seed=seed,
        sampling_steps=steps,
        estimate_only=True,
    )
