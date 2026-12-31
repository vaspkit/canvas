"""History-dependent bias forces on fixed-cell Langevin trajectories."""

from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from canvas.free_energy.surface import grid_result
from canvas.md.collective import displacement


class Hills:
    """Keep actual deposited heights in eV, including well-tempered attenuation."""

    def __init__(self, p, periodic, kt):
        self.width = np.asarray(p["hill_widths"])
        self.periodic = periodic
        self.gamma = p["bias_factor"] if p["method"] == "well_tempered" else None
        self.kt = kt
        self.initial = p["hill_height_ev"]
        self.interval = p["bias_interval"]
        self.count = 0
        self.rows = np.empty((p["sampling_steps"] // self.interval, len(periodic) + 2))

    def evaluate(self, x):
        """Return bias energy and generalized force at the current coordinate."""
        centers = self.rows[: self.count, 1:-1]
        diff = displacement(x, centers, self.periodic)
        weights = self.rows[: self.count, -1] * np.exp(
            -0.5 * np.sum((diff / self.width) ** 2, axis=1)
        )
        return float(weights.sum()), weights @ diff / self.width**2

    def update(self, x, step):
        """Apply earlier hills before depositing at the end of the current step."""
        value, force = self.evaluate(x)
        if step % self.interval == 0:
            height = self.initial
            if self.gamma:
                height *= np.exp(-value / ((self.gamma - 1) * self.kt))
            self.rows[self.count] = [step, *x, height]
            self.count += 1
        return value, force

    def finish(self, axes):
        """Reconstruct a provisional profile at the requested bin centers."""
        centers = [(axis[:-1] + axis[1:]) / 2 for axis in axes]
        free = np.empty(tuple(map(len, centers)))
        scale = self.gamma / (self.gamma - 1) if self.gamma else 1.0
        for idx in np.ndindex(free.shape):
            point = [axis[i] for axis, i in zip(centers, idx)]
            free[idx] = -scale * self.evaluate(point)[0]
        out = grid_result(free, axes, self.periodic)
        out.update(
            hills=self.rows[: self.count].tolist(),
            hill_widths=self.width.tolist(),
            bias_factor=self.gamma,
            provisional=True,
        )
        return out


def write_hills(data, prefix, dt):
    """Write a CANVAS HILLS table with true deposited energies and fs times."""
    dim = len(data["hill_widths"])
    labels = " ".join(f"cv{i + 1}" for i in range(dim))
    widths = " ".join(f"sigma{i + 1}" for i in range(dim))
    with Path(f"{prefix}_HILLS").open("w", encoding="utf-8") as f:
        print(f"#! FIELDS step time_fs {labels} {widths} height_ev", file=f)
        for step, *row in data["hills"]:
            print(
                int(step), step * dt, *row[:-1], *data["hill_widths"], row[-1], file=f
            )


class DistanceABF:
    """Distance ABF with the three-dimensional radial entropy term."""

    def __init__(self, edges, kt, full):
        self.edges = edges
        self.kt = kt
        self.full = full
        self.count = np.zeros(len(edges) - 1, dtype=int)
        self.total = np.zeros(len(edges) - 1)

    def update(self, r, jacobian, physical):
        """Use the force before adding any adaptive bias."""
        index = np.searchsorted(self.edges, r, side="right") - 1
        if not self.edges[0] <= r <= self.edges[-1]:
            raise ValueError("Distance left ABF bin_edges. Extend the sampled range.")
        i = min(index, len(self.total) - 1)
        projected = 0.5 * np.sum(physical * jacobian) + 2 * self.kt / r
        self.total[i] += projected
        self.count[i] += 1
        ramp = np.clip(2 * self.count[i] / self.full - 1, 0.0, 1.0)
        return projected, -ramp * self.total[i] / self.count[i]

    def finish(self):
        """Never integrate across gaps or assign an offset to an empty bin."""
        centers = (self.edges[1:] + self.edges[:-1]) / 2
        mean = np.divide(
            self.total,
            self.count,
            out=np.full_like(centers, np.nan),
            where=self.count > 0,
        )
        active = np.flatnonzero(self.count)
        free = np.full_like(mean, np.nan)
        if np.all(np.diff(active) == 1):
            free[active] = -cumulative_trapezoid(
                mean[active], centers[active], initial=0.0
            )
        out = dict(
            counts=self.count.tolist(),
            bin_edges=self.edges.tolist(),
            mean_force_ev_a=np.where(self.count, mean, None).tolist(),
            provisional=True,
            full_samples=self.full,
        )
        if np.isfinite(free).any():
            out.update(grid_result(free, [self.edges], [False]))
        else:
            out["profile_status"] = "disconnected bins"
        return out


def read_hills(filename):
    """Read the CANVAS fixed-width HILLS dialect, with fs times and eV heights.

    This reconstructs the bias, not the MD velocities or RNG. Reject other
    dialects because their heights may be rescaled or expressed in kJ/mol.
    """
    with Path(filename).open(encoding="utf-8") as stream:
        fields = stream.readline().split()
        dim = (len(fields)-5)//2
        labels = [f"cv{i+1}" for i in range(dim)]
        widths = [f"sigma{i+1}" for i in range(dim)]
        if dim < 1 or fields != ["#!", "FIELDS", "step", "time_fs",
                                 *labels, *widths, "height_ev"]:
            raise ValueError("Expected a CANVAS HILLS header")
        rows = np.loadtxt(stream, ndmin=2)
    if not rows.size or rows.shape[1] != 3+2*dim or not np.isfinite(rows).all():
        raise ValueError("Invalid or empty HILLS records")
    steps, times = rows[:, :2].T
    sigma = rows[:, 2+dim:-1]
    if (steps[0] <= 0 or np.any(steps != np.floor(steps))
            or np.any(np.diff(steps) <= 0) or times[0] <= 0
            or not np.allclose(times/steps, times[0]/steps[0], rtol=1e-12, atol=0)
            or np.any(sigma <= 0) or not np.all(sigma == sigma[0])
            or np.any(rows[:, -1] < 0)):
        raise ValueError("Invalid steps, times, widths or deposited energies")
    return dict(hill_widths=sigma[0].tolist(), timestep_fs=float(times[0]/steps[0]),
                hills=np.column_stack((steps, rows[:, 2:2+dim], rows[:, -1])).tolist())


def reweight_samples(samples, axes, periodic, kt, bias_ev, *, offset_ev=None):
    """Recover a CV histogram from equilibrated biased observations.

    For fixed bias use log w = V(s)/kT. For quasi-stationary time slices
    supply independently known normalization offsets c(t) in eV so that
    log w = [V(s,t)-c(t)]/kT. Never infer c(t) from deposition heights.
    The caller must establish equilibration. This does not correct dynamical
    correlations. Samples are (frames, dimensions), bias and offset (frames,).
    """
    from .surface import axes_for, histogram

    if not np.isfinite(kt) or kt <= 0:
        raise ValueError("Expected positive finite kT in eV")
    bias = np.asarray(bias_ev, float)
    if bias.shape != (len(samples),):
        raise ValueError("Require one bias per sample")
    if offset_ev is not None:
        offset = np.asarray(offset_ev, float)
        if offset.shape != bias.shape:
            raise ValueError("Require one normalization offset per sample")
        bias = bias - offset
    return histogram(samples, axes_for(axes, periodic), periodic, kt, bias/kt)
