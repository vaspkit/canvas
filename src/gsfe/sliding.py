"""Translational orbits and independent checks on a sampled sliding path."""

import numpy as np

from .stress import _validate_lattice


def translation_orbits(structure, mobile, grid, *, environment_invariant):
    """Reduce an xy slip grid by exact decorated mobile-layer translations."""
    from scipy.optimize import linear_sum_assignment

    shape = np.asarray(grid)
    indices = np.asarray(mobile)
    if (shape.shape != (2,) or shape.dtype.kind not in "iu" or np.any(shape < 1)
            or indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or np.any(indices < 0) or np.any(indices >= len(structure))
            or len(np.unique(indices)) != len(indices) or not all(structure.pbc[:2])):
        raise ValueError("Require a positive xy grid and unique mobile site indices")
    xyz = structure.frac_coords[indices]
    labels = np.asarray(structure.elements)[indices]
    roles = np.asarray(structure.selective_mask)[indices]
    same = ((labels[:, None] == labels) &
            np.all(roles[:, None, :] == roles[None, :, :], axis=2))
    shifts = [(0, 0)]
    if environment_invariant is True:
        for vector in xyz[1:] - xyz[0]:
            ij = np.rint(vector[:2] * shape).astype(int)
            shift = np.r_[ij / shape, 0.]
            delta = xyz[:, None] + shift - xyz
            delta[..., :2] -= np.rint(delta[..., :2])
            distances = np.linalg.norm(delta @ structure.lattice, axis=2)
            valid = same & (distances < 1e-7)
            rows, cols = linear_sum_assignment(~valid)
            if valid[rows, cols].all():
                shifts.append(tuple(ij % shape))
    translations = np.unique(shifts, axis=0)
    orbits = {}
    for point in np.ndindex(*shape):
        representative = min(map(tuple, (translations + point) % shape))
        key = tuple(map(int, representative))
        orbits.setdefault(key, []).append(point)
    return list(orbits.values())


def path_resistance(path, gamma_mj_m2, lattice, *, normal_pressure_gpa,
                    tangential_stress_gpa=None):
    """Return ideal quasi-static resistance along one unwrapped loaded path."""
    xy = np.asarray(path, float)
    gamma = np.asarray(gamma_mj_m2, float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or gamma.shape != (len(xy),)
            or not np.isfinite(xy).all() or not np.isfinite(gamma).all()
            or not np.isfinite(normal_pressure_gpa)):
        raise ValueError("Use finite loaded potential per area and a matching path")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy @ _validate_lattice(lattice),
                                                  axis=0), axis=1))]
    if np.any(np.diff(arc) <= 0):
        raise ValueError("Consecutive path samples must be distinct")
    restoring = -.01 * np.gradient(gamma, arc, edge_order=2)
    result = dict(normal_pressure_gpa=float(normal_pressure_gpa),
                  distance_a=arc.tolist(), gamma_mj_m2=gamma.tolist(),
                  restoring_gpa=restoring.tolist(),
                  forward_gpa=max(0., float(-restoring.min())),
                  reverse_gpa=max(0., float(restoring.max())))
    if tangential_stress_gpa is not None:
        raw = np.asarray(tangential_stress_gpa, float)
        if raw.shape != restoring.shape or not np.isfinite(raw).all():
            raise ValueError("Provide one finite signed tangential stress per point")
        result.update(tangential_gpa=raw.tolist(), residual_gpa=(raw-restoring).tolist())
    return result


def audit_saddle(solver, fractional, direct_gamma, *, tolerance_mj_m2):
    """Check the sampled interpolated maximum, neighbors and both endpoints."""
    points = np.asarray(fractional, float)
    gamma, _ = solver.energy_and_gradient(points)
    if (len(points) < 3 or not np.isfinite(tolerance_mj_m2) or tolerance_mj_m2 < 0):
        raise ValueError("Provide three or more points and a nonnegative tolerance")
    i = int(np.argmax(gamma))
    if i == 0 or i == len(points)-1:
        raise ValueError("Path maximum is not bracketed")
    samples = sorted({0, i-1, i, i+1, len(points)-1})
    values = np.array([direct_gamma(points[j].copy()) for j in samples], float)
    if values.shape != (len(samples),) or not np.isfinite(values).all():
        raise ValueError("Direct evaluation needs one finite energy per area per sample")
    j = samples.index(i)
    residual = values - gamma[samples]
    return dict(indices=samples, points=points[samples].tolist(),
                interpolated_mj_m2=gamma[samples].tolist(),
                direct_mj_m2=values.tolist(), residual_mj_m2=residual.tolist(),
                forward_mj_m2=float(values[j]-values[0]),
                reverse_mj_m2=float(values[j]-values[-1]),
                supported=bool(values[j] > max(values[j-1], values[j+1])
                               and values[j] >= max(values[0], values[-1])
                               and np.max(abs(residual)) <= tolerance_mj_m2))


def loaded_paths(path, lattice, spacing_a, energies_mj_m2, pressures_gpa):
    """Minimize E/A + P h along each normal cut of a prescribed slip path.

    Row i is one unwrapped path point. Column j is a sampled separation h.
    Positive P compresses the layers, 1 GPa angstrom = 100 mJ/m². No vacuum
    volume enters the work term. Reject edge minima rather than extrapolating.
    The barriers describe this path only, not a transverse saddle search.
    """
    from scipy.interpolate import CubicSpline

    heights = np.asarray(spacing_a, float)
    values = np.asarray(energies_mj_m2, float)
    pressures = np.asarray(pressures_gpa, float)
    if (heights.ndim != 1 or len(heights) < 4 or not np.all(np.diff(heights) > 0)
            or heights[0] <= 0 or not np.isfinite(heights).all()
            or values.shape != (len(path), len(heights)) or not np.isfinite(values).all()
            or pressures.ndim != 1 or not len(pressures) or not np.isfinite(pressures).all()):
        raise ValueError("Use ordered positive separations and one finite row per point")
    runs = []
    for pressure in pressures:
        energy, optimum = [], []
        for row in values:
            curve = CubicSpline(heights, row + 100*pressure*heights, extrapolate=False)
            roots = curve.derivative().roots(extrapolate=False)
            points = roots[(roots > heights[0]) & (roots < heights[-1])]
            if not len(points) or min(curve(points)) >= min(curve(heights[[0, -1]])):
                raise ValueError("Normal minimum not bracketed by the sampled heights")
            h = points[np.argmin(curve(points))]
            optimum.append(float(h))
            energy.append(float(curve(h)))
        run = path_resistance(path, np.subtract(energy, energy[0]), lattice,
                              normal_pressure_gpa=pressure)
        run["spacing_a"] = optimum
        runs.append(run)
    return runs


def saddle_graph(paths, *, tolerance_mj_m2):
    """Connect successive minima on independently evaluated slip strings.

    Each string connects named end minima. An internal minimum gets a local
    node so a sequence of hops cannot be advertised as one direct event.
    Require a strictly bracketed maximum on the direct curve at every
    interpolated maximum. Rejected edges remain visible for resampling.
    """
    if not np.isfinite(tolerance_mj_m2) or tolerance_mj_m2 < 0 or not paths:
        raise ValueError("Need sampled paths and a finite nonnegative tolerance")
    edges = []
    for i, row in enumerate(paths):
        fit, exact = [np.asarray(row[key], float)
                      for key in ("interpolated_mj_m2", "direct_mj_m2")]
        if (fit.ndim != 1 or exact.shape != fit.shape or len(fit) < 3
                or not np.isfinite([fit, exact]).all()):
            raise ValueError("Give matched, finite path samples")
        internal = np.flatnonzero((fit[1:-1] < fit[:-2]) & (fit[1:-1] < fit[2:])) + 1
        cuts = [0, *map(int, internal), len(fit)-1]
        names = [row["start"], *[f"path:{i}:{j}" for j in internal], row["end"]]
        for n, (left, right) in enumerate(zip(cuts, cuts[1:])):
            peak = left + int(np.argmax(fit[left:right+1]))
            residual = float(np.max(abs(fit[left:right+1]-exact[left:right+1])))
            supported = (
                residual <= tolerance_mj_m2 and left < peak < right
                and np.all(np.diff(fit[left:peak+1]) > 0)
                and np.all(np.diff(fit[peak:right+1]) < 0)
                and np.all(np.diff(exact[left:peak+1]) > 0)
                and np.all(np.diff(exact[peak:right+1]) < 0)
            )
            edges.append(dict(
                source=names[n], target=names[n+1], path=i, index=peak,
                max_error_mj_m2=residual, supported=bool(supported),
                forward_mj_m2=float(exact[peak]-exact[left]) if supported else None,
                reverse_mj_m2=float(exact[peak]-exact[right]) if supported else None,
            ))
    return edges
