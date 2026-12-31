"""Fixed-cell number density and multiple equilibrium host insertions."""

import numpy as np
from scipy.special import logsumexp

from canvas.constants import EV_TO_JOULE


def density(frames, lattice, bins, pbc=(True, True, True)):
    """Frames contain fractional atoms or molecular centers, empty frames included."""
    volume = abs(np.linalg.det(lattice))
    if not volume > 0:
        raise ValueError("Require a positive cell volume")
    grid = np.zeros(bins)
    mask = np.asarray(pbc, bool)
    count = 0
    for frame in frames:
        x = np.asarray(frame, float).reshape(-1, 3).copy()
        x[:, mask] %= 1.
        if not np.isfinite(x).all() or (x < 0).any() or (x >= 1).any():
            raise ValueError("Coordinates outside open boundaries")
        grid += np.histogramdd(x, bins=grid.shape, range=[(0, 1)]*3)[0]
        count += 1
    if not count:
        raise ValueError("No frames")
    return grid*(grid.size/(count*volume))


def widom_average(log_weights, kt_ev, volume_a3, frame_weights=None):
    """Zero-loading average over independent fixed-volume equilibrium snapshots.

    Rows are frames, columns are trial log Boltzmann factors, excluding
    the isolated guest reference. Return Henry coefficient in count/Pa.
    """
    x = np.asarray(log_weights, float)
    if (x.ndim != 2 or not x.size or not np.isfinite(x).all()
            or kt_ev <= 0 or volume_a3 <= 0):
        raise ValueError("Check fixed-volume insertion inputs")
    w = np.ones(len(x)) if frame_weights is None else np.asarray(frame_weights, float)
    if w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Require positive frame weights")
    w = w/w.sum()
    means = logsumexp(x, axis=1)-np.log(x.shape[1])
    value = logsumexp(means, b=w)
    return dict(mu_ex_ev=-kt_ev*value, frame_log_weights=means,
                log_henry_count_pa=value+np.log(volume_a3*1e-30/(kt_ev*EV_TO_JOULE)),
                frame_relative_variance=w@np.expm1(means-value)**2,
                trial_relative_variance=(np.exp(x-value).var(1, ddof=1)@w
                                         if x.shape[1] > 1 else None))


def excess_loading(absolute, bulk_density_a3, reference_volume_a3):
    if bulk_density_a3 < 0 or reference_volume_a3 <= 0:
        raise ValueError("Invalid bulk reference")
    return np.asarray(absolute)-bulk_density_a3*reference_volume_a3


def insert_frames(engines, trials, seed, frame_weights=None):
    """Independent fixed-volume test insertions, preserving all chain RNGs."""
    engines = list(engines)
    if not engines or trials < 1 or seed is None:
        raise ValueError("Supply host snapshots, trials and an independent seed")
    ref = engines[0]
    logs = {name: [] for name in ref.names}
    for engine, sub in zip(engines, np.random.SeedSequence(seed).spawn(len(engines))):
        if (engine.guests or engine.p.dissociative_adsorption
                or engine.names != ref.names or engine.kt != ref.kt
                or engine.p.guest_reference_ev != ref.p.guest_reference_ev
                or engine.p.rigid_guests != ref.p.rigid_guests
                or not np.array_equal(engine.cell, ref.cell)
                or not np.array_equal(engine.lo, ref.lo)
                or not np.array_equal(engine.hi, ref.hi)
                or engine.potential is not ref.potential):
            raise ValueError("Use common fixed cell, reservoir and potential, no guests")
        original = engine.rng
        try:
            engine.rng = np.random.default_rng(sub)
            baseline = engine.evaluate([])
            for name in logs:
                offset = (engine.p.guest_reference_ev or {}).get(name, 0.)
                energies = [engine.evaluate([(engine.next_id, name, engine._draw(name))])
                            for _ in range(trials)]
                logs[name].append((baseline+offset-np.array(energies))/engine.kt)
        finally:
            engine.rng = original
    return {k: widom_average(v, ref.kt, ref.volume, frame_weights)
            for k, v in logs.items()}


def export_cube(path, rho, lattice):
    """Write voxel-center grid, axes in Bohr and numeric density in Å^-3."""
    grid = np.asarray(rho, float)
    if grid.ndim != 3 or not grid.size or not np.isfinite(grid).all():
        raise ValueError("Expected a nonempty finite density grid")
    axes = np.asarray(lattice, float)/np.array(grid.shape)[:, None]/0.529177210903
    with open(path, "w", encoding="ascii") as stream:
        print("CANVAS guest number density [angstrom^-3]", file=stream)
        print("Voxel centers, axis vectors in bohr, z fastest", file=stream)
        print(0, *(axes.sum(0)/2), file=stream)
        for n, axis in zip(grid.shape, axes):
            print(n, *axis, file=stream)
        for row in grid.reshape(-1, grid.shape[2]):
            for start in range(0, len(row), 6):
                print(*(f"{v:.15e}" for v in row[start:start+6]), file=stream)


def site_map(rho, lattice, threshold, pbc=(True, True, True)):
    """Group face-connected voxels above threshold using periodic axes only.

    Input is mean count per Å³. Integrated site populations can exceed one.
    A plateau across a periodic seam is one site. A peak is identified by
    the first maximum in C order, avoiding an ambiguous periodic centroid.
    """
    from .order import clusters

    grid = np.asarray(rho, float)
    mask = np.asarray(pbc, bool)
    volume = abs(np.linalg.det(lattice))
    if (grid.ndim != 3 or not grid.size or not np.isfinite(grid).all()
            or grid.min() < 0 or not np.isfinite(threshold) or threshold < 0
            or not np.isfinite(volume) or volume <= 0 or mask.shape != (3,)):
        raise ValueError("Invalid density field, lattice, PBC or threshold")
    bonds = []
    shape = np.array(grid.shape)
    active = np.flatnonzero(grid > threshold)
    for index in active:
        coord = np.array(np.unravel_index(index, shape))
        for axis in range(3):
            other = coord.copy()
            other[axis] += 1
            image = other // shape
            if image[axis] and not mask[axis]:
                continue
            bonds.append((index, np.ravel_multi_index(other % shape, shape), image))
    labels = np.zeros(shape, int)
    sites = []
    for number, component in enumerate(clusters(active, bonds), 1):
        ids = component["sites"]
        labels.flat[ids] = number
        values = grid.flat[ids]
        peak = np.array(np.unravel_index(ids[np.argmax(values)], shape))
        sites.append(dict(peak_fractional=(peak+.5)/shape,
                          mean_population=values.sum()*volume/grid.size,
                          winding=component["winding"]))
    return dict(labels=labels, sites=sites,
                profiles=[grid.mean(axis=axes) for axes in ((1, 2), (0, 2), (0, 1))])
