"""Vacancy jump rates and periodic connectivity for completed NEB orbits."""

from math import exp, isfinite

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.core.geometry import image_translations


def hop_rates(row, temperature_k, attempt_frequency_thz):
    """Convert two barriers to individual directional rates with one prefactor."""
    if not all(isfinite(x) and x > 0 for x in (temperature_k, attempt_frequency_thz)):
        raise ValueError("Use positive temperature and per-hop attempt frequency.")
    rates = dict(
        temperature_k=temperature_k, attempt_frequency_thz=attempt_frequency_thz
    )
    for direction in ("forward", "reverse"):
        barrier = row[f"{direction}_ev"]
        if not isfinite(barrier) or barrier < 0:
            raise ValueError("Expected finite nonnegative migration barriers.")
        rate = (
            1e12
            * attempt_frequency_thz
            * exp(-barrier / (BOLTZMANN_CONSTANT_EV_K * temperature_k))
        )
        if not 0 < rate < float("inf"):
            raise ValueError("Hop rate out of numerical range.")
        rates[direction + "_s_inv"] = rate
    return rates


def _graph(generator, rows):
    """Orient the orbit of each vacancy jump using the generating symmetry."""
    host = generator.host
    neighbors = {int(i): [] for i in generator.selected}
    lookup = generator._lookup(host.frac_coords)
    for row in rows:
        i, j = (k - 1 for k in row["sites"])
        orbit = {}
        for a, b in zip(lookup(i), lookup(j)):
            if a in neighbors and b in neighbors:
                pair = tuple(sorted((int(a), int(b))))
                orbit.setdefault(pair, set()).add(a < b)
        if len(orbit) != row["multiplicity"]:
            raise ValueError("Incomplete symmetry orbit. Check site selection.")
        shifts = image_translations(
            host.lattice, host.pbc, row["distance_angstrom"] + generator.tol
        )
        for (a, b), directions in sorted(orbit.items()):
            delta = host.frac_coords[b] - host.frac_coords[a]
            delta[generator.flags] -= np.floor(delta[generator.flags])
            lengths = np.linalg.norm((delta + shifts) @ host.lattice, axis=1)
            matching = shifts[
                np.abs(lengths - row["distance_angstrom"]) <= generator.tol * 2
            ]
            if len(matching) != 1:
                raise ValueError(
                    "Ambiguous hop image. Increase the migration supercell."
                )
            offset = np.rint(
                delta + matching[0] - (host.frac_coords[b] - host.frac_coords[a])
            ).astype(int)
            rates = row.get("kinetics", {})
            forward = rates.get("forward_s_inv")
            reverse = rates.get("reverse_s_inv")
            if len(directions) == 2 and forward is not None:
                if generator.params["kmc_steps"] and not np.isclose(
                    forward, reverse, rtol=1e-4, atol=0
                ):
                    raise ValueError(
                        "Symmetry-equivalent rates disagree. Refine NEB endpoints."
                    )
                forward = reverse = (forward + reverse) / 2
            elif True not in directions:
                forward, reverse = reverse, forward
            neighbors[a].append((b, offset, forward))
            neighbors[b].append((a, -offset, reverse))
    return neighbors


def _components(neighbors, lattice=None):
    """Determine winding rank from integer translations of graph cycles."""
    unseen = set(neighbors)
    components = []
    while unseen:
        start = min(unseen)
        offsets = {start: np.zeros(3, dtype=int)}
        stack = [start]
        cycles = []
        while stack:
            a = stack.pop()
            for b, shift, _ in neighbors[a]:
                candidate = offsets[a] + shift
                if b in offsets:
                    cycles.append(candidate - offsets[b])
                else:
                    offsets[b] = candidate
                    stack.append(b)
        unseen.difference_update(offsets)
        components.append(
            dict(
                sites=sorted(i + 1 for i in offsets),
                winding_rank=int(np.linalg.matrix_rank(cycles)) if cycles else 0,
                degree=[len(neighbors[i]) for i in sorted(offsets)],
            )
        )
        if lattice is not None:
            # Orthogonal projector is invariant to a change of lattice basis.
            rank = components[-1]["winding_rank"]
            vectors = np.asarray(cycles, float).reshape(-1, 3) @ lattice
            basis = np.linalg.svd(vectors, full_matrices=False)[2][:rank]
            components[-1].update(cartesian_basis=basis.tolist(),
                                  transport_projector=(basis.T @ basis).tolist())
    return components


def connectivity(generator, rows):
    """Identify connected components and their independent periodic directions."""
    return _components(_graph(generator, rows))


def vacancy_walk(generator, rows, steps, seed):
    """Sample a continuous-time, single-vacancy walk in each mobile component."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Use a positive integer KMC step count.")
    host = generator.host
    graph = _graph(generator, rows)
    rng = np.random.default_rng(seed)
    paths = []
    for component in _components(graph):
        site = component["sites"][0] - 1
        if not graph[site]:
            continue
        events = {}
        for index in component["sites"]:
            a = index - 1
            jumps = graph[a]
            rates = np.asarray([rate for _, _, rate in jumps], float)
            if not np.isfinite(rates).all() or np.any(rates <= 0):
                raise ValueError("KMC requires positive rates for all edges.")
            cumulative = np.cumsum(rates)
            vectors = [
                (host.frac_coords[b] - host.frac_coords[a] + shift) @ host.lattice
                for b, shift, _ in jumps
            ]
            events[a] = (cumulative, vectors)
        path = np.zeros((steps + 1, 5))
        path[0, 1] = site + 1
        for i in range(1, steps + 1):
            cumulative, vectors = events[site]
            total = cumulative[-1]
            path[i, 0] = path[i - 1, 0] + rng.exponential(1 / total)
            k = int(np.searchsorted(cumulative, rng.random() * total, side="right"))
            path[i, 2:] = path[i - 1, 2:] + vectors[k]
            site = graph[site][k][0]
            path[i, 1] = site + 1
        paths.append(path)
    return paths
