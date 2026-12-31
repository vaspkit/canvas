"""Independent, finite-cutoff LJ energy checks for small archived geometries."""

from itertools import product
from math import fsum, prod

import numpy as np


def lj_energy(structure, params):
    """Sum ordered images of a row-vector cell, subtracting U(rc) per pair.

    Distances and cutoff are in angstrom, epsilon and energy in eV. The
    inverse lattice columns bound each fractional separation inside rc.
    Reject expensive replays rather than silently truncating image shells.
    """
    cell = np.asarray(structure["lattice_a"], float)
    pos = np.array(structure["fractional"], float, copy=True)
    pbc = np.asarray(structure["pbc"], bool)
    pos[:, pbc] %= 1
    sigma = params.get("sigma_a", params.get("lj_sigma"))
    eps = params.get("epsilon_ev", params.get("lj_epsilon"))
    rc = params.get("cutoff_a", params.get("lj_cutoff"))
    width = rc * np.linalg.norm(np.linalg.inv(cell), axis=0)
    shells = [int(np.ceil(n)) if periodic else 0 for n, periodic in zip(width, pbc)]
    if len(pos) ** 2 * prod(2 * n + 1 for n in shells) > 2_000_000:
        raise ValueError("Explicit LJ reference requires a smaller structure")
    at_cutoff = (sigma / rc) ** 6

    def contributions():
        for shift in product(*(range(-n, n + 1) for n in shells)):
            for i, center in enumerate(pos):
                for j, other in enumerate(pos):
                    if i == j and not any(shift):
                        continue
                    distance = np.linalg.norm((other - center + shift) @ cell)
                    if distance < rc:
                        x = (sigma / distance) ** 6
                        yield (x - at_cutoff) * (x + at_cutoff - 1)

    return 2 * eps * fsum(contributions())


def energy_rmse(frames, params, baseline=None, offsets=None):
    """Evaluate labelled cell energies, never train or query a calculator."""
    errors = []
    for row in frames:
        if row.get("energy_ev") is None:
            continue
        structure = row["structure"]
        value = lj_energy(structure, params)
        if baseline is not None:
            value += lj_energy(structure, baseline) + sum(
                offsets[e] for e in structure["elements"]
            )
        errors.append(value - row["energy_ev"])
    if not errors:
        raise ValueError("No holdout energy labels")
    return np.linalg.norm(errors) / np.sqrt(len(errors))
