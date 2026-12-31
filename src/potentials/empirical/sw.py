"""Stillinger-Weber pair and three-body potential in LAMMPS metal units."""

import numpy as np

from canvas.potentials.empirical.manybody import ManyBodyPotential, angular_gradient


class SWPotential(ManyBodyPotential):
    """Standard SW model with optional LAMMPS virtual cutoff."""

    width = 11

    def _radius(self, row):
        return row[1] * row[2]

    def _validate_row(self, i, j, k, row):
        if np.any(np.delete(row, 5) < 0) or abs(row[5]) > 1:
            raise ValueError("Invalid SW parameter or reference angle")
        if j == k:
            if min(row[1:3]) <= 0:
                raise ValueError("SW pair requires positive sigma and a")
            other = self._table[j, i, i]
            if not np.array_equal(
                row[[0, 1, 2, 6, 7, 8, 9, 10]], other[[0, 1, 2, 6, 7, 8, 9, 10]]
            ):
                raise ValueError("SW pair parameters must be symmetric")
        reverse = self._table[i, k, j]
        if row[0] * row[3] != reverse[0] * reverse[3] or row[5] != reverse[5]:
            raise ValueError("Inconsistent SW angular parameters for swapped neighbors")

    def _bonds(self, pair, triplet, distance, unit, first, second, cosine):
        eps, sigma, scale, _, gamma, _, amp, weight, p, q, tol = pair
        cutoff = sigma * scale
        virtual = cutoff.copy()
        mask = tol > 0
        virtual[mask] += (
            sigma[mask]
            * np.minimum(gamma[mask], 1.0)
            / np.log(np.minimum(tol[mask], 0.01))
        )
        active = distance < virtual
        gap = np.where(active, distance - cutoff, -1.0)
        slope = -sigma / gap**2
        factor = np.where(active, np.exp(sigma / gap), 0.0)
        repulsive = weight * (sigma / distance) ** p
        attractive = (sigma / distance) ** q
        prefactor = 0.5 * amp * eps * factor
        energy = prefactor * (repulsive - attractive)
        radial = (
            energy * slope + prefactor * (q * attractive - p * repulsive) / distance
        )
        envelope = np.where(active, np.exp(gamma * sigma / gap), 0.0)
        delta = cosine - triplet[5]
        # Each ordered pair of neighbors carries half of the angle energy.
        coeff = 0.5 * triplet[0] * triplet[3] * envelope[first] * envelope[second]
        angle = coeff * delta**2
        np.add.at(energy, first, angle)
        for bond in (first, second):
            np.add.at(radial, bond, angle * gamma[bond] * slope[bond])
        gradient = angular_gradient(
            unit, distance, first, second, cosine, 2 * coeff * delta
        )
        return energy, gradient + radial[:, None] * unit
