"""Directed Tersoff bond order with analytic angular and radial derivatives."""

import numpy as np

from canvas.potentials.empirical.manybody import ManyBodyPotential, angular_gradient


def _switch(distance, radius, width):
    """Evaluate the sinusoidal cutoff and its radial derivative."""
    # D = 0 denotes a strict step, with the endpoint excluded by LAMMPS.
    smooth = width > 0
    safe_width = np.where(smooth, width, 1.0)
    phase = (np.pi / 2) * np.clip((distance - radius) / safe_width, -1.0, 1.0)
    inside = np.abs(distance - radius) < width
    value = np.where(smooth, 0.5 * (1 - np.sin(phase)), distance < radius)
    slope = np.where(inside, -np.pi / (4 * safe_width) * np.cos(phase), 0.0)
    return value, slope


def _bond_order(zeta, beta, n):
    """Evaluate in log space, including the isolated-bond limit."""
    order = np.ones_like(zeta)
    derivative = np.zeros_like(zeta)
    mask = (zeta > 0) & (beta > 0)
    power = n[mask] * (np.log(zeta[mask]) + np.log(beta[mask]))
    order[mask] = np.exp(-0.5 * np.logaddexp(0.0, power) / n[mask])
    derivative[mask] = (
        -0.5 * order[mask] * np.exp(-np.logaddexp(0.0, -power)) / zeta[mask]
    )
    return order, derivative


class TersoffPotential(ManyBodyPotential):
    """Standard unshifted Tersoff potential for ordered parameter triplets."""

    width = 14

    def _radius(self, row):
        return row[10] + row[11]

    def _validate_row(self, i, j, k, row):
        if (
            row[0] not in (1, 3)
            or np.any(row[[1, 3, 6, 7, 8, 9, 12, 13]] < 0)
            or row[4] <= 0
            or row[10] <= 0
            or not 0 <= row[11] <= row[10]
        ):
            raise ValueError("Invalid Tersoff parameters: check m, d, R, D and signs")
        if j == k:
            if row[6] <= 0:
                raise ValueError("Tersoff pair exponent n must be positive")
            if not np.array_equal(row[10:14], self._table[j, i, i, 10:14]):
                raise ValueError("Asymmetric Tersoff repulsive parameters")

    def _bonds(self, pair, triplet, distance, unit, first, second, cosine):
        m, gamma, decay, c, d, h = triplet[:6]
        n, beta, lambda2, b, radius, width, lambda1, a = pair[6:]
        switch, dswitch = _switch(distance, radius, width)
        neighbor, dneighbor = _switch(distance[second], triplet[10], triplet[11])
        delta = h - cosine
        denom = d * d + delta * delta
        angular = gamma * (1 + (c / d) ** 2 * delta**2 / denom)
        dangular = -2 * gamma * c * c * delta / denom**2
        scaled = decay * (distance[first] - distance[second])
        exponent = scaled**m
        weight = np.exp(np.clip(exponent, -69.0776, 69.0776))
        weight = np.where(exponent < -69.0776, 0.0, np.minimum(weight, 1.0e30))
        contribution = neighbor * angular * weight
        zeta = np.zeros_like(distance)
        np.add.at(zeta, first, contribution)
        order, dorder = _bond_order(zeta, beta, n)
        repulsive = a * np.exp(-lambda1 * distance)
        attractive = -b * np.exp(-lambda2 * distance)
        bond = repulsive + order * attractive
        energy = 0.5 * switch * bond
        radial = 0.5 * (
            dswitch * bond
            - switch * (lambda1 * repulsive + order * lambda2 * attractive)
        )
        response = (0.5 * switch * attractive * dorder)[first]
        asymmetry = response * contribution * m * decay * scaled ** (m - 1)
        np.add.at(radial, first, asymmetry)
        np.add.at(radial, second, response * dneighbor * angular * weight - asymmetry)
        gradient = angular_gradient(
            unit,
            distance,
            first,
            second,
            cosine,
            response * neighbor * weight * dangular,
        )
        return energy, gradient + radial[:, None] * unit
