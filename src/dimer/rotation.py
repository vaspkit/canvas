"""Minimum Rayleigh quotient by successive rotations in the torque plane."""

import numpy as np


def rotate(force, x, n, delta, tol):
    """Use centered forces to approximate H n in eV/Å² without forming H."""
    def product(v):
        return (force(x-delta*v) - force(x+delta*v))/(2*delta)

    return rotate_product(product, n, tol)


def rotate_product(product, n, tol):
    """Rotate with the same Rayleigh quotient for both curvature sources."""
    for _ in range(80):
        hn = product(n)
        curvature = n @ hn
        torque = hn - curvature*n
        norm = np.linalg.norm(torque)
        if norm <= tol:
            return n, curvature
        t = torque/norm
        # Diagonalize the 2D restriction, preserving orientation for uphill travel.
        _, axes = np.linalg.eigh([[curvature, norm], [norm, t @ product(t)]])
        a, b = axes[:, 0]
        n = (a*n + b*t) * (-1 if a < 0 else 1)
        n /= np.linalg.norm(n)
    raise RuntimeError("Dimer rotation failed to resolve the mode")
