"""Small independent numerical operations for analysis verification."""

import numpy as np
from numpy import asarray as arr


def strain_map(direction, normalize=True):
    """Map displacement to engineering strain for a plane wave, shape (6,3)."""
    n = arr(direction)
    x, y, z = n / np.linalg.norm(n) if normalize else n
    return arr([[x, 0, 0], [0, y, 0], [0, 0, z], [0, z, y], [z, 0, x], [y, x, 0]])


def slope(x, y):
    """Return the ordinary least-squares slope along axis zero."""
    t = arr(x) - np.mean(x)
    if t @ t == 0:
        raise ValueError("Need distinct abscissae")
    return np.tensordot(t, y, axes=1) / (t @ t)


def complex_data(data):
    """Read the public split real/imaginary format or a real array."""
    if isinstance(data, dict):
        return arr(data["real"]) + 1j * arr(data["imag"])
    return arr(data)


def derivative(t, y):
    """Derivative of the local quadratic interpolant at each node."""
    if len(t) < 3:
        raise ValueError("Three nodes required for a local quadratic")
    out = []
    for j, x in enumerate(t):
        start = min(max(j - 1, 0), len(t) - 3)
        seg = slice(start, start + 3)
        out.append(np.polynomial.polynomial.polyfit(t[seg] - x, y[seg], 2)[1])
    return arr(out)
