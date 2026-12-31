"""Reduced log ratios for symmetric proposals. Energies and kT are in eV."""

import numpy as np


def bias(fractions, target, stiffness, sites):
    """Extensive VC-SGC bias N (c-c0)^T K (c-c0)/2, K in eV/site."""
    d = np.asarray(fractions) - target
    return float(sites * (d @ stiffness @ d) / 2)


def measure_ratio(old, new, count, work, kt, logarithmic=True):
    """Scaled centers contribute M powers, log measure adds one Jacobian.

    work = delta U + P delta V (or surface pressure times delta area).
    """
    return (count + int(logarithmic))*np.log(new/old) - work/kt


def transfer_ratio(source, dest, n, m, delta, kt):
    """Uniform random removal from n and insertion in volume dest."""
    return np.log(n*dest/((m+1)*source)) - delta/kt
