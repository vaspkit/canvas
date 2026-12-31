"""Polarization per periodic length, area or volume in Cartesian axes."""

import numpy as np

from canvas.constants import ELEMENTARY_CHARGE_SI

E_A2_TO_C_M2 = 16.02176634
SI_FACTORS = {
    1: ELEMENTARY_CHARGE_SI,
    2: ELEMENTARY_CHARGE_SI * 1e10,
    3: E_A2_TO_C_M2,
}
CHANGE_KEYS = {1: "delta_p_c", 2: "delta_p_c_m", 3: "delta_p_c_m2"}


def periodic_measure(struct):
    """Return the dimension and measure in Å**d of the periodic cell."""
    basis = np.asarray(struct.lattice)[np.asarray(struct.pbc, dtype=bool)]
    dimension = len(basis)
    if dimension == 1:
        measure = np.linalg.norm(basis[0])
    elif dimension == 2:
        measure = np.linalg.norm(np.cross(*basis))
    elif dimension == 3:
        measure = struct.volume
    else:
        raise ValueError("Use 1D, 2D or 3D periodicity for polarization")
    if not np.isfinite(measure) or measure <= 0:
        raise ValueError("Periodic cell measure must be finite and positive")
    return dimension, float(measure)


def normalize_dipole(struct, dipole_e_a):
    """Convert Cartesian cell dipoles (..., 3) in e Å to C, C/m or C/m²."""
    dim, measure = periodic_measure(struct)
    dipole = np.asarray(dipole_e_a, dtype=float)
    if dipole.shape[-1:] != (3,) or not np.isfinite(dipole).all():
        raise ValueError("Expected finite Cartesian dipole vectors in e Å")
    return SI_FACTORS[dim] * dipole / measure
