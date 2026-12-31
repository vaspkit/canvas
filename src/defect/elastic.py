"""Bulk fixed-strain elastic dipoles and linear response volumes."""

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.soec.deformations import voigt_to_elastic_tensor


def elastic_dipole(volume, host_stress, defect_stress):
    """Return P in eV for tensile-positive Cauchy stresses in eV/Angstrom^3."""
    if np.shape(host_stress) != (3, 3) or np.shape(defect_stress) != (3, 3):
        raise ValueError("Both stresses must have shape (3, 3)")
    delta = np.asarray(defect_stress) - np.asarray(host_stress)
    if not np.isfinite(volume) or not np.isfinite(delta).all() or volume <= 0:
        raise ValueError("Expected positive volume and two finite stress tensors")
    return -volume * (delta + delta.T) / 2


def relaxation_volume(dipole, stiffness_gpa):
    """Return trace of the relaxation volume tensor in cubic Angstrom."""
    c = np.asarray(stiffness_gpa, dtype=float)
    if (
        c.shape != (6, 6)
        or not np.isfinite(c).all()
        or not np.allclose(c, c.T)
        or np.min(np.linalg.eigvalsh(c)) <= 0
    ):
        raise ValueError("Expected a stable symmetric 6x6 bulk stiffness")
    compliance = voigt_to_elastic_tensor(np.linalg.inv(c), compliance=True)
    return float(
        np.einsum("iikl,kl", compliance, dipole) * EV_PER_ANGSTROM_CUBED_TO_GPA
    )


def formation_volume(relaxed_volume, delta_atoms, atomic_volumes):
    """Include the signed volume exchange with atomic reservoirs."""
    return relaxed_volume - sum(n * atomic_volumes[k] for k, n in delta_atoms.items())


def stress_release_formation(perfect_ev, fixed_ev, relaxed_ev, delta_atoms,
                             chemical_potentials, reference, volume_a3,
                             host_stress, defect_stress, stiffness_gpa, direct_ev):
    """Compare a fixed-cell energy cycle to an independent direct result.

    Bulk linear elasticity only. For P = -V Δσ (eV) and engineering-Voigt
    stiffness C (GPa), minimize V ε:C:ε/2 - P:ε. The single released energy
    is -P:S:P/(2 V), with S = inverse(C). Strain order is xx, yy, zz,
    2yz, 2xz, 2xy. The input defect energy excludes this correction.
    """
    from .formation import formation_terms

    dipole = elastic_dipole(volume_a3, host_stress, defect_stress)
    volume = relaxation_volume(dipole, stiffness_gpa)
    force = dipole[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    strain = np.linalg.solve(stiffness_gpa, force)*EV_PER_ANGSTROM_CUBED_TO_GPA/volume_a3
    if direct_ev is None:
        raise ValueError("Supply an independent stress-released energy in eV.")
    terms = formation_terms(
        perfect_ev, fixed_ev, relaxed_ev, delta_atoms, chemical_potentials,
        reference=reference, boundary="linear_stress_release",
        elastic_ev=-.5*(force @ strain), direct_ev=direct_ev,
    )
    return dict(terms=terms, dipole_ev=dipole, relaxation_volume_a3=volume,
                engineering_strain=strain)
