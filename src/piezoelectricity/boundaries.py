"""Thermodynamically conjugate piezoelectric boundary conditions."""

import numpy as np
from scipy.constants import epsilon_0

from canvas.core.response_fit import finite_array
from canvas.soec.deformations import voigt_to_strain_tensor
from .tensors import engineering


def rotated_response(stiffness_gpa, piezo_c_m2, permittivity_relative, rotation):
    """Rotate from crystal to laboratory axes (x_lab = R x_crystal).

    Use clamped-strain dielectric response and short-circuit stiffness.
    Constraining all three components of D is distinct from imposing
    n.D=0 for a travelling acoustic wave, handled in acoustic_waves.
    """
    c, e, eps, r = [finite_array(x, 2) for x in (
        stiffness_gpa, piezo_c_m2, permittivity_relative, rotation
    )]
    if (c.shape != (6, 6) or e.shape != (3, 6) or eps.shape != (3, 3)
            or r.shape != (3, 3) or np.linalg.det(r) <= 0
            or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-10)):
        raise ValueError("Use full 3D constitutive tensors and a proper rotation")
    for matrix in (c, eps):
        if (not np.allclose(matrix.T, matrix, rtol=0, atol=1e-10)
                or np.linalg.eigvalsh(matrix).min() <= 0):
            raise ValueError("Stiffness and permittivity must be positive definite")
    # B maps laboratory engineering strains back to the material axes.
    # Stress transforms by the dual B.T, preserving stress:strain.
    basis = np.column_stack([
        engineering(r.T @ voigt_to_strain_tensor(x) @ r) for x in np.eye(6)
    ])
    ce = basis.T @ c @ basis
    el = r @ e @ basis
    dielectric = r @ eps @ r.T
    # D=e eta+epsilon E. Eliminating E at fixed D adds e.T epsilon^-1 e.
    cd = ce + el.T @ np.linalg.solve(epsilon_0*dielectric, el)*1e-9
    return dict(fixed_e_gpa=ce, fixed_d_gpa=cd, piezo_c_m2=el,
                permittivity_relative=dielectric)
