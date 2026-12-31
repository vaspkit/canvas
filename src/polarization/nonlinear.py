"""Branch-aligned quasistatic nonlinear response."""

import numpy as np
from scipy.constants import epsilon_0

from canvas.core.response_fit import finite_array, quadratic
from canvas.ferroelectricity.material import electrostriction


def nonlinear_dielectric(field_v_m, polarization_c_m2, mechanical_boundary, *,
                         relaxed_strain=None):
    """Recover P=P0+eps0*(chi1 E + chi2:EE) at imposed E.

    One row per field, on a continuous polarization branch at a fixed
    temperature. chi2 is symmetric in its two input indices. This is a
    static fit, not a frequency-dependent optical susceptibility.
    """
    field = finite_array(field_v_m, 2)
    pol = finite_array(polarization_c_m2, 2)
    if (pol.shape != field.shape or pol.shape[1] != 3
            or mechanical_boundary not in ("clamped", "free")):
        raise ValueError("Require matched Cartesian vectors and a known boundary")
    if not np.any(np.all(field == 0, axis=1)):
        raise ValueError("Include a zero-field reference")
    linear, second, rms = quadratic(field, pol.T)
    result = dict(electrical_boundary="fixed_E", mechanical_boundary=mechanical_boundary,
                  permittivity_relative=np.eye(3)+linear/epsilon_0,
                  chi2_m_v=second/(2*epsilon_0), rms_c_m2=rms)
    if relaxed_strain is not None:
        if mechanical_boundary != "free":
            raise ValueError("Electrostriction requires stress-free strains")
        result["electrostriction"] = electrostriction(pol, relaxed_strain)
    return result
