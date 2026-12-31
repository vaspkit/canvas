"""Ideal-site hydrogen transport and fracture under a common stress."""

import numpy as np
from scipy.constants import Boltzmann, electron_volt

from canvas.core.response_fit import finite_array
from .separation import separation_work


def stressed_separation(bulk, joined, cleaved, saddle, stress_gpa, area_a2,
                        temperature_k, attempt_hz, *, h_total=None, mu_ev=None):
    """Shift site and saddle energies by -sigma:Omega in both ensembles.

    Tension is positive. Site volumes [site,3,3] and bulk/saddle volumes
    [3,3] are full symmetric Cartesian tensors in A^3. Dry host energies
    must already refer to the imposed stress. A single saddle connects
    bulk to the first joined site. Rates are dilute, before site blocking.
    """
    stress = finite_array(stress_gpa, 2)
    if (stress.shape != (3, 3) or not np.allclose(stress, stress.T, atol=1e-12, rtol=0)
            or not 0 < attempt_hz < np.inf or not 0 < temperature_k < np.inf
            or saddle["host"] != bulk["host"]):
        raise ValueError("Use matching host, symmetric stress and positive T, nu")

    def shift(state, rank):
        vol = finite_array(state["volume_a3"], rank+2)
        energy = np.asarray(state["insertion_ev"], float)
        if (vol.shape != energy.shape+(3, 3) or not np.isfinite(energy).all()
                or not np.allclose(vol, vol.swapaxes(-1, -2), rtol=0, atol=1e-12)):
            raise ValueError("Supply one formation volume tensor per energy")
        work = np.sum(stress*vol, axis=(-1, -2))*1e-21/electron_volt
        return dict(state, insertion_ev=energy-work)

    ref, ts = shift(bulk, 0), shift(saddle, 0)
    start, end = shift(joined, 1), shift(cleaved, 1)
    result = separation_work(ref, start, end, area_a2, temperature_k,
                             h_total=h_total, mu_ev=mu_ev)
    barriers = ts["insertion_ev"]-np.array(
        [ref["insertion_ev"], start["insertion_ev"][0]]
    )
    if barriers.min() < 0:
        raise ValueError("Stress has removed the activated barrier")
    rates = attempt_hz*np.exp(-barriers*electron_volt/(Boltzmann*temperature_k))
    return dict(result, barriers_ev=barriers, capture_hz=rates[0], escape_hz=rates[1])
