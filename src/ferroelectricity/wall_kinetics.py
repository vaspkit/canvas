"""Activated switching on two matched, independently computed wall paths."""

import numpy as np
from scipy.constants import Boltzmann, electron_volt

from canvas.core.response_fit import finite_array


def wall_kinetics(clean_ev, durations_ps, temperature_k, attempt_hz, *,
                  pinned_ev=None, initial_fraction=0., fields_v_m=None,
                  clean_dipole_ea=None, pinned_dipole_ea=None):
    """Propagate the final-domain fraction through piecewise constant pulses.

    Supply paths for equivalent wall motion with the same active area and
    orientation. Each energy is per simulated cell. Dipoles (e A) are
    continuous-branch projections along the field on the same images.
    Each path has its own energy zero. This is a fixed-path two-state
    Arrhenius model, not atomistic driven MD or a new saddle search.
    """
    dt = finite_array(durations_ps, 1)
    field = np.zeros_like(dt) if fields_v_m is None else finite_array(fields_v_m, 1)
    if (not 0 < temperature_k < np.inf or not 0 < attempt_hz < np.inf
            or np.min(dt) <= 0 or field.shape != dt.shape
            or not 0 <= initial_fraction <= 1
            or (pinned_ev is None and pinned_dipole_ea is not None)):
        raise ValueError("Check temperature, attempt rate, pulses and initial state")

    def simulate(energy_ev, dipole):
        path = finite_array(energy_ev, 1)
        if len(path) < 3 or (dipole is None and field.any()):
            raise ValueError("Require interior images and dipoles under field")
        moment = np.zeros_like(path) if dipole is None else finite_array(dipole, 1)
        if path.shape != moment.shape:
            raise ValueError("One dipole per path image")
        # E in V/m times dipole in e A gives 1e-10 eV.
        h = path-path[0]-field[:, None]*(moment-moment[0])*1e-10
        peak = np.argmax(h, axis=1)
        slope = np.diff(h, axis=1)
        if (np.any(np.max(h, axis=1) <= np.maximum(h[:, 0], h[:, -1]))
                or np.any((slope > 0) & np.maximum.accumulate(slope < 0, axis=1))):
            raise ValueError("Barrierless or multistep path outside two-state model")
        barriers = h.max(axis=1, keepdims=True)-h[:, [0, -1]]
        rates = attempt_hz*np.exp(-barriers*electron_volt/(Boltzmann*temperature_k))
        fraction = [initial_fraction]
        # Exact finite-interval solution of dp/dt = k+ (1-p) - k- p.
        for (forward, reverse), duration in zip(rates, dt):
            total = forward+reverse
            if total == 0:
                raise ValueError("Both transition rates underflowed")
            advance = -np.expm1(-total*duration*1e-12)
            fraction.append(fraction[-1]+(forward/total-fraction[-1])*advance)
        return dict(barriers_ev=barriers, rates_hz=rates, fraction=fraction,
                    maximum_image=peak)

    clean = simulate(clean_ev, clean_dipole_ea)
    result = dict(times_ps=np.r_[0., dt.cumsum()], clean=clean,
                  temperature_k=temperature_k, fields_v_m=field)
    if pinned_ev is not None:
        pinned = simulate(pinned_ev, pinned_dipole_ea)
        result.update(pinned=pinned,
                      barrier_shift_ev=pinned["barriers_ev"]-clean["barriers_ev"])
    return result
