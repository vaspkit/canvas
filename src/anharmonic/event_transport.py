"""Linear response of small, mode-resolved three/four-phonon event lists."""

import numpy as np
from scipy.constants import Boltzmann, Planck

from canvas.core.response_fit import finite_array


def event_transport(frequencies_thz, q_fractional, velocities_m_s, events,
                    temperature_k, volume_a3, n_q, resistive_ps_inv=None):
    """Solve the symmetrized BTE from unique reversible equilibrium fluxes.

    Each event gives incoming/outgoing zero-based mode IDs (repeats count)
    and one-way equilibrium flux_ps_inv including Bose, mesh and symmetry
    factors. Do not use linewidths as fluxes. All positive modes belong
    to the same equally weighted mesh. Use for small reference grids.
    """
    f = finite_array(frequencies_thz, 1)
    q = finite_array(q_fractional, 2)
    v = finite_array(velocities_m_s, 2)
    n = len(f)
    if (q.shape != (n, 3) or v.shape != q.shape or np.min(f) <= 0
            or not 0 < volume_a3 < np.inf or not 0 < temperature_k < np.inf
            or type(n_q) is not int or n_q < 1 or not events):
        raise ValueError("Check positive modes, mesh, temperature and volume")
    if len(np.unique(np.round(q % 1, 12), axis=0)) > n_q:
        raise ValueError("More distinct wavevectors than mesh points")
    x = Planck * 1e12 * f / (Boltzmann * temperature_k)
    # s_i = sqrt(n_i(1+n_i)). For departure delta n_i / s_i,
    # L_e = flux_e outer(nu/s,nu/s) with signed multiplicities nu.
    s = np.exp(-x/2) / (-np.expm1(-x))
    if np.any(s == 0):
        raise ValueError("Mode population underflow")
    matrix = np.zeros((n, n))
    if resistive_ps_inv is not None:
        rate = finite_array(resistive_ps_inv, 1)
        if len(rate) != n or rate.min() < 0:
            raise ValueError("Require nonnegative rates per mode")
        np.fill_diagonal(matrix, rate)
    seen = set()
    for event in events:
        a, b = (event[key] for key in ("incoming", "outgoing"))
        flux = event["flux_ps_inv"]
        if (not len(a) or not len(b) or len(a)+len(b) not in (3, 4)
                or any(type(i) is not int or not 0 <= i < n for i in (*a, *b))
                or not 0 < flux < np.inf):
            raise ValueError("Invalid three- or four-phonon event")
        key = tuple(sorted((tuple(sorted(a)), tuple(sorted(b)))))
        if key in seen or key[0] == key[1]:
            raise ValueError("Duplicate, inverse or forward-only event")
        seen.add(key)
        nu = np.bincount(a, minlength=n) - np.bincount(b, minlength=n)
        dq = nu @ q
        if np.max(abs(dq-np.rint(dq))) > 1e-10 or abs(nu @ f) > 1e-9:
            raise ValueError("Momentum or frequency mismatch")
        matrix += flux * np.outer(nu/s, nu/s)
    # Project out only undriven null modes. No artificial damping.
    eig, vectors = np.linalg.eigh(matrix)
    active = eig > eig[-1]*n*np.finfo(float).eps
    drive = np.sqrt(Boltzmann) * (x*s)[:, None] * v
    projected = vectors.T @ drive
    if np.linalg.norm(projected[~active]) > 1e-10*np.linalg.norm(drive):
        raise ValueError("Undamped heat current, no finite stationary solution")
    solution = vectors[:, active] @ (projected[active]/eig[active, None])
    # ps / angstrom^3 = 1e18 s/m^3.
    k = (drive.T @ solution) * 1e18 / (n_q * volume_a3)
    return dict(conductivity_w_m_k=k, collision_ps_inv=matrix,
                nullity=int((~active).sum()), events=len(seen))
