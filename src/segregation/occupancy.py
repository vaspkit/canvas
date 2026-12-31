"""Independent-site segregation with exact finite inventory constraints."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

from canvas.constants import BOLTZMANN_CONSTANT_EV_K


def validate_sites(site_counts, binding_ev, temperature_k):
    """Return site capacities and a class-by-solute table, with bulk first."""
    n = np.asarray(site_counts)
    b = np.asarray(binding_ev)
    if b.ndim == 1:
        b = b[:, None]
    if (n.ndim != 1 or not n.size or b.ndim != 2 or len(b) != len(n) or not b.size
            or n.dtype.kind not in "iuf" or b.dtype.kind not in "iuf"
            or np.any(n <= 0) or not np.isfinite(n).all() or not np.isfinite(b).all()
            or type(temperature_k) not in (int, float) or not 0 < temperature_k < np.inf):
        raise ValueError("Use positive capacities, finite binding energies and positive temperature")
    return n.astype(float), b.astype(float)


def equilibrium(site_counts, binding_ev, temperature_k, *, totals=None, mu_ev=None):
    """Competitive ideal-site occupancy, positive binding favors a site."""
    n, b = validate_sites(site_counts, binding_ev, temperature_k)
    kt = BOLTZMANN_CONSTANT_EV_K * temperature_k
    if (totals is None) == (mu_ev is None):
        raise ValueError("Specify either fixed totals or fixed chemical potentials")
    supplied = np.asarray(totals if totals is not None else mu_ev, float)
    if supplied.shape != (b.shape[1],) or not np.isfinite(supplied).all():
        raise ValueError("Require one finite value per solute")

    def occupation(log_activity):
        log_weight = b/kt + log_activity
        return softmax(np.column_stack((np.zeros(len(n)), log_weight)), axis=1)[:, 1:]

    if totals is None:
        activity = supplied/kt
    else:
        if np.any(supplied <= 0) or supplied.sum() >= n.sum():
            raise ValueError("Positive totals must leave some unoccupied sites")
        initial = np.log(supplied/(n.sum()-supplied.sum())) - b.max(0)/kt
        fit = least_squares(lambda x: (n @ occupation(x))/supplied-1, initial,
                            gtol=1.e-13, ftol=1.e-13, xtol=1.e-13)
        if not fit.success or np.max(abs(fit.fun)) > 1.e-8:
            raise RuntimeError("Could not conserve the requested solute amounts")
        activity = fit.x
    frac = occupation(activity)
    return dict(mu_ev=(activity*kt).tolist(), fractions=frac.tolist(),
                amounts=(frac*n[:, None]).tolist(), totals=(n @ frac).tolist(),
                vacant=(1-frac.sum(1)).tolist())
