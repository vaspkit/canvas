"""Two-box trajectory interpretation. Units: eV, Å, K and GPa."""

import numpy as np
from scipy.special import logsumexp

from canvas.constants import KB_EV_PER_KELVIN
from canvas.core.structure import Structure


def box_structure(frame):
    """Reconstruct a physical box from an archived frame, including labels."""
    if not frame["elements"]:
        return None
    s = Structure(frame["cell"], frame["elements"], frame["fractional"],
                  coords_are_cartesian=False, pbc=[True]*3, backend="native")
    s.add_site_property("workflow_atom_id", np.asarray(frame["atom_ids"]))
    return s


def coexistence(frames, potential, temperature_k, *, seed, trials=8):
    """Compare density-sorted monatomic phases, retaining labelled raw data.

    P = NkT/V - Tr(stress)/3 uses tensile-positive configurational stress.
    For fluctuating N,V the test-particle estimator averages the product
    V/(N+1) exp(-delta U/kT). A common reference volume of 1 Å³ cancels
    in the returned chemical-potential difference. Insufficient exchange,
    phase separation or insertion overlap invalidates a coexistence claim.
    """
    kt = temperature_k*KB_EV_PER_KELVIN
    if seed is None or type(trials) is not int or trials < 1 or not 0 < kt < np.inf:
        raise ValueError("Require finite temperature, test particle count and seed")
    rng = np.random.default_rng(seed)
    rows = []
    species = None
    for pair in frames:
        if len(pair) != 2 or any(b["centers"] != len(b["elements"]) for b in pair):
            raise ValueError("Require two monatomic boxes")
        names = set(pair[0]["elements"]+pair[1]["elements"])
        if len(names) != 1 or (species is not None and species not in names):
            raise ValueError("Expected a single fixed species")
        species = names.pop()
        row = []
        for b in pair:
            s = box_structure(b)
            cell = np.asarray(b["cell"])
            v = abs(np.linalg.det(cell))
            n = len(b["elements"])
            if not 0 < v < np.inf:
                raise ValueError("Invalid box volume")
            if s is None:
                energy, pressure = 0., 0.
            else:
                energy, _, stress = potential.compute(s)
                if np.shape(stress) != (3, 3):
                    raise ValueError("Need Cartesian configurational stress")
                pressure = n*kt/v-np.trace(stress)/3
            weights = []
            for pos in rng.random((trials, 3)):
                trial = Structure(cell, [species]*(n+1), [*b["fractional"], pos],
                                  coords_are_cartesian=False, pbc=[True]*3,
                                  backend="native")
                weights.append((energy-potential.compute(trial)[0])/kt)
            logw = logsumexp(weights)-np.log(trials)+np.log(v/(n+1))
            row.append((n/v, pressure*160.2176634, logw))
        rows.append(sorted(row, key=lambda x: x[0]))
    values = np.asarray(rows)
    if not rows or not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite test-particle data")
    density, pressure, logs = values.transpose(2, 0, 1)
    mu = -kt*(logsumexp(logs, axis=0)-np.log(len(logs)))
    ess = np.exp(2*logsumexp(logs, axis=0)-logsumexp(2*logs, axis=0))
    return dict(density_a3_inv=density, pressure_gpa=pressure,
                delta_pressure_gpa=np.diff(pressure.mean(axis=0)).item(),
                delta_mu_ev=mu[1]-mu[0], insertion_ess_frames=ess)
