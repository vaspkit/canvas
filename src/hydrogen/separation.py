"""Reversible ideal-site work of hydrogenated interface separation."""

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, EV_PER_ANG2_TO_MJ_PER_M2
from canvas.segregation.occupancy import equilibrium

# One eV per square angstrom is 16.02176634 J/m² (exact SI).
# Use the area conversion, independent of the legacy 3D pressure constant.
J_M2 = EV_PER_ANG2_TO_MJ_PER_M2 / 1000.0


def separation_work(bulk, joined, cleaved, area_a2, temperature_k, *,
                    h_total=None, mu_ev=None):
    """Compare two equilibrium states using one common host and H reference.

    Each class gives the total energy difference E(host + H) - E(host).
    The cleaved list includes both surfaces. At fixed occupancy N the
    Helmholtz potential is Omega + mu*N. At fixed mu use Omega only.
    This reversible work is not a criterion for hydrogen embrittlement.
    """
    if ((h_total is None) == (mu_ev is None) or not 0 < area_a2 < np.inf
            or not np.isfinite(bulk["insertion_ev"])
            or joined["host"] != cleaved["host"] or bulk["host"] != joined["host"]
            or not joined["host"] or not np.isfinite([joined["dry_ev"], cleaved["dry_ev"]]).all()):
        raise ValueError("Use one ensemble, matched host and positive separation area")
    reference = bulk["insertion_ev"]
    kt = BOLTZMANN_CONSTANT_EV_K * temperature_k

    def potential(state):
        binding = reference - np.asarray(state["insertion_ev"], float)
        if binding.ndim != 1:
            raise ValueError("One H insertion energy per independent site class")
        counts = np.asarray(state["counts"])
        result = equilibrium(counts, binding, temperature_k,
                             totals=[h_total] if h_total is not None else None,
                             mu_ev=[mu_ev-reference] if mu_ev is not None else None)
        reduced = result["mu_ev"][0]
        omega = -kt*(counts @ np.logaddexp(0., (binding+reduced)/kt))
        if h_total is not None:
            omega += (reference+reduced)*h_total
        return dict(binding_ev=binding.tolist(), potential_ev=state["dry_ev"]+omega,
                    mu_ev=reduced+reference, amount=result["totals"][0],
                    fractions=result["fractions"])

    initial = potential(joined)
    final = potential(cleaved)
    return dict(joined=initial, cleaved=final,
                ensemble="fixed_content" if h_total is not None else "reservoir",
                dry_j_m2=(cleaved["dry_ev"]-joined["dry_ev"])*J_M2/area_a2,
                work_j_m2=(final["potential_ev"]-initial["potential_ev"])*J_M2/area_a2)
