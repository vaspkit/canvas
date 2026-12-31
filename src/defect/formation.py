"""Neutral formation energies with explicit atom reservoirs."""

from collections import Counter
from math import fsum


def composition_change(host, defect):
    """Return signed numbers added to the host, with zero entries omitted."""
    change = Counter(defect.elements)
    change.subtract(host.elements)
    return {k: n for k, n in change.items() if n}


def formation_energy(perfect_ev, defect_ev, delta_atoms, chemical_potentials):
    """Return eV per defect complex. Removed atoms have negative counts."""
    missing = set(delta_atoms) - chemical_potentials.keys()
    if missing:
        raise ValueError(f"Missing chemical_potentials for {sorted(missing)}")
    exchange = fsum(n * chemical_potentials[k] for k, n in delta_atoms.items())
    return defect_ev - perfect_ev - exchange


def formation_terms(perfect_ev, fixed_ev, relaxed_ev, delta_atoms, chemical_potentials,
                    *, reference, boundary="fixed_cell", elastic_ev=0., direct_ev=None):
    """Resolve host → unrelaxed defect → fixed-cell relaxed defect → boundary.

    Both defect energies must be raw, at the reference lattice. Enter the
    elastic contribution exactly once and compare to an independent direct
    energy for the requested boundary when available.
    """
    from math import isfinite, isclose

    if not reference or boundary not in ("fixed_cell","linear_stress_release"):
        raise ValueError("Identify the host and elastic boundary.")
    if boundary == "fixed_cell" and elastic_ev != 0:
        raise ValueError("No stress-release contribution is allowed at fixed cell.")
    direct = formation_energy(perfect_ev,relaxed_ev,delta_atoms,chemical_potentials)+elastic_ev
    contributions = {k:-n*chemical_potentials[k] for k,n in delta_atoms.items()}
    fixed, relaxation = fixed_ev-perfect_ev, relaxed_ev-fixed_ev
    total = fsum([fixed,relaxation,elastic_ev,*contributions.values()])
    if not all(isfinite(x) and isclose(x,total,rel_tol=1e-12,abs_tol=1e-9)
               for x in ([direct] if direct_ev is None else [direct,direct_ev])):
        raise ValueError("Direct formation energy differs from the reconstructed sum.")
    return dict(reference=reference, boundary=boundary, perfect_ev=perfect_ev,
                unrelaxed_ev=fixed_ev, reservoir_ev=contributions, fixed_delta_ev=fixed,
                local_relaxation_ev=relaxation, elastic_ev=elastic_ev, total_ev=total,
                direct_ev=direct if direct_ev is None else direct_ev)
