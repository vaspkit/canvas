"""Compare competing phases at state-of-charge points on one fixed host."""
from itertools import combinations
import numpy as np

from canvas.phase.competition import composition_equilibrium
from .engine import insertion_profile


def insertion_orbits(site_count, occupancy, permutations):
    """Group site subsets under supplied generators acting on one parent."""
    if (type(site_count) is not int or type(occupancy) is not int
            or not 0 <= occupancy <= site_count or site_count < 1
            or any(sorted(p) != list(range(site_count)) for p in permutations)):
        raise ValueError("Require a valid occupancy and permutations on parent sites")
    seen = set()
    out = []
    for seed in combinations(range(site_count), occupancy):
        if seed in seen:
            continue
        orbit = {seed}
        stack = [seed]
        while stack:
            current = stack.pop()
            for op in permutations:
                image = tuple(sorted(op[i] for i in current))
                if image not in orbit:
                    orbit.add(image)
                    stack.append(image)
        seen.update(orbit)
        out.append(dict(indices=seed, multiplicity=len(orbit)))
    return out


def competing_profile(params, host, phases, *, missing_phases):
    """Compute interval-average equilibrium voltages on the supplied composition grid."""
    ion = params["working_ion"]
    if ion in host or not host:
        raise ValueError("Use a nonempty host without the mobile ion")
    insertion = insertion_profile(params)
    metallic = [p["energy_ev"]/p["composition"][ion] for p in phases
                if set(p["composition"]) == {ion}]
    if not metallic or not np.isclose(min(metallic), params["metal_energy_ev"], atol=1e-8, rtol=0):
        raise ValueError("Incompatible metallic energy reference")
    diagnostics, mixture = [], []
    for state in insertion["stable_vertices"]:
        x = state["x"]
        target = {**host, **({ion: x} if x else {})}
        item = composition_equilibrium(phases, target, missing_phases=missing_phases,
                                       reservoir=ion if x else None)
        if item["energy_ev"] > state["energy_ev"] + 1.e-7:
            raise ValueError("Competing phase table omits a lower supplied insertion state")
        diagnostics.append(dict(x=x, **item))
        mixture.append(dict(x=x, energy_ev=item["energy_ev"]))
    competing = None if missing_phases else insertion_profile(dict(params, insertion_states=mixture))
    return dict(insertion=insertion, composition_grid=diagnostics, equilibrium=competing)


def chemical_expansion(params, *, stress_boundary):
    """Interval changes in volume relative to a common host and stress constraint."""
    vertices = insertion_profile(params)["stable_vertices"]
    if not stress_boundary or "volume_a3" not in vertices[0]:
        raise ValueError("Require a common stress boundary and volumes per host")
    x = np.array([p["x"] for p in vertices])
    v = np.array([p["volume_a3"] for p in vertices])
    return dict(stress_boundary=stress_boundary, x=x.tolist(),
                relative_volume=(v/v[0]-1).tolist(),
                volume_coefficient=(np.diff(v)/np.diff(x)/v[0]).tolist())
