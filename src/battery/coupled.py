"""Composition-resolved insertion and chemo-mechanical diagnostics."""

import numpy as np

from canvas.interface.matching import shared_matches
from canvas.phase.competition import composition_equilibrium
from canvas.soec.response import pressure_stability

from .competition import chemical_expansion, competing_profile, insertion_orbits
from .engine import insertion_profile
from .transport import transport_series


def insertion_campaign(params, host, phases, *, missing_phases, site_count,
                       permutations, relaxed=None, relax=None, transport=()):
    """Resolve every site orbit on one parent and compare competing phases.

    A Python relaxation callback receives the tuple of occupied site indices,
    including the empty parent. Alternatively supply one converged record per
    representative, with indices, energy_ev and optional volume_a3. All
    quantities are per parent cell. x counts ions in that cell. Reservoir
    energies and host mass retain the conventions of insertion_profile.
    """
    if (type(site_count) is not int or site_count < 1 or not host
            or params["working_ion"] in host or params.get("insertion_states")
            or params.get("transport_points")
            or (relaxed is None) == (relax is None)
            or (relax is not None and not callable(relax))):
        raise ValueError("Use one parent and one relaxation source only")
    lookup = {}
    for row in relaxed if relaxed is not None else ():
        key = tuple(sorted(row["indices"]))
        if key in lookup or any(type(i) is not int for i in key):
            raise ValueError("Supply unique integer site representatives")
        lookup[key] = row
    candidates, states, table = [], [], list(phases)
    for n in range(site_count + 1):
        for orbit in insertion_orbits(site_count, n, permutations):
            key = orbit["indices"]
            data = relax(key) if relax is not None else lookup.pop(key, None)
            if not data or data.get("converged") is not True:
                raise ValueError(f"Missing or unconverged relaxation for {key}")
            state = dict(x=n, energy_ev=data["energy_ev"])
            if "volume_a3" in data:
                state["volume_a3"] = data["volume_a3"]
            states.append(state)
            comp = dict(host)
            if n:
                comp[params["working_ion"]] = n
            name = f"orbit-{len(candidates)}"
            candidates.append(dict(name=name, **orbit, **state))
            table.append(dict(name=name, composition=comp, energy_ev=state["energy_ev"]))
    if lookup:
        raise ValueError("Unexpected site representatives for this parent")
    result = competing_profile(dict(params, insertion_states=states), host, table,
                               missing_phases=missing_phases)
    series = {}
    for item in transport:
        x = item["x"]
        if not 0 < x <= site_count or x in series:
            raise ValueError("Use unique positive transport loadings within the host")
        series[x] = transport_series(dict(params, transport_points=item["points"]))
    return dict(candidates=candidates, transport=series, **result)


def degradation_series(params, host, phases, states, *, electrolyte,
                       electrolyte_energy_ev, missing_phases, stress_boundary,
                       pressure_gpa, electrolyte_lattice_a, electrolyte_sheet_nm,
                       thickness_nm, tolerance, limit=1):
    """Track a fixed electrode parent plus one electrolyte formula at each x.

    Provide energies under one hydrostatic boundary, already including PV
    for nonzero pressure. Interpolate separated electrode references by the
    lever rule, without interpolating elastic constants. The two-sheet model
    assumes an uncoupled, equal biaxial stiffness K = C11 * thickness, where
    GPa nm = N/m. Atomistic adhesion energy is not included.
    """
    ion = params["working_ion"]
    if (not states or not host or ion in host or not electrolyte
            or not np.isfinite(electrolyte_energy_ev) or not 0 < thickness_nm < np.inf
            or any(not 0 < v < np.inf for v in (*host.values(), *electrolyte.values()))):
        raise ValueError("Supply a fixed host, electrolyte, reference energy and thickness")
    expansion = chemical_expansion(params, stress_boundary=stress_boundary)
    hull = insertion_profile(params)["stable_vertices"]
    grid = expansion["x"]
    rows = []
    for state in states:
        x = state["x"]
        if not grid[0] <= x <= grid[-1] or (rows and x <= rows[-1]["x"]):
            raise ValueError("Use increasing loadings within the insertion hull")
        target = dict(host)
        for k, n in electrolyte.items():
            target[k] = target.get(k, 0.) + n
        if x:
            target[ion] = target.get(ion, 0.) + x
        mix = composition_equilibrium(phases, target, missing_phases=missing_phases)
        reference = np.interp(x, grid, [p["energy_ev"] for p in hull])
        reaction = float(mix["energy_ev"] - reference - electrolyte_energy_ev)
        if reaction > 1e-8 and not missing_phases:
            raise ValueError("Phase table omits a lower separated reference")
        mechanics = pressure_stability(state["stiffness_gpa"], pressure_gpa)
        stiffness = mechanics["incremental_gpa"]
        if (not np.isclose(stiffness[0, 0], stiffness[1, 1])
                or not np.isclose(stiffness[0, 1], 0.)):
            raise ValueError("Diagonal equal in-plane stiffness required by sheet model")
        contact = None
        if mechanics["stable"]:
            contact = shared_matches(
                np.asarray(state["lattice_a"], float),
                np.asarray(electrolyte_lattice_a, float), 0.,
                limit=limit, tolerance=tolerance,
                stiffness_nm=[stiffness[0, 0]*thickness_nm, electrolyte_sheet_nm],
            )[0]
        rows.append(dict(
            x=x, phase=mix, reaction_ev=None if missing_phases else reaction,
            mechanics=mechanics, interface=contact,
            relative_volume=float(np.interp(x, grid, expansion["relative_volume"])),
        ))
    return dict(expansion=expansion, pressure_gpa=pressure_gpa, states=rows)
