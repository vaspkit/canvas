"""Stoichiometric reaction networks on user-provided thermochemical tables."""
from itertools import product

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from .competition import precursor_routes


def reaction_chains(target, precursors, *, temperature_k, intermediates=(),
                    byproducts=(), pressures_bar=None, max_routes=1000):
    """Enumerate acyclic balances per target formula unit at a prescribed T.

    Gibbs tables map T [K] to Gibbs free energy [eV/formula] at 1 bar.
    Gas chemical potentials include k_B T ln(p/1 bar). Missing gas data
    invalidate that Gibbs comparison only. Intermediates must be supplied
    in synthesis order. A positive coefficient consumes a precursor.
    Routes describe thermodynamic balances, never rates or yields.
    """
    gases = pressures_bar or {}
    all_entries = [*precursors, *intermediates, *byproducts, target]
    names = [p["name"] for p in all_entries]
    if (not 0 < temperature_k < np.inf or not precursors
            or len(set(names)) != len(names) or type(max_routes) is not int
            or max_routes < 1):
        raise ValueError("Require unique names, precursors, positive temperature and limit")
    if set(gases)-{p["name"] for p in all_entries if p.get("gas", False)}:
        raise ValueError("Partial pressures require named gas phases")

    def thermo(item):
        g = item.get("gibbs_ev")
        if "gibbs_table" in item:
            table = np.asarray(item["gibbs_table"], float)
            if (table.ndim != 2 or table.shape[1] != 2 or not len(table)
                    or not np.isfinite(table).all() or np.any(np.diff(table[:, 0]) <= 0)
                    or not 0 < table[0, 0] <= temperature_k <= table[-1, 0]):
                raise ValueError("Require ordered positive T, G rows bracketing temperature")
            g = float(np.interp(temperature_k, *table.T))
        if item.get("gas", False):
            pressure = gases.get(item["name"])
            if pressure is None:
                g = None
            elif not 0 < pressure < np.inf:
                raise ValueError("Use positive finite gas partial pressures in bar")
            elif g is not None:
                g += BOLTZMANN_CONSTANT_EV_K*temperature_k*np.log(pressure)
        for value in (g, item.get("enthalpy_ev")):
            if value is not None and not np.isfinite(value):
                raise ValueError("Energies must be finite or missing")
        return dict(item, gibbs_ev=g)

    phases = {p["name"]: thermo(p) for p in all_entries}
    available = [phases[p["name"]] for p in precursors]
    gas = [phases[p["name"]] for p in byproducts]
    networks = {}
    for product_phase in [*intermediates, target]:
        name = product_phase["name"]
        chains = []
        for route in precursor_routes(phases[name], available, byproducts=gas):
            stoich = route["reactants_positive"]
            via = {key: networks[key] for key in stoich if key in networks}
            for paths in product(*via.values()):
                if len(chains) >= max_routes:
                    raise ValueError("Balanced routes exceed max_routes")
                steps = {name: 1.}
                for key, path in zip(via, paths):
                    for dest, amount in path["steps"].items():
                        steps[dest] = steps.get(dest, 0.)+stoich[key]*amount
                # Expand intermediate balances into one net reaction.
                net = dict(stoich)
                for key, path in zip(via, paths):
                    count = net.pop(key)
                    for species, amount in path["reactants_positive"].items():
                        net[species] = net.get(species, 0.)+count*amount

                def delta(field):
                    if any(phases[k].get(field) is None for k in [name, *net]):
                        return None
                    return float(phases[name][field]-sum(
                        amount*phases[key][field] for key, amount in net.items()))

                dg = delta("gibbs_ev")
                chains.append(dict(
                    steps=steps, reactants_positive=net,
                    enthalpy_ev_formula=delta("enthalpy_ev"),
                    gibbs_ev_formula=dg,
                    gibbs_kj_mol=None if dg is None else 96.48533212331*dg,
                    final_step_ev_formula=route["delta_ev_formula"],
                ))
        networks[name] = chains
        available.append(phases[name])
    routes = sorted(chains, key=lambda r: (r["gibbs_ev_formula"] is None,
                                           r["gibbs_ev_formula"] or 0.))
    return dict(temperature_k=temperature_k, product=name, routes=routes,
                comparable=sum(r["gibbs_ev_formula"] is not None for r in routes))
