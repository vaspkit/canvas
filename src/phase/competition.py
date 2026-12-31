"""Fixed-temperature equilibrium on an explicit table of competing phases."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog

from .schema import resolve_phase_params


def composition_equilibrium(phases, target, *, missing_phases, reservoir=None):
    """Balance arbitrary continuous target amounts and bound one chemical potential."""
    resolve_phase_params(dict(phases=phases))
    elements = sorted(set().union(*(p["composition"] for p in phases)))
    if (not target or set(target)-set(elements)
            or any(not 0 < x < np.inf for x in target.values())
            or (reservoir is not None and reservoir not in target)):
        raise ValueError("Supply positive covered target amounts and a constituent reservoir")
    b = np.array([target.get(e, 0.) for e in elements])
    a = np.array([[p["composition"].get(e, 0) for p in phases] for e in elements])
    g = np.array([p["energy_ev"] for p in phases])
    fit = linprog(g, A_eq=a, b_eq=b, method="highs")
    if not fit.success or not np.allclose(a @ fit.x, b, rtol=0., atol=1.e-8):
        raise ValueError("No balanced competitor mixture at the target")
    amounts = {p["name"]: float(x) for p, x in zip(phases, fit.x) if x > 1.e-10}
    fractions = {p["name"]: float(x) for p, x in zip(phases, fit.x*a.sum(0)/b.sum())
                 if x > 1.e-10}
    result = dict(energy_ev=float(fit.fun), formula_units=amounts, atom_fractions=fractions,
                  missing_phases=list(missing_phases), mu_range_ev=None)
    if reservoir is not None and not result["missing_phases"]:
        objective = np.eye(len(b))[elements.index(reservoir)]
        interval = []
        for sign in (1, -1):
            dual = linprog(sign*objective, A_ub=a.T, b_ub=g, A_eq=b[None, :],
                           b_eq=[fit.fun], bounds=(None, None), method="highs")
            if not dual.success:
                raise ValueError("Chemical potential range is not bounded")
            interval.append(float(sign*dual.fun))
        result["mu_range_ev"] = interval
    return result


def precursor_routes(target, precursors, *, byproducts=()):
    """Enumerate minimal independent balances per formula unit of target."""
    entries = [*precursors, *byproducts]
    elements = sorted(set().union(*(r["composition"] for r in [target, *entries])))
    if (len(set(p["name"] for p in entries)) != len(entries)
            or any(not c["composition"] or any(not 0 < x < np.inf for x in c["composition"].values())
                   for c in [target, *entries])):
        raise ValueError("Provide named phases with positive formula counts")

    def vector(row):
        return np.array([row["composition"].get(e, 0.) for e in elements])

    rhs = vector(target)
    routes = []
    for count in range(1, min(len(elements), len(entries))+1):
        for subset in combinations(range(len(entries)), count):
            a = np.array([vector(entries[i])*(1 if i < len(precursors) else -1)
                          for i in subset]).T
            values, _, rank, _ = np.linalg.lstsq(a, rhs, rcond=None)
            if (rank != count or np.min(values) < 1.e-9
                    or not np.allclose(a @ values, rhs, atol=1.e-9, rtol=0.)):
                continue
            coef = {entries[i]["name"]: float(v if i < len(precursors) else -v)
                    for i, v in zip(subset, values)}
            delta = None
            if all(r.get("gibbs_ev") is not None for r in [target, *(entries[i] for i in subset)]):
                delta = target["gibbs_ev"] - sum(coef[entries[i]["name"]]*entries[i]["gibbs_ev"]
                                                for i in subset)
                if not np.isfinite(delta):
                    raise ValueError("Gibbs energies must be finite or missing")
            routes.append(dict(reactants_positive=coef, delta_ev_formula=delta))
    return sorted(routes, key=lambda x: (x["delta_ev_formula"] is None, x["delta_ev_formula"]))
