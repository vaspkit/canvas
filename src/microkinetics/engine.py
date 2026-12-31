"""Reversible elementary exchange of one class of occupied and vacant sites."""
import numpy as np
from scipy.integrate import solve_ivp

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.io.plot_runtime import automatic_plot
from canvas.workflow.artifacts import atomic_write
from .schema import resolve_microkinetics_params


def validate(p):
    species = p["mk_species"]
    stoich, rates, y, times = [np.asarray(p["mk_"+k]) for k in ("stoich","rates_s","initial","times_s")]
    if (len(species) < 2 or len(set(species)) != len(species)
            or not all(isinstance(s, str) and s.strip() for s in species)
            or stoich.ndim != 2 or not len(stoich) or stoich.shape[1] != len(species)
            or stoich.dtype.kind not in "iu" or np.any(stoich.sum(1)) or np.any(~stoich.any(1))):
        raise ValueError("Give integer, site-conserving stoichiometry including vacancies.")
    if (any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in [rates,y,times])
            or rates.shape != (len(stoich),2) or rates.min() <= 0 or y.shape != (len(species),)
            or y.min() < 0 or abs(y.sum()-1) > 1e-10 or times.ndim != 1 or len(times) < 2
            or times[0] != 0 or min(np.diff(times)) <= 0):
        raise ValueError("Supply positive paired rates, normalized fractions and times starting at zero.")
    t, bounds = p["mk_temperature_k"], p["mk_valid_k"]
    if (not isinstance(t,(int,float)) or len(bounds) != 2 or not 0 < bounds[0] <= t <= bounds[1] < np.inf
            or any(not isinstance(v,str) or not v.strip() for v in (p["mk_source"],p["mk_standard_state"]))):
        raise ValueError("Supply the rate source, valid temperature interval and reservoir standard state.")


def integrate(species, stoich, rates_s, initial, times_s, temperature_k, valid_k, source, standard_state):
    """Transient site fractions and paired fluxes at imposed reservoir activities."""
    validate({"mk_"+k: v for k,v in locals().items()})
    s, rates = np.asarray(stoich), np.asarray(rates_s, float)
    reactants, products = np.maximum(-s,0), np.maximum(s,0)

    def flux(y, k):
        return np.prod(y**reactants,1)*k[:,0], np.prod(y**products,1)*k[:,1]

    def solve(k, times):
        def rhs(t, y):
            f, r = flux(y, k)
            return (f-r) @ s
        sol = solve_ivp(rhs, (0,times[-1]), initial, t_eval=times, method="BDF",
                        rtol=1e-10, atol=1e-12)
        if not sol.success or sol.y.min() < -1e-9 or np.max(abs(sol.y.sum(0)-1)) > 1e-9:
            raise ValueError("Integration failed or left the site simplex.")
        return sol.y.T

    trajectory = solve(rates, times_s)
    rates_forward, rates_reverse = np.array([flux(y, rates) for y in trajectory]).transpose(1,0,2)
    # Vary both directions together to preserve each equilibrium constant.
    delta = 1e-4
    sensitivities = []
    for i in range(len(rates)):
        values = []
        for sign in (-1,1):
            modified = rates.copy()
            modified[i] *= np.exp(sign*delta)
            f, r = flux(solve(modified, [times_s[-1]])[-1], modified)
            values.append(f-r)
        sensitivities.append(((values[1]-values[0])/(2*delta)).tolist())
    # Rates include the specified reservoir activities. For a reversible
    # step at fixed T, k+/k- = exp(-dG_eff/kBT). The inferred driving force
    # is conditional on those activities, not a standard formation energy.
    delta_g = -BOLTZMANN_CONSTANT_EV_K*temperature_k*(
        np.log(rates[:, 0])-np.log(rates[:, 1])
    )
    return dict(species=species, times_s=times_s, site_fractions=trajectory.tolist(),
                rates_s=rates.tolist(), valid_k=list(valid_k), stoich=s.tolist(),
                effective_delta_g_ev=delta_g.tolist(),
                forward_s=rates_forward.tolist(), reverse_s=rates_reverse.tolist(),
                net_s=(rates_forward-rates_reverse).tolist(), final_flux_log_sensitivities_s=sensitivities,
                temperature_k=temperature_k, source=source, standard_state=standard_state)


def run_microkinetics(params):
    p = resolve_microkinetics_params(params)
    data = integrate(**{k[3:]:v for k,v in p.items() if k.startswith("mk_")})
    atomic_write(f"{p['output_prefix']}_microkinetics.json", data)
    if automatic_plot(params):
        from .plotter import plot_microkinetics

        plot_microkinetics(data, **params)
    return data
