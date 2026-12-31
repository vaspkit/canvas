"""Periodic HTST event pairs. Use diffusion.network.walk for site exclusion."""

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN


def htst_pair(path, minima_thz, saddle_thz, *, downhill_verified):
    """Classical Vineyard prefactors from THz frequencies after zero-mode removal.

    Both minima have d positive modes. The saddle has one unstable mode.
    The product ratio has units THz, converted once to inverse seconds.
    """
    minima = np.asarray(minima_thz, float)
    saddle = np.asarray(saddle_thz, float)
    if (not path.is_converged or not downhill_verified
            or len(path.find_saddles()) != 1 or path.target_pressure != 0):
        raise ValueError("Require one converged, connected zero-pressure segment")
    if (minima.shape != (2, saddle.size) or saddle.ndim != 1
            or not np.isfinite(minima).all() or not np.isfinite(saddle).all()
            or np.any(minima <= 0) or (saddle < 0).sum() != 1 or np.any(saddle == 0)):
        raise ValueError("Invalid projected endpoint or saddle frequencies")
    barriers = np.array([path.forward_barrier, path.reverse_barrier])
    if (np.any(barriers < 0) or not np.isfinite(barriers).all()
            or not np.isclose(barriers[0]-barriers[1],
                              path.energies[-1]-path.energies[0], atol=1e-10, rtol=0)):
        raise ValueError("Inconsistent barrier difference")
    log_nu = np.log(1e12)+np.log(minima).sum(1)-np.log(saddle[saddle > 0]).sum()
    return dict(barriers_ev=barriers.tolist(), log_prefactors=log_nu.tolist())


def event_graph(host, sites, edges, temperature):
    """Build the native diffusion graph with directional log rates.

    The effective site offset is -kT log(k_forward/k_reverse), including
    entropy. Reject nonconservative cycles before starting the KMC clock.
    """
    from canvas.diffusion.network import network

    kt = temperature*KB_EV_PER_KELVIN
    records, pairs = [], []
    for i, j, shift, pair in edges:
        if pair.get("temperature_k", temperature) != temperature:
            raise ValueError("Temperature mismatch in event catalog")
        a, b = pair["barriers_ev"]
        f, r = pair["log_prefactors"]
        if len(shift) != 3 or not np.isfinite([a, b, f, r]).all() or min(a, b) < 0:
            raise ValueError("Invalid event")
        # A common reference log frequency cancels from the site differences.
        common = max(f, r)
        records.append([i, j, *shift, a+kt*(common-f), b+kt*(common-r), 1.])
        pairs.append((i-1, j-1, shift, common))
    graph, _, _ = network(host, sites, dict(temperature_k=temperature, hops=records))
    offsets = {}
    for i, j, shift, common in pairs:
        offsets[i, j, *shift] = offsets[j, i, *(-np.array(shift))] = common
    return {i: [(j, shift, (rate+offsets[i, j, *shift], de))
                for j, shift, (rate, de) in links] for i, links in graph.items()}


def path_events(report, mapping, temperature):
    """Map verified multi-CI basins to (one-based site, integer cell image).

    Preserve both log rates at the requested temperature. Vibrational terms
    remain inside the effective prefactors and must not be added twice.
    """
    if report.get("status") != "verified" or not report.get("steps"):
        raise ValueError("Missing verified NEB steps")
    kt = temperature*KB_EV_PER_KELVIN
    if not np.isfinite(kt) or kt <= 0:
        raise ValueError("Invalid event temperature")
    edges = []
    for step in report["steps"]:
        if (step.get("status") != "first_order"
                or step.get("downhill", {}).get("status") != "connected"):
            raise ValueError("Need first-order saddle and both connected endpoints")
        row = [r for r in step.get("rates", []) if r["temperature_K"] == temperature]
        if len(row) != 1:
            raise ValueError("Need unique rate data at the requested temperature")
        i, origin = mapping[step["left_minimum"]]
        j, destination = mapping[step["right_minimum"]]
        delta = np.asarray(destination)-origin
        if delta.shape != (3,) or not np.issubdtype(delta.dtype, np.integer):
            raise ValueError("Cell offsets must be integer triples")
        directions = ("forward", "reverse")
        barriers = [step[d+"_eV"] for d in directions]
        logs = [row[0][d+"_log_rate"]+v/kt for d, v in zip(directions, barriers)]
        edges.append((i, j, delta.tolist(), dict(barriers_ev=barriers,
                                                 log_prefactors=logs,
                                                 temperature_k=temperature)))
    return edges


def diffusion_catalogue(host, settings):
    """Resolve a CANVAS diffusion deck into sites and reversible KMC rates.

    Use explicit hops including their integer translations. Geometrical
    proximity alone gives neither an activation energy nor a prefactor.
    """
    from canvas.diffusion.network import network
    from canvas.diffusion.pathways import site_positions
    from canvas.diffusion.schema import resolve_diffusion_params

    p = resolve_diffusion_params(settings)
    if not p["hops"] or p["reduce_paths"]:
        raise ValueError("Require an unreduced activated hop catalogue")
    sites = site_positions(host, p)
    graph, _, levels = network(host, sites, p)
    return dict(sites=sites, graph=graph, energies_ev=levels,
                temperature_k=p["temperature_k"])
