"""Periodic hopping catalogue and kinetic Monte Carlo entry point."""

from canvas.io.checkpoint import atomic_dump_json, calculation_identity

from .network import describe, network, periodic_components, walk
from .pathways import catalogue, path_orbits, site_positions
from .schema import resolve_diffusion_params


def run_diffusion(host, params):
    """Enumerate geometric hops or simulate a user-supplied activated network."""
    p = resolve_diffusion_params(params)
    if p["charge_e"] and sum(host.pbc) < 2:
        raise ValueError("Conductivity requires a periodic plane or bulk")
    if p["effective_thickness_angstrom"] and sum(host.pbc) != 2:
        raise ValueError("Effective layer thickness requires two periodic axes")
    sites = site_positions(host, p)
    data = dict(sites=sites.tolist(), lattice_A=host.lattice.tolist())
    if p["hops"] and p["reduce_paths"]:
        raise ValueError("reduce_paths applies only to geometric catalogues")
    if p["hops"]:
        graph, component, levels = network(host, sites, p)
        data.update(describe(host, sites, levels, p))
        data.update(component=component, components=[component], energies_eV=levels, hops=p["hops"],
                    occupied=p["occupied"], temperature_K=p["temperature_k"])
        if p["master_equation"]:
            from .network import dilute_master_equation

            weights = [node["tracer_probability"] for node in data["nodes"]]
            data["master_equation"] = dilute_master_equation(host, sites, graph, weights)
        if p["kmc_steps"]:
            # Thickness only converts output units. Retain legacy event identities.
            kinetic = {k: v for k, v in p.items() if k not in ("effective_thickness_angstrom", "master_equation")}
            identity = calculation_identity([host], None, kinetic, "diffusion")
            data["events"] = walk(host, sites, graph, p, identity)
            if p["lags_s"]:
                from .transport import host_transport

                data["transport"] = host_transport(host, data["events"], p)
    else:
        data["paths"] = list(catalogue(host, sites, p["search_radius"]))
        data["components"] = periodic_components(len(sites), data["paths"], host.lattice)
        if p["reduce_paths"]:
            data["orbits"] = path_orbits(host, sites, data["paths"], p["symmetry_prec"])
            for orbit, members in enumerate(data["orbits"], 1):
                for k in members:
                    data["paths"][k-1].update(orbit_id=orbit, degeneracy=len(members))
    atomic_dump_json(data, p["output_prefix"]+"_network.json")
    if p["auto_plot"] and "transport" in data:
        from .plotter import plot_transport

        plot_transport(data["transport"], p["output_prefix"])
    return data
