"""Data-only analyses of labelled events, transport and material histories."""

from canvas.akmc.rates import basin_escape, observed_rate_coverage
from canvas.atomistic.driving import pulling_work, window_coverage
from canvas.battery.coupled import degradation_series, insertion_campaign
from canvas.core.structure import Structure
from canvas.defect.elastic import stress_release_formation
from canvas.defect.thermodynamics import charged_levels, defect_chemistry, vacancy_series
from canvas.diffusion.network import (
    describe,
    dilute_master_equation,
    network,
    periodic_components,
)
from canvas.diffusion.transport import directional_transport, kmc_channels
from canvas.dimer.engine import compare_searches
from canvas.free_energy.ring_polymer import isotope_fractionation
from canvas.free_energy.solid import ordered_crystal
from canvas.free_energy.work import compare_switching, switching_work
from canvas.local_structure.populations import track_groups
from canvas.mc.growth import chain_ensemble
from canvas.mc.order import chemical_order
from canvas.md.diffusion import fit_size_dependence
from canvas.md.events import displacement_bounds, hugoniot, plastic_order
from canvas.md.thermal_protocols import (
    friction_size_series,
    spatial_heat_balance,
    glass_intersection,
    heat_balance,
    kinetic_friction,
    relaxation_time_fit,
    wall_mobility,
)
from canvas.md.transport import compute_arrhenius_analysis, hopping_channels
from canvas.neb.kinetics import activation_volume, verify_reverse_event
from canvas.phase.ternary import ternary_solution
from canvas.surface.thermodynamics import wetting_series
from canvas.tensile.cyclic import fatigue_series, loading_response


def tracer_network(lattice_a, elements, fractional, pbc, hops, temperature_k):
    """Solve an explicit reversible single-tracer network without a KMC run."""
    host = Structure(lattice_a, elements, fractional, pbc=pbc)
    sites = host.frac_coords
    params = dict(hops=hops, temperature_k=temperature_k)
    graph, component, levels = network(host, sites, params)
    detail = describe(host, sites, levels, params)
    weights = [node["tracer_probability"] for node in detail["nodes"]]
    solution = dilute_master_equation(host, sites, graph, weights)
    return dict(component=component, **detail, **solution)


TOOLS = {fn.__name__: fn for fn in (
    degradation_series, insertion_campaign, ternary_solution,
    activation_volume, basin_escape, chain_ensemble, charged_levels, chemical_order,
    compare_searches, compare_switching, compute_arrhenius_analysis, defect_chemistry,
    directional_transport, displacement_bounds, fit_size_dependence, glass_intersection,
    friction_size_series, spatial_heat_balance,
    heat_balance, hopping_channels, hugoniot, isotope_fractionation, kinetic_friction,
    kmc_channels, observed_rate_coverage, ordered_crystal, periodic_components,
    plastic_order, pulling_work, relaxation_time_fit, stress_release_formation,
    switching_work, tracer_network, track_groups, verify_reverse_event, wall_mobility,
    vacancy_series, window_coverage, wetting_series, fatigue_series, loading_response,
)}
