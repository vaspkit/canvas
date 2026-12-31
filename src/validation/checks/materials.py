"""Observable checks for materials. Inputs and outputs are JSON data."""

from collections import Counter
from math import comb

import numpy as np
from numpy import asarray as arr
from scipy.constants import Avogadro, elementary_charge

from .pair import lj_energy
from .registry import contract, discrete, identity, reduction


@reduction(
    "adsorption_ev", "eV/molecule", "Energy relative to clean surface and isolated gas"
)
def adsorption_states(p, r):
    return [x["adsorption_ev"] for x in r["states"]], [
        (x["energy_ev"] - p["clean_ev"]) / x["count"] - p["gas_ev"] for x in p["states"]
    ]


@reduction(
    "intercepts_ev",
    "eV",
    "Formation intercept with charge alignment and image correction",
)
def charged_levels(p, r):
    return r["intercepts_ev"], [
        x["base_ev"]
        + (
            x["charge"] * (p["vbm_ev"] + x["alignment_ev"]) + x["image_ev"]
            if x["charge"]
            else 0
        )
        for x in p["states"]
    ]


@reduction("relative_volume", "1", "Fractional volume change from the lowest loading")
def chemical_expansion(p, r):
    vol = arr(
        [
            s["volume_a3"]
            for s in sorted(p["params"]["insertion_states"], key=lambda x: x["x"])
        ]
    )
    return r["relative_volume"], (vol - vol[0]) / vol[0]


@reduction("antisite_fraction", "1", "Fraction of mismatched species at assigned sites")
def chemical_order(p, r):
    return r["antisite_fraction"], np.mean(arr(p["expected"]) != arr(p["actual"]))


@identity(
    "energy_ev", "eV/atom", "Phase energies weighted by equilibrium formula units"
)
def composition_equilibrium(p, r):
    return r["energy_ev"], sum(
        x["energy_ev"] * r["formula_units"].get(x["name"], 0) for x in p["phases"]
    )


@identity("area_fraction", "1", "Total exposed area fraction of a closed shape")
def conditional_shape(p, r):
    return sum(x["area_fraction"] for x in r["families"]), 1


@reduction(
    "angle_deg", "degree", "Intersect least-squares circle with the surface plane"
)
def contact_angle(p, r):
    z = arr(p["height_a"]) - p["surface_z_a"]
    keep = z >= p["exclude_a"]
    m, c = np.polyfit(z[keep], (arr(p["radius_a"]) ** 2 + z**2)[keep], 1)
    return r["angle_deg"], np.degrees(np.arccos(-m / 2 / np.sqrt(c + (m / 2) ** 2)))


@discrete("occupation", "count", "Number of second-species atoms on active sites")
def decorate_sqs(p, r):
    active = p.get("active")
    el = r["structure"]["elements"]
    return sum(
        el[i] == p["species"][1]
        for i in (active if active is not None else range(len(el)))
    ), p["count"]


@identity(
    "charge_terms", "cm^-3", "Signed defect concentrations from integer charge states"
)
def defect_chemistry(p, r):
    return [x["signed_charges_cm3"] for x in r], arr(
        [x["concentrations_cm3"] for x in r]
    ) * [d["charge"] for d in p["defects"]]


@discrete(
    "cycle_counts", "sites", "Set differences and intersection at consecutive cycles"
)
def defect_cycles(p, r):
    sets = list(map(set, p["defect_ids"]))
    return [
        [x[k] for k in ("appeared", "disappeared", "persistent")] for x in r["rows"]
    ], [[len(b - a), len(a - b), len(a & b)] for a, b in zip(sets, sets[1:])]


@reduction(
    "relative_volume", "1", "Isolate chemical expansion on the insertion sequence"
)
def degradation_series(p, r):
    return chemical_expansion(p, r["expansion"])


@contract(
    "parent_mapping", "exact", "Child mapping restores stable parent atom identifiers"
)
def edit_sites(p, r):
    m = r["mapping"]
    return int(
        [m["parent_atom_ids"][i] for i in m["parent_indices"]] == m["child_atom_ids"]
    ), 1


@identity(
    "energy_ev", "eV", "Explicit lattice-image LJ energy at the reported film geometry"
)
def epitaxial_lj(p, r):
    return r["energy_ev"], lj_energy(r["structure"], p["lj"])


@reduction(
    "excess_fraction", "1", "Independent sample mean change in defect count per site"
)
def fatigue_series(p, r):
    sizes = sorted({s["size"] for s in p["samples"]})

    def excess(n):
        counts = arr(
            [list(map(len, s["defect_ids"])) for s in p["samples"] if s["size"] == n]
        )
        return (counts[:, 1:] - counts[:, 0, None]).mean(0) / n

    return [x["excess_fraction"] for x in r], [excess(n) for n in sizes]


@reduction(
    "crossover_k",
    "K",
    "Intersection of independently regressed low and high temperature lines",
)
def glass_intersection(p, r):
    t = arr(p["temperature_k"])

    def fit(interval):
        keep = (t >= interval[0]) & (t <= interval[1])
        return np.polyfit(t[keep], arr(p["observable"])[keep], 1)

    m, b = fit(p["low_range"]) - fit(p["high_range"])
    return r["crossover_k"], -b / m


@reduction("projected_area_a2", "angstrom^2", "Spherical contact disk from cap height")
def indentation(p, r):
    h = arr(p["depth_a"])
    return r["projected_area_a2"], np.pi * h * (2 * p["radius_a"] - h)


@discrete(
    "orbit_coverage",
    "configurations",
    "Sum orbit sizes at each loading against the binomial coefficient",
)
def insertion_campaign(p, r):
    counts = Counter()
    for x in r["candidates"]:
        counts[len(x["indices"])] += x["multiplicity"]
    return list(counts.values()), [comb(p["site_count"], n) for n in counts]


@discrete("orbit_coverage", "configurations", "Sum of occupancy multiplicities")
def insertion_orbits(p, r):
    return sum(x["multiplicity"] for x in r), comb(p["site_count"], p["occupancy"])


@identity("total_energy", "eV", "Sum real, reciprocal, self and short-range energies")
def ionic_terms(p, r):
    return r["total"]["energy_ev"], sum(
        x["energy_ev"] for x in r["components"].values()
    )


@identity(
    "pressure_residual_gpa",
    "GPa",
    "Pressure from energy derivative minus input pressure",
)
def joint_pressure(p, r):
    q = r["residuals"]
    return q["pressure_residual_gpa"], arr(q["energy_derivative_pressure_gpa"]) - p[
        "pressure_gpa"
    ]


@reduction("binding_ev_a2", "eV/angstrom^2", "Energy excess divided by in-plane area")
def layer_registry(p, r):
    a, b = p["initial"]["lattice_a"][:2]
    return r["binding_ev_a2"], (
        p["bilayer_ev"] - sum(p["isolated_ev"])
    ) / np.linalg.norm(np.cross(a, b))


@reduction(
    "distance_a",
    "angstrom",
    "Arc length of the fractional shift path in the supplied lattice",
)
def loaded_paths(p, r):
    dist = np.linalg.norm(np.diff(p["path"], axis=0) @ p["lattice"], axis=1)
    return [x["distance_a"] for x in r], [np.r_[0, np.cumsum(dist)]] * len(
        p["pressures_gpa"]
    )


@identity(
    "rotated_vectors",
    "field unit",
    "Parent vectors selected by the reported map then rigidly rotated",
)
def map_sites(p, r):
    keys = [k for k, f in p["fields"].items() if f["kind"] == "vector"]
    return [r["fields"][k] for k in keys], [
        arr(p["fields"][k]["values"])[r["mapping"]["parent_indices"]]
        @ arr(p["rotation"]).T
        for k in keys
    ]


@identity("reduced_hz", "Hz", "Master-curve frequency times horizontal shift factor")
def master_curve(p, r):
    data = {x["temperature_k"]: x for x in p["spectra"]}
    return [x["reduced_hz"] for x in r["curves"]], [
        arr(data[x["temperature_k"]]["frequency_hz"]) * x["shift_factor"]
        for x in r["curves"]
    ]


@identity(
    "free_energy_ev_atom", "eV/atom", "Total absolute crystal free energy per atom"
)
def ordered_crystal(p, r):
    return r["free_energy_ev_atom"], r["absolute_free_energy_ev"] / len(p["elements"])


@reduction("weights", "1", "Input orientation weights divided by their sum")
def orientation_texture(p, r):
    return r["weights"], arr(p["weights"]) / sum(p["weights"])


@reduction(
    "distance_a", "angstrom", "Arc length of the in-plane path in Cartesian coordinates"
)
def path_resistance(p, r):
    return r["distance_a"], np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(p["path"], axis=0) @ p["lattice"], axis=1))
    ]


@discrete(
    "connected_components",
    "exact",
    "Connected component partition ignoring lattice translations",
)
def periodic_components(p, r):
    groups = [{i + 1} for i in range(p["site_count"])]
    for edge in p["paths"]:
        touching = [s for s in groups if s.intersection([edge["start"], edge["end"]])]
        groups = [s for s in groups if s not in touching] + [set.union(*touching)]
    return int(
        sorted(sorted(x["sites"]) for x in r) == sorted(sorted(s) for s in groups)
    ), 1


@discrete(
    "equilibrium_indices",
    "exact",
    "Global energy minimum belongs to the reported equilibrium set",
)
def phase_candidates(p, r):
    return int(int(np.argmin(r["energy_j_m3"])) in r["equilibrium_indices"]), 1


@identity("void_fraction", "1", "Fraction of grid points with positive probe clearance")
def pore_grid(p, r):
    return r["void_fraction"], np.mean(arr(r["clearance_a"]) > 0)


@identity(
    "delta_ev_formula",
    "eV/formula",
    "Product energy minus stoichiometric reactant energies",
)
def precursor_routes(p, r):
    energy = {x["name"]: x["gibbs_ev"] for x in p["precursors"]}
    return [x["delta_ev_formula"] for x in r], [
        p["target"]["gibbs_ev"]
        - sum(energy[k] * v for k, v in x["reactants_positive"].items())
        for x in r
    ]


@identity(
    "gibbs_kj_mol", "kJ/mol", "Convert eV per formula unit using the molar charge"
)
def reaction_chains(p, r):
    rows = [x for x in r["routes"] if x["gibbs_ev_formula"] is not None]
    return [x["gibbs_kj_mol"] for x in rows], [
        x["gibbs_ev_formula"] * elementary_charge * Avogadro / 1000 for x in rows
    ]


@identity("energy_ev", "eV", "Independent shifted LJ image sum after core relaxation")
def relax_core_lj(p, r):
    s = p["structure"].copy()
    s["fractional"] = arr(r["positions_a"]) @ np.linalg.inv(s["lattice_a"])
    return r["energy_ev"], lj_energy(s, p["lj"])


@identity("delta_ev", "eV", "Registry Fourier energy change plus elastic link penalty")
def relax_registry(p, r):
    def energy(x):
        phase = arr(x) @ arr(p["wavevectors_inv_a"]).T
        return np.sum(np.cos(phase) * p["cosine_ev"] + np.sin(phase) * p["sine_ev"])

    u = arr(r["displacement_a"])
    spring = sum(
        (u[i] - u[j]) @ k @ (u[i] - u[j]) / 2
        for (i, j), k in zip(p["links"], p["stiffness_ev_a2"])
    )
    return r["delta_ev"], energy(p["registry_a"] + u) - energy(p["registry_a"]) + spring


@identity(
    "max_error_mj_m2",
    "mJ/m^2",
    "Maximum absolute interpolation error of each referenced path",
)
def saddle_graph(p, r):
    def error(i):
        x = p["paths"][i]
        return max(abs(arr(x["direct_mj_m2"]) - x["interpolated_mj_m2"]))

    return [x["max_error_mj_m2"] for x in r], [error(x["path"]) for x in r]


@identity("work_j_m2", "J/m^2", "Cleaved minus joined potential per area")
def separation_work(p, r):
    return r["work_j_m2"], (
        r["cleaved"]["potential_ev"] - r["joined"]["potential_ev"]
    ) * elementary_charge * 1e20 / p["area_a2"]


@identity("area_a2", "angstrom^2", "Absolute determinant of each matched in-plane cell")
def shared_matches(p, r):
    return [x["area_a2"] for x in r], abs(np.linalg.det([x["common"] for x in r]))


@identity(
    "conserved_amount", "sites", "Sum site occupancies weighted by each site capacity"
)
def site_equilibrium(p, r):
    return arr(p["site_counts"]) @ arr(r["fractions"]), p["totals"]


@reduction("dipole_ev", "eV", "Host minus defect stress in eV/angstrom^3 times volume")
def stress_release_formation(p, r):
    return r["dipole_ev"], (arr(p["host_stress"]) - p["defect_stress"]) * p["volume_a3"]


@identity(
    "work_j_m2", "J/m^2", "Stressed potential difference divided by interface area"
)
def stressed_separation(p, r):
    return separation_work(p, r)


@reduction(
    "pair_lines_j_m2", "J/m^2", "Intercept and slope of each two-face excess per area"
)
def surface_envelope(p, r):
    rows = p["candidates"]
    return [r["pair_lines_j_m2"][x["name"]] for x in rows], [
        [
            16.021766208 * x["excess_ev"] / x["area_a2"],
            -16.021766208 * x["amount"] / x["area_a2"],
        ]
        for x in rows
    ]


@identity(
    "lever_balance",
    "fraction",
    "Weighted ternary phase compositions reproduce bulk composition",
)
def ternary_solution(p, r):
    return arr(r["phase_fractions"]) @ arr(r["phase_compositions"]), p["target"]


@reduction("volume_a3", "angstrom^3", "Cell volume from the scalar triple product")
def vacancy_series(p, r):
    return [x["volume_a3"] for x in r], abs(
        np.linalg.det([x["cell_a"] for x in p["records"]])
    )


@discrete("accepted_count", "count", "Count accepted endpoint perturbations")
def wall_endpoints(p, r):
    return r["accepted_count"], sum(x["accepted"] for x in r["samples"])
