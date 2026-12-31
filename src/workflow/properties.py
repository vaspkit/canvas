"""Physical workflow ports and an evidence-preserving materials overview."""

from copy import deepcopy

import numpy as np

from canvas.workflow.artifacts import digest
from canvas.workflow.candidates import geometry_digest


# Fields are copied with their native normalization. In particular, a QHA
# heat capacity is per mole of input cells, not per mole of atoms.
PORTS = {
    "diffraction": ("spectra", {
        "wavelength_a": "angstrom", "two_theta_max_deg": "degree",
        "peaks": "hkl, angstrom, degree, relative intensity",
        "geometry_only": "bool", "scattering_sha256": "sha256",
    }),
    "polarization": ("electric_response", {"born_e": "e", "dielectric_clamped": "1"}),
    "soec": ("elastic_response", {"stiffness_matrix": "GPa", "stiffness_2d": "N/m",
                                  "is_stable": "bool"}),
    "qha": ("thermodynamics", {
        "temperatures": "K", "alpha_v": "1/K", "b_t": "GPa", "v0_t": "angstrom^3",
        "cv": "J/(mol-cell K)", "cp": "J/(mol-cell K)",
    }),
    "akmc": ("kinetic_events", {
        "events": "event records", "rates": "1/s", "barriers": "eV",
        "waiting_times": "s", "time_s": "s",
    }),
    "single_point": ("energy_forces", {
        "energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3",
    }),
}
KINDS = {name for name, fields in PORTS.values()}


def property_port(task, fields, structure, params):
    """Identify the source geometry, frame and normalization of each payload."""
    name, units = PORTS[task]
    units = units.copy()
    if task == "soec" and sum(structure.pbc) != 3:
        units.pop("stiffness_matrix")
    values = {k: deepcopy(fields[k]) for k in units if fields.get(k) is not None}
    return {
        "property_version": 1, "kind": name, "source": task,
        "input_geometry": geometry_digest(structure),
        "elements": list(structure.elements), "pbc": list(structure.pbc),
        "input_lattice_a": structure.lattice.copy(),
        "atom_ids": structure.site_properties.get("workflow_atom_id"),
        "model_head": params.get("dataset_type"),
        "components": "Cartesian xyz" if task != "soec" else (
            "xx yy zz yz xz xy" if sum(structure.pbc) == 3 else "xx yy xy"
        ),
        "units": {k: units[k] for k in values}, "values": values,
        "missing": [k for k in units if k not in values],
        "quality": fields.get("scientific_quality"),
    }


def materials_profile(structure, **ports):
    """Combine only compatible properties. No vacuum-normalized bulk density."""
    digest_input = geometry_digest(structure)
    overview = dict(formula=structure.formula, atom_count=structure.num_atoms,
                    pbc=list(structure.pbc), lattice_a=structure.lattice.tolist(),
                    lengths_a=np.linalg.norm(structure.lattice, axis=1).tolist())
    if all(structure.pbc):
        # Atomic masses in u; 1 u per cubic angstrom is 1.66053906660 g/cm^3.
        overview["density_g_cm3"] = (
            float(sum(structure.masses)) * 1.66053906660 / float(structure.volume)
        )
    skipped = {"cohesive_energy": "missing isolated-atom reference",
               "formation_energy": "missing elemental references",
               "spectra": "no verified scattering or polarizability data"}
    selected = {}
    identifiers = structure.site_properties.get("workflow_atom_id")
    for key, port in ports.items():
        if (key not in KINDS or port.get("kind") != key
                or port.get("property_version") != 1):
            raise ValueError(f"Expected a typed property port for {key}")
        if (port.get("input_geometry") != digest_input
                or not np.array_equal(port.get("atom_ids"), identifiers)):
            raise ValueError(f"Incompatible structure or atom order for {key}")
        if not port["values"]:
            skipped[key] = "source did not publish this property"
            continue
        source = port.get("source")
        if source not in PORTS or PORTS[source][0] != key:
            raise ValueError(f"Incompatible property source for {key}")
        units = PORTS[source][1]
        if any(k not in units or port["units"].get(k) != units[k]
               for k in port["values"]):
            raise ValueError(f"Incompatible physical units for {key}")
        skipped.pop(key, None)
        if key == "spectra" and port["values"].get("geometry_only"):
            skipped["intensities"] = "geometric reflections only, no scattering data"
        selected[key] = dict(port, evidence_sha256=digest(port))
    for name in sorted(KINDS - ports.keys()):
        skipped.setdefault(name, "not requested or required data unavailable")
    return dict(structure=overview, properties=selected, skipped=skipped,
                input_geometry=digest_input)
