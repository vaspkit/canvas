"""Track invalid physical inputs separately from persistent atom identities."""

from pathlib import Path

import numpy as np


_RESPONSE = {
    "born", "born_effective_charges", "born_charges", "born_tensors",
    "nac_born_file", "born_file", "dielectric", "dielectric_tensor",
    "charge", "charges", "total_charge", "net_charge", "initial_charges",
    "chemical_potentials", "chemical_potential", "reference_energies",
    "energy", "stress", "forces", "virial", "dipole", "polarization",
}


def record_edit(parent, child, operation, params, mapping):
    """Keep the history compact. Full per-site arrays live on the mapping port."""
    indices = mapping.setdefault("parent_indices", np.arange(child.num_atoms))
    before = np.asarray(parent.elements)[indices]
    after = np.asarray(child.elements)
    changes = np.flatnonzero(before != after)
    composition = bool(len(changes) or operation == "remove_atoms")
    moved = operation in {"make_supercell", "apply_strain"}
    invalid = set()
    if composition or moved:
        invalid = _RESPONSE.copy()
        if len(changes) or operation == "remove_atoms":
            invalid.update({"masses", "mass", "atomic_masses", "isotope_masses"})
    archived = {}
    for source, fields in (("info", child.info), ("site", child._site_properties),
                           ("io", getattr(child, "io_metadata", None))):
        if not isinstance(fields, dict):
            continue
        for key in list(fields):
            if key.lower() in invalid:
                archived[f"{source}.{key}"] = fields.pop(key)
    mapping["invalidated"] = archived
    mapping["changed_species"] = [
        [str(child._site_properties["workflow_atom_id"][i]), str(before[i]),
         str(after[i])] for i in changes
    ]
    mapping["child_atom_ids"] = child._site_properties["workflow_atom_id"].tolist()
    mapping["parent_free_axes"] = parent.selective_mask[indices].copy()
    mapping["child_free_axes"] = child.selective_mask.copy()
    if operation == "make_supercell":
        # Include images introduced by wrapping into a skew supercell.
        dx = child.cartesian_coords - parent.cartesian_coords[indices]
        mapping["lattice_images"] = np.rint(dx @ np.linalg.inv(parent.lattice)).astype(int)
    mapping["origin_angstrom"] = np.asarray(params.get("translation", np.zeros(3)))
    mapping["cell_transform"] = child.lattice @ np.linalg.inv(parent.lattice)
    mapping["deformation"] = np.eye(3) + np.asarray(params.get("strain_tensor", 0))
    history = list(child.info.get("workflow_history", []))
    history.append(dict(
        operation=operation, selected=mapping.get("selected_atom_ids", []),
        species=mapping["changed_species"], invalidated=sorted(archived),
        origin_angstrom=mapping["origin_angstrom"].tolist(),
        cell_transform=mapping["cell_transform"].tolist(),
        deformation=mapping["deformation"].tolist(),
        affine_positions=params.get("affine_positions", True),
        free_axes=params.get("free_axes"), mask_basis="cartesian",
        verify_species=composition,
    ))
    child.info["workflow_history"] = history


def check_edited_structure(structure, params, potential=None):
    """Check the *current* composition before downstream force or NAC calls."""
    if structure is None:
        return
    history = structure.info.get("workflow_history", ())
    changed = any(item["verify_species"] for item in history)
    if not changed and not any(
        item["operation"] in {"make_supercell", "apply_strain"} for item in history
    ):
        return
    if changed and potential is not None:
        if hasattr(potential, "validate_structure"):
            potential.validate_structure(structure)
        elif hasattr(potential, "validate_elements"):
            potential.validate_elements(structure.elements)
    for key in ("nac_born_file", "born_file"):
        if params.get(key):
            _check_born(structure, params[key])


def _check_born(structure, filename):
    """Both polarization and phonon files carry tensors in site order."""
    from canvas.phonon.nac import WangNAC

    nac = WangNAC.from_file(filename)
    if len(nac.born) != structure.num_atoms:
        raise ValueError("BORN count incompatible with the edited structure")
    # A BORN text file has no species or geometry. Equal lengths alone do not
    # certify an old response tensor after a species substitution.
    from canvas.io.json_files import digest_file, read_json

    metadata = Path(str(filename) + ".identity.json")
    if not metadata.is_file():
        raise ValueError("Edited structure requires BORN.identity.json provenance")
    identity = read_json(metadata)
    if (identity.get("sha256") != digest_file(filename)
            or identity.get("elements") != list(structure.elements)
            or identity.get("atom_ids") != structure._site_properties[
                "workflow_atom_id"].tolist()
            or identity.get("pbc") != list(structure.pbc)
            or identity.get("lattice") != structure.lattice.tolist()
            or identity.get("frac_coords") != structure.frac_coords.tolist()):
        raise ValueError("BORN provenance does not match the edited structure")
