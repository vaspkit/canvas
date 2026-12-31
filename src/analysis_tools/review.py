"""Convert portable, in-memory geometry records to the native review APIs."""

import numpy as np

from canvas.core.mapping import atom_correspondence, map_site_values
from canvas.core.structure import Structure
from canvas.potentials.probes import precision_difference
from canvas.fracture.mixed import crack_onset
from canvas.gsfe.sliding import loaded_paths, saddle_graph
from canvas.tensile.events import mode_continuity
from canvas.train.objectives import property_gradients
from canvas.train.pair_fit import deletion_influence
from canvas.train.transfer import extend_nep4
from canvas.workflow.differences import compare_definitions
from canvas.workflow.properties import materials_profile


def _cell(lattice_a, elements, fractional, pbc, atom_ids=None):
    """Cell vectors occupy rows in angstrom. The atom order is never sorted."""
    cell = Structure(lattice_a, elements, fractional, pbc=pbc)
    if atom_ids is not None:
        if len(set(atom_ids)) != len(cell):
            raise ValueError("Expected a unique ID for every atom")
        cell.add_site_property("workflow_atom_id", atom_ids)
    return cell


def map_sites(parent, child, fields, *, rotation=None, origin=None,
              tolerance=1e-7):
    """Transfer ordered site arrays, retaining the full constraint projector."""
    source = _cell(**parent)
    result = atom_correspondence(source, _cell(**child), rotation=rotation,
                                 origin=origin, tolerance=tolerance)
    mapped = {}
    for key, record in fields.items():
        if len(record["values"]) != len(source):
            raise ValueError(f"{key}: expected one row per parent site")
        mapped[key] = map_site_values(result, record["values"], record["kind"])
    return dict(mapping=result, fields=mapped)


def review_properties(structure, ports):
    """Combine typed output ports after checking identity, order and units."""
    return materials_profile(_cell(**structure), **ports)


def influence(frames, groups, test, *, cutoff_a, scale_a, response):
    """Refit a shifted LJ pair model on each group deletion, with a fixed test."""

    def row(structure, energy_ev=None, forces_ev_a=None, stress_ev_a3=None):
        return _cell(**structure), energy_ev, forces_ev_a, stress_ev_a3

    return deletion_influence([row(**f) for f in frames], groups,
                              [row(**f) for f in test], cutoff_a=cutoff_a,
                              scale_a=scale_a, response=response)


def edit_sites(structure, operation, parameters, *, info=None, properties=None):
    """Audit edits before submitting a new calculation. No file inputs."""
    from canvas.workflow.transforms import transform, validate_transform

    if operation not in {"remove_atoms", "replace_species", "apply_strain"}:
        raise ValueError("Expected removal, substitution or strain")
    validate_transform(operation, parameters)
    cell = _cell(**structure)
    cell.info.update(info or {})
    for key, value in (properties or {}).items():
        if key == "workflow_atom_id":
            raise ValueError("Use atom_ids for persistent identifiers")
        cell.add_site_property(key, value)
    result = transform(operation, {"structure": cell}, parameters)
    child = result["structure"]
    return dict(elements=list(child.elements), lattice_a=child.lattice,
                fractional=child.frac_coords, mapping=result["atom_mapping"],
                invalidated=child.info["workflow_history"][-1]["invalidated"])


def budget_fronts(records, diagnostics, force_budget):
    """Use numeric trial IDs for chronological Pareto fronts, including failures."""
    from canvas.crystor.budget import rank_trials

    if any(not str(k).isdecimal() for k in diagnostics):
        raise ValueError("Diagnostics require decimal trial identifiers")
    lookup = {int(k): v for k, v in diagnostics.items()}
    if len(lookup) != len(diagnostics):
        raise ValueError("Ambiguous numbered diagnostics")
    return rank_trials(records, lookup, force_budget=force_budget)


def screen_structures(records, parameters):
    """Rank archived candidates, retaining the geometry digest at evaluation."""
    from canvas.workflow.candidates import (
        candidate_record, filter_candidates, records_envelope,
    )

    rows = []
    for index, record in enumerate(records):
        native = dict(record, structure=_cell(**record["structure"]))
        if list(native["structure"].pbc) != native["comparison_context"]["pbc"]:
            raise ValueError("Candidate PBC changed since evaluation")
        rows.append(candidate_record(native, index=index))
    result = filter_candidates(records_envelope(rows), parameters)
    return [{k: v for k, v in item.items() if k != "candidate"}
            for item in result["records"]["records"]]


def inspect_labels(frames, *, committee=None, limits=None, minimum=2):
    """Report label masks and optional calibration with a numeric LJ committee.

    Rows follow the reference ExtXYZ reader. Lattice and positions are in
    angstrom, forces in eV/angstrom and stresses in eV/angstrom cubed. Missing
    targets never enter the per-property denominators.
    """
    from canvas.active_learning.calibration import (
        check_property_limits, property_calibration,
    )
    from canvas.active_learning.feedback import _force_scores
    from canvas.active_learning.labeling import _reference_frame
    from canvas.potentials import LennardJonesPotential

    if not frames:
        raise ValueError("Need at least one reference frame")
    refs = [_reference_frame(f, forces_only=f["info"].get("REF_energy",
                             f["info"].get("energy")) is None) for f in frames]
    result = dict(available=[r.available for r in refs],
                  stress_ev_a3=[r.stress for r in refs])
    if committee is None and limits is None:
        return result
    if (not isinstance(committee, list) or len(committee) < 2
            or type(minimum) is not int or minimum < 1
            or not isinstance(limits, dict) or "forces" not in limits):
        raise ValueError("Calibration needs a committee and positive limits")
    check_property_limits({k: v for k,v in limits.items() if k != "forces"})
    bounds = limits["forces"]
    if (np.shape(bounds) != (2,) or not np.isfinite(bounds).all()
            or min(bounds) <= 0):
        raise ValueError("Use positive low-spread and high-error force thresholds")
    for params in committee:
        if (not isinstance(params, dict)
                or params.keys() - {"epsilon", "sigma", "cutoff"}
                or any(type(v) not in (int, float) or not 0 < v < np.inf
                       for v in params.values())):
            raise ValueError("Use positive numerical epsilon, sigma and cutoff")
    models = [LennardJonesPotential(**params) for params in committee]
    scores = []
    for ref in refs:
        spread, error = _force_scores(models, ref)
        scores.append(dict(disagreement_ev_per_angstrom=spread,
                           force_rmse_ev_per_angstrom=error))
    result["properties"] = property_calibration(
        models, refs, [r.structure.info for r in refs], limits, minimum, scores,
    )
    return result


TOOLS = {
    "budget_fronts": budget_fronts,
    "edit_sites": edit_sites,
    "screen_structures": screen_structures,
    "inspect_labels": inspect_labels,
    "extend_nep4": extend_nep4,
    "crack_onset": crack_onset,
    "property_gradients": property_gradients,
    "mode_continuity": mode_continuity,
    "loaded_paths": loaded_paths,
    "saddle_graph": saddle_graph,
    "compare_definitions": compare_definitions,
    "precision_difference": precision_difference,
    "review_properties": review_properties,
    "map_sites": map_sites,
    "deletion_influence": influence,
}
