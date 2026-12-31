"""Fresh relaxed-candidate records, comparable ranking and geometric deduplication."""

from collections import Counter
from copy import deepcopy
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.mlip.ml import INFERENCE_TYPES
from canvas.workflow.artifacts import clone_structure, digest, digest_file

FILTER_DEFAULTS = {
    "sort_by": "energy_per_atom_ev",
    "require_converged": True,
    "max_force_ev_per_angstrom": None,
    "energy_window_ev_per_atom": None,
    "max_candidates": None,
    "group_by_composition": False,
    "deduplicate": True,
    "position_tolerance_angstrom": 0.05,
    "strain_tolerance": 0.03,
    "mapping_search_limit": 2000000,
    "objectives": {},
}


def geometry_digest(structure):
    """Hash physical geometry separately from inherited energies or metadata."""
    return digest(
        {
            "lattice": structure.lattice,
            "coordinates": structure.frac_coords,
            "elements": structure.elements,
            "pbc": list(structure.pbc),
            "selective_mask": structure.selective_mask,
        }
    )


def composition_key(structure):
    """Reduce composition so identical formulas in different cell sizes can group."""
    counts = Counter(structure.elements)
    divisor = reduce(gcd, counts.values())
    return tuple(
        (element, count // divisor) for element, count in sorted(counts.items())
    )


def relaxed_candidate(result, structure, params):
    """Bind native final observables to the actual relaxed geometry and model."""
    structure = clone_structure(structure)
    native = {**params, **getattr(result, "params", {})}
    potential_type = native.get("potential_type", "mace")
    model = {
        "potential_type": potential_type,
        "dataset_type": native.get("dataset_type"),
        "tensor_dtype": native.get("tensor_dtype", "auto"),
    }
    if potential_type in ("mace", "mace_field", "sw", "tersoff", "meam", *INFERENCE_TYPES):
        model["model_sha256"] = digest_file(native["potential_file"])
        if potential_type == "hyff":
            model["architecture_sha256"] = digest_file(
                Path(native["potential_file"]).with_suffix(".json")
            )
        if potential_type == "meam":
            model["library_sha256"] = digest_file(native["library_file"])
            model["meam_elements"] = native["meam_elements"]
    elif potential_type == "vasp":
        model = dict(potential_type="vasp", **native["vasp_identity"])
    elif potential_type == "eam":
        model["model_sha256"] = native.get("eam_model_sha256") or digest_file(native["potential_file"])
        model["pair_style"] = native.get("pair_style")
    else:
        model.update(
            {
                key: native.get(key, default)
                for key, default in (
                    ("lj_epsilon", 0.01032),
                    ("lj_sigma", 3.405),
                    ("lj_cutoff", 5.5),
                )
            }
        )
    count = structure.num_atoms
    metrics = {
        "energy_ev": float(result.final_energy),
        "enthalpy_ev": float(result.final_enthalpy),
        "energy_per_atom_ev": float(result.final_energy) / count,
        "enthalpy_per_atom_ev": float(result.final_enthalpy) / count,
        "fmax_ev_per_angstrom": float(result.final_fmax),
        "stress_residual_gpa": float(result.final_stress_residual),
    }
    pressure = float(native.get("target_pressure", 0.0))
    external = native.get("external_stress")
    context = {
        "model": model,
        "target_pressure_gpa": pressure,
        "external_stress_gpa": external,
        "pbc": list(structure.pbc),
        "energy_definition": "static_native_relax",
    }
    candidate_id = structure.info.get("workflow_candidate_id")
    if candidate_id is None:
        candidate_id = "candidate_" + geometry_digest(structure)[:16]
    # These values describe this geometry, not the preceding search candidate.
    for name in (
        "energy",
        "energy_per_atom",
        "enthalpy",
        "enthalpy_per_atom",
        "relative_energy_mev",
        "forces",
        "stress",
    ):
        structure.info.pop(name, None)
    structure.info.update(
        energy=metrics["energy_ev"],
        energy_per_atom=metrics["energy_per_atom_ev"],
        enthalpy=metrics["enthalpy_ev"],
        enthalpy_per_atom=metrics["enthalpy_per_atom_ev"],
        workflow_candidate_id=str(candidate_id),
    )
    return {
        "candidate_version": "1.0",
        "candidate_id": str(candidate_id),
        "structure": structure,
        "geometry_sha256": geometry_digest(structure),
        "num_atoms": count,
        "composition": composition_key(structure),
        "converged": bool(result.converged),
        "metrics": metrics,
        "comparison_context": context,
        "termination_reason": str(result.termination_reason),
    }


def validate_filter(parameters):
    """Check explicit physical units and reject implicit cross-context ranking."""
    unknown = set(parameters) - set(FILTER_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown candidate filter parameters: {sorted(unknown)}")
    values = {**FILTER_DEFAULTS, **parameters}
    if values["sort_by"] not in ("energy_per_atom_ev", "enthalpy_per_atom_ev"):
        raise ValueError("sort_by must be energy_per_atom_ev or enthalpy_per_atom_ev")
    for key in ("require_converged", "group_by_composition", "deduplicate"):
        if type(values[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("max_candidates", "mapping_search_limit"):
        if key == "max_candidates" and values[key] is None:
            continue
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "max_force_ev_per_angstrom",
        "energy_window_ev_per_atom",
        "position_tolerance_angstrom",
        "strain_tolerance",
    ):
        value = values[key]
        if value is None and key in (
            "max_force_ev_per_angstrom",
            "energy_window_ev_per_atom",
        ):
            continue
        if (
            type(value) not in (int, float)
            or not np.isfinite(value)
            or value < 0
            or (key == "position_tolerance_angstrom" and value == 0)
        ):
            raise ValueError(f"{key} must be finite and nonnegative")
    goals = values["objectives"]
    if (not isinstance(goals, dict) or any(
            not isinstance(key, str) or not key or goal not in ("min", "max")
            or key in ("energy_ev", "enthalpy_ev") for key, goal in goals.items())):
        raise ValueError("Use per-atom objectives mapped to min or max")
    return values


def candidate_record(candidate, *, index, status="succeeded", **provenance):
    """Build an explicit record for filtering; failures do not invent observables."""
    return {
        "candidate_id": (
            candidate["candidate_id"] if candidate else provenance.pop("candidate_id")
        ),
        "input_index": index,
        "status": status,
        "candidate": candidate,
        **provenance,
    }


def records_envelope(records, **metadata):
    """Keep record collections typed after portable JSON serialization."""
    return {"candidate_records_version": "1.0", "records": records, **metadata}


def _pareto(rows, objectives, limit):
    """Minimize finite signed objectives in one model/composition group.

    The optional quota uses greedy farthest-point sampling in the normalized
    objective space. Start at the existing energy-ranked representative.
    """
    valid, vectors = [], []
    for row in rows:
        values = [row["candidate"]["metrics"].get(key) for key in objectives]
        if any(value is None or not np.isfinite(value) for value in values):
            row["selection_reasons"].append("missing_objective")
            continue
        valid.append(row)
        vectors.append([v if goal == "min" else -v
                        for v, goal in zip(values, objectives.values())])
    if not valid:
        return []
    matrix = np.array(vectors, float)
    front = []
    for i, vector in enumerate(matrix):
        dominated = np.all(matrix <= vector, axis=1) & np.any(matrix < vector, axis=1)
        if dominated.any():
            valid[i]["selection_reasons"].append("dominated")
            valid[i]["dominated_by"] = valid[np.flatnonzero(dominated)[0]]["candidate_id"]
        else:
            front.append(i)
    if limit and len(front) > limit:
        raw = matrix[front]
        span = np.ptp(raw, axis=0)
        scaled = (raw - raw.min(axis=0)) / np.where(span > 0, span, 1)
        nearest = np.full(len(front), np.inf)
        chosen = []
        for _ in range(limit):
            i = int(nearest.argmax())
            chosen.append(i)
            delta = scaled - scaled[i]
            nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
            nearest[i] = -1
        for i, index in enumerate(front):
            if i not in chosen:
                valid[index]["selection_reasons"].append("representative_quota")
        front = [front[i] for i in chosen]
    return [valid[index] for index in front]


def filter_candidates(envelope, parameters):
    """Filter fresh native records, rank per formula and retain rejection reasons."""
    values = validate_filter(parameters)
    if envelope.get("candidate_records_version") != "1.0":
        raise ValueError("Expected a versioned candidate-record collection")
    rows = deepcopy(envelope["records"])
    identifiers = [row["candidate_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Candidate IDs must be unique within a collection")
    eligible = []
    for row in rows:
        row["selection_status"] = "excluded"
        row["selection_reasons"] = []
        candidate = row.get("candidate")
        if row["status"] != "succeeded":
            row["selection_reasons"].append("execution_" + row["status"])
            continue
        if not candidate or candidate.get("candidate_version") != "1.0":
            row["selection_reasons"].append("missing_candidate_output")
            continue
        if row["candidate_id"] != candidate.get("candidate_id"):
            raise ValueError("Candidate record identity differs from its result")
        structure = candidate["structure"]
        if (
            not isinstance(structure, Structure)
            or geometry_digest(structure) != candidate["geometry_sha256"]
        ):
            raise ValueError(
                "Candidate geometry no longer matches its evaluated metrics"
            )
        if candidate["num_atoms"] != structure.num_atoms:
            raise ValueError(
                "Candidate atom count differs from its evaluated structure"
            )
        if values["require_converged"] and not candidate["converged"]:
            row["selection_reasons"].append("not_converged")
        metric = candidate["metrics"][values["sort_by"]]
        if not np.isfinite(metric):
            row["selection_reasons"].append("nonfinite_sort_metric")
        force = candidate["metrics"]["fmax_ev_per_angstrom"]
        limit = values["max_force_ev_per_angstrom"]
        if limit is not None and (not np.isfinite(force) or force > limit):
            row["selection_reasons"].append("force_threshold")
        if not row["selection_reasons"]:
            eligible.append(row)
    groups = {}
    for row in eligible:
        key = composition_key(row["candidate"]["structure"])
        groups.setdefault(key, []).append(row)
    if len(groups) > 1 and not values["group_by_composition"]:
        raise ValueError(
            "Different compositions cannot be energy-ranked together; "
            "set group_by_composition=true"
        )
    selected = []
    for composition, group in sorted(groups.items()):
        contexts = {digest(row["candidate"]["comparison_context"]) for row in group}
        if len(contexts) != 1:
            raise ValueError(
                "Candidate ranking requires identical model, pressure "
                "and boundary conditions"
            )
        context = group[0]["candidate"]["comparison_context"]
        pressure = context["target_pressure_gpa"]
        if not np.isfinite(pressure):
            raise ValueError("Candidate target pressure must be finite")
        external = context.get("external_stress_gpa")
        if external is not None and np.any(np.asarray(external, dtype=float)):
            raise ValueError(
                "Nonhydrostatic ranking requires an explicitly defined "
                "thermodynamic potential"
            )
        if pressure != 0 and not all(context["pbc"]):
            raise ValueError(
                "Nonzero-pressure ranking requires fully periodic cells; "
                "a vacuum-dependent cell volume does not define slab enthalpy"
            )
        if pressure != 0 and values["sort_by"] != "enthalpy_per_atom_ev":
            raise ValueError("At nonzero pressure use enthalpy_per_atom_ev for ranking")
        group.sort(
            key=lambda row: (
                row["candidate"]["metrics"][values["sort_by"]],
                row["candidate_id"],
            )
        )
        best = group[0]["candidate"]["metrics"][values["sort_by"]]
        retained = []
        group_name = "".join(f"{element}{count}" for element, count in composition)
        for rank, row in enumerate(group, 1):
            candidate = row["candidate"]
            delta = candidate["metrics"][values["sort_by"]] - best
            row.update(
                group=group_name,
                rank=rank,
                delta_ev_per_atom=float(delta),
                sort_by=values["sort_by"],
            )
            window = values["energy_window_ev_per_atom"]
            if window is not None and delta > window:
                row["selection_reasons"].append("energy_window")
                continue
            if values["deduplicate"]:
                from canvas.crystor.fingerprint import (
                    MappingSearchLimitError,
                    same_structure,
                )

                for other in retained:
                    try:
                        equivalent = same_structure(
                            candidate["structure"],
                            other["candidate"]["structure"],
                            tolerance=values["position_tolerance_angstrom"],
                            strain_tolerance=values["strain_tolerance"],
                            max_search=values["mapping_search_limit"],
                        )
                    except MappingSearchLimitError:
                        row.setdefault("selection_notes", []).append(
                            "geometric_match_unresolved"
                        )
                        continue
                    if equivalent:
                        row["selection_reasons"].append("duplicate_structure")
                        row["duplicate_of"] = other["candidate_id"]
                        break
            if row["selection_reasons"]:
                continue
            maximum = values["max_candidates"]
            if not values["objectives"] and maximum is not None and len(retained) >= maximum:
                row["selection_reasons"].append("maximum_candidates")
                continue
            retained.append(row)
        if values["objectives"]:
            if pressure and "energy_per_atom_ev" in values["objectives"]:
                raise ValueError("Use enthalpy at nonzero pressure")
            retained = _pareto(retained, values["objectives"], values["max_candidates"])
        for rank, row in enumerate(retained, 1):
            row["selection_status"] = "selected"
            row["selection_rank"] = rank
            selected.append(row)
    return {
        "structures": [
            clone_structure(row["candidate"]["structure"]) for row in selected
        ],
        "records": records_envelope(rows, filter_parameters=values),
        "selected_records": records_envelope(selected, filter_parameters=values),
        "selected_count": len(selected),
    }
