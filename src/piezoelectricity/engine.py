"""Static linear electromechanical response at a relaxed zero-field reference."""

import numpy as np

from canvas.io.config_paths import check_results
from canvas.io.json_files import atomic_write, digest_file
from canvas.polarization.normalization import periodic_measure

from .directions import directions
from .quality import branch_warnings, check_branch, diagnostics, symmetry_checks
from .response import derivatives
from .result import PiezoResult, publish
from .sampling import controls, converse, field_charges, minimize, point, sample
from .schema import PIEZOELECTRICITY_SPECS, resolve_piezoelectricity_params
from .tensors import (
    LABELS,
    components,
    elastic,
    electromechanical,
    independent,
    operations,
)


def _reference(struct, potential, p, result, ids, prefix):
    ref = struct.copy()
    if p["auto_relax"]:
        ref, result["relaxation"] = minimize(ref, potential, controls(p, "both"))
    state = point(ref, ref, potential, ids, np.eye(3))
    result["reference"] = state
    if (
        state["fmax_ev_a"] > p["force_tol"]
        or max(map(abs, state["stress"])) > p["stress_tol"]
    ):
        raise ValueError("Reference outside force_tol or stress_tol")
    ref.to_poscar(f"{prefix}_reference.vasp")
    result.structure = ref
    return ref


def _dielectric(ref, potential, tensors, p, prefix, e, result):
    from canvas.polarization.born import checked_nac
    from canvas.polarization.lattice import gamma_response

    dielectric = np.asarray(tensors.get("dielectric"), dtype=float)
    if dielectric.shape != (3, 3):
        result.update(status="partial", dielectric_status="missing_bulk_permittivity")
        return
    try:
        nac = checked_nac(np.asarray(tensors["born_e"]), dielectric, [0, 0, 1])
    except ValueError as error:
        # Preserve the separately measured mechanical and polarization slopes.
        result.update(status="partial", dielectric_status=str(error))
        return
    lattice, disp = gamma_response(
        ref, potential, nac, p["polar_displacement"], prefix,
        derivative_method=result["derivative_method"],
    )
    result["lattice_response"] = lattice
    if p["calculate_clamped"]:
        from .response import internal_partition

        result["internal_partition"] = internal_partition(
            result, ref.masses, disp, lattice["gamma_thz"]
        )
    if "dielectric_static" not in lattice:
        result.update(dielectric_status=lattice["static_status"], status="partial")
        return
    s = np.asarray(result["compliance"]) * 1e-9
    try:
        derived = electromechanical(e, s, np.asarray(lattice["dielectric_static"]))
    except ValueError as error:
        result.update(status="partial", dielectric_status=str(error))
        return
    result.update(derived)
    # Eliminate E from D=e eta + epsilon_eta E at fixed displacement.
    result["stiffness_fixed_d_gpa"] = (
        np.asarray(result["stiffness"]) + 1e-9 * e.T @ derived["h_v_m"]
    ).tolist()
    result["dielectric_status"] = "stable_at_gamma"


def _solve(struct, potential, p, prefix, result):
    from canvas.potentials.derivatives import select_method

    method = select_method(potential, p, electric=True)
    result["derivative_method"] = method
    ids = components(struct)
    dim, _ = periodic_measure(struct)
    ref = _reference(struct, potential, p, result, ids, prefix)
    _, measure = periodic_measure(ref)
    ops = operations(ref, ids, p["symmetry_prec"])
    selected = independent(ops) if p["symmetry_reduce"] else list(range(len(ids)))
    result.update(
        voigt=[LABELS[j] for j in ids],
        sampled=[LABELS[ids[j]] for j in selected],
        rotations=[r.tolist() for r, _ in ops],
        reference_measure=measure,
        reference_kind="relaxed" if p["auto_relax"] else "input",
    )
    charges = None
    if p["calculate_born"] or p["calculate_dielectric"]:
        tensors = potential.electric_response(ref, tensors=True)
        born = np.asarray(tensors["born_e"])
        if born.shape != (ref.num_atoms, 3, 3) or not np.isfinite(born).all():
            raise ValueError("Expected finite Born charges [ion, P, displacement]")
        result.update(born_e=born.tolist(), charge_sum_e=born.sum(axis=0).tolist())
        if p["calculate_born"]:
            charges = born
    rows = result["samples"]
    rows.append(dict(direction="reference", strain=0.0, reference=result["reference"]))
    steps = []
    if method == "finite_difference" or p["verify_response"]:
        sample(ref, potential, ids, selected, p, rows)
        for row in rows[1:]:
            check_branch(result["reference"], row, dim, measure)
        steps = [
            derivatives(rows, ids, selected, ops, p, amplitude, dim, measure, charges)
            for amplitude in sorted(set(abs(r["strain"]) for r in rows[1:]))
        ]
    if method == "autodiff":
        from .response import automatic

        result["autodiff"] = automatic(
            ref, potential, ids, selected, ops, p, charges, dim, measure
        )
        data = result["autodiff"]["tensors"]
    else:
        data = steps[0]["tensors"]
    base = "relaxed" if p["calculate_relaxed"] else "clamped"
    display = "proper" if p["proper_piezo"] else "improper"
    result.update(
        status="complete",
        differences=steps,
        e=data[f"e_{base}_{display}"],
        ion_boundary=base,
        convention=display,
        **data,
    )
    if p["verify_response"]:
        result["diagnostics"] = diagnostics(steps)
        if method == "autodiff":
            result["diagnostics"]["finite_difference_max_abs"] = {
                key: float(np.max(abs(np.asarray(value) - steps[0]["tensors"][key])))
                for key, value in data.items()
            }
        result["diagnostics"]["point_group"] = symmetry_checks(
            ops, selected, result["voigt"], steps
        )
    warnings = branch_warnings(rows)
    e = np.array(data[f"e_{base}_proper"])
    if p["calculate_elastic"]:
        result.update(elastic(np.array(data["c"]), e, dim))
    if warnings:
        result["diagnostics"]["discontinuous_internal_shift"] = warnings
        # Preserve the signed differences for diagnosis, withhold linear coefficients.
        result.update(
            status="partial",
            reason="check_branch_continuity",
            e=None,
            d_pc_n=None,
            compliance=None,
        )
        for key in (
            "e_relaxed_proper",
            "e_relaxed_improper",
            "e_ion_proper",
            "e_ion_improper",
            "e_born",
            "stiffness",
            "c",
        ):
            if key in result:
                result[key] = None
        result.pop("d_c_error", None)
        return
    if not p["calculate_elastic"]:
        return
    if result["d_pc_n"] is None:
        result.update(status="partial", reason=result["elastic_status"])
        return
    d = np.array(result["d_pc_n"])
    result["directions"] = directions(d, ids, p, ops)
    if p["calculate_converse"]:
        states, observed = converse(ref, potential, p, ids)
        result.update(
            converse_states=states,
            converse_pm_v=observed.tolist(),
            converse_error_pm_v=(observed - d).tolist(),
        )
        if p["verify_response"]:
            _field_scans(ref, potential, p, result, ids, selected, ops)
    if p["calculate_dielectric"]:
        _dielectric(ref, potential, tensors, p, prefix, e, result)


def _field_scans(ref, potential, p, result, ids, selected, ops):
    """Complete missing field derivatives on the same zero-field reference."""
    steps = result["differences"]
    rows = result["samples"]
    dim, measure = result["dimension"], result["reference_measure"]
    states = result["converse_states"]
    observed = np.asarray(result["converse_pm_v"])
    scans = []
    for direct in steps:
        ratio = direct["step"] / p["strain_amplitude"]
        step = p["field_step"] * ratio
        if ratio == 1:
            snapshots, slope = states, observed
        else:
            snapshots, slope = converse(ref, potential, dict(p, field_step=step), ids)
        z = field_charges(ref, potential, step)
        force = derivatives(rows, ids, selected, ops, p, direct["step"],
                            dim, measure, z)["tensors"]["e_born"]
        values = direct["tensors"]
        matched = elastic(np.asarray(values["c"]),
                          np.asarray(values["e_relaxed_proper"]), dim)
        matched_d = matched["d_pc_n"]
        scans.append(dict(
            field_step_v_a=step, strain_step=direct["step"],
            states=snapshots, converse_pm_v=slope.tolist(),
            direct_pc_n=matched_d, born_force_e=z.tolist(),
            e_ion_force=force, e_ion_polarization=values.get("e_ion_proper"),
            difference_pm_v=(None if matched_d is None
                             else (slope - matched_d).tolist()),
        ))
    result["field_scans"] = scans
    if len(scans) == 2:
        result["diagnostics"]["converse_step_max_abs_pm_v"] = float(
            np.max(abs(np.array(scans[0]["converse_pm_v"]) - observed))
        )


def run_piezoelectricity(struct, potential, params=None):
    """Return signed tensors, error diagnostics and the zero-field reference."""
    p = resolve_piezoelectricity_params(params)
    dim, _ = periodic_measure(struct)
    if not hasattr(potential, "electric_response") or any(potential.electric_field):
        raise ValueError("A zero-field electric response backend is required")
    if not struct.selective_mask.all():
        raise ValueError(
            "Remove selective constraints before computing piezoelectricity"
        )
    if dim != 3 and p["calculate_dielectric"]:
        raise ValueError("Bulk permittivity, g, h and k require a 3D material")
    prefix = str(p.get("output_prefix", "canvas"))
    check_results(dict(p, task_type="piezoelectricity", pbc_dimension=dim))
    model = getattr(potential, "model_path", None)
    result = PiezoResult(
        schema_version="1.0",
        dimension=dim,
        electrical_boundary=dict(strain_scan="fixed_zero_field",
                                 converse="fixed_reduced_field",
                                 stiffness="fixed_E", stiffness_fixed_d_gpa="fixed_D"),
        elements=list(struct.elements),
        pbc=list(map(bool, struct.pbc)),
        samples=[],
        diagnostics={},
        status="running",
        d_pc_n=None,
        g_v_m_n=None,
        h_v_m=None,
        k=None,
        conditions={s.name: p[s.name] for s in PIEZOELECTRICITY_SPECS},
        provenance=dict(
            model_sha256=digest_file(model) if model else None,
            head=getattr(potential, "dataset_type", None),
            dtype=str(getattr(potential, "dtype", "unknown")),
        ),
        units=dict(
            e="C/m²" if dim == 3 else "C/m",
            c="GPa" if dim == 3 else "N/m",
            s="1/GPa" if dim == 3 else "m/N",
            d="pC/N",
            g="V m/N",
            h="V/m",
            k="1",
            field="V/Å",
            strain="engineering",
            measure=f"Å^{dim}",
        ),
    )
    try:
        _solve(struct, potential, p, prefix, result)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        result.update(status="failed", reason=str(error))
        atomic_write(f"{prefix}_piezoelectricity.json", result)
        raise
    publish(result, prefix, p)
    return result
