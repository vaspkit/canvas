"""Opt-in numerical screens on a specific structure and loaded potential."""

import numpy as np

from canvas.io.checkpoint import calculation_identity

from .capabilities import check_potential


_TARGETS = {
    "single_point": {"energy", "forces"},
    "conservative": {"energy", "forces"},
    "stress": {"energy", "forces", "stress"},
    "hessian": {"energy", "forces"},
    "heat_current": {"energy", "forces", "stress", "atomic_energy",
                     "atomic_virial", "heat_current"},
    "electric": {"energy", "forces", "born_charges"},
}


def check_target(potential, structure, target):
    """Check declarations without running the solver. Return the exact model card."""
    if target not in _TARGETS:
        raise ValueError(f"Unknown target {target}. Choose from {sorted(_TARGETS)}")
    card = check_potential(potential, structure)
    if not card or "properties" not in card:
        raise ValueError("No verified property declaration for this potential")
    required = _TARGETS[target].copy()
    if target == "electric":
        required.update(("polarization", "dielectric_clamped") if all(structure.pbc)
                        else ("dipole", "polarizability"))
    missing = sorted(required - set(card["properties"]))
    if missing:
        raise ValueError(f"{target} requires missing quantities: {', '.join(missing)}")
    return card


def probe_target(potential, structure, target, *, step=1e-4, limits=None):
    """Measure target-specific residuals with an unchanged, loaded potential.

    The step applies to displacements (Å), engineering strain or field (V/Å)
    according to the target. Supply limits in residual units to make a decision.
    """
    from canvas.validation.physics import _derivative, transformed

    if not np.isfinite(step) or not 0 < step < 1:
        raise ValueError("Use a finite positive step below one")
    card = check_target(potential, structure, target)
    cell = structure.copy()
    stress = target in ("stress", "heat_current")
    energy, forces, sigma = potential.compute(
        cell, compute_forces=True, compute_stress=stress
    )
    arrays = {"forces": (forces, (len(cell), 3))}
    if stress:
        arrays["stress"] = (sigma, (3, 3))
    if not np.isfinite(energy):
        raise ValueError("Nonfinite energy")
    for name, (array, shape) in arrays.items():
        if np.shape(array) != shape or not np.isfinite(array).all():
            raise ValueError(f"Expected finite {name} with shape {shape}")

    errors = {}
    if target != "single_point":
        index = np.unravel_index(np.argmax(np.abs(forces)), forces.shape)
        numerical = _derivative(cell, potential, index, step, False)
        errors["force_ev_a"] = abs(float(forces[index]) - numerical)
    if stress:
        errors["stress_ev_a3"] = max(
            abs(float(sigma[i, j]) - _derivative(cell, potential, (i, j), step, True))
            for i, j in zip(*np.triu_indices(3))
        )
    if target == "hessian":
        delta = np.zeros(forces.shape)
        delta[index] = step
        samples = [potential.compute(transformed(cell, np.eye(3), sign * delta),
                                     compute_forces=True, compute_stress=False)
                   for sign in (1, -1)]
        curvature = (samples[0][0] + samples[1][0] - 2 * energy) / step**2
        slope = (samples[1][1][index] - samples[0][1][index]) / (2 * step)
        errors["curvature_ev_a2"] = abs(curvature - slope)
    if target == "heat_current":
        site_terms = getattr(
            potential, "atomic_heat_terms", potential.atomic_energy_virial
        )
        sites, virials = site_terms(cell)
        if np.shape(sites) != (len(cell),) or np.shape(virials) != (len(cell), 3, 3):
            raise ValueError("Invalid per-site energy or virial shape")
        errors["site_sum_ev"] = abs(np.sum(sites) - energy)
        errors["virial_sum_ev"] = np.max(abs(np.sum(virials, axis=0) + cell.volume * sigma))
    if target == "electric":
        bulk = all(cell.pbc)
        response = potential.electric_response(cell)
        vector = "polarization_e_a2" if bulk else "dipole_e_a"
        tensor = "dielectric" if bulk else "polarizability_e_a2_v"
        for name, shape in [(vector, (3,)), (tensor, (3, 3)), ("born_e", (len(cell), 3, 3))]:
            if np.shape(response.get(name)) != shape or not np.isfinite(response[name]).all():
                raise ValueError(f"Expected finite {name} with shape {shape}")
        from canvas.polarization.born import verify_response

        checks = verify_response(cell, potential, response, step, step)["checks"]
        dipole = checks.pop("enthalpy_" + vector)["max_abs_error"]
        errors["dipole_e_a"] = dipole * (cell.volume if bulk else 1.)
        errors.update({key: item["max_abs_error"] for key, item in checks.items()})

    if not np.isfinite(list(errors.values())).all():
        raise ValueError("Nonfinite numerical probe")
    decision = "measured"
    if limits is not None:
        if set(limits) != set(errors) or any(
            not np.isfinite(v) or v < 0 for v in limits.values()
        ):
            raise ValueError(f"Supply nonnegative finite limits for {sorted(errors)}")
        decision = "passed" if all(errors[k] <= v for k, v in limits.items()) else "failed"
    return dict(
        target=target, step=step, model=card, status=decision, limits=limits,
        structure_sha256=calculation_identity([cell], None, {}, "probe"),
        energy_ev=float(energy), forces_ev_a=forces.tolist(),
        stress_ev_a3=sigma.tolist() if stress else None,
        force_component=list(map(int, index)) if errors else None,
        returned_dtype={k: str(np.asarray(v).dtype) for k, (v, _) in arrays.items()},
        residuals={k: float(v) for k, v in errors.items()},
    )


def precision_difference(first, second):
    """Compare two numerical records for the same weights, head, device and cell."""
    for field in ("target", "structure_sha256"):
        if first[field] != second[field]:
            raise ValueError(f"Different {field}")
    a, b = first["model"], second["model"]
    for field in ("backend", "head", "device", "files", "settings", "cutoff_a"):
        if a.get(field) != b.get(field):
            raise ValueError(f"Different model {field}")
    if not a.get("precision") or a["precision"] == b.get("precision"):
        raise ValueError("Need distinct model precisions")
    return {key: float(np.max(abs(np.asarray(first[key]) - second[key])))
            for key in ("energy_ev", "forces_ev_a", "stress_ev_a3")
            if first[key] is not None}


def cutoff_probe(model, elements, radius, *, step, cell_length):
    """Evaluate a two-atom seam with independent one-sided energy derivatives.

    Use a cell larger than the full model's interaction range plus the seam.
    Forces refer to the second atom, moving along +x, in eV/Å.
    """
    from canvas import Structure

    if (not np.isfinite([step, radius, cell_length]).all()
            or not 0 < 3 * step < radius or cell_length <= 2 * (radius + 3 * step)
            or len(elements) != 2):
        raise ValueError("Check pair, step size, seam and cell length")

    def sample(r):
        s = Structure(np.eye(3) * cell_length,
                      [[0., 0., 0.], [r / cell_length, 0., 0.]], list(elements))
        e, f, _ = model.compute(s)
        if f is None or not np.isfinite([e, f[1, 0]]).all():
            raise ValueError("Probe needs finite energy and pair forces")
        return float(e), float(f[1, 0])

    result = {}
    for side, h in (("left", -step), ("right", step)):
        (a, f), (b, g), (c, _) = [sample(radius + i*h) for i in (1, 2, 3)]
        result[side] = dict(energy=3*a-3*b+c, force=2*f-g,
                            numerical_force=(5*a-8*b+3*c)/(2*h))
    for field in ("energy", "force"):
        result[field + "_jump"] = result["right"][field] - result["left"][field]
    return result
