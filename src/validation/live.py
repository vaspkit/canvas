"""Small, reproducible benchmark geometries and task-scoped model selection."""

from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.io.checkpoint import sanitize_for_json
from canvas.io.json_files import read_json
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

from .assessment import _hessian
from .physics import transformed
from .task_evidence import model_card


def specimens(cell, panel):
    """Trial coordinates in Å, not experimental labels or fitted minima."""
    yield "input", cell
    if panel == "quick":
        return
    fcc = (1 - np.eye(3)) / 2
    for symbol, a in (("Al", 4.05), ("Cu", 3.615)):
        yield symbol, Structure._from_native(a * fcc, [symbol], [[0.0] * 3])
    for name, a, atoms, shift in (
        ("Si", 5.431, ["Si", "Si"], 0.25),
        ("diamond", 3.567, ["C", "C"], 0.25),
        ("NaCl", 5.64, ["Na", "Cl"], 0.5),
        ("MgO", 4.21, ["Mg", "O"], 0.5),
    ):
        yield name, Structure._from_native(a * fcc, atoms, [[0.0] * 3, [shift] * 3])
    for name, a, atoms in (
        ("graphene", 2.46, ["C", "C"]),
        ("h-BN", 2.50, ["B", "N"]),
        ("MoS2", 3.16, ["Mo", "S", "S"]),
    ):
        lattice = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20]]
        coords = [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]]
        if name == "MoS2":
            coords[1][2] += 0.078
            coords.append([1 / 3, 2 / 3, 0.422])
        yield name, Structure._from_native(lattice, atoms, coords, pbc_dimension=2)
    yield "GeSe", Structure._from_native(
        np.diag([4.4, 3.85, 20.0]),
        ["Ge", "Ge", "Se", "Se"],
        [[0.1, 0, 0.56], [0.6, 0.5, 0.44], [0.6, 0.5, 0.56], [0.1, 0, 0.44]],
        pbc_dimension=2,
    )
    for name, atoms, coords, length, dim in (
        ("chain", ["C", "C"], [[0, 0, 0], [1.25, 0, 0]], 2.6, 1),
        ("H2", ["H", "H"], [[0, 0, 0], [0.741, 0, 0]], 20.0, 0),
        (
            "H2O",
            ["O", "H", "H"],
            [[0, 0, 0], [0.957, 0, 0], [-0.24, 0.927, 0]],
            20.0,
            0,
        ),
    ):
        yield name, Structure._from_native(
            np.diag([length, 20.0, 20.0]),
            atoms,
            np.array(coords) + [0, 10, 10],
            coords_are_cartesian=True,
            pbc_dimension=dim,
        )


def _probe(model, cell, task, offset):
    """Return observables with explicit units, and actual compute calls."""
    if task == "phonon":
        # Mass-weighted Gamma Hessian. Preserve imaginary modes as negative THz.
        mass = np.sqrt(np.repeat(cell.masses, 3))
        compute = model.compute
        if type(model) is LennardJonesPotential and not any(cell.pbc):
            # Optional C compilation is unavailable in some MCP sandboxes.
            # O(eps/h) discrepancies in the Hessian can become O(sqrt(eps/h))
            # after taking signed frequencies near zero. Pin only this probe.
            compute = partial(model._evaluate, compute_forces=True, allow_compiled=False)
        dyn = _hessian(cell, model, 0.005, compute=compute) / np.outer(mass, mass)
        w2 = np.linalg.eigvalsh((dyn + dyn.T) / 2)
        freq = np.sign(w2) * np.sqrt(abs(w2)) * EV_AMU_ANG2_TO_THZ
        return dict(gamma_thz=freq, asymmetry=float(abs(dyn - dyn.T).max())), 6 * len(
            cell
        )
    if task == "eos":
        if not all(cell.pbc):
            raise ValueError("Volume derivative requires 3D periodicity")
        # Centered derivatives in V, not in lattice parameter.
        h = 0.01
        energies = np.array(
            [
                model.compute(
                    transformed(cell, np.eye(3) * (1 + d) ** (1 / 3)),
                    compute_stress=False,
                )[0]
                for d in (-h, 0, h)
            ]
        )
        conv = EV_PER_ANGSTROM_CUBED_TO_GPA / cell.volume
        return (
            dict(
                pressure_gpa=(energies[0] - energies[2]) * conv / (2 * h),
                bulk_gpa=np.diff(energies, 2)[0] * conv / h**2,
                energy_ev_atom=energies / len(cell),
            ),
            3,
        )
    # Avoid a vacuous zero-force test on ideal centrosymmetric structures.
    dx = np.zeros((len(cell), 3))
    dx[0, 0] = offset
    sample = transformed(cell, np.eye(3), dx)
    energy, forces, _ = model.compute(sample, compute_stress=False)
    dx[0, 0] = h = 1.0e-4
    ep, em = [
        model.compute(transformed(sample, np.eye(3), s * dx), compute_stress=False)[0]
        for s in (1, -1)
    ]
    return (
        dict(
            displacement_a=offset,
            energy_ev_atom=energy / len(cell),
            forces_ev_a=forces,
            net_force_ev_a=np.linalg.norm(forces.sum(0)),
            derivative_error_ev_a=abs(forces[0, 0] + (ep - em) / (2 * h)),
        ),
        3,
    )


def _compare(values, targets):
    """Require independent reference targets, never rank by self-consistency alone."""
    checks = {}
    for key, spec in targets.items():
        if key not in values or key not in {
            "forces_ev_a",
            "energy_ev_atom",
            "gamma_thz",
            "pressure_gpa",
            "bulk_gpa",
        }:
            raise ValueError(f"Unknown material observable {key}")
        if not isinstance(spec, dict) or set(spec) != {"source", "value", "atol"}:
            raise ValueError("Each observable requires source, value and atol")
        value = np.asarray(values[key])
        ref = np.asarray(spec["value"], float)
        tol = spec["atol"]
        if (
            not isinstance(spec["source"], str)
            or not spec["source"].strip()
            or value.shape != ref.shape
            or not np.isfinite(ref).all()
            or type(tol) not in (float, int)
            or not 0 < tol < np.inf
        ):
            raise ValueError(
                "Require aligned references, source and positive tolerance"
            )
        delta = abs(value - ref)
        checks[key] = dict(
            **spec,
            max_abs=delta.max(),
            passed=delta.max() <= tol,
            worst=np.unravel_index(delta.argmax(), value.shape),
        )
    return checks


def benchmark(cell, potential, settings):
    """Evaluate each member independently. Exclude missing, failed or slow models."""
    from .registry import _digest

    panel = settings.get("panel", "quick")
    tasks = settings.get(
        "tasks", ["force"] if panel == "quick" else ["force", "eos", "phonon"]
    )
    samples = dict(specimens(cell, panel))
    names = settings.get("materials", list(samples))
    targets = settings.get("targets", {})
    budget = settings.get("max_seconds")
    if (
        settings.keys()
        - {"panel", "live", "tasks", "materials", "targets", "max_seconds"}
        or panel not in ("standard", "quick")
        or settings.get("live", True) is not True
        or (
            budget is not None
            and (type(budget) not in (float, int) or not 0 < budget < np.inf)
        )
    ):
        raise ValueError("Use quick or standard live probes and a positive time budget")
    for seq, allowed in ((names, samples), (tasks, {"force", "phonon", "eos"})):
        if (
            not isinstance(seq, list)
            or not seq
            or any(s not in allowed for s in seq)
            or len(seq) != len(set(seq))
        ):
            raise ValueError("Specify distinct known materials and tasks")
    if not isinstance(targets, dict) or targets.keys() - set(names):
        raise ValueError("Unexpected reference material")
    models = getattr(potential, "members", [potential])
    cards = [model_card(m) for m in models]
    if len({card.get("head") for card in cards}) > 1:
        raise ValueError("Compare models at a common prediction head")
    fields = {
        tuple(getattr(model, "electric_field", (0.0, 0.0, 0.0))) for model in models
    }
    if len(fields) != 1:
        raise ValueError("Compare models at the same electric field")
    for card in cards:
        if card["kind"] == "mace":
            card["electric_field"] = list(next(iter(fields)))
    ids = [_digest(sanitize_for_json(c)) for c in cards]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prediction identity")
    rows = []
    for name in names:
        frame = samples[name]
        if not isinstance(targets.get(name, {}), dict) or targets.get(
            name, {}
        ).keys() - set(tasks):
            raise ValueError("Reference does not match selected task")
        for task in tasks:
            tests = targets.get(name, {}).get(task, {})
            if not isinstance(tests, dict):
                raise ValueError("Require a mapping of observables to references")
            for model, key in zip(models, ids):
                row = dict(
                    material=name,
                    task=task,
                    model_id=key,
                    eligible=False,
                    status="unsupported",
                    elements=list(frame.elements),
                    pbc=list(frame.pbc),
                    lattice_a=frame.lattice,
                    positions_a=frame.cartesian_coords,
                )
                rows.append(row)
                if task == "eos" and not all(frame.pbc):
                    row.update(reason="requires 3D periodicity")
                    continue
                table = getattr(getattr(model, "_calculator", None), "z_table", None)
                if table and set(frame.atomic_numbers) - set(table.zs):
                    row.update(reason="elements outside model vocabulary")
                    continue
                start = perf_counter()
                try:
                    offset = 0.0 if name == "input" else 0.02
                    values, calls = _probe(model, frame.copy(), task, offset)
                    if not all(np.isfinite(v).all() for v in values.values()):
                        raise ValueError("Nonfinite prediction")
                except (
                    ValueError,
                    FloatingPointError,
                    RuntimeError,
                    np.linalg.LinAlgError,
                ) as exc:
                    row.update(status="failed", reason=str(exc))
                    continue
                elapsed = perf_counter() - start
                if task == "phonon" and name == "diamond":
                    # Static upper triplet vs Raman. Do not use room-temperature
                    # experiment as an independent same-Hamiltonian solver check.
                    ref = next(
                        c
                        for c in read_json(Path(__file__).with_name("materials.json"))[
                            "cases"
                        ]
                        if c["id"] == "diamond-Gamma"
                    )
                    modes = values["gamma_thz"][-3:] * (1.0e12 / 29979245800.0)
                    error = abs(modes - ref["reference"]).max()
                    row["raman"] = dict(
                        unit=ref["unit"],
                        source=ref["source"],
                        values=modes,
                        target=ref["reference"],
                        atol=ref["atol"],
                        max_abs=error,
                        within_reference=error <= ref["atol"],
                    )
                checks = _compare(values, tests)
                status = (
                    "diagnostic"
                    if not checks
                    else (
                        "passed"
                        if all(c["passed"] for c in checks.values())
                        else "failed"
                    )
                )
                row.update(
                    values=values,
                    seconds=elapsed,
                    evaluations=calls,
                    checks=checks,
                    status=status,
                    within_budget=budget is None or elapsed <= budget,
                    eligible=status == "passed"
                    and (budget is None or elapsed <= budget),
                )
    decisions = {}
    for task in tasks:
        costs = {}
        for key in ids:
            cases = [r for r in rows if r["task"] == task and r["model_id"] == key]
            if all(r["eligible"] for r in cases):
                costs[key] = sum(r["seconds"] for r in cases)
        decisions[task] = dict(
            seconds=costs,
            selected=min(costs, key=costs.get) if costs else None,
            excluded={
                key: [
                    {
                        "material": r["material"],
                        "reason": (
                            r.get("reason")
                            or (
                                "time_budget"
                                if r["status"] == "passed"
                                else r["status"]
                            )
                        ),
                    }
                    for r in rows
                    if r["task"] == task and r["model_id"] == key and not r["eligible"]
                ]
                for key in ids
                if key not in costs
            },
            criterion="fastest measured across all requested materials passing targets",
        )
    return dict(
        protocol=dict(
            nonperiodic_lj_hessian_backend="numpy",
            force_step_a=1.0e-4,
            hessian_step_a=0.005,
            volume_step=0.01,
            timing="one probe incl first call, excluding model loading",
        ),
        panel=panel,
        mode="live",
        models=dict(zip(ids, cards)),
        cases=rows,
        recommendations=decisions,
        max_seconds_per_case=budget,
        scope="User reference checks only. Diagnostic probes do not certify accuracy.",
    )
