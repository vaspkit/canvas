"""Opt-in force and cell diagnostics on small, unconstrained physical probes."""

import numpy as np

from canvas.core.builder import StructureBuilder

from .physical import run_physical
from .physics import transformed


def _hessian(cell, model, step, *, compute=None):
    """Raw H_ij = -dF_i/dx_j (3N by 3N, eV/Å²). No ASR or symmetrization."""
    if compute is None:
        compute = model.compute
    n = len(cell)
    matrix = np.empty((3 * n, 3 * n))
    for index in range(3 * n):
        delta = np.zeros((n, 3))
        delta.flat[index] = step
        fp, fm = [
            compute(transformed(cell, np.eye(3), sign * delta), compute_stress=False)[1]
            for sign in (1, -1)
        ]
        matrix[:, index] = ((fm - fp) / (2 * step)).ravel()
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite Hessian")
    return matrix


def run_assessment(cell, potential, settings, folder):
    """Keep molecular torque separate from periodic crystal diagnostics."""
    from .presets import configure, evaluate, verdict

    controls = dict(settings)
    panel = controls.pop("benchmark", None)
    context = configure(cell,controls) if "preset" in controls else None
    hessian = controls.pop("hessian", False)
    repeats = controls.pop("repeats", None)
    vacuum = controls.pop("vacuum_scale", None)
    limits = controls.pop("limits", {})
    if type(hessian) is not bool:
        raise ValueError("hessian must be a boolean")
    if repeats is not None and (
        not isinstance(repeats, list)
        or len(repeats) != 3
        or any(
            type(n) is not int or n < 1 or (not periodic and n != 1)
            for n, periodic in zip(repeats, cell.pbc)
        )
        or max(repeats) == 1
    ):
        raise ValueError("Use three positive repeats and expand only periodic axes")
    if vacuum is not None and (
        type(vacuum) not in (float, int) or not 1 < vacuum < np.inf or all(cell.pbc)
    ):
        raise ValueError("Use vacuum_scale > 1 with nonperiodic axes")
    if not isinstance(limits, dict) or any(
        type(v) not in (float, int) or not 0 <= v < np.inf for v in limits.values()
    ):
        raise ValueError("Specify nonnegative finite assessment limits")
    report = run_physical(cell, potential, controls, folder)
    metrics = report["metrics"]
    e, f, s = potential.compute(cell.copy(), compute_stress=any(cell.pbc))
    metrics["net_force_ev_a"] = float(np.linalg.norm(f.sum(axis=0)))
    if not any(cell.pbc):
        r = cell.cartesian_coords
        metrics["torque_ev"] = float(np.linalg.norm(np.cross(r - r.mean(0), f).sum(0)))
    else:
        metrics["symmetry_stress_ev_a3"] = max(
            report["consistency"][k]["stress_eV_A3"]
            for k in ("rotation", "translation", "permutation")
        )
    if hessian:
        # Centered differences have a leading quadratic truncation term.
        # Richardson extrapolation cancels it for smooth forces only. Surface
        # the raw step dependence even if the extrapolated residual is tiny.
        step = controls.get("step_a", 1e-4)
        coarse = _hessian(cell, potential, step)
        fine = _hessian(cell, potential, step / 2)
        h = (4 * fine - coarse) / 3
        report["steps_a"] = [step, step / 2]
        metrics["hessian_step_change_ev_a2"] = float(abs(fine - coarse).max())
        metrics["reciprocity_ev_a2"] = float(abs(h - h.T).max())
        metrics["translation_ev_a2"] = float(
            abs(h.reshape(len(h), len(cell), 3).sum(1)).max()
        )
        report["hessian_ev_a2"] = h.tolist()
    if repeats:
        other, ids, _ = StructureBuilder.make_supercell(cell, repeats)
        energy, force, stress = potential.compute(other, compute_stress=True)
        metrics["repeat_energy_ev_atom"] = abs(energy / len(other) - e / len(cell))
        metrics["repeat_force_ev_a"] = float(abs(force - f[ids]).max())
        metrics["repeat_stress_ev_a3"] = float(abs(stress - s).max())
    if vacuum:
        other = cell.copy()
        # Scale only nonperiodic row vectors, holding Cartesian positions fixed.
        other.lattice = (
            np.where(np.asarray(cell.pbc)[:, None], 1.0, vacuum) * cell.lattice
        )
        other.cartesian_coords = cell.cartesian_coords.copy()
        energy, force, _ = potential.compute(other, compute_stress=False)
        metrics["vacuum_energy_ev_atom"] = abs(energy - e) / len(cell)
        metrics["vacuum_force_ev_a"] = float(abs(force - f).max())
    if context:
        evaluate(cell,potential,report,context,folder)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("Nonfinite assessment metric")
    if limits.keys() - metrics.keys():
        raise ValueError(
            f"Metrics unavailable for these probes: {sorted(limits.keys()-metrics.keys())}"
        )
    failed = sorted(k for k, v in limits.items() if metrics[k] > v)
    report.update(
        limits=limits,
        exceeded=failed,
        status="failed" if failed else ("passed" if limits else "diagnostic"),
    )
    if context:
        verdict(report,context)
    if panel is not None:
        from .live import benchmark
        if not isinstance(panel, dict):
            raise ValueError("Expected benchmark settings")
        report["benchmark"] = benchmark(cell, potential, panel)
    return report
