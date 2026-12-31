"""Check fixed-cell parent and wall minima with CANVAS harmonic phonons."""

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

from canvas.core.structure import Structure
from canvas.io.json_files import atomic_write
from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.gamma import signed_frequencies
from canvas.phonon.solver import StrictPhononSolver


# Match the existing wall saddle test. A marginal mode cannot certify a minimum.
ZERO_THZ = 1e-4


def _internal(matrix: np.ndarray, free: np.ndarray, weights: np.ndarray):
    """Project only rigid translations compatible with the Cartesian mask."""
    active = free.ravel()
    shifts = np.tile(np.eye(3), (len(free), 1))[:, free.all(axis=0)]
    shifts = (weights[:, None] * shifts)[active]
    if shifts.shape[0] == shifts.shape[1]:
        raise ValueError("No internal degrees of freedom for wall stability")
    basis = np.linalg.qr(shifts, mode="complete")[0][:, shifts.shape[1]:]
    block = matrix[np.ix_(active, active)]
    return basis.T @ block @ basis, basis


def spectrum(matrix: np.ndarray, masses: np.ndarray, free: np.ndarray) -> dict:
    """Project a mass-weighted 3N by 3N Gamma matrix onto mobile coordinates.

    For atomic masses M (amu), H = sqrt(M) D sqrt(M) is in eV/Angstrom^2.
    Remove allowed translations separately in the two metrics. The minimum
    curvature of H and the lowest frequency of D need not share an eigenvector.
    Convert the latter mode to a Cartesian unit vector in the input site order.
    """
    weights = np.sqrt(np.repeat(masses, 3))
    hessian = matrix * np.outer(weights, weights)
    cart, _ = _internal(hessian, free, np.ones_like(weights))
    dynamical, basis = _internal(matrix, free, weights)
    values, modes = np.linalg.eigh(dynamical)
    frequencies = signed_frequencies(values)
    curvature = float(np.linalg.eigvalsh(cart)[0])
    if not np.isfinite(curvature) or not np.isfinite(frequencies).all():
        raise ValueError("Nonfinite wall Gamma spectrum")
    mode = np.zeros_like(weights)
    mode[free.ravel()] = basis @ modes[:, 0]
    mode /= weights
    mode /= np.linalg.norm(mode)
    return dict(
        masses_amu=np.asarray(masses).tolist(),
        mobile_dof=int(free.sum()),
        translations_removed=int(free.all(axis=0).sum()),
        minimum_curvature_ev_a2=curvature,
        minimum_frequency_thz=float(frequencies[0]),
        frequencies_thz=frequencies.tolist(),
        imaginary_modes=int((frequencies < -ZERO_THZ).sum()),
        marginal_modes=int((abs(frequencies) <= ZERO_THZ).sum()),
        lowest_mode_cartesian=mode.reshape(-1, 3).tolist(),
        stable=bool(frequencies[0] > ZERO_THZ and curvature > 0),
    )


def check_pair(
    states: Iterable[Tuple[str, Structure]], model, p: dict, prefix: str, report: dict
) -> None:
    """Write both spectra before rejecting a pair. Never start a band on failure."""
    path = f"{prefix}_wall_stability.json"
    report.update(
        scope="fixed_cell_gamma",
        displacement_a=p["polar_displacement"],
        zero_thz=ZERO_THZ,
        status="checking",
    )
    results = report.setdefault("states", {})
    atomic_write(path, report)
    for tag, cell in states:
        # Apply ASR to the complete crystal, then restrict to the mobile subspace.
        primitive = cell.copy()
        primitive.selective_mask = np.ones_like(cell.selective_mask)
        checkpoint = f"{prefix}_{tag}_gamma_checkpoint.json"
        runner = DisplacementRunner(
            primitive,
            model,
            [1, 1, 1],
            disp_delta=p["polar_displacement"],
            asr_mode="reciprocal",
            checkpoint_file=checkpoint,
            resume_calc=bool(p.get("resume_calc") and Path(checkpoint).is_file()),
        )
        solver = StrictPhononSolver(runner.run(), quiet=True)
        matrix = solver.dynamical_matrix(np.zeros(3)).real
        results[tag] = spectrum(matrix, cell.masses, cell.selective_mask)
        atomic_write(path, report)
    failed = [
        f"{tag} ({state['minimum_frequency_thz']:.6g} THz)"
        for tag, state in results.items() if not state["stable"]
    ]
    report["status"] = "blocked" if failed else "stable"
    atomic_write(path, report)
    if failed:
        raise ValueError(
            f"Gamma minimum not established for {', '.join(failed)}. "
            f"Inspect the lowest Cartesian modes in {path} before migration."
        )


def diagnostic(fields: dict) -> dict:
    """Summarize only complete native Gamma evidence for a calculation receipt."""
    report = fields["stability"]
    states = report.get("states", {})
    required = ["parent_a", "parent_b"]
    migrating = fields.get("fe_mode") == "wall_migration"
    if migrating:
        required.extend(("start", "final"))
    missing = dict(status="not_assessed", scope="Incomplete wall Gamma evidence")
    if (report.get("scope") != "fixed_cell_gamma"
            or report.get("status") not in ("stable", "blocked")
            or set(states) != set(required)):
        return missing
    minima, stable = {}, {}
    for tag in required:
        row = states[tag]
        frequencies = row.get("frequencies_thz", [])
        count = row.get("mobile_dof", 0) - row.get("translations_removed", 0)
        if (not frequencies or len(frequencies) != count
                or not np.isfinite(frequencies).all()):
            return missing
        minima[tag] = float(min(frequencies))
        stable[tag] = bool(row.get("stable") and minima[tag] > ZERO_THZ
                           and row.get("minimum_curvature_ev_a2", 0) > 0)
    if all(stable.values()) and report["status"] != "stable":
        return missing
    path_ok = fields.get("status") == "path_converged" and bool(fields.get("migration"))
    passed = all(stable.values()) and (not migrating or path_ok)
    return dict(
        status="converged" if passed else "unconverged",
        wall_path_converged=path_ok if migrating else None,
        scope="Fixed-cell Gamma minima and, for migration, CI path convergence only",
        gamma_minima_thz=minima,
        gamma_stable=stable,
        source_fields=["stability", "status"] + (["migration"] if migrating else []),
    )
