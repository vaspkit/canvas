"""Fixed-cell lattice stability at a relaxed point on the loading path."""

from pathlib import Path

import numpy as np

from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.gamma import signed_frequencies
from canvas.phonon.solver import StrictPhononSolver


def _lowest_internal(matrix, free, weights):
    """Remove only rigid translations allowed by the Cartesian constraints."""
    active = free.ravel()
    shifts = np.tile(np.eye(3), (len(free), 1))[:, free.all(axis=0)]
    shifts = (weights[:, None] * shifts)[active]
    if shifts.shape[0] == shifts.shape[1]:
        return None
    basis = np.linalg.qr(shifts, mode="complete")[0][:, shifts.shape[1] :]
    reduced = matrix[np.ix_(active, active)]
    return float(np.linalg.eigvalsh(basis.T @ reduced @ basis)[0])


def sample_stability(struct, potential, params, checkpoint, step, strain):
    """Use one set of compact IFCs for Gamma and all commensurate q points."""
    reps = (
        params["stability_supercell"]
        if params["stability_check"] == "phonon"
        else [1] * 3
    )
    free = np.asarray(struct.selective_mask, dtype=bool)
    weights = np.sqrt(np.repeat(struct.masses, 3))
    primitive = struct.copy()
    # Displace every site before restricting the full Hessian to mobile DOFs.
    primitive.selective_mask = np.ones_like(free)
    runner = DisplacementRunner(
        primitive,
        potential,
        reps,
        disp_delta=params["stability_displacement"],
        asr_mode="reciprocal",
        resume_calc=params["resume_calc"] and Path(checkpoint).is_file(),
        checkpoint_file=checkpoint,
    )
    runner.derivative_method = params.get("derivative_method", "finite_difference")
    solver = StrictPhononSolver(runner.run(), quiet=True)
    gamma = solver.dynamical_matrix(np.zeros(3)).real
    hessian = gamma * np.outer(weights, weights)
    curvature = _lowest_internal(hessian, free, np.ones_like(weights))
    eigenvalue = _lowest_internal(gamma, free, weights)
    frequency = None if eigenvalue is None else float(signed_frequencies(eigenvalue))

    lowest = None
    location = [None] * 3
    active = np.ix_(free.ravel(), free.ravel())
    for index in np.ndindex(*reps):
        if not any(index):
            continue
        q = np.array(index) / reps
        matrix = solver.dynamical_matrix(q @ struct.reciprocal_lattice)
        value = float(signed_frequencies(np.linalg.eigvalsh(matrix[active])[0]))
        if lowest is None or value < lowest:
            lowest, location = value, q.tolist()

    modes = [v for v in (frequency, lowest) if v is not None]
    if not np.all(np.isfinite(modes)):
        raise ValueError("Non-finite tensile stability frequency")
    unstable = int(min(modes) < -params["stability_imag_tol"]) if modes else None
    return [step, float(strain), curvature, frequency, lowest, *location, unstable]
