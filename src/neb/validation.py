"""Stationarity, initial geometry and constrained SSNEB curvature checks."""

import numpy as np
from scipy.linalg import null_space

from canvas.relax.gradients import _normalize_stress_tensor


def check_path(images, ratio):
    """Reject overlaps including periodic self images on the discrete band.

    Distances are relative to the shorter endpoint nearest-neighbor distance.
    This works for model LJ systems without assigning covalent radii to them.
    """
    from canvas.core.geometry import image_translations, minimum_image

    def nearest(s):
        if not np.isfinite(s.cartesian_coords).all() or s.volume < 1e-10:
            raise ValueError("Nonfinite coordinates or singular NEB cell")
        i, j = np.triu_indices(s.num_atoms, 1)
        r = s.cartesian_coords
        shortest = np.inf
        if len(i):
            dr = minimum_image(r[i] - r[j], s.lattice, s.pbc)
            shortest = np.min(np.linalg.norm(dr, axis=1))
        if any(s.pbc):
            radius = min(shortest, np.linalg.norm(
                s.lattice[np.asarray(s.pbc)], axis=1).min())
            if radius > 0:
                shifts = image_translations(s.lattice, s.pbc, radius, extent=0)
                vectors = shifts[shifts.any(axis=1)] @ s.lattice
                shortest = min(shortest, np.linalg.norm(vectors, axis=1).min())
        return shortest

    distances = [nearest(s) for s in images]
    cutoff = ratio * min(distances[0], distances[-1])
    for i, distance in enumerate(distances):
        if distance < cutoff or distance < 1e-8:
            raise ValueError(f"NEB image {i}: short contact {distance:.6g} Å")
    return [float(x) if np.isfinite(x) else None for x in distances]


def relax_endpoint(state, potential, params):
    """Use the existing optimizer, with no checkpoint or plot side effects."""
    from canvas.relax.optimizer import StructureOptimizer

    variable = params.get("variable_cell", False)
    slab = variable and sum(state.pbc) == 2
    if slab and tuple(state.pbc) != (True, True, False):
        raise ValueError("Automatic slab relaxation requires xy PBC")
    optimizer = StructureOptimizer(
        state, potential, params=dict(
            relax_mode="both" if variable else "positions",
            relax_cell=variable, relax_axes="xy" if slab else "xyz",
            force_tol=params["force_tol"], relax_steps=params["max_iters"],
            # A per-component gradient stop must resolve the vector force.
            grad_tol=min(1e-6, params["force_tol"] / 3),
            target_pressure=params.get("target_pressure", 0.),
            stress_tol=params.get("stress_tol", 0.01),
            in_plane_stress_tol=params["in_plane_stress_tol"] if slab else None,
            preserve_symmetry=False, auto_plot=False,
            print_interval=0, traj_interval=0, output_trajectory="off",
            output_structure="off",
        ),
    )
    optimizer.run()
    if not optimizer.result.converged:
        raise RuntimeError("NEB endpoint relaxation did not converge")
    return optimizer.result.final_structure


def _force(engine, q):
    """Compute minus the enthalpy gradient in the same metric as the band."""
    cell = engine.cell
    image = cell.image(engine.initial_structure, q)
    value = engine.potential.compute(image)
    if isinstance(value, (tuple, list)):
        _, f, stress = value[:3]
    else:
        f, stress = value.forces, value.stress
    if stress is None or not np.isfinite(stress).all() or not np.isfinite(f).all():
        raise ValueError("SSNEB validation requires finite forces and stress")
    return cell.force(image, np.asarray(f), _normalize_stress_tensor(stress))


def check_endpoints(engine):
    """Test free Cartesian forces and active physical stress before interpolation."""
    for index, state in enumerate((engine.initial_structure, engine.final_structure)):
        if engine.cell:
            q = (engine.cell.start, engine.cell.end)[index]
            image = engine.cell.image(engine.initial_structure, q)
            force = _force(engine, q)
            if engine.cell.residual(image, force) > engine.cell.tol:
                raise ValueError(f"NEB endpoint {index} exceeds cell tolerance")
            force = force[:-2]
        else:
            _, force = engine._evaluate_structure(state)
        maximum = np.max(np.linalg.norm(force, axis=1))
        if not np.isfinite(maximum) or maximum > engine.force_tol:
            raise ValueError(f"NEB endpoint {index} force {maximum:.6g} eV/Å")


def _active_basis(engine, mask=None):
    """Orthonormal columns in flattened (N+2,3) band coordinates in Å."""
    if mask is None:
        mask = engine.initial_structure.selective_mask
    n = mask.size
    # Allocate only selected columns for a small vibrating region.
    mobile = np.flatnonzero(mask)
    free = np.zeros((n, len(mobile)))
    free[mobile, np.arange(len(mobile))] = 1.
    # A rigid translation remains a symmetry only on fully mobile axes.
    translations = np.tile(np.eye(3), (len(mask), 1))[:, mask.all(axis=0)]
    # No translation symmetry survives a fully pinned reference atom.
    # Avoid LAPACK SVD on a zero-row matrix on older SciPy builds.
    atoms = free @ null_space(translations.T @ free) if translations.size else free
    if engine.cell is None:
        return atoms
    # Project the six orthonormal Mandel axes onto the actual periodic plane.
    from canvas.relax.gradients import mandel_voigt_to_symmetric_tensor as tensor
    cell = engine.cell
    projected = np.array([cell.pack(tensor(e)).ravel() for e in np.eye(6)])
    _, singular, rows = np.linalg.svd(projected / cell.scale)
    strain = rows[singular > 0.5]
    basis = np.zeros((n + 6, atoms.shape[1] + len(strain)))
    basis[:n, :atoms.shape[1]] = atoms
    basis[n:, atoms.shape[1]:] = strain.T
    return basis


def projected_hessian(engine, q, basis, step):
    """Differentiate forces only along active, translation-free directions."""
    if not basis.shape[1]:
        raise ValueError("No internal degrees of freedom for saddle validation")

    from .curvature import columns

    hessian = columns(engine, q, basis, step)
    asym = float(np.linalg.norm(hessian - hessian.T, ord=2))
    return (hessian + hessian.T) / 2, asym


def inspect_saddle(engine, band, result):
    """Count unstable directions of E+PV, not mass-weighted frequencies."""
    if not result.is_converged or not result.climbing_active:
        return {"status": "not_converged"}
    peak = result.climbing_index
    if result.enthalpies[peak] < max(result.enthalpies):
        return {"status": "peak_not_highest"}
    basis = _active_basis(engine)
    step = engine.params["vib_step_size"]
    tol = engine.params["curvature_tol"]
    records = {}
    valid = True
    for label, index, expected in (("initial", 0, 0), ("saddle", peak, 1),
                                   ("final", -1, 0)):
        q = band[index]
        image = result.path_structures[index]
        f = engine.cell.force(image, result.true_forces[index], result.stresses[index])
        fmax = float(np.max(np.linalg.norm(f[:-2], axis=1)))
        residual = float(engine.cell.residual(image, f))
        hessian, asym = projected_hessian(engine, q, basis, step)
        values = np.linalg.eigvalsh(hessian)
        negative = int(np.count_nonzero(values < -tol))
        resolved = bool(np.min(abs(values)) > max(tol, asym))
        passed = (resolved and negative == expected and fmax <= engine.force_tol
                  and residual <= engine.cell.tol)
        valid &= passed
        records[label] = dict(
            image=index % len(band), eigenvalues=values.tolist(),
            negative=negative, asymmetry=asym, resolved=resolved,
            force_max=fmax, cell_residual=residual, passed=passed,
        )
    return dict(status="first_order" if valid else "unverified", points=records,
                step=step, tolerance=tol, units="eV/Å²",
                cell_residual_unit=engine.cell.unit, force_unit="eV/Å")
