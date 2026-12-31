"""Solid-state NEB in the constant reference metric defined by BandCell."""

import numpy as np

from canvas.core.geometry import cell_with_pbc
from canvas.relax.gradients import _normalize_stress_tensor

from .interpolator import NEBInterpolator
from .result import NEBResult


def _initial_band(engine):
    cell = engine.cell
    band = np.linspace(cell.start, cell.end, engine.n_images + 2)
    if engine.interp_method == "linear" or engine.initial_structure.num_atoms == 1:
        return band

    def lattice(q):
        image = cell.image(engine.initial_structure, q)
        return cell_with_pbc(image.lattice, image.pbc)

    def distances(q):
        lat = lattice(q)
        inv = np.linalg.inv(cell.reference)
        return NEBInterpolator._compute_pairwise_mic_distances(
            q[:-2] @ inv @ lat, lat, np.linalg.inv(lat), engine.use_mic
        )[1]

    targets = np.linspace(distances(band[0]), distances(band[-1]), len(band))
    mask = engine.initial_structure.selective_mask
    for q, target in zip(band[1:-1], targets[1:-1]):
        lat = lattice(q)
        stretch = np.linalg.solve(cell.reference, lat)
        fitted = NEBInterpolator._fit_distances(
            q[:-2] @ stretch, target, lat, engine.use_mic, mask,
            engine.params["idpp_max_iters"], engine.params["idpp_tol"],
        ) @ np.linalg.inv(stretch)
        q[:-2] = fitted if mask is None else np.where(mask, fitted, cell.start[:-2])
    return band


def _evaluate(engine, band, endpoints, cache, active):
    """Evaluate the same E, F and tensile stress for serial and batched images."""
    from .transfer import observe

    observe(engine, active)
    # Both endpoints are fixed. Evaluate them once per run, including restarts.
    images = [engine.cell.image(engine.initial_structure, q) for q in band[1:-1]]
    pending = [images[i] for i in active]
    values = engine._evaluate_images(pending)
    if len(values) != len(pending):
        raise ValueError("Incomplete SSNEB batch")
    cache.update(zip(active, values))
    values = [cache[i] for i in range(len(images))]
    if not endpoints:
        for q in (band[0], band[-1]):
            image = engine.cell.image(engine.initial_structure, q)
            endpoints.append((image, engine.potential.compute(image)))
    images = [endpoints[0][0], *images, endpoints[1][0]]
    values = [endpoints[0][1], *values, endpoints[1][1]]
    engine.all_structures = images
    stresses, generalized = [], []
    for i, (image, value) in enumerate(zip(images, values)):
        if isinstance(value, (tuple, list)):
            energy, forces, stress = value[:3]
        else:
            energy, forces, stress = value.energy, value.forces, value.stress
        if np.shape(stress) not in ((3, 3), (6,), (9,)):
            raise ValueError("SSNEB requires a stress-capable potential")
        forces = np.asarray(forces, dtype=float)
        if (forces.shape != (image.num_atoms, 3) or not np.isfinite(energy)
                or not np.isfinite(forces).all() or not np.isfinite(stress).all()):
            raise ValueError("Invalid SSNEB energy, forces or stress")
        engine.energies[i] = energy
        engine.true_forces[i] = forces
        stresses.append(_normalize_stress_tensor(stress))
        generalized.append(engine.cell.force(image, forces, stresses[-1]))
    volumes = np.array([image.volume for image in images])
    return generalized, np.array(stresses), volumes


def run_band(engine):
    """Keep both endpoints fixed. Use H=E+PV for tangents and climbing."""
    cell = engine.cell
    band = engine.band_coordinates
    if band is None:
        band = _initial_band(engine)
        if engine.params["check_initial_path"]:
            from .validation import check_path

            engine.preparation["contacts_A"] = check_path(
                [cell.image(engine.initial_structure, q) for q in band],
                engine.params["min_distance_ratio"],
            )
    limit = engine.params["max_strain_step"] * cell.scale
    projector = engine.force_engine
    step = engine.start_step
    endpoints = []
    cache = {}
    active = np.arange(len(band)-2)
    while True:
        forces, stresses, volumes = _evaluate(engine, band, endpoints, cache, active)
        engine.band_coordinates = band
        engine._monitor_band(step, step)
        h = engine.energies + cell.pressure * volumes
        distances = np.linalg.norm(np.diff(band, axis=0), axis=(1, 2))
        tangents = projector.evaluate_tangents(band, h)
        if min(distances) < 1e-12 or any(np.linalg.norm(t) < 0.5 for t in tangents):
            raise ValueError("Degenerate SSNEB path. Check endpoints and atom order.")
        projected, perpendicular, peak = projector.project_forces(band, h, forces, False)
        engine.climbing_index = peak
        ready = (step > engine.climb_min_iters or
                 max(map(np.linalg.norm, perpendicular)) < engine.climb_force_threshold)
        climbing = (engine.climbing_image and ready and
                    h[peak] >= max(h[peak - 1], h[peak + 1]) - 1e-6)
        if projector.climbers:
            climbing = True
        if climbing:
            projected, perpendicular, peak = projector.project_forces(
                band, h, forces, True
            )
            engine.climbing_index = peak
        # Include spring imbalance to prevent a stationary but bunched band.
        residuals = np.array([
            cell.residual(image, force)
            for image, force in zip(engine.all_structures[1:-1], projected)
        ])
        fmax = max(np.linalg.norm(f[:-2], axis=1).max() for f in projected)
        converged = bool(fmax < engine.force_tol and max(residuals) < cell.tol
                         and (climbing or not engine.climbing_image))
        if engine._transfer_terminal and not converged:
            raise ValueError("Stored variable-cell band is no longer converged")
        if step == 1 or step % engine.print_interval == 0 or converged:
            print(f"SSNEB {step}: Fmax={fmax:.6g} eV/Å, "
                  f"cell={max(residuals):.6g} {cell.unit}, "
                  f"ΔH={max(h)-h[0]:.8f} eV, CI={peak if climbing else 'off'}")
        if converged or step >= engine.max_iters:
            engine._save_checkpoint(step, "completed" if converged else "running")
            break
        # Save evaluated coordinates, forces and optimizer state at one instant.
        engine._save_checkpoint(step, "running")
        from .dyneb import advance

        next_band, active = advance(engine, band, projected, stresses=residuals)
        next_band = np.asarray(next_band)
        delta = next_band - band
        strain_step = np.linalg.norm(delta[:, -2:], axis=(1, 2)).max()
        factor = limit / max(limit, strain_step)
        band = band + delta * factor
        engine.optimizer.velocities *= factor
        step += 1

    energy = engine.energies.copy()
    result = NEBResult(
        path_structures=engine.all_structures,
        reaction_coordinates=np.r_[0.0, np.cumsum(distances)],
        energies=energy, true_forces=engine.true_forces,
        projected_forces=[f[:-2] for f in projected],
        perp_forces=[f[:-2] for f in perpendicular],
        tangents=[t[:-2] for t in tangents], climbing_index=peak,
        climbing_active=bool(climbing), forward_barrier=max(energy) - energy[0],
        reverse_barrier=max(energy) - energy[-1],
        reaction_energy=energy[-1] - energy[0],
        fmax=engine.force_tol, is_converged=converged,
        enthalpies=h, stresses=stresses, volumes=volumes,
        cell_residuals=residuals, cell_residual_unit=cell.unit,
        cell_tolerance=cell.tol, target_pressure=engine.params["target_pressure"],
        enthalpy_slopes=np.array([
            -np.sum(f * t) for f, t in zip(forces[1:-1], tangents)
        ]),
    )
    if (engine.params["check_saddle"] and engine.climbing_image
            and not engine.params["multi_ci"]):
        from .validation import inspect_saddle

        result.saddle_check = inspect_saddle(engine, band, result)
    return result
