"""Paired small strains, fixed-cell ionic minima and reduced-field relaxation."""

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.geometry import minimum_image
from canvas.ferroelectricity.bias import relax, response
from canvas.polarization.normalization import periodic_measure
from canvas.soec.deformations import (
    apply_affine_strain,
    stress_tensor_to_voigt,
    voigt_to_strain_tensor,
)

from .tensors import LABELS, components, engineering


def controls(p, mode):
    """Share the same physical stopping criteria with field relaxation."""
    return dict(
        linear_response=True,
        field_relax=mode,
        switch_force_tol=p["force_tol"],
        switch_steps=p["relax_steps"],
        field_cell_tol=p["stress_tol"],
    )


def _refine(solver, initial):
    """Polish only stalled near-equilibria, without trusting tiny energy changes."""
    from scipy.sparse.linalg import LinearOperator, gmres

    result = solver.result
    remaining = solver.maxiter - result.total_steps
    message = (
        f"{result.termination_reason}, force={result.final_fmax:g} eV/A, "
        f"cell={result.final_cell_residual:g} {solver.cell_residual_unit}"
    )
    if result.final_fmax > 10 * solver.fmax or (
        solver.relax_cell and result.final_cell_residual > 10 * solver.cell_tol
    ):
        raise RuntimeError("Response relaxation did not converge: " + message)
    ids = components(initial) if solver.relax_cell else []
    current = initial
    for iteration in range(1, min(remaining, 3) + 1):

        def evaluate(x):
            strain = np.zeros(6)
            strain[ids] = x[: len(ids)]
            trial = apply_affine_strain(current, strain)
            # Remove translational null modes by fixing the last internal shift.
            dr = np.zeros_like(trial.cartesian_coords)
            dr[:-1] = x[len(ids) :].reshape(-1, 3)
            trial.cartesian_coords = trial.cartesian_coords + dr
            energy, force, stress = solver._evaluate_potential(trial)
            gradient = np.r_[
                stress_tensor_to_voigt(stress)[ids]
                * trial.volume
                / EV_PER_ANGSTROM_CUBED_TO_GPA,
                -force[:-1].ravel(),
            ]
            return gradient, energy, force, stress, trial

        size = len(ids) + 3 * (initial.num_atoms - 1)
        gradient, energy, *_ = evaluate(np.zeros(size))
        if not size or not np.any(gradient):
            break

        def product(direction):
            step = 1e-6 / max(np.linalg.norm(direction), 1e-20)
            return (evaluate(direction * step)[0] - gradient) / step

        tangent = LinearOperator((size, size), matvec=product, dtype=float)
        dx, status = gmres(tangent, -gradient, rtol=1e-3, maxiter=2)
        if status or np.max(abs(dx)) > 1e-4:
            break
        _, updated, forces, stress, trial = evaluate(dx)
        if updated > energy + 64 * np.spacing(max(1.0, abs(energy))):
            break
        current = trial
        if solver._is_converged(forces, stress):
            data = dict(
                steps=result.total_steps + iteration,
                energy_ev=updated,
                fmax_ev_a=solver.curr_f,
                refinement_steps=iteration,
                first_stop=message,
            )
            if ids:
                data.update(
                    cell_residual=solver.curr_smax,
                    cell_tol=solver.cell_tol,
                    cell_residual_unit=solver.cell_residual_unit,
                )
            return current, data
    raise RuntimeError("Unresolved force or stress after refinement: " + message)


def minimize(cell, potential, settings):
    """Retain the same physical thresholds in both stages."""
    return relax(cell, potential, settings, refine=_refine)


def pull_back(gradient, polarization):
    """Map a polar density to the reference cell, including area for sheets."""
    return np.linalg.det(gradient) * np.linalg.solve(gradient, polarization)


def nonaffine(reference, final, gradient):
    """Map by ion identity, unwrap each displacement and remove rigid drift."""
    if list(reference.elements) != list(final.elements):
        raise ValueError("Changed atom identity")
    predicted = reference.cartesian_coords @ gradient.T
    delta = minimum_image(final.cartesian_coords - predicted, final.lattice, final.pbc)
    delta -= delta.mean(axis=0)
    if np.max(np.linalg.norm(delta, axis=1)) > 0.25:
        raise ValueError("Nonaffine displacement exceeds 0.25 A. Check polar branch")
    return np.linalg.solve(gradient, delta.T).T


def point(ref, cell, potential, ids, gradient):
    """Measure physical stress and the two polarization conventions at one state."""
    energy, force, stress = potential.compute(cell, True, True)
    _, polar = response(cell, potential)
    if stress is None or force is None or np.shape(polar) != (3,):
        raise ValueError("Stress, forces and polarization are required")
    dim, measure = periodic_measure(cell)
    sigma = stress_tensor_to_voigt(stress)[ids]
    if dim == 2:
        sigma *= cell.volume * 0.1 / measure
    if not np.isfinite(np.r_[energy, np.ravel(force), sigma, polar]).all():
        raise ValueError("Nonfinite field response")
    return dict(
        energy_ev=float(energy),
        fmax_ev_a=float(np.max(np.linalg.norm(force, axis=1))),
        lattice_a=cell.lattice.tolist(),
        positions_a=cell.cartesian_coords.tolist(),
        internal_a=nonaffine(ref, cell, gradient).tolist(),
        stress=sigma.tolist(),
        improper=polar.tolist(),
        proper=pull_back(gradient, polar).tolist(),
    )


def sample(ref, potential, ids, selected, p, rows):
    """Evaluate both signs independently from the very same zero-field phase."""
    amplitude = p["strain_amplitude"]
    magnitudes = [amplitude] if p["strain_points"] == 3 else [amplitude / 2, amplitude]
    for col in selected:
        index = ids[col]
        for value in sorted([sign * a for a in magnitudes for sign in (-1, 1)]):
            eta = np.eye(6)[index] * value
            gradient = np.eye(3) + voigt_to_strain_tensor(eta)
            cell = apply_affine_strain(ref, eta)
            row = dict(direction=LABELS[index], strain=value)
            rows.append(row)
            if p["calculate_clamped"]:
                row["clamped"] = point(ref, cell, potential, ids, gradient)
            if p["calculate_relaxed"]:
                relaxed, state = minimize(cell, potential, controls(p, "positions"))
                if not np.allclose(
                    relaxed.lattice, ref.lattice @ gradient.T, atol=1e-12, rtol=0
                ):
                    raise RuntimeError("Ionic minimization changed the imposed strain")
                row["relaxed"] = point(ref, relaxed, potential, ids, gradient)
                row["relaxed"]["steps"] = state["steps"]
                if "first_stop" in state:
                    row["relaxed"].update(state)


class ReducedField:
    """Fixed E0 = F^T E adds the symmetric part of E tensor P to Cauchy stress."""

    def __init__(self, ref, potential, field):
        self.potential = potential
        self.reference = ref
        self.electric_field = field

    def applied(self, cell):
        """Solve A E = A0 E0 in the current Cartesian frame."""
        return np.linalg.solve(
            cell.lattice, self.reference.lattice @ self.electric_field
        )

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Differentiate the electric enthalpy at fixed reference field."""
        field = self.applied(struct)
        model = self.potential.with_field(field)
        energy, force, stress = model.compute(struct, compute_forces, compute_stress)
        if compute_stress:
            r = model.electric_response(struct, tensors=False)
            density = (
                r["polarization_e_a2"]
                if all(struct.pbc)
                else r["dipole_e_a"] / struct.volume
            )
            extra = np.outer(field, density)
            stress = stress + (extra + extra.T) / 2
        return energy, force, stress


def converse(ref, potential, p, ids):
    """Differentiate zero-stress Green strains with respect to reference fields."""
    step = p["field_step"]
    states = []
    for axis in np.eye(3):
        for sign in (-1, 1):
            model = ReducedField(ref, potential, axis * sign * step)
            # Resolve small field-induced strains even if the reference is
            # already within the user's coarser equilibrium tolerances.
            tolerances = controls(p, "both")
            tolerances["switch_force_tol"] = min(1e-7, p["force_tol"])
            tolerances["field_cell_tol"] = min(5e-6, p["stress_tol"])
            relaxed, state = minimize(ref.copy(), model, tolerances)
            ft = np.linalg.solve(ref.lattice, relaxed.lattice)
            strain = engineering((ft @ ft.T - np.eye(3)) / 2)[ids]
            nonaffine(ref, relaxed, ft.T)
            states.append(
                dict(
                    state,
                    field_v_a=model.applied(relaxed).tolist(),
                    field0_v_a=model.electric_field.tolist(),
                    strain=strain.tolist(),
                    lattice_a=relaxed.lattice.tolist(),
                    positions_a=relaxed.cartesian_coords.tolist(),
                )
            )
    strain = np.array([row["strain"] for row in states])
    # 1 angstrom/V = 100 pm/V.
    return states, 100 * (strain[1::2] - strain[::2]) / (2 * step)


def field_charges(ref, potential, step):
    """Measure Z*[ion,field,displacement] in e from force slopes at fixed ions."""
    slopes = []
    for axis in np.eye(3):
        forces = [np.asarray(potential.with_field(axis * sign * step)
                            .compute(ref, True, False)[1], float) for sign in (-1, 1)]
        if np.shape(forces) != (2, ref.num_atoms, 3) or not np.isfinite(forces).all():
            raise ValueError("Nonfinite or missing forces for field derivative.")
        slopes.append((forces[1] - forces[0]) / (2 * step))
    return np.stack(slopes, axis=1)
