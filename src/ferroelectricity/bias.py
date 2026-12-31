"""Field continuation with a shared frozen network and physical cell tolerances."""

import numpy as np

from canvas.core.structure import write_extxyz
from canvas.polarization.normalization import normalize_dipole, periodic_measure
from canvas.relax.optimizer import StructureOptimizer


def response(struct, potential):
    """Return electric enthalpy and Cartesian polarization in dimensional SI."""
    r = potential.electric_response(struct, tensors=False)
    dipole = (
        r["polarization_e_a2"] * struct.volume if all(struct.pbc) else r["dipole_e_a"]
    )
    return r["energy_ev"], normalize_dipole(struct, dipole)


class _PolarOptimizer(StructureOptimizer):
    """Record accepted configurations only, excluding line search trials."""

    def _report_progress(self, step, *, finished=False):
        super()._report_progress(step, finished=finished)
        if not finished:
            energy, polar = response(self.struct, self.potential)
            self.samples.append(
                dict(step=int(step), energy_ev=energy, polarization=polar.tolist())
            )


def relax(struct, potential, p, *, history=False, refine=None):
    """Minimize fixed-field enthalpy, with no stress on vacuum directions."""
    dim, _ = periodic_measure(struct)
    axes = "".join(a for a, active in zip("xyz", struct.pbc) if active)
    mode = p["field_relax"]
    controls = dict(
        relax_mode=mode,
        relax_axes=axes,
        optimizer_type="lbfgs",
        force_tol=p["switch_force_tol"],
        relax_steps=p["switch_steps"],
        print_interval=0,
        traj_interval=0,
        output_structure="off",
        auto_plot=False,
    )
    if p.get("linear_response"):
        # Scaled gradients cannot certify Cartesian forces or shear stress.
        controls.update(grad_tol=1e-12, lbfgs_factor=1e-4)
    if mode == "both":
        key = {1: "axial_force_tol", 2: "in_plane_stress_tol", 3: "stress_tol"}[dim]
        controls[key] = p.get("field_cell_tol") or (0.001 if dim == 1 else 0.01)
    solver = (_PolarOptimizer if history else StructureOptimizer)(
        struct, potential, controls
    )
    if history:
        solver.samples = []
    final = solver.run()
    result = solver.result
    if not result.converged and refine is not None:
        return refine(solver, final)
    if (
        not result.converged
        or not result.final_fmax <= solver.fmax
        or (mode == "both" and not result.final_cell_residual <= solver.cell_tol)
    ):
        raise RuntimeError(
            f"Field {potential.electric_field} V/A did not converge: "
            f"{result.termination_reason}, Fmax={result.final_fmax:g} eV/A, "
            f"cell residual={result.final_cell_residual:g} {solver.cell_residual_unit}"
        )
    data = dict(
        fmax_ev_a=result.final_fmax,
        steps=result.total_steps,
        energy_ev=result.final_energy,
    )
    if mode == "both":
        data.update(
            cell_residual=result.final_cell_residual,
            cell_tol=solver.cell_tol,
            cell_residual_unit=solver.cell_residual_unit,
        )
    if history:
        energy, polar = response(final, potential)
        if abs(energy - result.final_energy) > 1e-8:
            raise RuntimeError(
                "Polarization and relaxed energy refer to different states"
            )
        data.update(polarization=polar.tolist(), ionic_history=solver.samples)
    return final, data


def field_point(struct, current, potential, p, direction, value):
    """Relax one signed field and retain the input frame for strain."""
    field = direction * value
    current, state = relax(current, potential.with_field(field), p, history=True)
    # Row lattices obey A = A0 F^T. Strain is relative to the input cell.
    ft = np.linalg.solve(struct.lattice, current.lattice)
    strain = 0.5 * (ft @ ft.T - np.eye(3))
    state.update(
        field_v_a=field.tolist(),
        strain=strain.tolist(),
        lattice_a=current.lattice.tolist(),
        positions_a=current.cartesian_coords.tolist(),
        measure=periodic_measure(current)[1],
    )
    return current, state


def run_bias(struct, potential, p, prefix, result):
    """Continue relaxed states in input order or trace independent sliding bands."""
    if not hasattr(potential, "with_field"):
        raise ValueError("Use MACE-Field for finite-field calculations")
    dim, _ = periodic_measure(struct)
    values = p.get("field_values")
    direction = np.asarray(p["field_direction"], dtype=float)
    base = np.asarray(potential.electric_field)
    if values is None:
        magnitude = float(np.linalg.norm(base))
        values = [magnitude]
        if magnitude:
            direction = base
    elif np.any(base):
        raise ValueError("Use field_values or electric_field, not both")
    direction = direction / np.max(np.abs(direction))
    direction /= np.linalg.norm(direction)
    result.update(
        fe_mode=p["fe_mode"],
        field_values_v_a=list(values),
        field_direction=direction.tolist(),
        states=[],
    )
    if p["fe_mode"] == "sliding":
        from canvas.ferroelectricity.sliding import sliding

        sliding(struct, potential, p, prefix, result, direction)
        return
    result.update(
        field_relax=p["field_relax"],
        dimension=dim,
        polarization_unit={1: "C", 2: "C/m", 3: "C/m²"}[dim],
    )
    if p["fe_mode"] == "hysteresis":
        from .hysteresis import run_loop

        run_loop(struct, potential, p, prefix, result, direction)
        return
    current = struct.copy()
    frames = []
    for value in values:
        current, state = field_point(
            struct, current, potential, p, direction, value
        )
        result["states"].append(state)
        frames.append(current)
    write_extxyz(
        f"{prefix}_field.extxyz",
        frames,
        energies=[x["energy_ev"] for x in result["states"]],
    )
    result.structure = current
