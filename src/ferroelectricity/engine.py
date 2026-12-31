"""Evaluate fixed-strain polar paths and relaxed CI-NEB barriers."""

import numpy as np

from canvas.ferroelectricity.schema import resolve_ferroelectricity_params
from canvas.io.config_paths import check_results
from canvas.io.json_files import atomic_write
from canvas.io.plot_config import load_plot_config
from canvas.polarization.engine import E_A2_TO_C_M2, linear_change, mapped_path


class PolarPath(dict):
    """Keep the JSON mapping API and expose structures to downstream steps."""

    def attach(self, pair, prefix):
        """Save both endpoints in their original atom order."""
        self.negative_structure, self.positive_structure = pair
        for name, struct in zip(("minus", "plus"), pair):
            struct.to_poscar(f"{prefix}_{name}.vasp")


def run_ferroelectricity(struct, potential, params=None):
    """Measure relative energies per input cell and optional polarization changes."""
    if (params or {}).get("fe_mode") in ("domain_wall", "wall_migration"):
        from .walls import run_walls

        p = resolve_ferroelectricity_params(params)
        check_results(dict(p, task_type="ferroelectricity"))
        prefix = str(p.get("output_prefix", "canvas"))
        result = PolarPath()
        run_walls(struct, potential, p, prefix, result)
        return publish(result, prefix, p)
    if (params or {}).get("fe_mode") in ("phase_transition", "electrocaloric"):
        from .field_grid import run_grid

        p = resolve_ferroelectricity_params(params)
        check_results(dict(p, task_type="ferroelectricity"))
        prefix = str(p.get("output_prefix", "canvas"))
        return publish(PolarPath(run_grid(struct, potential, p, prefix)), prefix, p)
    if (params or {}).get("fe_mode") in ("temperature_scan", "local_polarization"):
        p = resolve_ferroelectricity_params(params)
        check_results(dict(p, task_type="ferroelectricity"))
        prefix = str(p.get("output_prefix", "canvas"))
        if p["fe_mode"] == "temperature_scan":
            from .thermal import temperature_scan

            result = temperature_scan(struct, potential, p, prefix)
        else:
            from .domains import local_polarization

            result = local_polarization(struct, potential, p, prefix)
        return publish(PolarPath(result), prefix, p)
    if (params or {}).get("fe_mode") in ("field_scan", "sliding", "hysteresis"):
        from canvas.ferroelectricity.bias import run_bias

        p = resolve_ferroelectricity_params(params)
        check_results(dict(p, task_type="ferroelectricity"))
        prefix = str(p.get("output_prefix", "canvas"))
        result = PolarPath()
        run_bias(struct, potential, p, prefix, result)
        return publish(result, prefix, p)
    if not all(struct.pbc):
        raise ValueError("Ferroelectric paths require 3D periodic bulk structures")
    p = resolve_ferroelectricity_params(params)
    check_results(dict(p, task_type="ferroelectricity"))
    ref, delta, born = mapped_path(struct, p)
    # The input owns site identities and masses. Only coordinates come from
    # the mapped reference, including in two-branch workflows.
    reference_xyz = ref.cartesian_coords.copy()
    ref = struct.copy()
    ref.cartesian_coords = reference_xyz
    mode = p["fe_mode"]
    prefix = str(p.get("output_prefix", "canvas"))
    if mode == "soft_mode":
        from canvas.ferroelectricity.soft import distortion

        delta, soft = distortion(ref, potential, p, prefix)
    if np.max(np.abs(delta - delta.mean(axis=0))) < 1e-10:
        raise ValueError("No internal distortion relative to polar_reference")
    direct = hasattr(potential, "electric_response")
    if direct and born is not None:
        raise ValueError("Omit born_file for a direct response")
    if mode == "landau" and not direct and born is None:
        raise ValueError(
            "A Landau fit requires polarization from mace_field or born_file"
        )
    if mode == "switching":
        from canvas.ferroelectricity.switching import switching

        data, pair = switching(ref, delta, born, potential, p, prefix)
        result = PolarPath(data, volume_a3=float(ref.volume))
        if direct:
            result["field_v_a"] = list(potential.electric_field)
        result.attach(pair, prefix)
        return publish(result, prefix, p)
    extent = p["path_extent"]
    grid = np.linspace(-extent, extent, p["path_points"])
    center = len(grid) // 2
    grid[center] = 0.0
    energies, polarizations = [], []
    image = ref.copy()
    for amplitude in grid:
        image.cartesian_coords = ref.cartesian_coords + amplitude * delta
        if direct:
            response = potential.electric_response(image, tensors=False)
            energy = response["energy_ev"]
            polarizations.append(response["polarization_e_a2"] * E_A2_TO_C_M2)
        else:
            energy = potential.compute(image, False, False)[0]
            if born is not None:
                polarizations.append(linear_change(born, amplitude * delta, ref.volume))
        if not np.isfinite(energy):
            raise ValueError(f"Nonfinite energy at amplitude {amplitude}")
        energies.append(float(energy))

    offsets = (np.array(energies) - energies[center]) * 1000
    result = PolarPath(
        amplitude=grid.tolist(),
        energy_ev=energies,
        delta_energy_mev_cell=offsets.tolist(),
        volume_a3=float(ref.volume),
        method=(
            "field" if direct else "linear_born" if born is not None else "energy_only"
        ),
    )
    if direct:
        result["field_v_a"] = list(potential.electric_field)
    if polarizations:
        result["delta_p_c_m2"] = (
            np.array(polarizations) - polarizations[center]
        ).tolist()
    left = int(np.argmin(offsets[:center]))
    right = int(center + 1 + np.argmin(offsets[center + 1 :]))
    if 0 < left and right < len(grid) - 1 and max(offsets[left], offsets[right]) < 0:
        result["sampled_minima"] = [
            dict(amplitude=float(grid[i]), depth_mev_cell=float(-offsets[i]))
            for i in (left, right)
        ]
        if polarizations:
            result["sampled_half_switch_c_m2"] = (
                (polarizations[right] - polarizations[left]) / 2
            ).tolist()
    if mode == "landau":
        from canvas.ferroelectricity.landau import fit_landau

        result["landau"] = fit_landau(result)
    if mode == "soft_mode":
        result["soft_mode"] = soft
        pair = [ref.copy(), ref.copy()]
        for image, sign in zip(pair, (-1, 1)):
            image.cartesian_coords = ref.cartesian_coords + sign * delta
        result.attach(pair, prefix)
    return publish(result, prefix, p)


def publish(result, prefix, p):
    """Save one data record and individual figures for each property."""
    atomic_write(f"{prefix}_ferroelectricity.json", result)
    config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
    if config["auto_plot"]:
        from canvas.ferroelectricity.plotter import plot_path

        plot_path(result, prefix, config)
    return result
