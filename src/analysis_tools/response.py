"""Data-only response analyses. None of these tools open user-supplied paths."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np

from canvas.acoustics.engine import acoustic_waves
from canvas.anharmonic.modal import (
    allen_feldman, conductivity_decomposition, wigner_conductivity,
)
from canvas.anharmonic.quartic import fit_cell_quartic
from canvas.core.structure import Structure
from canvas.diffraction import debye_cluster, reverse_monte_carlo
from canvas.mode_coupling import strain_coupling
from canvas.ferroelectricity import (
    electrostriction,
    fit_cubic_landau,
    mechanical_caloric,
    phase_candidates,
    pyroelectric,
    series_capacitance,
    texture_charges,
    polar_order,
    octahedral_order,
    wall_pinning,
    wall_gradient,
)
from canvas.ferroelectricity.hysteresis import analyze
from canvas.phonon.mode_analysis import layer_modes
from canvas.phonon.response import optical_series
from canvas.phonon.topology import boundary_projection, gap_candidates, subspace_topology
from canvas.piezoelectricity.response import (
    internal_partition, paired_field_response, second_order,
)
from canvas.polarization import (
    born_path_contributions,
    curvature_response,
    dielectric_partition,
    dielectric_spectrum,
    flexoelectric_tensor,
    optical_derivative,
    planar_optics,
    unwrap_berry_path,
)
from canvas.qha import biaxial_expansion, modal_expansion, sheet_expansion
from canvas.sscha.result import centroid_curvature, seed_intervals
from canvas.unfolding.ensemble import configuration_spectrum
from canvas.vibronic.engine import emission


def _expansion(result, **options):
    """Supply the four QHA fields required by the modal sum."""
    inputs = {key: result[key] for key in ("temperatures", "v0_t", "b_t", "alpha_v")}
    return modal_expansion(SimpleNamespace(**inputs), **options)


def _phase(fixed_strain=None, **options):
    """Convert zero-based engineering component names from JSON object keys."""
    if fixed_strain is not None:
        if any(str(key) not in "0 1 2 3 4 5".split() for key in fixed_strain):
            raise ValueError("Use component keys 0 to 5.")
        fixed_strain = {int(k): value for k, value in fixed_strain.items()}
    return phase_candidates(fixed_strain=fixed_strain, **options)


def _reflectance(spectrum, exterior_relative, angle_deg):
    """Keep undefined bound-wave vectors separate from propagating data."""
    import numpy as np

    total = spectrum["total"]
    if isinstance(total, dict):
        total = np.asarray(total["real"]) + 1j * np.asarray(total["imag"])
    result = planar_optics(dict(spectrum, total=total), exterior_relative, angle_deg)
    q = result.pop("wavevector_per_m")
    result["bound_indices"] = np.flatnonzero(result["bound"])
    result["bound_wavevector_per_m"] = q.compressed()
    return result


def _texture(**options):
    """Expose the undefined solid angles and windings without inventing zeros."""
    import numpy as np

    result = texture_charges(**options)
    for key in ("charge", "winding"):
        grid = result.pop(key)
        result[key + "_indices"] = np.argwhere(~np.ma.getmaskarray(grid))
        result[key] = grid.compressed()
        result["shape"] = grid.shape
    return result


def _npz(record):
    """Pack only in-memory numeric arrays for the existing archive readers."""
    from io import BytesIO

    import numpy as np

    buf = BytesIO()
    arrays = {name: np.asarray(value) for name, value in record.items()}
    if any(x.dtype.hasobject for x in arrays.values()):
        raise ValueError("Object arrays cannot be used in analysis records.")
    np.savez(buf, **arrays)
    buf.seek(0)
    return buf


def _seeds(records):
    """Pool complete SSCHA trial records under the original identity checks."""
    return seed_intervals(_npz(trial) for trial in records)


def _channels(record, cuts_thz):
    """Null the undefined ballistic response while preserving its flag."""
    value = conductivity_decomposition(_npz(record), cuts_thz)
    for channel in value["channel_off_delta"].values():
        channel["delta"] = [None if invalid else tensor for invalid, tensor in
                            zip(channel["ballistic"], channel["delta"])]
    return value


def _cell(record):
    """Read a row-vector cell (Å) and ordered fractional coordinates."""
    return Structure(record["lattice"], record["frac_coords"], record["elements"])


def _configurations(host, members, q_coords_frac, frequency_grid_thz, sigma_thz):
    """Reconstruct the fields needed for ensemble statistics only."""
    primitive = _cell(host)
    rows = [
        SimpleNamespace(
            host_primitive=primitive, dynamic_supercell=_cell(row["cell"]),
            numerical_smearing_thz=row["numerical_smearing_thz"],
            gamma_only=row["gamma_only"], q_coords_frac=q_coords_frac,
            weights=row["weights"], freqs=row["freqs"],
        )
        for row in members
    ]
    return configuration_spectrum(rows, frequency_grid_thz, sigma_thz)


def _quartic(cell, displacement_a, residual_force_ev_a, directions, held_out, memory_mb):
    """Return ordered IFC4 archive contents without user-selected file paths."""
    with BytesIO() as stream:
        result = fit_cell_quartic(
            _cell(cell), displacement_a, residual_force_ev_a, directions,
            held_out=held_out, output_file=stream, memory_mb=memory_mb,
        )
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            result["archive"] = dict(data)
    return result


def _reverse(starts, targets, steps, seed, move_a, minimum_a,
             coordination_cutoff_a=None, exchange_sites=False):
    """Refine coordinates from in-memory profiles with no potential or file access."""
    if any(target["kind"] not in ("rdf", "debye") for target in targets):
        raise ValueError("Use in-memory RDF or Debye scattering data.")
    result = reverse_monte_carlo(
        [_cell(row) for row in starts], targets, steps=steps, seed=seed, move_a=move_a,
        minimum_a=minimum_a, coordination_cutoff_a=coordination_cutoff_a,
        exchange_sites=exchange_sites,
    )
    for row in result["candidates"]:
        cell = row.pop("structure")
        row["structure"] = dict(
            lattice=cell.lattice, elements=cell.elements, frac_coords=cell.frac_coords,
        )
    return result


TOOLS = {
    "paired_field_response": paired_field_response,
    "configuration_spectrum": _configurations,
    "fit_cell_quartic": _quartic,
    "reverse_monte_carlo": _reverse,
    "optical_series": optical_series,
    "polar_order": polar_order,
    "octahedral_order": octahedral_order,
    "wall_pinning": wall_pinning,
    "flexoelectric_tensor": flexoelectric_tensor,
    "debye_cluster": debye_cluster,
    "strain_coupling": strain_coupling,
    "allen_feldman": allen_feldman,
    "boundary_projection": boundary_projection,
    "gap_candidates": gap_candidates,
    "layer_modes": layer_modes,
    "seed_intervals": _seeds,
    "conductivity_decomposition": _channels,
    "acoustic_waves": acoustic_waves,
    "biaxial_expansion": biaxial_expansion,
    "born_path_contributions": born_path_contributions,
    "centroid_curvature": centroid_curvature,
    "curvature_response": curvature_response,
    "dielectric_partition": dielectric_partition,
    "dielectric_spectrum": dielectric_spectrum,
    "electrostriction": electrostriction,
    "fit_cubic_landau": fit_cubic_landau,
    "hysteresis_work": analyze,
    "internal_partition": internal_partition,
    "mechanical_caloric": mechanical_caloric,
    "modal_expansion": _expansion,
    "optical_derivative": optical_derivative,
    "phase_candidates": _phase,
    "planar_optics": _reflectance,
    "pyroelectric": pyroelectric,
    "second_order": second_order,
    "series_capacitance": series_capacitance,
    "sheet_expansion": sheet_expansion,
    "subspace_topology": subspace_topology,
    "texture_charges": _texture,
    "unwrap_berry_path": unwrap_berry_path,
    "vibronic_emission": emission,
    "wall_gradient": wall_gradient,
    "wigner_conductivity": wigner_conductivity,
}
