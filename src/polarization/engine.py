"""Cartesian electric response along a mapped periodic distortion."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.io.config_paths import check_results
from canvas.io.json_files import atomic_write
from canvas.phonon.nac import WangNAC
from canvas.polarization.normalization import (
    CHANGE_KEYS,
    E_A2_TO_C_M2,
    normalize_dipole,
    periodic_measure,
)
from canvas.polarization.schema import resolve_polarization_params


def mapped_path(struct, params):
    """Return the reference, nearest-image Cartesian shifts and optional Z*."""
    dim, _ = periodic_measure(struct)
    if dim < 3 and (
        params.get("export_born") or params.get("response_mode") in ("lattice", "full")
    ):
        raise ValueError("BORN export and lattice response require 3D periodicity")
    ref = Structure.from_file(params["polar_reference"], backend=None)
    if hasattr(ref, "_pbc") and tuple(ref.pbc) != tuple(struct.pbc):
        raise ValueError("polar_reference periodic axes must match the input")
    ref.pbc = struct.pbc
    if list(struct.elements) != list(ref.elements) or not np.allclose(
        struct.lattice, ref.lattice, rtol=0, atol=1e-8
    ):
        raise ValueError("polar_reference must match lattice and atom order")
    delta = minimum_image(
        struct.cartesian_coords - ref.cartesian_coords, ref.lattice, ref.pbc
    )
    born = None
    if params.get("born_file"):
        born = WangNAC.from_file(params["born_file"]).born
        if len(born) != ref.num_atoms:
            raise ValueError("born_file must contain one tensor per reference atom")
    return ref, delta, born


def linear_change(born, delta, volume):
    """Contract Z*[atom, polarization, displacement] with shifts in Å."""
    return E_A2_TO_C_M2 * np.einsum("iab,ib->a", born, delta) / volume


def run_polarization(struct, potential, params=None):
    """Report the change from a reference at the same applied field."""
    p = resolve_polarization_params(params)
    check_results(dict(p, task_type="polarization", pbc_dimension=sum(struct.pbc)))
    ref, delta, born = mapped_path(struct, p)
    dim, measure = periodic_measure(ref)
    result = {("length_a", "area_a2", "volume_a3")[dim - 1]: measure}
    if dim < 3:
        result.update(dimension=dim, pbc=np.asarray(ref.pbc).tolist())
    if hasattr(potential, "electric_response"):
        if born is not None:
            raise ValueError("Omit born_file for a direct response")
        response = potential.electric_response(struct)
        baseline = potential.electric_response(ref, tensors=False)
        if dim == 3:
            change = E_A2_TO_C_M2 * (
                response["polarization_e_a2"] - baseline["polarization_e_a2"]
            )
            result["dielectric_clamped"] = response["dielectric"].tolist()
        else:
            dipole = response["dipole_e_a"]
            change = normalize_dipole(ref, dipole - baseline["dipole_e_a"])
            result.update(
                dipole_e_a=dipole.tolist(),
                reference_dipole_e_a=baseline["dipole_e_a"].tolist(),
                polarizability_e_a2_v=response["polarizability_e_a2_v"].tolist(),
            )
        born = response["born_e"]
        result.update(
            method="field",
            field_v_a=list(potential.electric_field),
            energy_ev=response["energy_ev"],
        )
    elif born is not None:
        change = normalize_dipole(ref, np.einsum("iab,ib->a", born, delta))
        result.update(
            method="linear_born",
            energy_ev=float(potential.compute(struct, False, False)[0]),
        )
    else:
        raise ValueError("polarization requires mace_field or a full born_file")
    result[CHANGE_KEYS[dim]] = change.tolist()
    if dim == 2:
        result["delta_p_pc_m"] = (change * 1e12).tolist()
    result.update(
        born_e=born.tolist(),
        charge_sum_e=born.sum(axis=0).tolist(),
    )
    from canvas.io.plot_config import load_plot_config
    from canvas.polarization.born import checked_nac, verify_response, write_born

    prefix = p.get("output_prefix", "canvas")
    if p.get("export_born") or p["response_mode"] in ("lattice", "full"):
        if p.get("born_file"):
            nac = WangNAC.from_file(p["born_file"], p["lo_direction"])
        else:
            nac = checked_nac(born, response["dielectric"], p["lo_direction"])
    if p["response_mode"] in ("verify", "full"):
        result["verification"] = verify_response(
            struct, potential, response, p["polar_displacement"], p["field_step"]
        )
    if p.get("export_born"):
        write_born(f"{prefix}_BORN", nac)
    if p["response_mode"] in ("lattice", "full"):
        from canvas.polarization.lattice import gamma_response

        result["lattice"], _ = gamma_response(
            struct, potential, nac, p["polar_displacement"], prefix
        )
    atomic_write(f"{prefix}_polarization.json", result)
    cfg = load_plot_config(p, launch_dir=p.get("__config_directory__"))
    if cfg["auto_plot"]:
        from canvas.polarization.plotter import plot_response

        plot_response(result, prefix, cfg)
    return result
