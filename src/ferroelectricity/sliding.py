"""Use zero-field GSFE registries to seed full-atom sliding CI-NEB bands."""

import numpy as np
from scipy.ndimage import minimum_filter

from canvas.core.geometry import minimum_image
from canvas.core.structure import write_extxyz
from canvas.ferroelectricity.bias import relax, response
from canvas.ferroelectricity.switching import climb
from canvas.gsfe.engine import GSFEngine
from canvas.gsfe.mep import GSFEMEPSolver
from canvas.gsfe.result import EV_PER_ANG2_TO_MJ_PER_M2
from canvas.io.json_files import read_json


def surface_data(raw, basis):
    """Require the complete, ordered periodic mesh for the input slab."""
    if (
        raw["normal_axis"] != "z"
        or raw["slip_axes"] != ["x", "y"]
        or raw["relax_mode"] != "rigid"
        or raw["field_v_a"] != [0.0, 0.0, 0.0]
    ):
        raise ValueError("Use a rigid, zero-field xy GSFE polarization surface")
    shape = raw["grid_shape"]
    if (
        len(shape) != 2
        or any(type(n) is not int or n < 3 for n in shape)
        or shape[0] * shape[1] != len(raw["energy_ev"])
    ):
        raise ValueError("Expected a complete periodic mesh of at least 3 by 3")
    area = abs(np.linalg.det(basis))
    uv = np.indices(shape).reshape(2, -1).T / np.asarray(shape)
    energy = np.asarray(raw["energy_ev"], float)
    polar = np.asarray(raw["polarization_pc_m"], float)
    if (
        energy.shape != (len(uv),)
        or polar.shape != (len(uv), 3)
        or not np.isfinite(energy).all()
        or not np.isfinite(polar).all()
    ):
        raise ValueError("Expected one finite energy and polarization vector per node")
    gamma = (energy - energy.min()) * EV_PER_ANG2_TO_MJ_PER_M2 / area
    for key, expected in (
        ("area_a2", area),
        ("shift_fractional", uv),
        ("shift_cartesian_a", uv @ basis),
        ("gamma_mj_m2", gamma),
    ):
        values = np.asarray(raw[key], float)
        if values.shape != np.shape(expected) or not np.allclose(
            values, expected, atol=1e-9, rtol=1e-10
        ):
            raise ValueError(f"Inconsistent GSFE {key}, check the structure and mesh")
    return uv, energy, gamma.reshape(shape), polar


def endpoint_nodes(gamma, pz):
    """Select the lowest sampled local minimum for each resolved normal sign."""
    minimum = minimum_filter(gamma, size=3, mode="wrap")
    local = (gamma <= minimum + 1.0e-10).ravel()
    indices = []
    for sign in (-1, 1):
        nodes = np.flatnonzero(local & (sign * pz > 1.0e-6))
        if not nodes.size:
            raise ValueError("No sampled pair of opposite Pz minima on the surface")
        indices.append(int(nodes[np.argmin(gamma.ravel()[nodes])]))
    return indices


def seed_path(struct, start, end, gamma, count):
    """Choose a nearest periodic translation in the physical oblique metric."""
    basis = struct.lattice[:2, :2]
    delta = (end - start) @ struct.lattice[:2]
    shortest = minimum_image(delta, struct.lattice, struct.pbc)
    if np.linalg.norm(delta) > np.linalg.norm(shortest) + 1e-10:
        end = start + np.linalg.solve(basis.T, shortest[:2])
    solver = GSFEMEPSolver(gamma, basis)
    path, _, _ = solver.find_mep_dijkstra(start, end, n_output_pts=count)
    return path


def sliding(struct, potential, p, prefix, result, direction):
    """Relax both endpoints and allow all atoms to move at fixed lattice."""
    if tuple(struct.pbc) != (True, True, False) or not np.all(struct.selective_mask):
        raise ValueError("Sliding requires a free xy bilayer with an open z axis")
    zero = potential.with_field([0, 0, 0])
    layers = GSFEngine(
        struct,
        zero,
        dict(
            calc_polarization=True,
            calibrate_aa=False,
            relax_mode="rigid",
            auto_plot=False,
        ),
    )
    top, bottom = layers.mobile_indices, layers.fixed_indices
    weights = np.zeros((struct.num_atoms, 1))
    weights[top] = 1.0
    weights -= weights.mean()
    basis = struct.lattice[:2, :2]
    uv, energy, gamma, polar = surface_data(read_json(p["slide_surface"]), basis)
    indices = endpoint_nodes(gamma, polar[:, 2])

    def shifted(shift):
        image = struct.copy()
        image.cartesian_coords = struct.cartesian_coords + weights * (
            shift @ struct.lattice[:2]
        )
        return image

    for i in {0, *indices}:
        e, pol = response(shifted(uv[i]), zero)
        if abs(e - energy[i]) > 1e-8 or not np.allclose(
            pol * 1e12, polar[i], rtol=0, atol=1e-6
        ):
            raise ValueError(
                f"GSFE node {i} does not match the input structure and model"
            )
    path = seed_path(struct, *uv[indices], gamma, p["switch_images"] + 2)
    result.update(
        basis_a=basis.tolist(),
        gamma_mj_m2=gamma.tolist(),
        pz_pc_m=polar[:, 2].reshape(gamma.shape).tolist(),
        mobile_indices=top.tolist(),
        fixed_indices=bottom.tolist(),
        seed_fractional=path.tolist(),
        sampled_endpoint_indices=indices,
        area_a2=layers.slip_area,
    )
    bend = (path - np.linspace(path[0], path[-1], len(path))) @ struct.lattice[:2]
    offsets = weights[None, :, :] * bend[1:-1, None, :]
    for i, value in enumerate(result["field_values_v_a"]):
        field = value * direction
        biased = potential.with_field(field)
        pair, residuals = [], []
        for node, sign in zip(path[[0, -1]], (-1, 1)):
            initial = shifted(node)
            final, stats = relax(initial, biased, p)
            displacement = minimum_image(
                final.cartesian_coords - initial.cartesian_coords,
                struct.lattice,
                struct.pbc,
            )
            final.cartesian_coords = (
                initial.cartesian_coords + displacement - displacement.mean(axis=0)
            )
            if not sign * response(final, biased)[1][2] * 1e12 > 1e-6:
                raise ValueError(f"No opposite relaxed Pz endpoints at {value:g} V/A")
            pair.append(final)
            residuals.append(stats["fmax_ev_a"])
        tag = f"{prefix}_{i:03d}"
        data, neb = climb(pair, biased, p, tag, offsets)
        if not data["first_order_path_at_gamma"]:
            raise RuntimeError(
                f"Unverified endpoints or saddle at {value:g} V/A: "
                f"{data['stationary_frequencies_thz']}"
            )
        images = neb.path_structures
        energies, ps = zip(*(response(s, biased) for s in images))
        if not np.allclose(energies, neb.energies, atol=1e-8, rtol=0):
            raise RuntimeError("Inconsistent NEB and polarization energies")
        xyz = np.array([s.cartesian_coords for s in images])
        changes = xyz - struct.cartesian_coords
        delta = changes[:, top].mean(axis=1) - changes[:, bottom].mean(axis=1)
        registry = delta[:, :2] @ np.linalg.inv(basis)
        spacing = xyz[:, top, 2].mean(axis=1) - xyz[:, bottom, 2].mean(axis=1)
        if np.any(spacing <= 0):
            raise ValueError("Layer order reversed during switching")
        data.update(
            field_v_a=field.tolist(),
            endpoint_fmax_ev_a=residuals,
            registry_fractional=registry.tolist(),
            spacing_a=spacing.tolist(),
            positions_a=xyz.tolist(),
            polarization_pc_m=(np.array(ps) * 1e12).tolist(),
        )
        write_extxyz(tag + "_ci_path.extxyz", images, energies=energies)
        result["states"].append(data)
    result.negative_structure, result.positive_structure = pair
