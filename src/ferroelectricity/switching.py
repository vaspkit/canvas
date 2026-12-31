"""Polar endpoint relaxation and fixed-cell climbing-image switching."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.neb.analysis import TSVibrationalAnalyzer
from canvas.neb.engine import NEBEngine
from canvas.polarization.engine import E_A2_TO_C_M2, linear_change, mapped_path
from canvas.relax.engine import RelaxEngine


def relax_pair(ref, delta, potential, p, prefix):
    """Relax both endpoints independently and reject coincident basins."""
    pair = []
    for sign, name in ((-1, "minus"), (1, "plus")):
        endpoint = ref.copy()
        endpoint.cartesian_coords = ref.cartesian_coords + sign * delta
        if sign == -1 and p.get("switch_start"):
            start = Structure.from_file(p["switch_start"], backend=None)
            _, shift, _ = mapped_path(start, p)
            endpoint.cartesian_coords = ref.cartesian_coords + shift
        output = f"{prefix}_{name}"
        relaxed = RelaxEngine(
            endpoint,
            potential,
            dict(
                output_structure=output + "_relaxed.vasp",
                output_trajectory=output + "_trajectory.extxyz",
                relax_cell=False,
                auto_plot=False,
                output_prefix=output,
                optimizer_type="lbfgs",
                force_tol=p["switch_force_tol"],
                max_iters=p["switch_steps"],
                checkpoint_file=f"{output}_checkpoint.json",
            ),
        ).run()
        if not relaxed.converged or relaxed.final_fmax > p["switch_force_tol"]:
            raise RuntimeError(f"{name} endpoint failed force convergence")
        final = relaxed.structure
        shift = minimum_image(
            final.cartesian_coords - ref.cartesian_coords, ref.lattice
        )
        final.cartesian_coords = ref.cartesian_coords + shift - shift.mean(axis=0)
        pair.append(final)
    distance = minimum_image(
        pair[1].cartesian_coords - pair[0].cartesian_coords, ref.lattice
    )
    if np.linalg.norm(distance) < 1e-4:
        raise ValueError("Relaxed endpoints coincide. No resolved switching path.")
    return pair


def curvature(neb, potential, saddle, step):
    """Audit both minima, saddle order and the signed band curvature at Gamma."""
    analyzer = TSVibrationalAnalyzer(potential, step_size=step)
    images = neb.path_structures
    spectra = {}
    for label, index in (("initial", 0), ("final", -1), ("saddle", saddle)):
        frequencies, _, vectors = analyzer.compute_normal_modes(images[index])
        spectra[label] = frequencies.tolist()
    tangent = minimum_image(
        images[saddle + 1].cartesian_coords - images[saddle - 1].cartesian_coords,
        images[saddle].lattice,
        images[saddle].pbc,
    )
    weighted = (np.sqrt(np.asarray(images[saddle].masses))[:, None] * tangent).ravel()
    if not np.linalg.norm(weighted):
        raise ValueError("No tangent at the climbing image")
    projections = (weighted / np.linalg.norm(weighted)) @ vectors
    signed = float(projections**2 @ (frequencies * abs(frequencies)))
    # Removing three translations leaves strictly positive modes at a minimum.
    negative = [sum(x < -1e-4 for x in row) for row in spectra.values()]
    zeros = [sum(abs(x) <= 1e-4 for x in row) for row in spectra.values()]
    verified = negative == [0, 0, 1] and zeros == [3, 3, 3] and signed < -1e-8
    return dict(
        stationary_frequencies_thz=spectra,
        tangent_curvature_thz2=signed,
        first_order_path_at_gamma=verified,
        displacement_a=step,
    )


def switching(ref, delta, born, potential, p, prefix):
    """Follow the optimized images without treating failed bands as barriers."""
    if not np.all(ref.selective_mask):
        raise ValueError("Switching requires unconstrained atomic coordinates")
    pair = relax_pair(ref, delta, potential, p, prefix)
    data, neb = climb(pair, potential, p, prefix)
    return polarization_path(ref, born, potential, p, data, neb), pair


class _SlidingBand(NEBEngine):
    """Bend the linear seed along the unwrapped GSFE string before evaluation."""

    def _intermediate_images(self):
        images = super()._intermediate_images()
        for image, shift in zip(images, self.registry_offsets, strict=True):
            image.cartesian_coords = image.cartesian_coords + shift
        return images


def climb(pair, potential, p, prefix, offsets=None):
    """Converge a band, optionally seeded by registry offsets from a straight path."""
    band = NEBEngine if offsets is None else _SlidingBand
    engine = band(
        pair[0],
        potential,
        dict(
            final_structure=pair[1],
            image_count=p["switch_images"],
            climb_image=True,
            climb_min_iters=1,
            interp_method="linear",
            use_mic=offsets is None,
            max_iters=p["switch_steps"],
            force_tol=p["switch_force_tol"],
            optimizer_type="lbfgs",
            auto_plot=False,
            output_prefix=prefix + "_ci",
            checkpoint_file=prefix + "_ci_checkpoint.json",
        ),
    )
    if offsets is not None:
        engine.registry_offsets = offsets
    neb = engine.run()
    if not neb.is_converged or not neb.climbing_active:
        raise RuntimeError("CI-NEB did not converge with climbing active")
    saddle = int(np.argmax(neb.energies))
    if saddle in (0, len(neb.energies) - 1) or saddle != neb.climbing_index:
        raise RuntimeError("No resolved interior climbing maximum")
    data = dict(
        reaction_coordinate_a=neb.reaction_coordinates.tolist(),
        energy_ev=neb.energies.tolist(),
        delta_energy_mev_cell=((neb.energies - neb.energies[0]) * 1000).tolist(),
        path_rise_mev_cell=1000 * neb.forward_barrier,
        residual_ev_a=max(neb.get_max_convergence_force_per_image()),
        climbing_index_zero_based=saddle,
        converged=True,
    )
    data.update(curvature(neb, potential, saddle, p["polar_displacement"]))
    if data["first_order_path_at_gamma"]:
        data.update(
            forward_mev_cell=1000 * neb.forward_barrier,
            reverse_mev_cell=1000 * neb.reverse_barrier,
        )
    return data, neb


def polarization_path(ref, born, potential, p, data, neb):
    """Compute changes relative to the bulk reference structure."""
    if hasattr(potential, "electric_response"):

        def polarization(s):
            value = potential.electric_response(s, tensors=False)["polarization_e_a2"]
            return value * E_A2_TO_C_M2

        base = polarization(ref)
        path = np.array([polarization(s) - base for s in neb.path_structures])
    elif born is not None:
        path = np.array(
            [
                linear_change(
                    born,
                    minimum_image(
                        s.cartesian_coords - ref.cartesian_coords, ref.lattice
                    ),
                    ref.volume,
                )
                for s in neb.path_structures
            ]
        )
    else:
        return data
    data["delta_p_c_m2"] = path.tolist()
    data["half_switch_c_m2"] = ((path[-1] - path[0]) / 2).tolist()
    if (
        data["first_order_path_at_gamma"]
        and not np.any(getattr(potential, "electric_field", 0))
        and not p.get("switch_start")
        and np.linalg.norm(path[0]) > 1e-7
        and np.allclose(path[0], -path[-1], atol=1e-6, rtol=1e-5)
        and abs(neb.energies[0] - neb.energies[-1]) < 1e-6
    ):
        data["spontaneous_p_c_m2"] = data["half_switch_c_m2"]
    return data
