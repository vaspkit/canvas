"""Optional path and mesh diagnostics for an existing phonon calculation."""

import numpy as np

from canvas.phonon.mode_analysis import polarization, soft_branches, volume_response
from canvas.phonon.modulation import PhononModulationEngine
from canvas.phonon.verification import PhononVerificationSuite
from canvas.relax.engine import RelaxEngine


def _relax(engine, structure, prefix):
    options = dict(
        relax_mode="positions",
        force_tol=engine.force_tol,
        output_prefix=prefix,
        output_trajectory=f"{prefix}_trajectory.extxyz",
        auto_plot=False,
    )
    result = RelaxEngine(structure, engine.potential, options).run()
    if not result.converged:
        raise RuntimeError(
            f"Fixed-cell relaxation failed at {prefix}: "
            f"Fmax={result.final_fmax:g} eV/Å. Check the relaxation report."
        )
    return result


def _side_solver(engine, fraction, prefix):
    structure = engine.primitive.copy()
    reference = structure.frac_coords.copy()
    structure.frac_coords = reference
    structure.lattice = structure.lattice * np.cbrt(1 + fraction)
    if engine.auto_relax:
        structure = _relax(engine, structure, prefix).final_structure
        # Use the same Bravais image for each site in all three Fourier sums.
        structure.frac_coords -= np.rint(structure.frac_coords - reference)
    options = dict(
        engine.params,
        auto_relax=False,
        auto_kpath=False,
        calculate_gruneisen=False,
        output_prefix=prefix,
        checkpoint_file=f"{prefix}_checkpoint.json",
    )
    side = type(engine)(structure, engine.potential, options)
    solver = side._make_solver(side.extract_ifc())
    if engine.params.get("verify_phonon", True):
        PhononVerificationSuite.run_all_tests(solver)
    return solver


def _solve(solver, fraction):
    return solver.solve_eigenvalues(fraction @ solver.fc.primitive.reciprocal_lattice)


def _index(result):
    nq, dim = result.bands.shape
    return np.column_stack(
        (
            np.repeat(np.arange(1, nq + 1), dim),
            np.tile(np.arange(1, dim + 1), nq),
            np.repeat(result.q_path_dist, dim),
            result.bands.ravel(),
        )
    )


def _volume_scan(engine, solver, result, prefix, plot):
    step = engine.params["volume_step"]
    sides = [
        _side_solver(engine, sign * step, prefix + label)
        for sign, label in [(-1, "compressed"), (1, "expanded")]
    ]
    response = np.full((*result.bands.shape, 7), np.nan)
    for iq, q in enumerate(result.q_coords_frac):
        if np.isnan(q).all():
            continue
        response[iq] = volume_response(
            result.bands[iq],
            result.eigenvectors[iq],
            *[_solve(side, q) for side in sides],
            step,
        )
    volumes = [s.fc.primitive.volume for s in (sides[0], solver, sides[1])]
    result.mode_gruneisen = response[..., 0]
    result.volume_matches = response[..., 1:]
    result.mode_volumes = np.asarray(volumes)
    np.savetxt(
        prefix + "gruneisen.dat",
        np.column_stack((_index(result), response.reshape(-1, 7))),
        header=f"Volumes_A3 {volumes}; internal_relaxation={engine.auto_relax}\n"
        "q band distance_inv_A THz gamma minus_band minus_score minus_THz "
        "plus_band plus_score plus_THz",
    )
    if plot:
        from canvas.phonon.mode_plots import band_map

        band_map(
            result,
            result.mode_gruneisen,
            "Mode Grüneisen parameter",
            prefix + "gruneisen.pdf",
        )
    if engine.calculate_dos:
        _weighted_dos(engine, solver, sides, step, result, prefix, plot)


def _weighted_dos(engine, solver, sides, step, result, prefix, plot):
    mesh = np.asarray(engine.mesh)
    points = (np.indices(mesh).reshape(3, -1).T + engine.params["qpoint_shift"]) / mesh
    frequencies, weights = [], []
    for q in points:
        values, vectors = _solve(solver, q)
        gamma = volume_response(
            values, vectors, *[_solve(s, q) for s in sides], step, match=False
        )
        valid = np.isfinite(gamma)
        frequencies.extend(values[valid])
        weights.extend(gamma[valid])
    if not frequencies:
        raise ValueError(
            "No positive mesh modes for Grüneisen DOS. Check qpoint_mesh and stability."
        )
    counts, edges = np.histogram(frequencies, bins=100)
    total = np.histogram(frequencies, bins=edges, weights=weights)[0]
    norm = np.diff(edges) * len(points)
    result.gruneisen_dos = np.column_stack(
        (edges[:-1], edges[1:], counts / norm, total / norm)
    )
    np.savetxt(
        prefix + "gruneisen_dos.dat",
        result.gruneisen_dos,
        header="lower_THz upper_THz valid_modes_per_THz gamma_per_THz",
    )
    if plot:
        from canvas.phonon.mode_plots import histogram

        histogram(edges, total / norm, prefix + "gruneisen_dos.pdf")


def _polarization(result, axis, prefix, plot):
    atoms = np.asarray(result.fc_data.primitive.elements)
    elements = list(dict.fromkeys(atoms))
    sites = np.full((*result.bands.shape, len(atoms), 8), np.nan)
    for iq, freq in enumerate(result.bands):
        if not np.isnan(freq).all():
            sites[iq] = polarization(freq, result.eigenvectors[iq], axis)
    species = np.stack([sites[:, :, atoms == el].sum(2) for el in elements], axis=2)
    result.site_polarization = sites
    result.species_polarization = dict(zip(elements, species.transpose(2, 0, 1, 3)))
    total = sites.sum(axis=2)
    result.angular_momentum = total[..., 5:]
    result.chirality = total[..., 3] - total[..., 4]
    columns = "x y z positive negative Lx Ly Lz"
    np.savez_compressed(
        prefix + "polarization.npz",
        q_frac=result.q_coords_frac,
        frequencies=result.bands,
        axis=axis,
        atoms=atoms,
        elements=elements,
        sites=sites,
        species=species,
        columns=columns.split(),
    )
    np.savetxt(
        prefix + "polarization.dat",
        np.column_stack(
            (_index(result), total.reshape(-1, 8), result.chirality.ravel())
        ),
        header=f"axis={axis}; angular momentum in hbar\nq band distance_inv_A THz "
        + columns
        + " chirality",
    )
    if plot:
        from canvas.phonon.mode_plots import band_map

        band_map(
            result,
            np.linalg.norm(result.angular_momentum, axis=-1),
            "Angular momentum magnitude (ℏ)",
            prefix + "angular_momentum.pdf",
        )
        band_map(
            result,
            result.chirality,
            f"Circular polarization ({axis})",
            prefix + "chirality.pdf",
            limits=(-1, 1),
        )
        for el, data in result.species_polarization.items():
            band_map(
                result,
                data[..., 3] - data[..., 4],
                f"{el} circular weight ({axis})",
                prefix + f"chirality_{el}.pdf",
                limits=(-1, 1),
            )


def _freeze(engine, solver, result, prefix):
    selection = engine.params["soft_mode"]
    if selection is None:
        iq, band = np.unravel_index(np.nanargmin(result.bands), result.bands.shape)
    else:
        iq, band = (int(x) - 1 for x in selection)
    if (
        iq >= len(result.bands)
        or band >= result.bands.shape[1]
        or not result.bands[iq, band] < -engine.params["soft_threshold"]
    ):
        raise ValueError(
            "No unstable mode at the requested point. Check soft_modes.dat "
            "and specify soft_mode = [q, band] using one-based indices."
        )
    q = result.q_coords_frac[iq]
    modulation = PhononModulationEngine(result.fc_data)
    parent, indices, shifts = modulation._prepare_supercell(q, None)
    vector = result.eigenvectors[iq, :, band].reshape(-1, 3)
    cart = vector / np.sqrt(solver._masses()[:, None])
    phase = np.angle(cart.flat[np.argmax(abs(cart))])
    pattern = (
        cart[indices]
        * np.exp(1j * (shifts @ result.q_coords_cart[iq] - phase))[:, None]
    ).real
    pattern *= engine.params["soft_amplitude"] / np.linalg.norm(pattern, axis=1).max()
    result.soft_structures = {}
    rows = []
    for sign, label in [(-1, "minus"), (1, "plus")]:
        seed = parent.copy()
        seed.cartesian_coords = parent.cartesian_coords + sign * pattern
        seed.comment = f"q {iq + 1} band {band + 1} {label}"
        name = prefix + "soft_" + label
        seed.to_poscar(name + ".vasp")
        result.soft_structures[label] = seed
        if engine.params["relax_soft_mode"]:
            initial_energy = engine.potential.compute(seed, compute_stress=False)[0]
            final = _relax(engine, seed, name)
            final.final_structure.to_poscar(name + "_relaxed.vasp")
            result.soft_structures[label + "_relaxed"] = final.final_structure
            rows.append(
                (
                    iq + 1,
                    band + 1,
                    sign,
                    initial_energy,
                    final.final_energy,
                    final.final_fmax,
                )
            )
    if rows:
        np.savetxt(
            prefix + "soft_relax.dat",
            rows,
            header="q band sign seed_eV final_eV Fmax_eV_per_A",
        )


def analyze_modes(engine, solver, result, prefix):
    """Attach requested diagnostics without changing the original eigenpairs."""
    p = engine.params
    plot = p.get("auto_plot", True)
    if p.get("layer_ids"):
        from canvas.phonon.mode_analysis import layer_modes

        q = np.asarray(result.q_coords_frac)
        gamma = np.flatnonzero(np.max(abs(q - np.rint(q)), axis=1) < 1e-7)
        if not gamma.size:
            raise ValueError("Include Gamma in the phonon path to use layer_ids.")
        i = gamma[0]
        a, b = result.fc_data.primitive.lattice[:2]
        result.layer_modes = layer_modes(
            result.bands[i], result.eigenvectors[i], solver._masses(),
            p["layer_ids"], np.cross(a, b),
        )
        np.savez_compressed(prefix + "layer_modes.npz", q_index=i + 1,
                            **result.layer_modes)
    if p["calculate_polarization"]:
        _polarization(result, p["polarization_axis"], prefix, plot)
    if p["calculate_gruneisen"]:
        _volume_scan(engine, solver, result, prefix, plot)
    freeze = p["freeze_soft_mode"] or p["relax_soft_mode"] or p["soft_mode"]
    if p["track_soft_modes"] or freeze:
        rows = result.soft_branches = soft_branches(result, p["soft_threshold"])
        np.savetxt(
            prefix + "soft_modes.dat",
            rows,
            header="segment_start branch q band signed_THz overlap unstable",
        )
        if plot and len(rows):
            from canvas.phonon.mode_plots import band_map

            band_map(
                result,
                result.bands,
                "Signed frequency (THz)",
                prefix + "soft_modes.pdf",
                unstable_below=-p["soft_threshold"],
            )
        if p["calculate_gruneisen"]:
            iq, band = rows[:, 2:4].astype(int).T - 1
            matched = result.volume_matches[iq, band]
            traces = np.column_stack((matched[:, 2], rows[:, 4], matched[:, 5]))
            np.savetxt(
                prefix + "soft_volumes.dat",
                np.column_stack((rows, traces)),
                header="segment_start branch q band THz overlap unstable "
                "minus_THz center_THz plus_THz",
            )
            if plot and len(rows):
                from canvas.phonon.mode_plots import soft_volumes

                soft_volumes(result.mode_volumes, traces, prefix + "soft_volumes.pdf")
        if freeze:
            _freeze(engine, solver, result, prefix)
