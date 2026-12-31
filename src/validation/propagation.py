"""Evaluate each property before reducing a committee on common inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.io.checkpoint import sanitize_for_json
from canvas.io.config_paths import check_output_path
from canvas.potentials.ensemble import EnsemblePotential
from canvas.workflow.artifacts import digest_file

from .model_statistics import property_spread
from .reuse import stage
from .schema import propagation_files


def _spread(values, ids, unit, options):
    """Keep the population spread separate from independent error estimates."""
    return dict(
        property_spread(values, ids, unit, **options.get("errors", {})),
        values=np.asarray(values),
    )


def _match_modes(solutions, tol):
    """Align mass-weighted columns to member zero at one q.

    Join every degeneracy seen in any member in the reference index space.
    Within this union only ordered frequencies and the overlap of projectors
    Tr(P_ref P_member)/rank are meaningful, not an individual polarization.
    """
    from canvas.phonon.mode_analysis import _groups, _overlaps

    freq, basis = solutions[0]
    left = _groups(freq, tol)
    labels = np.arange(len(freq))
    orders = []
    for i, (values, vectors) in enumerate(solutions):
        groups = _groups(values, tol)
        order = np.arange(len(freq))
        if i:
            order, _ = _overlaps(basis, vectors, left, groups)
        orders.append(order)
        inverse = np.argsort(order)
        for group in groups:
            if len(group) > 1:
                linked = labels[inverse[group]]
                labels[np.isin(labels, linked)] = linked.min()
    blocks = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    scores, aligned = [], []
    for order, (values, vectors) in zip(orders, solutions):
        row = []
        for block in blocks:
            ids = order[block]
            order[block] = ids[np.argsort(values[ids], kind="stable")]
            overlap = basis[:, block].conj().T @ vectors[:, ids]
            row.append(np.sum(abs(overlap) ** 2) / len(block))
        scores.append(row)
        aligned.append(values[order])
    return aligned, dict(groups=blocks, source_indices=orders, projector_overlap=scores)


def _minimum(cell, model, p, options, folder):
    """Relax internal positions at the prescribed cell, independently per model."""
    if "relax" not in options:
        return cell
    from canvas.relax.engine import RelaxEngine

    def solve():
        with TemporaryDirectory(dir=folder) as work:
            result = RelaxEngine(
                cell.copy(), model, relax_mode="positions", auto_plot=False,
                output_prefix=str(Path(work) / "opt"),
                output_structure=str(Path(work) / "minimum.vasp"),
                output_trajectory=str(Path(work) / "trajectory.extxyz"),
                checkpoint_file=str(Path(work) / "checkpoint.json"),
                **options["relax"],
            ).run()
            if not result.converged:
                raise RuntimeError("Unconverged member in property relaxation")
            return result.final_structure

    return stage(p, "fixed_cell_minimum", cell, model, options["relax"], solve)


def _phonon(cell, models, ids, p, options, folder):
    from canvas.phonon.engine import PhononEngine

    q = np.asarray(options.get("qpoints", [[0, 0, 0]]), dtype=float)
    tol = options.get("degen_tol", 1e-5)
    repeats = np.array(p["phonon_supercell"])
    pbc = np.asarray(cell.pbc, bool)
    if np.any(repeats[~pbc] != 1) or np.any(q[:, ~pbc] != 0):
        raise ValueError("Nonperiodic directions require unit repeats and zero q")
    if np.any((q != np.rint(q)) & (repeats == 1)):
        raise ValueError("Finite q requires repeated cells along the sampled axes")
    solvers = []
    for i, model in enumerate(models):
        minimum = _minimum(cell, model, p, options, folder)
        engine = PhononEngine(
            minimum.copy(),
            model,
            auto_relax=False,
            auto_kpath=False,
            finite_disp=p["finite_disp"],
            supercell_matrix=repeats.tolist(),
            output_prefix=str(folder / f"phonon_{i}"),
            checkpoint_file=str(folder / f"ifc_{i}.json"),
        )
        settings = dict(
            supercell=repeats.tolist(),
            displacement=p["finite_disp"],
            symmetry=engine.params["displacement_symmetry"],
            asr=engine.asr_type,
        )
        ifc = stage(p, "ifc", minimum, model, settings, engine.extract_ifc)
        solvers.append(engine._make_solver(ifc))

    # Row-vector reciprocal basis in rad/angstrom. Keep imaginary modes signed.
    values, matches = [], []
    for point in q @ (2 * np.pi * np.linalg.inv(cell.lattice).T):
        aligned, record = _match_modes(
            [solver.solve_eigenvalues(point) for solver in solvers], tol
        )
        values.append(aligned)
        matches.append(record)
    return dict(
        _spread(np.swapaxes(values, 0, 1), ids, "THz", options),
        negative_frequency_fraction=np.mean(np.asarray(values) < 0, axis=1),
        qpoints=q,
        matches=matches,
        degen_tol_thz=tol,
        index_base=0,
        **settings,
    )


def _elastic(cell, models, ids, p, options, folder):
    from canvas.soec import SOECEngine

    dim = sum(cell.pbc)
    if dim == 0:
        raise ValueError("Elasticity requires periodic directions")
    unit, axes = {
        1: ("nN", ["axial"]),
        2: ("N/m", ["xx", "yy", "xy"]),
        3: ("GPa", ["xx", "yy", "zz", "yz", "xz", "xy"]),
    }[dim]
    settings = dict(
        soec_method="stress",
        lattice_dim=f"{dim}d",
        auto_relax=False,
        relax_atoms="relax" in options,
        directional_analysis=False,
        num_points=4,
        strain_range=p["strain_step"],
        auto_plot=False,
    )

    settings.update(options.get("relax", {}))
    if dim == 1:
        settings["periodic_axis"] = "xyz"[np.flatnonzero(cell.pbc)[0]]

    def solve(i, model):
        params = dict(
            settings,
            output_prefix=str(folder / f"elastic_{i}"),
            checkpoint_file=str(folder / f"elastic_{i}.json"),
        )
        minimum = _minimum(cell, model, p, options, folder)
        result = SOECEngine(minimum.copy(), model, params).run()
        if dim == 1:
            return [[result.stiffness_1d_nn]]
        matrix = result.stiffness_2d if dim == 2 else result.stiffness_matrix
        return np.asarray(matrix).tolist()

    matrices = [
        stage(p, "relaxed_ion" if settings["relax_atoms"] else "clamped",
              cell, model, settings, lambda: solve(i, model))
        for i, model in enumerate(models)
    ]
    return dict(
        _spread(matrices, ids, unit, options),
        positive_definite_fraction=float(np.mean(
            np.linalg.eigvalsh((np.asarray(matrices) + np.swapaxes(matrices, 1, 2))
                               / 2)[:, 0] > 0
        )),
        axes=axes,
        strain_range=p["strain_step"],
        clamped_ion=not settings["relax_atoms"],
    )


def _eos(cell, models, ids, p, options, folder):
    """Reduce relative E(V)/atom after subtracting each member's own offset."""
    from canvas.eos.models import fit_sjeos

    from .materials import volume_grid, volume_samples

    grid, ref = volume_grid(options["volume_ratios"])
    frames = volume_samples(cell, grid)
    volumes = np.array([item.volume for item in frames]) / len(cell)
    settings = dict(ratios=grid.tolist())
    if "relax" in options:
        settings["relax"] = options["relax"]
    energies = np.asarray([
        stage(p, "volume_energies", cell, model, settings,
              lambda: [float(model.get_energy(_minimum(f, model, p, options, folder)))
                       for f in frames])
        for model in models
    ]) / len(cell)
    result = dict(_spread(energies - energies[:, ref:ref+1], ids, "eV/atom", options),
                  volumes_a3_atom=volumes, reference_index=ref, energies_ev_atom=energies)
    if options.get("fit"):
        fits = [fit_sjeos(volumes, row) for row in energies]
        if any(not volumes[0] < fit[0] < volumes[-1] for fit in fits):
            raise ValueError("SJEOS equilibrium outside sampled volume interval")
        result["sjeos"] = {
            key: _spread([fit[i] for fit in fits], ids, unit, {})
            for i, key, unit in ((0, "volume", "angstrom^3/atom"),
                                (2, "bulk_modulus", "GPa"), (3, "b_prime", "1"))
        }
    return result


def _defect(cell, models, ids, p, options, path, digest):
    """Neutral defects, one formation energy per frame and member."""
    from canvas.active_learning.labeling import structure_from_frame
    from canvas.io.extxyz import read_frames

    frames = [structure_from_frame(row) for row in read_frames(path)]
    return _formation(cell, models, ids, p, options, frames, digest)


def _formation(cell, models, ids, p, options, frames, digest):
    from .materials import formation_reference

    if not frames:
        raise ValueError("Provide at least one defect frame")
    mu = options.get("chemical_potentials", {})
    refs = [formation_reference(cell, item, mu) for item in frames]
    settings = dict(sha256=digest)
    if "relax" in options:
        settings["relax"] = options["relax"]
    energies = np.asarray([
        stage(p, "defect_energies", cell, model, settings,
              lambda: [float(model.get_energy(_minimum(f, model, p, options, None)))
                       for f in [cell, *frames]])
        for model in models
    ])
    factors, offsets = np.transpose(refs)
    formation = energies[:, 1:] - energies[:, :1] * factors - offsets
    return dict(_spread(formation, ids, "eV", options), chemical_potentials=mu,
                energies_ev=energies, host_coefficients=factors, offsets_ev=offsets)


def _check_cell(cell, frame):
    if (
        list(cell.elements) != list(frame.elements)
        or not np.array_equal(cell.pbc, frame.pbc)
        or not np.allclose(cell.lattice, frame.lattice, rtol=0, atol=1e-8)
    ):
        raise ValueError("Expected common lattice, PBC and atom order")


def _barrier(cell, models, ids, p, options, path, digest):
    """Compute max(E_i)-E_endpoint separately for every member (total eV)."""
    from canvas.active_learning.labeling import structure_from_frame
    from canvas.io.extxyz import read_frames

    images = []
    for frame in read_frames(path):
        image = structure_from_frame(frame)
        labels = frame["properties"].get("id")
        if not images:
            first = labels
            if labels is not None and len(np.unique(labels)) != len(image):
                raise ValueError("Duplicate atom IDs")
        if not np.array_equal(labels, first):
            raise ValueError("Inconsistent path atom IDs")
        images.append(image)
    return _migration(cell, models, ids, p, options, images, digest)


def _migration(cell, models, ids, p, options, images, digest):
    from canvas.neb.committee import _path_energies

    settings = options.get("optimize")
    for image in images:
        if settings and settings.get("variable_cell"):
            if (list(cell.elements) != list(image.elements)
                    or not np.array_equal(cell.pbc, image.pbc)):
                raise ValueError("SSNEB requires common PBC and atom order")
        else:
            _check_cell(cell, image)
    if settings is not None:
        if len(images) != 2:
            raise ValueError("Optimized paths require exactly two endpoint frames")
        return _optimize_bands(images, models, ids, p, options, digest)
    if len(images) < 3:
        raise ValueError("Provide two endpoints and at least one interior image")
    energies = np.array(
        [
            stage(
                p,
                "path_energies",
                cell,
                model,
                dict(sha256=digest),
                lambda: _path_energies(images, [model])[0].tolist(),
            )
            for model in models
        ]
    )
    profiles = energies - energies[:, :1]
    barriers = energies.max(axis=1, keepdims=True) - energies[:, [0, -1]]
    return dict(
        _spread(barriers, ids, "eV", options),
        directions=["forward", "reverse"],
        fixed_path=True,
        peak_indices=energies.argmax(1),
        index_base=0,
        energies_ev=energies,
        profile=_spread(profiles, ids, "eV", {}),
    )


def _optimize_bands(images, models, ids, p, options, digest):
    """Run distinct zero-pressure bands. Do not average unmatched images."""
    from canvas.neb.engine import NEBEngine

    settings = options["optimize"]

    def solve(model):
        with TemporaryDirectory() as tmp:
            result = NEBEngine(
                images[0].copy(), model, final_structure=images[-1].copy(),
                auto_plot=False, run_vibrational=False,
                output_prefix=str(Path(tmp) / "band"),
                checkpoint_file=str(Path(tmp) / "checkpoint.json"), **settings,
            ).run()
            if not result.is_converged:
                raise RuntimeError("Unconverged member in migration propagation")
            return sanitize_for_json(dict(
                energies=result.energies, coordinate=result.reaction_coordinates,
                positions_a=[s.cartesian_coords for s in result.path_structures],
                lattice_a=[s.lattice for s in result.path_structures],
            ))

    paths = [stage(p, "optimized_band", images[0], model,
                   dict(sha256=digest, settings=settings), lambda: solve(model))
             for model in models]
    energies = np.asarray([row["energies"] for row in paths])
    # E‡ = max_i E_i - E_endpoint, independently on each optimized path.
    barriers = energies.max(axis=1, keepdims=True) - energies[:, [0, -1]]
    return dict(
        _spread(barriers, ids, "eV", options), directions=["forward", "reverse"],
        fixed_path=False, variable_cell=settings.get("variable_cell", False),
        paths=paths, peak_indices=energies.argmax(1), index_base=0,
        energies_ev=energies, optimize=settings,
    )


def _thermal(cell, models, ids, p, options, path, digest):
    """Conditional heat-current response on the same fixed NVE frames."""
    from canvas.md.result import MDResult
    from canvas.md.thermal import compute_thermal_conductivity

    dt = options.get("interval_fs")
    lag = options.get("max_lag")
    thickness = options.get("thickness_a", 0.0)
    result = MDResult.from_extxyz(
        path, timestep_fs=dt, ensemble="unknown", unwrap_pbc=False
    )
    if result.ensemble != "nve":
        raise ValueError(
            'Expected a fixed-cell NVE trajectory with CanvasEnsemble="nve"'
        )
    _check_cell(cell, result.final_structure)
    if not np.array_equal(cell.masses, result.final_structure.masses):
        raise ValueError("Trajectory and input masses must match")
    times = result.trajectory_times_fs
    if times is None:
        times = result.time_points_fs
    if len(times) < 3 or lag >= len(times):
        raise ValueError("Require at least three frames and max_lag < frame count")
    if not np.allclose(np.diff(times), dt, rtol=1e-9, atol=1e-9):
        raise ValueError("interval_fs differs from recorded frame spacing")
    if not np.all(cell.selective_mask):
        raise ValueError("Heat transport requires unconstrained atoms")
    sheet = sum(cell.pbc) == 2
    response = (
        "sheet" if sheet else ("onsager" if len(set(cell.elements)) > 1 else "bulk")
    )
    key, unit = "cumulative_kappa_w_m_k", "W/(m K)"
    if sheet and not thickness:
        key, unit = "cumulative_sheet_w_k", "W/K"
    settings = dict(max_lag=lag, thickness_a=thickness, heat_response=response)

    def solve(model):
        data = compute_thermal_conductivity(result, model, **settings)
        # At zero lag a mass-current block is singular. Never fill missing
        # cutoffs with zeros or average only a subset of committee members.
        tensor = data[key][-1]
        if not np.isfinite(tensor).all():
            raise ValueError("Unresolved heat response at the requested cutoff")
        return sanitize_for_json(
            dict(
                tensor=tensor,
                temperature_k=data["temperature_k"],
                basis_rows=data.get("basis_rows", np.eye(3)),
                plateau_status=data["plateau_status"],
                reasons=data["reasons"],
                cutoff_window_ps=data.get("cutoff_window_ps"),
                block_standard_error_w_m_k=data.get("block_standard_error_w_m_k"),
            )
        )

    rows = [
        stage(
            p,
            "heat_cutoff",
            cell,
            model,
            dict(settings, sha256=digest, interval_fs=dt),
            lambda: solve(model),
        )
        for model in models
    ]
    return dict(
        _spread([r["tensor"] for r in rows], ids, unit, options),
        interval_fs=dt,
        cutoff_ps=dt * lag * 1e-3,
        origins=len(times) - lag,
        shared_trajectory=True,
        diagnostics=rows,
        **settings,
    )


def propagate_properties(cell, ensemble, p, base, folder):
    """Run only the requested native stages after validation schema resolution."""
    if not isinstance(ensemble, EnsemblePotential):
        raise ValueError("Propagation requires EnsemblePotential or committee_files")
    models = ensemble.members
    ids = ensemble.member_identities
    hashes = [
        (getattr(m, "_loaded_model_file_identity", None) or {}).get("sha256")
        for m in models
    ]
    files = [h for h in hashes if h]
    if len(set(ids)) != len(models) or len(set(files)) != len(files):
        raise ValueError("Propagation requires distinct member identities")
    heads = [getattr(getattr(m, "_calculator", None), "head", None) for m in models]
    if len({h for h in heads if h is not None}) > 1:
        raise ValueError("Use one common committee prediction head")
    fields = {tuple(getattr(m, "electric_field", (0.0, 0.0, 0.0))) for m in models}
    if len(fields) != 1:
        raise ValueError("Use one common applied electric field")
    selection = p["propagation"]
    paths = {
        key: (base / path).resolve(strict=True)
        for key, path in propagation_files(selection).items()
    }
    inputs = list(paths.values())
    for model in models:
        path = getattr(model, "model_path", None)
        if isinstance(path, (str, Path)):
            inputs.append(path)
    for name in ("validation_summary.json", "validation_report.txt"):
        check_output_path(folder / name, inputs)
    report = dict(
        member_ids=ids,
        model_sha256=hashes,
        heads=heads,
        statistic="population_std",
        electric_field=next(iter(fields)),
        elements=list(cell.elements),
        pbc=cell.pbc,
        lattice_a=cell.lattice,
    )
    with TemporaryDirectory(dir=folder) as tmp:
        for key, fn in (("phonon", _phonon), ("elastic", _elastic), ("eos", _eos)):
            if key in selection:
                report[key] = fn(cell, models, ids, p, selection[key], Path(tmp))
        for key, path in paths.items():
            fn = {"barrier": _barrier, "thermal": _thermal, "defect": _defect}[key]
            digest = digest_file(path)
            report[key] = dict(
                fn(cell, models, ids, p, selection[key], path, digest),
                source_sha256=digest,
            )
    for key, settings in selection.items():
        if "relax" in settings:
            report[key]["relax"] = settings["relax"]
    return sanitize_for_json(report)
