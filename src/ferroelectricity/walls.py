"""Zero-field paired domain-wall excess energies and constrained migration."""

from pathlib import Path

import numpy as np

from canvas.constants import EV_PER_ANG2_TO_MJ_PER_M2
from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure, write_extxyz
from canvas.neb.analysis import TSVibrationalAnalyzer
from canvas.neb.engine import NEBEngine
from canvas.neb.mapping import _assignment

from .bias import relax
from .wall_geometry import build, cage_centers, profile, references
from .wall_stability import check_pair


def excess(energy, counts, bulk, area):
    """Return signed excess per cell and area-weighted mean of the two walls."""
    delta = float(energy - np.dot(counts, bulk))
    return dict(
        excess_ev=delta,
        mean_mj_m2=delta * EV_PER_ANG2_TO_MJ_PER_M2 / (2 * area),
        check_reference=delta < 0,
    )


def motion(centers, period, spacing, pair):
    """Require a resolved one-plane advance of the designated periodic walls."""
    centers = np.asarray(centers)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Need two finite wall centers at every image")
    traj = np.unwrap(centers * 2 * np.pi / period, axis=0) * period / (2 * np.pi)
    shift = (traj - traj[0]) / spacing
    target = np.array([float(pair), 1.0])
    if np.any(np.abs(shift[-1] - target) >= 0.5):
        raise ValueError(
            "Relaxed wall displacement does not match the requested hop. "
            f"Measured {shift[-1].tolist()} layers, expected {target.tolist()}. "
            "Check the domain separation and the fixed planes."
        )
    if np.any(shift < -0.5) or np.any(shift > target + 0.5):
        raise ValueError("Wall identity or stationary domain changed along the path")
    return (traj - traj[0]).tolist()


def _curvature(neb, model, step, peak):
    """Test the constrained subspace. Fixed planes remove rigid translations."""
    analyzer = TSVibrationalAnalyzer(model, step_size=step)
    spectra = {}
    images = neb.path_structures
    for label, i in (("initial", 0), ("final", -1), ("maximum", peak)):
        freq, _, vectors = analyzer.compute_normal_modes(images[i])
        spectra[label] = freq.tolist()
    cell = images[peak]
    mobile = cell.selective_mask.all(axis=1)
    d = minimum_image(
        images[peak + 1].cartesian_coords - images[peak - 1].cartesian_coords,
        cell.lattice,
    )
    tangent = (np.sqrt(np.asarray(cell.masses)[mobile, None]) * d[mobile]).ravel()
    if not np.linalg.norm(tangent):
        raise ValueError("No mobile tangent at the peak")
    projection = (tangent / np.linalg.norm(tangent)) @ vectors
    curvature = float(projection**2 @ (freq * abs(freq)))
    counts = [sum(f < -1e-4 for f in s) for s in spectra.values()]
    # CI reflection preserves the full 3N norm, not the maximum atomic norm.
    raw = float(np.max(np.linalg.norm(neb.true_forces[peak][mobile], axis=1)))
    verified = (
        raw <= neb.fmax
        and counts == [0, 0, 1]
        and curvature < -1e-8
        and all(abs(f) > 1e-4 for s in spectra.values() for f in s)
    )
    return dict(
        frequencies_thz=spectra,
        tangent_thz2=curvature,
        first_order_constrained_gamma=bool(verified),
        raw_peak_fmax_ev_a=raw,
        negative_mode_counts=dict(zip(spectra, counts)),
        step_a=step,
    )


def _prepare(cell, model, p, key):
    """Relax a generated wall or verify an ordered, pre-relaxed input in place."""
    if not p.get(key):
        controls = dict(p, field_relax="positions", linear_response=True)
        return relax(cell, model, controls)
    saved = Structure.from_file(str(p[key]), backend=None)
    if (
        not all(saved.pbc)
        or list(saved.elements) != list(cell.elements)
        or not np.allclose(saved.lattice, cell.lattice, atol=1e-9, rtol=0)
        or not np.array_equal(saved.selective_mask, cell.selective_mask)
        or not np.array_equal(saved.masses, cell.masses)
    ):
        raise ValueError(f"{key} must match the generated cell, sites, masses and mask")
    _, order = _assignment(cell, saved.frac_coords, np.asarray(saved.elements), True)
    if not np.array_equal(order, np.arange(cell.num_atoms)):
        raise ValueError(f"{key} does not follow the generated wall site order")
    delta = minimum_image(saved.cartesian_coords - cell.cartesian_coords, cell.lattice)
    if np.any(abs(delta[~cell.selective_mask]) > 1e-8):
        raise ValueError(f"{key} moved a fixed wall plane")
    if "workflow_atom_id" in cell.site_properties:
        ids = cell.site_properties["workflow_atom_id"]
        saved.add_site_property("workflow_atom_id", ids)
    energy, forces, _ = model.compute(saved, True, False)
    mobile = np.where(saved.selective_mask, forces, 0.0)
    fmax = float(np.linalg.norm(mobile, axis=1).max())
    if not np.isfinite(energy) or not fmax <= p["switch_force_tol"]:
        raise ValueError(f"Check {key} energy and mobile Fmax={fmax:g} eV/Angstrom")
    return saved, dict(energy_ev=float(energy), fmax_ev_a=fmax, steps=0, supplied=True)


def _relax_endpoint(start, geom, g, model, p, prefix, stability=None):
    """Relax the target and require the requested hop before constructing a band."""
    n = p["wall_periods"][0]
    dest = build(g, n, p, True)
    target = dest["cell"]
    if not np.allclose(start.lattice, target.lattice, atol=1e-9, rtol=0):
        raise ValueError("A migration band needs compatible periods")
    mask = start.selective_mask
    if not np.array_equal(mask, target.selective_mask):
        raise ValueError("Endpoint core planes have different fixed atoms")
    if p["wall_anchor"] == "stationary":
        # Reject an incompatible registry before introducing local strain.
        offset = minimum_image(
            target.cartesian_coords - start.cartesian_coords, start.lattice
        )
        if np.max(abs(offset[~mask])) > 1e-8:
            raise ValueError("Stationary core is not shared by both endpoints")
    elif p["wall_pin"]:
        target.cartesian_coords = np.where(
            mask, target.cartesian_coords, start.cartesian_coords
        )
    final, record = _prepare(target, model, p, "wall_final")
    # Match the finite-displacement checkpoint to the unshifted input geometry.
    unaligned = final.copy()
    shift = minimum_image(
        final.cartesian_coords - start.cartesian_coords, start.lattice
    )
    if not p["wall_pin"]:
        # Remove the translational zero mode in the Cartesian NEB metric.
        shift -= shift.mean(axis=0)
    elif np.max(abs(shift[~mask])) > 1e-8:
        raise ValueError("Pinned planes moved during target relaxation")
    if np.linalg.norm(shift) < 1e-5:
        raise ValueError("The relaxed wall endpoints collapsed")
    final.cartesian_coords = start.cartesian_coords + shift
    final.to_poscar(prefix + "_final.vasp")
    record.update(_endpoint_motion(start, geom, final, dest, g, p))
    if stability is not None:
        pair = (("start", start), ("final", unaligned))
        check_pair(pair, model, p, prefix, stability)
    return dest, final, record


def _endpoint_motion(start, geom, final, dest, g, p):
    """Validate relaxed states independently of how the forces were obtained."""
    n = p["wall_periods"][0]
    pair = p["wall_motion"] == "pair"
    endpoint = [
        profile(s, h, g, p)["centers_a"] for s, h in ((start, geom), (final, dest))
    ]
    period = 2 * n * geom["step"]
    try:
        motion(endpoint, period, geom["step"], pair)
    except ValueError as error:
        if g["twin"] and p["wall_pin"] and p["wall_anchor"] == "both":
            raise ValueError(
                f"{error} Both core planes are clamped. To test a different "
                "boundary that permits twin shear, use wall_anchor=stationary."
            ) from error
        raise
    if g["twin"]:
        # A rotating polar texture can move a zero without moving a wall.
        cages = [cage_centers(start, geom, g), cage_centers(final, dest, g)]
        try:
            travel = motion(cages, period, geom["step"], pair)
        except ValueError as error:
            raise ValueError(f"B-site cage check failed. {error}") from error
        return {"cage_travel_layers": (np.array(travel[-1]) / geom["step"]).tolist()}
    return {}


def migrate(start, geom, g, model, p, prefix, stability=None):
    """Align endpoint images and monitor both walls on every CI image."""
    dest, final, record = _relax_endpoint(start, geom, g, model, p, prefix, stability)
    period = 2 * p["wall_periods"][0] * geom["step"]
    pair = p["wall_motion"] == "pair"
    neb = NEBEngine(
        start,
        model,
        dict(
            final_structure=final,
            image_count=p["switch_images"],
            climb_image=True,
            climb_min_iters=40,
            climb_threshold=0.015,
            max_step=0.025,
            interp_method="linear",
            use_mic=False,
            max_iters=p["switch_steps"],
            force_tol=p["switch_force_tol"],
            check_endpoints=True,
            check_initial_path=True,
            optimizer_type="lbfgs",
            auto_plot=False,
            output_prefix=prefix + "_ci",
            checkpoint_file=prefix + "_ci_checkpoint.json",
            resume_calc=bool(
                p.get("resume_calc") and Path(prefix + "_ci_checkpoint.json").is_file()
            ),
        ),
    ).run()
    forces = neb.get_max_convergence_force_per_image()
    if (
        not neb.is_converged
        or not neb.climbing_active
        or max(forces) > p["switch_force_tol"]
    ):
        raise RuntimeError(
            "Wall CI-NEB convergence not established. Inspect the band report"
        )
    energy = np.asarray(neb.energies)
    peak = int(np.argmax(energy))
    if (
        not np.isfinite(energy).all()
        or peak in (0, len(energy) - 1)
        or peak != neb.climbing_index
        or energy[peak] <= np.delete(energy, peak).max()
    ):
        raise RuntimeError("No resolved interior climbing maximum for the wall hop")
    path = np.asarray(neb.reaction_coordinates)
    centers = []
    for s, d in zip(neb.path_structures, path):
        f = d / path[-1]
        ideal = (1 - f) * geom["ideal"] + f * dest["ideal"]
        centers.append(profile(s, dict(geom, ideal=ideal), g, p)["centers_a"])
    advance = motion(centers, period, geom["step"], pair)
    area = geom["area"] * (2 if pair else 1)
    rises = energy[peak] - energy[[0, -1]]
    curvature = (
        _curvature(neb, model, p["polar_displacement"], peak)
        if p["wall_curvature"]
        else None
    )
    write_extxyz(prefix + "_images.extxyz", neb.path_structures, energies=energy)
    np.savetxt(
        prefix + "_walls.dat",
        np.column_stack((path, energy, centers, advance)),
        header="reaction_A E_eV center0_A center1_A travel0_A travel1_A",
    )
    return dict(
        final_relaxation=record,
        energy_ev=energy.tolist(),
        reaction_coordinate_a=path.tolist(),
        centers_a=centers,
        travel_a=advance,
        moving_count=2 if pair else 1,
        moving_area_a2=area,
        forward_ev=float(rises[0]),
        reverse_ev=float(rises[1]),
        forward_mj_m2=float(rises[0] * EV_PER_ANG2_TO_MJ_PER_M2 / area),
        reverse_mj_m2=float(rises[1] * EV_PER_ANG2_TO_MJ_PER_M2 / area),
        projected_fmax_ev_a=float(max(forces)),
        interior_fmax_ev_a=list(map(float, forces[1:-1])),
        raw_peak_fmax_ev_a=float(np.linalg.norm(neb.true_forces[peak], axis=1).max()),
        climbing_index=peak,
        curvature=curvature,
        classification=(
            "constrained_gamma_saddle"
            if curvature and curvature["first_order_constrained_gamma"]
            else "path_maximum"
        ),
    )


def run_walls(struct, model, p, prefix, result):
    """Evaluate each separation against independently relaxed bulk energies."""
    g = references(struct, model, p)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if p["wall_stability"] == "gamma" or (
        p["wall_stability"] == "auto" and p["fe_mode"] == "wall_migration"
    ):
        result["stability"] = {}
        parents = zip(("parent_a", "parent_b"), g["bulk"])
        check_pair(parents, model, p, prefix, result["stability"])
    for tag, bulk in zip(("a", "b"), g["bulk"]):
        bulk.to_poscar(f"{prefix}_bulk_{tag}.vasp")
    result.update(
        fe_mode=p["fe_mode"],
        wall_angle=p["wall_angle"],
        wall_center=p["wall_center"],
        wall_repeat=p["wall_repeat"],
        wall_pin=p["wall_pin"],
        reference=g["record"],
        born_e=g["born"].tolist(),
        projection=g["axis"].tolist(),
        status="relaxed" if p["wall_relax"] else "built",
        cases=[],
    )
    if p["wall_anchor"] == "stationary":
        result["wall_anchor"] = p["wall_anchor"]
    for n in p["wall_periods"]:
        geom = build(g, n, p)
        cell = geom["cell"]
        cell.to_poscar(f"{prefix}_{n}_initial.vasp")
        row = dict(
            layers_per_domain=n,
            cell_a=cell.lattice.tolist(),
            nominal_spacing_a=n * geom["step"],
            area_a2=geom["area"],
            reference_counts=geom["counts"],
            pinned_atoms=int((~cell.selective_mask[:, 0]).sum()),
        )
        if p["wall_relax"]:
            cell, record = _prepare(cell.copy(), model, p, "wall_start")
            cell.to_poscar(f"{prefix}_{n}_wall.vasp")
            row.update(record)
            row.update(
                excess(
                    record["energy_ev"],
                    geom["counts"],
                    g["record"]["reference_energies_ev"],
                    geom["area"],
                )
            )
        row.update(profile(cell, geom, g, p))
        row["wall_count"] = len(row["centers_a"])
        result["cases"].append(row)
    if len(result["cases"]) == 1:
        result.structure = cell
    if p["fe_mode"] == "wall_migration":
        result["migration"] = migrate(
            cell, geom, g, model, p, prefix, result.get("stability")
        )
        result["status"] = "path_converged"
