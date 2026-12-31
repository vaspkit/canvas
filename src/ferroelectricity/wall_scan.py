"""Matched boundary and size comparisons for zero-field domain walls."""

from itertools import product
from pathlib import Path

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.io.json_files import atomic_write
from .engine import run_ferroelectricity
from .schema import resolve_ferroelectricity_params


def reaction_forces(cell, potential):
    """Evaluate external reactions -F on fixed components in eV/angstrom."""
    fixed = ~cell.selective_mask
    indices = np.flatnonzero(fixed.any(axis=1))
    if not len(indices):
        return dict(atoms=[], reaction_ev_a=[], max_norm_ev_a=None)
    free = cell.copy()
    free.selective_mask = np.ones_like(fixed)
    forces = np.asarray(potential.compute(free, True, False)[1], float)
    if forces.shape != fixed.shape or not np.isfinite(forces).all():
        raise ValueError("Expected raw finite Cartesian forces on every wall atom.")
    reactions = np.where(fixed, -forces, 0.)[indices]
    return dict(atoms=(indices + 1).tolist(), reaction_ev_a=reactions.tolist(),
                max_norm_ev_a=float(np.linalg.norm(reactions, axis=1).max()))


def _check_path(start, final, migration):
    """Recheck the saved endpoint identities and reject a plateau at the peak."""
    if (list(start.elements) != list(final.elements)
            or not np.allclose(start.lattice, final.lattice, atol=1e-8, rtol=0)
            or not np.array_equal(start.selective_mask, final.selective_mask)):
        raise ValueError("Different endpoint atom order, lattice or anchoring")
    shift = minimum_image(final.cartesian_coords - start.cartesian_coords, start.lattice)
    if np.any(np.abs(shift[~start.selective_mask]) > 1e-8):
        raise ValueError("Different fixed endpoint coordinates")
    e = np.asarray(migration["energy_ev"])
    i = migration["climbing_index"]
    if (not np.isfinite(e).all() or not 0 < i < len(e) - 1
            or e[i] <= np.delete(e, i).max()):
        raise ValueError("No unique interior energy maximum")


def run_wall_scan(struct, potential, params, *, widths, repeats, anchors, directory):
    """Run a Cartesian product of wall controls in a new output directory.

    Each point calls the native wall solver, preserving its survival, cage,
    convergence and migration checks. Failed points retain their reason and
    no barrier. Use a separate call for each material and twin angle.
    """
    if params.get("fe_mode") not in ("domain_wall", "wall_migration"):
        raise ValueError("Specify fe_mode=domain_wall or wall_migration.")
    root = Path(directory).expanduser()
    plans = {}
    for width, repeat, anchor in product(widths, repeats, anchors):
        if anchor not in ("free", "both", "stationary"):
            raise ValueError("Use free, both or stationary as the wall anchor.")
        p = resolve_ferroelectricity_params(dict(
            params, wall_periods=[width], wall_repeat=repeat, wall_pin=anchor != "free",
            wall_anchor="both" if anchor == "free" else anchor,
        ))
        tag = f"n{width}_{repeat[0]}x{repeat[1]}_{anchor}"
        if tag in plans:
            raise ValueError(f"Duplicate wall condition {tag}")
        p["output_prefix"] = str(root / tag / "wall")
        plans[tag] = (p, anchor)
    if not plans:
        raise ValueError("Supply at least one width, lateral repeat and anchor.")
    root.mkdir(parents=True, exist_ok=False)
    records = []
    for tag, (p, anchor) in plans.items():
        row = dict(case=tag, layers=p["wall_periods"][0], repeat=p["wall_repeat"],
                   anchor=anchor, angle=p["wall_angle"], migration=None,
                   surviving_domains=None)
        records.append(row)
        try:
            result = run_ferroelectricity(struct.copy(), potential, p)
            case = result["cases"][0]
            start = result.structure
            row.update(status=result["status"], surviving_domains=case["wall_count"] == 2,
                       centers_a=case["centers_a"], widths_a=case["widths_a"],
                       mean_mj_m2=case.get("mean_mj_m2"),
                       start_reaction=reaction_forces(start, potential))
            if p["fe_mode"] == "wall_migration":
                final = Structure.from_file(p["output_prefix"] + "_final.vasp",
                                            backend=None)
                path = result["migration"]
                _check_path(start, final, path)
                row["final_reaction"] = reaction_forces(final, potential)
                row["migration"] = {key: path[key] for key in (
                    "centers_a", "travel_a", "forward_mj_m2", "reverse_mj_m2",
                    "classification",
                )}
        except (RuntimeError, ValueError) as error:
            row.update(status="failed", reason=str(error))
            if any(msg in str(error) for msg in (
                    "surviving walls", "wall count", "Far-field order lost")):
                row["surviving_domains"] = False
        atomic_write(root / "scan.json", records)
    return records
