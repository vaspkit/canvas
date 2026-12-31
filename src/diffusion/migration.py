"""Build ordered endpoints and drive independent, restartable NEB paths."""

from pathlib import Path

import numpy as np

from canvas.core.execution import current_execution, ordered_potential_map
from canvas.core.structure import write_extxyz
from canvas.defect.generator import edit
from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
)
from canvas.free_energy.window_cache import transfer_hash, unpack_record
from canvas.neb.engine import NEBEngine
from canvas.neb.schema import resolve_neb_params
from canvas.neb.transfer import local_identity, pair_contract
from canvas.neb.validation import check_path
from canvas.relax.sampling import sample_resources


def endpoints(host, moves, *, vacancy=None, insert=None):
    """Apply labelled simultaneous Cartesian displacements without rewrapping.

    Moves are [one-based original atom, dx, dy, dz] in Å. A vacancy is a
    one-based removed host site. An inserted atom is always appended and
    indexed as N+1. The caller supplies its species and fractional position.
    """
    if vacancy is not None and insert is not None:
        raise ValueError("Specify one defect mechanism at a time")
    removed = []
    if vacancy is not None:
        if type(vacancy) is not int or not 1 <= vacancy <= len(host):
            raise ValueError("Invalid vacancy")
        removed = [vacancy-1]
    initial, indices = edit(host, remove=removed, add=insert)
    positions = initial.cartesian_coords.copy()
    indices = [i+1 if i is not None else len(host)+1 for i in indices]
    moved = set()
    for label, *dr in moves:
        if type(label) is not int or label not in indices or label in moved:
            raise ValueError("Duplicate or missing atom")
        index = indices.index(label)
        if len(dr) != 3 or not np.isfinite(dr).all() or not np.linalg.norm(dr):
            raise ValueError("Supply a nonzero Cartesian vector")
        if np.any(np.array(dr)[~initial.selective_mask[index]]):
            raise ValueError("Cannot move a frozen coordinate")
        positions[index] += dr
        moved.add(label)
    if not moved:
        raise ValueError("No moving atoms")
    final = initial.copy()
    final.cartesian_coords = positions
    return initial, final


def from_hop(host, sites, row, *, atom_ids=None, species=None):
    """Translate a catalogue edge to a vacancy or interstitial jump.

    The vacancy travels i to j. The atom at j travels in the opposite
    direction. The displacement already includes the periodic translation.
    """
    i, j = row["start"]-1, row["end"]-1
    dr = np.asarray(row["displacement_A"])
    if species is not None and atom_ids is None:
        return endpoints(host, [[len(host)+1, *dr]], insert=(species, sites[i]))
    if species is not None or atom_ids is None or i == j:
        raise ValueError("Vacancy hops require two distinct host sites")
    if len(atom_ids) != len(sites) or len(set(atom_ids)) != len(sites):
        raise ValueError("Expected a bijection to selected host sites")
    for k in (i, j):
        if not 1 <= atom_ids[k] <= len(host):
            raise ValueError("Invalid host atom index")
        delta = sites[k]-host.frac_coords[atom_ids[k]-1]
        flags = np.array(host.pbc, bool)
        delta[flags] -= np.rint(delta[flags])
        if np.linalg.norm(delta @ host.lattice) > 1e-6:
            raise ValueError("Catalogue and host site identities differ")
    return endpoints(host, [[atom_ids[j], *(-dr)]], vacancy=atom_ids[i])


def run_paths(pairs, potential, directory, params=None, resume=False, *, workers=1):
    """Run a labelled series in isolated folders, ranking converged paths only.

    Coordinates already encode the image choice. Linear initialization
    preserves winding. The physical calculator still uses the actual PBC.
    """
    options = dict(params or {})
    required = dict(use_mic=False, interp_method="linear", climb_image=True,
                    atom_mapping="input", variable_cell=False)
    for key, value in required.items():
        if options.setdefault(key, value) != value:
            raise ValueError(f"Explicit hop paths require {key}={value}")
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive path worker count")
    if workers > 1:
        inner = current_execution(dict(options, parallel_backend="auto"))
        if inner["num_workers"] > 1 or options.get("vibration_workers", 1) > 1:
            raise ValueError("Cannot nest image or Hessian workers inside path workers")
        resources = sample_resources(
            dict(options, num_workers=workers), potential, "neb"
        )
        # The outer pool owns the CPU budget. Image batches stay local.
        options.update(num_workers=1, parallel_backend="serial",
                       inference_batch=resources["inference_batch"])
    jobs = [(n, a, b, Path(directory)/f"path_{n:04d}", options, resume)
            for n, (a, b) in enumerate(pairs, 1)]
    if not resume:
        for job in jobs:
            for filename in ("checkpoint.json", "completed.json"):
                if (job[3]/filename).exists():
                    raise FileExistsError(job[3]/filename)

    def collect(results):
        rows = []
        for row in results:
            rows.append(row)
            atomic_dump_json(rows, Path(directory)/"paths.json")
        return sorted(rows, key=lambda item: item.get("forward_eV", np.inf))

    if workers == 1 or len(jobs) < 2:
        return collect(_solve_path(potential, job) for job in jobs)
    resources["num_workers"] = min(workers, len(jobs))
    return collect(ordered_potential_map(potential, _solve_path, jobs, resources))


def _solve_path(potential, job):
    number, start, end, target, options, resume = job
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target/"checkpoint.json"
    done = target/"completed.json"
    row = dict(path=number, status="failed")
    try:
        identity = calculation_identity([start, end], potential, options, "neb")
        controls = resolve_neb_params(dict(options, check_initial_path=True))
        scope = pair_contract(start, end, potential, controls)
        if scope is not None:
            scope.update(schema="canvas.path-1", path=number)
            if "min_distance_ratio" not in options:
                scope["final_min_distance_ratio"] = .4
        if resume and done.exists():
            saved = load_checkpoint(done)
            if not saved:
                raise ValueError("Unreadable completed path")
            identity = local_identity(
                saved, identity, [start, end], potential, options, "neb",
            )
            record = unpack_record(saved, scope, identity)
            if "payload" in saved:
                if not record["complete"]:
                    raise ValueError("Incomplete path receipt")
                previous = record["data"]
            else:
                previous = record["result"]
            if (previous["status"] != "converged" or previous["path"] != number
                    or not np.isfinite([previous["forward_eV"],
                                       previous["reverse_eV"]]).all()):
                raise ValueError("Invalid completed path")
            # Never promote an old endpoint-only energy difference to a rate.
            if min(previous["forward_eV"], previous["reverse_eV"]) <= 0:
                return dict(path=number, status="unverified")
            return previous
        settings = dict(options, final_structure=end, checkpoint_file=str(checkpoint),
                        output_prefix=str(target/"hop"), check_initial_path=True,
                        resume_calc=resume and checkpoint.exists())
        result = NEBEngine(start, potential, settings).run()
        check_path(result.path_structures, options.get("min_distance_ratio", .4))
        write_extxyz(target/"endpoints.extxyz", [start, end])
        audit = result.multi_ci or result.saddle_check
        if not result.is_converged or not result.climbing_active:
            row["status"] = "unconverged"
        # The band peak includes the endpoints. An internal transition state
        # must rise above both endpoint energies (eV). This necessary condition
        # alone does not certify the Hessian of an interior maximum.
        elif not (result.forward_barrier > 0 and result.reverse_barrier > 0):
            row["status"] = "unverified"
        elif audit and audit["status"] not in ("verified", "first_order"):
            row["status"] = "unverified"
        else:
            row.update(status="converged", forward_eV=float(result.forward_barrier),
                       reverse_eV=float(result.reverse_barrier), audit=audit)
            receipt = dict(calculation_identity=identity, result=row)
            if scope is not None:
                receipt["transfer_sha256"] = transfer_hash(scope, receipt)
            atomic_dump_json(receipt, done)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        row["error"] = str(exc)
    return row


def run_orbits(host, potential, directory, catalogue_params, params=None, *,
               species=None, workers=1, resume=False):
    """Solve one fixed-cell band per undirected orbit of the selected sites.

    For vacancies select a single host species. For interstitials supply the
    inserted species and non-lattice sites. Orbit members index the full edge
    list (one-based), not the barrier-sorted results. Rates are per edge.
    The calculator must respect the symmetry of the decorated host.
    """
    from canvas.core.selector import AtomSelector
    from .pathways import catalogue, path_orbits, site_positions
    from .schema import resolve_diffusion_params

    p = resolve_diffusion_params(catalogue_params)
    if p["hops"] or p["kmc_steps"]:
        raise ValueError("Orbit searches require geometric sites, not KMC rates")
    if workers > 1 and (params or {}).get("vibration_workers", 1) > 1:
        raise ValueError("Cannot nest Hessian workers inside path workers")
    sites = site_positions(host, p)
    ids = None
    if p["site_type"] == "lattice":
        expr = p["select_atoms"]
        indices = AtomSelector(host).select(atoms=None if expr == "all" else expr)
        if species is not None or len({host.elements[i] for i in indices}) != 1:
            raise ValueError("Vacancies require a single host species")
        ids = (indices + 1).tolist()
    elif not species:
        raise ValueError("Specify the interstitial species")
    paths = list(catalogue(host, sites, p["search_radius"]))
    # A vacancy cannot exchange with its own periodic image.
    if ids is not None:
        paths = [r for r in paths if r["start"] != r["end"]]
    if not paths:
        raise ValueError("No eligible paths within search_radius")
    groups = path_orbits(host, sites, paths, p["symmetry_prec"])
    pairs = [from_hop(host, sites, paths[g[0]-1], atom_ids=ids, species=species)
             for g in groups]
    rows = run_paths(pairs, potential, directory, params, resume, workers=workers)
    for row in rows:
        row["members"] = groups[row["path"]-1]
    atomic_dump_json(dict(sites=sites.tolist(), paths=paths, results=rows),
                     Path(directory)/"orbits.json")
    return rows
