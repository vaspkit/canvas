"""Bounded multi-composition and multi-seed searches with full-cell snapshots."""

from collections import Counter
from contextlib import ExitStack
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path

import numpy as np

from canvas.crystor.result import CrystorResult
from canvas.crystor.schema import CRYSTOR_SPECS, parse_composition
from canvas.workflow.artifacts import (
    atomic_write,
    digest,
    digest_file,
    load_artifact,
    save_artifact,
)


def enumerate_formulas(elements, limit):
    """Yield each primitive stoichiometry once, including elemental endpoints."""
    if math.comb(len(elements) + limit, limit) > 10001:
        raise ValueError("Reduce formula_atom_limit or supply explicit formulas.")
    for size in range(1, limit + 1):
        for sites in combinations_with_replacement(elements, size):
            counts = Counter(sites)
            if math.gcd(*counts.values()) == 1:
                yield "".join(e + (str(n) if n > 1 else "") for e, n in counts.items())


def composition(formula):
    counts = parse_composition(formula)
    divisor = math.gcd(*counts.values())
    return tuple(sorted((e, n // divisor) for e, n in counts.items()))


def validate_campaign(p):
    """Validate the shared native controls before any force evaluations."""
    elements = p["composition_elements"]
    seeds = p["search_seeds"]
    tasks = p["screen_tasks"]
    if any(not isinstance(v, list) for v in (elements, seeds, tasks)):
        raise ValueError("Use arrays for elements, seeds and screening tasks.")
    if (
        any(p[k] <= 0 for k in ("stress_tol", "max_step"))
        or min(p["grad_tol"], p["min_distance"]) < 0
    ):
        raise ValueError("Use positive relaxation tolerances and distance limits.")
    if p["formula_atom_limit"] < 1 or p["screen_limit"] < 1 or p["search_patience"] < 0:
        raise ValueError("Check formula_atom_limit, screen_limit and search_patience.")
    if p["energy_window_ev_atom"] < 0 and p["energy_window_ev_atom"] != -1:
        raise ValueError("Use -1 to disable energy filtering or a nonnegative window.")
    if p["hull_limit_ev_atom"] < 0:
        raise ValueError("Use a nonnegative hull window.")
    if p["search_patience"] and not (p["phase_deduplication"] and p["relax_atoms"]):
        raise ValueError(
            "Repeated-basin stopping requires relaxation and phase_deduplication."
        )
    if (p["energy_window_ev_atom"] >= 0 or tasks) and not p["relax_atoms"]:
        raise ValueError("Energy screening requires relaxed structures.")
    if seeds and (
        any(type(n) is not int or n < 0 for n in seeds) or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use distinct nonnegative integer search_seeds.")
    if elements:
        if (
            any(not isinstance(e, str) for e in elements)
            or p["additional_formulas"]
            or len(set(elements)) != len(elements)
        ):
            raise ValueError("Use distinct elements instead of additional_formulas.")
        for e in elements:
            if not isinstance(e, str) or parse_composition(e) != {e: 1}:
                raise ValueError("Specify element symbols in composition_elements.")
        if not p["target_formula"]:
            p["target_formula"] = elements[0]
        if composition(p["target_formula"]) not in {
            composition(f)
            for f in enumerate_formulas(elements, p["formula_atom_limit"])
        }:
            raise ValueError("target_formula is outside the composition grid.")
    if not 0 < p["screen_volume_range"] < 1 or p["screen_temp_max"] <= 0:
        raise ValueError(
            "Use a positive temperature and volume fraction between 0 and 1."
        )
    if tasks:
        if tasks not in (["soec"], ["soec", "phonon"], ["soec", "phonon", "qha"]):
            raise ValueError("Use an ordered prefix of [soec, phonon, qha].")
        if p["lattice_dim"] != "3D" or p["target_pressure"] or not p["relax_cell"]:
            raise ValueError(
                "Property screening requires relaxed bulk at zero pressure."
            )
        for name in ("screen_mesh", "screen_supercell"):
            if (
                not isinstance(p[name], list)
                or len(p[name]) != 3
                or any(type(n) is not int or n < 1 for n in p[name])
            ):
                raise ValueError(f"{name} requires three positive integers.")
    if any((tasks, elements, seeds, p["save_database"], p["resume_search"])):
        prefix = p["output_prefix"]
        if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
            raise ValueError(
                "Use a simple campaign output_prefix and set output_directory."
            )


def choose_pair(rng, pairs, attempts, accepted):
    """Cover untried pairs first, then balance exposure and smoothed success."""
    unseen = [pair for pair in pairs if not attempts[pair]]
    if unseen:
        return unseen[int(rng.integers(len(unseen)))]
    weights = np.array(
        [
            (1 + accepted[k]) / ((2 + attempts[k]) * math.sqrt(1 + attempts[k]))
            for k in pairs
        ]
    )
    return pairs[int(rng.choice(len(pairs), p=weights / weights.sum()))]


def duplicate_input(cell, seen):
    """Skip only identical cells modulo atom order and periodic wrapping."""
    positions = cell.frac_coords.copy()
    positions[:, list(cell.pbc)] %= 1
    key = (
        tuple(cell.pbc),
        tuple(cell.lattice.flat),
        tuple(sorted((e, *xyz) for e, xyz in zip(cell.elements, positions))),
    )
    if key in seen:
        return True
    seen[key] = True
    return False


def model_input(engine):
    """Record the actual model, including independent artifact checksums."""
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

    model = engine.potential
    if not engine.quench_relaxation:
        return {}, {}
    if isinstance(model, LennardJonesPotential):
        return dict(
            potential_type="lj",
            lj_epsilon=model.epsilon,
            lj_sigma=model.sigma,
            lj_cutoff=model.cutoff,
        ), {}
    types = {
        "EAMPotential": "eam",
        "MACEPotential": "mace",
        "HyFFPotential": "hyff",
        "SWPotential": "sw",
        "TersoffPotential": "tersoff",
        "MEAMPotential": "meam",
    }
    from canvas.potentials.mlip.ml import MLCalculatorPotential

    kind = types.get(type(model).__name__)
    if isinstance(model, MLCalculatorPotential):
        kind = model.kind
    if not kind or not isinstance(getattr(model, "model_path", None), (str, Path)):
        raise ValueError("Campaigns require a reproducible single-file native model.")
    path = Path(model.model_path).resolve()
    sha = digest_file(path)
    if sha != model._checkpoint_model_file()["sha256"]:
        raise ValueError("Model file changed after loading.")
    options = dict(potential_type=kind, potential_file=str(path))
    if isinstance(model, MLCalculatorPotential) and model.dataset_type:
        options["dataset_type"] = model.dataset_type
    if kind == "hyff":
        model.verify_files()
        options["compute_device"] = model.device
        files = {str(path): sha}
        if model.architecture:
            files[model.architecture["path"]] = model.architecture["sha256"]
        return options, files
    if kind == "eam":
        options["pair_style"] = model.pair_style
    if kind == "mace":
        options.update(compute_device=model.device, tensor_dtype=model.dtype)
        if model.dataset_type:
            options["dataset_type"] = model.dataset_type
    if kind == "meam":
        library = model.library_file
        library_sha = digest_file(library)
        if library_sha != model.config["library_sha256"]:
            raise ValueError("MEAM library changed after loading.")
        options.update(
            library_file=library,
            meam_elements=" ".join(model.config["meam_elements"]),
        )
        return options, {str(path): sha, library: library_sha}
    return options, {str(path): sha}


def code_digest():
    """Fingerprint importable sources and the symmetry tables used for sampling."""
    from canvas.workflow.checkpoint import source_digest as package_digest

    tables = sorted((Path(__file__).parent / "data").glob("*.json"))
    return digest(
        [package_digest(), [(file.name, digest_file(file)) for file in tables]]
    )


def one_search(child, identity, reuse):
    """Reconstruct a completed search only when both input and output match."""
    folder = child.output_directory
    record = folder / (child.output_prefix + "_search.json")
    payload = record.with_suffix(".artifact.json")
    if reuse and record.is_file() and payload.is_file():
        receipt = json.loads(record.read_text())
        if (
            receipt["identity"] == identity
            and digest_file(payload) == receipt["sha256"]
        ):
            data = load_artifact(payload, receipt["sha256"])
            return CrystorResult(**data), True
    with ExitStack() as stack:
        result = child._run_search(stack)
    if (
        reuse
        and result.structures
        and not result.statistics["unresolved_mapping_pairs"]
    ):
        checksum = save_artifact(payload, vars(result))
        atomic_write(record, dict(identity=identity, sha256=checksum))
    return result, False


def run_campaign(engine):
    """Keep the primary search API and attach composition-wide results."""
    from canvas import __version__
    from canvas.phase import phase_diagram
    from canvas.workflow.screening import screen_properties, write_report

    p = engine.params
    formulas = [engine.target_formula, *p["additional_formulas"]]
    if p["composition_elements"]:
        formulas.extend(
            f
            for f in enumerate_formulas(
                p["composition_elements"], p["formula_atom_limit"]
            )
            if composition(f) != composition(formulas[0])
        )
    if len(set(map(composition, formulas))) != len(formulas):
        raise ValueError("Duplicate reduced composition in campaign.")
    seeds = p["search_seeds"] or [engine.random_seed]
    model, files = model_input(engine)
    base = engine.output_directory
    prefix = engine.output_prefix
    code = code_digest()
    defaults = {spec.name: p[spec.name] for spec in CRYSTOR_SPECS}
    defaults.update(
        composition_elements=[],
        additional_formulas=[],
        search_seeds=[],
        save_database=False,
        resume_search=False,
        screen_tasks=[],
    )
    report = dict(
        pressure_gpa=engine.target_pressure,
        searches=[],
        phases=[],
        version=__version__,
        model=model,
        files=files,
        source_hash=code,
        candidates=[],
        status="running",
    )
    path = base / f"{prefix}_screening.json"
    structures = {}
    records = {}
    primary = None
    for i, formula in enumerate(formulas):
        previous = []
        engine.deduplicator._geometry_cache.clear()
        for j, seed in enumerate(seeds):
            folder = base if i == 0 else base / f"composition_{i:03d}"
            if j:
                folder = folder / f"seed_{seed}"
            options = dict(
                defaults,
                target_formula=formula,
                random_seed=seed,
                output_directory=str(folder),
            )
            child = type(engine)(
                options, potential=engine.potential, auto_plot=p.get("auto_plot", True)
            )
            options = {k: v for k, v in options.items() if v is not None}
            request = dict(
                schema_version="1.0",
                system=dict(task_type="crystor"),
                plot=dict(auto_plot=p.get("auto_plot", True)),
                crystor=options,
            )
            if model:
                request["potential"] = model
            else:
                request["potential"] = {"potential_type": "lj"}
            identity = digest([request, files, code, __version__])
            result, reused = one_search(child, identity, p["resume_search"])
            if primary is None:
                primary = result
            stats = result.statistics
            report["searches"].append(
                dict(
                    formula=formula,
                    seed=seed,
                    folder=str(folder.relative_to(base)),
                    retained=result.num_generated,
                    failed=stats["failed"],
                    reused=reused,
                    attempts=stats["total_generation_attempts"],
                    evaluated=stats["raw_generated"],
                    termination=stats["termination_reason"],
                    groups=stats["group_pair_statistics"],
                    generation_rejections=stats["generation_rejections"],
                    incompatible_group_pairs=stats["incompatible_group_pairs"],
                    exclusions=stats["energy_window_exclusions"],
                    unresolved=bool(stats["unresolved_mapping_pairs"]),
                    identity=identity,
                )
            )
            for rank, cell in enumerate(result.structures, 1):
                name = f"{formula}_{rank}" if not j else f"{formula}_s{seed}_{rank}"
                records[name] = (request, identity)
                structures[name] = cell
                previous.append(name)
            atomic_write(path, report)
        cells = [structures[n].copy() for n in previous]
        for name, cell in zip(previous, cells):
            cell.info["campaign_name"] = name
        selected = (
            engine.deduplicator.deduplicate(cells)
            if len(seeds) > 1 and cells
            else cells
        )
        keep = {s.info["campaign_name"] for s in selected}
        if len(seeds) > 1 and cells and engine.deduplicator.last_unresolved_pairs:
            report["searches"][-1]["unresolved"] = True
        for name in previous:
            cell = structures[name]
            row = dict(
                name=name,
                formula=formula,
                seed=records[name][0]["crystor"]["random_seed"],
                initial_group=cell.info.get("initial_space_group"),
                trial_id=cell.info.get("trial_id"),
                volume_a3=cell.volume,
                enthalpy_ev_atom=cell.info.get("enthalpy_per_atom"),
                group=cell.info.get("space_group"),
                verified=bool(cell.info.get("symmetry_verified")),
                energy_ev_atom=cell.info.get("energy_per_atom"),
                status="retained" if name in keep else "duplicate",
            )
            report["candidates"].append(row)
            if name in keep and engine.quench_relaxation and result.dimension == "3D":
                report["phases"].append(
                    dict(
                        name=name,
                        composition=dict(Counter(cell.elements)),
                        energy_ev=cell.info["energy_per_atom"] * cell.num_atoms,
                        volume_a3=cell.volume,
                    )
                )
    report["missing_references"] = sorted(
        set().union(*(dict(composition(f)) for f in formulas))
        - {
            next(iter(r["composition"]))
            for r in report["phases"]
            if len(r["composition"]) == 1
        }
    )
    if report["phases"] and not report["missing_references"]:
        report["hull"] = phase_diagram(report["phases"], engine.target_pressure)
        by_name = {r["name"]: r for r in report["hull"]["phases"]}
        for row in report["candidates"]:
            if row["name"] in by_name:
                phase = by_name[row["name"]]
                for key in (
                    "formation_ev_atom",
                    "above_hull_ev_atom",
                    "on_hull",
                    "decomposition",
                ):
                    row[key] = phase[key]
    report["coverage"] = {}
    for formula in formulas:
        hits = Counter(
            (r["seed"], r["group"])
            for r in report["candidates"]
            if r["formula"] == formula and r["verified"]
        )
        report["coverage"][formula] = {
            group: sum((seed, group) in hits for seed in seeds) / len(seeds)
            for group in sorted({key[1] for key in hits})
        }
    report["status"] = (
        "partial"
        if any(not s["retained"] or s["unresolved"] for s in report["searches"])
        else "completed"
    )
    atomic_write(path, report)
    if p["screen_tasks"]:
        screen_properties(engine, report, structures)
    report["screen_settings"] = {
        key: p[key]
        for key in (
            "screen_tasks",
            "screen_supercell",
            "screen_mesh",
            "screen_limit",
            "screen_temp_max",
            "screen_volume_range",
            "hull_limit_ev_atom",
        )
    }
    if p["save_database"]:
        from canvas.database import MaterialDatabase

        db = MaterialDatabase(base / "materials.sqlite")
        for row in report["candidates"]:
            name = row["name"]
            request, identity = records[name]
            row["record_id"] = db.store(
                structures[name], row, request, identity, report, path
            )
    if p["screen_tasks"]:
        write_report(report, base / f"{prefix}_screening.pdf")
    primary.metadata["screening"] = report
    atomic_write(path, report)
    return primary
