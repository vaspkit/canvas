"""Bounded multi-condition acquisition using the retained committee."""

from pathlib import Path

from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee
from .labeling import _geometry_key, structure_from_frame
from .schema import _resolve_selection


def branch_specs(sampling):
    """Accept the historical single initial state or an explicit branch list."""
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be an object")
    spec = dict(sampling)
    if type(spec.pop("continue_from_last", False)) is not bool:
        raise ValueError("continue_from_last must be boolean")
    rows = spec["branches"] if set(spec) == {"branches"} else [spec]
    if not isinstance(rows, list) or not rows:
        raise ValueError("sampling.branches requires a nonempty list")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) - {"target_property"} != {"initial", "steps", "md"}
            or not isinstance(row["initial"], str)
            or not row["initial"].strip()
            or type(row["steps"]) is not int
            or row["steps"] < 1
            or not isinstance(row["md"], dict)
        ):
            raise ValueError(
                "Each sampling branch needs initial, positive steps and md"
            )
    return rows


def sampling_settings(config, base, selection, training):
    """Validate the MD plan without loading a potential or thermostat."""
    from canvas.md.schema import MD_ALIASES, sanitize_md_params

    if "trajectories" in selection or config.get("strategy", "active") != "active":
        raise ValueError("Use active sampling without selection.trajectories")
    _resolve_selection(selection, base_dir=base, offline=False)
    for key in ("verify_deployment", "report_test_metrics"):
        if training.setdefault(key, True) is not True:
            raise ValueError(f"Sampled campaigns require training.{key}=true")
    branches = []
    for index, spec in enumerate(branch_specs(config["sampling"])):
        md = {}
        for key, value in spec["md"].items():
            name = MD_ALIASES.get(key.lower(), key.lower())
            if (
                name
                not in {
                    "ensemble_type",
                    "timestep_fs",
                    "temperature_k",
                    "random_seed",
                    "fix_com",
                    "exact_initial_temperature",
                    "zero_angular_momentum",
                    "friction_per_fs",
                    "cell_mode",
                    "target_pressure",
                    "target_pressure_2d",
                    "target_force_1d",
                    "taut_fs",
                    "taup_fs",
                    "nhc_length",
                    "num_subcycles",
                }
                or name in md
            ):
                raise ValueError(f"Unsupported or duplicate sampling.md option: {key}")
            md[name] = value
        if "ensemble_type" not in md:
            raise ValueError("sampling.md requires an ensemble_type")
        seed = md.setdefault("random_seed", selection.get("seed", 42) + index)
        if type(seed) is not int or seed < 0:
            raise ValueError("sampling.md.random_seed must be a nonnegative integer")
        params = sanitize_md_params(dict(md, total_steps=spec["steps"]))
        ensemble = params["ensemble_type"]
        if ensemble not in ("nve", "nvt_langevin", "npt_mtk", "npt_berendsen"):
            raise ValueError("sampling.md requires NVE, Langevin NVT or NPT")
        if not ensemble.startswith("npt") and md.keys() & {
            "target_pressure",
            "cell_mode",
            "target_pressure_2d",
            "target_force_1d",
            "taut_fs",
            "taup_fs",
            "nhc_length",
            "num_subcycles",
        }:
            raise ValueError("Pressure controls require an NPT branch")
        initial = (base / Path(spec["initial"]).expanduser()).resolve()
        frames = read_frames(initial)
        first = next(frames, None)
        if first is None or next(frames, None) is not None:
            raise ValueError("sampling.initial requires one ExtXYZ frame")
        cell = structure_from_frame(first)
        if ensemble.startswith("npt"):
            expected = {"in_plane": 2, "axial": 1}.get(params["cell_mode"], 3)
            if sum(cell.pbc) != expected:
                raise ValueError("NPT cell_mode and periodic dimensions disagree")
        job = dict(initial=initial,steps=spec["steps"],md=md)
        if selection.get("property_budget"):
            if spec.get("target_property") not in selection["property_budget"]:
                raise ValueError("Each branch needs a budgeted target_property")
            job["target_property"]=spec["target_property"]
        elif "target_property" in spec:
            raise ValueError("target_property needs property_budget")
        branches.append(job)
    return branches


def sample_round(
    branches, index, settings, current, dataset, directory, base, held_out, risks, carry
):
    """Continue screened positions and velocities, restarting extended variables."""
    from .exploration import explore_branches

    jobs = []
    for i, spec in enumerate(branches):
        md = dict(spec["md"])
        md["random_seed"] += index * len(branches)
        job = dict(spec, md=md)
        if index and carry:
            previous = directory.parents[1] / f"round_{index:03d}" / "selection"
            history = read_json(previous / "exploration.json")
            old = history.get("branches", [history])[i]
            if old["last_safe_frame"] is None:
                raise ValueError("No safe frame to continue after initial risk trigger")
            job.update(
                initial=previous / old["trajectory"], frame=old["last_safe_frame"]
            )
        jobs.append(job)
    reference = dataset / "train.extxyz"
    if not directory.exists():
        explore_branches(
            jobs,
            dict(
                settings,
                accepted_committee=str(current),
                training_reference=str(reference),
                output_dir=str(directory),
            ),
            directory,
            base,
            risks,
        )
    metadata = directory / "exploration.json"
    info = read_json(metadata)
    report = read_json(directory / "selection.json")
    models = read_accepted_committee(current)["models"]
    files = []
    records = []
    for i, (row, job) in enumerate(
        zip(info.get("branches", [info]), jobs, strict=True)
    ):
        path = directory / (
            "exploration.extxyz" if not i else f"exploration_{i:03d}.extxyz"
        )
        files.append(path)
        if (
            row["initial_sha256"] != digest_file(job["initial"])
            or row.get("initial_frame", 0) != job.get("frame", 0)
            or row["md_parameters"] != job["md"]
            or row["requested_steps"] != job["steps"]
        ):
            raise ValueError("Sampling artifacts differ from the retained round inputs")
        if any(
            _geometry_key(structure_from_frame(f)) in held_out
            for f in read_frames(path)
        ):
            raise ValueError("Sampled trajectory overlaps held-out data")
        records.append(
            dict(
                seed=job["md"]["random_seed"],
                completed_steps=row["completed_steps"],
                termination_reason=row["termination_reason"],
                trajectory_sha256=digest_file(path),
            )
        )
    hashes = {str(p): digest_file(p) for p in files + risks}
    if (
        report["model_sha256"] != {m["model_path"]: m["sha256"] for m in models}
        or report["training_reference_sha256"] != digest_file(reference)
        or report["trajectory_sha256"] != hashes
    ):
        raise ValueError("Sampling artifacts differ from the retained round inputs")
    summary = dict(
        records[0],
        committee_sha256=digest_file(current),
        driver_sha256=models[0]["sha256"],
    )
    if len(records) > 1:
        summary["branches"] = records
    return (metadata, *files), summary
