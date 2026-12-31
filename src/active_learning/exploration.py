"""Run monitored MD exploration using the existing CANVAS integrator."""

from pathlib import Path
from tempfile import TemporaryDirectory

from canvas.core.structure import ExtXYZWriter, read_extxyz
from canvas.io.checkpoint import atomic_dump_json
from canvas.md.engine import MDEngine
from canvas.workflow.artifacts import digest_file

from .engine import ActiveLearningEngine, _load_committee


class _StopExploration(Exception):
    """An assessed configuration triggered a configured exploration limit."""


def explore(
    initial, selection_params, md_params, steps, *, base_dir=None, validate_only=False
):
    """Run one monitored branch, stopping at high disagreement or close contact.

    The interval is specified by selection_params.frame_stride, in MD steps.
    Committed output contains the monitored trajectory and the selection
    report. The trigger configuration is recorded with its step and reason.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(md_params, dict) or md_params.get("ensemble_type") not in (
        "nve",
        "nvt_langevin",
        "npt_mtk",
        "npt_berendsen",
    ):
        raise ValueError("Exploration requires NVE, Langevin NVT or NPT")
    if not isinstance(selection_params, dict):
        raise ValueError("selection must be an object")
    if "trajectories" in selection_params:
        raise ValueError("Online exploration produces its own trajectory")
    base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    initial = (base / Path(initial).expanduser()).resolve()
    output = (
        base / Path(selection_params.get("output_dir", "active_learning_selection"))
    ).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if validate_only:
        from canvas.md.schema import sanitize_md_params

        from .schema import _resolve_selection

        _resolve_selection(selection_params, base_dir=base, offline=False)
        sanitize_md_params(md_params)
        return None
    branch = dict(initial=initial, steps=steps, md=md_params)
    return explore_branches([branch], selection_params, output, base, [])


def explore_branches(branches, selection, output, base, risks):
    """Load one committee and apply one shared budget across all sources."""
    from .risk import risk_frame

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".explore-", dir=output.parent) as work:
        paths = [
            Path(work)
            / ("exploration.extxyz" if not i else f"exploration_{i:03d}.extxyz")
            for i in range(len(branches))
        ]
        for path in paths:
            path.touch()
        engine = ActiveLearningEngine(
            dict(selection, trajectories=list(map(str, paths))), base_dir=base
        )
        models, hashes = _load_committee(engine.params)
        if engine._acquisition:
            engine._acquisition.initialize(models)
        sources = [output / path.name for path in paths] + list(risks)
        engine.params["trajectories"] = list(map(str, sources))
        records, structures, features, seen = [], {}, {}, set()

        def assess(source, step, frame):
            key = f"trajectory-{source:04d}-frame-{step:08d}"
            record, candidate, pairs = engine._assess(
                models, str(sources[source]), step, key, frame
            )
            engine._record_candidate(
                record, candidate, pairs, records, structures, features, seen
            )
            return record.classification

        info = []
        for i, branch in enumerate(branches):
            info.append(
                _run_branch(
                    branch,
                    models[0],
                    base,
                    paths[i],
                    engine.params["frame_stride"],
                    i,
                    assess,
                )
            )
        for i, path in enumerate(risks, len(paths)):
            assess(i, 0, risk_frame(path))
        digests = tuple(digest_file(p) for p in paths + list(risks))
        result = engine._finish(records, structures, features, hashes, digests)
        staged = Path(work) / "result"
        result.save(staged)
        for path in paths:
            path.rename(staged / path.name)
        meta = dict(info[0])
        if len(info) > 1:
            meta["branches"] = info
        atomic_dump_json(meta, staged / "exploration.json")
        staged.rename(output)
    return output / "selection.json"


def _run_branch(branch, driver, base, trajectory, stride, source, assess):
    """Record the last screened safe frame, excluding any stop trigger."""
    initial = branch["initial"]
    structure = read_extxyz(initial, frame_idx=branch.get("frame", 0))
    md_params = branch["md"]
    md = MDEngine(structure, driver, dict(md_params, __config_directory__=str(base)))
    integrator = md.integrator
    reason = "steps_completed"
    last_safe = None
    with ExtXYZWriter(trajectory) as writer:

        def observe(state):
            nonlocal last_safe
            step = state.step_count
            snapshot = state.structure.copy()
            snapshot.lattice = state.cell.copy()
            snapshot.cartesian_coords = state.positions.copy()
            snapshot.velocities = state.velocities.copy()
            frame = {
                "lattice": snapshot.lattice,
                "positions": snapshot.cartesian_coords,
                "elements": snapshot.elements,
                "pbc": snapshot.pbc,
                "info": {**structure.info, "step": step},
                "properties": {"selective_mask": snapshot.selective_mask},
            }
            if "target_property" in branch:
                frame["info"]["target_property"] = branch["target_property"]
                snapshot.info["target_property"] = branch["target_property"]
            status = assess(source, step, frame)
            writer.write_frame(snapshot, step=step, time_fs=state.time_fs)
            if status in ("high_uncertainty", "invalid_geometry"):
                raise _StopExploration(status)
            last_safe = step // stride

        integrator.attach(observe, interval=stride)
        try:
            integrator.run(branch["steps"])
        except _StopExploration as stop:
            reason = str(stop)
    return dict(
        initial_structure=str(initial),
        initial_sha256=digest_file(initial),
        initial_frame=branch.get("frame", 0),
        last_safe_frame=last_safe,
        requested_steps=branch["steps"],
        completed_steps=integrator.step_count,
        termination_reason=reason,
        md_parameters=md_params,
        sampling_interval_steps=stride,
        trajectory=trajectory.name,
    )
