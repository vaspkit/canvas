"""Label selected periodic configurations using a local VASP executable."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess  # Retain the legacy labeling subprocess patch point.
from tempfile import TemporaryDirectory
from time import monotonic

from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.potentials.dft.vasp_static import (
    _job_inputs, atom_order, execute_static, input_species, read_static,
)
from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json

from .labeling import ReferenceFrame, _write_reference, structure_from_frame


def _read_static_labels(job, structure, order, *, stress=False):
    """Convert a verified static calculation to a training label."""
    result = read_static(job, structure, order, stress=stress)
    return ReferenceFrame(structure, result.energy, result.forces, result.stress,
                          result.calculation_record)


def _prepare_attempt(job):
    # Keep the failed attempt and its logs at a unique sibling path.
    if job.exists():
        index = 0
        while job.with_name(f"{job.name}.failed_{index:03d}").exists():
            index += 1
        job.rename(job.with_name(f"{job.name}.failed_{index:03d}"))
    job.mkdir()


def _category(error, job):
    """Classify the earliest observable failure without changing DFT settings."""
    if isinstance(error, subprocess.TimeoutExpired):
        return "timeout"
    if isinstance(error, subprocess.CalledProcessError):
        return "process"
    if isinstance(error, OSError):
        return "io"
    text = str(error)
    if "SCF convergence" in text:
        output = (job / "OUTCAR").read_text(errors="replace")
        return "scf" if "EDIFF is reached" not in output else "incomplete"
    if "truncated" in text:
        return "incomplete"
    if "static VASP calculation" in text:
        return "ionic"
    if "positions" in text or "geometry" in text:
        return "geometry"
    return "invalid"


def label_settings(config_path, base_dir=None):
    """Resolve an external labeling protocol before allocating a batch."""
    if isinstance(config_path, dict):
        config = config_path
        base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    else:
        config_path = Path(config_path).resolve()
        config = read_json(config_path)
        base = config_path.parent
    required = {"executable", "incar", "kpoints", "potcar"}
    if not isinstance(config, dict) or not required <= config.keys() or (
        config.keys() - required - {"timeout_seconds", "require_stress", "workers", "retries", "retry_on", "timeout_factor"}
    ):
        raise ValueError("VASP labeling requires executable, incar, kpoints and potcar")
    inputs = {key: (base / Path(config[key]).expanduser()).resolve(strict=True)
              for key in sorted(required)}
    if any(not path.is_file() for path in inputs.values()):
        raise ValueError("VASP inputs must be regular files")
    for name, default, minimum, maximum in (("workers", 1, 1, 64), ("retries", 0, 0, 5)):
        count = config.get(name, default)
        if type(count) is not int or not minimum <= count <= maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    timeout = config.get("timeout_seconds", 120)
    if type(timeout) is not int or timeout < 1:
        raise ValueError("timeout_seconds must be a positive integer")
    if "retry_on" in config or "timeout_factor" in config:
        categories = config.get("retry_on")
        factor = config.get("timeout_factor", 1)
        if (not isinstance(categories, list) or not categories
                or not all(k in ("scf", "timeout", "process", "incomplete", "io")
                           for k in categories)
                or len(set(categories)) != len(categories) or not config.get("retries")
                or type(factor) is not int or not 1 <= factor <= 4
                or (factor != 1 and "timeout" not in categories)):
            raise ValueError("Use retry_on with bounded retries and timeout_factor 1 to 4")
    stress = config.get("require_stress", False)
    if type(stress) is not bool:
        raise ValueError("require_stress must be boolean")
    species = input_species(inputs, strict=stress)
    hashes = {key: digest_file(path) for key, path in inputs.items()}
    return inputs, hashes, timeout, stress, species


def label_selected(selection_dir, config_path, output_dir, *, resume=False,
                   base_dir=None, validate_only=False):
    """Run one static single-point job per selected frame and export reference labels.

    Supply explicit local vasp_std, INCAR, KPOINTS and POTCAR paths. The POTCAR
    dataset order must match CANVAS POSCAR species order. Failed jobs retain
    their logs. On explicit resume, verified completed jobs are reused.
    A complete batch is indicated by provenance.json. Run one writer per
    output directory.
    """
    selection_dir = Path(selection_dir).resolve()
    output = Path(output_dir).resolve()
    inputs, hashes, timeout, stress, species = label_settings(config_path, base_dir)
    cfg = config_path if isinstance(config_path, dict) else read_json(Path(config_path))
    workers, retries = cfg.get("workers",1), cfg.get("retries",0)
    options = {"stress": True} if stress else {}
    report = read_json(selection_dir / "selection.json")
    candidates = selection_dir / "candidates.extxyz"
    if report.get("schema_version") != 1 or digest_file(candidates) != report["candidates_sha256"]:
        raise ValueError("Selection manifest and candidate file do not match")
    frames = list(read_frames(candidates))
    ids = [frame["info"].get("candidate_id") for frame in frames]
    if (not ids or any(not isinstance(key, str) or not key for key in ids)
            or len(set(ids)) != len(ids)
            or ids != [row["candidate_id"] for row in report["selected"]]):
        raise ValueError("Candidate IDs do not match a nonempty selection")
    structures = [structure_from_frame(frame) for frame in frames]
    if any(not all(structure.pbc) or structure.species != species for structure in structures):
        raise ValueError("VASP labeling requires 3D periodic candidates matching POTCAR species order")
    identity = {"schema_version": 1, "selection_sha256": digest_file(selection_dir / "selection.json"),
                "candidates_sha256": report["candidates_sha256"], "input_sha256": hashes,
                "candidate_ids": ids}
    if "retry_on" in cfg:
        identity["recovery"] = dict(
            retries=retries, categories=sorted(cfg["retry_on"]),
            timeout=timeout, factor=cfg.get("timeout_factor", 1),
        )
    if stress:
        identity["require_stress"] = True
    if validate_only:
        return None
    state_path = output / "labeling_state.json"
    if resume and state_path.is_file():
        state = read_json(state_path)
        if state["identity"] != identity:
            raise ValueError("VASP resume inputs do not match the original batch")
    else:
        if resume and output.is_dir():
            if any(output.iterdir()):
                raise ValueError("Existing VASP output has no labeling_state.json to resume")
        else:
            output.mkdir(parents=True, exist_ok=False)
        state = {"identity": identity, "completed": {}}
        atomic_dump_json(state, state_path)
    completed = state["completed"]
    if completed.keys() - set(ids):
        raise ValueError("VASP resume state contains unknown candidate IDs")

    # Verify every completed job before launching any further jobs.
    verified = {}
    for index, (key, structure) in enumerate(zip(ids, structures)):
        job = output / f"job_{index:04d}"
        order = atom_order(structure)
        if key in completed:
            receipt = completed[key]
            if (_job_inputs(job) != receipt["job_inputs"]
                    or digest_file(job / "OUTCAR") != receipt["outcar_sha256"]
                    or digest_file(job / "vasprun.xml") != receipt["vasprun_sha256"]):
                raise ValueError(f"{job}: completed VASP job checksum mismatch")
            verified[key] = _read_static_labels(job, structure, order, **options)

    # Only the coordinator writes the ledger. One directory and one OMP
    # thread per static job. A failure never contributes placeholder labels.
    def solve(index):
        job = output / f"job_{index:04d}"
        structure = structures[index]
        seconds = timeout
        start = 0
        elapsed = 0.0
        if "retry_on" in cfg and (job / "failure.json").is_file():
            failed = read_json(job / "failure.json")
            start = failed["attempt"] + 1
            elapsed = failed.get("elapsed_seconds", 0.)
            if start > retries or failed["category"] not in cfg["retry_on"]:
                raise ValueError(f"{job}: review failure before starting a new batch")
            seconds = failed["next_timeout_seconds"]
        for attempt in range(start, retries + 1):
            _prepare_attempt(job)
            tick = monotonic()
            try:
                inputs_used = execute_static(job, structure, inputs, hashes, seconds, legacy=True)
                result = _read_static_labels(job, structure, atom_order(structure), **options)
                return result, dict(elapsed_seconds=elapsed+(monotonic()-tick),
                                     attempts=attempt+1, job_inputs=inputs_used, outcar_sha256=digest_file(job/"OUTCAR"),
                                     vasprun_sha256=digest_file(job/"vasprun.xml"))
            except (subprocess.SubprocessError, ValueError, OSError, RuntimeError) as err:
                elapsed += monotonic()-tick
                category = _category(err, job)
                next_timeout = (seconds * cfg.get("timeout_factor", 1)
                                if category == "timeout" else seconds)
                retry = attempt < retries and (
                    "retry_on" not in cfg or category in cfg["retry_on"]
                )
                atomic_dump_json(
                    dict(elapsed_seconds=elapsed, attempt=attempt, reason=str(err), category=category,
                         timeout_seconds=seconds, next_timeout_seconds=next_timeout,
                         retry=retry, input_sha256=hashes),
                    job / "failure.json",
                )
                if not retry:
                    raise
                seconds = next_timeout

    def record(index, result):
        key=ids[index]
        verified[key],completed[key]=result
        measured = [r["elapsed_seconds"] for r in completed.values()
                    if "elapsed_seconds" in r]
        # Sum of per-job wall seconds, including retries. Not parallel makespan.
        state["measured_cost"] = dict(job_seconds=sum(measured), jobs=len(measured))
        atomic_dump_json(state,state_path)

    pending=[i for i,key in enumerate(ids) if key not in verified]
    if workers==1:
        for index in pending:
            record(index,solve(index))
    elif pending:
        errors=[]
        with ThreadPoolExecutor(max_workers=min(workers,len(pending))) as pool:
            jobs={pool.submit(solve,i):i for i in pending}
            for future in as_completed(jobs):
                if future.exception() is not None:
                    errors.append(future.exception())
                else:
                    record(jobs[future],future.result())
        if errors:
            raise errors[0]

    references, receipts = [], {}
    for index, (key, structure) in enumerate(zip(ids, structures)):
        job = output / f"job_{index:04d}"
        reference = verified[key]
        reference.structure.info["candidate_id"] = key
        references.append(reference)
        receipts[key] = {"electronic_converged": True,
                         "calculation_record": reference.calculation_record,
                         "solver_to_candidate": atom_order(structure),
                         "electric_branch": None,
                         "available": reference.available,
                         "evidence": str(job / "OUTCAR"),
                         "outcar_sha256": completed[key]["outcar_sha256"],
                         "vasprun_sha256": completed[key]["vasprun_sha256"]}
    with TemporaryDirectory(dir=output) as staged:
        labels = Path(staged) / "labels.extxyz"
        _write_reference(labels, references)
        labels.replace(output / "labels.extxyz")
    provenance = {
        "reference_method": {"code": "VASP", "input_sha256": hashes,
                             "energy_field": "e_fr_energy"},
        "units": {"energy": "eV", "forces": "eV/Angstrom"},
        "calculations": receipts,
        "labels_sha256": digest_file(output / "labels.extxyz"),
    }
    if stress:
        provenance.update(require_stress=True,
                          stress_convention="tensile_positive_cauchy")
        provenance["units"]["stress"] = "eV/Angstrom^3"
    atomic_dump_json(provenance, output / "provenance.json")
    return output / "labels.extxyz"
