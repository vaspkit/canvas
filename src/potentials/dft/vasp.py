"""Static VASP backend with a run-local, content-addressed restart journal."""

from contextlib import contextmanager
import hashlib
import json
import os
import re
from pathlib import Path
import uuid

import numpy as np

from canvas.io.json_files import atomic_write, digest_file, read_json
from canvas.potentials.base import BasePotential
from canvas.potentials.dft.vasp_static import (
    _job_inputs,
    atom_order,
    execute_static,
    input_species,
    read_static,
    incar_settings,
    potcar_titles,
)

VASP_TASKS = {"single_point", "relax", "eos", "phonon", "soec", "toec", "tensile"}
FILES = dict(
    executable="vasp_binary",
    incar="incar_file",
    kpoints="kpoints_file",
    potcar="potcar_file",
    launcher="vasp_mpi_launcher",
)


def _digest(data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@contextmanager
def _exclusive(directory):
    """Serialize journal writers even when force workers share the run."""
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class VASPPotential(BasePotential):
    """Run one self-consistent electronic calculation per distinct geometry."""

    implemented_properties = ("energy", "forces", "stress")
    dtype = "float64"
    # These vary between processes. The journal checks replay history separately.
    _checkpoint_transient_fields = frozenset(
        {"run_id", "resume", "started", "relax_sequence", "replayed",
         "_legacy_frechet_origin"}
    )

    def __init__(self, **params):
        if str(params.get("phonon_method", "fd")).lower() != "fd":
            raise ValueError("VASP phonons support finite displacements only")
        self.paths = {}
        self.ranks = _positive(params.get("vasp_mpi_ranks", 1), "vasp_mpi_ranks")
        self.timeout = _positive(
            params.get("vasp_timeout_seconds", 1800), "vasp_timeout_seconds"
        )
        self.workers = _positive(params.get("num_workers", 1), "num_workers")
        if params.get("inference_batch", 1) != 1:
            raise ValueError("VASP requires inference_batch=1")
        if params.get("cpu_threads") not in (None, 1):
            raise ValueError("Use one CPU thread per VASP rank")
        cores = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        if self.workers * self.ranks > cores:
            raise ValueError("VASP workers times MPI ranks exceed available CPUs")
        if (
            params.get("compute_device", "cpu") != "cpu"
            or params.get("tensor_dtype") not in (None, "auto", "float64")
            or params.get("zbl_inner")
            or params.get("zbl_outer")
        ):
            raise ValueError("Use CPU VASP, float64 and no ZBL overlay")
        for role, field in FILES.items():
            if role == "launcher" and self.ranks == 1:
                if params.get(field):
                    raise ValueError("Set vasp_mpi_ranks > 1 with a launcher")
                continue
            if not params.get(field):
                raise ValueError(f"VASP requires {field}")
            path = Path(params[field]).expanduser().resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"{field} must be a regular file")
            if role in ("executable", "launcher"):
                # The read-only MCP sandbox denies X_OK even for the approved
                # binary. Inspect mode bits only in this non-launching pass.
                if os.environ.get("CANVAS_MCP_VASP_APPROVAL") == "validate":
                    executable = bool(path.stat().st_mode & 0o111)
                else:
                    executable = os.access(path, os.X_OK)
                if not executable:
                    raise ValueError(f"{field} is not executable")
            self.paths[role] = path
        self._authorize()
        self.elements = input_species(self.paths)
        if not self.elements:
            raise ValueError("POTCAR has no TITEL records")
        hashes = {key: digest_file(p) for key, p in self.paths.items()}
        super().__init__(
            input_sha256=hashes,
            energy_field="e_fr_energy",
            mpi_ranks=self.ranks,
            format_version=1,
        )
        self.checkpoint_fingerprint = _digest(self.config)
        self.root = Path(
            str(params.get("output_prefix") or "CANVAS") + ".vasp.d"
        ).absolute()
        self.resume = bool(params.get("resume_calc", False))
        self.run_id = uuid.uuid4().hex
        self.started = False
        self.relax_sequence = None
        self._legacy_frechet_origin = False
        self.replayed = 0

    def _authorize(self, *, launching=False):
        # MCP workers receive the approved identity from the server only.
        approved = os.environ.get("CANVAS_MCP_VASP_APPROVAL")
        if launching and approved == "validate":
            raise ValueError("An MCP validation worker cannot launch VASP")
        if approved is not None and approved != "validate":
            binary = self.paths["executable"]
            if self.ranks != 1 or json.loads(approved) != [
                str(binary),
                digest_file(binary),
            ]:
                raise ValueError("VASP execution requires matching MCP approval")

    def validate_structure(self, struct):
        """Reject unsupported inputs before any job directory is created."""
        if (
            not all(struct.pbc)
            or list(struct.species) != self.elements
            or not np.isfinite(struct.frac_coords).all()
            or not np.isfinite(struct.lattice).all()
            or np.linalg.det(struct.lattice) <= 0
        ):
            raise ValueError("VASP requires a right-handed 3D cell matching POTCAR")

    def start(self, struct=None, task=None, params=None):
        """Bind the journal to this run and verify all previously accepted jobs."""
        if task is not None and "CANVAS_MCP_VASP_TASKS" in os.environ:
            if task not in json.loads(os.environ["CANVAS_MCP_VASP_TASKS"]):
                raise ValueError(f"MCP must explicitly allow VASP task {task}")
        if self.started:
            return
        self._authorize(launching=True)
        identity = None
        if struct is not None:
            from canvas.io.json_config import task_specs

            values = params or {}
            settings = {
                s.name: values[s.name]
                for s in task_specs(task)
                if s.name in values
                and not s.is_path
                and s.name
                not in {
                    "resume_calc",
                    "resume",
                    "num_workers",
                    "cpu_threads",
                    "vasp_timeout_seconds",
                }
            }
            identity = dict(
                task=task,
                initial=self._request(struct),
                parameters=json.loads(json.dumps(settings, default=str)),
            )
        with _exclusive(self.root):
            state = self.root / "run.json"
            completed = {}
            if task == "relax":
                self.relax_sequence = []
            if state.exists():
                previous = read_json(state)
                same = previous["run_id"] == self.run_id
                if not same and not self.resume:
                    raise FileExistsError(f"Use --resume or a new prefix: {self.root}")
                if previous["settings"] != self.config:
                    raise ValueError("VASP resume settings or file contents changed")
                if previous.get("origin") != identity or "completed" not in previous:
                    raise ValueError(
                        "VASP initial structure or task parameters changed"
                    )
                completed = verify_journal(state)
                if task == "relax":
                    # Before exact zero strain, solving L0 F = L0 could
                    # introduce an extra trial. Its full hash must still match.
                    origin_mode = previous.get("frechet_origin", "solve")
                    if origin_mode not in ("solve", "zero"):
                        raise ValueError("Unknown VASP relaxation strain origin")
                    self._legacy_frechet_origin = origin_mode == "solve"
                    self.relax_sequence = previous.get("relax_sequence", [])
                    if not set(self.relax_sequence).issubset(completed):
                        raise ValueError("Missing VASP optimizer evaluation")
            elif any(p.name != ".lock" for p in self.root.iterdir()):
                raise ValueError("VASP journal has no run identity")
            tags = incar_settings(self.paths)
            record = {
                "run_id": self.run_id,
                "settings": self.config,
                "origin": identity,
                "completed": completed,
                "relax_sequence": self.relax_sequence,
                "datasets": potcar_titles(self.paths),
                "incar": {k: tags.get(k) for k in ("ISMEAR", "SIGMA", "ENCUT")},
            }
            if task == "relax":
                record["frechet_origin"] = (
                    "solve" if self._legacy_frechet_origin else "zero"
                )
            atomic_write(state, record)
            self.started = True

    def _request(self, struct):
        return dict(
            lattice=struct.lattice.tolist(),
            elements=list(struct.elements),
            positions=struct.frac_coords.tolist(),
            order=atom_order(struct),
            settings=self.checkpoint_fingerprint,
        )

    @staticmethod
    def _verify(directory, fingerprint):
        request = read_json(directory / "request.json")
        receipt = read_json(directory / "result.json")
        job = directory / receipt["attempt"]
        if (
            _digest(request) != directory.name
            or request["settings"] != fingerprint
            or job.parent != directory
            or job.is_symlink()
            or receipt["inputs"] != _job_inputs(job)
            or any(
                receipt[name] != digest_file(job / name)
                for name in ("OUTCAR", "vasprun.xml")
            )
        ):
            raise ValueError(f"VASP result checksum mismatch: {directory}")
        return job

    def volume_energies(self, structure, scales):
        """Bound concurrent external calls and return energies in volume order."""
        from concurrent.futures import ThreadPoolExecutor

        self.start()

        def energy(scale):
            cell = structure.copy()
            cell.lattice = structure.lattice * scale
            return self.get_energy(cell)

        if self.workers == 1:
            yield from map(energy, scales)
            return
        # The unstrained EOS point has already run. Use VASP's own rank-0
        # estimate as a lower-bound check before launching concurrent cells.
        memory = Path("/proc/meminfo")
        if memory.is_file():
            free = re.search(r"MemAvailable:\s+(\d+)", memory.read_text())
            reference = self.root / _digest(self._request(structure))
            if free and (reference / "result.json").exists():
                job = self._verify(reference, self.checkpoint_fingerprint)
                sizes = re.findall(
                    r"memory used by VASP MPI-rank0\s+([\d.]+)",
                    (job / "OUTCAR").read_text(),
                )
                if sizes and max(map(float, sizes)) * self.ranks * self.workers > int(
                    free[1]
                ):
                    raise MemoryError("Insufficient memory for concurrent VASP jobs")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for start in range(0, len(scales), self.workers):
                yield from pool.map(energy, scales[start : start + self.workers])

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return cell free energy, site forces and tensile stress in CANVAS units."""
        self.validate_structure(struct)
        self.start()
        request = self._request(struct)
        directory = self.root / _digest(request)
        replay = self.relax_sequence is not None and self.replayed < len(
            self.relax_sequence
        )
        if replay and directory.name != self.relax_sequence[self.replayed]:
            raise ValueError(
                "VASP relaxation replay diverged from the saved trajectory"
            )
        with _exclusive(directory):
            cached = (directory / "result.json").exists()
            if cached:
                job = self._verify(directory, self.checkpoint_fingerprint)
                result = read_static(job, struct, request["order"], stress=True)
            else:
                atomic_write(directory / "request.json", request)
                attempt = len(list(directory.glob("attempt-*"))) + 1
                job = directory / f"attempt-{attempt:04d}"
                job.mkdir()
                mpi = (
                    [str(self.paths["launcher"]), "-np", str(self.ranks)]
                    if self.ranks > 1
                    else []
                )
                self._authorize(launching=True)
                try:
                    inputs = execute_static(
                        job,
                        struct,
                        self.paths,
                        self.config["input_sha256"],
                        self.timeout,
                        mpi=mpi,
                    )
                    result = read_static(job, struct, request["order"], stress=True)
                except BaseException as exc:
                    atomic_write(
                        job / "failure.json",
                        {
                            "error": type(exc).__name__,
                            "reason": str(exc),
                            "timeout_seconds": self.timeout,
                            "mpi_ranks": self.ranks,
                        },
                    )
                    raise
                with (job / "OUTCAR").open() as stream:
                    version = stream.readline().strip()
                atomic_write(
                    directory / "result.json",
                    {
                        "version": version,
                        "calculation_record": result.calculation_record,
                        "exit_code": 0,
                        "attempt": job.name,
                        "inputs": inputs,
                        "OUTCAR": digest_file(job / "OUTCAR"),
                        "vasprun.xml": digest_file(job / "vasprun.xml"),
                        "energy_ev": result.energy,
                        "energy_field": "e_fr_energy",
                        "forces_ev_per_angstrom": result.forces.tolist(),
                        "stress_ev_per_angstrom3": result.stress.tolist(),
                    },
                )
            if self.relax_sequence is not None:
                if not replay:
                    self.relax_sequence.append(directory.name)
                self.replayed += 1
            if not cached or (self.relax_sequence is not None and not replay):
                with _exclusive(self.root):
                    state = read_json(self.root / "run.json")
                    state["relax_sequence"] = self.relax_sequence
                    if state["run_id"] != self.run_id:
                        raise RuntimeError("Another run took ownership of this journal")
                    state["completed"][directory.name] = digest_file(
                        directory / "result.json"
                    )
                    atomic_write(self.root / "run.json", state)
        return (
            result.energy,
            result.forces if compute_forces else None,
            result.stress if compute_stress else None,
        )


def verify_journal(state):
    """Check the receipt index and every committed raw calculation."""
    record = read_json(state)
    root = state.parent
    completed = record["completed"]
    for key, checksum in completed.items():
        if Path(key).name != key or digest_file(root / key / "result.json") != checksum:
            raise ValueError(f"Changed VASP receipt for {key}")
    for path in root.glob("*/result.json"):
        VASPPotential._verify(path.parent, _digest(record["settings"]))
        completed[path.parent.name] = digest_file(path)
    return completed
