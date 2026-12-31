"""One VASP electronic calculation, shared by labeling and force evaluation."""

from dataclasses import dataclass
import json
import os
import re
import signal
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import write_poscar
from canvas.io.json_files import digest_file


@dataclass(frozen=True)
class VaspStaticResult:
    """Cell free energy, ordered forces and optional tensile Cauchy stress."""

    energy: float
    forces: np.ndarray
    stress: np.ndarray | None
    calculation_record: dict | None = None


def atom_order(structure):
    """Map grouped POSCAR rows to the original site indices."""
    return [
        i
        for element in structure.species
        for i, symbol in enumerate(structure.elements)
        if symbol == element
    ]


def incar_settings(inputs):
    """Read case-insensitive assignments and reject ambiguous overrides."""
    settings = {}
    for line in inputs["incar"].read_text().splitlines():
        clean = line.split("!", 1)[0].split("#", 1)[0]
        for token in clean.split(";"):
            if "=" in token:
                key, value = (v.strip().upper() for v in token.split("=", 1))
                if key in settings and settings[key] != value:
                    raise ValueError(f"Conflicting INCAR values for {key}")
                settings[key] = value
    return settings


def input_species(inputs, *, strict=True):
    """Check static settings without launching a process or changing inputs."""
    settings = incar_settings(inputs)
    if settings.get("NSW") != "0" or settings.get("IBRION") != "-1":
        raise ValueError("Static labeling requires explicit NSW = 0 and IBRION = -1")
    if strict:
        if settings.get("ISIF") != "2":
            raise ValueError("Set ISIF = 2 for the full VASP stress tensor")
        for key, allowed in {
            "ISPIN": {"1"},
            "ISTART": {"0"},
            "ICHARG": {"2"},
            "LSORBIT": {"F", ".FALSE.", "FALSE"},
            "LNONCOLLINEAR": {"F", ".FALSE.", "FALSE"},
        }.items():
            if key in settings and settings[key] not in allowed:
                raise ValueError(f"Unsupported static INCAR setting {key}")
        if any(
            key in settings
            for key in (
                "MAGMOM",
                "M_CONSTR",
                "SAXIS",
                "FERWE",
                "FERDO",
                "LANGEVIN_GAMMA",
            )
        ):
            raise ValueError("Unsupported magnetic, site or orbital arrays in INCAR")
        if float(settings.get("PSTRESS", 0)):
            raise ValueError("Use nonmagnetic inputs and zero PSTRESS")
        lines = inputs["kpoints"].read_text().splitlines()
        if (
            len(lines) < 4
            or lines[1].strip() != "0"
            or not lines[2].lower().strip().startswith(("g", "m"))
            or len(lines[3].split()) != 3
            or min(map(int, lines[3].split())) < 1
        ):
            raise ValueError("Expected a positive Gamma or Monkhorst-Pack grid")
    return [title.split()[1].split("_")[0] for title in potcar_titles(inputs)]


def potcar_titles(inputs):
    """Record only dataset identifiers, never the potential contents."""
    titles = re.findall(
        rb"(?m)^[ \t]*TITEL\s*=\s*([^\r\n]+)", inputs["potcar"].read_bytes()
    )
    if any(len(title.split()) < 2 for title in titles):
        raise ValueError("Invalid POTCAR TITEL record")
    return [title.decode().strip() for title in titles]


def execute_static(job, structure, inputs, hashes, timeout, *, mpi=(), legacy=False):
    """Stage one immutable input set and leave diagnostics on failure."""
    approval = os.environ.get("CANVAS_MCP_VASP_APPROVAL")
    if approval is not None and (
        approval == "validate"
        or mpi
        or json.loads(approval) != [str(inputs["executable"]), hashes["executable"]]
    ):
        raise ValueError("MCP did not authorize this VASP execution")
    write_poscar(structure, job / "POSCAR")
    for role in ("incar", "kpoints"):
        (job / role.upper()).write_bytes(inputs[role].read_bytes())
    (job / "POTCAR").symlink_to(inputs["potcar"])
    staged = _job_inputs(job)
    for role in ("incar", "kpoints", "potcar"):
        if staged[role.upper()] != hashes[role]:
            raise ValueError(f"VASP {role} changed while staging")
    if any(digest_file(path) != hashes[k] for k, path in inputs.items()):
        raise ValueError("VASP inputs changed before execution")
    argv = [*mpi, str(inputs["executable"])]
    with (job / "vasp.log").open("wb") as stream:
        options = dict(
            cwd=job,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        )
        if legacy:
            subprocess.run(argv, check=True, timeout=timeout, **options)
        else:
            with subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, start_new_session=True, **options
            ) as child:
                try:
                    code = child.wait(timeout=timeout)
                except BaseException as exc:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if isinstance(exc, subprocess.TimeoutExpired):
                        raise RuntimeError(
                            f"{job}: VASP timed out after {timeout}s"
                        ) from exc
                    raise
                if code:
                    raise RuntimeError(f"{job}: VASP exit code {code}, see vasp.log")
    if _job_inputs(job) != staged or any(
        digest_file(path) != hashes[k] for k, path in inputs.items()
    ):
        raise ValueError(f"{job}: VASP inputs changed during execution")
    return staged


def read_static(job, structure, order, *, stress=False):
    """Read one converged static result and restore candidate atom order."""
    outcar = (job / "OUTCAR").read_text(encoding="utf-8")
    if (
        "EDIFF is reached" not in outcar
        or "General timing and accounting" not in outcar
    ):
        raise ValueError(f"{job}: VASP did not report SCF convergence and completion")
    try:
        root = ET.parse(job / "vasprun.xml").getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{job}: invalid or truncated vasprun.xml") from exc
    calculations = root.findall("calculation")
    if len(calculations) != 1:
        raise ValueError(f"{job}: expected exactly one static VASP calculation")
    calc = calculations[0]

    def rows(path):
        return np.array(
            [list(map(float, (node.text or "").split())) for node in calc.findall(path)]
        )

    cell = rows('structure/crystal/varray[@name="basis"]/v')
    positions = rows('structure/varray[@name="positions"]/v')
    forces = rows('varray[@name="forces"]/v')
    energy = float(calc.findtext('energy/i[@name="e_fr_energy"]') or "nan")
    elements = [
        node.findtext("c", default="").strip()
        for node in root.findall('atominfo/array[@name="atoms"]/set/rc')
    ]
    shape = (structure.num_atoms, 3)
    if (
        elements != [structure.elements[i] for i in order]
        or cell.shape != (3, 3)
        or positions.shape != shape
        or forces.shape != shape
        or not np.isfinite(positions).all()
        or not np.isfinite(forces).all()
        or not np.isfinite(energy)
        or not np.allclose(cell, structure.lattice, rtol=0, atol=1e-7)
    ):
        raise ValueError(f"{job}: invalid labels or mismatched VASP geometry")
    delta = positions - structure.frac_coords[order]
    if not np.allclose(delta - np.rint(delta), 0, rtol=0, atol=1e-7):
        raise ValueError(
            f"{job}: VASP positions differ from the requested configuration"
        )
    restored = np.empty_like(forces)
    restored[order] = forces
    tensor = None
    if stress:
        raw = rows('varray[@name="stress"]/v')
        if (
            raw.shape != (3, 3)
            or not np.isfinite(raw).all()
            or not np.allclose(raw, raw.T, atol=1e-5, rtol=1e-7)
        ):
            raise ValueError(f"{job}: missing or asymmetric VASP stress (kbar)")
        # Compression-positive kbar to tensile-positive eV/Angstrom cubed.
        tensor = -0.1 * (raw + raw.T) / (2 * EV_PER_ANGSTROM_CUBED_TO_GPA)
    from .provenance import vasp_record

    return VaspStaticResult(
        energy, restored, tensor,
        vasp_record(job, root, order, tensor, raw if stress else None),
    )


def _job_inputs(job):
    return {
        name: digest_file(job / name)
        for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
    }
