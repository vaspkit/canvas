"""Validated polar MD runs and a shared time-indexed ExtXYZ reader."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.json_files import atomic_write, digest_file, read_json
from canvas.md.trajectory import _iter_extxyz_frames
from canvas.polarization.schema import positive


def directions(values):
    """Normalize one or more Cartesian triples without losing their signs."""
    vec = np.asarray(values, float).reshape(-1, 3)
    norms = np.linalg.norm(vec, axis=1)
    if not len(vec) or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Supply nonzero finite Cartesian direction triples")
    return vec / norms[:, None]


def resolve_sampling(p, specs):
    """Reject incompatible ensembles, ambiguous sources and unsafe windows."""
    for spec in specs:
        p.setdefault(spec.name, spec.default)
    if (
        p.get("field_max") is not None
        or p.get("field_values")
        or p.get("slide_surface")
        or p.get("switch_start")
    ):
        raise ValueError("Use a single electric_field for polar sampling")
    if len(directions(p["polar_axis"])) != 1:
        raise ValueError("polar_axis needs one Cartesian triple")
    shape = p["polar_supercell"]
    if len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("polar_supercell requires three positive integers")
    if p["fe_mode"] == "local_polarization":
        if not p.setdefault("polar_reference", "reference.vasp"):
            raise ValueError("Provide a five-site nonpolar polar_reference")
        if p["local_model_born"] and p.get("born_file"):
            raise ValueError("Select local_model_born or born_file")
        if p["polar_reinfer"] or p["reversible_branch"]:
            raise ValueError("Temperature controls require temperature_scan")
        if p["wall_axis"] not in (0, 1, 2) or not 0 < p["domain_angle"] < 90:
            raise ValueError("Use wall_axis 0..2 and domain_angle between 0 and 90")
        positive(p["domain_threshold"], "domain_threshold")
        if p["domain_axes"] is not None:
            axes = directions(p["domain_axes"])
            if np.any(np.triu(axes @ axes.T, 1) > 1 - 1e-12):
                raise ValueError("Duplicate domain direction")
        return p
    p.pop("polar_reference", None)
    if p.get("born_file") or p["local_model_born"]:
        raise ValueError("temperature_scan uses dipoles, not local Born charges")
    if p["polar_ensemble"] not in ("nvt_bussi", "npt_mtk") or p[
        "polar_cell_mode"
    ] not in ("isotropic", "anisotropic", "flexible"):
        raise ValueError("Invalid polar ensemble or cell mode")
    if not np.isfinite(p["polar_pressure"]) or (
        p["polar_ensemble"] == "nvt_bussi"
        and (p["polar_pressure"] or p["polar_cell_mode"] != "isotropic")
    ):
        raise ValueError("A finite target pressure and variable cell require npt_mtk")
    for key in ("polar_steps", "polar_interval", "polar_equil", "polar_block"):
        if type(p[key]) is not int or p[key] < int(key != "polar_equil"):
            raise ValueError(f"Invalid {key}")
    positive(p["polar_timestep"], "polar_timestep")
    temps = p["polar_temperatures"]
    if temps is not None:
        if not temps or len(set(temps)) != len(temps):
            raise ValueError("Use distinct polar_temperatures")
        for t in temps:
            positive(t, "polar_temperatures")
    if p["polar_trajectory"]:
        if temps and len(temps) != 1:
            raise ValueError("For multiple offline temperatures use per-frame target_k")
    else:
        if p["polar_reinfer"] or not temps:
            raise ValueError("Supply polar_temperatures or an offline polar_trajectory")
        seeds = p["polar_seeds"]
        if (
            not seeds
            or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("polar_seeds needs distinct nonnegative integers")
        if (
            p["polar_steps"] // p["polar_interval"]
            <= (p["polar_equil"] + p["polar_interval"] - 1) // p["polar_interval"]
        ):
            raise ValueError("Retain at least two production frames per replica")
    return p


def rotation(reference, cell):
    """Return the proper polar factor R for row lattices A = A0 F.T."""
    f = np.linalg.solve(reference, cell).T
    if np.linalg.det(f) <= 0:
        raise ValueError("A lattice changed handedness")
    u, _, vt = np.linalg.svd(f)
    return u @ vt


def frames(path):
    """Validate times within each run and align positions by stable integer IDs."""
    last = {}
    groups = set()
    previous = None
    for xyz, cell, symbols, flags, _, _, time, _, _, meta in _iter_extxyz_frames(
        path, atom_ids=True
    ):
        if (
            not all(flags)
            or "Lattice" not in meta
            or meta.get("time_unit", "fs") != "fs"
            or time is None
            or not np.isfinite(time)
        ):
            raise ValueError(
                "Polar frames require 3D periodicity, Lattice and Time in fs"
            )
        run = int(meta.get("polar_run", 0))
        next_step = last[run][1] + 1 if run in last else 0
        step = int(meta.get("step", meta.get("Frame", next_step)))
        if run != previous:
            if run in groups:
                raise ValueError("Each polar_run must occupy a contiguous segment")
            groups.add(run)
            previous = run
        if step < 0 or (run in last and (time <= last[run][0] or step <= last[run][1])):
            raise ValueError("Duplicate or decreasing step/time in polar trajectory")
        last[run] = (time, step)
        structure = Structure._from_native(
            lattice=cell, frac_coords=xyz @ np.linalg.inv(cell), elements=symbols
        )
        yield run, step, time, structure, meta
    if not groups:
        raise ValueError("Empty polar trajectory")


def _numbers(arr):
    return " ".join(format(float(value), ".17g") for value in np.asarray(arr).flat)


def md_integrator(initial, potential, p, temp, seed):
    """Build the same validated MD propagator for every polar ensemble."""
    from canvas.md.engine import MDEngine

    return MDEngine(
        initial,
        potential,
        dict(
            ensemble_type=p["polar_ensemble"],
            total_steps=p["polar_steps"],
            temperature_k=temp,
            random_seed=seed,
            timestep_fs=p["polar_timestep"],
            target_pressure=p["polar_pressure"],
            cell_mode=p["polar_cell_mode"],
            traj_interval=p["polar_interval"],
            auto_plot=False,
        ),
    ).integrator


def _replica(stream, cell, potential, p, run, temp, seed, model_hash):
    """Observe accepted states, including the initial and thermalization frames."""
    initial = cell.copy()
    initial.velocities = None
    integrator = md_integrator(initial, potential, p, temp, seed)

    def observe(md):
        state = md.get_state()
        snapshot = cell.copy()
        snapshot.lattice = state.cell
        snapshot.cartesian_coords = state.positions
        response = potential.electric_response(snapshot, tensors=False)
        dipole = snapshot.volume * np.asarray(response["polarization_e_a2"])
        header = (
            f'Lattice="{_numbers(state.cell)}" Properties=species:S:1:pos:R:3:id:I:1 '
            f'pbc="T T T" Time={state.time_fs:.17g} step={state.step} '
            f"polar_run={run} target_k={temp} seed={seed} actual_k={state.temperature_k:.17g} "
            f'ensemble={p["polar_ensemble"]} cell_mode={p["polar_cell_mode"]} '
            f'pressure_gpa={p["polar_pressure"]} equil={p["polar_equil"]} '
            f'field_v_a="{_numbers(potential.electric_field)}" '
            f'dipole_e_a="{_numbers(dipole)}" dipole_source={model_hash} '
            f"head={potential.dataset_type} dtype={potential.dtype}"
        )
        stream.write(f"{snapshot.num_atoms}\n{header}\n")
        for i, (symbol, pos) in enumerate(zip(snapshot.elements, state.positions), 1):
            stream.write(f"{symbol} {_numbers(pos)} {i}\n")

    integrator.attach(observe, interval=p["polar_interval"])
    integrator.run(p["polar_steps"])


def sample(cell, potential, p, prefix):
    """Commit complete replicas. Restart a partial replica from its original seed."""
    from .schema import POLAR_SPECS

    if not all(cell.pbc) or not hasattr(potential, "electric_response"):
        raise ValueError("Online temperature_scan requires 3D MACE-Field")
    if p["polar_supercell"] != [1, 1, 1]:
        cell = StructureBuilder.make_supercell(cell, p["polar_supercell"])[0]
    controls = {s.name: p[s.name] for s in POLAR_SPECS}
    identity = calculation_identity(cell, potential, controls, "ferroelectricity")
    checkpoint = Path(f"{prefix}_polar_checkpoint.json")
    path = Path(f"{prefix}_polar.extxyz")
    path.parent.mkdir(exist_ok=True, parents=True)
    model_hash = digest_file(potential.model_path)
    jobs = [(t, s) for t in p["polar_temperatures"] for s in p["polar_seeds"]]
    digest = sha256()
    done = 0
    size = 0
    if p.get("resume") or p.get("resume_calc"):
        saved = read_json(checkpoint)
        validate_checkpoint_identity(saved, identity)
        done, size = saved["completed"], saved["bytes"]
        if not 0 <= done <= len(jobs) or not 0 <= size <= path.stat().st_size:
            raise ValueError("Invalid replica checkpoint or truncated trajectory")
        with path.open("rb") as stream:
            digest.update(stream.read(size))
        if digest.hexdigest() != saved["sha256"]:
            raise ValueError("Polar trajectory checksum mismatch")
        with path.open("r+b") as stream:
            stream.truncate(size)
    else:
        path.write_bytes(b"")
        atomic_write(
            checkpoint,
            dict(
                calculation_identity=identity,
                completed=0,
                bytes=0,
                sha256=digest.hexdigest(),
            ),
        )
    for run, (temp, base) in enumerate(jobs[done:], done):
        seed = int(
            np.random.SeedSequence([base, run // len(p["polar_seeds"])]).generate_state(
                1
            )[0]
        )
        with path.open("a", encoding="utf8") as stream:
            _replica(stream, cell, potential, p, run, temp, seed, model_hash)
        with path.open("rb") as stream:
            stream.seek(size)
            digest.update(stream.read())
            size = stream.tell()
        atomic_write(
            checkpoint,
            dict(
                calculation_identity=identity,
                completed=run + 1,
                bytes=size,
                sha256=digest.hexdigest(),
            ),
        )
    return path
