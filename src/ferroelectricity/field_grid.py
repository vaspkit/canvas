"""Temperature and field ensembles for transition and caloric response."""

from pathlib import Path

import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.io.json_files import atomic_write, digest_file, read_json

from .sampling import directions, md_integrator, resolve_sampling

CONTROLS = (
    "fe_mode",
    "polar_temperatures",
    "polar_ensemble",
    "polar_supercell",
    "polar_pressure",
    "polar_cell_mode",
    "polar_timestep",
    "polar_steps",
    "polar_equil",
    "polar_interval",
    "polar_seeds",
    "field_values",
    "field_direction",
    "ec_ramp_steps",
    "ec_hold_steps",
    "ec_start_k",
)


def resolve_grid(params, specs):
    """Reuse thermal validation while allowing explicit multi-field protocols."""
    p = dict(params)
    fields = p.pop("field_values", None)
    born = p.pop("born_file", None)
    reference = p.get("polar_reference", "reference.vasp")
    if p.get("polar_trajectory") or p.get("polar_reinfer"):
        raise ValueError("Use polar_grid_file for branch-resolved equilibrium data")
    resolve_sampling(p, specs)
    phase = p["fe_mode"] == "phase_transition"
    if born:
        if not phase or not reference:
            raise ValueError("Use born_file with phase_transition and polar_reference")
        p.update(born_file=born, polar_reference=reference)
    axis = directions(p.get("field_direction", [0, 0, 1]))
    if len(axis) != 1:
        raise ValueError("Provide one Cartesian field_direction")
    p["field_direction"] = axis[0].tolist()
    if fields is None:
        if not phase:
            raise ValueError("Specify ordered field_values in V/angstrom")
        fields = [0.0]
    if not isinstance(fields, (list, tuple)) or any(
        type(e) not in (int, float) for e in fields
    ):
        raise ValueError("Use a list of signed numerical fields")
    f = np.asarray(fields, float)
    if f.ndim != 1 or not f.size or not np.isfinite(f).all():
        raise ValueError("Require finite field_values")
    if phase and len(set(f)) != len(f):
        raise ValueError("Use unique phase fields")
    temps = p["polar_temperatures"]
    if len(temps) < 3 or not np.all(np.diff(temps) > 0):
        raise ValueError("Specify at least three increasing polar_temperatures")
    if not phase and len(f) == 2 and f[0] == f[1]:
        f = f[:1]
    p["field_values"] = f.tolist()
    ramps = p["ec_ramp_steps"] or []
    if phase:
        if ramps or p["ec_start_k"] is not None:
            raise ValueError("Caloric ramp settings require electrocaloric")
        if not np.isfinite(p["phase_threshold"]) or p["phase_threshold"] <= 0:
            raise ValueError("phase_threshold must be positive in C/m2")
        if (
            p["wall_axis"] not in (0, 1, 2)
            or not 0 < p["domain_angle"] < 90
            or not p["domain_threshold"] > 0
        ):
            raise ValueError("Invalid domain angle or threshold")
    else:
        if not p["reversible_branch"]:
            raise ValueError(
                "Confirm a single reversible branch for Maxwell integration"
            )
        if not (len(f) == 1 or np.all(np.diff(f) > 0) or np.all(np.diff(f) < 0)):
            raise ValueError("Use a monotone field path, never an irreversible loop")
        if p["ec_start_k"] is None:
            p["ec_start_k"] = temps[len(temps) // 2]
        if p["ec_start_k"] not in temps:
            raise ValueError("ec_start_k must be a sampled temperature")
        if ramps and (p["polar_ensemble"] != "nvt_bussi" or len(f) < 2):
            raise ValueError(
                "Direct ramps require fixed-cell NVT starts and two fields"
            )
        if (
            any(type(x) is not int or x < 1 for x in ramps)
            or len(set(ramps)) != len(ramps)
            or p["ec_hold_steps"] < 4
        ):
            raise ValueError("Use distinct positive ramp lengths and >=4 hold steps")
        if p["ec_bootstrap"] < 0:
            raise ValueError("Use a nonnegative ec_bootstrap count")
    p["ec_ramp_steps"] = ramps
    return p


def _ramp(start, model, axis, e0, e1, steps, hold, dt):
    """Isolated fixed-cell switching with exact fixed-position work increments."""
    from canvas.md.nve import VelocityVerlet

    md = VelocityVerlet(start.copy(), model.with_field(axis * e0), dt)
    md.run(0)
    work = 0.0
    initial = md.get_conserved_quantity()
    records = []
    for i in range(2 * hold + steps + 1):
        fraction = np.clip((i - hold) / steps, 0.0, 1.0)
        field = e0 + (e1 - e0) * fraction
        if hold < i <= hold + steps:
            before = md.potential_energy
            md.potential = model.with_field(axis * field)
            md.compute_forces()
            work += md.potential_energy - before
        if i:
            md.run(1)
        total = md.get_conserved_quantity()
        records.append(
            dict(
                time_fs=md.time_fs,
                field_v_a=float(field),
                temperature_k=md.get_temperature(),
                energy_ev=total,
                work_ev=work,
                drift_ev=total - initial - work,
            )
        )
    return records


def _segment(start, model, p, target, seed, phase):
    """Keep the atomic state across adjacent temperatures on a single branch."""
    md = md_integrator(start, model, p, target, seed)
    frames = []

    def observe(md):
        state = md.get_state()
        snap = md.structure.copy()
        snap.lattice = state.cell
        snap.cartesian_coords = state.positions
        response = model.electric_response(snap, tensors=phase)
        row = dict(
            step=state.step,
            time_fs=state.time_fs,
            actual_k=state.temperature_k,
            cell_a=state.cell.tolist(),
            positions_a=state.positions.tolist(),
            dipole_e_a=(
                snap.volume * np.asarray(response["polarization_e_a2"])
            ).tolist(),
            kinetic_ev=state.kinetic_energy,
            electric_ev=state.potential_energy,
        )
        if phase:
            row["epsilon_infinity"] = response["dielectric"].tolist()
        frames.append(row)

    md.attach(observe, interval=p["polar_interval"])
    md.run(p["polar_steps"])
    end = md.structure.copy()
    end.lattice = md.cell.copy()
    end.cartesian_coords = md.positions.copy()
    end.velocities = md.velocities.copy()
    return frames, end


def initial_cell(cell, p):
    if cell is None or not all(cell.pbc) or not np.all(cell.selective_mask):
        raise ValueError("Provide a fully mobile, three-dimensional periodic cell")
    if p["polar_supercell"] != [1, 1, 1]:
        cell = StructureBuilder.make_supercell(cell, p["polar_supercell"])[0]
    cell = cell.copy()
    cell.velocities = None
    return cell


def collect(cell, model, p):
    """Acquire a grid. Paired fields use common random numbers within a replica."""
    if not hasattr(model, "with_field") or any(model.electric_field):
        raise ValueError("Start with zero-field MACE-Field and use field_values")
    axis = np.asarray(p["field_direction"])
    phase = p["fe_mode"] == "phase_transition"
    temps = p["polar_temperatures"]
    fields = p["field_values"]
    branches = ("heating", "cooling") if phase else ("independent",)
    runs = []
    direct = []
    for seed in p["polar_seeds"]:
        for j, branch in enumerate(branches):
            for field in fields:
                view = model.with_field(axis * field)
                start = cell.copy()
                for i, t in enumerate(temps[::-1] if j else temps):
                    stream = int(
                        np.random.SeedSequence([seed, j, i]).generate_state(1)[0]
                    )
                    frames, end = _segment(start, view, p, t, stream, phase)
                    runs.append(
                        dict(
                            replica=seed,
                            seed=stream,
                            branch=branch,
                            target_k=t,
                            field_v_a=field,
                            frames=frames,
                        )
                    )
                    if phase:
                        start = end
                    elif t == p["ec_start_k"] and field in (fields[0], fields[-1]):
                        stop = fields[-1] if field == fields[0] else fields[0]
                        for steps in p["ec_ramp_steps"]:
                            for finish in (stop, field):
                                trace = _ramp(
                                    end,
                                    model,
                                    axis,
                                    field,
                                    finish,
                                    steps,
                                    p["ec_hold_steps"],
                                    p["polar_timestep"],
                                )
                                direct.append(
                                    dict(
                                        replica=seed,
                                        start=field,
                                        end=finish,
                                        target_k=t,
                                        steps=steps,
                                        trace=trace,
                                    )
                                )
    return dict(
        format="canvas.polar_grid.v1",
        protocol={k: p[k] for k in CONTROLS},
        model_sha256=digest_file(model.model_path),
        head=model.dataset_type,
        dtype=model.dtype,
        elements=list(cell.elements),
        masses_amu=np.asarray(cell.masses).tolist(),
        cell_a=cell.lattice.tolist(),
        positions_a=cell.cartesian_coords.tolist(),
        runs=runs,
        direct=direct,
    )


def production(run, p):
    """Trim equilibration independently for every state point."""
    return [r for r in run["frames"] if r["step"] >= p["polar_equil"]]


def validate(grid, cell, p):
    """Reject incompatible trajectories, protocols or mismatched state labels."""
    if grid.get("format") != "canvas.polar_grid.v1" or not grid.get("model_sha256"):
        raise ValueError("Use a CANVAS thermal field grid, never a hysteresis trace")
    if grid["protocol"] != {k: p[k] for k in CONTROLS}:
        raise ValueError("Temperature, field, ensemble or sampling protocol mismatch")
    if list(cell.elements) != grid["elements"]:
        raise ValueError("Grid species differ from input")
    for key, values in (
        ("cell_a", cell.lattice),
        ("positions_a", cell.cartesian_coords),
        ("masses_amu", cell.masses),
    ):
        if np.shape(values) != np.shape(grid[key]) or not np.allclose(
            values, grid[key], atol=1e-10, rtol=0
        ):
            raise ValueError(f"Grid mismatch in {key}")
    phase = p["fe_mode"] == "phase_transition"
    branches = ("heating", "cooling") if phase else ("independent",)
    expected = {
        (s, b, e, t)
        for s in p["polar_seeds"]
        for b in branches
        for e in p["field_values"]
        for t in p["polar_temperatures"]
    }
    steps = list(range(0, p["polar_steps"] + 1, p["polar_interval"]))
    for run in grid["runs"]:
        key = tuple(run[k] for k in ("replica", "branch", "field_v_a", "target_k"))
        if key not in expected:
            raise ValueError("Duplicate or unrequested state on field grid")
        expected.remove(key)
        if [r["step"] for r in run["frames"]] != steps:
            raise ValueError("Missing or duplicate field grid sample")
        for r in run["frames"]:
            lattice = np.asarray(r["cell_a"], float)
            if (
                lattice.shape != (3, 3)
                or np.linalg.det(lattice) <= 0
                or np.shape(r["positions_a"]) != (cell.num_atoms, 3)
                or np.shape(r["dipole_e_a"]) != (3,)
                or not np.isclose(
                    r["time_fs"], r["step"] * p["polar_timestep"], rtol=0, atol=1e-9
                )
                or r["actual_k"] < 0
                or (r.get("kinetic_ev") is not None and r["kinetic_ev"] < 0)
                or (phase and r.get("electric_ev") is None)
                or phase
                and np.shape(r.get("epsilon_infinity")) != (3, 3)
            ):
                raise ValueError("Invalid polar grid frame")
            if p["polar_ensemble"] == "nvt_bussi" and not np.allclose(
                lattice, cell.lattice, rtol=0, atol=1e-10
            ):
                raise ValueError("Cell changed during fixed-strain sampling")
    if expected and phase:
        raise ValueError("Incomplete field grid. Supply every requested state point")


def run_grid(struct, potential, p, prefix):
    """Replay the raw ensemble or acquire it once through the MD backend."""
    cell = initial_cell(struct, p)
    path = p["polar_grid_file"]
    if path:
        if potential is not None:
            raise ValueError("For replay omit the potential and use polar_grid_file")
        grid = read_json(path)
    else:
        grid = collect(cell, potential, p)
        path = Path(f"{prefix}_polar_grid.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, grid)
    validate(grid, cell, p)
    if p["fe_mode"] == "phase_transition":
        from .transition import transition

        data = transition(grid, p)
    else:
        from .caloric import electrocaloric

        data = electrocaloric(grid, p)
    data.update(
        fe_mode=p["fe_mode"],
        schema_version=1,
        status="analyzed" if p["equilibrium_confirmed"] else "diagnostic",
        protocol=grid["protocol"],
        equilibrium_confirmed=p["equilibrium_confirmed"],
        provenance=dict(
            grid_sha256=digest_file(path),
            model_sha256=grid["model_sha256"],
            head=grid["head"],
            dtype=grid["dtype"],
        ),
    )
    if p.get("born_file"):
        data["provenance"].update(
            born_sha256=digest_file(p["born_file"]),
            reference_sha256=digest_file(p["polar_reference"]),
        )
    return data
