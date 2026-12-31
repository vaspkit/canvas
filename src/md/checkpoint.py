"""Persist complete MD steps and append-only observations for exact restart."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
    sanitize_for_json,
    validate_checkpoint_identity,
)

THERMO_FIELDS = (
    "time_history", "epot_history", "ekin_history", "temp_history",
    "press_history", "pressure_tensor_history", "vol_history", "conserved_history",
)
TRAJECTORY_FIELDS = (
    "traj_coords", "traj_cells", "traj_forces", "traj_velocities", "traj_times",
)
_STATE_FIELDS = (
    "positions", "velocities", "cell", "forces", "potential_energy",
    "stress_tensor_ev_per_ang3", "step_count", "time_fs",
    "cum_work_thermostat", "eta", "p_eta", "p_eps", "eps", "xi", "p_xi",
    "cell_momenta",
)
_IDENTITY_PARAMS = (
    "ensemble_type", "cell_mode", "timestep_fs", "equil_steps", "temperature_k",
    "target_pressure", "taut_fs", "taup_fs", "chain_length", "num_subcycles",
    "fix_com", "zero_angular_momentum", "exact_initial_temperature",
    "random_seed", "friction_per_fs", "collision_prob", "trajectory_interval",
)
_VERSION = 1


def _integrator_state(integrator):
    state = {
        name: getattr(integrator, name)
        for name in _STATE_FIELDS if hasattr(integrator, name)
    }
    if hasattr(integrator, "thermostat"):
        state["particle_thermostat"] = {
            name: getattr(integrator.thermostat, name) for name in ("eta", "p_eta")
        }
    if hasattr(integrator, "rng"):
        state["rng"] = integrator.rng.bit_generator.state
    return state


def _restore_fields(owner, expected, saved):
    if set(expected) != set(saved):
        raise ValueError("MD checkpoint integrator fields do not match.")
    for name, current in expected.items():
        value = saved[name]
        if isinstance(current, np.ndarray):
            value = np.asarray(value, dtype=current.dtype)
            missing_stress = (
                name == "stress_tensor_ev_per_ang3"
                and not owner._requires_stress and np.isnan(value).all()
            )
            if value.shape != current.shape or (
                not missing_stress and not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid MD checkpoint array: {name}")
        elif type(value) not in (float, int) or not np.isfinite(value):
            raise ValueError(f"Invalid MD checkpoint scalar: {name}")
        if name == "step_count" and (type(value) is not int or value < 0):
            raise ValueError("Invalid MD checkpoint step count.")
        setattr(owner, name, value)


def _restore_integrator(integrator, saved):
    expected = _integrator_state(integrator)
    saved = dict(saved)
    if "particle_thermostat" in expected:
        _restore_fields(
            integrator.thermostat, expected.pop("particle_thermostat"),
            saved.pop("particle_thermostat", {}),
        )
    if "rng" in expected:
        expected.pop("rng")
        integrator.rng.bit_generator.state = saved.pop("rng")
    _restore_fields(integrator, expected, saved)
    integrator._validate_geometry()
    integrator._initialized = True
    if hasattr(integrator, "thermostat"):
        integrator.thermostat.velocities = integrator.velocities


class MDCheckpoint:
    """Commit observations first and atomically publish their committed byte count."""

    def __init__(self, engine, initial_structure):
        self.engine = engine
        self.path = Path(engine.params["checkpoint_file"]).expanduser().resolve()
        self.journal = self.path.with_name(self.path.name + ".md-history")
        inputs = [
            initial_structure, getattr(initial_structure, "velocities", None),
            initial_structure.masses, initial_structure.site_properties,
            initial_structure.info,
        ]
        params = {name: engine.params[name] for name in _IDENTITY_PARAMS}
        if params["cell_mode"] in ("in_plane", "axial"):
            # Bind physical, vacuum-independent loads as well as the cell/PBC.
            for key in ("target_pressure_2d", "target_force_1d"):
                params[key] = engine.params[key]
        # Protocol changes can alter which runtime controls are authenticated.
        # Bind the reader/writer too; old states lacking those controls cannot
        # be distinguished from unsafe ones and must not resume silently.
        implementation = (
            "base.py", "nve.py", "nvt.py", "npt.py", "nph.py", "barostat.py",
            "checkpoint.py",
        )
        if not np.all(initial_structure.selective_mask):
            implementation += ("constraints.py", "initialization.py")
        params["integrator_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in implementation
        }
        active_dt = float(engine.integrator.dt)
        if not np.isfinite(active_dt) or active_dt <= 0:
            raise ValueError("MD timestep must be finite and positive.")
        if active_dt != engine.params["timestep_fs"]:
            # Preserve ordinary identities while binding a public runtime edit.
            params["active_timestep_fs"] = active_dt
        if engine.params["ensemble_type"] in ("nvt_nhc", "npt_mtk"):
            # Runtime stage tables are mutable controls. NPT retains its own
            # imported alias. Other ensembles do not use these coefficients;
            # keep their existing checkpoint identities unchanged.
            from canvas.md import npt, nvt
            params["yoshida_weights"] = {"nvt": list(nvt.YOSHIDA_WEIGHTS)}
            if engine.params["ensemble_type"] == "npt_mtk":
                params["yoshida_weights"]["npt"] = list(npt.YOSHIDA_WEIGHTS)
        self.identity = calculation_identity(inputs, engine.potential, params, "md")
        self.offset = 0
        self.digest = hashlib.sha256()
        self.counts = [0, 0]
        self.last_step = None

    def restore(self):
        saved = load_checkpoint(self.path)
        if saved is None:
            raise FileNotFoundError(f"No readable MD checkpoint at {self.path}")
        if saved.get("md_checkpoint_version") != _VERSION:
            raise ValueError(f"Unsupported MD checkpoint format in {self.path}")
        validate_checkpoint_identity(saved, self.identity)
        self.offset = saved["history_bytes"]
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("Invalid MD checkpoint history length.")
        if self.offset:
            with self.journal.open("rb") as stream:
                left = self.offset
                while left:
                    line = stream.readline(left)
                    if not line.endswith(b"\n"):
                        raise ValueError("MD checkpoint history is incomplete.")
                    left -= len(line)
                    self.digest.update(line)
                    index, *row = json.loads(line)
                    if type(index) is not int or index not in (0, 1):
                        raise ValueError("Invalid MD checkpoint observation type.")
                    fields = (THERMO_FIELDS, TRAJECTORY_FIELDS)[index]
                    if len(row) != len(fields):
                        raise ValueError("Invalid MD checkpoint observation width.")
                    for field, value in zip(fields, row):
                        getattr(self.engine, field).append(value)
                    self.counts[index] += 1
        if self.digest.hexdigest() != saved["history_sha256"]:
            raise ValueError("MD checkpoint observation history does not match.")
        _restore_integrator(self.engine.integrator, saved["integrator"])
        state = self.engine.integrator
        motion = getattr(state, "_motion", None)
        if motion is not None:
            # Reject off-manifold data. Never fix a corrupt restart by
            # projecting the saved positions (angstrom) or velocities (A/fs).
            if not np.allclose(
                state.positions, motion.anchor(state.positions), atol=1e-12, rtol=0
            ) or not np.allclose(
                state.velocities, motion.velocities(state.velocities, state.fix_com),
                atol=1e-14, rtol=0,
            ):
                raise ValueError("MD checkpoint violates selective dynamics.")
        self.last_step = self.engine.integrator.step_count
        return saved["origin_step"]

    def save(self, origin_step):
        integrator = self.engine.integrator
        histories = (THERMO_FIELDS, TRAJECTORY_FIELDS)
        lengths = [len(getattr(self.engine, fields[0])) for fields in histories]
        # Validate every live buffer before the same-step no-op shortcut. The
        # first buffer alone cannot detect a partially updated observation row.
        for index, fields in enumerate(histories):
            if any(len(getattr(self.engine, name)) != lengths[index]
                   for name in fields):
                raise ValueError("Inconsistent MD observation buffer lengths.")
            if lengths[index] < self.counts[index]:
                raise ValueError("MD observation buffers lost committed rows.")
        if self.last_step == integrator.step_count and self.counts == lengths:
            return
        previous_offset = self.offset
        digest = self.digest.copy()
        counts = self.counts.copy()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Drop any tail written by an interrupted commit before appending.
        if lengths != counts:
            if not previous_offset:
                self.journal.touch(exist_ok=True)
            with self.journal.open("r+b") as stream:
                if os.fstat(stream.fileno()).st_size < previous_offset:
                    raise ValueError("MD checkpoint history has been truncated.")
                stream.truncate(previous_offset)
                stream.seek(previous_offset)
                for index, fields in enumerate(histories):
                    buffers = [getattr(self.engine, name) for name in fields]
                    for row in zip(*(b[counts[index]:] for b in buffers)):
                        record = json.dumps(
                            sanitize_for_json([index, *row]), separators=(",", ":"),
                        ).encode() + b"\n"
                        stream.write(record)
                        digest.update(record)
                        counts[index] += 1
                stream.flush()
                os.fsync(stream.fileno())
                offset = stream.tell()
        else:
            offset = previous_offset
        atomic_dump_json({
            "md_checkpoint_version": _VERSION,
            "calculation_identity": self.identity,
            "origin_step": origin_step,
            "integrator": _integrator_state(integrator),
            "history_bytes": offset,
            "history_sha256": digest.hexdigest(),
        }, self.path)
        self.offset = offset
        self.digest = digest
        self.counts = counts
        self.last_step = integrator.step_count
