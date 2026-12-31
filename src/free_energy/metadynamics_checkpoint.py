"""Resume Langevin dynamics at a completed metadynamics deposition."""

from pathlib import Path

import numpy as np

from canvas.free_energy.window_cache import (
    sampling_contract,
    transfer_hash,
    unpack_record,
)
from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
    resolve_checkpoint_read_path,
    sanitize_for_json,
)


class _Journal:
    """Store the thermostat stream and bias history at a BAOAB step boundary."""

    def __init__(self, structure, potential, p):
        self.path = Path(p["checkpoint_file"])
        self.p = p
        self.identity = calculation_identity([structure], potential, p, "free_energy")
        self.spec = sampling_contract(structure, potential, p)
        self.state = self.result = None
        path = resolve_checkpoint_read_path(self.path)
        if p.get("resume_calc"):
            record = load_checkpoint(path)
            if not record:
                raise ValueError("Missing or unreadable metadynamics checkpoint")
            saved = unpack_record(record, self.spec, self.identity)
            if type(saved.get("complete")) is not bool or not isinstance(
                saved.get("data"), dict
            ):
                raise ValueError("Incomplete metadynamics envelope")
            if saved["complete"]:
                self.result = saved["data"]
            else:
                self.state = saved["data"]
        elif path.exists():
            raise FileExistsError(f"Protected checkpoint: {path}. Use --resume")

    def write(self, data, *, complete):
        """Commit only after the second kick and history update both finish."""
        record = dict(calculation_identity=self.identity, complete=complete,
                      data=sanitize_for_json(data))
        if self.spec is not None:
            record["transfer_sha256"] = transfer_hash(self.spec, record)
        atomic_dump_json(record, self.path)

    def save(self, md, model, series, forces, bias):
        # x, v, a are (3N, 1), with one classical bead. Retain the original
        # force too, avoiding a divide/multiply round trip in native resumes.
        # The hill deposited at this step did not contribute to this kick.
        state = md.rng.bit_generator.state["state"]["state"]
        snapshot = dict(
            completed=model.step,
            x=md.positions.reshape(-1, 1),
            v=md.velocities.reshape(-1, 1),
            acceleration=(md.forces / md.masses).reshape(-1, 1),
            forces_ev_a=md.forces,
            rng=[state >> 64, state & (2**64 - 1)],
            samples=series,
            run=dict(generalized_forces=forces, bias_ev=bias),
            hills=model.history.rows[:model.history.count],
        )
        self.write(snapshot, complete=False)

    def restore(self, md, model):
        """Restore acceleration before the new Gaussian enters the next force."""
        saved = self.state
        step = saved["completed"]
        history = model.history
        interval = history.interval
        if (type(step) is not int or not 0 < step <= self.p["sampling_steps"]
                or step % interval):
            raise ValueError("Invalid metadynamics deposit boundary")

        def array(row, shape):
            a = np.asarray(row)
            if (a.shape != shape or a.dtype.kind not in "fiu"
                    or not np.all(np.isfinite(a))):
                raise ValueError("Invalid metadynamics state array")
            return a.astype(float)

        dim = len(history.width)
        rows = array(saved["hills"], (step // interval, dim + 2))
        if (np.any(rows[:, 0] != np.arange(interval, step + 1, interval))
                or np.any(rows[:, -1] <= 0)):
            raise ValueError("Invalid hill sequence")
        history.count = len(rows)
        history.rows[:len(rows)] = rows
        model.step = step
        dof = md.positions.size
        md.positions[:] = array(saved["x"], (dof, 1)).reshape(-1, 3)
        md.velocities[:] = array(saved["v"], (dof, 1)).reshape(-1, 3)
        a = array(saved["acceleration"], (dof, 1)).reshape(-1, 3)
        md.forces[:] = a * md.masses
        if "forces_ev_a" in saved:
            md.forces[:] = array(saved["forces_ev_a"], md.forces.shape)
            if not np.array_equal(md.forces / md.masses, a):
                raise ValueError("Inconsistent pre-deposition force")
        high, low = saved["rng"]
        if any(type(v) is not int or not 0 <= v < 2**64 for v in (high, low)):
            raise ValueError("Invalid PCG64 checkpoint")
        rng = md.rng.bit_generator.state
        rng["state"]["state"] = (high << 64) | low
        md.rng.bit_generator.state = rng
        md.step_count = self.p["equilibration_steps"] + step
        md.time_fs = md.step_count * md.dt
        md._initialized = True
        return (
            array(saved["samples"], (step, dim)).tolist(),
            array(saved["run"]["generalized_forces"], (step, dim)).tolist(),
            array(saved["run"]["bias_ev"], (step,)).tolist(),
        )
