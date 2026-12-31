"""Atomic SSCHA iteration boundaries, separate from harmonic FD pair progress."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from canvas.io.checkpoint import calculation_identity, replace_checkpoint_file
from canvas.sscha.schema import DEFAULT_SSCHA_PARAMS


def _digest(array):
    """Bind axis order, extent and the unrounded C-order numeric values."""
    data = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(str(data.shape).encode() + data.tobytes()).hexdigest()


def _frame(structure):
    # Retain the coordinate basis to avoid a round trip through a skew lattice.
    return {
        "cell": structure.lattice.tolist(),
        "coords": structure.atomic_coords.tolist(),
        "cartesian": bool(structure._cartesian),
    }


def _apply_frame(structure, frame):
    coords = np.asarray(frame["coords"], dtype=float)
    cell = np.asarray(frame["cell"], dtype=float)
    if (
        cell.shape != (3, 3)
        or coords.shape != (structure.num_atoms, 3)
        or not np.isfinite(cell).all()
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Invalid SSCHA checkpoint geometry")
    structure.lattice_vectors = cell
    structure.atomic_coords = coords
    structure._cartesian = frame["cartesian"]


class IterationCheckpoint:
    """Save the last completed update only. Never deserialize Python objects."""

    def __init__(self, engine, trial):
        self.path = Path(str(trial.checkpoint_file) + ".sscha.npz")
        self.arrays = {}
        self.state = {}
        self.resuming = trial.resume_calc and self.path.is_file()
        backend = trial._potential_identity()
        self.pool_identity = None
        self.enabled = not backend.get("unverified")
        if not self.enabled:
            if trial.resume_calc:
                raise ValueError("SSCHA resume requires a stable potential fingerprint")
            return

        controls = {
            key: engine.params[key]
            for key in DEFAULT_SSCHA_PARAMS
            if not key.startswith("output")
        }
        controls.update(
            backend=backend, numpy=np.__version__, version=1,
            input_frame=_frame(engine.primitive),
            masses=engine.supercell.masses,
            imported=engine.fc2_0k_data is not None,
        )
        identity = calculation_identity([engine.primitive], None, controls, "sscha")
        self.state = {"identity": identity}
        self.pool_identity = calculation_identity(
            [engine.primitive], None,
            {k: v for k, v in controls.items() if k != "seed"}, "sscha",
        )
        if self.resuming:
            try:
                with np.load(self.path, allow_pickle=False) as data:
                    record = json.loads(data["metadata"].item())
                    state = record["state"]
                    if (
                        state["identity"] != identity
                        or self._checksum(state) != record["sha256"]
                    ):
                        raise ValueError("SSCHA checkpoint identity or checksum mismatch")
                    for key, digest in state["arrays"].items():
                        value = data[key]
                        if (
                            value.dtype != np.float64
                            or not np.isfinite(value).all()
                            or _digest(value) != digest
                        ):
                            raise ValueError(f"Invalid SSCHA checkpoint array {key}")
                        self.arrays[key] = value
                self.state = state
            except (BadZipFile, KeyError, OSError, TypeError, EOFError) as exc:
                raise ValueError("Corrupt SSCHA checkpoint") from exc

    @staticmethod
    def _checksum(state):
        raw = json.dumps(state, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def _write(self, **arrays):
        self.state["arrays"] = {key: _digest(a) for key, a in arrays.items()}
        metadata = {"state": self.state, "sha256": self._checksum(self.state)}
        self.path.parent.mkdir(exist_ok=True, parents=True)
        temporary = self.path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, metadata=json.dumps(metadata), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        replace_checkpoint_file(temporary, self.path)

    def prepare(self, primitive):
        """A separate boundary avoids repeating a completed pre-relaxation."""
        if not self.enabled:
            return
        if self.resuming:
            _apply_frame(primitive, self.state["reference"])
        else:
            self.state["reference"] = _frame(primitive)
            self._write()

    def restore(self, engine, trial_fc2, histories):
        """Validate the actual trial after FD or import, before any random draw."""
        if not self.enabled:
            return False
        digest = _digest(trial_fc2)
        if self.state.setdefault("trial", digest) != digest:
            raise ValueError("SSCHA checkpoint trial IFC2 mismatch")
        if "history" not in self.state:
            return False
        for column, values in zip(histories, self.state["history"], strict=True):
            column.extend(values)
        _apply_frame(engine.primitive, self.state["primitive"])
        _apply_frame(engine.supercell, self.state["supercell"])
        engine.rng.bit_generator.state = self.state["rng"]
        return True

    def save(self, engine, histories, fc2, frequencies, bound, converged, ensemble):
        """Commit after mixing and projection, before the next ensemble draw.

        Phi has shape (Ns,3,Ns,3) in eV/angstrom^2. Only terminal IFC3 needs
        u, f and the *pre-update* precision matrix Upsilon (angstrom^-2).
        """
        if not self.enabled:
            return
        self.state.update(
            primitive=_frame(engine.primitive), supercell=_frame(engine.supercell),
            history=histories, rng=engine.rng.bit_generator.state,
            converged=bool(converged), force_bound=float(bound),
        )
        arrays = {"fc2": fc2, "frequencies": frequencies}
        if engine.extract_fc3 and (converged or len(histories[0]) == engine.max_iters):
            arrays.update(u=ensemble[0], f=ensemble[1], precision=ensemble[2])
        self._write(**arrays)
