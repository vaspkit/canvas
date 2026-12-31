"""Deterministic relaxation recovery at arbitrary trial geometries."""

from pathlib import Path

import numpy as np

from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
    sanitize_for_json,
    validate_checkpoint_identity,
)
from canvas.validation.monitor import RiskPause
from canvas.workflow.artifacts import digest


class RiskJournal:
    """Rebuild solver history from exact calculator replies, including line searches.

    The original optimizer consumes the same energies (eV), forces (N, 3)
    in eV/angstrom and stresses (eV/angstrom^3). A changed trial point
    invalidates the replay before a cached reply can be used there.
    """

    def __init__(self, optimizer):
        params = optimizer.params
        self.path = Path(params["checkpoint_file"])
        controls = optimizer._risk.checkpoint_settings(params, optimizer.potential)
        self.identity = calculation_identity(
            [optimizer.init_struct], optimizer.potential, controls, "RelaxEngine"
        )
        self.resuming = bool(params.get("resume_calc"))
        self.entries = []
        self.pending = None
        self.index = 0
        if self.resuming:
            saved = load_checkpoint(self.path)
            if not saved or saved.get("status") != "risk_paused":
                raise ValueError("Expected a paused relaxation checkpoint")
            validate_checkpoint_identity(saved, self.identity)
            if saved.pop("sha256", None) != digest(saved):
                raise ValueError("Corrupt relaxation checkpoint")
            self.entries = saved["evaluations"]
            self.pending = saved["pending"]

    @property
    def replaying(self):
        return self.pending is not None

    def finish(self):
        """Prevent replaying the same append-only trajectory twice."""
        if self.resuming:
            atomic_dump_json(
                dict(
                    task_type="relax",
                    status="finished",
                    calculation_identity=self.identity,
                ),
                self.path,
            )

    def evaluate(self, owner, cell):
        point = digest([owner.step, cell.lattice, cell.frac_coords])
        if self.index < len(self.entries):
            key, energy, forces, stress = self.entries[self.index]
            if key != point:
                raise ValueError("Relaxation trial geometry changed during replay")
            self.index += 1
            return (
                energy,
                None if forces is None else np.asarray(forces),
                None if stress is None else np.asarray(stress),
            )
        if self.replaying and self.pending != point:
            raise ValueError("Relaxation paused geometry changed during replay")
        self.pending = None
        try:
            owner._risk.observe(cell, owner.step, evaluation=owner.potential_calls)
        except RiskPause:
            state = dict(
                task_type="relax",
                status="risk_paused",
                step=owner.step,
                calculation_identity=self.identity,
                pending=point,
                evaluations=self.entries,
            )
            atomic_dump_json(dict(state, sha256=digest(state)), self.path)
            raise
        energy, forces, stress = owner.potential.compute(cell)
        if owner.params["risk_action"] == "pause":
            self.entries.append(sanitize_for_json([point, energy, forces, stress]))
            self.index += 1
        return energy, forces, stress
