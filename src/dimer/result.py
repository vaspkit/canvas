"""Keep unsuccessful searches separate from verified stationary structures."""

from dataclasses import dataclass

from canvas.core.structure import Structure, write_extxyz
from canvas.io.checkpoint import atomic_dump_json


@dataclass
class DimerResult:
    transition_states: list[Structure]
    searches: list[dict]

    @property
    def converged(self):
        return bool(self.transition_states)

    def save(self, prefix):
        """Save the complete search audit, and unique first-order geometries."""
        if self.converged:
            write_extxyz(f"{prefix}_saddles.extxyz", self.transition_states)
        atomic_dump_json(dict(searches=self.searches, converged=self.converged),
                         f"{prefix}_report.json")
