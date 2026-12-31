"""Physical event history, transport diagnostics and portable AKMC exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.file_output import staged_output

from .transport import analyze_transport


@dataclass
class AKMCResult:
    """One committed trajectory, its catalog and its termination diagnostics.

    Event arrays have length M. Frame arrays include the relaxed initial
    configuration and have length M + 1. A censored terminal residence extends
    physical time without adding a fictitious transition or a trajectory frame.
    """

    initial_structure: Structure
    final_structure: Structure
    catalog: dict
    events: list[dict]
    report: dict

    def __post_init__(self) -> None:
        self.steps = len(self.events)
        self.status = self.report["status"]
        self.time_s = float(self.report["time_s"])
        self.state_count = len(self.catalog["states"])
        self.active = np.asarray(
            self.report.get("active", self.initial_structure.selective_mask), bool
        )
        self.atom_ids = np.asarray(self.report["atom_ids"])
        self.model_identity = self.report.get("model_identity")
        self.search_statistics = self.report.get("search_statistics", {})
        self.failures = self.report.get("failures", [])
        self.waiting_times = self._values("waiting_time_s")
        self.total_escape_rates = self._values("total_rate")
        self.barriers = self._values("barrier_ev")
        self.reverse_barriers = self._values("reverse_barrier_ev")
        self.rates = self._values("rate")
        self.prefactors = self._values("prefactor_hz")
        self.frame_times_s = np.r_[0., self._values("time_s")]
        self.state_ids = [self.report["initial_state"]]
        self.state_ids.extend(e["target"] for e in self.events)
        self.energies_ev = np.array([
            self.catalog["states"][key]["energy_eV"] for key in self.state_ids
        ])
        self.state_residence_s = dict.fromkeys(self.catalog["states"], 0.)
        dwell = np.diff(np.r_[self.frame_times_s, self.time_s])
        for state, interval in zip(self.state_ids, dwell):
            self.state_residence_s[state] += float(interval)
        self.transport = analyze_transport(
            self.initial_structure, self.events, self.time_s,
            active=self.active, lags_s=self.report.get("lags_s"),
        )

    @property
    def total_time_s(self) -> float:
        """Elapsed physical time in seconds, including a right-censored dwell."""
        return self.time_s

    @property
    def displacements(self) -> np.ndarray:
        """Cumulative unwrapped Cartesian offsets in Å, shape (M + 1, N, 3)."""
        offsets = np.zeros((self.steps + 1, self.initial_structure.num_atoms, 3))
        for index, event in enumerate(self.events, 1):
            offsets[index] = offsets[index - 1] + event["displacement"]
        return offsets

    def _values(self, key):
        return np.asarray([e[key] for e in self.events], float)

    def save_trajectory(self, filename) -> None:
        """Write unwrapped labeled frames without recomputing minimum images."""
        source = self.initial_structure
        xyz0 = source.cartesian_coords
        # Construct clean frames: forces, stress and velocities from the input
        # structure would be misleading at subsequently visited minima.
        frame = Structure(
            source.lattice, source.elements, xyz0, coords_are_cartesian=True,
            pbc=source.pbc, selective_mask=self.active, backend="native",
        )
        frame.add_site_property("id", self.atom_ids)
        offset = np.zeros_like(xyz0)
        with staged_output(filename) as staged, ExtXYZWriter(staged) as writer:
            for step, state in enumerate(self.state_ids):
                if step:
                    offset += self.events[step - 1]["displacement"]
                frame.cartesian_coords = xyz0 + offset
                frame.add_site_property("akmc_displacement", offset)
                seconds = float(self.frame_times_s[step])
                frame.info = {"time_s": seconds, "state": state}
                # ExtXYZWriter rounds extra float headers to eight decimals.
                # Round-trip fast transitions via a full-precision string.
                writer.write_frame(
                    frame, energy=self.energies_ev[step], step=step,
                    time_s=f"{seconds:.17g}", state=state,
                )

    def save_events(self, filename) -> None:
        """Export selected channels, preserving the version at sampling time."""
        with staged_output(filename) as staged, staged.open(
            "w", encoding="utf-8"
        ) as stream:
            print(
                "# step source target channel catalog_version total_rate_Hz"
                " waiting_time_s time_s barrier_eV reverse_barrier_eV"
                " prefactor_Hz rate_Hz",
                file=stream,
            )
            for e in self.events:
                print(
                    e["step"], e["source"], e["target"], e["channel"],
                    e["catalog_version"], e["total_rate"], e["waiting_time_s"],
                    e["time_s"], e["barrier_ev"], e["reverse_barrier_ev"],
                    e["prefactor_hz"], e["rate"], file=stream,
                )

    def save(self, output_dir=".", output_prefix="akmc") -> dict[str, str]:
        """Publish atomic per-file exports. Only the engine writes checkpoints."""
        prefix = Path(output_dir).expanduser() / output_prefix
        files = {
            "report": f"{prefix}_report.json",
            "catalog": f"{prefix}_catalog.json",
            "events": f"{prefix}_events.dat",
            "trajectory": f"{prefix}_trajectory.extxyz",
        }
        self.save_events(files["events"])
        self.save_trajectory(files["trajectory"])
        atomic_dump_json(self.catalog, files["catalog"])
        atomic_dump_json({
            **self.report,
            "steps": self.steps,
            "state_count": self.state_count,
            "state_residence_s": self.state_residence_s,
            "catalog_version": self.catalog["version"],
            "transport": self.transport,
        }, files["report"])
        return files

    def plot_all(self, output_dir=".", output_prefix="akmc", **kwargs) -> dict:
        """Render available properties and record reasons for skipped ones."""
        from .plotter import AKMCPlotter

        return AKMCPlotter(self).plot_all(output_dir, output_prefix, **kwargs)

    plot = plot_all
