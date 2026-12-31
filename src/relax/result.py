"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Structural relaxation result data contracts, convergence telemetry, and serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os.path import relpath
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.core.structure import Structure


@dataclass
class RelaxResult:
    """
    Data contract encapsulating optimized crystal geometries, thermodynamic
    energy/enthalpy paths, coupled convergence histories, and serialization.

    Attributes:
        initial_structure (Structure): Unrelaxed starting crystal geometry.
        structure (Structure): Optimized equilibrium crystal structure.
        converged (bool): True if both ionic forces and macroscopic stress met criteria.
        total_steps (int): Cumulative optimization steps executed.
        final_energy (float): Final evaluated potential energy in eV.
        final_enthalpy (float): Final thermodynamic enthalpy H = E + P*V in eV.
        final_fmax (float): Maximum residual Cartesian force on atoms in eV/Å.
        final_pressure (float): Final hydrostatic Virial pressure in GPa.
        steps (np.ndarray): 1D array of step indices.
        energies (np.ndarray): 1D array of potential energy trajectory in eV.
        enthalpies (np.ndarray): 1D array of enthalpy trajectory in eV.
        fmax_history (np.ndarray): 1D array of maximum force progression in eV/Å.
        pressure_history (np.ndarray): 1D array of Virial pressure progression in GPa.
        volume_history (np.ndarray): 1D array of cell volume progression in Å³.
        wall_time (float): Wall-clock optimization duration in seconds.
        params (Dict[str, Any]): Resolved runtime configuration parameters.
    """

    initial_structure: Structure
    structure: Structure
    converged: bool
    total_steps: int
    final_energy: float
    final_enthalpy: float
    final_fmax: float
    final_pressure: float
    steps: np.ndarray
    energies: np.ndarray
    enthalpies: np.ndarray
    fmax_history: np.ndarray
    pressure_history: np.ndarray
    volume_history: np.ndarray
    wall_time: float
    params: Dict[str, Any] = field(default_factory=dict)

    final_stress_residual: float = float("nan")
    termination_reason: str = ""
    potential_calls: int = 0
    stages: List[Dict[str, Any]] = field(default_factory=list)
    final_cell_residual: float = float("nan")
    cell_residual_unit: str = "GPa"

    @property
    def final_structure(self) -> Structure:
        """Convenience alias for the optimized structure."""
        return self.structure

    def summary(self) -> str:
        """Renders an aligned 80-column comprehensive optimization report."""
        w = 80
        sep = "=" * w
        d_sep = "-" * w

        lines = [
            sep,
            f"{'CANVAS STRUCTURAL RELAXATION SUMMARY REPORT':^{w}}",
            sep,
            f"  Optimization Status  : {'CONVERGED' if self.converged else 'TERMINATED / UNCONVERGED'}",
            f"  Termination Reason   : {self.termination_reason or 'not recorded'}",
            f"  Potential Calls      : {self.potential_calls}",
            f"  Cumulative Steps     : {self.total_steps}",
            f"  Wall-Clock Duration  : {self.wall_time:.2f} s",
            d_sep,
            f"{'THERMODYNAMIC OBSERVABLES':^{w}}",
            d_sep,
            f"  Final Potential Energy : {self.final_energy:16.8f} eV",
            f"  Final Enthalpy (H)     : {self.final_enthalpy:16.8f} eV",
            (f"  Residual Force (Fmax)  : {self.final_fmax:16.6e} eV/Å"
             if self.params.get("relax_atoms", True)
             else "  Residual Force (Fmax)  : N/A (fixed fractional coordinates)"),
            (f"  Stress Residual       : {self.final_stress_residual:16.6e} GPa"
             if self.params.get("relax_cell", True)
             else "  Stress Residual        : N/A (fixed cell)"),
            f"  Hydrostatic Pressure   : {self.final_pressure:16.4f} GPa",
            d_sep,
            f"{'CRYSTALLOGRAPHIC GEOMETRY PROGRESSION':^{w}}",
            d_sep,
        ]

        if self.cell_residual_unit != "GPa":
            lines.insert(-3, (
                f"  Cell Residual         : {self.final_cell_residual:16.6e} "
                f"{self.cell_residual_unit}"
            ))

        # Initial vs Final Lattice parameters
        init_lat = self.initial_structure.lattice
        final_lat = self.structure.lattice

        a0, b0, c0 = (np.linalg.norm(init_lat[i]) for i in range(3))
        a1, b1, c1 = (np.linalg.norm(final_lat[i]) for i in range(3))
        v0, v1 = self.initial_structure.volume, self.structure.volume

        lines.extend([
            f"  Initial Cell : a={a0:8.4f} Å, b={b0:8.4f} Å, c={c0:8.4f} Å | Vol={v0:10.3f} Å³",
            f"  Relaxed Cell : a={a1:8.4f} Å, b={b1:8.4f} Å, c={c1:8.4f} Å | Vol={v1:10.3f} Å³",
            f"  Volume Strain: {((v1 - v0) / max(v0, 1e-6)) * 100.0:8.3f} %",
            sep,
        ])
        if self.stages:
            lines.append("  Optimization stages (accepted iterations):")
            for stage in self.stages:
                lines.append(f"    {stage['optimizer']} attempt={stage['attempt']} "
                             f"steps={stage['start_step']}..{stage['end_step']} "
                             f"calls={stage['potential_calls']}: {stage['reason']}")
        return "\n".join(lines)

    def save_report(self, filename: Union[str, Path] = "relax_report.txt") -> None:
        """Serializes the text report to disk."""
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.summary() + "\n", encoding="utf-8")
        print(f">>> [RelaxResult] Summary report saved to: './{relpath(out_path)}'")

    def save_dat(self, filename: Union[str, Path] = "relax_convergence.dat") -> None:
        """
        Serializes step-by-step convergence trajectories into an ASCII table.
        Columns: Step, Enthalpy(eV), Energy(eV), Fmax(eV/A), Pressure(GPa), Volume(A3).
        """
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"{'# Step':<8} {'Enthalpy(eV)':<18} {'Energy(eV)':<18} "
            f"{'Fmax(eV/A)':<16} {'Pressure(GPa)':<16} {'Volume(A3)':<16}"
        )
        data = np.column_stack([
            self.steps,
            self.enthalpies,
            self.energies,
            self.fmax_history,
            self.pressure_history,
            self.volume_history,
        ])
        np.savetxt(out_path, data, fmt=["%8d", "%18.8f", "%18.8f", "%16.6e", "%16.4f", "%16.4f"], header=header)
        print(f">>> [RelaxResult] Convergence progression saved to: './{relpath(out_path)}'")

    save_data = save_dat

    def plot(self, filename: Union[str, Path] = "relax_trajectory.pdf", **kwargs: Any) -> None:
        """Standard visualization facade delegating to RelaxPlotter."""
        from canvas.relax.plotter import plot_relax
        plot_relax(self, filename=filename, **kwargs)
