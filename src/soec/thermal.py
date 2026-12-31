"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.soec.thermal
Author: CANVAS Core Development Team

Finite-Temperature Second-Order Elastic Constants (SOEC) Engine.
Evaluates temperature-dependent isothermal stiffness tensors C_ij(T) using
NPT thermal expansion anchoring, finite strain perturbation, and NVT Virial
stress ensemble averaging.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from canvas.core.structure import Structure
from canvas.md.engine import MDEngine
from canvas.potentials.base import BasePotential
from canvas.soec.deformations import (
    apply_affine_strain,
    get_stress_strain_modes,
    stress_tensor_to_voigt,
)
from canvas.soec.result import SOECResult, _bulk_result
from canvas.soec.sampling import save_sampling, stress_blocks
from canvas.soec.schema import resolve_soec_params
from canvas.soec.symmetry import CrystalSOECSymmetry


class ThermalSOECEngine:
    """
    Finite-temperature elastic stiffness tensor solver via MD stress-strain response.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        temperature_k: float = 300.0,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if struct.pbc_dimension != 3:
            raise ValueError("Thermal SOEC requires a 3D periodic crystal")
        self._stress_records = []
        self._volume_equilibrium = None
        self.primitive: Structure = struct.copy()
        self.potential: BasePotential = potential
        self.temperature_k: float = float(temperature_k)
        if not np.isfinite(self.temperature_k) or self.temperature_k <= 0:
            raise ValueError("Thermal sampling requires a positive temperature.")
        if not all(struct.pbc) or struct.num_atoms < 2:
            raise ValueError("Use a 3D supercell with at least two mobile atoms.")
        if struct.selective_mask is not None and not np.all(struct.selective_mask):
            raise ValueError("Thermal sampling requires unconstrained atoms.")

        raw_params = dict(params or {})
        raw_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_soec_params(raw_params)

        # Simulation and sampling parameters
        self.strain_range: float = float(self.params["strain_range"])
        self.num_points: int = int(self.params["num_points"])
        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))

        # Finite-T MD controls
        self.npt_equil_steps: int = int(self.params.get("thermal_npt_steps", 2000))
        self.nvt_sample_steps: int = int(self.params.get("thermal_nvt_steps", 1500))
        self.timestep_fs: float = float(self.params.get("timestep_fs", 1.0))
        self.discard_fraction: float = float(self.params.get("discard_fraction", 0.3))
        remaining = self.nvt_sample_steps - int(
            self.nvt_sample_steps * self.discard_fraction
        )
        needed = 2 if self.params["thermal_method"] == "fluctuation" else 1
        if remaining // self.params["thermal_sample_interval"] < needed:
            raise ValueError("Insufficient retained NVT samples.")
        Path(self.output_prefix).parent.mkdir(exist_ok=True, parents=True)

        # Build strain grid (symmetric about zero)
        half_pts = max(1, self.num_points // 2)
        pos_strains = np.linspace(self.strain_range / half_pts, self.strain_range, half_pts)
        self.strains: np.ndarray = np.concatenate([-pos_strains[::-1], pos_strains])

        # Symmetry auditor
        self.symmetry = CrystalSOECSymmetry(
            structure=self.primitive,
            dimension="3d",
            symprec=float(self.params.get("symprec", 1e-4)),
        )

    def equilibrate_thermal_expansion(self) -> Structure:
        """
        Executes NPT molecular dynamics at target T and P=0 to obtain the
        macroscopic thermal expansion equilibrium cell.
        """
        sys.stdout.write(
            f"\n>>> [ThermalSOEC] Phase 1/2: Thermal expansion relaxation at {self.temperature_k:.1f} K "
            f"({self.npt_equil_steps} NPT steps)...\n"
        )
        sys.stdout.flush()

        if not self.npt_equil_steps:
            return self.primitive.copy()
        md_params = {
            "ensemble_type": "npt_mtk",
            "total_steps": self.npt_equil_steps,
            "timestep_fs": self.timestep_fs,
            "temperature_k": self.temperature_k,
            "target_pressure": 0.0,
            "random_seed": self.params["thermal_seed"],
            "auto_plot": False,
            "equil_steps": 0,
            "checkpoint_file": f"{self.output_prefix}_npt_checkpoint.json",
            "print_interval": max(10, self.npt_equil_steps // 4),
            "trajectory_interval": 1,
            "output_prefix": f"{self.output_prefix}_npt_expand",
        }
        engine = MDEngine(struct=self.primitive, potential=self.potential, params=md_params)
        res = engine.run()

        # Average cell matrix across post-equilibration frames
        start_idx = int(len(res.trajectory_cells) * self.discard_fraction)
        cells = np.asarray(res.trajectory_cells[start_idx:])
        mean_cell = np.mean(cells, axis=0)
        self._volume_equilibrium = False
        if len(cells) >= 16:
            volumes = np.linalg.det(cells)
            means = np.array([x.mean() for x in np.array_split(volumes, 4)])
            self._volume_equilibrium = bool(np.ptp(means) <= 0.01 * volumes.mean())

        # Scale atomic coordinates to expanded lattice
        thermal_struct = self.primitive.copy()
        thermal_struct.lattice = mean_cell
        thermal_struct.cartesian_coords = self.primitive.frac_coords @ mean_cell
        thermal_struct.comment = f"Thermal equilibrium state at {self.temperature_k:.1f} K"

        vol_0 = self.primitive.volume
        vol_t = thermal_struct.volume
        thermal_strain = (vol_t - vol_0) / max(vol_0, 1e-6) * 100.0

        sys.stdout.write(
            f">>> [ThermalSOEC] Thermal expansion converged:\n"
            f"    Volume change : {vol_0:.3f} Å³ -> {vol_t:.3f} Å³ ({thermal_strain:+.2f} %)\n\n"
        )
        sys.stdout.flush()
        return thermal_struct

    def _samples(self, structure):
        """Discard equilibration and sample only completed time steps."""
        params = dict(
            ensemble_type="nvt_bussi", total_steps=self.nvt_sample_steps,
            timestep_fs=self.timestep_fs, temperature_k=self.temperature_k,
            random_seed=self.params["thermal_seed"], equil_steps=0,
            auto_plot=False, fix_com=True,
        )
        integrator = MDEngine(structure, self.potential, params).integrator
        start = int(self.nvt_sample_steps * self.discard_fraction)
        stride = self.params["thermal_sample_interval"]
        for _ in integrator.irun(self.nvt_sample_steps):
            elapsed = integrator.step_count - start
            if elapsed > 0 and elapsed % stride == 0:
                yield integrator

    def _sample_nvt_virial_stress(self, strained_struct: Structure) -> np.ndarray:
        """Average tensile-positive stress including the kinetic contribution."""
        samples = [-md.get_pressure_tensor_ev_ang3()
                   for md in self._samples(strained_struct)]
        if not samples:
            raise ValueError("Increase thermal_nvt_steps or reduce sampling stride.")
        self._stress_records.append([stress_tensor_to_voigt(x) for x in samples])
        return np.mean(samples, axis=0)

    def run(self) -> SOECResult:
        """
        Executes complete thermal elastic constants extraction pipeline.
        """
        t0 = time.time()
        sep = "=" * 80
        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(f"{'CANVAS FINITE-TEMPERATURE ELASTIC ENGINE (SOEC)':^80}\n")
        sys.stdout.write(f"  Target Temperature    : {self.temperature_k:.1f} K\n")
        sys.stdout.write(f"  Strain Amplitude      : +/-{self.strain_range * 100.0:.2f} %\n")
        sys.stdout.write(f"  NVT Sampling Duration : {self.nvt_sample_steps} steps (dt = {self.timestep_fs} fs)\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.flush()

        # Step 1: Establish thermally expanded baseline structure
        thermal_struct = self.equilibrate_thermal_expansion()

        if self.params["thermal_method"] == "fluctuation":
            from canvas.soec.fluctuation import stress_response

            frames = (md.structure.copy() for md in self._samples(thermal_struct))
            terms = stress_response(frames, self.potential, self.temperature_k,
                                    self.strain_range)
            prefix = f"{self.output_prefix}_{self.temperature_k:.0f}K"
            stresses = terms.pop("stress_samples_gpa")
            blocks = terms.pop("block_tensors_gpa")
            Path(f"{prefix}_response.json").write_text(
                json.dumps(terms, default=lambda a: a.tolist(), indent=2,
                           allow_nan=False)
            )
            result = _bulk_result(terms["stiffness_gpa"], thermal_struct,
                                  "thermal_fluctuation", True, {}, {})
            save_sampling(
                result, prefix, [stresses], blocks, self._volume_equilibrium
            )
            analysis = result._prepare_directional(thermal_struct, self.params)
            result._export(analysis, dict(self.params, auto_plot=False),
                           prefix, f"{prefix}_soec_report.txt",
                           f"{prefix}_soec_tensors.dat", None)
            return result

        # Step 2: Set up canonical deformation basis modes
        modes = get_stress_strain_modes()
        c_matrix = np.zeros((6, 6), dtype=np.float64)
        fit_metrics: Dict[str, Dict[str, float]] = {}
        raw_curves: Dict[str, Dict[str, Any]] = {}

        mode_labels = {
            0: "Mode 1 (xx)", 1: "Mode 2 (yy)", 2: "Mode 3 (zz)",
            3: "Mode 4 (yz)", 4: "Mode 5 (xz)", 5: "Mode 6 (xy)",
        }
        voigt_names = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6"}

        total_evals = len(modes) * len(self.strains)
        eval_count = 0

        sys.stdout.write(
            f">>> [ThermalSOEC] Phase 2/2: Sampling Virial stress responses across {len(modes)} modes...\n"
        )
        sys.stdout.write(f"{'-' * 80}\n")
        sys.stdout.write(f"{'Eval':^6} | {'Mode':^16} | {'Strain (%)':^14} | {'Stress (GPa)':^18}\n")
        sys.stdout.write(f"{'-' * 80}\n")
        sys.stdout.flush()

        self._stress_records = []
        cached_stresses: Dict[int, np.ndarray] = {}

        for col, unit_pattern in modes:
            col_lbl = mode_labels.get(col, f"Mode {col}")
            stress_responses: List[np.ndarray] = []

            for delta in self.strains:
                eval_count += 1
                eta = delta * unit_pattern
                strained = apply_affine_strain(thermal_struct, eta)

                # NVT thermal ensemble averaging
                stress_ev = self._sample_nvt_virial_stress(strained)
                s_voigt = stress_tensor_to_voigt(stress_ev)  # Converted to GPa
                stress_responses.append(s_voigt)

                sys.stdout.write(
                    f"{eval_count:6d} | {col_lbl:^16} | {delta * 100.0:11.3f} % | {s_voigt[col]:16.4f}\n"
                )
                sys.stdout.flush()

            cached_stresses[col] = np.array(stress_responses)
            for row in range(6):
                slope, _ = np.polyfit(self.strains, cached_stresses[col][:, row], deg=1)
                c_matrix[row, col] = slope

        sys.stdout.write(f"{'=' * 80}\n\n")
        sys.stdout.flush()

        # Assemble regression curve diagnostics
        for i in range(6):
            for j in range(i, 6):
                stress_pts = cached_stresses[j][:, i]
                slope, intercept = np.polyfit(self.strains, stress_pts, deg=1)
                fitted_pts = slope * self.strains + intercept

                if (i == j) or (np.max(np.abs(stress_pts)) > 1e-3):
                    key_name = f"C{voigt_names[i]}{voigt_names[j]}"
                    residuals = stress_pts - fitted_pts
                    ss_res = float(np.sum(residuals**2))
                    ss_tot = float(np.sum((stress_pts - np.mean(stress_pts))**2))
                    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-14 else 1.0

                    fit_metrics[key_name] = {
                        "r_squared": float(r2),
                        "rmse": float(np.sqrt(np.mean(residuals**2))),
                        "max_res": float(np.max(np.abs(residuals))),
                        "intercept": float(intercept),
                    }
                    raw_curves[key_name] = {
                        "strains": self.strains,
                        "responses": stress_pts,
                        "fits": fitted_pts,
                        "unit": "GPa",
                    }

        # Symmetric stiffness tensor: C = (C + C^T) / 2
        c_sym = 0.5 * (c_matrix + c_matrix.T)
        result = _bulk_result(
            c_sym, thermal_struct, f"thermal_{self.temperature_k:.0f}K",
            True, fit_metrics, raw_curves,
        )

        # Artifact serialization
        p = f"{self.output_prefix}_{self.temperature_k:.0f}K"
        txt_out = f"{p}_soec_report.txt"
        dat_out = f"{p}_soec_tensors.dat"
        plot_out = f"{p}_soec_fits.pdf"

        if self._stress_records:
            save_sampling(result, p, self._stress_records,
                          stress_blocks(self._stress_records, self.strains),
                          self._volume_equilibrium)
        analysis = result._prepare_directional(thermal_struct, self.params)
        result._export(analysis, self.params, p, txt_out, dat_out, plot_out)

        elapsed = time.time() - t0
        sys.stdout.write(
            f">>> [ThermalSOEC] Extraction completed in {elapsed:.2f} s:\n"
            f"    - Report : {txt_out}\n"
            f"    - Tensor : {dat_out}\n"
        )
        sys.stdout.flush()
        return result


def run_series(structure, potential, params):
    """Store every tensor and return the last conventional SOECResult."""
    prefix = params["output_prefix"]
    rows = []
    for i, temperature in enumerate(params["thermal_temperatures"]):
        settings = dict(params, output_prefix=f"{prefix}_t{i:03d}",
                        temperature_k=temperature, thermal_temperatures=[])
        result = ThermalSOECEngine(structure, potential, temperature, settings).run()
        rows.append(dict(temperature_k=temperature, stable=bool(result.is_stable),
                         stiffness_gpa=result.stiffness_matrix.tolist()))
        Path(f"{prefix}_thermal.json").write_text(json.dumps(rows, indent=2,
                                                            allow_nan=False))
    return result


__all__ = ["ThermalSOECEngine"]