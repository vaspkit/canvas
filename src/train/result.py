"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.result
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Strictly decoupled, immutable dataclass container for training metrics and
model validation benchmarks. Conforms to the CANVAS zero-plotting contract.

Strict Output Serialization:
- {prefix}_train_loss.dat   : Multi-column ASCII table of epoch vs. train/valid loss components.
- {prefix}_train_parity.dat : Reference DFT values vs. ML predictions (energy, forces, stress).
- {prefix}_train_summary.txt: Comprehensive executive report on errors, training speed, and metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass(frozen=True)
class TrainResult:
    """
    Immutable data container encapsulating model training metrics, convergence history,
    reference vs. predicted parity arrays, and path to the compiled model weights.
    """

    epochs: np.ndarray
    train_loss: np.ndarray
    valid_loss: np.ndarray
    loss_components: Dict[str, np.ndarray]
    parity_data: Dict[str, np.ndarray]
    metrics: Dict[str, float]
    deployed_model_path: Path
    is_finetune: bool
    base_model_path: Optional[Path]
    total_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    # =========================================================================
    # ASCII Table Serialization (.dat)
    # =========================================================================
    def save_loss_dat(self, filename: str | Path) -> None:
        """
        Exports epoch-resolved loss progression to a tab-separated ASCII table.
        """
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        headers = ["Epoch", "TrainLoss", "ValidLoss"]
        comp_keys = sorted(list(self.loss_components.keys()))
        headers.extend(comp_keys)

        header_str = "# " + " ".join(f"{h:>16}" for h in headers)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# CANVAS Machine-Learning Potential Training Convergence History\n")
            f.write(f"# Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(header_str + "\n")

            for idx, ep in enumerate(self.epochs):
                row = [f"{int(ep):16d}", f"{self.train_loss[idx]:16.8e}", f"{self.valid_loss[idx]:16.8e}"]
                for k in comp_keys:
                    val = self.loss_components[k][idx]
                    row.append(f"{val:16.8e}")
                f.write(" ".join(row) + "\n")

        sys.stdout.write(f">>> [TrainResult] Loss convergence table saved to: '{out_path}'\n")
        sys.stdout.flush()

    def save_parity_dat(self, prefix: str | Path) -> None:
        """
        Serializes reference DFT values versus predicted values to .dat tables
        for energy, forces, and virial stresses respectively.
        """
        p_str = str(prefix)

        # 1. Energy Parity
        if "energy_ref" in self.parity_data and "energy_pred" in self.parity_data:
            e_file = Path(f"{p_str}_energy_parity.dat").resolve()
            e_ref = self.parity_data["energy_ref"]
            e_pred = self.parity_data["energy_pred"]
            with open(e_file, "w", encoding="utf-8") as f:
                f.write("# CANVAS Energy Parity: Reference DFT vs Predicted (eV/atom)\n")
                f.write(f"# {'Ref_Energy(eV/atom)':>24} {'Pred_Energy(eV/atom)':>24} {'Abs_Error(eV/atom)':>24}\n")
                for r, p in zip(e_ref, e_pred):
                    f.write(f"{r:24.8f} {p:24.8f} {abs(r - p):24.8f}\n")
            sys.stdout.write(f">>> [TrainResult] Energy parity data saved to: '{e_file}'\n")

        # 2. Force Component Parity
        if "force_ref" in self.parity_data and "force_pred" in self.parity_data:
            f_file = Path(f"{p_str}_force_parity.dat").resolve()
            f_ref = self.parity_data["force_ref"].flatten()
            f_pred = self.parity_data["force_pred"].flatten()
            with open(f_file, "w", encoding="utf-8") as f:
                f.write("# CANVAS Cartesian Forces Parity: Reference DFT vs Predicted (eV/Angstrom)\n")
                f.write(f"# {'Ref_Force(eV/A)':>24} {'Pred_Force(eV/A)':>24} {'Abs_Error(eV/A)':>24}\n")
                for r, p in zip(f_ref, f_pred):
                    f.write(f"{r:24.8f} {p:24.8f} {abs(r - p):24.8f}\n")
            sys.stdout.write(f">>> [TrainResult] Force parity data saved to: '{f_file}'\n")

        # 3. Stress Component Parity
        if "stress_ref" in self.parity_data and "stress_pred" in self.parity_data:
            s_file = Path(f"{p_str}_stress_parity.dat").resolve()
            s_ref = self.parity_data["stress_ref"].flatten()
            s_pred = self.parity_data["stress_pred"].flatten()
            with open(s_file, "w", encoding="utf-8") as f:
                f.write("# CANVAS Cauchy Stress Parity: Reference DFT vs Predicted (GPa)\n")
                f.write(f"# {'Ref_Stress(GPa)':>24} {'Pred_Stress(GPa)':>24} {'Abs_Error(GPa)':>24}\n")
                for r, p in zip(s_ref, s_pred):
                    f.write(f"{r:24.8f} {p:24.8f} {abs(r - p):24.8f}\n")
            sys.stdout.write(f">>> [TrainResult] Stress parity data saved to: '{s_file}'\n")

        sys.stdout.flush()

    # =========================================================================
    # Executive Summary Report (.txt)
    # =========================================================================
    def save_summary_txt(self, filename: str | Path) -> None:
        """
        Emits a comprehensive summary report on final MAE, RMSE, and hyperparameters.
        """
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        sep = "=" * 80
        d_sep = "-" * 80

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{sep}\n")
            f.write(f"{'CANVAS MACHINE-LEARNING POTENTIAL TRAINING REPORT':^80}\n")
            f.write(f"{sep}\n\n")

            f.write(f"Task Mode          : {'Transfer Learning (Fine-Tuning)' if self.is_finetune else 'Train from Scratch'}\n")
            f.write(f"Deployed Model Path: {self.deployed_model_path}\n")
            if self.is_finetune and self.base_model_path:
                f.write(f"Foundation Model   : {self.base_model_path}\n")
            f.write(f"Total Elapsed Time : {self.total_time:.2f} seconds ({self.total_time / 60.0:.2f} min)\n")
            count = len(self.epochs) - int(len(self.epochs) > 0 and self.epochs[0] == 0
                                           and self.metadata.get("potential_type") == "mace_field")
            f.write(f"Total Epochs Run   : {count}\n\n")

            f.write(f"{d_sep}\n")
            f.write(f"{'STATISTICAL ERROR BENCHMARKS (VALIDATION SET)':^80}\n")
            f.write(f"{d_sep}\n")
            f.write(f"  {'Physical Quantity':<25} {'MAE':>18} {'RMSE':>18} {'Units':>12}\n")
            f.write(f"  {'-'*75}\n")

            if self.metadata.get("potential_type") == "mace_field":
                for key, title, unit in (
                    ("e0", "Clamped piezoelectric", self.metadata["e0_unit"]),
                    ("trend", "Piezo slope / strain", self.metadata["e0_unit"]),
                    ("replay", "Replay force", "eV/Angstrom"),
                    ("born", "Born effective charge", "e"),
                    ("dielectric", "Electronic permittivity", "1"),
                ):
                    if key + "_mae" in self.metrics:
                        f.write(
                            f"  {title:<25} {self.metrics[key + '_mae']:18.6g}"
                            f" {self.metrics[key + '_rmse']:18.6g} {unit:>12}\n"
                        )
            else:
                e_mae = self.metrics.get("energy_mae", float("nan"))
                e_rmse = self.metrics.get("energy_rmse", float("nan"))
                f_mae = self.metrics.get("force_mae", float("nan"))
                f_rmse = self.metrics.get("force_rmse", float("nan"))
                s_mae = self.metrics.get("stress_mae", float("nan"))
                s_rmse = self.metrics.get("stress_rmse", float("nan"))

                f.write(f"  {'Total Energy':<25} {e_mae:18.6f} {e_rmse:18.6f} {'meV/atom':>12}\n")
                f.write(f"  {'Cartesian Forces':<25} {f_mae:18.6f} {f_rmse:18.6f} {'eV/Å':>12}\n")
                f.write(f"  {'Cauchy Stress':<25} {s_mae:18.6f} {s_rmse:18.6f} {'GPa':>12}\n")
            f.write(f"{d_sep}\n\n")

            f.write(f"{d_sep}\n")
            f.write(f"{'TRAINING HYPERPARAMETERS & SYSTEM ENVIRONMENT':^80}\n")
            f.write(f"{d_sep}\n")
            for k, v in sorted(self.metadata.items()):
                if (
                    k == "test_metrics"
                    and self.metadata.get("potential_type") == "mace_field"
                ):
                    f.write(
                        "\nHeld-out RMSE by head and material (selected minus initial)\n"
                    )
                    units = {
                        "e0": self.metadata.get("e0_unit") or "C/m2",
                        "born": "e",
                        "dielectric": "1",
                    }
                    for row in v:
                        f.write(
                            f"  {row['head']:<22} {row['material']:<10} "
                            f"{row['property']:<11} {row['initial_rmse']:.6g} -> "
                            f"{row['selected_rmse']:.6g} "
                            f"({row['delta_rmse']:+.3g}) {units[row['property']]}\n"
                        )
                    f.write("\n")
                    continue
                f.write(f"  {k:<30} : {v}\n")
            f.write(f"{sep}\n")

        sys.stdout.write(f">>> [TrainResult] Executive summary report saved to: '{out_path}'\n")
        sys.stdout.flush()
