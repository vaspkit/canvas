"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.eos.engine
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Systematic Volumetric Straining & Atomic Relaxation:
   - Evaluates E(V) curves with optional internal fractional coordinate relaxation.
   - Robust atomic checkpoint resumption via checkpoint.json.
2. Strict 80-Column Universal Terminal Evaluation Logger:
   - Synchronously reports linear scaling factors, volumetric strain percentages,
     absolute cell volumes, and relative binding energy changes (Delta E).
3. Bounded Non-Linear Fitting & Model Benchmark Suite:
   - Evaluates all registered EOS models with parameter boundary safeguards.
   - Implements Bayesian Information Criterion (BIC) Model Selection:
         BIC = N * ln(MSE) + k * ln(N)
     Penalizes additional fitted parameters; model validity and sampling
     convergence must still be assessed separately.
"""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

from canvas.core.structure import Structure
from canvas.eos.models import (
    EOS_REGISTRY,
    _fit_bm4_polynomial,
    fit_sjeos,
    get_eos_bounds,
    get_eos_initial_guess,
)
from canvas.eos.result import EOSResult
from canvas.eos.schema import resolve_eos_params
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    sanitize_for_json,
)
from canvas.potentials.base import BasePotential
from canvas.potentials._compat import checkpoint_class
from canvas.relax.sampling import fixed_cell_samples, sample_resources


class EOSEngine:
    """
    Executes systematic volumetric strains, evaluates energy-volume responses,
    tracks state in checkpoint.json, and benchmarks all analytical EOS models
    using BIC-regularized multi-model arbitration.
    """

    # Strictly calibrated column widths: 6 + 10 + 16 + 16 + 20 + 4*3 = 80 chars total
    _COLS: List[int] = [6, 10, 16, 16, 20]

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self.params: Dict[str, Any] = resolve_eos_params(merged_params)
        from canvas.io.plot_runtime import automatic_plot

        self._auto_plot = automatic_plot(merged_params)

        self.struct: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential

        self._resources = sample_resources(self.params, potential, "eos")
        self.result = None
        self.delivery = {}
        self._output_settings = merged_params
        self.eos_model_target: str = str(self.params["eos_model"]).lower()
        self.strain_range: float = float(self.params["strain_range"])
        self.num_points: int = int(self.params["num_points"])
        self.relax_atoms: bool = bool(self.params["relax_atoms"])
        self.fmax: float = float(self.params["force_tol"])
        self.grad_tol: float = float(self.params["grad_tol"])
        self.maxiter: int = int(self.params["max_iters"])
        self.compare_all: bool = bool(self.params["compare_all"])

        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.checkpoint_file: Path = Path(self.params.get("checkpoint_file", "checkpoint.json"))

    def _checkpoint_identity(self) -> str:
        """Fingerprint the energy-sampling inputs, including model file contents."""
        potential_state = {
            "class": checkpoint_class(type(self.potential)),
            "config": sanitize_for_json(self.potential.config),
        }
        for name in ("dataset_type", "dtype", "device"):
            potential_state[name] = getattr(self.potential, name, None)
        if hasattr(self.potential, "base_identity"):
            potential_state.update(base=self.potential.base_identity,
                                   inner=self.potential.inner, outer=self.potential.outer)
        model_path = getattr(self.potential, "model_path", None)
        if model_path is not None:
            potential_state["model_file"] = self.potential._checkpoint_model_file()
        identity = {
            "identity_version": 1,
            "structure": sanitize_for_json(self.struct),
            "potential": potential_state,
            "num_points": self.num_points, "strain_range": self.strain_range,
            "relax_atoms": self.relax_atoms, "force_tol": self.fmax,
            "grad_tol": self.grad_tol, "max_iters": self.maxiter,
        }
        def encode_extra(value):
            if isinstance(value, Path):
                return str(value.expanduser().resolve())
            raise TypeError(f"Cannot fingerprint configuration type {type(value).__name__}")
        encoded = json.dumps(identity, sort_keys=True, allow_nan=False,
                             default=encode_extra).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _print_evaluation_header(self) -> None:
        sep_double = "=" * 80
        headers = ["Step", "Scale", "Vol Strain (%)", "Volume (Ang^3)", "Delta E (eV)"]
        header_str = " | ".join(f"{h:^{w}}" for h, w in zip(headers, self._COLS))
        sep_single = "-+-".join("-" * w for w in self._COLS)

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(f"{header_str}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

    @classmethod
    def _log_deformation_step(
        cls,
        eval_idx: int,
        scale_factor: float,
        vol_strain_pct: float,
        volume_val: float,
        delta_e_val: float,
        is_ckpt: bool = False,
    ) -> None:
        tag_str = f"*{eval_idx}" if is_ckpt else f"{eval_idx}"

        c0 = f"{tag_str:^{cls._COLS[0]}}"
        c1 = f"{scale_factor:^{cls._COLS[1]}.4f}"
        c2 = f"{vol_strain_pct:>{cls._COLS[2]-2}.3f} %"
        c3 = f"{volume_val:^{cls._COLS[3]}.4f}"
        c4 = f"{delta_e_val:^{cls._COLS[4]}.6f}"

        row_str = " | ".join([c0, c1, c2, c3, c4])
        sys.stdout.write(f"{row_str}\n")
        sys.stdout.flush()

    def run(self) -> EOSResult:
        """Preflight output, fit the EOS and publish the completed result."""
        from canvas.io.config_paths import check_results

        check_results(dict(self._output_settings, task_type="eos",
                           auto_plot=self._auto_plot, output_prefix=self.output_prefix))
        self.solve(checkpoint=True)
        self.publish()
        return self.result

    def solve(self, *, checkpoint=False) -> EOSResult:
        """Sample and fit without publishing. Checkpoint I/O is opt-in."""
        self.result = None
        self.delivery = {}
        w = 80
        sep = "=" * w

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS EQUATION OF STATE (EOS) ENGINE\n"
            f"  Requested Target    : {self.eos_model_target.upper()}\n"
            f"  Sample Points       : {self.num_points} volumetric states\n"
            f"  Volumetric Strain   : +/-{self.strain_range * 100.0:.1f} %\n"
            f"  Internal Relaxation : {'Enabled (Relaxed-ion)' if self.relax_atoms else 'Disabled (Clamped)'}\n"
            f"  Checkpoint File     : {self.checkpoint_file.name}\n"
        )
        sys.stdout.write(f"{sep}\n")

        self._print_evaluation_header()

        e0_ref, _, _ = self.potential.compute(self.struct)
        e0_ref = float(e0_ref)

        vol_ratios = np.linspace(
            1.0 - self.strain_range, 1.0 + self.strain_range, self.num_points
        )
        linear_scale_factors = vol_ratios ** (1.0 / 3.0)
        base_lattice = self.struct.lattice.copy()

        cached_volumes: Dict[int, float] = {}
        cached_energies: Dict[int, float] = {}

        try:
            checkpoint_identity = self._checkpoint_identity() if checkpoint else None
        except (TypeError, ValueError, OSError) as error:
            checkpoint_identity = None
            warnings.warn(f"EOS input fingerprint unavailable ({error}); cached energies "
                          "will not be reused.", stacklevel=2)
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if checkpoint and self.resume_calc else self.checkpoint_file
        )
        if checkpoint and self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt and ckpt.get("task_type") == "eos":
                state = ckpt.get("engine_state", {})
                if checkpoint_identity is None or state.get("input_fingerprint") != checkpoint_identity:
                    warnings.warn("EOS checkpoint inputs differ or have no fingerprint; "
                                  "cached energies will not be reused.", stacklevel=2)
                else:
                    indices = state.get("completed_indices", [])
                    volumes = state.get("raw_volumes", [])
                    energies = state.get("raw_energies", [])
                    valid = len(indices) == len(volumes) == len(energies)
                    seen = set()
                    for index, volume, energy in zip(indices, volumes, energies):
                        if (not isinstance(index, int) or index < 0 or index >= self.num_points
                                or index in seen or not np.isfinite(volume) or not np.isfinite(energy)
                                or not np.isclose(volume, self.struct.volume*vol_ratios[index],
                                                  rtol=1e-9, atol=1e-9)):
                            valid = False
                            break
                        seen.add(index)
                    if valid:
                        cached_volumes = dict(zip(indices, map(float, volumes)))
                        cached_energies = dict(zip(indices, map(float, energies)))
                    else:
                        warnings.warn("Invalid EOS checkpoint samples; recomputing all volumes.",
                                      stacklevel=2)

        raw_volumes: List[float] = []
        raw_energies: List[float] = []
        completed_indices: List[int] = []

        volumes = getattr(self.potential, "volume_energies", None)
        if volumes is not None:
            # Reconstruct the sampling table from checked external receipts.
            # Never substitute unchecked parent energies for individual jobs.
            cached_volumes.clear()
            cached_energies.clear()
        external = (volumes(self.struct, linear_scale_factors)
                    if volumes is not None and not self.relax_atoms else None)

        def missing_volumes():
            for index, scale in enumerate(linear_scale_factors):
                if index not in cached_volumes:
                    cell = self.struct.copy()
                    cell.lattice = base_lattice * scale
                    yield f"EOS volume point {index+1}/{self.num_points}", cell, None

        samples = fixed_cell_samples(self, missing_volumes(), elastic=False)
        for idx, scale in enumerate(linear_scale_factors):
            target_vol_ratio = vol_ratios[idx]
            vol_strain_pct = (target_vol_ratio - 1.0) * 100.0

            if idx in cached_volumes:
                v_val = cached_volumes[idx]
                e_val = cached_energies[idx]
                raw_volumes.append(v_val)
                raw_energies.append(e_val)
                completed_indices.append(idx)

                delta_e = e_val - e0_ref
                self._log_deformation_step(
                    eval_idx=idx + 1,
                    scale_factor=scale,
                    vol_strain_pct=vol_strain_pct,
                    volume_val=v_val,
                    delta_e_val=delta_e,
                    is_ckpt=True,
                )
                continue

            if external is None:
                e_val, _, strained_cell, _ = next(samples)
            else:
                # External receipt order belongs to the VASP backend.
                strained_cell = self.struct.copy()
                strained_cell.lattice = base_lattice * scale
                e_val = next(external)
            v_val = float(strained_cell.volume)

            if not np.isfinite(e_val) or not np.isfinite(v_val) or v_val <= 0:
                raise ValueError(f"Non-finite energy or invalid volume at EOS point {idx+1}")
            raw_volumes.append(v_val)
            raw_energies.append(float(e_val))
            completed_indices.append(idx)

            if checkpoint:
                is_all_finished = len(raw_volumes) == self.num_points
                ckpt_payload = {
                    "canvas_version": "0.1.0",
                    "task_type": "eos",
                    "status": "completed" if is_all_finished else "running",
                    "completed_step": len(raw_volumes),
                    "total_steps": self.num_points,
                    "structure": sanitize_for_json(self.struct),
                    "engine_state": {
                        "input_fingerprint": checkpoint_identity,
                        "eos_model": self.eos_model_target,
                        "strain_range": self.strain_range,
                        "num_points": self.num_points,
                        "completed_indices": completed_indices,
                        "raw_volumes": raw_volumes,
                        "raw_energies": raw_energies,
                    },
                }
                atomic_dump_json(ckpt_payload, self.checkpoint_file)

            delta_e = float(e_val) - e0_ref
            self._log_deformation_step(
                eval_idx=idx + 1,
                scale_factor=scale,
                vol_strain_pct=vol_strain_pct,
                volume_val=v_val,
                delta_e_val=delta_e,
                is_ckpt=False,
            )
        samples.close()

        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        v_arr = np.array(raw_volumes, dtype=np.float64)
        e_arr = np.array(raw_energies, dtype=np.float64)
        n_samples = len(v_arr)

        # ---------------------------------------------------------------------
        # Multi-Model Benchmark Fitting Sweep with BIC Arbitration
        # ---------------------------------------------------------------------
        models_to_fit = (
            list(EOS_REGISTRY.keys())
            if (self.compare_all or self.eos_model_target == "auto")
            else [self.eos_model_target]
        )
        if self.eos_model_target != "auto" and self.eos_model_target not in models_to_fit:
            models_to_fit.append(self.eos_model_target)

        leaderboard: Dict[str, Dict[str, Any]] = {}

        for m_name in models_to_fit:
            if m_name not in EOS_REGISTRY:
                continue
            if n_samples < len(EOS_REGISTRY[m_name]["param_names"]):
                warnings.warn(f"Skipping EOS {m_name}: too few samples for its parameters.", stacklevel=2)
                continue
            try:
                fit_method = "bounded_curve_fit"
                if m_name == "sj":
                    fit_method = "sj_polynomial"
                    v0, e0, b0, bp, popt = fit_sjeos(v_arr, e_arr)
                    fit_func = EOS_REGISTRY["sj"]["energy"]
                    e_pred = fit_func(v_arr, *popt)
                    param_dict = {"c0": popt[0], "c1": popt[1], "c2": popt[2], "c3": popt[3]}
                    bpp_val = None
                    k_params = 4
                else:
                    m_cfg = EOS_REGISTRY[m_name]
                    fit_func = m_cfg["energy"]
                    param_names = m_cfg["param_names"]
                    k_params = len(param_names)
                    bounds = get_eos_bounds(v_arr, e_arr, m_name)
                    popt = None
                    if m_name == "bm4":
                        try:
                            popt = _fit_bm4_polynomial(v_arr, e_arr, bounds)
                            fit_method = "bm4_polynomial"
                        except (ValueError, np.linalg.LinAlgError) as err:
                            sys.stderr.write(
                                f"[!] BM4 uses the bounded nonlinear fit: {err}.\n"
                            )
                    if popt is None:
                        # BM3 is analytic for positive volumes. Complex steps avoid
                        # cancellation when differentiating energies near the minimum.
                        options = {"jac": "cs", "gtol": 1e-13} if m_name == "bm3" else {}
                        popt, _ = curve_fit(
                            fit_func,
                            v_arr,
                            e_arr,
                            p0=get_eos_initial_guess(v_arr, e_arr, m_name),
                            bounds=bounds,
                            maxfev=20000,
                            ftol=1e-13,
                            xtol=1e-13,
                            **options,
                        )
                    param_dict = {name: float(val) for name, val in zip(param_names, popt)}
                    e_pred = fit_func(v_arr, *popt)
                    v0 = param_dict["V0"]
                    e0 = param_dict["E0"]
                    b0 = param_dict["B0"]
                    bp = -1.0 if m_name == "parabolic" else param_dict.get("B_prime")
                    bpp_val = param_dict.get("B_double_prime", None)

                if (not np.all(np.isfinite(e_pred)) or not np.all(np.isfinite(popt))
                        or not np.all(np.isfinite([v0, e0, b0, bp])) or b0 <= 0 or v0 <= 0):
                    raise ValueError("EOS fit returned non-finite or unstable equilibrium parameters")
                residuals = e_arr - e_pred
                mse = float(np.mean(residuals**2))
                rmse = float(np.sqrt(mse))
                ss_tot = float(np.sum((e_arr - np.mean(e_arr)) ** 2))
                ss_res = float(np.sum(residuals**2))
                r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-14 else 1.0

                # Bayesian Information Criterion (BIC): penalizes unconstrained high-order terms
                bic = float(n_samples * np.log(max(mse, 1e-16)) + k_params * np.log(n_samples))

                leaderboard[m_name] = {
                    "v0": float(v0),
                    "e0": float(e0),
                    "b0": float(b0),
                    "bp": float(bp) if bp is not None else None,
                    "bpp": bpp_val,
                    "r2": r2,
                    "rmse": rmse,
                    "bic": bic,
                    "k_params": k_params,
                    "popt": [float(x) for x in popt],
                    "param_dict": param_dict,
                    "fit_method": fit_method,
                }
            except Exception as err:
                sys.stderr.write(f"[!] Fitting failed for EOS model '{m_name}': {err}\n")

        if not leaderboard:
            raise RuntimeError("Fatal: All Equation of State models failed to fit data.")

        # Rank models using BIC (lowest BIC = best trade-off between accuracy and overfitting)
        sorted_by_bic = sorted(leaderboard.keys(), key=lambda k: leaderboard[k]["bic"])
        best_model_name = sorted_by_bic[0]

        active_model = best_model_name if self.eos_model_target == "auto" else self.eos_model_target
        if active_model not in leaderboard:
            active_model = best_model_name

        best_meta = leaderboard[active_model]

        v_min, v_max = float(np.min(v_arr)), float(np.max(v_arr))
        if not (v_min <= best_meta["v0"] <= v_max):
            warnings.warn(
                f"[WARNING] Equilibrium volume V0 = {best_meta['v0']:.3f} Ang^3 lies outside "
                f"the sampled domain [{v_min:.3f}, {v_max:.3f}] Ang^3. "
                f"The true minimum is not bracketed; consider expanding 'strain_range'.",
                stacklevel=2,
            )

        result = EOSResult(
            model_name=active_model,
            e0_ev=best_meta["e0"],
            v0_ang3=best_meta["v0"],
            b0_gpa=best_meta["b0"],
            bp=best_meta["bp"] if best_meta["bp"] is not None else 4.0,
            bpp_gpa_inv=best_meta["bpp"],
            raw_volumes=v_arr,
            raw_energies=e_arr,
            rmse_ev=best_meta["rmse"],
            r_squared=best_meta["r2"],
            fitted_params=best_meta["param_dict"],
            all_models_summary=leaderboard,
            pressure_eval_gpa=self.params.get("pressure_eval_gpa"),
        )

        self.result = result
        return result

    def publish(self):
        """Retry unfinished exports without resampling or refitting."""
        from canvas.io.plot_runtime import plot_config_context
        from canvas.io.plot_config import load_plot_config

        result = self.result
        if result is None:
            raise RuntimeError("No completed EOS result")
        prefix = self.output_prefix
        out_txt = (
            self.params.get("output_report")
            or self.params.get("output_eos_file")
            or f"{prefix}_eos_report.txt"
        )
        out_dat = f"{prefix}_eos_data.dat"
        out_plot = (
            self.params.get("output_plot")
            or self.params.get("output_eos_plot")
            or f"{prefix}_eos_curve.pdf"
        )

        exports = [("report", result.save_report, out_txt),
                   ("data", result.save_dat, out_dat)]
        if self._auto_plot:
            exports.append(("plot", result.plot, out_plot))
        config = load_plot_config(
            self._output_settings,
            launch_dir=self._output_settings.get("__config_directory__"),
        )
        from canvas.io.plot_export import protect_plots

        with plot_config_context(config), protect_plots(self._output_settings):
            for name, write, target in exports:
                if self.delivery.get(name) == "completed":
                    continue
                self.delivery[name] = "failed"
                write(target)
                self.delivery[name] = "completed"
        sys.stdout.write(result.summary() + "\n")
        sys.stdout.flush()


__all__ = ["EOSEngine"]