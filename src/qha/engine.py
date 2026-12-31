"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha.engine
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Automated Quasi-Harmonic Volume Sampling Sweep:
   - Scales the reference unit cell over a systematic isotropic volumetric strain grid:
     Delta V / V_0 in [-6%, +6%] (typically 5 to 9 discrete states).
   - Relaxes internal atomic coordinates under clamped lattice boundaries to obtain
     the static ground-state potential energy E_cold(V).
   - Solves real-space second-order interatomic force constants (IFC) and integrates
     the vibrational density of states g_V(omega) for each volumetric deformation.

2. Continuous Temperature-Volume Free Energy Surface Assembly:
   - Integrates the quantum harmonic vibrational Helmholtz free energy F_vib(V, T):
         F_vib(V, T) = E_ZPE(V) + k_B * T * int_0^inf g_V(w) * ln[1 - exp(-hbar*w / k_B*T)] dw
   - Assembles the total temperature-dependent Helmholtz free energy surface:
         F(V, T) = E_cold(V) + F_vib(V, T).

3. Analytical Non-Linear Equation of State (EOS) Inversion:
   - At each discrete temperature T, fits F(V, T) using 3rd-order Birch-Murnaghan or Vinet EOS.
   - Analytically determines the equilibrium zero-pressure volume V_0(T) and isothermal
     bulk modulus B_T(T) = V_0 * (d^2F / dV^2).
   - Requested external pressures reuse those fits on the stable sampled branch.

4. Explicit Thermodynamic Derivatives & Anharmonic Material Constants:
   - Volumetric thermal expansion coefficient: alpha_V(T) = (1 / V_0) * (dV_0 / dT)_P.
   - Linear thermal expansion coefficient: alpha_L(T) = alpha_V(T) / 3.
   - Isobaric heat capacity: C_p(T) = C_v(T) + V_0(T) * T * alpha_V(T)^2 * B_T(T).
   - Thermodynamic Grüneisen parameter: gamma(T) = V_0(T) * alpha_V(T) * B_T(T) / C_v(T).
   - Adiabatic bulk modulus: B_S(T) = B_T(T) * [1 + alpha_V(T) * gamma(T) * T].

5. Structured Multi-Channel Data Serialization & Publication Diagnostics:
   - Strict 80-column formatted telemetry logging during volume-step execution.
   - Dual-normalized thermodynamic exports (*_qha_thermal_expansion.dat,
     *_qha_thermo_properties.dat, *_qha_fv_curves.dat) for direct Origin/Gnuplot plotting.
   - Formatted diagnostic ASCII report (*_qha_report.txt).
   - Multi-panel publication-grade PDF visualizer (*_qha_summary.pdf).
"""

from __future__ import annotations

import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

from canvas.core.structure import Structure
from canvas.eos.models import (
    EOS_REGISTRY,
    get_eos_bounds,
    get_eos_initial_guess,
)
from canvas.eos.result import EOSResult
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.io.plot_config import cast_plot_value
from canvas.phonon.engine import PhononEngine
from canvas.potentials.base import BasePotential
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.qha.result import QHAResult
from canvas.qha.schema import DEFAULT_QHA_PARAMS, QHA_ALIASES, resolve_qha_params

# Universal conversion factors (CODATA 2018)
ANG3_GPA_TO_J_PER_MOL: float = 602.214076                         # 1 Ang^3 * GPa = 602.214076 J/mol


def _thermal_derivatives(temperatures, v0_t, b_t, cv_eq):
    """Evaluate thermal identities along a contiguous fixed-pressure series."""
    num_t = len(temperatures)
    dv0_dt = np.gradient(v0_t, temperatures, edge_order=2 if num_t >= 3 else 1)
    alpha_v = dv0_dt / v0_t
    if temperatures[0] == 0.0:
        alpha_v[0] = 0.0
    # Equivalent isotropic linear expansion, not directional lattice expansion.
    alpha_l = alpha_v / 3.0
    delta_c = v0_t * temperatures * alpha_v**2 * b_t * ANG3_GPA_TO_J_PER_MOL
    cp_eq = cv_eq + delta_c

    # At zero heat capacity gamma is undefined; do not invent a low-T limit.
    gamma_t = np.full(num_t, np.nan, dtype=float)
    positive_cv = cv_eq > 0.0
    gamma_t[positive_cv] = (
        v0_t[positive_cv] * alpha_v[positive_cv] * b_t[positive_cv]
        * ANG3_GPA_TO_J_PER_MOL / cv_eq[positive_cv]
    )
    missing_cv = ~positive_cv
    if np.any(missing_cv & (temperatures > 0.0) & (delta_c > 0.0)):
        raise ValueError("Cv vanished at positive T while thermal expansion remained nonzero; "
                         "refine the low-temperature grid or DOS.")
    b_s = b_t.copy()
    b_s[positive_cv] = b_t[positive_cv] * cp_eq[positive_cv] / cv_eq[positive_cv]
    if not all(np.all(np.isfinite(a)) for a in (alpha_v, cp_eq, b_s, gamma_t[positive_cv])):
        raise ValueError("QHA thermal derivatives are non-finite.")
    return alpha_v, alpha_l, b_s, cp_eq, gamma_t


def _fit_isotherm(v_arr, f_isotherm, temp, eos_model):
    """Use the same conditioned EOS and physical bounds for both windows."""
    model = EOS_REGISTRY[eos_model]
    # Remove the large constant cold-energy offset to improve conditioning.
    offset = float(np.min(f_isotherm))
    fit_values = f_isotherm - offset
    p0 = get_eos_initial_guess(v_arr, fit_values, eos_model)
    bounds = get_eos_bounds(v_arr, fit_values, eos_model)
    try:
        popt, _ = curve_fit(
            model["energy"], v_arr, fit_values, p0=p0,
            bounds=bounds, maxfev=10000,
        )
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        raise RuntimeError(
            f"QHA {eos_model} EOS fit failed at T={temp:g} K."
        ) from exc
    fitted = dict(zip(model["param_names"], popt))
    e0_fit = fitted["E0"] + offset
    b0_fit, v0_fit = fitted["B0"], fitted["V0"]
    if not np.all(np.isfinite(popt)) or b0_fit <= 0 or v0_fit <= 0:
        raise ValueError(f"Unphysical QHA EOS fit at T={temp:g} K.")
    if not v_arr[0] < v0_fit < v_arr[-1]:
        raise ValueError(
            f"QHA equilibrium V={v0_fit:.6g} Ang^3 at T={temp:g} K "
            f"is not inside sampled [{v_arr[0]:.6g}, {v_arr[-1]:.6g}]. "
            "Expand the volume range or recenter the reference structure."
        )
    return fitted, e0_fit


def _window_check(result, cv_surface):
    """Drop both endpoints without requesting new energies or phonons."""
    return _refit_check(result, cv_surface, result.eos_model, slice(1, -1))


def _refit_check(result, cv_surface, model, selection):
    """Hold the temperature grid fixed and vary one EOS choice at a time."""
    from canvas.qha.window import compare_response, window_profile

    inner = result.raw_volumes[selection]
    count = len(EOS_REGISTRY[model]["param_names"])
    if len(inner) <= count:
        return dict(status="insufficient_data", message=(
            f"Need more than {count} retained volumes for {model}."
        ))
    t = result.temperatures
    try:
        full = window_profile(t, result.raw_volumes, result.v0_t, result.b_t,
                              result.alpha_l, result.cv, result.num_prim)
        v0, bulk, cv = (np.empty_like(t, dtype=float) for _ in range(3))
        for i, temp in enumerate(t):
            fit, _ = _fit_isotherm(
                inner, result.fv_surface[selection, i], temp, model,
            )
            v0[i], bulk[i] = fit["V0"], fit["B0"]
            cv[i] = np.interp(v0[i], inner, cv_surface[selection, i])
        alpha = _thermal_derivatives(t, v0, bulk, cv)[1]
        return compare_response(full, window_profile(
            t, inner, v0, bulk, alpha, cv, result.num_prim,
        ))
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(status="insufficient_data", fit_failed=True, message=str(exc))


_PRESSURE_COLUMNS = (
    ("v0_t", "volume_ang3_per_cell"), ("b_t", "bulk_isothermal_gpa"),
    ("b_s", "bulk_adiabatic_gpa"), ("alpha_v", "alpha_volume_per_k"),
    ("alpha_l", "alpha_linear_equiv_per_k"), ("cv", "cv_j_per_mol_cell_k"),
    ("cp", "cp_j_per_mol_cell_k"), ("gamma", "gruneisen"),
    ("helmholtz_f", "helmholtz_ev_per_cell"), ("gibbs_g", "gibbs_ev_per_cell"),
)
_DERIVATIVE_FIELDS = ("alpha_v", "alpha_l", "b_s", "cp", "gamma")


def _pressure_series(result, pressures, isotherms, cv_surface):
    """Re-evaluate fitted isotherms at pressure without repeating IFC work."""
    series = {}
    temperatures = result.temperatures
    volumes = result.raw_volumes
    bounds = (volumes[0], volumes[-1])
    for pressure in pressures:
        table = {
            field: np.full(len(temperatures), np.nan) for field, _ in _PRESSURE_COLUMNS
        }
        table["status"] = np.full(len(temperatures), "ok", dtype="<U32")
        table["detail"] = np.full(len(temperatures), "", dtype="<U192")
        series[pressure] = table
        if pressure == 0.0:
            for field, _ in _PRESSURE_COLUMNS:
                table[field] = getattr(result, field).copy()
            continue

        for i, eos in enumerate(isotherms):
            try:
                volume, bulk, gibbs = eos._invert_pressure_state(
                    pressure, volume_bounds=bounds,
                )
                if not bounds[0] < volume < bounds[1]:
                    raise ValueError("Equilibrium is on the sampled volume boundary")
            except ValueError as exc:
                table["status"][i] = "no_stable_sampled_root"
                table["detail"][i] = str(exc)
                continue
            table["v0_t"][i], table["b_t"][i], table["gibbs_g"][i] = volume, bulk, gibbs
            table["helmholtz_f"][i] = float(eos.energy(volume))
            table["cv"][i] = np.interp(volume, volumes, cv_surface[:, i])

        valid = np.flatnonzero(table["status"] == "ok")
        for indices in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
            if not len(indices):
                continue
            if len(indices) == 1:
                table["status"][indices] = "derivatives_unavailable"
                table["detail"][indices] = "No adjacent valid temperature at this pressure"
                continue
            try:
                values = _thermal_derivatives(
                    temperatures[indices], table["v0_t"][indices],
                    table["b_t"][indices], table["cv"][indices],
                )
            except ValueError as exc:
                table["status"][indices] = "derivatives_unavailable"
                table["detail"][indices] = str(exc)
                continue
            for field, values_at_pressure in zip(_DERIVATIVE_FIELDS, values):
                table[field][indices] = values_at_pressure
    return series


def _write_pressure_table(result, filename):
    """Write detailed pressure coverage and per-reference-cell quantities."""
    with open(filename, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "pressure_gpa", "temperature_k", "status", "detail",
            *(label for _, label in _PRESSURE_COLUMNS),
        ])
        for pressure, table in result.pressure_series.items():
            for i, temperature in enumerate(result.temperatures):
                writer.writerow([
                    pressure, temperature, table["status"][i], table["detail"][i],
                    *(table[field][i] for field, _ in _PRESSURE_COLUMNS),
                ])


def _volume_job(potential, job):
    """Compute one interior sample with an isolated native FC2 checkpoint."""
    from canvas.core.execution import execution_context

    i, cell, target, temperatures, params, previous = job
    # No nested dispatch. Preserve the original signed displacement pairs,
    # batch width and thread budget. Only rank zero publishes shared files.
    params.update(num_workers=1, q_workers=1, parallel_backend="serial")
    with (TemporaryDirectory() as scratch, execution_context(params),
          redirect_stdout(StringIO())):
        path = Path(scratch) / f"volume_{i:03d}.json"
        if previous is not None:
            path.write_bytes(previous)
        params["_screening_directory"] = scratch
        engine = QHAEngine(cell, potential, params)
        row = engine._volume_sample(i, cell, target, temperatures, path)
        state = load_checkpoint(path)
        if state is None:
            raise RuntimeError(f"Missing FC2 state at QHA sample {i + 1}")
        return row, state


class QHAEngine:
    """
    Automated execution engine orchestrating volumetric strain sampling,
    ground-state potential energy evaluation, Brillouin zone phonon DOS integrations,
    and non-linear equation-of-state thermodynamic inversion.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        for key, value in kwargs.items():
            canonical = QHA_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
            # Explicit keyword overrides also replace legacy aliases in normalized params.
            for existing in list(merged_params):
                if QHA_ALIASES.get(str(existing).lower(), str(existing).lower()) == canonical:
                    del merged_params[existing]
            merged_params[canonical] = value

        self.struct: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "qha")
        self._auto_plot = cast_plot_value("auto_plot", merged_params.get("auto_plot", True))
        self.params: Dict[str, Any] = resolve_qha_params(merged_params)

        # Sampling configuration
        self.strain_range: float = float(self.params.get("strain_range", 0.05))
        self.num_volumes: int = int(self.params.get("num_volumes", 7))
        self.relax_atoms: bool = bool(self.params.get("relax_atoms", True))
        self.force_tol: float = float(self.params.get("force_tol", 1e-3))
        self.eos_model: str = str(self.params.get("eos_model", "bm3")).lower()

        # Phonon integration setup
        self.supercell_matrix: Tuple[int, int, int] = tuple(
            self.params.get("supercell_matrix", (2, 2, 2))
        )
        self.qpoint_mesh: Tuple[int, int, int] = tuple(
            self.params.get("qpoint_mesh", (12, 12, 12))
        )
        self.t_min: float = float(self.params["temp_min"])
        self.t_max: float = float(self.params["temp_max"])
        self.t_step: float = float(self.params["temp_step"])

        # Output prefix: default is empty (NEVER prepend canvas_)
        raw_prefix = str(self.params.get("output_prefix", "")).strip()
        self.output_prefix: str = "" if raw_prefix.lower() in ("canvas", "none") else raw_prefix

    def _generate_volume_grid(self) -> Tuple[np.ndarray, List[Structure]]:
        """Constructs an isotropic volumetric strain grid."""
        v0 = self.struct.volume
        vol_ratios = np.linspace(1.0 - self.strain_range, 1.0 + self.strain_range, self.num_volumes)
        linear_scales = vol_ratios ** (1.0 / 3.0)

        target_volumes = v0 * vol_ratios
        strained_structures: List[Structure] = []

        for scale in linear_scales:
            scaled_cell = self.struct.copy()
            scaled_cell.lattice = self.struct.lattice * scale
            strained_structures.append(scaled_cell)

        return target_volumes, strained_structures

    def _relax_internal_coordinates(self, structure: Structure) -> Tuple[Structure, float]:
        """Relaxes internal atomic positions under clamped lattice parameters."""
        if not self.relax_atoms or structure.num_atoms <= 1:
            e0, _, _ = self.potential.compute(structure)
            return structure.copy(), float(e0)

        opt_params = {
            "relax_mode": "positions",
            "force_tol": self.force_tol,
            # The physical stop is max_i ||F_i||_2 <= force_tol (eV/Angstrom).
            # A fixed projected-gradient threshold may stop before this norm
            # for tight force tolerances. Let the physical callback decide.
            "grad_tol": 0.0,
            "max_iters": 120,
            "print_interval": 0,
            "nprint": 0,
            "verbose": False,
            "traj_interval": 0,
        }
        if self.params.get("_screening_directory"):
            opt_params["output_structure"] = False
        optimizer = StructureOptimizer(structure, self.potential, opt_params)
        relaxed_struct = optimizer.run()
        if optimizer.result is None or not optimizer.result.converged:
            raise RuntimeError(
                f"QHA internal relaxation did not converge at V={structure.volume:.6g} Ang^3."
            )
        if not np.allclose(relaxed_struct.lattice, structure.lattice, rtol=1e-10, atol=1e-10):
            raise RuntimeError("QHA internal relaxation changed the fixed lattice.")
        e_opt, _, _ = self.potential.compute(relaxed_struct)
        return relaxed_struct, float(e_opt)

    def _volume_sample(self, v_idx, struct_i, target, temperatures, checkpoint):
        """Return volume (Å³), cold energy (eV), F_vib (eV) and Cv vs T."""
        relaxed_struct, e_cold = self._relax_internal_coordinates(struct_i)
        v_act = float(relaxed_struct.volume)
        if not np.isfinite(e_cold) or not np.isclose(v_act, target, rtol=1e-9):
            raise RuntimeError(f"Invalid fixed-volume state at sample {v_idx + 1}.")

        # Transparently forward all relevant user phonon parameters
        ph_params = {
            "supercell_matrix": self.supercell_matrix,
            "qpoint_mesh": self.qpoint_mesh,
            "calculate_dos": True,
            "auto_relax": False,
            "auto_kpath": False,
            "resume_calc": False,
            "print_interval": 0,
            "output_prefix": "",
            "finite_disp": self.params.get("finite_disp", 0.01),
            "derivative_method": self.params["derivative_method"],
            "displacement_symmetry": self.params.get(
                "displacement_symmetry", False
            ),
            "symmetry_prec": self.params.get("symmetry_prec", 1e-5),
            "mesh_symmetry": self.params.get("mesh_symmetry", False),
            "qpoint_shift": self.params.get("qpoint_shift", [0, 0, 0]),
            "asr_type": self.params.get("asr_type", "simple"),
            "smearing_method": self.params.get("smearing_method", "tetrahedron"),
            "smearing": self.params.get("smearing", 0.035),
            "hermitian_tol": self.params.get("hermitian_tol", 5e-3),
            "verify_phonon": False,
        }
        directory = self.params.get("_screening_directory")
        if directory:
            ph_params.update(output_prefix=f"{directory}/final", auto_plot=False)
        if checkpoint is not None:
            ph_params.update(checkpoint_file=str(checkpoint),
                             resume_calc=bool(self.params.get("resume_calc")))
        for key in ('cpu_threads', 'num_workers', 'inference_batch',
                    'parallel_backend', 'q_workers'):
            if key in self.params:
                ph_params[key] = self.params[key]
        ph_engine = PhononEngine(
            struct=relaxed_struct,
            potential=self.potential,
            params=ph_params,
        )

        # Hide progress output only; leave warnings visible to the caller.
        orig_stdout = sys.stdout
        try:
            sys.stdout = StringIO()
            # Legacy successful runs leave the final volume's phonon files.
            # Keep those artifacts, but avoid rewriting them at every volume.
            ph_res = (
                ph_engine.run()
                if v_idx == self.num_volumes - 1
                else ph_engine._run_thermodynamics()
            )
        finally:
            sys.stdout = orig_stdout
        phonon_cell = ph_res.fc_data.primitive
        if (phonon_cell.num_atoms != relaxed_struct.num_atoms
                or not np.allclose(phonon_cell.lattice, relaxed_struct.lattice,
                                   rtol=1e-9, atol=1e-9)
                or not np.allclose(phonon_cell.cart_coords, relaxed_struct.cart_coords,
                                   rtol=1e-9, atol=1e-9)):
            raise RuntimeError("Phonon calculation changed the QHA reference cell.")
        if not ph_res.is_dynamically_stable:
            raise ValueError(
                f"QHA sample {v_idx + 1} (V={v_act:.6g} Ang^3) has imaginary modes; "
                "harmonic free energy is undefined. Adjust the volume range "
                "or structure."
            )

        thermo = ph_res.compute_thermal_properties(temperatures=temperatures)
        return v_act, e_cold, thermo["F_vib_ev"], thermo["Cv"]

    def _parallel_volumes(self, resources):
        """Use the outer axis only for independent built-in FD calculations."""
        from canvas.core import mpi
        from canvas.potentials.workers import _force_pool_identity, _potential_recipe

        slots = max(mpi.size(), resources["num_workers"])
        if (slots <= 1 or resources.get("q_workers", 1) > 1
                or self.params["derivative_method"] != "finite_difference"
                or type(self) is not QHAEngine
                or "_relax_internal_coordinates" in vars(self)):
            return False
        recipe = _potential_recipe(self.potential)
        return _force_pool_identity(self.potential, recipe) is not None

    def _volume_rows(self, structures, targets, temperatures, resources, journal):
        """Yield stable rows in grid order, keeping the final exports on root."""
        from canvas.core.execution import ordered_potential_map

        directory = self.params.get("_screening_directory")
        resume = bool(self.params.get("resume_calc"))
        parallel = self._parallel_volumes(resources)
        per_volume = resources["parallel_backend"] == "mpi" or (
            resume and journal.is_dir()
        )
        # A fresh local run keeps the historical successful output list.
        # On failure leave completed rows available for --resume.
        temporary = (parallel and not directory and not per_volume
                     and not journal.exists())
        if temporary:
            journal.mkdir(parents=True)

        def path(i):
            if directory:
                return Path(directory) / f"volume_{i:03d}.json"
            if per_volume or temporary:
                return journal / f"volume_{i:03d}.json"
            return None

        def jobs():
            params = {key: self.params[key] for key in DEFAULT_QHA_PARAMS}
            params.update(resources, cpu_threads=resources["cpu_threads"] or 1,
                          derivative_method="finite_difference", resume_calc=resume,
                          auto_plot=False)
            for i, cell in enumerate(structures[:-1]):
                source = path(i)
                previous = (source.read_bytes() if resume and source is not None
                            and source.is_file() else None)
                yield i, cell, targets[i], temperatures, params, previous

        start = 0
        if parallel:
            results = ordered_potential_map(
                self.potential, _volume_job, jobs(), resources
            )
            try:
                for i, (row, state) in enumerate(results):
                    if path(i) is not None:
                        atomic_dump_json(state, path(i))
                    yield row
            finally:
                results.close()
            start = len(structures) - 1
        for i in range(start, len(structures)):
            yield self._volume_sample(i, structures[i], targets[i], temperatures,
                                      path(i))
        if temporary:
            # Retain the final phonon checkpoint under its legacy name.
            final = load_checkpoint(path(start))
            if final is None:
                raise RuntimeError("Missing final QHA phonon checkpoint")
            atomic_dump_json(final, "checkpoint.json")
            for i in range(len(structures)):
                path(i).unlink()
            journal.rmdir()

    def run(self) -> QHAResult:
        """Executes full automated QHA computational workflow."""
        from canvas.core.execution import (
            reuse_force_workers,
            validate_execution_support,
        )

        resources = validate_execution_support(self.params, 'qha')
        # A cell at a different volume has a different force stencil.
        # Keep volume-local raw FC2 checkpoints. Rebuild thermodynamics
        # in grid order, always checking the native displacement identity.
        prefix = f"{self.output_prefix}_" if self.output_prefix else ""
        journal = Path(prefix + "qha_checkpoints")
        w = 80
        sep = "=" * w
        d_sep = "-" * w

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(f"{'QUASI-HARMONIC APPROXIMATION (QHA) MASTER ENGINE':^80}\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.write(f"  Sampled Volumes     : {self.num_volumes} volumetric knots\n")
        sys.stdout.write(f"  Volumetric Strain   : +/-{self.strain_range * 100.0:.2f} %\n")
        sys.stdout.write(f"  Analytical EOS Form : {self.eos_model.upper()} Formulation\n")
        sys.stdout.write(f"  Phonon Supercell    : {self.supercell_matrix}\n")
        sys.stdout.write(f"  Phonon BZ q-Mesh    : {self.qpoint_mesh}\n")
        sys.stdout.write(f"  Temperature Window  : {self.t_min:.1f} K -> {self.t_max:.1f} K (Step: {self.t_step:.1f} K)\n")
        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        target_volumes, raw_structures = self._generate_volume_grid()
        num_v = len(target_volumes)

        count = int(np.floor((self.t_max - self.t_min) / self.t_step + 1e-10)) + 1
        temperatures = self.t_min + self.t_step * np.arange(count, dtype=np.float64)
        num_t = len(temperatures)

        raw_v_actual: List[float] = []
        raw_e_cold: List[float] = []
        fv_surface = np.zeros((num_v, num_t), dtype=np.float64)
        cv_surface = np.zeros((num_v, num_t), dtype=np.float64)

        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.write(f" {'Step':^6} | {'Target V (Å³)':^16} | {'Actual V (Å³)':^16} | {'E_cold (eV)':^16} | {'Status':^12}\n")
        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.flush()

        with reuse_force_workers(self.potential):
            rows = self._volume_rows(
                raw_structures, target_volumes, temperatures, resources, journal
            )
            for v_idx, (v_act, e_cold, f_vib, cv) in enumerate(rows):
                # F(V,T) = E_cold(V) + F_vib(V,T), in eV per reference cell.
                raw_v_actual.append(v_act)
                raw_e_cold.append(e_cold)
                fv_surface[v_idx, :] = e_cold + f_vib
                cv_surface[v_idx, :] = cv
                status_str = "STABLE"
                sys.stdout.write(
                    f" {v_idx + 1:6d} | {target_volumes[v_idx]:16.4f} | {v_act:16.4f} | {e_cold:16.6f} | {status_str:^12}\n"
                )
                sys.stdout.flush()

        sys.stdout.write(f"{d_sep}\n\n")
        sys.stdout.flush()

        v_arr = np.array(raw_v_actual, dtype=np.float64)
        e_cold_arr = np.array(raw_e_cold, dtype=np.float64)

        # Assemble Free Energy Surface F(V, T)
        sys.stdout.write(">>> [QHAEngine] Assembling continuous Helmholtz free energy surface F(V, T)...\n")
        sys.stdout.flush()

        if (not np.all(np.isfinite(fv_surface))
                or not np.all(np.isfinite(cv_surface)) or np.any(cv_surface < 0)):
            raise ValueError("QHA free-energy or heat-capacity surface is invalid.")

        # Invert EOS to isolate V_0(T) and B_T(T)
        sys.stdout.write(">>> [QHAEngine] Inverting analytical EOS to determine V_0(T) and B_T(T)...\n")
        sys.stdout.flush()

        v0_t = np.zeros(num_t, dtype=np.float64)
        b_t = np.zeros(num_t, dtype=np.float64)
        f0_t = np.zeros(num_t, dtype=np.float64)
        cv_eq = np.zeros(num_t, dtype=np.float64)

        pressures = self.params["pressures_gpa"]
        fitted_isotherms = []
        needs_pressure_inversion = any(pressure != 0.0 for pressure in pressures)
        for t_idx, temp in enumerate(temperatures):
            f_isotherm = fv_surface[:, t_idx]
            fitted, e0_fit = _fit_isotherm(v_arr, f_isotherm, temp, self.eos_model)
            b0_fit, v0_fit = fitted["B0"], fitted["V0"]
            v0_t[t_idx], b_t[t_idx], f0_t[t_idx] = v0_fit, b0_fit, e0_fit
            cv_eq[t_idx] = np.interp(v0_fit, v_arr, cv_surface[:, t_idx])
            if needs_pressure_inversion:
                fitted["E0"] = e0_fit
                fitted_isotherms.append(EOSResult(
                    self.eos_model, e0_fit, v0_fit, b0_fit, fitted["B_prime"],
                    v_arr, f_isotherm, np.nan, np.nan, fitted, {},
                ))

        alpha_v, alpha_l, b_s, cp_eq, gamma_t = _thermal_derivatives(
            temperatures, v0_t, b_t, cv_eq,
        )

        result = QHAResult(
            temperatures=temperatures,
            v0_t=v0_t,
            alpha_v=alpha_v,
            alpha_l=alpha_l,
            b_t=b_t,
            b_s=b_s,
            cv=cv_eq,
            cp=cp_eq,
            gamma=gamma_t,
            helmholtz_f=f0_t,
            gibbs_g=f0_t.copy(),
            raw_volumes=v_arr,
            raw_e_cold=e_cold_arr,
            fv_surface=fv_surface,
            num_prim=int(self.struct.num_atoms),
            eos_model=self.eos_model,
        )

        result.volume_window = _window_check(result, cv_surface)
        alternative = "vinet" if result.eos_model == "bm3" else "bm3"
        result.eos_sensitivity = dict(
            _refit_check(result, cv_surface, alternative, slice(None)),
            reference=result.eos_model, alternative=alternative,
        )

        # Output paths without canvas_ prefix
        p = f"{self.output_prefix}_" if self.output_prefix else ""
        out_exp_dat = f"{p}qha_thermal_expansion.dat"
        out_prop_dat = f"{p}qha_thermo_properties.dat"
        out_fv_dat = f"{p}qha_fv_curves.dat"
        out_report_txt = self.params.get("output_report") or f"{p}qha_report.txt"
        out_summary_pdf = self.params.get("output_plot") or f"{p}qha_summary.pdf"

        if pressures:
            result.pressure_series = _pressure_series(
                result, pressures, fitted_isotherms, cv_surface,
            )
            pressure_file = f"{p}qha_pressure_temperature.csv"
            _write_pressure_table(result, pressure_file)
            print(f">>> [QHAEngine] Pressure-temperature table: {pressure_file}")
            unavailable = sum(
                np.count_nonzero(series["status"] != "ok")
                for series in result.pressure_series.values()
            )
            if unavailable:
                print(f">>> [QHAEngine] Pressure table has {unavailable} flagged rows.")

        # Standard file serializations
        result.save_thermal_expansion_dat(out_exp_dat)
        result.save_thermo_properties_dat(out_prop_dat)
        result.save_fv_curves_dat(out_fv_dat)

        # Emit 80-column diagnostic text report and mirror audit to terminal
        ref_anchors = self.params.get("ref_anchors", None)
        result.save_report_txt(out_report_txt, ref_anchors=ref_anchors, verbose=True)

        if self._auto_plot:
            result.plot_summary(out_summary_pdf)

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(f">>> [QHAEngine] Workflow completed successfully:\n")
        sys.stdout.write(f"    - Thermal Expansion Data : '{out_exp_dat}'\n")
        sys.stdout.write(f"    - Thermodynamic Moduli   : '{out_prop_dat}'\n")
        sys.stdout.write(f"    - Free Energy Grid       : '{out_fv_dat}'\n")
        sys.stdout.write(f"    - Diagnostic Text Report : '{out_report_txt}'\n")
        if self._auto_plot:
            sys.stdout.write("    - Property Figures: see individual saved paths above\n")
        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        return result


__all__ = ["QHAEngine", "QHAResult"]
