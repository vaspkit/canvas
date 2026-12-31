"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Comprehensive NEB Results Container:
   - Encapsulates path configurations, true potential forces, perpendicular physical
     forces (perp_forces), composite projected NEB forces (projected_forces), unit
     tangents, and potential energies across all N+2 images.
   - Evaluates forward/reverse activation barriers and net thermodynamic reaction energy.

2. Rigorous Convergence Force Auditing:
   - Exposes both `get_max_convergence_force_per_image()` (evaluating |F_perp| on
     regular images and |F_CI| on the climbing image, matching the exact ASE/CANVAS
     convergence criterion) and `get_max_projected_force_per_image()`.

3. Force-Vector Enriched ExtXYZ Trajectory & VASP 5 TS Serialization:
   - Exports positions `pos:R:3` and active physical force vectors `forces:R:3` to
     standard Extended XYZ format for vector-glyph visualization in OVITO/VESTA.
   - Provides native VASP 5 POSCAR export (`save_transition_state_poscar`) with
     contiguous species grouping and Selective Dynamics flags.

4. Standardized Six-Pack API Aliases:
   - Supports `save_dat` / `save_data`, `save_report` / `save_report_txt`,
     `save_trajectory`, and `plot`.

Mathematical & Physical Formulations:
=====================================
1. Forward / Reverse Activation Barriers:
   E_a^f = max_{k}(E_k) - E_0
   E_a^r = max_{k}(E_k) - E_{N+1}
2. Physical Convergence Force Metric:
   f_conv(k) = max_i || F_{k, i}^CI ||_2     if k == climbing_index and climbing_active
   f_conv(k) = max_i || F_{k, i}^perp ||_2   otherwise
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.core.structure import Structure


def format_kj(energy_ev):
    """Preserve the customary precision except for sub-centikJ energies."""
    value = energy_ev * 96.485
    return f"{value:.5e}" if 0 < abs(value) < 0.01 else f"{value:.2f}"


def format_observable(value, width, decimals):
    """Keep micro-eV barriers and small force residuals visible in fixed columns."""
    if 0 < abs(value) < 1.0e-4:
        return f"{value:{width}.{decimals}e}"
    return f"{value:{width}.{decimals}f}"


@dataclass
class NEBResult:
    """
    Standard data container encapsulating physical observables, force decompositions,
    and discretized minimum energy path (MEP) trajectories.
    """

    path_structures: List[Structure]
    reaction_coordinates: np.ndarray
    energies: np.ndarray
    projected_forces: List[np.ndarray]
    true_forces: List[np.ndarray] = field(default_factory=list)
    perp_forces: List[np.ndarray] = field(default_factory=list)
    tangents: List[np.ndarray] = field(default_factory=list)
    climbing_index: int = -1
    climbing_active: bool = True
    forward_barrier: float = 0.0
    reverse_barrier: float = 0.0
    reaction_energy: float = 0.0
    fmax: float = 0.03
    is_converged: bool = False

    enthalpies: Optional[np.ndarray] = None
    stresses: Optional[np.ndarray] = None
    volumes: Optional[np.ndarray] = None
    cell_residuals: Optional[np.ndarray] = None
    cell_residual_unit: Optional[str] = None
    cell_tolerance: Optional[float] = None
    target_pressure: float = 0.0
    enthalpy_slopes: Optional[np.ndarray] = None
    preparation: Optional[Dict[str, Any]] = field(default=None, init=False)
    saddle_check: Optional[Dict[str, Any]] = field(default=None, init=False)

    insertions: Optional[List[dict]] = field(default=None, init=False)
    saddle_candidates: Optional[List[dict]] = field(default=None, init=False)

    multi_ci: Optional[dict] = field(default=None, init=False)

    def sample_kmc(self, state, temperature, rng):
        """Sample (next basin image index, waiting time in s) on this path."""
        from .multici import sample_path

        return sample_path(self.multi_ci, state, temperature, rng)

    def find_saddles(self, prominence=0.0):
        """Return discrete peaks and adjacent basin barriers in eV per cell."""
        from .autoneb import candidates

        return candidates(self, prominence)

    @property
    def forward_enthalpy_barrier(self):
        if self.enthalpies is not None:
            return float(max(self.enthalpies) - self.enthalpies[0])

    @property
    def reverse_enthalpy_barrier(self):
        if self.enthalpies is not None:
            return float(max(self.enthalpies) - self.enthalpies[-1])

    def __post_init__(self) -> None:
        """Ensures climbing_index points to the peak intermediate image if unset."""
        if self.climbing_index < 1 or self.climbing_index >= len(self.energies) - 1:
            if len(self.energies) >= 3:
                self.climbing_index = int(np.argmax(self.energies[1:-1])) + 1
            else:
                self.climbing_index = 0

    @property
    def num_images(self) -> int:
        """Total number of images in the chain (including IS and FS endpoints)."""
        return len(self.path_structures)

    @property
    def transition_state(self) -> Structure:
        """Returns the Structure corresponding to the highest-energy saddle point image."""
        return self.path_structures[self.climbing_index]

    @property
    def relative_energies(self) -> np.ndarray:
        """Potential energies relative to the initial state (IS, Image #0) in eV."""
        return self.energies - self.energies[0]

    def get_max_projected_force_per_image(self) -> List[float]:
        """
        Calculates the maximum composite projected force norm ||F_NEB||_2
        (including parallel spring forces) for each image [0, ..., N+1].
        """
        max_f_list = [0.0]
        for k_sub, f_proj in enumerate(self.projected_forces):
            struct_k = self.path_structures[k_sub + 1]
            f_arr = np.asarray(f_proj, dtype=np.float64)
            if struct_k.selective_mask is not None:
                f_arr = np.where(struct_k.selective_mask, f_arr, 0.0)
            norms = np.linalg.norm(f_arr, axis=1)
            max_f_list.append(float(np.max(norms)) if len(norms) > 0 else 0.0)
        max_f_list.append(0.0)
        return max_f_list

    def get_max_convergence_force_per_image(self) -> List[float]:
        """
        Calculates the true physical convergence force norm per image [0, ..., N+1]:
        - For the active climbing image (CI): max_i ||F_{CI, i}^NEB||_2
        - For regular intermediate images   : max_i ||F_{k, i}^perp||_2
        Falls back to projected_forces if perp_forces is not populated.
        """
        # Split springs must equilibrate even on a straight fixed-cell band.
        if self.enthalpies is not None or self.saddle_candidates is not None:
            return self.get_max_projected_force_per_image()
        if not self.perp_forces or len(self.perp_forces) != len(self.projected_forces):
            return self.get_max_projected_force_per_image()

        max_conv_list = [0.0]
        for k_sub in range(len(self.projected_forces)):
            k_img = k_sub + 1
            struct_k = self.path_structures[k_img]
            if self.climbing_active and (k_img == self.climbing_index):
                f_arr = np.asarray(self.projected_forces[k_sub], dtype=np.float64)
            else:
                f_arr = np.asarray(self.perp_forces[k_sub], dtype=np.float64)

            if struct_k.selective_mask is not None:
                f_arr = np.where(struct_k.selective_mask, f_arr, 0.0)
            norms = np.linalg.norm(f_arr, axis=1)
            max_conv_list.append(float(np.max(norms)) if len(norms) > 0 else 0.0)
        max_conv_list.append(0.0)
        return max_conv_list

    def save_dat(self, filename: Union[str, Path] = "neb_mep.dat") -> None:
        """
        Serializes the discrete MEP numerical profile into an ASCII data table,
        reporting both physical convergence forces (MaxF_perp) and total projected forces.
        """
        out_path = Path(filename).expanduser().resolve()
        conv_forces = self.get_max_convergence_force_per_image()
        proj_forces = self.get_max_projected_force_per_image()
        force_label = "MaxF_perp" if self.saddle_candidates is None else "MaxF_conv"

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# ==========================================================================================\n")
            f.write(f"# CANVAS Minimum Energy Path Profile: {out_path.stem}\n")
            f.write(f"# Forward Barrier  E_a^f : {format_observable(self.forward_barrier, 14, 6)} eV\n")
            f.write(f"# Reverse Barrier  E_a^r : {format_observable(self.reverse_barrier, 14, 6)} eV\n")
            f.write(f"# Reaction Energy  dE    : {format_observable(self.reaction_energy, 14, 6)} eV\n")
            f.write(f"# Climbing Image   Index : #{self.climbing_index}\n")
            f.write(f"# Convergence      Status: {'CONVERGED' if self.is_converged else 'UNCONVERGED'}\n")
            f.write("# ==========================================================================================\n")
            f.write(
                f"# {'Image':>5}  {'RxnCoord (A)':>14}  {'Energy (eV)':>16}  "
                f"{'Delta_E (eV)':>14}  {(force_label + ' (eV/A)'):>18}  {'MaxF_proj (eV/A)':>18}\n"
            )

            for k in range(self.num_images):
                s_k = float(self.reaction_coordinates[k])
                e_k = float(self.energies[k])
                de_k = float(self.relative_energies[k])
                fc_k = float(conv_forces[k])
                fp_k = float(proj_forces[k])
                f.write(
                    f"  {k:5d}  {s_k:14.6f}  {e_k:16.6f}  "
                    f"{format_observable(de_k, 14, 6)}  {format_observable(fc_k, 18, 6)}  {format_observable(fp_k, 18, 6)}\n"
                )

        print(f">>> [NEBResult] MEP profile table serialized to: '{out_path}'")

    # Standard six-pack alias
    save_data = save_dat

    def save_report_txt(self, filename: Union[str, Path] = "NEB_report.txt") -> None:
        """Generates an 80-column formatted diagnostic and energetic summary report."""
        out_path = Path(filename).expanduser().resolve()
        sep = "=" * 80
        sub_sep = "-" * 80
        conv_forces = self.get_max_convergence_force_per_image()

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{sep}\n")
            f.write(f"{'CANVAS NUDGED ELASTIC BAND DIAGNOSTIC REPORT':^80}\n")
            f.write(f"{sep}\n")
            f.write(f"  Convergence Status       : {'CONVERGED' if self.is_converged else 'FAILED / UNCONVERGED'}\n")
            f.write(f"  Force Tolerance (fmax)   : {self.fmax:.6g} eV/Å\n")
            f.write(f"  Total Images in Chain    : {self.num_images} (Intermediate: {self.num_images - 2})\n")
            f.write(f"  Climbing Image (TS)      : #{self.climbing_index}\n")
            f.write(f"{sub_sep}\n")
            f.write(f"{'THERMODYNAMIC & KINETIC ENERGETICS':^80}\n")
            f.write(f"{sub_sep}\n")
            if self.preparation:
                for key, value in self.preparation.items():
                    f.write(f"  {key}: {value}\n")
            if self.insertions is not None:
                f.write(f"  AutoNEB insertions: {len(self.insertions)}\n")
            if self.multi_ci is not None:
                f.write(f"  Multi-CI: {self.multi_ci['status']}\n")
            if self.saddle_candidates:
                for peak in self.saddle_candidates:
                    f.write(f"  Peak #{peak['image']} ({peak['status']}) "
                            f"forward {peak['forward_eV']:.8g} eV, "
                            f"reverse {peak['reverse_eV']:.8g} eV\n")
                    if "rate_status" in peak:
                        f.write(f"    HTST: {peak['rate_status']}\n")
                    for row in peak.get("rates", []):
                        f.write(f"    {row['temperature_K']:g} K   "
                                f"k+ {row['forward_s_inv']} s^-1   "
                                f"k- {row['reverse_s_inv']} s^-1\n")
            if self.saddle_check:
                f.write(f"  Joint curvature check: {self.saddle_check['status']}\n")
            if self.enthalpies is not None:
                f.write(f"  SSNEB pressure (GPa)     : {self.target_pressure:g}\n")
                f.write(f"  Forward ΔH (eV)          : {self.forward_enthalpy_barrier:.9f}\n")
                f.write(f"  Reverse ΔH (eV)          : {self.reverse_enthalpy_barrier:.9f}\n")
                f.write(f"  Max cell residual        : {max(self.cell_residuals):.6g}"
                        f" {self.cell_residual_unit} (tol {self.cell_tolerance:g})\n")
            f.write(f"  Initial State Energy     : {self.energies[0]:14.6f} eV\n")
            f.write(f"  Final State Energy       : {self.energies[-1]:14.6f} eV\n")
            f.write(f"  Transition State Energy  : {self.energies[self.climbing_index]:14.6f} eV\n")
            f.write(f"  Forward Barrier (E_a^f)  : {format_observable(self.forward_barrier, 14, 6)} eV ({format_kj(self.forward_barrier)} kJ/mol)\n")
            f.write(f"  Reverse Barrier (E_a^r)  : {format_observable(self.reverse_barrier, 14, 6)} eV ({format_kj(self.reverse_barrier)} kJ/mol)\n")
            f.write(f"  Reaction Energy (dE_rxn) : {format_observable(self.reaction_energy, 14, 6)} eV ({format_kj(self.reaction_energy)} kJ/mol)\n")
            f.write(f"{sub_sep}\n")
            label = "Max |F_perp|" if self.saddle_candidates is None else "Max |F_conv|"
            f.write(f"{'DISCRETIZED PATH CONFIGURATIONS':^80}\n")
            f.write(f"{sub_sep}\n")
            f.write(
                f" {'Img':>4} | {'RxnCoord (Å)':^14} | {'Energy (eV)':^16} | "
                f"{'Delta E (eV)':^14} | {(label + ' (eV/Å)'):^20}\n"
            )
            f.write(f"{sub_sep}\n")

            for k in range(self.num_images):
                role = ""
                if k == 0:
                    role = " (IS)"
                elif k == self.num_images - 1:
                    role = " (FS)"
                elif k == self.climbing_index:
                    role = " (TS)"

                s_k = float(self.reaction_coordinates[k])
                e_k = float(self.energies[k])
                de_k = float(self.relative_energies[k])
                f_k = float(conv_forces[k])
                f.write(
                    f" {k:4d} | {s_k:14.5f} | {e_k:16.5f} | "
                    f"{format_observable(de_k, 14, 5)} | {format_observable(f_k, 15, 5)}{role:<5}\n"
                )

            f.write(f"{sep}\n")

        print(f">>> [NEBResult] Diagnostic report saved to: '{out_path}'")

    # Standard six-pack alias
    save_report = save_report_txt

    def save_transition_state_poscar(
        self,
        filename: Union[str, Path] = "neb_POSCAR_TS.vasp",
    ) -> Optional[Path]:
        """
        Writes the identified Transition State (TS) structure to a VASP 5 POSCAR
        file with contiguous element grouping and Selective Dynamics flags.
        """
        ts_st = self.transition_state
        out_path = Path(filename).expanduser().resolve()

        if hasattr(ts_st, "save_poscar"):
            ts_st.save_poscar(str(out_path))
            print(f">>> [NEBResult] Transition State POSCAR saved to: '{out_path}'")
            return out_path
        if hasattr(ts_st, "to_file"):
            ts_st.to_file(str(out_path), fmt="vasp")
            print(f">>> [NEBResult] Transition State POSCAR saved to: '{out_path}'")
            return out_path

        # Fallback standard VASP 5 writer with contiguous species grouping
        unique_species: List[str] = []
        species_groups: List[List[int]] = []
        for idx, el in enumerate(ts_st.elements):
            if el not in unique_species:
                unique_species.append(el)
                species_groups.append([idx])
            else:
                species_groups[unique_species.index(el)].append(idx)

        ordered_indices = [i for grp in species_groups for i in grp]
        counts = [len(grp) for grp in species_groups]

        lines = [
            f"NEB Transition State (Image #{self.climbing_index}, Ea_f = {self.forward_barrier:.4f} eV)",
            "1.000000000000",
        ]
        for row in ts_st.lattice:
            lines.append(f"  {row[0]:20.14f}  {row[1]:20.14f}  {row[2]:20.14f}")

        lines.append("  " + "  ".join(unique_species))
        lines.append("  " + "  ".join(str(c) for c in counts))

        has_sel = ts_st.selective_mask is not None
        if has_sel:
            lines.append("Selective dynamics")
        lines.append("Direct")

        frac = np.mod(ts_st.frac_coords, 1.0)
        for idx in ordered_indices:
            fc = frac[idx]
            el = ts_st.elements[idx]
            if has_sel and ts_st.selective_mask is not None:
                m = ts_st.selective_mask[idx]
                flags = f"{'T' if m[0] else 'F'} {'T' if m[1] else 'F'} {'T' if m[2] else 'F'}"
                lines.append(
                    f"  {fc[0]:18.14f}  {fc[1]:18.14f}  {fc[2]:18.14f}   {flags}   ! {el}"
                )
            else:
                lines.append(
                    f"  {fc[0]:18.14f}  {fc[1]:18.14f}  {fc[2]:18.14f}   ! {el}"
                )

        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f">>> [NEBResult] Transition State POSCAR saved to: '{out_path}'")
        return out_path

    def save_trajectory(self, filename: Union[str, Path] = "NEB_trajectory.extxyz") -> None:
        """
        Exports the entire MEP path sequence with embedded active atomic forces into
        an Extended XYZ movie compatible with OVITO, VESTA, and ASE GUI.
        """
        out_path = Path(filename).expanduser().resolve()
        has_true_f = len(self.true_forces) == self.num_images

        with open(out_path, "w", encoding="utf-8") as f:
            for k, struct in enumerate(self.path_structures):
                n_atoms = struct.num_atoms
                lat_str = " ".join(f"{x:.8f}" for row in struct.lattice for x in row)
                e_val = float(self.energies[k])
                s_val = float(self.reaction_coordinates[k])

                header = (
                    f'Lattice="{lat_str}" '
                    f'Properties=species:S:1:pos:R:3:forces:R:3 '
                    f'energy={e_val:.8f} '
                    f'rxn_coord={s_val:.6f} '
                    f'image_idx={k} '
                    f'pbc="{" ".join("T" if flag else "F" for flag in struct.pbc)}"'
                )
                f.write(f"{n_atoms}\n")
                f.write(f"{header}\n")

                coords = struct.cartesian_coords
                elements = struct.elements
                forces = (
                    np.asarray(self.true_forces[k], dtype=np.float64).copy()
                    if has_true_f
                    else np.zeros_like(coords)
                )
                if struct.selective_mask is not None:
                    forces = np.where(struct.selective_mask, forces, 0.0)

                for el, pos, f_vec in zip(elements, coords, forces):
                    f.write(
                        f"{el:<4} {pos[0]:15.8f} {pos[1]:15.8f} {pos[2]:15.8f} "
                        f"{f_vec[0]:15.8f} {f_vec[1]:15.8f} {f_vec[2]:15.8f}\n"
                    )

        print(f">>> [NEBResult] Animation trajectory exported to: '{out_path}'")

    def plot(self, filename: Union[str, Path] = "neb_mep.pdf", **kwargs: Any) -> None:
        """Standard uniform visualization entrypoint delegating to NEBPlotter."""
        from canvas.neb.plotter import NEBPlotter

        plotter = NEBPlotter(self)
        plotter.plot_mep(filename=filename, **kwargs)


__all__ = ["NEBResult"]