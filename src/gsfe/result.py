"""GSFE results, consistent derivatives, and scientific data serialization.

The legacy gamma_usf and max_static_friction names are retained for API
compatibility. A surface maximum is not a certified saddle barrier, and a local
stress-norm maximum is not a direction-independent depinning threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.core.structure import Structure
from canvas.gsfe.stress import compute_shear_stress_field

# Physical unit conversion factors
EV_PER_ANG2_TO_MJ_PER_M2: float = 16021.76634  # 1 eV/Angstrom^2 = 16021.76634 mJ/m^2
EV_PER_ANG2_TO_MEV_PER_ANG2: float = 1000.0     # 1 eV/Angstrom^2 = 1000 meV/Angstrom^2
EV_PER_ANG3_TO_GPA: float = 160.2176634        # 1 eV/Angstrom^3 = 160.21766208 GPa
MJ_PER_M2_ANG_TO_GPA: float = 0.01              # 1 mJ / (m^2 * Angstrom) = 0.01 GPa


@dataclass
class GSFEResult:
    """
    Standard data contract encapsulating evaluated stacking fault energetics,
    2D continuous gamma-surfaces, 1D slip line pathways, theoretical restoring
    stress fields, interlayer breathing corrugations, and ground-state minima.
    """

    calc_mode: str
    disp_fractional: np.ndarray
    disp_cartesian: np.ndarray
    energies: np.ndarray
    e0: float
    slip_area: float
    normal_axis: int
    slip_axes: Tuple[int, int]
    mobile_indices: np.ndarray
    fixed_indices: np.ndarray
    relax_mode: str
    grid_shape: Optional[Tuple[int, int]] = None
    structures: List[Structure] = field(default_factory=list)
    corrugation_dz: Optional[np.ndarray] = None
    shear_stress_x: Optional[np.ndarray] = None
    shear_stress_y: Optional[np.ndarray] = None
    shear_stress_mag: Optional[np.ndarray] = None
    max_static_friction: float = 0.0

    # -------------------------------------------------------------------------
    # 2D FFT Spectral Resampling & Ground-State Extensions (SlidingKit)
    # -------------------------------------------------------------------------
    interp_grid_shape: Optional[Tuple[int, int]] = None
    interp_disp_fractional: Optional[np.ndarray] = None
    interp_disp_cartesian: Optional[np.ndarray] = None
    interp_gamma: Optional[np.ndarray] = None
    interp_gamma_unclipped: Optional[np.ndarray] = None
    interp_corrugation_dz: Optional[np.ndarray] = None
    ground_state_structure: Optional[Structure] = None
    ground_state_shift: Optional[np.ndarray] = None
    ground_state_energy: Optional[float] = None
    min_stacking_label: Optional[str] = None
    polarization_pc_m: Optional[np.ndarray] = None

    def __post_init__(self):
        """Validate the energy/geometry contract without changing public fields."""
        self.energies = np.asarray(self.energies, dtype=float)
        self.disp_fractional = np.asarray(self.disp_fractional, dtype=float)
        self.disp_cartesian = np.asarray(self.disp_cartesian, dtype=float)
        count = len(self.energies)
        if (self.energies.ndim != 1 or count < 2
                or self.disp_fractional.shape != (count, 2)
                or self.disp_cartesian.shape != (count, 2)
                or not np.isfinite(self.energies).all()
                or not np.isfinite(self.disp_fractional).all()
                or not np.isfinite(self.disp_cartesian).all()
                or not np.isfinite(self.e0)
                or not np.isfinite(self.slip_area) or self.slip_area <= 0):
            raise ValueError('Invalid GSFE energy, area, or displacement arrays')
        if self.calc_mode not in ('grid', 'path'):
            raise ValueError('calc_mode must be grid or path')
        if self.calc_mode == 'grid':
            if (self.grid_shape is None or len(self.grid_shape) != 2
                    or min(self.grid_shape) < 3
                    or np.prod(self.grid_shape) != count):
                raise ValueError('grid_shape must match a grid of at least 3 x 3')
        if self.structures and len(self.structures) != count:
            raise ValueError('Structure snapshots must match sampled energies')

    def sample_polarization(self, potential, path):
        """Sample the same final snapshots as GSFE, including resumed states."""
        from canvas.io.json_files import atomic_write
        from canvas.polarization import normalize_dipole

        if self.grid_shape is None or not self.structures:
            raise ValueError("Sheet polarization needs the complete GSFE grid")
        vectors = []
        for i, struct in enumerate(self.structures):
            if struct.pbc[self.normal_axis] or not all(
                struct.pbc[j] for j in self.slip_axes
            ):
                raise ValueError("Expected two periodic slip axes and an open normal")
            response = potential.electric_response(struct, tensors=False)
            if not np.isclose(
                response["energy_ev"], self.energies[i], rtol=0, atol=1e-9
            ):
                raise ValueError(f"GSFE and field energy differ at grid index {i}")
            vectors.append(normalize_dipole(struct, response["dipole_e_a"]) * 1e12)
        values = np.asarray(vectors)
        if values.shape != (len(self.energies), 3):
            raise ValueError("Expected one Cartesian polarization vector per shift")
        atomic_write(path, {
            "grid_shape": list(self.grid_shape),
            "normal_axis": "xyz"[self.normal_axis],
            "slip_axes": ["xyz"[i] for i in self.slip_axes],
            "area_a2": self.slip_area,
            "field_v_a": list(potential.electric_field),
            "relax_mode": self.relax_mode,
            "shift_fractional": self.disp_fractional.tolist(),
            "shift_cartesian_a": self.disp_cartesian.tolist(),
            "energy_ev": self.energies.tolist(),
            "gamma_mj_m2": self.gamma_mj_per_m2.tolist(),
            "polarization_pc_m": values.tolist(),
            "delta_p_pc_m": (values - values[0]).tolist(),
        })
        self.polarization_pc_m = values

    @property
    def gamma_ev_per_ang2(self) -> np.ndarray:
        """
        Evaluates planar stacking fault energy in eV/Å² relative to baseline e0.
        """
        return (self.energies - self.e0) / self.slip_area

    @property
    def gamma_mj_per_m2(self) -> np.ndarray:
        """
        Evaluates planar stacking fault energy in mJ/m² relative to baseline e0.
        """
        return self.gamma_ev_per_ang2 * EV_PER_ANG2_TO_MJ_PER_M2

    @property
    def gamma_mev_per_ang2(self) -> np.ndarray:
        """
        Evaluates planar stacking fault energy in meV/Å² relative to baseline e0.
        """
        return self.gamma_ev_per_ang2 * EV_PER_ANG2_TO_MEV_PER_ANG2

    @property
    def gamma_usf(self) -> Tuple[float, np.ndarray]:
        """
        Return the maximum represented energy above e0 and its coordinates.

        The historical property name is retained for compatibility. On a 2D
        surface this global maximum is not a certified path saddle or USF.
        A path maximum is conditional on the chosen path and energy reference.

        Returns
        -------
        Tuple[float, np.ndarray]
            - Barrier peak energy in mJ/m².
            - Fractional coordinates (u1, u2) of the saddle/barrier peak.
        """
        if self.interp_gamma is not None and len(self.interp_gamma) > 0:
            g_vals = np.asarray(self.interp_gamma, dtype=float).ravel()
            coordinates = np.asarray(self.interp_disp_fractional, dtype=float)
            if (
                coordinates.shape != (len(g_vals), 2)
                or not np.isfinite(g_vals).all()
                or not np.isfinite(coordinates).all()
            ):
                raise ValueError('Invalid interpolated surface or coordinates')
            max_idx = int(np.argmax(g_vals))
            return float(g_vals[max_idx]), coordinates[max_idx]

        g_vals = self.gamma_mj_per_m2
        if len(g_vals) == 0:
            return 0.0, np.zeros(2)
        max_idx = int(np.argmax(g_vals))
        return float(g_vals[max_idx]), self.disp_fractional[max_idx]

    @property
    def gamma_surface_2d(self) -> Optional[np.ndarray]:
        """
        Reshapes 1D energy array into a 2D scalar grid (N1, N2) in mJ/m² if calc_mode == 'grid'.
        """
        if self.calc_mode != "grid" or self.grid_shape is None:
            return None
        return self.gamma_mj_per_m2.reshape(self.grid_shape)

    @property
    def gamma_surface_interp_2d(self) -> Optional[np.ndarray]:
        """
        Returns the 2D dense Fourier-interpolated gamma-surface (N_interp1, N_interp2) in mJ/m².
        """
        if self.interp_gamma is not None and self.interp_grid_shape is not None:
            return self.interp_gamma.reshape(self.interp_grid_shape)
        return self.gamma_surface_2d

    def _slip_lattice_2d(self) -> np.ndarray:
        """Recover the row-wise Angstrom basis from r = u @ lattice."""
        lattice, _, rank, _ = np.linalg.lstsq(
            self.disp_fractional, self.disp_cartesian, rcond=None,
        )
        if rank != 2 or not np.allclose(
            self.disp_fractional @ lattice, self.disp_cartesian,
            rtol=1e-9, atol=1e-10,
        ):
            raise ValueError('Displacements do not define one in-plane lattice')
        return lattice

    def compute_shear_stress(self) -> Tuple[np.ndarray, float]:
        """
        Evaluates the theoretical restoring shear stress vector field:
            tau(r) = - grad_r gamma(r)
        Returns precomputed non-orthogonal metric tensor fields if available;
        otherwise differentiates the periodic surface or the cumulative path arc.
        A path scan cannot determine the unmeasured normal-to-path component.

        Returns
        -------
        Tuple[np.ndarray, float]
            - tau_vecs : Cartesian shear stress vectors of shape (N, 2) in GPa.
            - tau_crit : Maximum represented local stress norm in GPa, not a depinning threshold.
        """
        count = len(self.energies)
        if self.shear_stress_x is not None and self.shear_stress_y is not None:
            x = np.asarray(self.shear_stress_x, dtype=float).ravel()
            y = np.asarray(self.shear_stress_y, dtype=float).ravel()
            if x.size != count or y.size != count:
                raise ValueError('Precomputed shear stress size does not match energies')
            vectors = np.column_stack([x, y])
        elif self.calc_mode == 'grid':
            # Reconstruct the exact row basis from r = u @ lattice. This also
            # works for a serialized result without Structure snapshots.
            lattice = self._slip_lattice_2d()
            x, y, _, _ = compute_shear_stress_field(
                self.gamma_mj_per_m2.reshape(self.grid_shape), lattice,
                method='fft_gradient',
            )
            vectors = np.column_stack([x.ravel(), y.ravel()])
        else:
            # A one-dimensional scan determines only the tangential stress.
            positions = self.disp_cartesian
            lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            if np.any(lengths <= 1e-12):
                raise ValueError('Consecutive path points must be distinct')
            distance = np.r_[0., np.cumsum(lengths)]
            order = 2 if count >= 3 else 1
            derivative = np.gradient(self.gamma_mj_per_m2, distance, edge_order=order)
            tangent = np.gradient(positions, distance, axis=0, edge_order=order)
            tangent_length = np.linalg.norm(tangent, axis=1)
            if np.any(tangent_length <= 1e-12):
                raise ValueError('Path has an undefined tangent at a reversal')
            tangent /= tangent_length[:, None]
            vectors = -derivative[:, None] * tangent * MJ_PER_M2_ANG_TO_GPA
        if not np.isfinite(vectors).all():
            raise ValueError('Nonfinite GSFE shear stresses')
        maximum = float(np.linalg.norm(vectors, axis=1).max())
        return vectors, maximum

    def save_ground_state_poscar(
        self,
        filename: Union[str, Path] = "POSCAR_ground_state.vasp",
    ) -> Path:
        """
        Exports the lowest sampled relaxed stacking configuration into a
        standard VASP 5 POSCAR format, with atoms rigorously grouped by chemical species.

        Parameters
        ----------
        filename : Union[str, Path], default="POSCAR_ground_state.vasp"
            Target output path for the exported ground state structure.

        Returns
        -------
        Path
            Resolved absolute path of the written POSCAR file.
        """
        out_path = Path(filename).expanduser().resolve()
        target_st = self.ground_state_structure

        if target_st is None:
            if self.structures:
                min_idx = int(np.argmin(self.energies))
                target_st = self.structures[min_idx]
            else:
                raise RuntimeError(
                    (
                        '[GSFEResult] No structural snapshots available to export '
                        'ground-state POSCAR.'
                    )
                )

        lattice = target_st.lattice
        elements = target_st.elements
        frac_coords = target_st.frac_coords.copy()
        frac_coords[:, np.asarray(target_st.pbc, dtype=bool)] %= 1.0
        total_atoms = target_st.num_atoms

        # Group atoms by chemical species conforming to VASP POSCAR conventions
        unique_species: List[str] = []
        for el in elements:
            if el not in unique_species:
                unique_species.append(el)

        grouped_indices: List[int] = []
        species_counts: List[int] = []
        for sp in unique_species:
            sp_idx = [i for i, el in enumerate(elements) if el == sp]
            grouped_indices.extend(sp_idx)
            species_counts.append(len(sp_idx))

        ordered_coords = frac_coords[grouped_indices]
        shift_info = (
            (
                'Shift: ('
                f'{self.ground_state_shift[0]:.4f}'
                ', '
                f'{self.ground_state_shift[1]:.4f}'
                ')'
            )
            if self.ground_state_shift is not None
            else "Ground State"
        )
        label_info = (
            ' | Phase: '
            f'{self.min_stacking_label}'
        ) if self.min_stacking_label else ""
        comment = (
            f"CANVAS Ground State | {shift_info}{label_info} | "
            f"E = {self.e0:.6f} eV"
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"{comment}\n")
            f_out.write("1.0\n")
            for vec in lattice:
                f_out.write(f"  {vec[0]:21.16f}  {vec[1]:21.16f}  {vec[2]:21.16f}\n")
            f_out.write("  " + "  ".join(unique_species) + "\n")
            f_out.write("  " + "  ".join(str(c) for c in species_counts) + "\n")

            if target_st.selective_mask is not None:
                f_out.write("Selective dynamics\n")

            f_out.write("Direct\n")
            for i_atom, idx in enumerate(grouped_indices):
                fx, fy, fz = ordered_coords[i_atom]
                coord_str = f"  {fx:19.16f}  {fy:19.16f}  {fz:19.16f}"
                if target_st.selective_mask is not None:
                    flags = target_st.selective_mask[idx]
                    f_str = " ".join("T" if b else "F" for b in flags)
                    coord_str += f"   {f_str}"
                f_out.write(coord_str + "\n")

        print(f">>> [GSFEResult] Ground-state structure exported to: '{out_path}'")
        return out_path

    def save_data(self, filename: Union[str, Path] = "gsfe_grid.grd") -> None:
        """
        Exports stacking fault energies, breathing corrugations, and restoring shear stresses.
        When calc_mode == 'grid', serializes into a standard CANVAS 2D grid structure (.grd)
        with explicit lattice basis vectors, dimensionality, and field descriptions.

        Parameters
        ----------
        filename : Union[str, Path], default="gsfe_grid.grd"
            Destination file path.
        """
        out_path = Path(filename).expanduser().resolve()
        tau_vecs, _ = self.compute_shear_stress()
        tau_x = tau_vecs[:, 0]
        tau_y = tau_vecs[:, 1]
        tau_mag = np.linalg.norm(tau_vecs, axis=1)

        dz_col = (
            self.corrugation_dz
            if self.corrugation_dz is not None
            else np.zeros(len(self.energies))
        )

        # ---------------------------------------------------------------------
        # Mode 1: 2D Grid Mode (.grd Schema)
        # ---------------------------------------------------------------------
        if self.calc_mode == "grid" and self.grid_shape is not None:
            n1, n2 = self.grid_shape
            ref_struct = self.structures[0] if self.structures else None
            if ref_struct is not None:
                lat = ref_struct.lattice
                a1 = lat[self.slip_axes[0]]
                a2 = lat[self.slip_axes[1]]
                a3 = lat[self.normal_axis]
            else:
                # The unmeasured normal is a unit embedding; recover the
                # physical in-plane metric from the supplied displacements.
                basis = self._slip_lattice_2d()
                vectors = np.zeros((3, 3), dtype=float)
                vectors[:2, list(self.slip_axes)] = basis
                vectors[2, self.normal_axis] = 1.0
                a1, a2, a3 = vectors

            lines = [
                "#CANVAS 2D GRID DATA (GSFE, INTERLAYER CORRUGATION & SHEAR STRESS)",
                "#Representation: Real-Space (Unit: Angstrom)",
                f"#BASIS_V1:   {a1[0]:14.8f} {a1[1]:14.8f} {a1[2]:14.8f}",
                f"#BASIS_V2:   {a2[0]:14.8f} {a2[1]:14.8f} {a2[2]:14.8f}",
                f"#BASIS_V3:   {a3[0]:14.8f} {a3[1]:14.8f} {a3[2]:14.8f}",
                f"#Dimensions: nx = {n1:6d}, ny = {n2:6d}",
                (
                    '#Properties: coord:2:Angstrom, u_frac:2:dimensionless, '
                    'energy:1:eV, gamma:1:mJ/m^2, dz:1:Angstrom, tau_x:1:GPa, '
                    'tau_y:1:GPa, tau_mag:1:GPa'
                ),
                (
                    '#Python_load: data = np.loadtxt("'
                    f'{out_path.name}'
                    '"); gamma = data[:, 5].reshape('
                    f'{n1}'
                    ', '
                    f'{n2}'
                    '); tau_mag = data[:, 9].reshape('
                    f'{n1}'
                    ', '
                    f'{n2}'
                    ')'
                ),
                (
                    '#          X           Y        u1        u2        Energy(eV)'
                    '      gamma(mJ/m2)       dz(Angst)      tau_x(GPa)      '
                    'tau_y(GPa)    tau_mag(GPa)'
                ),
            ]

            for i in range(len(self.energies)):
                row_str = (
                    f"{self.disp_cartesian[i, 0]:12.4E}{self.disp_cartesian[i, 1]:12.4E}"
                    f"{self.disp_fractional[i, 0]:10.4f}{self.disp_fractional[i, 1]:10.4f}"
                    f"{self.energies[i]:18.6f}{self.gamma_mj_per_m2[i]:18.4f}"
                    f"{dz_col[i]:16.4f}"
                    f"{tau_x[i]:16.4E}{tau_y[i]:16.4E}{tau_mag[i]:16.4E}"
                )
                lines.append(row_str)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f">>> [GSFEResult] Standard 2D GSFE grid saved to: '{out_path}'")
            return

        # ---------------------------------------------------------------------
        # Mode 2: 1D Path Mode (Standard Columnar Curve Table)
        # ---------------------------------------------------------------------
        arc = np.r_[0., np.cumsum(np.linalg.norm(
            np.diff(self.disp_cartesian, axis=0), axis=1,
        ))]
        tangent = np.gradient(self.disp_cartesian, arc, axis=0,
                              edge_order=2 if len(arc) >= 3 else 1)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        tau_tangent = np.sum(tau_vecs * tangent, axis=1)
        data = np.column_stack([
            self.disp_fractional[:, 0],
            self.disp_fractional[:, 1],
            self.disp_cartesian[:, 0],
            self.disp_cartesian[:, 1],
            self.energies,
            self.gamma_ev_per_ang2,
            self.gamma_mev_per_ang2,
            self.gamma_mj_per_m2,
            dz_col,
            tau_tangent,
        ])

        header = (
            f"{'# u_frac_1':<12} {'u_frac_2':<12} {'u_cart_1(A)':<14} {'u_cart_2(A)':<14} "
            f"{'Energy(eV)':<16} {'gamma(eV/A2)':<16} {'gamma(meV/A2)':<16} "
            f"{'gamma(mJ/m2)':<16} {'dz_inter(A)':<14} {'tau_tangent(GPa)':<18}"
        )
        np.savetxt(out_path, data, fmt="%16.8e", header=header)
        print(f">>> [GSFEResult] Numerical GSFE path curves saved to: '{out_path}'")

    save_dat = save_data
    save_grd = save_data

    def save_report(self, filename: Union[str, Path] = "gsfe_report.txt") -> None:
        """
        Serializes mechanical GSFE diagnostics, ground-state stacking properties,
        represented energy extrema and local restoring-stress norms to an 80-column report.

        Parameters
        ----------
        filename : Union[str, Path], default="gsfe_report.txt"
            Destination report path.
        """
        out_path = Path(filename).expanduser().resolve()
        w = 80
        sep = "=" * w
        d_sep = "-" * w

        usf_val, usf_coord = self.gamma_usf
        _, tau_crit = self.compute_shear_stress()
        axis_names = ["x", "y", "z"]
        norm_name = axis_names[self.normal_axis].upper()
        slip_names = (
            f'{axis_names[self.slip_axes[0]].upper()}'
            '-'
            f'{axis_names[self.slip_axes[1]].upper()}'
        )

        mean_dz = (
            float(np.mean(self.corrugation_dz))
            if self.corrugation_dz is not None and len(self.corrugation_dz) > 0
            else 0.0
        )
        spread_dz = (
            float(np.ptp(self.corrugation_dz))
            if self.corrugation_dz is not None and len(self.corrugation_dz) > 0
            else 0.0
        )

        min_u_str = (
            (
                '[ u1 = '
                f'{self.ground_state_shift[0]:.4f}'
                ', u2 = '
                f'{self.ground_state_shift[1]:.4f}'
                ' ]'
            )
            if self.ground_state_shift is not None
            else "[ u1 = 0.0000, u2 = 0.0000 ]"
        )
        phase_str = f" ({self.min_stacking_label})" if self.min_stacking_label else ""

        interp_info = (
            (
                '2D FFT Resampling Grid : '
                f'{self.interp_grid_shape[0]}'
                ' x '
                f'{self.interp_grid_shape[1]}'
                ' (Fourier Interpolation)'
            )
            if self.interp_grid_shape is not None
            else "2D FFT Resampling Grid : None (Direct Sampled Grid)"
        )

        lines = [
            sep,
            f"{'CANVAS GENERALIZED STACKING FAULT ENERGY (GSFE) REPORT':^{w}}",
            sep,
            f"Calculation Modality   : {self.calc_mode.upper()} SCAN",
            f"Slip Interface Plane   : Normal [{norm_name}], In-plane ({slip_names})",
            f"Cross-Section Area A   : {self.slip_area:12.4f} Å²",
            f"Interfacial Relaxation : {'Z-Relaxed (Normal Breathing)' if 'z' in self.relax_mode else ('Full Internal DOFs' if 'full' in self.relax_mode else 'Rigid (Clamped Unrelaxed)')}",
            f"Mobile Translating Slab: {len(self.mobile_indices)} atoms",
            f"Reference Substrate    : {len(self.fixed_indices)} atoms",
            f"{interp_info}",
            d_sep,
            f"{'GROUND STATE & STACKING FRICTION SUMMARY':^{w}}",
            d_sep,
            f"Lowest Sampled Energy  : {self.e0:16.8f} eV",
            f"Optimal Stacking Shift : {min_u_str}{phase_str}",
            f"Maximum Stored Gamma  : {usf_val:16.4f} mJ/m²",
            f"  * In meV/Å²           : {usf_val / 16.02176634:16.4f} meV/Å²",
            (
                '  * Peak Sample Coordinate: [ u1 = '
                f'{usf_coord[0]:.4f}'
                ', u2 = '
                f'{usf_coord[1]:.4f}'
                ' ]'
            ),
            f"Max Local Stress Norm : {tau_crit:16.4f} GPa",
            f"Average Layer Gap <dz> : {mean_dz:16.4f} Å",
            f"Breathing Amplitude d_z: {spread_dz:16.4f} Å",
            "Stored gamma reference: lowest sampled energy; logs use first sample.",
            "Peak surface gamma is not a certified MEP saddle or global USF.",
            "Maximum local stress norm is not a universal depinning threshold.",
            "Path stresses contain only the measured tangential component.",
            "Fourier interpolation does not add independent physical samples.",
            "Normalization uses one slip-plane area, not an inferred interface count.",
            "POSCAR masks do not encode collective layer-centroid constraints.",
            sep,
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f">>> [GSFEResult] Summary report saved to: '{out_path}'")

    def save_trajectory_xyz(
        self, filename: Union[str, Path] = "GSFE_TRAJECTORY.xyz"
    ) -> None:
        """
        Exports the sequential slip pathway configurations into an Extended XYZ
        trajectory stream for dynamic visualization in VESTA, OVITO, or Jmol.

        Parameters
        ----------
        filename : Union[str, Path], default="GSFE_TRAJECTORY.xyz"
            Destination trajectory path.
        """
        if not self.structures:
            return

        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, st in enumerate(self.structures):
                u1, u2 = self.disp_fractional[idx]
                energy = self.energies[idx]
                gamma = self.gamma_mj_per_m2[idx]

                lat_flat = " ".join(
                    f"{x:.6f}" for row in st.lattice for x in row
                )
                comment = (
                    f'Lattice="{lat_flat}" Properties=species:S:1:pos:R:3 '
                    f"step={idx + 1} u_frac=\"{u1:.4f} {u2:.4f}\" "
                    f"energy={energy:.6f} gamma_mJ_m2={gamma:.2f} "
                    f"gamma_reference_eV={self.e0:.12g} "
                    f"pbc=\"{' '.join('T' if flag else 'F' for flag in st.pbc)}\""
                )
                f.write(f"{st.num_atoms}\n{comment}\n")
                for el, (x, y, z) in zip(st.elements, st.cartesian_coords):
                    f.write(f"{el:<3} {x:15.8f} {y:15.8f} {z:15.8f}\n")
        print(f">>> [GSFEResult] Animated trajectory saved to: '{out_path}'")

    def plot(
        self, filename: Union[str, Path] = "gsfe_curve.pdf", **kwargs: Any
    ) -> None:
        """
        Standard uniform visualization entry point delegating to GSFEPlotter.
        """
        from canvas.gsfe.plotter import plot_gsfe
        plot_gsfe(self, filename=filename, **kwargs)


__all__ = ["GSFEResult"]
