"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Comprehensive Anharmonic Lattice Dynamics Container:
   - Encapsulates the rank-6 third-order interatomic force constant (IFC3) tensor
     Phi_{j beta, k gamma, i alpha} of shape (N_prim, 3, N_sc, 3, N_sc, 3).
   - Stores three-phonon scattering phase space (W_plus, W_minus), modal linewidths
     Gamma_lambda(T), relaxation lifetimes tau_lambda(T), and lattice thermal
     conductivity tensors kappa^{alpha, beta}(T).

2. Unfolded Wigner-Seitz Spatial Distance Decay Auditing:
   - Evaluates the Frobenius norm ||Phi_{j, k, i}||_F against the true unfolded
     triplet diameter max(||r_k^WS - r_j||, ||r_i^WS - r_j||, ||r_k^WS - r_i^WS||)
     relative to home-cell atom j, eliminating secondary MIC folding artifacts.

3. Standardized Multi-Format Serialization (Six-Pack API):
   - Exports compressed binary archives ({prefix}_force_constants_3rd.npz) and
     formatted sparse block tables ({prefix}_force_constants_3rd.txt).
   - Exports spectral scattering tables ({prefix}_scattering.dat) and 80-column
     executive diagnostic reports ({prefix}_report.txt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.constants import THZ_TO_CM_MINUS_ONE
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants


@dataclass
class AnharmonicResult:
    """
    Standard data contract encapsulating third-order interatomic force constants,
    spatial decay profiles, three-phonon scattering phase space, modal linewidths,
    lifetimes, and lattice thermal conductivity tensors.
    """

    primitive: Structure
    supercell: Structure
    supercell_matrix: np.ndarray
    prim_indices: np.ndarray
    r_shifts: np.ndarray
    ifc3: np.ndarray
    cutoff: float = 4.5
    displacement_step: float = 0.03
    asr_violation_before: float = 0.0
    asr_violation_after: float = 0.0
    fc2_data: Optional[StrictForceConstants] = None

    # Optional three-phonon scattering & lifetime observables
    q_frac: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    q_cart: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    frequencies_thz: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    group_velocities_kms: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3)))
    w_plus_thz_inv: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    w_minus_thz_inv: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    total_phase_space: float = 0.0
    mean_phase_space: float = 0.0
    sum_phase_space: float = 0.0
    temperatures: np.ndarray = field(default_factory=lambda: np.array([300.0]))
    reference_temperature: float = 300.0
    linewidths_thz: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    lifetimes_ps: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    kappa_tensors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    triplet_cutoff: Optional[float] = None

    # Diagnostics do not change the public result constructor.
    asr_mode: str = field(init=False, default="none")
    s3_symmetrize: bool = field(init=False, default=False)
    symmetry_statistics: Dict[str, Any] = field(init=False, default_factory=dict)
    ifc3_interpolation: str = field(init=False, default="joint")
    integration_method: str = field(init=False, default="gaussian")
    bte_solver: str = field(init=False, default="rta")
    mass_variances: Optional[np.ndarray] = field(init=False, default=None)
    three_phonon_linewidths_thz: Optional[np.ndarray] = field(init=False, default=None)
    isotope_linewidths_thz: Optional[np.ndarray] = field(init=False, default=None)
    rta_kappa_tensors: Optional[np.ndarray] = field(init=False, default=None)
    bte_iterations: Optional[np.ndarray] = field(init=False, default=None)
    bte_residuals: Optional[np.ndarray] = field(init=False, default=None)

    normal_linewidths_thz: Optional[np.ndarray] = field(init=False, default=None)
    umklapp_linewidths_thz: Optional[np.ndarray] = field(init=False, default=None)
    boundary_linewidths_thz: Optional[np.ndarray] = field(init=False, default=None)
    mode_kappa_tensors: Optional[np.ndarray] = field(init=False, default=None)
    atom_weights: Optional[np.ndarray] = field(init=False, default=None)
    mean_free_paths_nm: Optional[np.ndarray] = field(init=False, default=None)
    four_phonon_channels_thz: Optional[np.ndarray] = field(init=False, default=None)
    transport_direction: Optional[np.ndarray] = field(init=False, default=None)
    transport_vectors_nm: Optional[np.ndarray] = field(init=False, default=None)
    boundary_mfp_nm: Optional[float] = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Ensures phase space metrics remain mutually self-consistent."""
        if self.mean_phase_space == 0.0 and self.total_phase_space > 0.0:
            self.mean_phase_space = self.total_phase_space
        elif self.total_phase_space == 0.0 and self.mean_phase_space > 0.0:
            self.total_phase_space = self.mean_phase_space

    @property
    def num_prim(self) -> int:
        """Number of atoms in the reference primitive unit cell."""
        return int(self.primitive.num_atoms)

    @property
    def num_sc(self) -> int:
        """Number of atoms in the third-order supercell."""
        return int(self.supercell.num_atoms)

    @property
    def has_scattering(self) -> bool:
        """Returns True if three-phonon scattering and lifetimes have been evaluated."""
        return self.frequencies_thz.size > 0 and self.linewidths_thz.size > 0

    @property
    def group_velocities_m_s(self):
        """Return Cartesian group velocities [q, mode, xyz] in m/s.

        The constructor field ending in ``_kms`` remains a legacy km/s API.
        This conversion is a fresh array, so caller edits cannot change it.
        """
        return np.asarray(self.group_velocities_kms) * 1000.0

    def get_reference_temp_index(self) -> int:
        """Finds the temperature array index closest to `reference_temperature`."""
        if len(self.temperatures) == 0:
            return 0
        return int(np.argmin(np.abs(self.temperatures - self.reference_temperature)))

    def compute_ifc3_spatial_decay(
        self,
        norm_threshold: float = 1e-7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes the triplet diameter:
            d_triplet = max( ||r_k^WS - r_j||, ||r_i^WS - r_j||, ||r_k^WS - r_i^WS|| )
        using joint periodic embeddings minimizing the sum of squared edge lengths,
        consistently with the scattering interpolation. For tied embeddings the
        largest diameter is reported.

        Parameters
        ----------
        norm_threshold : float, default=1e-7
            Threshold in eV/A^3 below which blocks are considered zero.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (distances_angstrom, block_norms_ev_ang3)
        """
        from ._geometry import joint_images
        from .triplets import AnharmonicTripletEngine
        lattice = self.supercell.lattice
        coords = self.supercell.cartesian_coords
        home = AnharmonicTripletEngine.get_home_cell_sc_indices(
            self.num_prim, self.num_sc, self.prim_indices, self.r_shifts
        )
        dists_list, norms_list = [], []
        for j, h in enumerate(home):
            for k in range(self.num_sc):
                for i in range(self.num_sc):
                    norm = float(np.linalg.norm(self.ifc3[j, :, k, :, i, :]))
                    if norm == 0 or norm < norm_threshold:
                        continue
                    dk, di = coords[k]-coords[h], coords[i]-coords[h]
                    pairs = joint_images(
                        dk, di, lattice, cutoff=self.triplet_cutoff,
                        shortest=True, pbc=self.supercell.pbc,
                    )
                    if not pairs.size:
                        raise ValueError(
                            f"Nonzero IFC3 block ({j}, {k}, {i}) has no image within triplet_cutoff."
                        )
                    x, y = dk + pairs[:, 0], di + pairs[:, 1]
                    diameters = np.maximum.reduce([np.linalg.norm(x, axis=1),
                        np.linalg.norm(y, axis=1), np.linalg.norm(x-y, axis=1)])
                    # Same joint embedding convention as scattering; use the
                    # largest tied diameter so a decay plot hides no long edge.
                    dists_list.append(float(diameters.max()))
                    norms_list.append(norm)

        return np.array(dists_list, dtype=np.float64), np.array(norms_list, dtype=np.float64)

    # =========================================================================
    # 1. Third-Order Force Constant Serialization (.npz / .txt)
    # =========================================================================
    def save_ifc3_npz(
        self,
        filename: Union[str, Path] = "anharmonic_force_constants_3rd.npz",
    ) -> Path:
        """Saves the rank-6 IFC3 tensor and crystallographic metadata to a compressed NPZ archive."""
        out_path = Path(filename).expanduser().resolve()
        support = {}
        if self.triplet_cutoff is not None:
            support["triplet_cutoff"] = np.array(self.triplet_cutoff)
        from canvas.phonon.interchange import _npz_geometry

        np.savez_compressed(
            out_path,
            ifc3=self.ifc3,
            **_npz_geometry(self.primitive, self.supercell, 3),
            primitive_lattice=self.primitive.lattice,
            supercell_lattice=self.supercell.lattice,
            supercell_matrix=self.supercell_matrix,
            prim_indices=self.prim_indices,
            r_shifts=self.r_shifts,
            cutoff=np.array(self.cutoff),
            displacement_step=np.array(self.displacement_step),
            **support,
        )
        print(f">>> [AnharmonicResult] Compressed IFC3 archive saved to: '{out_path}'")
        return out_path

    def save_phono3py(self, filename: Union[str, Path], *, compact: bool = True) -> None:
        """Write Phono3py IFC3 HDF5 in eV/Angstrom³."""
        from canvas.phonon.interchange import write_third_order_force_constants

        write_third_order_force_constants(filename, self, compact=compact)

    def save_ifc3_txt(
        self,
        filename: Union[str, Path] = "anharmonic_force_constants_3rd.txt",
        threshold: float = 1e-5,
    ) -> Path:
        """Serializes non-zero IFC3 tensor elements to an aligned plain-text block file."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write(f"# CANVAS Third-Order Force Constants Report: {self.primitive.comment}\n")
            f_out.write(f"# Shape: ({self.num_prim}, 3, {self.num_sc}, 3, {self.num_sc}, 3)\n")
            f_out.write(
                f"# Cutoff Radius: {self.cutoff:.4f} Angstrom | "
                f"Displacement: {self.displacement_step:.4f} Angstrom\n"
            )
            f_out.write(
                f"# {'j_prim':>6} {'k_sc':>6} {'i_sc':>6}   "
                f"{'b':>2} {'g':>2} {'a':>2}   {'Phi_ijk (eV/A^3)':>20}\n"
            )
            f_out.write(f"#{'-' * 70}\n")

            for j in range(self.num_prim):
                for k in range(self.num_sc):
                    for i in range(self.num_sc):
                        block = self.ifc3[j, :, k, :, i, :]
                        if float(np.max(np.abs(block))) < threshold:
                            continue
                        for b in range(3):
                            for g in range(3):
                                for a in range(3):
                                    val = float(self.ifc3[j, b, k, g, i, a])
                                    if abs(val) >= threshold:
                                        f_out.write(
                                            f"  {j+1:6d} {k+1:6d} {i+1:6d}   "
                                            f"{b+1:2d} {g+1:2d} {a+1:2d}   "
                                            f"{val:20.10e}\n"
                                        )

        print(f">>> [AnharmonicResult] Formatted IFC3 text blocks saved to: '{out_path}'")
        return out_path

    # =========================================================================
    # 2. Spectral Three-Phonon Scattering & Lifetime Data Table (.dat)
    # =========================================================================
    def save_scattering_dat(
        self,
        filename: Union[str, Path] = "anharmonic_scattering.dat",
    ) -> Optional[Path]:
        """
        Exports modal frequencies, group velocity magnitudes, kinematic phase space,
        linewidths Gamma, lifetimes tau, and mean free paths (MFP) at the reference
        temperature into an ASCII table.
        """
        if not self.has_scattering:
            return None

        out_path = Path(filename).expanduser().resolve()
        it_ref = self.get_reference_temp_index()
        t_ref = float(self.temperatures[it_ref])

        freqs = self.frequencies_thz.reshape(-1)
        vg_norm = np.linalg.norm(self.group_velocities_m_s, axis=-1).reshape(-1)
        w_p = self.w_plus_thz_inv.reshape(-1)
        w_m = self.w_minus_thz_inv.reshape(-1)
        gamma = self.linewidths_thz[it_ref].reshape(-1)
        tau = self.lifetimes_ps[it_ref].reshape(-1)
        # Mean free path: (m/s) * ps * 1e-3 = nm.
        mfp_nm = np.zeros_like(vg_norm)
        np.multiply(vg_norm, tau, out=mfp_nm, where=vg_norm > 0)
        mfp_nm *= 1e-3

        order = np.argsort(freqs)
        extra = ""
        if self.mass_variances is not None:
            extra = f" {'Gamma3(THz)':>15} {'Gamma_iso(THz)':>15}"
            intrinsic = self.three_phonon_linewidths_thz[it_ref].ravel()
            elastic = self.isotope_linewidths_thz.ravel()

        with open(out_path, "w", encoding="utf-8") as f_out:
            f_out.write("# ==========================================================================================\n")
            label = "Three-Phonon"
            if self.four_phonon_channels_thz is not None:
                label = "Three- and Four-Phonon"
            f_out.write(
                f"# CANVAS {label} Anharmonic Scattering Spectrum: "
                f"{self.primitive.comment}\n"
            )
            f_out.write(f"# Reference Temperature : {t_ref:.1f} K\n")
            f_out.write(f"# Mean Phase Space P3   : {self.mean_phase_space:.6e} THz^-1\n")
            f_out.write(f"# Cell Sum Phase Space  : {self.sum_phase_space:.6e} THz^-1\n")
            f_out.write("# ==========================================================================================\n")
            f_out.write(
                f"# {'Freq(THz)':>12} {'Freq(cm-1)':>12} {'|Vg|(m/s)':>12} "
                f"{'W_plus(1/THz)':>15} {'W_minus(1/THz)':>15} "
                f"{'Gamma(THz)':>15} {'Tau(ps)':>15} {'MFP(nm)':>15}{extra}\n"
            )

            for idx in order:
                nu = float(freqs[idx])
                nu_cm = nu * THZ_TO_CM_MINUS_ONE
                f_out.write(
                    f"  {nu:12.5f} {nu_cm:12.3f} {float(vg_norm[idx]):12.5f} "
                    f"{float(w_p[idx]):15.6e} {float(w_m[idx]):15.6e} "
                    f"{gamma[idx]:15.6e} {tau[idx]:15.6e} {mfp_nm[idx]:15.6e}"
                )
                if extra:
                    f_out.write(f" {intrinsic[idx]:15.6e} {elastic[idx]:15.6e}")
                f_out.write("\n")

        print(f">>> [AnharmonicResult] Scattering spectrum data saved to: '{out_path}'")
        return out_path

    # Standard six-pack aliases
    save_dat = save_scattering_dat
    save_data = save_scattering_dat

    def save_conductivity_dat(self, filename="anharmonic_conductivity.dat"):
        """Write all Cartesian components in W/(m K), in row-major order."""
        if not self.has_scattering:
            return None
        out_path = Path(filename).expanduser().resolve()
        axes = [a + b for a in "xyz" for b in "xyz"]
        labels = ["T_K"] + [f"k_{ab}" for ab in axes]
        values = [self.temperatures, self.kappa_tensors.reshape(-1, 9)]
        if self.bte_solver == "iterative":
            labels.extend(f"rta_{ab}" for ab in axes)
            labels.extend(f"iterations_{a}" for a in "xyz")
            labels.extend(f"residual_{a}" for a in "xyz")
            values.extend([
                self.rta_kappa_tensors.reshape(-1, 9),
                self.bte_iterations, self.bte_residuals,
            ])
        header = f"{self.bte_solver.upper()} conductivity in W/(m K)\n"
        np.savetxt(out_path, np.column_stack(values), header=header + " ".join(labels))
        return out_path

    def modal_summary(self, temperature_index=None):
        """Return projected and cumulative tensors for one temperature."""
        from canvas.anharmonic.modal import cumulative, project

        if self.mode_kappa_tensors is None:
            raise ValueError("Run a scattering calculation to obtain modal data.")
        i = (
            self.get_reference_temp_index()
            if temperature_index is None
            else temperature_index
        )
        tensors = self.mode_kappa_tensors[i]
        branch, atom, symbols, species = project(
            tensors, self.atom_weights, self.primitive.elements
        )
        return dict(
            branch=branch,
            atom=atom,
            symbols=symbols,
            element=species,
            frequency=cumulative(self.frequencies_thz, tensors),
            mfp=cumulative(self.mean_free_paths_nm[i], tensors),
        )

    def directional_transport(self, temperature_index=None):
        """Project modal conductivity and response paths onto the requested axis."""
        from canvas.anharmonic.modal import directional

        if self.transport_direction is None:
            raise ValueError("Set transport_direction before running scattering.")
        i = (self.get_reference_temp_index() if temperature_index is None
             else temperature_index)
        return directional(
            self.mode_kappa_tensors[i], self.transport_vectors_nm[i],
            self.transport_direction,
        )

    def save_modal_data(self, prefix="anharmonic_"):
        """Save mode, cumulative and projected tensors for all temperatures."""
        from contextlib import ExitStack

        prefix = str(prefix)
        symbols = np.unique(self.primitive.elements)
        np.savez_compressed(
            prefix + "modal.npz",
            temperatures=self.temperatures,
            q_frac=self.q_frac,
            frequencies_thz=self.frequencies_thz,
            mode_kappa_tensors=self.mode_kappa_tensors,
            kappa_tensors=self.kappa_tensors,
            linewidths_thz=self.linewidths_thz,
            mean_free_paths_nm=self.mean_free_paths_nm,
            normal_linewidths_thz=self.normal_linewidths_thz,
            umklapp_linewidths_thz=self.umklapp_linewidths_thz,
            boundary_linewidths_thz=self.boundary_linewidths_thz,
            isotope_linewidths_thz=self.isotope_linewidths_thz,
            atom_weights=self.atom_weights,
            elements=self.primitive.elements,
            solver=self.bte_solver,
            **(dict(four_phonon_channels_thz=self.four_phonon_channels_thz)
               if self.four_phonon_channels_thz is not None else {}),
            **(dict(transport_direction=self.transport_direction,
                    transport_vectors_nm=self.transport_vectors_nm)
               if self.transport_direction is not None else {}),
        )
        if self.transport_direction is not None:
            self._save_directional(prefix)
        if self.four_phonon_channels_thz is not None:
            temp, iq, band = np.indices(self.linewidths_thz.shape).reshape(3, -1)
            channels = self.four_phonon_channels_thz.reshape(3, -1)
            np.savetxt(
                prefix + "four_phonon.dat",
                np.column_stack((
                    self.temperatures[temp], iq+1, band+1,
                    self.frequencies_thz[iq, band],
                    self.three_phonon_linewidths_thz.ravel(), *channels,
                    channels.sum(axis=0), self.linewidths_thz.ravel(),
                )), fmt="%.14g",
                header="T_K q_index branch THz Gamma3 G13 G22 G31 Gamma4 "
                       "Gamma_total (HWHM THz)",
            )
        heads = dict(
            modes="q_index branch THz MFP_nm Gamma_N_THz Gamma_U_THz "
            "Gamma_iso_THz Gamma_boundary_THz",
            frequency="THz",
            mfp="MFP_nm",
            branch="branch",
            atom="atom_index",
            element="element_index",
        )
        nq, nb = self.frequencies_thz.shape
        with ExitStack() as stack:
            files = {}
            for key, head in heads.items():
                stream = stack.enter_context(
                    open(prefix + "kappa_" + key + ".dat", "w", encoding="utf-8")
                )
                files[key] = stream
                stream.write(
                    f"# {self.bte_solver} W/(m K), one-based indices, "
                    "MFP from total linewidth\n"
                    f"# T_K {head} xx yy zz yz xz xy\n"
                )
                if key in ("atom", "element"):
                    labels = symbols if key == "element" else self.primitive.elements
                    stream.write("# Order " + " ".join(labels) + "\n")
            for i, temp in enumerate(self.temperatures):
                data = self.modal_summary(i)
                for key, stream in files.items():
                    if key == "modes":
                        values = self.mode_kappa_tensors[i].reshape(-1, 3, 3)
                        cols = [
                            np.repeat(np.arange(1, nq + 1), nb),
                            np.tile(np.arange(1, nb + 1), nq),
                            self.frequencies_thz.ravel(),
                            self.mean_free_paths_nm[i].ravel(),
                            self.normal_linewidths_thz[i].ravel(),
                            self.umklapp_linewidths_thz[i].ravel(),
                            self.isotope_linewidths_thz.ravel(),
                            self.boundary_linewidths_thz.ravel(),
                        ]
                    elif key in ("frequency", "mfp"):
                        x, values = data[key]
                        cols = [x]
                    else:
                        values = data[key]
                        cols = [np.arange(1, len(values) + 1)]
                    components = values[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                    rows = np.column_stack(
                        [np.full(len(values), temp), *cols, components]
                    )
                    np.savetxt(stream, rows, fmt="%.14g")

    def _save_directional(self, prefix):
        nq, nb = self.frequencies_thz.shape
        with (
            open(prefix + "kappa_direction.dat", "w", encoding="utf-8") as modes,
            open(prefix + "kappa_projected_mfp.dat", "w", encoding="utf-8") as paths,
        ):
            for stream in (modes, paths):
                print("#", self.bte_solver, "axis", *self.transport_direction,
                      "conductivity W/(m K)", file=stream)
            print("# T_K q_index branch THz Lx_nm Ly_nm Lz_nm abs_Ln_nm kappa_n",
                  file=modes)
            print("# T_K abs_Ln_nm cumulative_kappa_n fraction", file=paths)
            for i, temp in enumerate(self.temperatures):
                data = self.directional_transport(i)
                np.savetxt(modes, np.column_stack((
                    np.full(nq * nb, temp), np.repeat(np.arange(1, nq+1), nb),
                    np.tile(np.arange(1, nb+1), nq), self.frequencies_thz.ravel(),
                    self.transport_vectors_nm[i].reshape(-1, 3),
                    data["paths"].ravel(), data["modal"].ravel(),
                )), fmt="%.14g")
                np.savetxt(paths, np.column_stack((
                    np.full(len(data["edges"]), temp), data["edges"],
                    data["cumulative"], data["fraction"],
                )), fmt="%.14g")

    def _symmetry_summary(self):
        """Format planned reductions separately from probes and checkpoint reuse."""
        stats = self.symmetry_statistics
        if not stats:
            return ""
        rows = [
            "=" * 80, "CANVAS SYMMETRY REDUCTION SUMMARY".center(80),
            f"  Tolerance {stats['symmetry_prec']:.3e} Angstrom"
            f"    Displacement symmetry {stats['displacement_symmetry']}",
            "-" * 80,
            f"  {'Quantity':<33} {'Full':>12} {'Planned':>12} {'Saved':>12}",
        ]

        if stats.get("derivative_method") == "autodiff":
            rows.insert(2, "  IFC3 derivatives: autodiff (counts exclude graph passes)")
        if "space_group" in stats:
            rows.insert(
                2,
                f"  {stats['space_group']} (No. {stats['space_group_number']})"
                f"    Point group {stats['point_group']}"
                f"    Crystal operations {stats['symmetry_operations']}",
            )

        def row(label, full, reduced):
            if full:
                saved = 100 * (1 - reduced / full)
                rows.append(f"  {label:<33} {full:12d} {reduced:12d} {saved:11.2f}%")

        for order in (2, 3):
            row(f"IFC{order} displaced calls", stats[f"full_ifc{order}"],
                stats[f"reduced_ifc{order}"])
        row("Equilibrium force", stats["equilibrium"], stats["equilibrium"])
        row("Total before force checks", stats["full_calls"], stats["planned_calls"])
        if stats["full_calls"]:
            rows.append(
                f"  Extra checks {stats['probes']}    Restored calls {stats['resumed']}"
                f"    Actual IFC calls {stats['actual_calls']}"
            )
        if "tensor_consistent" in stats:
            rows.append(f"  Tied IFC3 blocks {stats['tied_image_blocks']}"
                        f"    Tensor consistent {stats['tensor_consistent']}")
            if stats["finite_transport"]:
                rows.append(
                    f"  Modal residual {stats['modal_residual_w_m_k']:.3e} W/(m K)"
                )
        if "full_qpoints" in stats:
            row(
                "External q points", stats["full_qpoints"], stats["irreducible_qpoints"]
            )
            row(
                "Ordered triplets",
                stats["full_triplets"], stats["irreducible_triplets"],
            )
            rows.append(
                f"  Mesh operations {stats['mesh_operations']}"
                f"    Internal exchange {stats['internal_exchange']}"
                f"    Vertex batch {stats['vertex_batch_size']}"
            )
        return "\n".join(rows + ["=" * 80, ""])

    # =========================================================================
    # 3. Executive 80-Column Diagnostic Report (.txt)
    # =========================================================================
    def save_report(
        self,
        filename: Union[str, Path] = "anharmonic_report.txt",
    ) -> Path:
        """Generates a comprehensive 80-column diagnostic report of IFC3 and 3-phonon metrics."""
        out_path = Path(filename).expanduser().resolve()
        sep = "=" * 80
        sub_sep = "-" * 80

        dists, norms = self.compute_ifc3_spatial_decay(norm_threshold=1e-6)
        max_phi3 = float(np.max(np.abs(self.ifc3))) if self.ifc3.size > 0 else 0.0

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{sep}\n")
            f.write(f"{'CANVAS ANHARMONIC LATTICE DYNAMICS DIAGNOSTIC REPORT':^80}\n")
            f.write(f"{sep}\n")
            f.write(f"  System Formula / Comment    : {self.primitive.comment}\n")
            f.write(f"  Primitive Cell Atoms        : {self.num_prim}\n")
            f.write(
                f"  3rd-Order Supercell         : {self.supercell_matrix[0]}x"
                f"{self.supercell_matrix[1]}x{self.supercell_matrix[2]} ({self.num_sc} atoms)\n"
            )
            f.write(f"  Pair Interaction Cutoff     : {self.cutoff:.3f} Å\n")
            if self.triplet_cutoff is not None:
                f.write(f"  Triplet Diameter Cutoff     : {self.triplet_cutoff:.3f} Å\n")
            f.write(f"  Finite Displacement Step    : {self.displacement_step:.4f} Å\n")
            f.write(f"{sub_sep}\n")
            f.write(f"{'THIRD-ORDER FORCE CONSTANT (IFC3) TENSOR AUDIT':^80}\n")
            f.write(f"{sub_sep}\n")
            f.write(f"  Tensor Dimensions           : {self.ifc3.shape}\n")
            f.write(f"  Max |Phi_ijk| Element       : {max_phi3:14.6f} eV/Å³\n")
            f.write(f"  Active Non-Zero 3x3x3 Blocks: {len(norms)}\n")
            f.write(f"  ASR Drift (Pre-Projection)  : {self.asr_violation_before:14.6e} eV/Å³\n")
            f.write(f"  ASR Drift (Post-Projection) : {self.asr_violation_after:14.6e} eV/Å³\n")

            f.write(
                f"  IFC3 ASR / S3 averaging     : {self.asr_mode} / "
                f"{self.s3_symmetrize}\n"
            )
            f.write(self._symmetry_summary())
            f.write("  IFC3 range unverified. Scan pair_cutoff and any triplet_cutoff "
                    "separately.\n")
            if self.has_scattering:
                f.write("  Mesh unverified. Scan qpoint_mesh at fixed IFCs and width.\n")

            if self.has_scattering:
                it_ref = self.get_reference_temp_index()
                t_ref = float(self.temperatures[it_ref])
                # Masked modes have zero lifetime. Ballistic modes have +inf.
                included = self.lifetimes_ps[it_ref] > 0
                valid_gamma = self.linewidths_thz[it_ref][included]
                valid_tau = self.lifetimes_ps[it_ref][included]
                mean_gamma = float(np.mean(valid_gamma)) if valid_gamma.size > 0 else 0.0
                median_tau = float(np.median(valid_tau)) if valid_tau.size > 0 else 0.0

                f.write(f"{sub_sep}\n")
                if self.boundary_mfp_nm is not None:
                    f.write(
                        f"  Diffuse boundary length (nm) : {self.boundary_mfp_nm:g}\n"
                    )
                solver = self.bte_solver.upper()
                order = "THREE-PHONON"
                if self.four_phonon_channels_thz is not None:
                    order = "THREE- AND FOUR-PHONON"
                title = f"{order} SCATTERING & {solver} THERMAL CONDUCTIVITY"
                f.write(title.center(80) + "\n")
                f.write(f"  IFC3 interpolation          : {self.ifc3_interpolation}\n")
                f.write(f"  Integration method          : {self.integration_method}\n")
                if self.mass_variances is not None:
                    f.write(f"  Isotope mass variances      : {self.mass_variances}\n")
                if self.bte_solver == "iterative":
                    for it, temp in enumerate(self.temperatures):
                        f.write(
                            f"  {temp:g} K    Iterations {self.bte_iterations[it]}"
                            f"    Max residual {self.bte_residuals[it].max():.4e}\n"
                        )
                f.write(f"{sub_sep}\n")
                f.write(f"  Mean Kinematic Phase Space  : {self.mean_phase_space:14.6e} THz⁻¹\n")
                f.write(f"  Cell Sum Phase Space        : {self.sum_phase_space:14.6e} THz⁻¹\n")
                f.write(f"  Mean Linewidth ({t_ref:5.0f} K)    : {mean_gamma:14.6f} THz\n")
                f.write(f"  Median Lifetime ({t_ref:5.0f} K)   : {median_tau:14.4f} ps\n")
                f.write(f"{sub_sep}\n")
                f.write(
                    f"  {'Temp (K)':^12} | {'kappa_xx':^14} | {'kappa_yy':^14} | "
                    f"{'kappa_zz':^14} | {'kappa_iso (W/mK)':^18}\n"
                )
                f.write(f"{sub_sep}\n")
                for it, temp in enumerate(self.temperatures):
                    k_mat = self.kappa_tensors[it]
                    k_iso = float(np.trace(k_mat) / 3.0)
                    f.write(
                        f"  {float(temp):12.1f} | {k_mat[0, 0]:14.4f} | {k_mat[1, 1]:14.4f} | "
                        f"{k_mat[2, 2]:14.4f} | {k_iso:18.4f}\n"
                    )

            f.write(f"{sep}\n")

        print(f">>> [AnharmonicResult] Diagnostic report saved to: '{out_path}'")
        return out_path

    save_report_txt = save_report

    def plot(self, filename: Union[str, Path] = "anharmonic_summary.pdf", **kwargs: Any) -> None:
        """Standard visualization facade delegating to AnharmonicPlotter."""
        from canvas.anharmonic.plotter import AnharmonicPlotter

        dpi = kwargs.pop("dpi", None)
        plotter = (
            AnharmonicPlotter(self)
            if dpi is None else AnharmonicPlotter(self, dpi=dpi)
        )
        plotter.plot_summary(filename=filename, **kwargs)


__all__ = ["AnharmonicResult"]
