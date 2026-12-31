"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.analysis
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. High-Performance Analysis Facade (TrajectoryAnalyzer):
   - Central coordination engine dispatching requests to specialized functional modules.
   - Provides consistent, unified APIs for post-processing across all MD trajectories.
2. Structural Topology & Local Ordering:
   - Partial pair radial distribution functions g(r) with cutoff/r_max backward compatibility.
   - Cumulative coordination numbers N(r) and 3-body bond angle distributions P(theta).
3. Mass Transport & Microscopic Dynamics:
   - Evaluates continuous MSD, self-diffusion coefficients D, and fit qualities R^2.
   - Diagnoses jump processes via self van Hove G_s(r, t) and non-Gaussian parameter alpha_2(t).
4. Vibrational Spectroscopy:
   - Computes velocity autocorrelation functions (VACF) and Vibrational Density of States (VDOS).

Mathematical & Theoretical Foundations:
========================================
Delegates core mathematical operations to:
  - canvas.md.structural: Pair correlation g(r), coordination integral N(r), and bond angle metric P(theta).
  - canvas.md.transport: Einstein diffusion limit, van Hove displacement space, and Fourier-transformed VACF.
  - canvas.md.thermo: Thermodynamic fluctuation-dissipation relations (C_V, C_P, kappa_T, alpha_P).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.md.schema import ANALYSIS_OUTPUT_NAMES
from canvas.md.structural import (
    compute_rdf,
    compute_coordination_number,
    compute_bond_angle_distribution,
    _resolve_atom_indices,
    _trajectory_coordination,
)
from canvas.md.diffusion import diagnose_diffusion
from canvas.md.transport import (
    _msd_components,
    compute_msd,
    fit_diffusion_coefficient,
    compute_self_van_hove,
    compute_non_gaussian_parameter,
    compute_vacf_vdos,
)


class TrajectoryAnalyzer:
    """
    Trajectory analysis engine coordinating structural topology,
    atomic transport kinetics, and spectroscopic functions.
    """

    def __init__(
        self,
        trajectory_coords: np.ndarray,
        elements: List[str],
        lattice: np.ndarray,
        timestep_fs: float = 1.0,
        velocities: Optional[np.ndarray] = None,
        trajectory_cells: Optional[np.ndarray] = None,
        pbc: Sequence[bool] = (True, True, True),
        coordinates_unwrapped: bool = True,
    ) -> None:
        self.coords = np.asarray(trajectory_coords, dtype=np.float64)
        self.elements = list(elements)
        if self.coords.ndim != 3 or self.coords.shape[-1] != 3 or self.coords.shape[1] != len(elements) or not len(self.coords) or not np.all(np.isfinite(self.coords)):
            raise ValueError("Coordinates must be a finite nonempty (frames, atoms, 3) trajectory.")
        self.n_frames, self.n_atoms, _ = self.coords.shape
        self.dt_fs = float(timestep_fs)
        self.dt_ps = self.dt_fs / 1000.0
        self.velocities = velocities
        self.pbc = tuple(pbc)
        self.coordinates_unwrapped = bool(coordinates_unwrapped)
        if not np.isfinite(self.dt_fs) or self.dt_fs <= 0:
            raise ValueError("Frame interval must be finite and positive.")

        if trajectory_cells is not None:
            self.cells = np.asarray(trajectory_cells, dtype=np.float64)
        else:
            self.cells = np.tile(np.asarray(lattice)[np.newaxis, :, :], (self.n_frames, 1, 1))
        if len(self.pbc) != 3 or self.cells.shape != (self.n_frames, 3, 3) or not np.all(np.isfinite(self.cells)) or np.any(np.abs(np.linalg.det(self.cells)) < 1e-10):
            raise ValueError("Each trajectory frame needs a finite nonsingular cell and valid PBC.")
        if velocities is not None and (np.shape(velocities) != self.coords.shape or not np.all(np.isfinite(velocities))):
            raise ValueError("Velocities must match trajectory shape and be finite.")

    # -------------------------------------------------------------------------
    # Structural Topology APIs
    # -------------------------------------------------------------------------
    def calculate_pair_distances(self, pairs, cutoff=None):
        """Return per-frame minimum-image distances for zero-based atom pairs.

        Columns follow the input pair order. The returned pair atom IDs and
        frame IDs are one-based. Time is relative to the first retained frame.
        With a positive cutoff in Å, contact is true where distance < cutoff.
        """
        from ._geometry import min_image

        pairs = np.asarray(pairs)
        if (
            pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
            or not np.issubdtype(pairs.dtype, np.integer)
            or np.any(pairs < 0) or np.any(pairs >= self.n_atoms)
            or np.any(pairs[:, 0] == pairs[:, 1])
        ):
            raise ValueError(
                "Expected nonempty ordered pairs of distinct zero-based atoms."
            )
        if cutoff is not None:
            value = np.asarray(cutoff)
            cutoff = (
                float(value) if value.ndim == 0 and value.dtype.kind in "iuf" else np.nan
            )
            if not np.isfinite(cutoff) or cutoff <= 0:
                raise ValueError("Contact cutoff must be finite and positive (Å).")

        first, second = pairs.T
        distances = np.empty((self.n_frames, len(pairs)))
        for frame, (positions, cell) in enumerate(zip(self.coords, self.cells)):
            delta = min_image(positions[second] - positions[first], cell, self.pbc)
            distances[frame] = np.linalg.norm(delta, axis=1)

        frame_ids = getattr(self, "source_frames", None)
        if frame_ids is None:
            frame_ids = np.arange(1, self.n_frames + 1)
        result = dict(
            time_fs=np.arange(self.n_frames) * self.dt_fs,
            frame_ids=frame_ids, pair_atom_ids=pairs + 1, distance_a=distances,
        )
        if cutoff is not None:
            result.update(cutoff_a=cutoff, contact=distances < cutoff)
        return result

    def calculate_reactive_analysis(self, thresholds, min_frames):
        from .events import reactive_analysis
        meta = getattr(self, "source_metadata", {})
        if meta.get("identity") == "row_order" and meta.get("source_format") != "native":
            raise ValueError("Imported reactive trajectories require stable atom IDs.")
        ids = meta.get("atom_ids") or list(range(self.n_atoms))
        return reactive_analysis(self.coords, self.cells, self.pbc, self.elements, ids,
                                 self.dt_fs, thresholds, min_frames)

    def calculate_cascade_damage(self, reference_sites_a):
        from .events import cascade_damage
        return cascade_damage(self.coords, self._fixed_cell(), self.pbc,
                              reference_sites_a, self.dt_fs)

    def calculate_four_point_structure(self, q_vectors, radial_edges_a, lags, overlap_cutoff,
                                       selection="all", axes=(0,1,2), fit_windows=(),
                                       q_coordinate="reciprocal"):
        from .dynamics import four_point_structure
        self._need_unwrapped()
        ids = self._md_ids(selection)
        return four_point_structure(self.coords[:, ids], self._fixed_cell(), self.pbc,
                                    self._q_vectors(q_vectors, q_coordinate), radial_edges_a,
                                    lags, overlap_cutoff, axes, fit_windows, self.dt_fs)

    def calculate_slab_rdf(self, center_selection, neighbor_selection, bounds_a,
                           r_max, n_bins=60, block_frames=1):
        """RDF with an accessible shell correction between parallel slab boundaries."""
        from .structural import slab_rdf

        return slab_rdf(self.coords, self._fixed_cell(), self.pbc,
                        self._md_ids(center_selection), self._md_ids(neighbor_selection),
                        r_max, n_bins, bounds_a, block_frames)

    def calculate_whole_molecules(self, bonds):
        """Reconstruct each bonded molecule with a continuous image per frame."""
        from .dynamics import reconstruct_molecules

        return reconstruct_molecules(self.coords, self.cells, self.pbc, bonds)

    def calculate_current_spectrum(self, q_vectors, selection="all", weights=None,
                                   window="hann", q_coordinate="cartesian",
                                   *, peak_fraction=None):
        """Compute longitudinal and summed transverse current power versus THz."""
        from .dynamics import current_spectrum

        self._fixed_cell()
        ids = self._md_ids(selection)
        v = None if self.velocities is None else np.asarray(self.velocities)[:, ids]
        return current_spectrum(self.coords[:, ids], v,
                                self._q_vectors(q_vectors, q_coordinate),
                                self.dt_fs, weights, window, peak_fraction=peak_fraction)

    def calculate_onsager(self, charges_e, temperature_k, fit_lags, reference="mass"):
        """Species-resolved Onsager matrix and static-charge transference numbers."""
        from .conductivity import species_onsager

        self._need_unwrapped()
        if not all(self.pbc):
            raise ValueError("Bulk Onsager transport needs three periodic axes.")
        return species_onsager(self.coords, self.elements, charges_e, temperature_k,
                               abs(np.linalg.det(self._fixed_cell())), self.dt_fs,
                               fit_lags, reference)

    def calculate_rdf(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_max: float = 6.0,
        cutoff: Optional[float] = None,
        bin_width: Optional[float] = 0.02,
        n_bins: Optional[int] = None,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates partial radial distribution function g(r) with cutoff/r_max compatibility."""
        return compute_rdf(
            coords=self.coords,
            cells=self.cells,
            elements=self.elements,
            center_selection=center_selection,
            neighbor_selection=neighbor_selection,
            r_max=r_max,
            cutoff=cutoff,
            bin_width=bin_width,
            n_bins=n_bins,
            stride=stride,
            pbc=self.pbc,
        )

    def calculate_coordination_number(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_max: float = 6.0,
        cutoff: Optional[float] = None,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates radial distance and cumulative coordination number N(r)."""
        return _trajectory_coordination(self.coords, self.cells, self.elements,
                                        center_selection, neighbor_selection,
                                        r_max, cutoff, stride, self.pbc)

    def calculate_angle_distribution(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_cut: float = 3.2,
        n_bins: int = 180,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates 3-body bond angle probability distribution P(theta)."""
        return compute_bond_angle_distribution(
            coords=self.coords,
            cells=self.cells,
            elements=self.elements,
            center_selection=center_selection,
            neighbor_selection=neighbor_selection,
            r_cut=r_cut,
            n_bins=n_bins,
            stride=stride,
            pbc=self.pbc,
        )

    # -------------------------------------------------------------------------
    # Transport & Dynamic Kinetics APIs
    # -------------------------------------------------------------------------
    def _transport_coordinates(self, reference):
        """Use laboratory positions or pull unwrapped fractions back to cell zero."""
        self._need_unwrapped()
        if reference == "laboratory":
            return self.coords
        if reference != "initial_cell":
            raise ValueError("reference must be laboratory or initial_cell.")
        return (self.coords @ np.linalg.inv(self.cells)) @ self.cells[0]

    def calculate_msd(
        self,
        selection: Union[str, Sequence[int], np.ndarray, Any],
        return_components: bool = False,
        method: str = "fft", *, reference="laboratory",
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Calculates isotropic and optional anisotropic Mean Squared Displacement (MSD) vs. time.

        Parameters
        ----------
        selection : Union[str, Sequence[int], np.ndarray, Any]
            Target chemical species or atom indices (supports 1-based index ranges, e.g. '1-16').
        return_components : bool, default=False
            If True, returns (time_ps, msd_total, msd_components) where msd_components has shape (N_frames, 3).
        """
        idx = _resolve_atom_indices(selection, self.elements)
        return compute_msd(
            self._transport_coordinates(reference),
            idx,
            self.dt_ps,
            return_components=return_components, method=method,
        )

    def calculate_atomic_msd(self, selection="all", method="fft", *, reference="laboratory"):
        """Return multi-origin Cartesian MSD in Å² with shape (lags, atoms).

        Input coordinates must be continuous and unwrapped. Column labels are
        one-based atom IDs. The lag grid uses the regular frame interval in ps.
        Cartesian displacements include cell motion for variable cells.
        """
        self._need_unwrapped()
        indices = self._md_ids(selection)
        coords = self._transport_coordinates(reference)
        components = _msd_components(coords[:, indices], method, per_atom=True)
        return dict(time_ps=np.arange(self.n_frames) * self.dt_ps,
                    atom_ids=indices + 1, msd_a2=components.sum(axis=-1), reference=reference)

    @staticmethod
    def _diffusion_axes(dim, axes):
        if axes is None:
            if dim != 3:
                raise ValueError(
                    "Specify Cartesian axes for directional diffusion, e.g. axes=(0,1), dim=2."
                )
            return (0, 1, 2)
        axes = tuple(axes)
        if len(axes) != dim or len(set(axes)) != dim or any(a not in (0, 1, 2) for a in axes):
            raise ValueError("axes must contain dim distinct Cartesian indices.")
        return tuple(map(int, axes))

    def calculate_diffusion_coefficient(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        fit_range: Tuple[float, float] = (0.2, 0.8),
        dim: int = 3,
        axes: Optional[Sequence[int]] = None, *, reference="laboratory",
    ) -> Tuple[float, float]:
        """Calculates diffusion coefficient D (cm^2/s) and R^2 score."""
        projection = self._diffusion_axes(dim, axes)
        if axes is None:
            t_ps, msd = self.calculate_msd(selection, reference=reference)
        else:
            t_ps, _, components = self.calculate_msd(selection, return_components=True, reference=reference)
            msd = components[:, projection].sum(axis=1)
        return fit_diffusion_coefficient(t_ps, msd, fit_range=fit_range, dim=dim)

    def calculate_diffusion_diagnostics(
        self, selection="all", fit_range=None, dim=3, axes=None, *, block_frames=None,
        reference="laboratory",
    ):
        """Report a fixed-cell Einstein fit and its statistical support.

        With no fit_range, locate a stable positive-lag window. Explicit
        fractions select lag indices in the full MSD. Blocks fit the same
        absolute lags without sharing trajectory frames. Block spread and
        standard error are descriptive because nearby blocks may be correlated.
        """
        axes = self._diffusion_axes(dim, axes)
        self._need_unwrapped()
        indices = self._md_ids(selection)
        coords = self._transport_coordinates(reference)
        time, _, components = compute_msd(
            coords, indices, self.dt_ps, return_components=True,
        )
        msd = components[:, axes].sum(axis=1)
        moving = not np.allclose(self.cells, self.cells[0], rtol=1e-10, atol=1e-10)
        info = self._diagnose_diffusion(
            indices, axes, time, msd, fit_range, block_frames, reference, coords,
        )
        info.update(reference=reference, variable_cell=moving)
        if moving:
            other = "laboratory" if reference == "initial_cell" else "initial_cell"
            _, _, parts = self.calculate_msd(indices, True, reference=other)
            info[other + "_msd_a2"] = parts[:, axes].sum(axis=1)
            info[reference + "_msd_a2"] = msd
            info["reference_cell_a"] = self.cells[0].copy()
        return info

    def _diagnose_diffusion(
        self, indices, axes, time, msd, fit_range=None, block_frames=None,
        reference="laboratory", coords=None,
    ):
        if reference == "laboratory" and not np.allclose(self.cells, self.cells[0], rtol=1e-10, atol=1e-10):
            return {
                "status": "variable_cell", "reasons": ["cartesian_msd_contains_cell_motion"],
                "D_cm2_s": None, "apparent_D_cm2_s": None, "fit": None,
                "window_sensitivity": None, "block_uncertainty": None,
                "axes": list(axes), "time_ps": time, "msd_a2": msd,
            }
        return diagnose_diffusion(
            time, msd, (self.coords if coords is None else coords)[:, indices],
            axes, fit_range, block_frames,
        )

    def calculate_van_hove(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        lag_frame: int,
        r_max: float = 6.0,
        n_bins: int = 150,
        normalization: str = "volume",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates self van Hove correlation function G_s(r, t)."""
        idx = _resolve_atom_indices(selection, self.elements)
        if not self.coordinates_unwrapped:
            raise ValueError("van Hove analysis requires continuous unwrapped coordinates.")
        return compute_self_van_hove(self.coords,idx,lag_frame,r_max,n_bins,normalization)

    def calculate_non_gaussian(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        stride: int = 1,
        dimension: int = 3,
        max_lag: Optional[int] = None,
        return_moments: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates non-Gaussian heterogeneity parameter alpha_2(t)."""
        idx = _resolve_atom_indices(selection, self.elements)
        if not self.coordinates_unwrapped:
            raise ValueError("Non-Gaussian analysis requires continuous unwrapped coordinates.")
        return compute_non_gaussian_parameter(self.coords,idx,self.dt_ps,stride,dimension,max_lag,return_moments)

    def calculate_vdos(
        self,
        selection: Optional[Union[str, Sequence[int], np.ndarray]] = None,
        max_freq_thz: float = 30.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates Vibrational Density of States (VDOS)."""
        if self.velocities is None:
            raise ValueError("Velocities array is required to compute VDOS/VACF.")
        idx = _resolve_atom_indices(selection, self.elements) if selection is not None else np.arange(self.n_atoms)
        return compute_vacf_vdos(self.velocities, idx, self.dt_fs, max_freq_thz=max_freq_thz)

    # ------------------------------------------------------------------
    # Advanced analyses (additive public methods; existing signatures intact)
    # ------------------------------------------------------------------
    def _md_ids(self, selection):
        return _resolve_atom_indices(selection, self.elements)

    def _need_unwrapped(self):
        if not self.coordinates_unwrapped:
            raise ValueError('This analysis needs unwrapped continuous coordinates.')

    def calculate_distinct_van_hove(self, center_selection, neighbor_selection, lag_frame, r_max=8., n_bins=160):
        from canvas.md.dynamics import compute_distinct_van_hove
        return compute_distinct_van_hove(self.coords,self.cells,self._md_ids(center_selection),
                                         self._md_ids(neighbor_selection),lag_frame,r_max,n_bins,self.pbc)

    def calculate_isf(self, selection, q_vectors, max_lag=None, coherent=False, q_coordinate="cartesian", part=None):
        from canvas.md.dynamics import compute_intermediate_scattering
        if part=="both":
            return {key:self.calculate_isf(selection,q_vectors,max_lag,index,q_coordinate)
                    for key,index in (("self",False),("coherent",True))}
        if part is not None:
            if part not in ("self","coherent"):
                raise ValueError("ISF part must be self, coherent or both.")
            coherent = part=="coherent"
        if not coherent:self._need_unwrapped()
        return compute_intermediate_scattering(self.coords,self._md_ids(selection),
                                               self._q_vectors(q_vectors,q_coordinate),max_lag,coherent)

    def calculate_dsf(self, selection, q_vectors, max_lag=None, coherent=False, window='hann',
                      q_coordinate='cartesian', spectrum_grid='native', part=None):
        from canvas.md.dynamics import compute_dynamic_structure_factor
        if part=="both":
            return {key:self.calculate_dsf(selection,q_vectors,max_lag,index,window,q_coordinate,spectrum_grid)
                    for key,index in (("self",False),("collective",True))}
        if part is not None:
            if part not in ("self","collective"):
                raise ValueError("DSF part must be self, collective or both.")
            coherent = part=="collective"
        if not coherent:self._need_unwrapped()
        return compute_dynamic_structure_factor(self.coords,self._md_ids(selection),
                    self._q_vectors(q_vectors,q_coordinate),self.dt_fs,max_lag,coherent,window,spectrum_grid)

    def calculate_four_point_susceptibility(self, selection, overlap_cutoff=1., max_lag=None):
        from canvas.md.dynamics import compute_four_point_susceptibility
        self._need_unwrapped()
        return compute_four_point_susceptibility(self.coords,self._md_ids(selection),
                                                 self.dt_fs,overlap_cutoff,max_lag)

    def calculate_residence(self, contact_presence, max_lag=None, continuous=False):
        from canvas.md.dynamics import compute_residence_correlation
        return compute_residence_correlation(contact_presence,max_lag,continuous)

    def calculate_hydrogen_bonds(self, donors, hydrogens, acceptors, distance_cutoff=3.5,
                                 angle_min_deg=150., max_lag=None, continuous=False):
        from canvas.md.dynamics import compute_hydrogen_bond_dynamics
        def ordered(selected):
            if isinstance(selected,str):
                return np.concatenate([self._md_ids(part.strip()) for part in selected.split(",")])
            return selected if isinstance(selected,(list,tuple,np.ndarray)) else self._md_ids(selected)
        data = compute_hydrogen_bond_dynamics(self.coords,self.cells,ordered(donors),
                    ordered(hydrogens),self._md_ids(acceptors),distance_cutoff,
                    angle_min_deg,max_lag,self.pbc,continuous)
        from .dynamics import compute_residence_correlation

        contacts = data["contacts"].reshape(-1, self.n_frames)
        for mode in ("continuous", "intermittent"):
            curve, counts = compute_residence_correlation(contacts, max_lag, mode=="continuous")
            used = int(np.count_nonzero(counts))
            data[mode] = dict(correlation=curve, origins=counts,
                              integrated_time_fs=(np.trapz(curve[:used], dx=self.dt_fs)
                                                  if used > 1 else None),
                              truncated=bool(used and curve[used-1] > 0))
        return data

    def calculate_time_resolved_rdf(self, center_selection, neighbor_selection, r_max=6.,
                                    n_bins=120, block_frames=20):
        from canvas.md.structural import compute_time_resolved_rdf
        return compute_time_resolved_rdf(self.coords,self.cells,self._md_ids(center_selection),
                            self._md_ids(neighbor_selection),r_max,n_bins,block_frames,self.pbc)

    def calculate_rdf_2d(self, center_selection, neighbor_selection, r_max=6., n_bins=120,
                         plane=(0,1), block_frames=None):
        from canvas.md.structural import compute_rdf_2d
        return compute_rdf_2d(self.coords,self.cells,self._md_ids(center_selection),
                              self._md_ids(neighbor_selection),r_max,n_bins,plane,self.pbc,block_frames)

    def calculate_dynamic_coordination(self, center_selection, neighbor_selection, cutoff):
        from canvas.md.dynamics import compute_dynamic_coordination
        return compute_dynamic_coordination(self.coords,self.cells,self._md_ids(center_selection),
                                self._md_ids(neighbor_selection),cutoff,self.pbc)

    def calculate_sro(self, center_selection, neighbor_selection, cutoff, return_counts=False):
        from canvas.md.ordering import compute_warren_cowley
        return compute_warren_cowley(self.coords,self.cells,self._md_ids(center_selection),
                                    self._md_ids(neighbor_selection),cutoff,self.pbc,return_counts)

    def calculate_diffusion_decomposition(self, selection, max_lag=None, *, reference="laboratory"):
        """Per-atom self, distinct and collective displacement MSD (Å²)."""
        from canvas.md.transport import _displacement_statistics
        self._need_unwrapped()
        ids = self._md_ids(selection)
        y = self._transport_coordinates(reference)[:, ids]
        n = len(y)
        m=n//2 if max_lag is None else int(max_lag)
        if not 0<=m<n:raise ValueError('Invalid max_lag')
        selfpart, collective = _displacement_statistics(
            y, np.ones(len(ids)), m, parallel=True
        )
        # Both weighted self sum and collective sum are divided by N.
        self_per_atom=selfpart/len(ids)
        coll_per_atom=collective/len(ids)
        return np.arange(m+1)*self.dt_ps,self_per_atom,coll_per_atom-self_per_atom,coll_per_atom

    def calculate_ionic_conductivity(self, charges_e, temperature_k, fit_range=(0.3,0.8),
                                     max_lag=None, dim=3, axes=None, fit_lags=None, volume_a3=None):
        from canvas.md.transport import compute_ionic_conductivity
        self._need_unwrapped()
        return compute_ionic_conductivity(
            self.coords, self.cells, self._ionic_charges(charges_e), temperature_k,
            self.dt_fs, fit_range, max_lag, dim, axes, fit_lags, volume_a3,
        )

    def _ionic_charges(self, charges_e):
        if isinstance(charges_e, dict):
            return np.asarray([charges_e.get(el, 0.) for el in self.elements], float)
        return charges_e

    def calculate_shear_viscosity(self, temperature_k, max_lag=None,
                                  integration_window_ps=None, block_frames=None):
        """Estimate bulk fluid viscosity from complete pressure histories in GPa."""
        from .green_kubo import shear_viscosity

        cell = self._fixed_cell()
        if not all(self.pbc) or not np.all(getattr(self, "mobile", True)):
            raise ValueError("Shear viscosity requires an unconstrained periodic bulk fluid.")
        return shear_viscosity(getattr(self, "pressure_gpa", None), self.dt_ps,
                               abs(np.linalg.det(cell)), temperature_k, max_lag,
                               integration_window_ps, block_frames)

    def calculate_local_temperature(self, axis="c", bins=10):
        """Return local temperature in K after removing projected bin COM flow."""
        from .profiles import local_temperature

        mobile = getattr(self, "mobile", np.ones((self.n_atoms, 3), bool))
        return local_temperature(self.coords, self.velocities, self.elements,
                                 self._fixed_cell(), mobile, axis, bins, self.pbc)

    def calculate_green_kubo_conductivity(
        self, charges_e, temperature_k, *, max_lag=None, integration_window_ps=None,
        block_frames=None, dim=3, axes=None, volume_a3=None,
    ):
        """Integrate the collective charge-current autocorrelation of saved velocities."""
        from canvas.md.green_kubo import green_kubo_conductivity

        if self.velocities is None:
            raise ValueError("Green–Kubo conductivity requires saved velocities (Å/fs).")
        if dim not in (1, 2, 3):
            raise ValueError("Green–Kubo conductivity requires dim=1, 2 or 3.")
        return green_kubo_conductivity(
            self.velocities, self.cells, self._ionic_charges(charges_e),
            temperature_k, self.dt_ps, self._diffusion_axes(dim, axes),
            max_lag, integration_window_ps, block_frames, volume_a3,
        )

    def calculate_green_kubo_species(
        self, charges_e, temperature_k, *, max_lag=None, integration_window_ps=None,
        block_frames=None, dim=3, axes=None, volume_a3=None,
    ):
        """Return total Green–Kubo results and signed species-pair contributions."""
        from canvas.md.green_kubo import _decompose_current_by_species

        charges = self._ionic_charges(charges_e)
        total = self.calculate_green_kubo_conductivity(
            charges, temperature_k, max_lag=max_lag,
            integration_window_ps=integration_window_ps, block_frames=block_frames,
            dim=dim, axes=axes, volume_a3=volume_a3,
        )
        total["species_decomposition"] = _decompose_current_by_species(
            self.velocities, self.elements, charges, total,
        )
        return total

    def calculate_haven_ratio(self, charges_e, temperature_k, fit_range=(0.3,0.8),
                              max_lag=None, dim=3, axes=None, fit_lags=None, volume_a3=None):
        return self.calculate_ionic_conductivity(charges_e,temperature_k,fit_range,max_lag,dim,axes,
                                                 fit_lags,volume_a3)

    def calculate_arrhenius(self, temperatures_k, diffusion_cm2_s, weights=None, phases=None):
        from canvas.md.transport import compute_arrhenius_analysis
        return compute_arrhenius_analysis(temperatures_k,diffusion_cm2_s,weights,phases)

    def calculate_ion_hopping(self, selection, site_fractional, max_site_distance=1.5,
                              min_dwell_frames=2, dwell_mode="retrospective", return_window_frames=None):
        from canvas.md.transport import compute_ion_hopping
        return compute_ion_hopping(self.coords,self.cells,self._md_ids(selection),site_fractional,
                                  max_site_distance,min_dwell_frames,self.dt_fs,self.pbc,dwell_mode,
                                  return_window_frames)

    def calculate_site_occupancy(self, selection, site_fractional, max_site_distance=1.5,
                                 min_dwell_frames=2, dwell_mode="retrospective", return_window_frames=None):
        return self.calculate_ion_hopping(selection,site_fractional,max_site_distance,min_dwell_frames,dwell_mode,
                                          return_window_frames)

    def calculate_migration_network(self, selection, site_fractional, max_site_distance=1.5,
                                    min_dwell_frames=2, dwell_mode="retrospective", return_window_frames=None):
        return self.calculate_ion_hopping(selection,site_fractional,max_site_distance,min_dwell_frames,dwell_mode,
                                          return_window_frames)

    def calculate_steinhardt(self, frame_index=-1, cutoff=3., l_values=(4,6), w_values=(4,6)):
        from canvas.md.ordering import compute_steinhardt
        return compute_steinhardt(self.coords[frame_index],self.cells[frame_index],cutoff,
                                  l_values,self.pbc,w_values)

    def calculate_crystallinity(self, cutoff=3., correlation_threshold=0.7, min_solid_bonds=7):
        from canvas.md.ordering import compute_crystallinity
        return compute_crystallinity(self.coords,self.cells,cutoff,correlation_threshold,
                                     min_solid_bonds,self.pbc)

    def calculate_non_affine(self, start_frame=0, end_frame=-1, cutoff=3., axes=(0,1,2)):
        from canvas.md.ordering import compute_nonaffine_d2min
        return compute_nonaffine_d2min(self.coords[start_frame],self.coords[end_frame],
                                      self.cells[start_frame],self.cells[end_frame],
                                      cutoff,axes,self.pbc)

    def calculate_vacf(self, selection=None):
        from canvas.md.transport import compute_vacf
        if self.velocities is None:raise ValueError('Velocities are needed for VACF')
        ids=np.arange(self.n_atoms) if selection is None else self._md_ids(selection)
        return compute_vacf(self.velocities,ids,self.dt_fs)


    def _fixed_cell(self):
        if not np.allclose(self.cells,self.cells[0],rtol=1e-10,atol=1e-10):
            raise ValueError("This estimator requires a fixed simulation cell.")
        return self.cells[0]

    def _q_vectors(self, vectors, coordinate):
        q = np.asarray(vectors,float)
        if coordinate == "reciprocal":
            return q @ (2*np.pi*np.linalg.inv(self._fixed_cell()).T)
        if coordinate != "cartesian":
            raise ValueError("q_coordinate must be cartesian or reciprocal.")
        return q

    def calculate_rmsd_rmsf(self, selection="all", alignment="none"):
        """Selected-atom fluctuations in Å and times in fs."""
        from .profiles import local_fluctuations
        self._need_unwrapped()
        self._fixed_cell()
        ids = self._md_ids(selection)
        rmsd,rmsf = local_fluctuations(self.coords[:,ids],alignment)
        return dict(time_fs=np.arange(self.n_frames)*self.dt_fs,rmsd_a=rmsd,
                    atom_ids=ids+1,rmsf_a=rmsf)

    def calculate_atomic_displacement(self, selection="all"):
        """XYZ Å displacement from the first retained frame for each atom."""
        self._need_unwrapped()
        self._fixed_cell()
        ids = self._md_ids(selection)
        displacement = self.coords[:,ids]-self.coords[0,ids]
        return dict(time_fs=np.arange(self.n_frames)*self.dt_fs,atom_ids=ids+1,
                    displacement_a=displacement,magnitude_a=np.linalg.norm(displacement,axis=-1))

    def calculate_msd_fit(self, selection="all", method="automatic", last_points=None,
                          msd_file=None, *, reference="laboratory"):
        """Analyze retained Cartesian MSD columns or a saved VASPKIT MSD table."""
        from .transport import fit_msd_window
        if msd_file is not None:
            if reference != "laboratory":
                raise ValueError("Saved MSD columns cannot be remapped to a cell.")
            data = np.loadtxt(msd_file,ndmin=2)
            return fit_msd_window(data[:,0],data[:,1:4],method,last_points)
        _,_,components = self.calculate_msd(selection,return_components=True,reference=reference)
        return fit_msd_window(np.arange(self.n_frames)*self.dt_fs,components,method,last_points)

    def calculate_diffusion_tensor(self, fit_lags, selection="all", dimension=3,
                                   block_frames=None, *, reference="laboratory"):
        """Displacement covariance, Cartesian diffusion tensor and block spread by species."""
        from .transport import diffusion_tensor
        self._need_unwrapped()
        if reference == "laboratory":
            self._fixed_cell()
        coords = self._transport_coordinates(reference)
        ids = self._md_ids(selection)
        labels = np.asarray(self.elements)[ids]
        return {symbol: diffusion_tensor(coords[:,ids[labels==symbol]],self.dt_fs,
                                         dimension,fit_lags,block_frames)
                for symbol in dict.fromkeys(labels)}

    def calculate_van_hove_series(self, selection="all", neighbor_selection=None, part="both",
                                 max_lag=None, r_max=6., n_bins=150):
        """Self radial probability Å⁻¹ and/or distinct shell density Å⁻³ by lag."""
        last = self.n_frames-1 if max_lag is None else max_lag
        if part not in ("self","distinct","both") or not isinstance(last,int) or not 0<=last<self.n_frames:
            raise ValueError("Specify self, distinct or both and a valid maximum lag.")
        result = dict(time_fs=np.arange(last+1)*self.dt_fs)
        if part in ("self","both"):
            curves = [self.calculate_van_hove(selection,i,r_max,n_bins,"radial") for i in range(last+1)]
            result["radius_a"] = curves[0][0]
            result["self_radial_probability_a_inv"] = np.stack([row[1] for row in curves])
        if part in ("distinct","both"):
            neighbor = selection if neighbor_selection is None else neighbor_selection
            curves = [self.calculate_distinct_van_hove(selection,neighbor,i,r_max,n_bins) for i in range(last+1)]
            result["radius_a"] = curves[0][0]
            result["distinct_number_density_a3_inv"] = np.stack([row[1] for row in curves])
        return result

    def calculate_sdf(self, selection="all", grid_spacing=.5, output=None):
        """Fractional voxel occupation probability on a fixed periodic cell."""
        from .profiles import voxel_distribution
        cell = self._fixed_cell()
        grid = voxel_distribution(self.coords[:,self._md_ids(selection)],self.cells,
                                  grid_spacing,self.pbc)
        if output is not None:
            from canvas.core.structure import Structure
            path = Path(output)
            path.parent.mkdir(parents=True,exist_ok=True)
            frac = (self.coords[0] @ np.linalg.inv(cell)) % 1
            structure = Structure._from_native(lattice=cell,frac_coords=frac,elements=self.elements,
                                  comment="CANVAS fractional voxel probability")
            structure.to_poscar(path)
            with path.open("a",encoding="utf-8") as handle:
                handle.write("\n"+" ".join(map(str,grid["grid_shape"]))+"\n")
                values = grid["probability"].ravel(order="F")
                np.savetxt(handle,values,fmt="%.16e")
            grid["file"] = str(path)
        return grid

    def calculate_layer_profile(self, selection="all", axis="c", bins=20, block_frames=None,
                                follow_selection=None):
        """Number density, mass density and composition in slabs normal to a, b or c."""
        from .profiles import layer_profile
        ids = self._md_ids(selection)
        block = max(1,self.n_frames//5) if block_frames is None else block_frames
        coords = self.coords[:, ids]
        if follow_selection is not None:
            self._need_unwrapped()
            centers = self.coords[:, self._md_ids(follow_selection)].mean(axis=1)
            coords = coords - (centers-centers[0])[:, None]
        return layer_profile(coords,self._fixed_cell(),np.asarray(self.elements)[ids].tolist(),
                             axis,bins,block)

    def calculate_velocity_spectrum(self, selection="all", source="auto", max_lag=None, quantity="both"):
        """VASPKIT-style relative spectrum and dot VACF from saved or inferred velocity."""
        from .transport import velocity_correlation
        if source not in ("auto","saved","difference"):
            raise ValueError("Velocity source must be auto, saved or difference.")
        if source == "saved" and self.velocities is None:
            raise ValueError("Saved velocities are unavailable.")
        self._fixed_cell()
        if source == "difference" or self.velocities is None:
            self._need_unwrapped()
            if self.n_frames<2:
                raise ValueError("Coordinate differences need at least two frames.")
            velocities = np.gradient(self.coords,self.dt_fs,axis=0)
            source = "difference"
        else:
            velocities = np.asarray(self.velocities)
            source = "saved"
        result = velocity_correlation(velocities[:,self._md_ids(selection)],self.dt_fs,max_lag)
        if quantity == "vacf":
            result.pop("frequency_thz")
            result.pop("spectrum")
        elif quantity == "vdos":
            for key in ("time_fs","vacf_a2_ps2","normalized_vacf"):
                result.pop(key)
        elif quantity != "both":
            raise ValueError("Velocity output must be vacf, vdos or both.")
        result["velocity_source"] = source
        return result

    def calculate_paired_residence(self, center_selection, neighbor_selection, cutoff,
                                   max_lag=None, continuous=False):
        """Conditional pair survival from periodic neighbor contacts."""
        from ._geometry import pair_distances
        if not np.isfinite(cutoff) or cutoff<=0:
            raise ValueError("Positive finite contact cutoff required.")
        a,b = self._md_ids(center_selection),self._md_ids(neighbor_selection)
        contacts = np.stack([pair_distances(x,h,a,b,self.pbc)[1]<cutoff
                             for x,h in zip(self.coords,self.cells)])
        correlation,origins = self.calculate_residence(contacts.reshape(self.n_frames,-1).T,max_lag,continuous)
        return dict(time_fs=np.arange(len(origins))*self.dt_fs,correlation=correlation,origins=origins)

    def calculate_bond_histogram(self, group_a, group_b, cutoff, bin_width, group_c=None):
        """Ordered bond length or A-B-C angle counts, with B the central atom."""
        from .structural import compute_bond_histogram
        c = None if group_c is None else self._md_ids(group_c)
        return compute_bond_histogram(self.coords,self.cells,self._md_ids(group_a),
                                      self._md_ids(group_b),cutoff,bin_width,c,self.pbc)

    def calculate_steinhardt_series(self, cutoff, l_values=(4,6), w_values=(4,6)):
        """Time-resolved atom-wise Steinhardt invariants."""
        frames = [self.calculate_steinhardt(i,cutoff,l_values,w_values)
                  for i in range(self.n_frames)]
        return dict(time_fs=np.arange(self.n_frames)*self.dt_fs,
                    coordination=np.stack([frame["coordination"] for frame in frames]),
                    local_q={l:np.stack([frame["local_q"][l] for frame in frames])
                             for l in frames[0]["local_q"]},
                    local_w={l:np.stack([frame["local_w"][l] for frame in frames])
                             for l in frames[0]["local_w"]})

    def calculate_trajectory_quality(self, filename=None, block_frames=None, frame_ids=None):
        """VASP thermodynamic log with optional matched variable-cell volumes."""
        from .profiles import trajectory_quality
        return trajectory_quality(filename,self.dt_fs,block_frames,
                                  np.abs(np.linalg.det(self.cells)),
                                  frame_ids=getattr(self,"source_frames",None) if frame_ids is None else frame_ids)

    def calculate_trajectory_export(self, output, format="extxyz", selection="all",
                                    frame_start=1, frame_end=None, frame_stride=1):
        """Write selected snapshots or atom trajectories with native CANVAS geometry."""
        from .trajectory import export_trajectory
        end = self.n_frames if frame_end is None else frame_end
        if not 1<=frame_start<=end<=self.n_frames or frame_stride<1:
            raise ValueError("Invalid one-based frame range or stride.")
        frames = np.arange(frame_start-1,end,frame_stride)
        ids = self._md_ids(selection)
        source_frames = getattr(self,"source_frames",np.arange(1,self.n_frames+1))
        metadata = getattr(self, "source_metadata", {})
        atom_ids = metadata.get("atom_ids")
        selected = None if atom_ids is None else np.asarray(atom_ids)[ids]
        times = metadata.get("source_time_fs")
        times = frames * self.dt_fs if times is None else np.asarray(times)[frames]
        paths = export_trajectory(self.coords[frames][:,ids],self.cells[frames],
                                  np.asarray(self.elements)[ids].tolist(),self.pbc,
                                  source_frames[frames],selected,format,output,
                                  self.coordinates_unwrapped,times)
        losses = list(metadata.get("losses", []))
        if selected is None and "atom_ids" not in losses:
            losses.append("atom_ids")
        if self.velocities is not None:
            losses.append("velocities")
        if getattr(self, "pressure_gpa", None) is not None:
            losses.append("pressure_tensor")
        if not np.all(getattr(self, "mobile", True)):
            losses.append("constraints")
        if format != "extxyz":
            losses.extend(["pbc", "time_axis", "source_frame_numbers", "atom_ids"])
        if format == "poscar":
            losses.append("per_frame_cell")
        return dict(files=paths, frame_ids=source_frames[frames],
                    atom_ids=ids+1 if selected is None else selected,
                    identity="row_order" if selected is None else "id",
                    time_fs=times, losses=sorted(set(losses)))


def _to_json(value):
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, np.generic):
        return _to_json(value.item())
    if isinstance(value, complex):
        return {"real": _to_json(value.real), "imag": _to_json(value.imag)}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_json(v) for v in value]
    return value


def evaluate_analysis(result, name, kwargs):
    """Dispatch analysis on a native result or its shared trajectory analyzer."""
    if name == "trajectory_quality":
        return result.calculate_trajectory_quality(**kwargs)
    analyzer = getattr(result,"analyzer",None)
    method = getattr(analyzer,f"calculate_{name}",None)
    if method is None:
        method = getattr(result,f"calculate_{name}")
    return method(**kwargs)


def export_selected_analyses(result, params, plotter=None):
    """Run enabled analysis methods and save JSON files. Raises on bad configuration.

    JSON options file shape: {"rdf": {"center_selection": "O",
    "neighbor_selection": "H"}, "msd": {"selection": "Li"}}.
    No configured options are silently injected into user-selected algorithms.
    """
    selected = [name for name in ANALYSIS_OUTPUT_NAMES if params.get(f"calculate_{name}", False)]
    if not selected:
        return {}
    options = {}
    if params.get("analysis_options_file"):
        location = Path(params["analysis_options_file"])
        with location.open(encoding="utf-8") as handle:
            options = json.load(handle)
        if not isinstance(options, dict):
            raise ValueError("analysis_options_file must contain a JSON object")
        invalid = set(options).difference(ANALYSIS_OUTPUT_NAMES)
        if invalid:
            raise ValueError(f"Unknown analysis options: {sorted(invalid)}")
    prefix = Path(params.get("output_prefix") or "md")
    output_dir = Path(params["analysis_output_dir"]) if params.get("analysis_output_dir") else prefix.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = {}
    for name in selected:
        kwargs = options.get(name, {})
        if not isinstance(kwargs, dict):
            raise ValueError(f"Analysis options for '{name}' must be a JSON object")
        try:
            computed = evaluate_analysis(result,name,kwargs)
        except Exception as exc:
            raise RuntimeError(f"Enabled MD calculation '{name}' failed: {exc}") from exc
        destination = output_dir / f"{prefix.name}_{name}.json"
        with destination.open("w", encoding="utf-8") as handle:
            json.dump({"property": name, "result": _to_json(computed)}, handle,
                      indent=2, allow_nan=False)
        exported[name] = str(destination)
        if plotter is not None:
            plotter.plot_analysis(name,computed,destination.with_suffix(""))
    return exported
