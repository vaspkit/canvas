"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.scattering
Author: CANVAS Core Development Team

Theoretical Foundations & Mathematical Formulations:
=====================================================
1. Microscopic Three-Phonon Coupling Vertex (all-incoming convention):
   For normal modes lambda = (q, s), lambda' = (q', s'), lambda'' = (q'', s'')
   satisfying crystal momentum conservation q + q' + q'' = G:
       V(lambda, lambda', lambda'') = sum_{j in uc} sum_{k, i in sc} sum_{beta, gamma, alpha}
           Phi_{j beta, k gamma, i alpha} * [ e_{q s}^{j beta} * e_{q' s'}^{k' gamma} * e_{q'' s''}^{i' alpha} ]
           / sqrt(M_j * M_{k'} * M_{i'}) * exp(i * (q' . R_k + q'' . R_i))
   where R_k and R_i are exact, integer Bravais lattice translation vectors of the supercell images.

2. Lowest-Order Perturbative Anharmonic Linewidth (Gamma_lambda, HWHM in linear THz):
   Derived from the imaginary part of the cubic phonon self-energy
   (Togo et al., Phys. Rev. B 91, 094306, 2015):
       Gamma_lambda(T) = C_gamma * sum_{lambda', lambda''}
           [ |V(-lambda, lambda', lambda'')|^2 / (nu_lambda * nu_{lambda'} * nu_{lambda''}) ]
           * [ (n_{lambda'} + n_{lambda''} + 1) * delta(nu_lambda - nu_{lambda'} - nu_{lambda''})
             + 2 * (n_{lambda'} - n_{lambda''}) * delta(nu_lambda + nu_{lambda'} - nu_{lambda''}) ]
   where:
       - Emission (splitting):     lambda -> lambda' + lambda'', weighted by (n_1 + n_2 + 1)
       - Absorption (coalescence): lambda + lambda' -> lambda'', weighted by 2 * (n_1 - n_2)
       - Unit conversion prefactor into linear THz:
             C_gamma = (pi * hbar_SI / (16 * N_q)) * (eV_to_Joule^2)
                       / ( Angstrom^6 * amu_to_kg^3 * (2 * pi * 10^12)^5 )

3. Phonon Relaxation Lifetime & RTA Lattice Thermal Conductivity:
   With Gamma_lambda defined as the linear-frequency HWHM (in THz), the relaxation lifetime is:
       tau_lambda(T) = 1.0 / (4.0 * pi * Gamma_lambda(T))   [in picoseconds]
       kappa^{alpha beta}(T) = (1 / (N_q * V_uc)) * sum_lambda C_lambda(T) * v_lambda^alpha * v_lambda^beta * tau_lambda(T)
"""

from __future__ import annotations

from copy import copy
from functools import partial
import math
import sys
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from canvas.anharmonic.collision import CollisionOperator
from canvas.anharmonic.integration import (
    TetrahedronWeights,
    _multiplets,
    isotope_widths,
    mass_variance,
)
from canvas.anharmonic.mesh import ScatteringMesh, _harmonic_actions
from canvas.anharmonic.modal import atom_weights, normal_mask, zone_images
from canvas.anharmonic.schema import (
    TRANSPORT_OPTIONS,
    resolve_anharmonic_params,
)
from canvas.constants import (
    AMU_TO_KG,
    BOLTZMANN_CONSTANT_EV_K,
    BOLTZMANN_CONSTANT_J_K,
    EV_AMU_ANG2_TO_THZ,
    EV_TO_JOULE,
    HBAR_PLANCK_EV_PER_THZ,
    HBAR_SI,
)
from canvas.core import _native
from canvas.core import mpi
from canvas.core.execution import current_execution, ordered_map
from canvas.core.structure import Structure
from canvas.phonon.displacement_symmetry import symmetry_operations
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.solver import StrictPhononSolver


def _shared_view(buffer, dtype, shape):
    """Expose a process-shared array as an immutable NumPy view."""
    view = np.frombuffer(buffer, dtype=dtype).reshape(shape)
    view.flags.writeable = False
    return view


class _SharedInput:
    """Give spawned q workers a single read-only copy of large numeric tables."""

    def __init__(self, values):
        from multiprocessing.sharedctypes import RawArray

        self.buffer = RawArray("B", values.nbytes)
        self.dtype, self.shape = values.dtype, values.shape
        np.frombuffer(self.buffer, dtype=self.dtype).reshape(self.shape)[:] = values

    def __reduce__(self):
        return _shared_view, (self.buffer, self.dtype, self.shape)


def _share(array):
    """Keep short metadata local rather than mapping thousands of small buffers."""
    if array is None or array.nbytes < 64 * 1024:
        return array
    return _SharedInput(array)


class ThreePhononScatteringEngine:
    """
    Evaluates three-phonon kinematic phase space, Wigner-Seitz Fourier coupling vertices,
    linewidths, lifetimes, and RTA or iterative lattice thermal conductivity.
    """

    def __init__(
        self,
        fc2_data: StrictForceConstants,
        ifc3: np.ndarray,
        prim_indices_3rd: np.ndarray,
        r_shifts_3rd: np.ndarray,
        supercell_3rd: Structure,
        q_mesh: Sequence[int] = (10, 10, 10),
        q_grid_type: str = "gamma",
        temperatures: Sequence[float] = (100.0, 300.0, 500.0, 700.0, 1000.0),
        smearing_width: float = 0.10,
        freq_cutoff_thz: float = 0.05,
        freq_regularization_thz: float = 0.02,
        calc_sparse_tol: float = 1e-12,
        sparse_tol: float | None = None,
        *,
        triplet_cutoff: float | None = None,
    ) -> None:
        """
        Initializes the ThreePhononScatteringEngine instance.

        Parameters
        ----------
        fc2_data : StrictForceConstants
            Harmonic 2nd-order force constant container on the relaxed equilibrium cell.
        ifc3 : np.ndarray
            Rank-6 3rd-order force constant tensor of shape (N_prim, 3, N_sc, 3, N_sc, 3).
        prim_indices_3rd : np.ndarray
            Supercell-to-primitive basis mapping array of length N_sc.
        r_shifts_3rd : np.ndarray
            Lattice translation vectors of shape (N_sc, 3) in Angstroms.
        supercell_3rd : Structure
            Expanded supercell structure corresponding to the 3rd-order IFC tensor.
        q_mesh : Sequence[int], default=(10, 10, 10)
            Uniform grid divisions [N1, N2, N3] for Brillouin-zone integration.
        q_grid_type : str, default="gamma"
            Reciprocal grid centering scheme: 'gamma' or 'mp' (Monkhorst-Pack, shifted on even axes).
        temperatures : Sequence[float], default=(100.0, 300.0, 500.0, 700.0, 1000.0)
            Temperatures in Kelvin for linewidth, lifetime, and thermal conductivity evaluation.
        smearing_width : float, default=0.10
            Gaussian energy conservation broadening width sigma in THz.
        freq_cutoff_thz : float, default=0.05
            Acoustic mode exclusion threshold in THz below which singular zero modes are masked.
        freq_regularization_thz : float, default=0.02
            Numerical floor in THz preventing division-by-zero singularities in (nu_0 * nu_1 * nu_2).
        calc_sparse_tol : float, default=1e-12
            Maximum absolute component threshold for IFC3 blocks participating in vertex summation.
        sparse_tol : float | None, default=None
            Optional legacy alias override for `calc_sparse_tol`.
        triplet_cutoff : float | None, default=None
            Maximum diameter of the real-space triplet images retained in IFC3, in Angstroms.
        """
        self.fc2 = fc2_data
        self.primitive = fc2_data.primitive
        self.solver = StrictPhononSolver(fc2_data, quiet=True)

        self._rotations = None
        self._phase_grid = None
        self.configure_transport()
        self.ifc3 = np.asarray(ifc3, dtype=np.float64)
        self.prim_idx_3rd = np.asarray(prim_indices_3rd, dtype=int)
        self.r_shifts_3rd = np.asarray(r_shifts_3rd, dtype=np.float64)
        self.supercell_3rd = supercell_3rd
        if triplet_cutoff is not None and (not np.isfinite(triplet_cutoff) or triplet_cutoff <= 0):
            raise ValueError("triplet_cutoff must be finite and positive.")
        self.triplet_cutoff = triplet_cutoff

        if len(q_mesh) != 3 or any(int(n) != n or int(n) <= 0 for n in q_mesh):
            raise ValueError("q_mesh must contain three strictly positive integers.")
        self.mesh = tuple(int(n) for n in q_mesh)
        self.q_grid_type = str(q_grid_type).strip().lower()
        if self.q_grid_type not in ("gamma", "mp"):
            raise NotImplementedError("q_grid_type must be 'gamma' or 'mp'.")
        self._mesh_shift = np.zeros(3, dtype=int)
        if self.q_grid_type == "mp":
            self._mesh_shift[:] = np.asarray(self.mesh) % 2 == 0
        if not np.isfinite(smearing_width) or smearing_width <= 0:
            raise ValueError("smearing_width must be finite and positive.")
        if not np.isfinite(freq_cutoff_thz) or freq_cutoff_thz < 0:
            raise ValueError("freq_cutoff_thz must be finite and non-negative.")
        if not np.isfinite(freq_regularization_thz) or freq_regularization_thz <= 0:
            raise ValueError("freq_regularization_thz must be finite and positive.")
        if not np.isfinite(calc_sparse_tol) or calc_sparse_tol < 0:
            raise ValueError("calc_sparse_tol must be finite and non-negative.")
        if len(temperatures) == 0 or any(not np.isfinite(t) or t < 0 for t in temperatures):
            raise ValueError("temperatures must contain non-negative finite values.")
        self.temperatures = np.asarray(sorted(temperatures), dtype=np.float64)
        self.sigma = float(smearing_width)
        self.freq_cutoff = float(freq_cutoff_thz)
        self.freq_reg = float(freq_regularization_thz)
        tol_val = calc_sparse_tol if sparse_tol is None else min(calc_sparse_tol, sparse_tol)
        if not np.isfinite(tol_val) or tol_val < 0:
            raise ValueError("sparse_tol must be finite and non-negative.")
        self.calc_sparse_tol = float(tol_val)

        self.num_prim = self.primitive.num_atoms
        self.num_branches = 3 * self.num_prim
        self.num_q = int(np.prod(self.mesh))
        self.num_sc_3rd = len(self.prim_idx_3rd)
        expected_shape = (self.num_prim, 3, self.num_sc_3rd, 3, self.num_sc_3rd, 3)
        if self.ifc3.shape != expected_shape:
            raise ValueError(f"ifc3 shape {self.ifc3.shape} != {expected_shape}")
        if self.r_shifts_3rd.shape != (self.num_sc_3rd, 3):
            raise ValueError("r_shifts_3rd must have shape (N_sc, 3).")
        if self.supercell_3rd.num_atoms != self.num_sc_3rd:
            raise ValueError("Supercell size disagrees with prim_indices_3rd.")
        if np.any(self.prim_idx_3rd < 0) or np.any(self.prim_idx_3rd >= self.num_prim):
            raise ValueError("Primitive atom mapping contains out-of-range indices.")
        if not np.all(np.isfinite(self.ifc3)) or not np.all(np.isfinite(self.r_shifts_3rd)):
            raise ValueError("IFC3 and lattice shifts must be finite.")
        masses = np.asarray(self.primitive.masses)
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("Primitive atomic masses must be strictly positive.")

        # Precompute complete pair Wigner-Seitz equidistant Bravais lattice translation vectors
        self.ws_shifts_3rd: List[List[np.ndarray]] = self._precompute_ws_bravais_shifts()

        # Extract active non-zero mass-weighted IFC3 interaction blocks
        (
            self.active_j,
            self.active_k_sc,
            self.active_i_sc,
            self.active_kp,
            self.active_ip,
            self.active_phi_mw,
        ) = self._compress_mass_weighted_ifc3()

    def configure_transport(self, **options):
        """Set transport controls without changing the constructor contract."""
        unknown = set(options).difference(TRANSPORT_OPTIONS)
        if unknown:
            raise ValueError(f"Unknown transport options {sorted(unknown)}.")
        settings = {
            key: getattr(self, key) for key in TRANSPORT_OPTIONS if hasattr(self, key)
        }
        settings.update(options)
        if hasattr(self, "mesh"):
            settings.update(qpoint_mesh=self.mesh, q_grid_type=self.q_grid_type)
        params = resolve_anharmonic_params(settings)
        if (getattr(self, "triplet_cutoff", None) is not None
                and params["ifc3_interpolation"] == "r0_average"):
            raise ValueError(
                "A finite triplet_cutoff requires ifc3_interpolation=joint."
            )
        for key in TRANSPORT_OPTIONS:
            setattr(self, key, params[key])
        self._rotations = None
        return self

    def _precompute_ws_bravais_shifts(self) -> List[List[np.ndarray]]:
        """
        Identifies all equidistant Bravais lattice translation vectors across all relevant
        supercell periodic images minimizing the real-space distance || (r_kp + R_img) - r_j ||_2.

        Returns
        -------
        List[List[np.ndarray]]
            Lookup table `ws_shifts_3rd[j_prim][k_sc]` returning an array of shape (M_deg, 3).
        """
        from ._geometry import nearest_images
        prim_cart = self.primitive.cartesian_coords
        table = []
        for j in range(self.num_prim):
            row = []
            for k in range(self.num_sc_3rd):
                delta = prim_cart[self.prim_idx_3rd[k]] - prim_cart[j] + self.r_shifts_3rd[k]
                _, shifts = nearest_images(
                    delta, self.supercell_3rd.lattice,
                    pbc=self.supercell_3rd.pbc
                )
                row.append(self.r_shifts_3rd[k] + shifts)
            table.append(row)
        return table

    def _compress_mass_weighted_ifc3(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts non-zero 3x3x3 blocks exceeding `calc_sparse_tol` and pre-multiplies
        by 1 / sqrt(M_j * M_{k'} * M_{i'}).

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            (active_j, active_k_sc, active_i_sc, active_kp, active_ip, active_phi_mw)
        """
        masses = np.asarray(self.primitive.masses, dtype=np.float64)
        inv_sqrt_m = 1.0 / np.sqrt(masses)
        num_sc = self.ifc3.shape[2]

        blocks = self.ifc3.transpose(0, 2, 4, 1, 3, 5)
        active = np.empty((self.num_prim, num_sc, num_sc), dtype=bool)
        for j, plane in enumerate(blocks):
            peaks = np.max(abs(plane), axis=(2, 3, 4))
            active[j] = (peaks > 0) & (peaks >= self.calc_sparse_tol)
        j, k, i = np.nonzero(active)
        kp = self.prim_idx_3rd[k]
        ip = self.prim_idx_3rd[i]
        weights = inv_sqrt_m[j] * inv_sqrt_m[kp] * inv_sqrt_m[ip]
        weighted = blocks[j, k, i] * weights[:, None, None, None]
        return j, k, i, kp, ip, weighted

    @staticmethod
    def _gaussian_delta(x: np.ndarray, sigma: float) -> np.ndarray:
        """
        Evaluates the normalized Gaussian Dirac delta function approximation delta(nu) in 1/THz.

        Parameters
        ----------
        x : np.ndarray
            Frequency mismatch array (nu_0 +/- nu_1 - nu_2) in THz.
        sigma : float
            Smearing broadening width in THz.

        Returns
        -------
        np.ndarray
            Broadened delta values in 1/THz.
        """
        prefactor = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
        z = x / sigma
        # Do not clip the exponent: far-off-resonant transitions must decay to zero.
        return prefactor * np.exp(-0.5 * z * z)

    def _velocity_rotations(self):
        """Cache only actions preserving the harmonic IFC and atomic masses."""
        if self._rotations is None:
            tol = min(self.symmetry_prec, 1e-8)
            ops = symmetry_operations(self.primitive, tol, unique_rotations=True)
            keys = {key for key, _ in _harmonic_actions(self.fc2, tol, ops)}
            pairs = [(cart, frac) for _, cart, frac, _ in ops
                     if tuple(frac.ravel()) in keys]
            cart, frac = zip(*(pairs or [(np.eye(3), np.eye(3))]))
            self._rotations = np.asarray(cart)
            self._direct_rotations = np.asarray(frac)
        return self._rotations

    def _ballistic_zero_axes(self, q_frac, frequencies, active):
        """Identify forbidden directions before multiplying by infinite tau.

        The result has shape (nq, nb, 3). For a simple band v = R v when
        S.T q - q is integral (direct fractional S, Cartesian R). A zero
        row of the little-group average forces the corresponding v to vanish.
        Test only dimensionless symmetry identities for roundoff, never the
        size of a velocity. A multiplet has no unique scalar-band gradient.
        """
        rot = self._velocity_rotations()
        eps = 32 * np.finfo(float).eps
        blocked = np.zeros((*frequencies.shape, 3), dtype=bool)
        for iq in np.flatnonzero(active.any(axis=1)):
            q = q_frac[iq]
            delta = q @ self._direct_rotations - q
            keep = np.all(abs(delta - np.rint(delta)) <= eps, axis=1)
            if not keep.any():
                continue
            invariant = rot[keep].mean(axis=0)
            blocked[iq] = np.all(abs(invariant) <= eps, axis=1)
            for group in _multiplets(frequencies[iq]):
                blocked[iq, group] = False
        return blocked

    def _compute_exact_group_velocities(
        self,
        q_cart: np.ndarray,
        frequencies_thz: np.ndarray,
        eigenvectors: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluates analytical phonon group velocities v_g = d(omega) / d(q_cart) in km/s.
        Uses exact conversion:
            scale_kms = 2 * pi * (EV_AMU_ANG2_TO_THZ ** 2) * 0.1.

        Parameters
        ----------
        q_cart : np.ndarray
            Cartesian wavevector in 1/Angstrom.
        frequencies_thz : np.ndarray
            Modal frequencies in THz of shape (num_branches,).
        eigenvectors : np.ndarray
            Orthonormal polarization vectors of shape (num_prim * 3, num_branches).

        Returns
        -------
        np.ndarray
            Group velocity vectors in km/s of shape (num_branches, 3).
        """
        dD_dq = self.solver.d_dynamical_matrix_dq(q_cart)
        velocities = np.zeros((self.num_branches, 3), dtype=np.float64)
        c_conv = EV_AMU_ANG2_TO_THZ
        scale_kms = 2.0 * math.pi * (c_conv ** 2) * 0.1

        # At a crossing, individual diagonal entries in an arbitrary
        # eigensolver basis are not observables. Resolve the projected
        # derivative along the same Cartesian direction as phonopy.
        modes = np.array(eigenvectors, dtype=complex, copy=True)
        groups = list(_multiplets(frequencies_thz))
        if groups:
            lifting = np.einsum("i,ijk->jk", [1., 2., 3.], dD_dq)
            for group in groups:
                sub = modes[:, group]
                _, rotation = np.linalg.eigh(sub.conj().T @ lifting @ sub)
                modes[:, group] = sub @ rotation

        for m, freq in enumerate(frequencies_thz):
            if freq <= 1e-4:
                continue
            e_m = modes[:, m]
            for axis in range(3):
                slope = np.vdot(e_m, dD_dq[axis] @ e_m).real
                velocities[m, axis] = scale_kms * slope / (2.0 * freq)

        # Project degenerate velocities onto invariant directions. Apply
        # only operations fixing the chosen q, without adding a G vector.
        if groups:
            rotations = self._velocity_rotations()
            representative = q_cart
            if (self.ifc3_interpolation == "r0_average"
                    and all(self.primitive.pbc) and not np.any(self._mesh_shift)
                    and any(n % 2 == 0 for n in self.mesh)):
                representative = self._velocity_representative(q_cart)
            invariant = np.linalg.norm(
                rotations @ representative - representative, axis=1
            ) < 1e-8
            projector = rotations[invariant].mean(axis=0)
            # P = sum(R) / |G_q| is dimensionless. An identically zero row
            # forbids that component for the entire multiplet. Remove only
            # roundoff of this identity, before forming the slopes. Otherwise
            # even a spurious 1e-34 km/s yields a divergent ballistic dyad.
            zero_rows = np.all(abs(projector) <= 32 * np.finfo(float).eps, axis=1)
            projector[zero_rows] = 0.0
            for group in groups:
                velocities[group] = velocities[group] @ projector.T
        return velocities

    def _velocity_representative(self, q_cart):
        """Use phonopy's BZ address for the little-group projector only."""
        basis = self.primitive.reciprocal_lattice
        frac = q_cart @ np.linalg.inv(basis)
        if not np.any(np.isclose(abs(frac), 0.5, atol=1e-10, rtol=0)):
            return q_cart
        try:
            from phonopy.phonon.grid import BZGrid
        except ImportError as exc:
            raise ImportError(
                "Boundary velocity projection in r0_average needs phonopy "
                "with phonopy.phonon.grid.BZGrid. Install phonopy>=4.7.2."
            ) from exc

        if not hasattr(self, "_velocity_grid"):
            grid = BZGrid(self.mesh, lattice=self.primitive.lattice,
                          store_dense_gp_map=True)
            addresses = grid.addresses[grid.grg2bzg]
            self._velocity_grid = {
                tuple(a % self.mesh): a / self.mesh for a in addresses
            }
        index = tuple(np.rint(frac * self.mesh).astype(int) % self.mesh)
        reduced = self._velocity_grid[index]
        return (reduced - np.rint(reduced)) @ basis

    def _build_q_grid(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Constructs the primary reciprocal q-mesh and computes
        harmonic vibrational frequencies (THz), eigenvectors, and group velocities (km/s).

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            (grid_indices, q_frac_centered, q_cart, freqs, evecs, v_group)
        """
        n1, n2, n3 = self.mesh
        grid_indices = np.array(
            [
                [i1, i2, i3]
                for i1 in range(n1)
                for i2 in range(n2)
                for i3 in range(n3)
            ],
            dtype=int,
        )
        q_frac = (grid_indices + .5 * self._mesh_shift) / self.mesh
        q_frac_centered = q_frac - (q_frac > .5)
        q_cart = q_frac_centered @ self.primitive.reciprocal_lattice

        freqs, evecs = self._solve_q_points(q_cart)
        v_group = np.empty((self.num_q, self.num_branches, 3), dtype=np.float64)
        for iq, (q, w, ev) in enumerate(zip(q_cart, freqs, evecs)):
            v_group[iq] = self._compute_exact_group_velocities(q, w, ev.reshape(self.num_branches, -1))
        return grid_indices, q_frac_centered, q_cart, freqs, evecs, v_group

    def _solve_q_points(self, q_cart: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        freqs = np.empty((len(q_cart), self.num_branches), dtype=np.float64)
        evecs = np.empty((len(q_cart), self.num_prim, 3, self.num_branches), dtype=np.complex128)
        for iq, q in enumerate(q_cart):
            freqs[iq], modes = self.solver.solve_eigenvalues(q)
            evecs[iq] = modes.reshape(self.num_prim, 3, self.num_branches)
        return freqs, evecs

    def _precompute_ws_phase_table(self, q_cart_grid: np.ndarray) -> np.ndarray:
        """
        Precomputes the Wigner-Seitz equi-weighted phase factor:
            P(q_idx, j_prim, k_sc) = (1 / M) * sum_{m=1}^M exp(i * q . R_{j, k_sc}^{(m)})
        across all grid wavevectors.

        Parameters
        ----------
        q_cart_grid : np.ndarray
            Cartesian wavevectors of shape (num_samples, 3) in 1/Angstrom.

        Returns
        -------
        np.ndarray
            Complex phase lookup table of shape (num_samples, num_prim, num_sc_3rd).
        """
        phase_table = np.zeros(
            (len(q_cart_grid), self.num_prim, self.num_sc_3rd), dtype=np.complex128
        )
        for j_prim in range(self.num_prim):
            ws_j = self.ws_shifts_3rd[j_prim]
            for k_sc in range(self.num_sc_3rd):
                eq_r_vecs = ws_j[k_sc]  # Shape: (M_deg, 3)
                phases = np.exp(1j * (q_cart_grid @ eq_r_vecs.T))
                phase_table[:, j_prim, k_sc] = np.mean(phases, axis=1)
        # Preserve the original pair-table diagnostic for direct callers.
        self._prepare_joint_phases(q_cart_grid)
        rows = np.arange(len(q_cart_grid))
        self._joint_phase_k = self._phase_rows(rows, self._first_images)
        self._joint_phase_i = self._phase_rows(rows, self._second_images)
        return phase_table

    def _prepare_joint_phases(self, q_cart_grid):
        """Cache only distinct lattice phases, with a bounded on-demand path."""
        from ._geometry import joint_images

        key = (self.triplet_cutoff, self.scattering_memory_mb, self.ifc3_interpolation)
        if (
            self._phase_grid is not None and key == self._phase_key
            and np.array_equal(self._phase_grid, q_cart_grid)
        ):
            return
        periodic = np.asarray(self.supercell_3rd.pbc, dtype=bool)
        periods = self.supercell_3rd.lattice[periodic]
        turns = q_cart_grid @ periods.T / (2 * np.pi)
        commensurate = self.triplet_cutoff is None and np.allclose(
            turns, np.rint(turns), atol=1e-10, rtol=0
        )
        blocks, rk, ri, weights = [], [], [], []
        ambiguous = 0
        # Only warn on material blocks with nonunique phase factors.
        # Very small projections can populate formally empty distant shells.
        peak = np.max(np.abs(self.active_phi_mw), initial=0.0)
        basis = self.primitive.cartesian_coords
        for block, (j, k, i) in enumerate(zip(self.active_j, self.active_k_sc, self.active_i_sc)):
            if commensurate:
                # Every member of the joint image set has exactly the same
                # phase on this grid. No closest-image search is necessary.
                blocks.append(block)
                rk.append(self.r_shifts_3rd[k])
                ri.append(self.r_shifts_3rd[i])
                weights.append(1.0)
                continue
            if (np.max(np.abs(self.active_phi_mw[block])) > peak * 1e-6
                    and self.triplet_cutoff is None):
                for site in (k, i):
                    images = self.ws_shifts_3rd[j][site]
                    if len(images) > 1:
                        turns = q_cart_grid @ (images[1:] - images[0]).T / (2 * np.pi)
                        if np.any(np.abs(turns - np.rint(turns)) > 1e-8):
                            ambiguous += 1
                            break
            if self.ifc3_interpolation == "r0_average":
                # Average each outgoing leg independently about this origin.
                left = self.ws_shifts_3rd[j][k]
                right = self.ws_shifts_3rd[j][i]
                count = len(left) * len(right)
                for first in left:
                    for second in right:
                        blocks.append(block)
                        rk.append(first)
                        ri.append(second)
                        weights.append(1.0 / count)
                continue
            dk = basis[self.prim_idx_3rd[k]] - basis[j] + self.r_shifts_3rd[k]
            di = basis[self.prim_idx_3rd[i]] - basis[j] + self.r_shifts_3rd[i]
            pairs = joint_images(dk, di, self.supercell_3rd.lattice,
                                 cutoff=self.triplet_cutoff, shortest=True,
                                 pbc=self.supercell_3rd.pbc)
            if not pairs.size:
                raise ValueError(
                    f"Nonzero IFC3 block ({j}, {k}, {i}) has no image "
                    "within triplet_cutoff."
                )
            for sk, si in pairs:
                blocks.append(block)
                rk.append(self.r_shifts_3rd[k] + sk)
                ri.append(self.r_shifts_3rd[i] + si)
                weights.append(1.0 / len(pairs))
        self._tied_blocks = int(ambiguous)
        if ambiguous:
            warnings.warn(
                f"{ambiguous} active IFC3 blocks have tied periodic images "
                f"on this mesh. {self.ifc3_interpolation} interpolation is sensitive "
                "to the supercell. Compare a larger supercell before using "
                "linewidths or conductivity.",
                RuntimeWarning, stacklevel=2,
            )
        self._joint_blocks = np.asarray(blocks, dtype=int)
        self._joint_weights = np.asarray(weights)
        shifts = np.asarray(rk + ri).reshape(-1, 3)
        self._translations, addresses = np.unique(shifts, axis=0, return_inverse=True)
        self._first_images, self._second_images = np.split(addresses.reshape(-1), 2)
        self._phase_cache = None
        required = 16 * len(q_cart_grid) * len(self._translations)
        if required <= self.scattering_memory_mb * 1024**2 // 4:
            self._phase_cache = np.exp(1j * (q_cart_grid @ self._translations.T))
        self._phase_grid = q_cart_grid.copy()
        self._phase_key = key
        self._commensurate = commensurate
        # Images of each block are contiguous. Group blocks by their three
        # primitive sites once, retaining the original order within each group.
        self._image_starts = np.flatnonzero(np.diff(self._joint_blocks, prepend=-1))
        self._site_groups = []
        if blocks:
            sites = np.ravel_multi_index((self.active_j, self.active_kp, self.active_ip),
                                         (self.num_prim,) * 3)
            order = np.argsort(sites, kind="stable")
            for ids in np.split(order, np.flatnonzero(np.diff(sites[order])) + 1):
                self._site_groups.append(
                    (sites[ids[0]], ids, self.active_phi_mw[ids].reshape(-1, 27))
                )

    def _phase_rows(self, rows, images):
        """Gather phases only for the current batch of internal legs."""
        if self._phase_cache is not None:
            return self._phase_cache[rows[:, None], images]
        return np.exp(1j * (self._phase_grid[rows] @ self._translations.T))[:, images]

    def _compute_Fourier_phi3_qpair(
        self,
        iq1: int,
        iq2: int,
        phase_table: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluates the mass-weighted Fourier-transformed 3rd-order tensor W(j, b, kp, g, ip, a)
        at wavevector pair (iq1, iq2) in eV / (Angstrom^3 * amu^{3/2}).

        Parameters
        ----------
        iq1 : int
            Index of wavevector q'.
        iq2 : int
            Index of wavevector q''.
        phase_table : np.ndarray
            Precomputed phase table of shape (num_q, num_prim, num_sc_3rd).

        Returns
        -------
        np.ndarray
            Fourier tensor of shape (num_prim, 3, num_prim, 3, num_prim, 3).
        """
        return self._fourier_batch(np.array([iq1]), np.array([iq2]))[0]

    def _fourier_batch(self, first, second):
        """Average amplitudes before taking the squared matrix element."""
        direct = self._anchored_vertex(first, second)
        if self.ifc3_interpolation == "joint" or self._commensurate:
            return direct
        # In the cell-periodic gauge q0 = -q1-q2 modulo a reciprocal vector.
        # Swap both site and Cartesian indices back into the original order.
        direct += self._anchored_vertex(first, second, 1).transpose(0, 3, 4, 1, 2, 5, 6)
        direct += self._anchored_vertex(first, second, 2).transpose(0, 5, 6, 3, 4, 1, 2)
        return direct / 3.0

    def _anchored_vertex(self, first, second, anchor=0):
        """Transform the compact tensor with the first site fixed at the origin."""
        n = self.num_prim
        result = np.zeros((len(first), n**3, 27), dtype=np.complex128)
        if self._site_groups:
            cache = self._phase_cache
            native = _native.select(
                "phase_product", len(first) * len(self._first_images) >= 16384
            )
            if (native and isinstance(cache, np.ndarray) and cache.ndim == 2
                    and cache.dtype == np.complex128 and cache.flags.c_contiguous
                    and np.shape(first) == np.shape(second) == (len(first),)
                    and np.asarray(first).dtype == np.asarray(second).dtype == np.int64
                    and self._first_images.shape == self._second_images.shape
                    and self._first_images.ndim == 1
                    and self._first_images.dtype == self._second_images.dtype == np.int64):
                phases = np.empty((len(first), len(self._first_images)), complex)
                native(*phases.shape, *cache.shape, cache,
                       np.ascontiguousarray(first), np.ascontiguousarray(second),
                       np.ascontiguousarray(self._first_images),
                       np.ascontiguousarray(self._second_images), anchor, phases)
            else:
                phases = self._phase_rows(first, self._first_images)
                if anchor == 1:
                    phases *= self._phase_rows(second, self._first_images)
                    np.conjugate(phases, out=phases)
                other = self._phase_rows(second, self._second_images)
                if anchor == 2:
                    other *= self._phase_rows(first, self._second_images)
                    np.conjugate(other, out=other)
                phases *= other
                del other
            if not self._commensurate:
                phases *= self._joint_weights
                phases = np.add.reduceat(phases, self._image_starts, axis=1)
            for site, ids, blocks in self._site_groups:
                result[:, site] = phases[:, ids] @ blocks
        return result.reshape(len(first), n, n, n, 3, 3, 3).transpose(0, 1, 4, 2, 5, 3, 6)

    def _worker_kernel(self, prepare=_share):
        """Transfer only the prepared sparse vertex, never a dense IFC3 tensor."""
        kernel = copy(self)
        kernel.__dict__ = {
            name: getattr(self, name) for name in (
                "num_prim", "ifc3_interpolation", "sigma", "freq_reg", "_commensurate"
            )
        }
        for name in (
            "_phase_grid", "_phase_cache", "_first_images", "_second_images",
            "_translations", "_image_starts", "_joint_weights",
        ):
            setattr(kernel, name, prepare(getattr(self, name)))
        kernel._site_groups = [
            (site, prepare(ids), prepare(blocks)) for site, ids, blocks in self._site_groups
        ]
        return kernel

    def _target_rates(
        self, job, *, internal_freqs, internal_evecs, internal_valid, bose_n,
        inverse_sinh, images, valid_q, tetrahedra, batch_size, prefactor_gamma_thz,
    ):
        """Integrate one complete target q row, retaining serial branch sums.

        The leading mesh is always the target coset. The optional second
        coset adds internal partners only. Phase space is in inverse THz and
        linewidths are HWHM in THz, with no change to the momentum weights.
        """
        iq, partners, (seeds, forward, backward, restore, reverse) = job
        n_temp, num_internal_q, n_b = bose_n.shape
        w0 = internal_freqs[iq]
        ev0_vertex = internal_evecs[iq]
        active_s0 = internal_valid[iq]
        warned_negative_occ = False
        plus, minus = np.zeros(n_b), np.zeros(n_b)
        gamma = np.zeros((n_temp, n_b))
        normal = np.zeros_like(gamma)
        columns = None
        if inverse_sinh is not None:
            first = np.zeros((n_temp, len(seeds), n_b, n_b))
            second = np.zeros_like(first)
            columns = first, second, restore, reverse
        active = np.flatnonzero(valid_q[seeds] & valid_q[partners[seeds]])
        for start in range(0, len(active), batch_size):
            selected = active[start:start + batch_size]
            iq1 = seeds[selected]
            direct = forward[selected, None, None, None]
            swapped = backward[selected, None, None, None]
            iq2 = partners[iq1]
            is_normal = normal_mask(images, iq, iq1, iq2)
            w1 = internal_freqs[iq1, None, :, None]
            w2 = internal_freqs[iq2, None, None, :]
            valid_12 = internal_valid[iq1, :, None] & internal_valid[iq2, None, :]

            if tetrahedra is not None:
                delta_emi, delta_abs, delta_rev = tetrahedra.triplets(
                    w0, internal_freqs, iq1, partners
                )
            else:
                delta_emi = self._gaussian_delta(
                    w0[:, None, None] - w1 - w2, self.sigma
                )
                delta_abs = self._gaussian_delta(
                    w0[:, None, None] + w1 - w2, self.sigma
                )
                delta_rev = None
                if inverse_sinh is not None or np.any(swapped):
                    delta_rev = self._gaussian_delta(
                        w0[:, None, None] - w1 + w2, self.sigma
                    )

            mask_3d = active_s0[:, None, None] & valid_12[:, None, :, :]
            delta_emi = np.where(mask_3d, delta_emi, 0.0)
            delta_abs = np.where(mask_3d, delta_abs, 0.0)
            emission = delta_emi * (direct + swapped)
            absorption = delta_abs * direct
            signed = absorption
            if np.any(swapped):
                reverse_weight = np.where(mask_3d, delta_rev, 0.0) * swapped
                # Exchange flips n1 - n2 but leaves phase space positive.
                signed = absorption - reverse_weight
                absorption = absorption + reverse_weight

            minus += (
                0.5 * emission.sum(axis=(2, 3)).sum(axis=0) / num_internal_q
            )
            plus += absorption.sum(axis=(2, 3)).sum(axis=0) / num_internal_q

            if not self._site_groups:
                continue

            # Fourier coupling tensor W(j, b, kp, g, ip, a)
            w_fourier = self._fourier_batch(iq1, iq2)
            # Rotate the three legs by batched matrix products. With all
            # momenta incoming no eigenvector is complex conjugated.
            vertex = w_fourier.reshape(-1, n_b, n_b * n_b)
            vertex = ev0_vertex.reshape(n_b, n_b).T @ vertex
            vertex = vertex.reshape(-1, n_b, n_b, n_b)
            vertex = vertex @ internal_evecs[iq2].reshape(-1, 1, n_b, n_b)
            rotation = internal_evecs[iq1].reshape(-1, 1, n_b, n_b)
            vertex = rotation.swapaxes(2, 3) @ vertex
            v_sq = np.abs(vertex) ** 2
            del vertex, w_fourier

            # Denominator regularized strictly by independent `freq_reg` floor (prevents 1/w^3 singularity)
            denom = np.maximum(
                w0[:, None, None] * w1 * w2,
                self.freq_reg ** 3,
            )
            coupling_kernel = np.where(mask_3d, v_sq / denom, 0.0)

            if inverse_sinh is not None:
                collision_weight = prefactor_gamma_thz * coupling_kernel * (
                    delta_emi + delta_abs + delta_rev
                )
            for it in range(n_temp):
                if inverse_sinh is not None:
                    first[it, selected] = np.einsum(
                        "pstu,pu->pst", collision_weight, inverse_sinh[it, iq2]
                    )
                    second[it, selected] = np.einsum(
                        "pstu,pt->psu", collision_weight, inverse_sinh[it, iq1]
                    )
                n1_occ = bose_n[it, iq1]
                n2_occ = bose_n[it, iq2]

                # Emission Bose factor: (n1 + n2 + 1)
                occ_emi = n1_occ[:, None, :, None] + n2_occ[:, None, None, :] + 1.0
                # Absorption Bose factor: (n1 - n2), strictly physical without artificial clipping
                occ_abs = n1_occ[:, None, :, None] - n2_occ[:, None, None, :]

                # Audit non-resonant Gaussian tail artifacts
                if (
                    tetrahedra is None and not warned_negative_occ
                    and np.any((occ_abs * delta_abs) < -1e-2)
                ):
                    warned_negative_occ = True

                rate_matrix = coupling_kernel * (
                    occ_emi * emission + 2.0 * occ_abs * signed
                )
                pair_rates = np.sum(rate_matrix, axis=(2, 3))
                gamma[it] += prefactor_gamma_thz * pair_rates.sum(axis=0)
                normal[it] += (
                    prefactor_gamma_thz * pair_rates[is_normal].sum(axis=0)
                )

        return iq, plus, minus, gamma, normal, warned_negative_occ, columns

    def run(self) -> Dict[str, Any]:
        """
        Executes full Brillouin-zone three-phonon scattering integration on the
        uniform reciprocal mesh and computes RTA lattice thermal conductivity.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing q-points, frequencies, phase spaces, linewidths,
            relaxation times, and thermal conductivity tensors.
        """
        grid_label = "Monkhorst-Pack" if self.q_grid_type == "mp" else "Gamma-centered"
        sys.stdout.write(
            f">>> [ScatteringEngine] Solving harmonic eigenstates on {grid_label} "
            f"{self.mesh[0]}x{self.mesh[1]}x{self.mesh[2]} uniform q-mesh ({self.num_q} q-points)...\n"
        )
        sys.stdout.flush()

        if self.integration_method == "tetrahedron" and not all(self.primitive.pbc):
            raise ValueError(
                "Tetrahedron integration requires three periodic axes. "
                "Use integration_method=gaussian."
            )
        variances = (
            mass_variance(self.primitive.elements, self.mass_variances)
            if self.isotope_scattering else None
        )
        # The harmonic solver accepts in-place IFC2 and mass updates.
        self._rotations = None
        grid_idx, q_frac, q_cart, freqs, evecs, v_group = self._build_q_grid()
        internal_idx, partner_offset = grid_idx, 0
        internal_cart, internal_freqs, internal_evecs = q_cart, freqs, evecs
        if np.any(self._mesh_shift):
            # On even axes the MP coset is half-integer. The two internal
            # legs must then belong to opposite cosets. Average their two
            # assignments so exchange of the internal legs retains its weight.
            gamma_frac = grid_idx / self.mesh
            gamma_cart = (gamma_frac - (gamma_frac > .5)) @ self.primitive.reciprocal_lattice
            gamma_freqs, gamma_evecs = self._solve_q_points(gamma_cart)
            internal_cart = np.concatenate((q_cart, gamma_cart))
            internal_freqs = np.concatenate((freqs, gamma_freqs))
            internal_evecs = np.concatenate((evecs, gamma_evecs))
            internal_idx = np.tile(grid_idx, (2, 1))
            partner_offset = np.repeat([self.num_q, 0], self.num_q)
        if (
            type(self)._precompute_ws_phase_table
            is ThreePhononScatteringEngine._precompute_ws_phase_table
        ):
            self._prepare_joint_phases(internal_cart)
        else:
            self._precompute_ws_phase_table(internal_cart)

        num_internal_q = len(internal_freqs)
        n_temp = len(self.temperatures)
        n_b = self.num_branches

        bose_n = np.zeros((n_temp, num_internal_q, n_b), dtype=np.float64)
        valid_mask = freqs > self.freq_cutoff
        internal_valid = internal_freqs > self.freq_cutoff

        for it, temp in enumerate(self.temperatures):
            if temp == 0:
                continue
            x = (internal_freqs * HBAR_PLANCK_EV_PER_THZ) / (BOLTZMANN_CONSTANT_EV_K * temp)
            with np.errstate(over="ignore"):
                bose_n[it, internal_valid] = 1.0 / np.expm1(x[internal_valid])

        w_plus = np.zeros((self.num_q, n_b), dtype=np.float64)    # Absorption phase space (1/THz)
        w_minus = np.zeros((self.num_q, n_b), dtype=np.float64)   # Emission phase space (1/THz)
        gamma_thz = np.zeros((n_temp, self.num_q, n_b), dtype=np.float64)

        normal = np.zeros_like(gamma_thz)
        images = zone_images(internal_cart, self.primitive, self.mesh)

        # Linewidth prefactor under the current IFC3/eigenvector/frequency convention.
        # Checked against phono3py on the Si full-grid benchmark.
        # Analytical Phono3py Linewidth Unit Conversion Prefactor (into linear THz):
        # Each internal pair has weight 1/N_q, or 1/(2*N_q) when both coset assignments contribute.
        v_sq_to_si = (EV_TO_JOULE ** 2) / ((1e-30 ** 2) * (AMU_TO_KG ** 3))
        prefactor_gamma_thz = (
            (math.pi * HBAR_SI / (16.0 * float(num_internal_q)))
            * v_sq_to_si
            / ((2.0 * math.pi * 1e12) ** 5)
        )

        sys.stdout.write(
            f">>> [ScatteringEngine] Evaluating 3-phonon matrix elements & scattering rates "
            f"({len(self.active_phi_mw)} active IFC3 blocks)...\n"
        )
        sys.stdout.flush()

        tetrahedra = None
        if self.integration_method == "tetrahedron":
            tetrahedra = TetrahedronWeights(
                self.primitive.reciprocal_lattice, self.mesh, grid_idx, self.freq_cutoff
            )
        orbits = ScatteringMesh(self, grid_idx, internal_freqs, tetrahedra)
        warned_negative_occ = False

        # Bound the batch scratch space for large bases and many joint images.
        cache_bytes = 0 if self._phase_cache is None else self._phase_cache.nbytes
        available = self.scattering_memory_mb * 1024**2 - cache_bytes
        pair_bytes = 224 * n_b**3 + 96 * len(self._joint_blocks)
        if tetrahedra is not None:
            # Knot arrays and the intermediate cubic spline tables.
            pair_bytes += 24 * (448 * n_b**3 + 512 * n_b**2)
        collision = None
        if self.bte_solver == "iterative":
            collision = CollisionOperator(
                orbits, freqs, self.freq_cutoff, n_temp, available - pair_bytes
            )
            available -= collision.storage_bytes
            # 1/sinh(x/2) = 2 sqrt[n(x)(n(x)+1)], including T=0.
            inverse_sinh = 2 * np.sqrt(bose_n * (bose_n + 1))
        if available < pair_bytes:
            raise MemoryError(
                "A single three-phonon vertex exceeds the working budget. "
                f"Increase scattering_memory_mb to at least "
                f"{math.ceil(4 * pair_bytes / (3 * 1024**2))} MiB."
            )
        batch_size = min(256, available // pair_bytes)
        params = current_execution(getattr(self, "_execution_params", None))
        workers = min(max(params["num_workers"], mpi.size()), len(orbits.representatives))
        # Keep the serial vertex block size and summation order. Only whole
        # external rows may run concurrently. Charge in-flight BTE rows and
        # each process's scratch buffers to the same budget.
        scratch = min(batch_size, num_internal_q) * pair_bytes
        if collision is not None:
            scratch += 2 * n_temp * num_internal_q * n_b**2 * 8
        if workers > 1 and workers * scratch > available:
            raise MemoryError(
                "Concurrent q blocks exceed scattering_memory_mb. "
                "Increase the budget or reduce num_workers."
            )

        def jobs():
            for iq in orbits.representatives:
                # With all three wavevectors incoming, q'' = -q-q' modulo G.
                # The companion coset remains exact on an even MP mesh.
                indices = (-grid_idx[iq] - internal_idx - self._mesh_shift) % self.mesh
                partners = np.ravel_multi_index(indices.T, self.mesh) + partner_offset
                ordered = orbits.pairs(iq, partners)
                if np.any(valid_mask[iq]):
                    yield iq, partners, ordered

        kernel = self
        prepare = np.asarray
        if params["parallel_backend"] == "mpi":
            # MPI peers cannot dereference local shared-memory handles.
            kernel = self._worker_kernel(np.asarray)
        elif workers > 1:
            kernel = self._worker_kernel()
            prepare = _share
        else:
            params.update(num_workers=1, parallel_backend="serial")
        evaluate = partial(
            kernel._target_rates, internal_freqs=prepare(internal_freqs),
            internal_evecs=prepare(internal_evecs), bose_n=prepare(bose_n),
            internal_valid=prepare(internal_valid), images=images,
            valid_q=np.any(internal_valid, axis=1), tetrahedra=tetrahedra,
            inverse_sinh=prepare(inverse_sinh) if collision is not None else None,
            batch_size=batch_size, prefactor_gamma_thz=prefactor_gamma_thz,
        )
        for row in ordered_map(evaluate, jobs(), params):
            iq, plus, minus, rates, rates_normal, warned, columns = row
            w_plus[iq], w_minus[iq] = plus, minus
            gamma_thz[:, iq], normal[:, iq] = rates, rates_normal
            if warned and not warned_negative_occ:
                warnings.warn(
                    "[ScatteringEngine] Non-negligible negative (n1 - n2)*delta_abs "
                    "tail detected; consider reducing `smearing_width`.",
                    RuntimeWarning, stacklevel=2,
                )
                warned_negative_occ = True
            if collision is not None:
                first, second, restore, reverse = columns
                for it in range(n_temp):
                    collision.store(iq, it, first[it], second[it], restore, reverse)
                del first, second, columns
            del row
        del evaluate, kernel

        # Restore scalar rates to the full ordered mesh. The final tensor
        # contracts these with every actual velocity dyad, not a scalar weight.
        w_plus = w_plus[orbits.sources]
        w_minus = w_minus[orbits.sources]
        gamma_thz = gamma_thz[:, orbits.sources]
        normal = normal[:, orbits.sources]
        statistics = {
            "full_qpoints": self.num_q,
            "irreducible_qpoints": len(orbits.representatives),
            "mesh_operations": len(orbits.maps),
            "full_triplets": self.num_q * num_internal_q,
            "triplets_after_q": orbits.total_pairs,
            "irreducible_triplets": orbits.unique_pairs,
            "internal_exchange": orbits.exchange,
            "phase_cache_bytes": cache_bytes,
            "vertex_batch_size": batch_size,
            "distinct_translations": len(self._translations),
            "joint_images": len(self._joint_blocks),
        }
        print(
            f">>> [Symmetry] q points {self.num_q} -> {len(orbits.representatives)}, "
            f"ordered triplets {self.num_q * num_internal_q} -> {orbits.unique_pairs} "
            f"({100 * (1 - orbits.unique_pairs / (self.num_q * num_internal_q)):.2f}% "
            "saved). Full tensor uses all velocity dyads."
        )

        # An unresolved multiplet has one scalar linewidth in diagonal
        # RTA. Its trace average is invariant under unitary basis changes.
        for iq, bands in enumerate(freqs):
            for group in _multiplets(bands):
                if np.all(valid_mask[iq, group]):
                    for array in (gamma_thz, normal):
                        rates = array[:, iq, group]
                        rates[:] = rates.mean(axis=1, keepdims=True)

        # A negative linewidth is not a physical scattering rate. In particular,
        # finite-width Gaussian tails can turn the signed absorption kernel
        # negative. Do not silently clip appreciable negative values.
        valid_3d = np.broadcast_to(valid_mask[None, :, :], gamma_thz.shape)
        if np.any(~np.isfinite(gamma_thz)):
            raise FloatingPointError("Non-finite three-phonon linewidth encountered.")
        scale = max(1.0, float(np.max(np.abs(gamma_thz))))
        negative_tol = 1e-12 * scale
        significant_negative = valid_3d & (gamma_thz < -negative_tol)
        if np.any(significant_negative):
            sample = np.argwhere(significant_negative)[0]
            raise FloatingPointError(
                "Significantly negative three-phonon linewidth: "
                f"Gamma={gamma_thz[tuple(sample)]:.6e} THz at (T,q,branch)={tuple(sample)}. "
                "Check Bose factors, smearing width and Fourier conventions."
            )
        gamma_thz = np.where(gamma_thz < 0, 0.0, gamma_thz)
        intrinsic = gamma_thz
        isotope = np.zeros_like(freqs)
        if variances is not None:
            isotope = isotope_widths(
                self, freqs, evecs, variances, tetrahedra, batch_size
            )
            if not np.isfinite(isotope).all() or np.any(isotope < 0):
                raise FloatingPointError("Invalid elastic isotope linewidth.")
            gamma_thz = intrinsic + isotope[None]
        quartic = {}
        if self.input_fc4_file:
            from canvas.anharmonic.quartic import four_phonon_widths

            channels = four_phonon_widths(
                self, grid_idx, q_frac, freqs, evecs, bose_n
            )
            gamma_thz = gamma_thz + channels.sum(axis=0)
            quartic["four_phonon_channels_thz"] = channels
        speed = np.linalg.norm(v_group, axis=-1)  # km/s equals nm/ps.
        boundary = np.zeros_like(speed)
        if self.boundary_mfp_nm is not None:
            boundary[valid_mask] = speed[valid_mask] / (
                4 * np.pi * self.boundary_mfp_nm
            )
            gamma_thz = gamma_thz + boundary[None]
        tiny = valid_3d & (gamma_thz > 0) & (
            gamma_thz < np.finfo(float).eps * gamma_thz.max(axis=(1, 2), keepdims=True)
        )
        if np.any(tiny):
            warnings.warn(
                f"{np.count_nonzero(tiny)} positive linewidths are below machine "
                "precision relative to the peak. Check forbidden channels, "
                "mesh and broadening before interpreting lifetimes or conductivity.",
                RuntimeWarning, stacklevel=2,
            )

        # Gamma is the HWHM in cycles/ps. Tau = 1/(4*pi*Gamma).
        # Gamma=0 corresponds to infinite intrinsic lifetime, not zero.
        tau_ps = np.zeros_like(gamma_thz)
        positive = valid_3d & (gamma_thz > 0)
        np.divide(1.0, 4.0 * math.pi * gamma_thz,
                  out=tau_ps, where=positive)
        zero_scattering = valid_3d & (gamma_thz == 0)
        tau_ps[zero_scattering] = np.inf
        blocked = None
        if np.any(zero_scattering):
            blocked = self._ballistic_zero_axes(
                q_frac, freqs, zero_scattering.any(axis=0)
            )
            warnings.warn(
                f"{np.count_nonzero(zero_scattering)} valid mode-temperature entries "
                "have zero total linewidth. Their lifetimes are infinite; "
                "RTA conductivity may diverge unless extra scattering is introduced.",
                RuntimeWarning, stacklevel=2,
            )

        vol_ang3 = abs(float(np.linalg.det(self.primitive.lattice)))
        vol_m3 = vol_ang3 * 1e-30
        kappa_tensors = np.zeros((n_temp, 3, 3), dtype=np.float64)

        modal = np.zeros((*tau_ps.shape, 3, 3))
        paths = np.zeros_like(tau_ps)
        np.multiply(tau_ps, speed, out=paths, where=speed > 0)
        if blocked is not None:
            stationary = np.all(blocked | (v_group == 0), axis=2)
            paths[zero_scattering & stationary] = 0.0
        direction = self.transport_direction
        if direction is not None:
            direction = np.asarray(direction) / np.max(np.abs(direction))
            direction /= np.linalg.norm(direction)
            vectors = np.zeros((*tau_ps.shape, 3))
            if collision is None:
                np.multiply(v_group, tau_ps[..., None], out=vectors, where=v_group != 0)
                if blocked is not None:
                    vectors[zero_scattering[..., None] & blocked] = 0.0
        rta = np.zeros_like(kappa_tensors)
        iterations = np.zeros((n_temp, 3), dtype=int)
        residuals = np.zeros((n_temp, 3))
        for it, temp in enumerate(self.temperatures):
            if temp == 0:
                continue
            x = (freqs * HBAR_PLANCK_EV_PER_THZ) / (BOLTZMANN_CONSTANT_EV_K * temp)
            # Negative-exponent form avoids overflow and preserves the
            # low-temperature limit without a finite occupation floor.
            c_mode_jk = np.zeros_like(freqs)
            occupied = valid_mask & (x < 800.0)
            y = x[occupied]
            c_mode_jk[occupied] = (
                BOLTZMANN_CONSTANT_J_K * (y / np.expm1(-y)) ** 2 * np.exp(-y)
            )

            vg_ms = v_group * 1000.0
            if blocked is not None:
                vg_ms[zero_scattering[it, ..., None] & blocked] = 0.0
            tau_sec = tau_ps[it] * 1e-12

            # Mode weight: C_mode * tau / (N_q * V)
            # Handle infinite lifetimes without evaluating 0 * infinity (NaN).
            # A mode with nonzero C and nonzero velocity contributes a divergent
            # conductivity in the ideal intrinsic-only RTA model.
            ballistic = np.isinf(tau_sec) & (c_mode_jk > 0)
            finite_tau = np.where(np.isfinite(tau_sec), tau_sec, 0.0)
            weight = c_mode_jk * finite_tau / (float(self.num_q) * vol_m3)
            tensor = np.einsum("qs,qsa,qsb->ab", weight, vg_ms, vg_ms)
            if np.any(ballistic):
                vb = vg_ms[ballistic]
                for a in range(3):
                    for b in range(3):
                        prod = vb[:, a] * vb[:, b]
                        if np.any(prod > 0) and np.any(prod < 0):
                            tensor[a, b] = np.nan  # Ambiguous +inf/-inf sum.
                        elif np.any(prod > 0):
                            tensor[a, b] = np.inf
                        elif np.any(prod < 0):
                            tensor[a, b] = -np.inf
            rta[it] = tensor
            if collision is not None:
                driving = np.sqrt(c_mode_jk[:, :, None]) * vg_ms
                tensor, iterations[it], residuals[it] = collision.solve(
                    it, gamma_thz[it], driving, vol_m3, self.bte_tolerance,
                    self.bte_max_iterations,
                )
                print(
                    f">>> [Iterative BTE] {temp:g} K, iterations "
                    f"{iterations[it].tolist()}, max residual {residuals[it].max():.3e}"
                )
                block = driving[..., :, None] * collision.response[..., None, :]
                modal[it] = (block + block.swapaxes(-2, -1)) / (
                    8 * np.pi * 1e12 * vol_m3 * self.num_q
                )
            else:
                dyads = vg_ms[..., :, None] * vg_ms[..., None, :]
                modal[it] = weight[..., None, None] * dyads
                if np.any(ballistic):
                    signs = np.sign(dyads[ballistic])
                    modal[it, ballistic] = np.where(
                        signs == 0, 0, np.copysign(np.inf, signs)
                    )
            if direction is not None and collision is not None:
                scale = 4 * np.pi * 1e3 * np.sqrt(c_mode_jk[..., None])
                np.divide(collision.response, scale, out=vectors[it], where=scale > 0)
            kappa_tensors[it] = tensor

        from canvas.anharmonic.modal import transport_diagnostics

        statistics.update(transport_diagnostics(freqs, gamma_thz, modal, kappa_tensors))
        statistics["tied_image_blocks"] = getattr(self, "_tied_blocks", 0)
        mean_p3 = float(np.mean(w_plus + w_minus))
        sum_p3 = float(np.sum(w_plus + w_minus) / float(self.num_q))
        sys.stdout.write(
            f">>> [ScatteringEngine] 3-Phonon integration complete "
            f"(Mean Phase Space P3 = {mean_p3:.4e} THz^-1, Cell Sum P3 = {sum_p3:.4e} THz^-1).\n"
        )
        sys.stdout.flush()

        return {
            "symmetry_statistics": statistics,
            "q_frac": q_frac,
            "q_cart": q_cart,
            "frequencies_thz": freqs,
            "group_velocities_m_s": v_group * 1000.0,
            "velocity_unit": "m/s",
            "group_velocities_kms": v_group,  # Explicit legacy km/s alias.
            "w_plus_thz_inv": w_plus,
            "w_minus_thz_inv": w_minus,
            "total_phase_space": mean_p3,
            "mean_phase_space": mean_p3,
            "sum_phase_space": sum_p3,
            "temperatures": self.temperatures,
            "linewidths_thz": gamma_thz,
            "normal_linewidths_thz": normal,
            "umklapp_linewidths_thz": intrinsic - normal,
            "boundary_linewidths_thz": boundary,
            "boundary_mfp_nm": self.boundary_mfp_nm,
            "mode_kappa_tensors": modal,
            "mean_free_paths_nm": paths,
            **({"transport_direction": direction, "transport_vectors_nm": vectors}
               if direction is not None else {}),
            "atom_weights": atom_weights(evecs, freqs),
            **quartic,
            "three_phonon_linewidths_thz": intrinsic,
            "isotope_linewidths_thz": isotope,
            "mass_variances": variances,
            "ifc3_interpolation": self.ifc3_interpolation,
            "integration_method": self.integration_method,
            "lifetimes_ps": tau_ps,
            "kappa_tensors": kappa_tensors,
            "rta_kappa_tensors": rta,
            "bte_solver": self.bte_solver,
            "bte_iterations": iterations,
            "bte_residuals": residuals,
        }


__all__ = ["ThreePhononScatteringEngine"]
