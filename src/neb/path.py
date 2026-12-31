"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.path
Author: CANVAS Core Development Team

Theoretical Foundations & Algorithmic Mechanics:
================================================
1. Endpoint Alignment, Selective Dynamics & Minimum Image Convention (MIC):
   - Verifies chemical ordering, stoichiometric equivalence, and supercell lattice matching.
   - Resolves declarative AtomSelector constraints (select_atoms, select_species,
     select_x/y/z_range) and harmonizes structure.selective_mask across endpoints.
   - Maps endpoint coordinates into direct fractional space and unwraps periodic boundaries
     using the minimum-image shift vector:
         Delta s = (r_FS - r_IS) @ L^(-1)
         Delta s_MIC = Delta s - round(Delta s)
         r_FS_unwrapped = r_IS + Delta s_MIC @ L
   - Strictly pins frozen degrees of freedom (selective_mask == False) to initial state
     reference coordinates to prevent artificial substrate drift across the band.

2. Improved Tangent Formulation in Active Subspace (Henkelman-Jónsson, 2000):
   - Mitigates unphysical corner-cutting and kink instability along the discretized path.
   - Tangent difference vectors restricted strictly to mobile degrees of freedom M:
         tau_k^+ = M (*) MIC(R_{k+1} - R_k)
         tau_k^- = M (*) MIC(R_k - R_{k-1})
   - Energy-weighted directional tangent assignment:
         * If V_{k+1} > V_k > V_{k-1}:  tau_k = tau_k^+
         * If V_{k+1} < V_k < V_{k-1}:  tau_k = tau_k^-
         * If V_k is an energy extremum:
               dV_max = max(|V_{k+1} - V_k|, |V_{k-1} - V_k|)
               dV_min = min(|V_{k+1} - V_k|, |V_{k-1} - V_k|)
               tau_k = tau_k^+ * dV_max + tau_k^- * dV_min   (if V_{k+1} > V_{k-1})
               tau_k = tau_k^+ * dV_min + tau_k^- * dV_max   (if V_{k+1} < V_{k-1})
   - Normalization:
         tau_hat_k = tau_k / ||tau_k||_2

3. Decoupled Force Projection & Safe Climbing Image (CI-NEB) Formulation:
   - Masked true physical force:
         F_k^masked = M (*) F_k^true
   - For regular intermediate image k:
         F_perp = F_k^masked - (F_k^masked . tau_hat_k) * tau_hat_k
         F_spring = k_eff * (||tau_k^+|| - ||tau_k^-||) * tau_hat_k
         F_k^NEB = F_perp + F_spring
   - For climbing image CI (saddle-point ascent mode, guarded against monotonic endpoint collision):
         F_CI^NEB = F_CI^masked - 2 * (F_CI^masked . tau_hat_CI) * tau_hat_CI
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.selector import AtomSelector
from canvas.core.structure import Structure, read_poscar


class NEBEndpointLoader:
    """
    Validates, aligns, applies AtomSelector masks, and unwraps initial (IS) and
    final (FS) endpoint configurations under the Minimum Image Convention (MIC).
    """

    @staticmethod
    def _has_active_selector_params(params: Optional[Dict[str, Any]]) -> bool:
        """Checks whether any declarative AtomSelector criterion is explicitly configured."""
        if not params:
            return False
        selector_keys = (
            "select_atoms",
            "select_species",
            "select_x_range",
            "select_y_range",
            "select_z_range",
        )
        return any(
            params.get(k) is not None
            and str(params.get(k)).strip().lower() not in ("", "none", "null", "all", "*")
            for k in selector_keys
        )

    @classmethod
    def _to_structure(cls, item: Any, label: str) -> Structure:
        """
        Normalizes an input parameter into an authoritative Structure instance.

        Args:
            item (Any): In-memory Structure instance, duck-typed object, or filesystem path.
            label (str): Variable identifier used for debugging diagnostics.

        Returns:
            Structure: Initialized Structure instance.
        """
        # 1. Handle in-memory Structure or duck-typed representations
        if isinstance(item, Structure) or hasattr(item, "atomic_species"):
            return Structure.coerce(item).copy()

        # 2. Handle filesystem path references (str or Path)
        if isinstance(item, (str, Path)):
            raw_str = str(item).strip()

            # Guard against stringified Structure representations passed inadvertently
            if raw_str.startswith("Structure(") and raw_str.endswith(")"):
                raise ValueError(
                    f"[NEB Loader] {label} received a stringified Structure representation "
                    f"rather than a valid file path or object instance."
                )

            path = Path(raw_str).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"[NEB Loader] {label} file not found: '{path}'")

            if hasattr(Structure, "from_file"):
                return Structure.from_file(path, backend=None)

            try:
                from canvas.io.reader import read_structure
                return read_structure(path)
            except ImportError:
                return read_poscar(str(path))

        raise TypeError(
            f"[NEB Loader] {label} must be an instance of Structure or a valid file path, "
            f"received '{type(item).__name__}'."
        )

    @classmethod
    def load_and_unwrap(
        cls,
        initial_input: Union[str, Path, Structure, Any],
        final_input: Union[str, Path, Structure, Any],
        lattice_tol: float = 1e-4,
        use_mic: bool = True,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Structure, Structure]:
        """
        Validates stoichiometric symmetry, applies AtomSelector / selective dynamics masks,
        and unwraps endpoint coordinates across periodic boundaries.

        Args:
            initial_input (Union[str, Path, Structure, Any]): Initial state (IS) structure or path.
            final_input (Union[str, Path, Structure, Any]): Final state (FS) structure or path.
            lattice_tol (float): Maximum infinity-norm matrix threshold permitted
                between initial and final supercell matrices in Angstroms.
            use_mic (bool): Whether to apply Minimum Image Convention unwrapping.
            params (Optional[Dict[str, Any]]): Configuration dictionary containing optional
                AtomSelector filters (select_atoms, select_species, select_x/y/z_range).

        Returns:
            Tuple[Structure, Structure]:
                - init_struct (Structure): Validated starting reference structure.
                - final_struct (Structure): Unwrapped, continuous final structure with
                  frozen degrees of freedom strictly locked to init_struct.
        """
        init_struct = cls._to_structure(initial_input, "initial_input")
        final_struct = cls._to_structure(final_input, "final_input")

        # POSCAR stores no PBC flags. Preserve explicit flags from other inputs.
        if isinstance(final_input, (str, Path)):
            name = Path(final_input).resolve().name.lower()
            if not name.endswith((".xyz", ".extxyz", ".cif")) and (
                "poscar" in name or "contcar" in name or name.endswith(".vasp")
            ):
                final_struct.pbc = init_struct.pbc

        # 1. Assert stoichiometric atom count conservation
        if init_struct.num_atoms != final_struct.num_atoms:
            raise ValueError(
                f"[NEB Loader] Inconsistent atom counts: IS={init_struct.num_atoms} "
                f"vs FS={final_struct.num_atoms}."
            )

        if params and "auto" in (params.get("atom_mapping"), params.get("cell_mapping")):
            from canvas.neb.mapping import map_endpoint

            final_struct, mapping = map_endpoint(
                init_struct, final_struct, params, lattice_tol
            )
            final_struct.info["neb_mapping"] = mapping

        # 2. Verify identical elemental species identity and sequence ordering
        if list(init_struct.elements) != list(final_struct.elements):
            raise ValueError(
                f"[NEB Loader] Chemical species ordering mismatch between endpoints:\n"
                f"  IS: {init_struct.elements}\n"
                f"  FS: {final_struct.elements}"
            )

        # 3. Assert invariant supercell dimensions across stationary endpoints
        lat_diff = float(np.max(np.abs(init_struct.lattice - final_struct.lattice)))
        variable = (params or {}).get("variable_cell", False)
        if not variable and lat_diff > lattice_tol:
            raise ValueError(
                f"[NEB Loader] Supercell mismatch (||L_IS - L_FS||_inf = {lat_diff:.3e} Å > {lattice_tol:.1e} Å). "
                f"Fixed-cell atomic NEB requires identical cell dimensions."
            )

        if tuple(init_struct.pbc) != tuple(final_struct.pbc):
            raise ValueError("NEB endpoints require identical periodic boundaries")
        # Synchronize FS lattice exactly to IS lattice to avoid floating-point drift
        if not variable:
            final_struct.lattice = init_struct.lattice.copy()

        # 4. Resolve and harmonize selective_mask (POSCAR T/F flags + AtomSelector criteria)
        mask: Optional[np.ndarray] = None
        if init_struct.selective_mask is not None and final_struct.selective_mask is not None:
            mask = np.logical_and(
                np.asarray(init_struct.selective_mask, dtype=bool),
                np.asarray(final_struct.selective_mask, dtype=bool),
            )
        elif init_struct.selective_mask is not None:
            mask = np.asarray(init_struct.selective_mask, dtype=bool).copy()
        elif final_struct.selective_mask is not None:
            mask = np.asarray(final_struct.selective_mask, dtype=bool).copy()

        if cls._has_active_selector_params(params):
            selected_indices = AtomSelector.from_params(init_struct, params)
            selector_mask = np.zeros((init_struct.num_atoms, 3), dtype=bool)
            selector_mask[selected_indices, :] = True
            mask = selector_mask if mask is None else np.logical_and(mask, selector_mask)

        if mask is not None:
            if not variable and not np.any(mask):
                raise ValueError(
                    "[NEB Loader] Selective dynamics mask froze all atoms (0 mobile degrees of freedom)."
                )
            init_struct.selective_mask = mask.copy()
            final_struct.selective_mask = mask.copy()

        if variable:
            # BandCell handles unwrapping after removing rigid rotation.
            return init_struct, final_struct

        # 5. Execute Minimum Image Convention (MIC) unwrapping in direct fractional space
        lat = init_struct.lattice
        inv_lat = np.linalg.inv(lat)
        delta_frac = (final_struct.cartesian_coords - init_struct.cartesian_coords) @ inv_lat
        if use_mic:
            delta_frac_mic = (
                minimum_image(delta_frac @ lat, lat, init_struct.pbc) @ inv_lat
            )
        else:
            delta_frac_mic = delta_frac

        cart_disp = delta_frac_mic @ lat
        if mask is not None:
            # Strictly zero out displacements on frozen degrees of freedom
            cart_disp = np.where(mask, cart_disp, 0.0)

        final_struct.cartesian_coords = init_struct.cartesian_coords + cart_disp

        atom_distances = np.linalg.norm(cart_disp, axis=1)
        max_idx = int(np.argmax(atom_distances))
        n_mobile = (
            int(np.sum(np.any(mask, axis=1)))
            if mask is not None
            else init_struct.num_atoms
        )

        print(
            f">>> [NEB Loader] Endpoints aligned and unwrapped "
            f"(Mobile atoms: {n_mobile}/{init_struct.num_atoms})."
        )
        print(
            f">>> [NEB Loader] Maximum path displacement: Atom #{max_idx + 1} "
            f"({init_struct.elements[max_idx]}) -> {atom_distances[max_idx]:.4f} Å."
        )

        return init_struct, final_struct


class NEBForceEngine:
    """
    Evaluates unit tangents, resolves internal spring forces, and projects
    effective driving forces across the minimum energy path (MEP) while
    strictly respecting selective dynamics constraints.
    """

    def __init__(
        self,
        spring_constant: float = 5.0,
        climbing_image: bool = True,
        adaptive_springs: bool = True,
        k_min: float = 2.5,
        k_max: float = 7.5,
    ) -> None:
        """
        Initializes the NEB force projection mechanics engine.

        Args:
            spring_constant (float): Uniform elastic spring stiffness in eV/Å².
            climbing_image (bool): Enables automated Climbing Image (CI-NEB) inversion.
            adaptive_springs (bool): If True, dynamically scales spring constants with energy.
            k_min (float): Lower bound spring constant for low-energy images in eV/Å².
            k_max (float): Upper bound spring constant for transition-state images in eV/Å².
        """
        self.spring_k = float(spring_constant)
        self.climbing_image = bool(climbing_image)
        self.adaptive_springs = bool(adaptive_springs)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.segment_weights = None
        self.climbers = ()
        self.basins = ()

    @staticmethod
    def _mic_displacement(
        r_target: np.ndarray,
        r_source: np.ndarray,
        lattice: Optional[np.ndarray],
        inv_lattice: Optional[np.ndarray],
        selective_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes the Cartesian displacement vector (r_target - r_source) obeying MIC
        and restricted to mobile degrees of freedom.

        Args:
            r_target (np.ndarray): Target position array of shape (N, 3) in Angstroms.
            r_source (np.ndarray): Source position array of shape (N, 3) in Angstroms.
            lattice (Optional[np.ndarray]): Real-space basis matrix of shape (3, 3).
            inv_lattice (Optional[np.ndarray]): Inverted lattice basis matrix of shape (3, 3).
            selective_mask (Optional[np.ndarray]): Boolean mobility mask of shape (N, 3).

        Returns:
            np.ndarray: Shortest active Cartesian displacement vector under PBC.
        """
        diff = r_target - r_source
        if lattice is not None and inv_lattice is not None:
            diff = minimum_image(
                diff, lattice, getattr(lattice, "pbc", (True, True, True))
            )
        if selective_mask is not None:
            diff = np.where(selective_mask, diff, 0.0)
        return diff

    def evaluate_tangents(
        self,
        coords: List[np.ndarray],
        energies: np.ndarray,
        lattice: Optional[np.ndarray] = None,
        selective_mask: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Calculates normalized Henkelman-Jónsson improved tangent vectors under MIC.

        Uses one-sided difference vectors along positive or negative energy gradients,
        and energy-weighted linear combinations at saddle-point extrema.

        Args:
            coords (List[np.ndarray]): Discrete path configurations containing N+2 frames.
            energies (np.ndarray): 1D array of potential energies across all N+2 frames.
            lattice (Optional[np.ndarray]): Supercell lattice matrix for periodic wrapping.
            selective_mask (Optional[np.ndarray]): Boolean mobility mask of shape (N, 3).

        Returns:
            List[np.ndarray]: Normalized Cartesian unit tangents of shape (N_atoms, 3)
            for all N intermediate images.
        """
        num_intermediate = len(coords) - 2
        inv_lat = np.linalg.inv(lattice) if lattice is not None else None
        tangents: List[np.ndarray] = []

        for k in range(1, num_intermediate + 1):
            v_prev = float(energies[k - 1])
            v_curr = float(energies[k])
            v_next = float(energies[k + 1])

            tau_plus = self._mic_displacement(
                coords[k + 1], coords[k], lattice, inv_lat, selective_mask
            )
            tau_minus = self._mic_displacement(
                coords[k], coords[k - 1], lattice, inv_lat, selective_mask
            )

            if v_next > v_curr > v_prev:
                tau = tau_plus
            elif v_next < v_curr < v_prev:
                tau = tau_minus
            else:
                dv_max = max(abs(v_next - v_curr), abs(v_prev - v_curr))
                dv_min = min(abs(v_next - v_curr), abs(v_prev - v_curr))

                if math.isclose(dv_max, 0.0, abs_tol=1e-12):
                    # Fallback to bisector of normalized chords when energies are degenerate
                    n_p = float(np.linalg.norm(tau_plus))
                    n_m = float(np.linalg.norm(tau_minus))
                    u_p = tau_plus / n_p if n_p > 1e-12 else tau_plus
                    u_m = tau_minus / n_m if n_m > 1e-12 else tau_minus
                    tau = u_p + u_m
                elif v_next > v_prev:
                    tau = tau_plus * dv_max + tau_minus * dv_min
                else:
                    tau = tau_plus * dv_min + tau_minus * dv_max

            if selective_mask is not None:
                tau = np.where(selective_mask, tau, 0.0)

            norm_tau = float(np.linalg.norm(tau))
            if norm_tau < 1e-12:
                tangents.append(np.zeros_like(tau))
            else:
                tangents.append(tau / norm_tau)

        return tangents

    def project_forces(
        self,
        coords: List[np.ndarray],
        energies: np.ndarray,
        true_forces: List[np.ndarray],
        climbing_active: bool,
        lattice: Optional[np.ndarray] = None,
        selective_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
        """
        Projects driving NEB forces and isolates perpendicular physical forces.

        Performs:
            1. Improved tangent determination via energy weighting in active subspace.
            2. Identification of the instantaneous transition-state candidate (climbing index).
            3. Verification that the climbing candidate is not monotonically lower than an
               immediately adjacent stationary endpoint (prevents endpoint collision).
            4. Decomposition into perpendicular physical force and parallel spring components.
            5. Inversion of parallel force for the climbing image to drive it to the saddle point.

        Args:
            coords (List[np.ndarray]): Full sequence of atomic coordinates (N+2 frames).
            energies (np.ndarray): Evaluated potential energies across all path replicas.
            true_forces (List[np.ndarray]): Unprojected physical forces from potential engine.
            climbing_active (bool): Flag toggling climbing image force inversion.
            lattice (Optional[np.ndarray]): Supercell lattice basis for MIC displacement evaluation.
            selective_mask (Optional[np.ndarray]): Boolean mobility mask of shape (N_atoms, 3).

        Returns:
            Tuple[List[np.ndarray], List[np.ndarray], int]:
                - projected_forces (List[np.ndarray]): Composite driving forces applied to intermediate images.
                - perp_forces (List[np.ndarray]): True perpendicular physical forces used for convergence audits.
                - climb_idx (int): 1-based index corresponding to the highest-energy intermediate image.
        """
        num_intermediate = len(coords) - 2
        inv_lat = np.linalg.inv(lattice) if lattice is not None else None
        tangents = self.evaluate_tangents(
            coords, energies, lattice=lattice, selective_mask=selective_mask
        )

        # Identify intermediate image possessing maximum potential energy
        intermediate_energies = energies[1:-1]
        top = np.max(intermediate_energies)
        # Resolve roundoff ties before assigning the climbing force.
        tol = 16 * np.finfo(float).eps * max(1., abs(top))
        climb_idx = int(np.flatnonzero(top - intermediate_energies <= tol)[0]) + 1

        # Guard against climbing into a higher-energy stationary endpoint (monotonic slope)
        is_valid_interior_peak = bool(
            energies[climb_idx] >= energies[climb_idx - 1] - 1e-6
            and energies[climb_idx] >= energies[climb_idx + 1] - 1e-6
        )
        if self.climbers and climbing_active:
            # All these images climb. Report the first among numerically
            # equal maxima without changing the energy or any climbing force.
            top = max(energies[k] for k in self.climbers)
            tol = 16 * np.finfo(float).eps * max(1., abs(top))
            climb_idx = min(k for k in self.climbers if top - energies[k] <= tol)
        effective_climbing = bool(
            self.climbing_image and climbing_active and is_valid_interior_peak
        )

        e_max = float(np.max(energies))
        e_ref = float(max(energies[0], energies[-1]))
        de_span = max(e_max - e_ref, 1e-6)

        projected_forces: List[np.ndarray] = []
        perp_forces: List[np.ndarray] = []

        for i, k in enumerate(range(1, num_intermediate + 1)):
            f_true = true_forces[k]
            if selective_mask is not None:
                f_true = np.where(selective_mask, f_true, 0.0)

            tau_hat = tangents[i]

            # Parallel component magnitude along the unit tangent
            f_parallel_mag = float(np.sum(f_true * tau_hat))

            # Perpendicular physical force: F_perp = F_true - (F_true . tau) * tau
            f_perp = f_true - f_parallel_mag * tau_hat
            if selective_mask is not None:
                f_perp = np.where(selective_mask, f_perp, 0.0)
            perp_forces.append(f_perp)

            if climbing_active and k in self.basins:
                # Shared segment endpoints descend the true energy (or enthalpy).
                f_neb = f_true.copy()
            elif (climbing_active and k in self.climbers) or (
                effective_climbing and k == climb_idx
            ):
                if self.climbers and np.linalg.norm(tau_hat) < 0.5:
                    raise ValueError("Degenerate multi-CI tangent")
                # Climbing Image: F_CI = F_true - 2 * (F_true . tau) * tau
                f_neb = f_true - 2.0 * f_parallel_mag * tau_hat
            else:
                # Dynamic scaling of spring constant according to relative energy elevation
                if self.adaptive_springs and (energies[k] > e_ref):
                    k_eff = self.k_max - (self.k_max - self.k_min) * (
                        (e_max - energies[k]) / de_span
                    )
                elif self.adaptive_springs:
                    k_eff = self.k_min
                else:
                    k_eff = self.spring_k

                # Inter-image displacements evaluated under Minimum Image Convention
                d_plus_vec = self._mic_displacement(
                    coords[k + 1], coords[k], lattice, inv_lat, selective_mask
                )
                d_minus_vec = self._mic_displacement(
                    coords[k], coords[k - 1], lattice, inv_lat, selective_mask
                )
                dist_plus = float(np.linalg.norm(d_plus_vec))
                dist_minus = float(np.linalg.norm(d_minus_vec))

                # Spring force: F_spring = k * (||tau^+|| - ||tau^-||) * tau
                if self.segment_weights is not None:
                    dist_plus *= self.segment_weights[k]
                    dist_minus *= self.segment_weights[k - 1]
                f_spring = k_eff * (dist_plus - dist_minus) * tau_hat
                f_neb = f_perp + f_spring

            if selective_mask is not None:
                f_neb = np.where(selective_mask, f_neb, 0.0)

            projected_forces.append(f_neb)

        return projected_forces, perp_forces, climb_idx


import math

__all__ = ["NEBEndpointLoader", "NEBForceEngine"]
