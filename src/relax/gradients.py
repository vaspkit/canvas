"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.gradients
Author: CANVAS Core Development Team

Theoretical Foundations & Tensor Calculus:
==========================================
1. Thermodynamic Enthalpy & Hydrostatic External Stress:
   Under an applied hydrostatic pressure P_ext, the thermodynamic
   driving stress tensor is:
       sigma_total = sigma_int - sigma_ext
   where for purely hydrostatic loading, sigma_ext = -P_ext * I_3, recovering:
       sigma_total = sigma_int + P_ext * I_3
   A fixed deviatoric Cauchy load has no defined conservative work potential
   in this interface and is rejected before optimization.

2. Direct Lattice (9-DOF) vs. Logarithmic Frechet Strain (6-DOF) Gradients:
   a) Direct 9-DOF Parameterization ('direct'):
      Optimizes the 9 components of the direct lattice matrix L = [a, b, c]^T:
          dH / dL = V * L^{-T} @ sigma_total

   b) Rotation-Free 6-DOF Frechet Strain Parameterization ('frechet'):
      Parameterizes cell deformation via the matrix exponential of a symmetric
      logarithmic strain tensor epsilon = epsilon^T relative to reference lattice L_0:
          L(epsilon) = L_0 @ exp(epsilon)
      Because epsilon is symmetric, the 3 antisymmetric rigid-body rotational zero-modes
      are analytically eliminated. Using the directional Frechet derivative of the
      matrix exponential exp(epsilon), the gradient with respect to the 6 independent
      Voigt strain components [eps_xx, eps_yy, eps_zz, sqrt(2)*eps_yz, sqrt(2)*eps_xz, sqrt(2)*eps_xy]
      is evaluated exactly.

3. Space-Group Symmetry Projection (SymmetryProjector):
   Given the crystal symmetry group G = { (W_m, w_m) | m = 1..M } of the initial
   reference configuration (where W_m is the 3x3 fractional rotation matrix, R_m is
   the corresponding Cartesian orthogonal rotation matrix, and pi_m(i) is the atom
   permutation mapping site i under operation m):
   - Symmetrized Cartesian Forces:
         F_i^{sym} = (1 / M) * sum_{m=1}^{M} R_m^T @ F_{pi_m(i)}
   - Symmetrized Cauchy Stress Tensor:
         sigma^{sym} = (1 / M) * sum_{m=1}^{M} R_m^T @ sigma @ R_m
   - Symmetrized Metric Tensor:
         G^{sym} = (1 / M) * sum_{m=1}^{M} W_m^T @ (L @ L^T) @ W_m
   This projection strictly confines the optimization trajectory to the invariant
   subspace of the initial crystallographic space group.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.linalg import expm, expm_frechet, logm

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure


# ==============================================================================
# Stress & Strain Voigt-Tensor Conversion Utilities
# ==============================================================================

def _normalize_stress_tensor(stress: Optional[Union[np.ndarray, Sequence[float]]]) -> np.ndarray:
    """
    Normalizes an arbitrary virial stress input (None, 6-element Voigt vector,
    or 3x3 matrix) into a canonical 3x3 symmetric Cauchy stress tensor.

    Args:
        stress: Raw stress array (in eV/A^3 or GPa depending on context).

    Returns:
        np.ndarray: Canonical (3, 3) symmetric floating-point stress matrix.
    """
    if stress is None:
        return np.zeros((3, 3), dtype=np.float64)

    arr = np.asarray(stress, dtype=np.float64)
    if arr.shape == (3, 3):
        return 0.5 * (arr + arr.T)
    if arr.size == 9:
        mat = arr.reshape((3, 3))
        return 0.5 * (mat + mat.T)
    if arr.size == 6:
        v = arr.flatten()
        # Standard Voigt order: [xx, yy, zz, yz, xz, xy]
        return np.array(
            [
                [v[0], v[5], v[4]],
                [v[5], v[1], v[3]],
                [v[4], v[3], v[2]],
            ],
            dtype=np.float64,
        )
    return np.zeros((3, 3), dtype=np.float64)


def resolve_target_stress_au(
    target_p_gpa: float = 0.0,
    external_stress_gpa: Optional[Union[np.ndarray, Sequence[float]]] = None,
) -> np.ndarray:
    """
    Constructs the target equilibrium internal Cauchy stress tensor sigma_target (in eV/A^3).
    At mechanical equilibrium, sigma_int == sigma_target.
    Under isotropic hydrostatic pressure P_ext > 0 (compression), sigma_target = -P_ext * I_3.
    If an explicit external_stress tensor is provided (in GPa), it overrides target_p_gpa.
    """
    if external_stress_gpa is not None:
        sigma_ext_gpa = _normalize_stress_tensor(external_stress_gpa)
        isotropic = np.trace(sigma_ext_gpa) / 3.0 * np.eye(3)
        if not np.allclose(sigma_ext_gpa, isotropic, rtol=1e-12, atol=1e-12):
            raise NotImplementedError(
                "A fixed deviatoric Cauchy load has no defined conservative objective here; use hydrostatic target_pressure"
            )
        return sigma_ext_gpa / EV_PER_ANGSTROM_CUBED_TO_GPA

    p_ext_au = float(target_p_gpa) / EV_PER_ANGSTROM_CUBED_TO_GPA
    return -p_ext_au * np.eye(3, dtype=np.float64)


def low_dimensional_cell_residual(struct, stress, axes, periodic_dimension):
    """Return the maximum principal surface stress (N/m) or axial force (nN)."""
    lattice = np.asarray(struct.lattice, dtype=float)
    periodic = lattice[np.asarray(struct.pbc, dtype=bool)]
    active = lattice[list(axes)]
    measure = (
        np.linalg.norm(np.cross(*periodic))
        if periodic_dimension == 2 else np.linalg.norm(periodic[0])
    )
    basis, _ = np.linalg.qr(active.T, mode="reduced")
    projected = basis.T @ stress @ basis
    conversion = 16.02176634 if periodic_dimension == 2 else 1.602176634
    if not np.all(np.isfinite(projected)) or not np.isfinite(measure) or measure <= 0:
        return float("inf")
    return float(
        np.max(np.abs(np.linalg.eigvalsh(projected)))
        * (struct.volume / measure) * conversion
    )


def symmetric_tensor_to_mandel_voigt(mat: np.ndarray) -> np.ndarray:
    """
    Maps a 3x3 symmetric tensor into a 6-element Mandel-Voigt vector:
        [T_xx, T_yy, T_zz, sqrt(2)*T_yz, sqrt(2)*T_xz, sqrt(2)*T_xy]
    preserving the Frobenius inner product: sum_{ij} A_ij B_ij == v_A . v_B.
    """
    s2 = np.sqrt(2.0)
    return np.array(
        [
            mat[0, 0],
            mat[1, 1],
            mat[2, 2],
            s2 * 0.5 * (mat[1, 2] + mat[2, 1]),
            s2 * 0.5 * (mat[0, 2] + mat[2, 0]),
            s2 * 0.5 * (mat[0, 1] + mat[1, 0]),
        ],
        dtype=np.float64,
    )


def mandel_voigt_to_symmetric_tensor(vec: np.ndarray) -> np.ndarray:
    """
    Inverts a 6-element Mandel-Voigt vector back into a 3x3 symmetric matrix.
    """
    is2 = 1.0 / np.sqrt(2.0)
    return np.array(
        [
            [vec[0], is2 * vec[5], is2 * vec[4]],
            [is2 * vec[5], vec[1], is2 * vec[3]],
            [is2 * vec[4], is2 * vec[3], vec[2]],
        ],
        dtype=np.float64,
    )


def pack_frechet_strain(lattice: np.ndarray, ref_lattice: np.ndarray) -> np.ndarray:
    """
    Computes the 6-DOF logarithmic strain vector (scaled by V_0^(1/3)) relating
    the current lattice L to the reference lattice L_0 via L = L_0 @ exp(epsilon).
    """
    return _pack_frechet_strain(lattice, ref_lattice, legacy_origin=False)


def _pack_frechet_strain(
    lattice: np.ndarray, ref_lattice: np.ndarray, *, legacy_origin: bool
) -> np.ndarray:
    """Retain solve-based roundoff only for replaying previous trial sequences."""
    v0_cbrt = float(np.cbrt(abs(np.linalg.det(ref_lattice))))
    deform_grad = np.linalg.solve(ref_lattice, lattice)
    # log(U) is exactly zero at L = L0. Roundoff in solve(L0, L0) can
    # otherwise move the first trial by one ulp and miss the geometry cache.
    # Keep the solve above to reject singular cells. Never round a real strain.
    if (
        not legacy_origin
        and deform_grad.shape == (3, 3)
        and np.isfinite(v0_cbrt)
        and np.array_equal(lattice, ref_lattice)
    ):
        return np.zeros(6, dtype=np.float64)
    # Polar decomposition to extract the pure symmetric right stretch tensor U
    u_sq = deform_grad.T @ deform_grad
    eigvals, eigvecs = np.linalg.eigh(u_sq)
    eigvals = np.maximum(eigvals, 1e-12)
    log_u = eigvecs @ np.diag(0.5 * np.log(eigvals)) @ eigvecs.T
    return symmetric_tensor_to_mandel_voigt(log_u) * v0_cbrt


def unpack_frechet_strain(
    strain_vec: np.ndarray,
    ref_lattice: np.ndarray,
    lat_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Reconstructs the 3x3 direct lattice matrix L = L_0 @ exp(epsilon) from a
    scaled 6-DOF Mandel-Voigt logarithmic strain vector.
    """
    v0_cbrt = float(np.cbrt(abs(np.linalg.det(ref_lattice))))
    eps_mat = mandel_voigt_to_symmetric_tensor(strain_vec / max(v0_cbrt, 1e-8))
    if lat_mask is not None:
        eps_mat = np.where(lat_mask, eps_mat, 0.0)
        eps_mat = 0.5 * (eps_mat + eps_mat.T)
    new_lat = ref_lattice @ expm(eps_mat)
    if lat_mask is not None:
        new_lat = np.where(lat_mask, new_lat, ref_lattice)
    return new_lat


def frechet_strain_gradient(
    lattice: np.ndarray,
    ref_lattice: np.ndarray,
    total_stress: np.ndarray,
    lat_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Computes the exact analytical gradient dH / d(strain_vec) in the 6-DOF
    Mandel-Voigt logarithmic strain representation (pre-scaled by 1 / V_0^(1/3)
    so that multiplying by V_0^(1/3) in optimizer yields exact chain-rule parity).
    """
    deformation = np.linalg.solve(ref_lattice, lattice)
    if not np.allclose(deformation, deformation.T, atol=1e-10, rtol=1e-10):
        raise ValueError(
            "Frechet cell requires a symmetric stretch relative to its reference"
        )
    values, vectors = np.linalg.eigh(0.5 * (deformation + deformation.T))
    if np.any(values <= 0):
        raise ValueError("Frechet stretch must be positive definite")
    epsilon = (vectors * np.log(values)) @ vectors.T
    cell_vol = abs(float(np.linalg.det(lattice)))
    lattice_gradient = cell_vol * np.linalg.inv(lattice).T @ total_stress
    gradient = np.empty(6)
    for index in range(6):
        unit = np.eye(6)[index]
        direction = mandel_voigt_to_symmetric_tensor(unit)
        if lat_mask is not None:
            direction = np.where(lat_mask, direction, 0.0)
        tangent = ref_lattice @ expm_frechet(epsilon, direction, compute_expm=False)
        if lat_mask is not None:
            tangent = np.where(lat_mask, tangent, 0.0)
        gradient[index] = np.sum(lattice_gradient * tangent)
    return gradient


# ==============================================================================
# Crystallographic Space-Group Symmetry Projector
# ==============================================================================

class SymmetryProjector:
    """
    Detects crystallographic space-group operations of the initial structure and
    projects atomic forces, Cauchy stress tensors, and lattice deformations onto
    the symmetric invariant subspace.
    """

    def __init__(self, init_struct: Structure, symmetry_tol: float = 1e-3) -> None:
        """
        Initializes the symmetry projector and extracts space-group operations.

        Args:
            init_struct (Structure): Reference initial crystal configuration.
            symmetry_tol (float): Cartesian distance tolerance in Angstroms.
        """
        self.symmetry_tol: float = float(symmetry_tol)
        self.num_atoms: int = init_struct.num_atoms
        self.frac_rotations: List[np.ndarray] = []
        self.cart_rotations: List[np.ndarray] = []
        self.translations: List[np.ndarray] = []
        self.atom_permutations: List[np.ndarray] = []
        self.spacegroup_symbol: str = "P1"

        self._detect_symmetry(init_struct)

    @property
    def num_operations(self) -> int:
        """Returns the total number of detected space-group symmetry operations."""
        return len(self.cart_rotations)

    def _detect_symmetry(self, struct: Structure) -> None:
        """
        Extracts symmetry operations via spglib if available, falling back to an
        exact built-in crystallographic lattice & basis automorphism finder.
        """
        lattice = struct.lattice
        frac = np.mod(struct.frac_coords, 1.0)
        elements = struct.elements
        unique_els = sorted(list(set(elements)))
        numbers = [unique_els.index(el) + 1 for el in elements]

        # 1. Try spglib for fast C-level space-group identification
        try:
            import spglib
            cell = (lattice, frac, numbers)
            dataset = spglib.get_symmetry_dataset(cell, symprec=self.symmetry_tol)
            if dataset is not None:
                self.spacegroup_symbol = str(getattr(dataset, "international", dataset.get("international", "Symm")))
                rots = getattr(dataset, "rotations", dataset.get("rotations", []))
                trans = getattr(dataset, "translations", dataset.get("translations", []))
                self._register_operations(struct, rots, trans)
                if self.num_operations > 0:
                    return
        except Exception:
            pass

        # 2. Pure-NumPy exact point-group & fractional translation search
        self._detect_symmetry_native(struct)

    def _register_operations(
        self,
        struct: Structure,
        rots: Sequence[np.ndarray],
        trans: Sequence[np.ndarray],
    ) -> None:
        """
        Builds Cartesian rotation matrices and atom site permutation tables for each
        valid space-group operation (W, w).
        """
        lat = struct.lattice
        inv_lat = np.linalg.inv(lat)
        periodic = np.asarray(struct.pbc, dtype=bool)
        frac = np.array(struct.frac_coords, dtype=np.float64, copy=True)
        frac[:, periodic] = np.mod(frac[:, periodic], 1.0)
        elements = struct.elements

        for w_int, t_frac in zip(rots, trans):
            w_mat = np.asarray(w_int, dtype=np.float64)
            t_vec = np.asarray(t_frac, dtype=np.float64)
            if not np.all(periodic):
                # Use only operations preserving the actual periodic subspace.
                cross = periodic[:, None] != periodic[None, :]
                if np.any(w_mat[cross] != 0.0):
                    continue
                # Spglib translations are modulo the full cell. Open axes need
                # one common affine shift, not independent periodic atom images.
                t_vec = t_vec.copy()
                center = np.mean(frac, axis=0)
                shift = center - center @ w_mat.T - t_vec
                t_vec[~periodic] += np.rint(shift[~periodic])

            # Row-vector convention: S' = S @ W^T + t  =>  R' = R @ (L^{-1} @ W^T @ L) + t @ L
            r_cart = inv_lat @ w_mat.T @ lat
            # Enforce strict orthogonality via polar SVD projection
            u_svd, _, vt_svd = np.linalg.svd(r_cart)
            r_orth = u_svd @ vt_svd

            # Find atom permutation pi_m(i) = j such that S_i @ W^T + t == S_j (mod 1)
            transformed = frac @ w_mat.T + t_vec
            transformed[:, periodic] = np.mod(transformed[:, periodic], 1.0)
            perm = np.full(self.num_atoms, -1, dtype=np.int64)

            for i in range(self.num_atoms):
                df = frac - transformed[i]
                df[:, periodic] -= np.round(df[:, periodic])
                d_cart = np.linalg.norm(df @ lat, axis=1)
                matches = np.where((d_cart <= self.symmetry_tol * 2.5) & (np.array(elements) == elements[i]))[0]
                if len(matches) == 0:
                    break
                perm[i] = int(matches[np.argmin(d_cart[matches])])

            if np.all(perm >= 0) and len(set(perm.tolist())) == self.num_atoms:
                self.frac_rotations.append(w_mat)
                self.cart_rotations.append(r_orth)
                self.translations.append(t_vec)
                self.atom_permutations.append(perm)

    def _detect_symmetry_native(self, struct: Structure) -> None:
        """
        Self-contained pure-NumPy space-group finder: enumerates integer unimodular
        matrices W in GL(3, Z) preserving the lattice metric G = L @ L^T.
        """
        lat = struct.lattice
        metric = lat @ lat.T
        frac = np.mod(struct.frac_coords, 1.0)
        elements = struct.elements

        # Generate candidate rows from {-1, 0, 1}^3
        grid = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
        valid_rows = [row for row in grid if np.any(row != 0)]

        point_ops: List[np.ndarray] = []
        for r0 in valid_rows:
            for r1 in valid_rows:
                for r2 in valid_rows:
                    w = np.array([r0, r1, r2], dtype=np.float64)
                    if abs(abs(np.linalg.det(w)) - 1.0) > 1e-5:
                        continue
                    # Fractional columns transform as s'=W s, hence W^T G W=G.
                    if np.max(np.abs(w.T @ metric @ w - metric)) <= self.symmetry_tol * 10.0:
                        point_ops.append(w)

        rots_found: List[np.ndarray] = []
        trans_found: List[np.ndarray] = []

        # Pivot on atom 0 to determine candidate fractional translations
        el0 = elements[0]
        same_species_indices = [j for j, el in enumerate(elements) if el == el0]

        for w in point_ops:
            rot_f0 = frac[0] @ w.T
            for j in same_species_indices:
                cand_t = np.mod(frac[j] - rot_f0, 1.0)
                transformed = np.mod(frac @ w.T + cand_t, 1.0)

                all_matched = True
                for i in range(self.num_atoms):
                    df = frac - transformed[i]
                    df -= np.round(df)
                    d_cart = np.linalg.norm(df @ lat, axis=1)
                    if not np.any((d_cart <= self.symmetry_tol * 1.5) & (np.array(elements) == elements[i])):
                        all_matched = False
                        break

                if all_matched:
                    rots_found.append(w)
                    trans_found.append(cand_t)

        if rots_found:
            self._register_operations(struct, rots_found, trans_found)
            self.spacegroup_symbol = f"Symm({self.num_operations} ops)"
        else:
            # Identity fallback
            self.frac_rotations = [np.eye(3, dtype=np.float64)]
            self.cart_rotations = [np.eye(3, dtype=np.float64)]
            self.translations = [np.zeros(3, dtype=np.float64)]
            self.atom_permutations = [np.arange(self.num_atoms, dtype=np.int64)]
            self.spacegroup_symbol = "P1 (1 op)"

    def symmetrize_forces(self, forces: np.ndarray) -> np.ndarray:
        """
        Projects Cartesian atomic forces onto the space-group invariant subspace:
            F_i^{sym} = (1 / M) * sum_{m=1}^{M} F_{pi_m(i)} @ R_m^T
        (and removes net center-of-mass drift).
        """
        if self.num_operations <= 1:
            return forces - np.mean(forces, axis=0, keepdims=True)

        f_sym = np.zeros_like(forces, dtype=np.float64)
        for r_orth, perm in zip(self.cart_rotations, self.atom_permutations):
            # Since row vectors transform as r' = r @ r_orth, inverse rotation is r_orth.T
            f_sym += forces[perm] @ r_orth.T

        f_sym /= float(self.num_operations)
        f_sym -= np.mean(f_sym, axis=0, keepdims=True)
        return f_sym

    def symmetrize_stress(self, stress: np.ndarray) -> np.ndarray:
        """
        Projects the 3x3 Cauchy stress tensor onto the point-group invariant subspace:
            sigma^{sym} = (1 / M) * sum_{m=1}^{M} R_m^T @ sigma @ R_m
        """
        stress_3x3 = _normalize_stress_tensor(stress)
        if self.num_operations <= 1:
            return stress_3x3

        s_sym = np.zeros((3, 3), dtype=np.float64)
        for r_orth in self.cart_rotations:
            s_sym += r_orth.T @ stress_3x3 @ r_orth

        s_sym /= float(self.num_operations)
        return 0.5 * (s_sym + s_sym.T)

    def direct_lattice_projector(self, reference: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Project direct lattice updates onto allowed symmetric strains."""
        strains = np.eye(9).reshape(9, 3, 3)
        lattice_tangents = np.array([
            (reference @ self.symmetrize_stress(0.5 * (strain + strain.T))).ravel()
            for strain in strains
        ])
        _, values, vectors = np.linalg.svd(lattice_tangents)
        basis = vectors[values > 1e-10 * values.max()]
        projector = basis.T @ basis
        if not active.all():
            # Intersect the symmetry subspace with the frozen lattice components.
            complements = np.eye(9) - projector + np.diag(~active.ravel())
            values, vectors = np.linalg.eigh(complements)
            basis = vectors[:, values < 1e-10]
            projector = basis @ basis.T
        return projector

    def symmetrize_structure(self, struct: Structure) -> None:
        """
        Symmetrizes fractional coordinates and lattice vectors in-place to eliminate
        floating-point drift along the optimization trajectory.
        """
        if self.num_operations <= 1:
            return

        # 1. Symmetrize fractional coordinates on the periodic torus
        periodic = np.asarray(struct.pbc, dtype=bool)
        frac = np.array(struct.frac_coords, dtype=np.float64, copy=True)
        frac[:, periodic] = np.mod(frac[:, periodic], 1.0)
        frac_accum = np.zeros_like(frac, dtype=np.float64)

        for w_mat, t_vec, perm in zip(self.frac_rotations, self.translations, self.atom_permutations):
            w_inv_t = np.linalg.inv(w_mat).T
            # Inverse transform from image site perm[i] back to reference site i
            back_mapped = (frac[perm] - t_vec) @ w_inv_t
            diff = back_mapped - frac
            diff[:, periodic] -= np.round(diff[:, periodic])
            frac_accum += frac + diff

        projected = frac_accum / float(self.num_operations)
        projected[:, periodic] = np.mod(projected[:, periodic], 1.0)
        struct.frac_coords = projected


# ==============================================================================
# Analytical Enthalpy Gradient Evaluator
# ==============================================================================

def get_analytical_gradients(
    struct: Structure,
    forces: Optional[np.ndarray],
    stress: Optional[np.ndarray],
    target_p_gpa: float,
    mode: str,
    free_idx: np.ndarray,
    fix_volume: bool = False,
    external_stress_gpa: Optional[Union[np.ndarray, Sequence[float]]] = None,
    cell_filter: str = "direct",
    ref_lattice: Optional[np.ndarray] = None,
    lat_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluates exact analytical gradients of the thermodynamic enthalpy with respect
    to active cell parameters ('direct' 9-DOF or 'frechet' 6-DOF) and fractional
    atomic coordinates.

    Args:
        struct (Structure): Physical structure containing current lattice and coordinates.
        forces (Optional[np.ndarray]): Cartesian atomic forces of shape (N, 3) in eV/A.
        stress (Optional[np.ndarray]): Virial Cauchy stress tensor in eV/A^3 (3x3 or Voigt 6).
        target_p_gpa (float): External isotropic target hydrostatic pressure in GPa.
        mode (str): Active degree-of-freedom selector ('both', 'lattice', 'cell', 'positions').
        free_idx (np.ndarray): 1D integer index array filtering unconstrained atomic DOFs.
        fix_volume (bool): If True, projects out the hydrostatic trace from the stress
            tensor to enforce volume-preserving (isochoric) cell shape relaxation.
        external_stress_gpa (Optional[Sequence[float]]): Explicit 6-element Voigt or 3x3
            external stress tensor in GPa (overrides target_p_gpa if provided).
        cell_filter (str): 'direct' (9-element lattice gradient) or 'frechet' (6-element
            Mandel-Voigt logarithmic strain gradient).
        ref_lattice (Optional[np.ndarray]): Reference initial 3x3 lattice for Frechet filter.
        lat_mask (Optional[np.ndarray]): 3x3 boolean mask of active lattice axes.

    Returns:
        np.ndarray: Concatenated 1D analytical gradient vector dH/dx.
    """
    gradients = []
    cell_vol = float(struct.volume)

    # 1. Cell Parameter Gradients (Direct 9-DOF or Frechet 6-DOF)
    if mode in ("both", "lattice", "cell"):
        stress_3x3 = _normalize_stress_tensor(stress)
        sigma_target_au = resolve_target_stress_au(target_p_gpa, external_stress_gpa)
        # Driving stress deviation: sigma_int - sigma_target
        effective_stress = stress_3x3 - sigma_target_au

        if fix_volume:
            hydro_trace = np.trace(effective_stress) / 3.0
            effective_stress = effective_stress - hydro_trace * np.eye(3, dtype=np.float64)

        if cell_filter == "frechet":
            r_lat = ref_lattice if ref_lattice is not None else struct.lattice
            g_cell = frechet_strain_gradient(
                lattice=struct.lattice,
                ref_lattice=r_lat,
                total_stress=effective_stress,
                lat_mask=lat_mask,
            )
            gradients.append(g_cell)
        else:
            inv_lat_t = np.linalg.inv(struct.lattice).T
            g_lattice = cell_vol * (inv_lat_t @ effective_stress)
            if lat_mask is not None:
                g_lattice = np.where(lat_mask, g_lattice, 0.0)
            gradients.append(g_lattice.flatten())

    # 2. Direct Fractional Atomic Coordinate Gradients: dH / dS
    if mode in ("both", "positions"):
        if forces is None:
            f_safe = np.zeros_like(struct.cartesian_coords, dtype=np.float64)
        else:
            f_safe = np.asarray(forces, dtype=np.float64)

        g_frac = -(f_safe @ struct.lattice.T)
        gradients.append(g_frac.flatten()[free_idx])

    if not gradients:
        return np.zeros(0, dtype=np.float64)

    return np.concatenate(gradients)


__all__ = [
    "SymmetryProjector",
    "get_analytical_gradients",
    "resolve_target_stress_au",
    "pack_frechet_strain",
    "unpack_frechet_strain",
    "symmetric_tensor_to_mandel_voigt",
    "mandel_voigt_to_symmetric_tensor",
    "_normalize_stress_tensor",
]


def volume_constrained_cell_gradient(parameters, reference, stress, cell_filter, mask):
    """Differentiate the exact row-volume retraction used by cell optimizers."""
    scale = float(np.cbrt(abs(np.linalg.det(reference))))
    active = np.any(mask, axis=1)
    dimension = int(np.count_nonzero(active))
    if not dimension:
        return np.zeros_like(parameters)
    if cell_filter == "frechet":
        epsilon = mandel_voigt_to_symmetric_tensor(parameters / scale)
        epsilon = np.where(mask, epsilon, 0.0)
        raw = np.where(mask, reference @ expm(epsilon), reference)
        tangents = []
        for index in range(6):
            direction = np.where(
                mask, mandel_voigt_to_symmetric_tensor(np.eye(6)[index]) / scale, 0.0
            )
            tangents.append(
                np.where(
                    mask,
                    reference @ expm_frechet(epsilon, direction, compute_expm=False),
                    0.0,
                )
            )
    else:
        raw = np.where(mask, np.asarray(parameters).reshape(3, 3) * scale, reference)
        tangents = [
            np.where(mask, basis.reshape(3, 3) * scale, 0.0) for basis in np.eye(9)
        ]
    factor = (abs(np.linalg.det(reference)) / abs(np.linalg.det(raw))) ** (
        1.0 / dimension
    )
    left = np.diag(np.where(active, factor, 1.0))
    lattice = left @ raw
    gradient = abs(np.linalg.det(lattice)) * np.linalg.inv(lattice).T @ stress
    row_part = np.where(active[:, None], raw, 0.0)
    inverse = np.linalg.inv(raw)
    result = []
    for tangent in tangents:
        derivative = (
            left @ tangent - factor / dimension * np.trace(inverse @ tangent) * row_part
        )
        result.append(float(np.sum(gradient * derivative)))
    return np.asarray(result)
