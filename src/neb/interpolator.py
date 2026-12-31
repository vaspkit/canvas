"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.interpolator
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Minimum Image Convention (MIC) Periodic Path Generation:
   - Linearly unwraps and interpolates fractional coordinates across periodic boundaries.
   - Prevents artificial path rupture where atoms cross boundary unit cell facets.
   - Strictly honors selective dynamics masks (structure.selective_mask), keeping frozen
     substrate/spectator degrees of freedom exactly pinned at their reference positions.

2. Topologically Sound Image-Dependent Pair Potential (IDPP):
   - Constructs target distance matrices from initial and final relaxed endpoints.
   - Eliminates steric atom overlap and severe bond collisions via L-BFGS-B optimization.
   - Restricts optimization strictly to mobile degrees of freedom defined by selective_mask.

3. Mathematically Rigorous Analytical Gradients:
   - Fully accounts for the spatial derivative of the hyperbolic weight function w(d) = d^(-4).
   - Eliminates the gradient inconsistency of naive implementations, matching the ASE standard.

Mathematical & Physical Formulations:
=====================================
1. Direct Linear Fractional Interpolation:
   lambda_k = k / (N_images + 1)
   Delta s_01 = s_FS - s_IS - round(s_FS - s_IS)
   s_k = s_IS + lambda_k * (M (*) Delta s_01)
   r_k = s_k @ Lattice

2. Target Pair Distance Metric:
   d_ij^target(k) = (1 - lambda_k) * d_ij(IS) + lambda_k * d_ij(FS)

3. Objective Penalty Function:
   S(R_k) = 0.5 * sum_{i < j} w(d_ij) * (d_ij - d_ij^target)^2
   where w(d_ij) = (d_ij)^(-4)

4. Exact Analytical Spatial Gradient (Projected onto Mobile Subspace M):
   grad_i S(R_k) = M_i (*) sum_{j != i} [ (d_ij - d_ij^target) / (d_ij^5) ]
                   * [ 1 - 2 * (d_ij - d_ij^target) / d_ij ] * (r_i - r_j)
   (incorporating Minimum Image displacement vectors r_i - r_j).
"""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from canvas.core.structure import Structure
from canvas.core.geometry import minimum_image, cell_with_pbc

class NEBInterpolator:
    """
    Interpolates initial reaction pathways for NEB calculations with Minimum Image
    Convention (MIC), selective dynamics masking, and exact analytical IDPP
    pair-potential gradients.
    """

    @staticmethod
    def _compute_pairwise_mic_distances(
        coords: np.ndarray,
        lattice: np.ndarray,
        inv_lattice: np.ndarray,
        use_mic: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes pairwise displacement vectors and distance matrices under MIC.

        Parameters
        ----------
        coords : np.ndarray
            Cartesian coordinates of shape (N, 3) in Angstroms.
        lattice : np.ndarray
            Real-space supercell lattice matrix of shape (3, 3).
        inv_lattice : np.ndarray
            Inverse supercell lattice matrix of shape (3, 3).
        use_mic : bool, default=True
            Whether to apply Minimum Image Convention across periodic boundaries.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (r_ij_cart, d_ij) where r_ij_cart has shape (N, N, 3) and d_ij has shape (N, N).
        """
        if use_mic:
            frac = coords @ inv_lattice
            diff_frac = frac[:, np.newaxis, :] - frac[np.newaxis, :, :]
            r_ij = minimum_image(
                diff_frac @ lattice,
                lattice,
                getattr(lattice, "pbc", (True, True, True)),
            )
        else:
            r_ij = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]

        d_ij = np.linalg.norm(r_ij, axis=-1)
        np.fill_diagonal(d_ij, 0.0)
        return r_ij, d_ij

    @staticmethod
    def _resolve_combined_mask(
        initial: Structure,
        final: Structure,
    ) -> Optional[np.ndarray]:
        """
        Resolves the joint (N_atoms, 3) boolean selective dynamics mask from endpoints.
        """
        if initial.selective_mask is not None and final.selective_mask is not None:
            return np.logical_and(
                np.asarray(initial.selective_mask, dtype=bool),
                np.asarray(final.selective_mask, dtype=bool),
            )
        if initial.selective_mask is not None:
            return np.asarray(initial.selective_mask, dtype=bool).copy()
        if final.selective_mask is not None:
            return np.asarray(final.selective_mask, dtype=bool).copy()
        return None

    @classmethod
    def linear_interpolate(
        cls,
        initial: Structure,
        final: Structure,
        n_images: int,
        use_mic: bool = True,
    ) -> List[Structure]:
        """
        Generates intermediate images via fractional linear interpolation with MIC
        unwrapping and strict enforcement of selective dynamics constraints.
        """
        if initial.num_atoms != final.num_atoms:
            raise ValueError(
                f"[NEBInterpolator] Atom count mismatch: IS has {initial.num_atoms}, "
                f"FS has {final.num_atoms}."
            )

        lat = cell_with_pbc(initial.lattice, initial.pbc)
        inv_lat = np.linalg.inv(lat)
        mask = cls._resolve_combined_mask(initial, final)

        r0 = initial.cartesian_coords.copy()
        r1 = final.cartesian_coords.copy()

        s0 = r0 @ inv_lat
        s1 = r1 @ inv_lat

        if use_mic:
            ds = s1 - s0
            ds = minimum_image(ds @ lat, lat, initial.pbc) @ inv_lat
        else:
            ds = s1 - s0

        dr_total = ds @ lat
        if mask is not None:
            dr_total = np.where(mask, dr_total, 0.0)

        intermediate_structures: List[Structure] = []

        for k in range(1, n_images + 1):
            lamb = float(k) / float(n_images + 1)
            r_k = r0 + lamb * dr_total

            struct_k = initial.copy()
            struct_k.cartesian_coords = r_k
            if mask is not None:
                struct_k.selective_mask = mask.copy()
            struct_k.comment = f"NEB_Linear_Image_{k:02d}_of_{n_images:02d}"
            intermediate_structures.append(struct_k)

        return intermediate_structures

    @classmethod
    def idpp_interpolate(
        cls,
        initial: Structure,
        final: Structure,
        n_images: int,
        max_iters: int = 300,
        tol: float = 1e-4,
        step_size: float = 0.05,
        use_mic: bool = True,
        **kwargs: Any,
    ) -> List[Structure]:
        """
        Generates steric-free intermediate configurations via IDPP using exact analytical
        gradients while keeping frozen degrees of freedom strictly pinned.

        Parameters
        ----------
        initial : Structure
            Initial ground-state structure (IS).
        final : Structure
            Final ground-state structure (FS).
        n_images : int
            Number of intermediate replica images to generate.
        max_iters : int, default=300
            Maximum L-BFGS-B iterations per image.
        tol : float, default=1e-4
            Gradient infinity-norm convergence tolerance (gtol).
        step_size : float, default=0.05
            Step size scale parameter (retained for schema compatibility).
        use_mic : bool, default=True
            Enforce Minimum Image Convention on pairwise distances.
        **kwargs : Any
            Additional keyword arguments safely absorbed.
        """
        lat = cell_with_pbc(initial.lattice, initial.pbc)
        inv_lat = np.linalg.inv(lat)
        mask = cls._resolve_combined_mask(initial, final)
        r0_pinned = initial.cartesian_coords.copy()

        # 1. Evaluate endpoint distance matrices under MIC
        _, d0 = cls._compute_pairwise_mic_distances(
            initial.cartesian_coords, lat, inv_lat, use_mic=use_mic
        )
        _, d1 = cls._compute_pairwise_mic_distances(
            final.cartesian_coords, lat, inv_lat, use_mic=use_mic
        )

        np.fill_diagonal(d0, np.inf)
        np.fill_diagonal(d1, np.inf)

        # 2. Generate linear template as initial trial guess
        linear_path = cls.linear_interpolate(initial, final, n_images, use_mic=use_mic)
        intermediate_structures: List[Structure] = []

        for k, template_struct in enumerate(linear_path, start=1):
            lamb = float(k) / float(n_images + 1)
            d_target = (1.0 - lamb) * d0 + lamb * d1
            np.fill_diagonal(d_target, 0.0)

            x_init = template_struct.cartesian_coords.copy()
            if mask is not None:
                x_init = np.where(mask, x_init, r0_pinned)

            optimized_pos = cls._fit_distances(
                x_init, d_target, lat, use_mic, mask, max_iters, tol
            )
            struct_k = initial.copy()
            struct_k.cartesian_coords = optimized_pos
            if mask is not None:
                struct_k.selective_mask = mask.copy()
            struct_k.comment = f"NEB_IDPP_Image_{k:02d}_of_{n_images:02d}"
            intermediate_structures.append(struct_k)

        return intermediate_structures

    @classmethod
    def _fit_distances(cls, x_init, d_target, lat, use_mic, mask, max_iters, tol):
        """Fit one IDPP image with its own fixed metric and pinned positions."""
        inv_lat = np.linalg.inv(lat)
        num_atoms = len(x_init)
        r0_pinned = x_init.copy()
        def objective_and_grad(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            pos = x_flat.reshape(num_atoms, 3)
            if mask is not None:
                pos = np.where(mask, pos, r0_pinned)

            r_ij, dist = cls._compute_pairwise_mic_distances(
                pos, lat, inv_lat, use_mic=use_mic
            )

            # Guard against division by zero on diagonal or severe atomic overlap
            np.fill_diagonal(dist, 1.0)
            dist_safe = np.maximum(dist, 1e-4)

            diff = dist - d_target
            np.fill_diagonal(diff, 0.0)

            # Objective: S = 0.5 * sum_{i < j} (diff_ij^2 / dist_ij^4)
            # Since full matrix sums both (i,j) and (j,i), factor is 0.25
            d4 = dist_safe ** 4
            energy = 0.25 * float(np.sum((diff ** 2) / d4))

            # Exact Analytical Gradient with weight chain rule:
            # grad_i = sum_j [ (diff / dist^5) * (1 - 2 * diff / dist) ] * r_ij
            bracket = 1.0 - 2.0 * (diff / dist_safe)
            prefactor = (diff * bracket) / (dist_safe ** 5)
            # Below the distance guard the weight 1/eps^4 is constant.
            # Only diff is differentiated: grad_i=diff*r_ij/(eps^4*dist).
            # At exact overlap retain the symmetric zero-direction choice;
            # the objective has no unique derivative there or at eps.
            guarded = dist < 1e-4
            np.divide(diff, d4 * dist, out=prefactor,
                      where=guarded & (dist > 0.0))
            prefactor[guarded & (dist == 0.0)] = 0.0
            np.fill_diagonal(prefactor, 0.0)

            grad = np.sum(prefactor[:, :, np.newaxis] * r_ij, axis=1)
            if mask is not None:
                grad = np.where(mask, grad, 0.0)

            return energy, grad.reshape(-1)

        res = minimize(
            fun=objective_and_grad,
            x0=x_init.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(max_iters), "gtol": float(tol), "ftol": 0.0},
        )

        optimized_pos = res.x.reshape(num_atoms, 3)
        if mask is not None:
            optimized_pos = np.where(mask, optimized_pos, r0_pinned)

        return optimized_pos

    @classmethod
    def interpolate(
        cls,
        initial: Structure,
        final: Structure,
        n_images: int,
        method: Literal["idpp", "linear"] = "idpp",
        use_mic: bool = True,
        **kwargs: Any,
    ) -> List[Structure]:
        """
        Public path interpolation gateway dispatching to IDPP or Linear interpolators.
        """
        method_clean = str(method).strip().lower()
        if method_clean in ("idpp", "pair_potential"):
            return cls.idpp_interpolate(initial, final, n_images, use_mic=use_mic, **kwargs)
        elif method_clean in ("linear", "lerp"):
            return cls.linear_interpolate(initial, final, n_images, use_mic=use_mic)
        else:
            raise ValueError(
                f"[NEBInterpolator] Unsupported method: '{method}'. Choose 'idpp' or 'linear'."
            )


__all__ = ["NEBInterpolator"]
