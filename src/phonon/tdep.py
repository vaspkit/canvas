"""Temperature-dependent effective harmonic force constants for CANVAS.

This module fits a translation-covariant, second-order effective force-constant
matrix to finite-temperature force/displacement data.  The public TDEPEngine
API is retained from the original implementation.

Conventions
-----------
IFC2[a, alpha, k, beta] = d²E / (du[0,a,alpha] du[R_k,b,beta]).
Consequently F_i_alpha = -sum_j_beta Phi[i_alpha,j_beta] u_j_beta.
The fitted tensor is referenced to the supplied *fixed* supercell.  It is not
an automatic proof that the finite-temperature state is dynamically stable,
nor a full self-consistent TDEP free-energy minimization.
"""
from __future__ import annotations

import sys
import copy
import warnings
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, AMU_TO_EV_FS2_PER_ANG2, HBAR_EV_S
from canvas.core.builder import StructureBuilder
from canvas.core.execution import current_execution, force_evaluator, reuse_force_workers
from canvas.core.geometry import minimum_image
from canvas.core.structure import Structure
from canvas.md.engine import MDEngine
from canvas.phonon.displacement import DisplacementRunner
from canvas.phonon.displacement_symmetry import (
    _supercell_maps,
    _supports_symmetry,
    symmetry_operations,
)
from canvas.phonon.force_constants import StrictForceConstants
from canvas.potentials.base import BasePotential


def _projected_product(x, low, vectors):
    """Compute (x + low) @ vectors without losing near-null projections."""
    def split(value):
        # Dekker's 27-bit split for a binary64 factor.
        scaled = (2.0**27 + 1.0) * value
        high = scaled - (scaled - value)
        return high, value - high

    result = np.zeros((len(x), vectors.shape[1]))
    error = np.zeros_like(result)
    vh, vl = split(vectors)
    for k in range(x.shape[1]):
        column = x[:, k:k+1]
        high, tail = split(column)
        product = column * vectors[k]
        residual = ((high * vh[k] - product) + tail * vh[k] + high * vl[k])
        updated = result + product
        z = updated - result
        error += ((result - (updated - z)) + (product - z)) + (
            residual + tail * vl[k]
        )
        result = updated
    return (result + error) + low @ vectors


def _design_condition(raw, mean, centered, singular, rank):
    """Return the dimensionless ratio s_max/s_rank of the unregularized data.

    The design [observations, 3*N_sc] is in angstrom. Below sqrt(eps)*s_max
    a backward-stable SVD can lose half the significant digits or more. Apply
    the centered design to the weak singular subspace with compensated dots,
    project out the strong subspace and resolve the remaining singular values
    at their own scale. This diagnostic never changes the rank or the fit.
    """
    if not rank:
        return float("inf")
    cut = np.sqrt(np.finfo(float).eps) * singular[0]
    if singular[rank-1] > cut:
        return float(singular[0] / singular[rank-1])
    strong = int(np.sum(singular > cut))
    u, _, vh = np.linalg.svd(centered, full_matrices=False)
    # TwoDiff recovers the residual of each floating-point subtraction.
    d = centered - raw
    low = (raw - (centered - d)) - (mean + d)
    if centered.shape[0] >= centered.shape[1]:
        b = _projected_product(centered, low, vh[strong:].T)
        b -= b.mean(axis=0)
        q = u[:, :strong]
    else:
        # For a wide design apply its transpose. The extra constant column
        # gives the small correction to the original rounded mean.
        w = np.column_stack((u[:, strong:], np.ones(len(u))))
        v = _projected_product(centered.T, low.T, w)
        b = v[:, :-1] - v[:, -1:] * w[:, :-1].mean(axis=0)
        q = vh[:strong].T
    tail = np.linalg.svd(b - q @ (q.T @ b), compute_uv=False)
    return float(singular[0] / tail[rank - 1 - strong])


class TDEPEngine:
    """Fit an effective periodic IFC2 using stochastic or NVT samples.

    The public constructor and method signatures match the original version.
    Displacements and forces are Cartesian, in Angstrom and eV/Angstrom.
    Translation-equivalent atoms act as augmented observations, not as new
    independent MD configurations (they may be correlated).
    """

    def __init__(
        self,
        primitive: Structure,
        potential: BasePotential,
        supercell_matrix: Union[Sequence[int], np.ndarray] = (2, 2, 2),
        temperature_k: float = 300.0,
        baseline_fc: Optional[StrictForceConstants] = None,
        asr_mode: str = "simple",
        ridge_alpha: float = 1e-4,
        **kwargs: Any,
    ) -> None:
        self._execution_params = current_execution(kwargs)
        self.primitive: Structure = primitive.copy()
        self.potential: BasePotential = potential
        self.temperature_k: float = float(temperature_k)
        self.asr_mode: str = str(asr_mode).strip().lower()
        self.ridge_alpha: float = float(ridge_alpha)

        # New controls use the pre-existing **kwargs contract. Existing public
        # signatures, positional arguments and IFC return types are unchanged.
        self.dt_fs = float(kwargs.get("dt_fs", 1.0))
        self._resume = bool(kwargs.get("resume_calc", False))
        self._auto_plot = kwargs.get("auto_plot")
        self._md_checkpoint = Path(
            str(kwargs.get("checkpoint_file", "checkpoint.json")) + ".md.json"
        ).expanduser()
        self.equilibration_steps = kwargs.get("equilibration_steps", None)
        self.random_seed = kwargs.get("random_seed", 42)
        self.max_iterations = kwargs.get("max_iterations", 1)
        self.convergence_tol = float(kwargs.get("convergence_tol", 1e-3))
        self.mixing = float(kwargs.get("mixing", 0.5))
        self.stochastic_sampling = str(kwargs.get("stochastic_sampling", "canonical")).lower()
        self.quantum_sampling = kwargs.get("quantum_sampling", False)
        self.symmetrize = kwargs.get("tdep_symmetrize", kwargs.get("symmetrize", False))
        self.symmetry_prec = float(kwargs.get("symmetry_prec", 1e-5))
        self.fit_diagnostics: Dict[str, Any] = {}
        self.diagnostics: Dict[str, Any] = {}
        if not np.isfinite(self.dt_fs) or not 0 < self.dt_fs <= 20:
            raise ValueError("dt_fs must be in (0,20] fs")
        for name in ("max_iterations", "equilibration_steps", "random_seed"):
            value = getattr(self, name)
            if value is None and name != "max_iterations":
                continue
            minimum = 1 if name == "max_iterations" else 0
            if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            setattr(self, name, int(value))
        if not np.isfinite(self.convergence_tol) or self.convergence_tol <= 0:
            raise ValueError("convergence_tol must be finite and positive")
        if not np.isfinite(self.mixing) or not 0 < self.mixing <= 1:
            raise ValueError("mixing must be in (0,1]")
        if self.stochastic_sampling not in ("canonical", "legacy"):
            raise ValueError("stochastic_sampling must be 'canonical' or 'legacy'")
        if not isinstance(self.quantum_sampling, (bool, np.bool_)) or not isinstance(self.symmetrize, (bool, np.bool_)):
            raise ValueError("quantum_sampling and symmetrize must be booleans")
        if not np.isfinite(self.symmetry_prec) or self.symmetry_prec <= 0:
            raise ValueError("symmetry_prec must be finite and positive")
        if self.stochastic_sampling == "legacy" and (self.quantum_sampling or self.max_iterations > 1):
            raise ValueError("Quantum/self-consistent sampling requires stochastic_sampling='canonical'")

        raw_m = np.asarray(supercell_matrix)
        if raw_m.ndim == 1 and raw_m.shape == (3,):
            matrix = np.diag(raw_m)
        elif raw_m.shape == (3, 3):
            matrix = raw_m
        else:
            raise ValueError("supercell_matrix must be length 3 or shape (3, 3)")
        if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, np.rint(matrix)):
            raise ValueError("supercell_matrix must contain finite integers")
        self.supercell_matrix = np.asarray(np.rint(matrix), dtype=int)
        determinant = int(round(np.linalg.det(self.supercell_matrix)))
        if determinant <= 0:
            raise ValueError("supercell_matrix must have a positive determinant")
        if not np.isfinite(self.temperature_k) or self.temperature_k < 0:
            raise ValueError("temperature_k must be finite and nonnegative")
        if not np.isfinite(self.ridge_alpha) or self.ridge_alpha < 0:
            raise ValueError("ridge_alpha must be finite and nonnegative")
        if self.asr_mode not in ("simple", "iterative", "reciprocal", "none", "off", "false"):
            raise ValueError("Unsupported asr_mode")

        self.supercell, self.prim_indices, self.r_shifts = StructureBuilder.make_supercell(
            self.primitive, self.supercell_matrix
        )
        self.prim_indices = np.asarray(self.prim_indices, dtype=int)
        self.r_shifts = np.asarray(self.r_shifts, dtype=float)
        self.num_prim = int(self.primitive.num_atoms)
        self.num_sc = int(self.supercell.num_atoms)
        if self.num_sc != self.num_prim * determinant:
            raise ValueError("Supercell atom count is inconsistent with determinant")
        if self.r_shifts.shape != (self.num_sc, 3):
            raise ValueError("Invalid lattice shift array")
        if self.prim_indices.shape != (self.num_sc,) or np.any(
            (self.prim_indices < 0) | (self.prim_indices >= self.num_prim)
        ):
            raise ValueError("Invalid primitive atom mapping")

        # The finite-displacement implementation must receive the full matrix;
        # silently taking its diagonal changes the physical supercell.
        if baseline_fc is None:
            sys.stdout.write(">>> [TDEPEngine] Computing reference IFC2 from finite displacements...\n")
            runner = DisplacementRunner(
                primitive=self.primitive,
                potential=self.potential,
                supercell_scaling=self.supercell_matrix.copy(),
                disp_delta=kwargs.get("finite_disp", 0.01),
                asr_mode=self.asr_mode,
                resume_calc=kwargs.get("resume_calc", False),
                checkpoint_file=kwargs.get("checkpoint_file", "checkpoint.json"),
            )
            runner.symmetry_prec = self.symmetry_prec
            runner.symmetry_check = kwargs.get("symmetry_check", False)
            runner.displacement_symmetry = kwargs.get(
                "displacement_symmetry",
                _supports_symmetry(potential, runner.symmetry_check),
            )
            runner.execution_params = self._execution_params
            self.baseline_fc = runner.run()
        else:
            self.baseline_fc = baseline_fc
        self._validate_baseline()

        self.ref_sc_indices: List[int] = []
        for kp in range(self.num_prim):
            matching = [
                i for i in range(self.num_sc)
                if self.prim_indices[i] == kp
                and np.linalg.norm(self.r_shifts[i]) < 1e-5
            ]
            if len(matching) != 1:
                raise ValueError(
                    f"Expected one home-cell image for primitive atom {kp}; "
                    f"found {len(matching)}"
                )
            self.ref_sc_indices.append(matching[0])

        # pair_map[i,j] is the image of j translated by -R_i, modulo the
        # supercell. inv_pair_map[i,k] recovers the unique original atom j.
        self.pair_map, self.inv_pair_map = self._build_pair_mapping()

    def _validate_baseline(self) -> None:
        fc = self.baseline_fc
        if (fc.primitive.elements != self.primitive.elements
                or fc.supercell.elements != self.supercell.elements):
            raise ValueError("baseline_fc atomic species and order must match the TDEP structure")
        if (not np.array_equal(fc.primitive.pbc, self.primitive.pbc)
                or not np.array_equal(fc.supercell.pbc, self.supercell.pbc)):
            raise ValueError("baseline_fc periodic boundaries do not match the TDEP structure")
        expected = (self.num_prim, 3, self.num_sc, 3)
        if np.asarray(fc.ifc).shape != expected or not np.all(np.isfinite(fc.ifc)):
            raise ValueError(f"baseline_fc.ifc must be a finite array of shape {expected}")
        if not np.array_equal(np.asarray(fc.prim_indices), self.prim_indices):
            raise ValueError("baseline_fc primitive atom mapping does not match the TDEP supercell")
        if not np.allclose(fc.supercell.lattice, self.supercell.lattice, atol=1e-7):
            raise ValueError("baseline_fc supercell lattice does not match")
        if not np.allclose(fc.r_lattice_shifts, self.r_shifts, atol=1e-6):
            raise ValueError("baseline_fc lattice translations do not match")
        if not np.allclose(fc.supercell.cartesian_coords, self.supercell.cartesian_coords, atol=1e-5):
            raise ValueError("baseline_fc atomic positions do not match")
        if not np.array_equal(np.asarray(fc.supercell_matrix), self.supercell_matrix):
            raise ValueError("baseline_fc supercell matrix does not match")

    def _build_pair_mapping(self) -> Tuple[np.ndarray, np.ndarray]:
        """Construct unique periodic translation permutations for every center.

        Use fractional *supercell* coordinates of lattice translations, modulo
        integers.  This works for skewed and off-diagonal integer supercells;
        it does not approximate positions using a minimum-image distance.
        """
        shifts_frac = self.r_shifts @ np.linalg.inv(self.supercell.lattice)
        pair_map = np.full((self.num_sc, self.num_sc), -1, dtype=int)
        inv_pair_map = np.full_like(pair_map, -1)
        tol = 1e-6
        for i in range(self.num_sc):
            target = shifts_frac - shifts_frac[i]
            for j in range(self.num_sc):
                choices = np.flatnonzero(self.prim_indices == self.prim_indices[j])
                differences = shifts_frac[choices] - target[j]
                differences -= np.rint(differences)
                candidates = choices[np.max(np.abs(differences), axis=1) < tol]
                if len(candidates) != 1:
                    raise RuntimeError(
                        f"Ambiguous periodic translation mapping for atoms ({i},{j}): "
                        f"{candidates.tolist()}"
                    )
                k = int(candidates[0])
                pair_map[i, j] = k
                if inv_pair_map[i, k] >= 0:
                    raise RuntimeError("Periodic mapping is not a permutation")
                inv_pair_map[i, k] = j
            if np.any(inv_pair_map[i] < 0):
                raise RuntimeError("Incomplete inverse periodic mapping")
        return pair_map, inv_pair_map

    def compute_mic_displacements(self, traj_coords: np.ndarray) -> np.ndarray:
        """Find periodic Cartesian displacements relative to the reference frame.

        MIC describes the nearest periodic displacement, not a continuously
        unwrapped trajectory. It is reliable only while individual atoms stay
        within the nearest-image domain relative to their reference sites.
        """
        coords = np.asarray(traj_coords, dtype=float)
        if coords.ndim != 3 or coords.shape[1:] != (self.num_sc, 3):
            raise ValueError(f"traj_coords must have shape (nframes,{self.num_sc},3)")
        if len(coords) == 0 or not np.all(np.isfinite(coords)):
            raise ValueError("traj_coords must be nonempty and finite")
        return minimum_image(
            coords - self.supercell.cartesian_coords,
            self.supercell.lattice,
            self.supercell.pbc,
        )

    def _evaluate_baseline_forces(self, displacements: np.ndarray) -> np.ndarray:
        """Evaluate the translationally expanded reference harmonic force law."""
        disp = self._validate_samples(displacements, None)
        return self._forces_from_ifc(self.baseline_fc.ifc, disp)

    def _forces_from_ifc(self, tensor: np.ndarray, disp: np.ndarray) -> np.ndarray:
        baseline = np.asarray(tensor, dtype=float)
        forces = np.zeros_like(disp)
        for i in range(self.num_sc):
            kp = int(self.prim_indices[i])
            indices = self.pair_map[i]
            # Sum over atom and Cartesian displacement indices.
            forces[:, i, :] = -np.einsum(
                "akb,tkb->ta", baseline[kp][:, indices, :], disp,
                optimize=True,
            )
        return forces

    def _validate_samples(self, displacements: np.ndarray, forces: Optional[np.ndarray]) -> np.ndarray:
        disp = np.asarray(displacements, dtype=np.float64)
        if disp.ndim != 3 or disp.shape[1:] != (self.num_sc, 3) or len(disp) < 1:
            raise ValueError(f"displacements must have shape (nframes,{self.num_sc},3)")
        if not np.all(np.isfinite(disp)):
            raise ValueError("displacements contain NaN or Inf")
        if forces is not None:
            arr = np.asarray(forces, dtype=np.float64)
            if arr.shape != disp.shape or not np.all(np.isfinite(arr)):
                raise ValueError("forces must match displacements and contain finite numbers")
        return disp

    def fit_force_constants(
        self,
        displacements: np.ndarray,
        forces: np.ndarray,
    ) -> StrictForceConstants:
        """Fit the correction to the baseline IFC2 with stable ridge least squares.

        F_actual - F_baseline = -DeltaPhi @ u + intercept + noise.
        An intercept is removed by centering both features and targets across
        *all translation-augmented configurations*. It avoids interpreting a
        residual constant force bias as an IFC2 derivative. Unlike centering
        forces per atom over time, centering the paired design matrix preserves
        the correct slope when thermal expansion shifts mean coordinates.

        Ridge objective: ||A X - B||_F² + alpha ||X||_F². We use an augmented
        least-squares system rather than the less stable normal equations.
        """
        disp = self._validate_samples(displacements, forces)
        frc = np.asarray(forces, dtype=np.float64)
        residual = frc - self._evaluate_baseline_forces(disp)
        nframes = len(disp)
        if nframes < 2:
            raise ValueError("At least two configurations are required for TDEP fitting")
        dimension = 3 * self.num_sc
        rank_diagnostics = []
        delta = np.zeros((self.num_prim, 3, self.num_sc, 3), dtype=float)
        for kp in range(self.num_prim):
            equivalent = np.flatnonzero(self.prim_indices == kp)
            nrows = nframes * len(equivalent)
            A = np.empty((nrows, dimension), dtype=float)
            B = np.empty((nrows, 3), dtype=float)
            row = 0
            for atom_i in equivalent:
                # inv_pair_map maps the reference lattice-relative index k
                # to the actual supercell atom displaced in this observation.
                relative_order = self.inv_pair_map[atom_i]
                A[row:row+nframes, :] = disp[:, relative_order, :].reshape(nframes, dimension)
                B[row:row+nframes, :] = residual[:, atom_i, :]
                row += nframes
            raw = A
            mean = raw.mean(axis=0, keepdims=True)
            A = raw - mean
            B -= B.mean(axis=0, keepdims=True)
            if np.max(np.abs(A)) < 1e-14:
                raise ValueError("No displacement variation: IFC2 cannot be identified")
            singular = np.linalg.svd(A, compute_uv=False)
            threshold = singular[0] * max(A.shape) * np.finfo(float).eps
            data_rank = int(np.sum(singular > threshold))
            rank_diagnostics.append(dict(
                primitive_atom=kp, observations=nrows, data_rank=data_rank,
                features=dimension,
                condition_number=_design_condition(raw, mean, A, singular, data_rank),
            ))
            del raw
            if data_rank < max(1, dimension-3):
                warnings.warn(
                    f"TDEP fit for basis atom {kp} has data rank {data_rank}/{dimension}; "
                    "unsampled components depend on the baseline and regularization.",
                    RuntimeWarning, stacklevel=2)
            # Ridge keeps unidentified directions near the original baseline;
            # its augmented rows must not be mistaken for independent data.
            if self.ridge_alpha > 0:
                A_aug = np.vstack((A, np.sqrt(self.ridge_alpha) * np.eye(dimension)))
                B_aug = np.vstack((B, np.zeros((dimension, 3))))
            else:
                A_aug, B_aug = A, B
            weights, _, _, _ = np.linalg.lstsq(A_aug, B_aug, rcond=None)
            delta[kp] = -weights.T.reshape(3, self.num_sc, 3)

        compact_ifc = np.asarray(self.baseline_fc.ifc, dtype=float) + delta
        if not np.all(np.isfinite(compact_ifc)):
            raise FloatingPointError("IFC2 fit produced nonfinite values")
        fc = StrictForceConstants(
            primitive=self.primitive,
            supercell=self.supercell,
            supercell_matrix=self.supercell_matrix.copy(),
            prim_indices=self.prim_indices.copy(),
            r_lattice_shifts=self.r_shifts.copy(),
            ifc=compact_ifc.copy(),
        )
        if self.symmetrize:
            fc.ifc = self._symmetrize_ifc(fc.ifc)
        # Pair exchange and ASR are coupled: applying a one-sided diagonal
        # correction to the full matrix can break block symmetry. The revised
        # StrictForceConstants.apply_asr performs alternating projections.
        if self.asr_mode not in ("none", "off", "false"):
            fc.apply_asr(self.asr_mode)
        prediction = self._forces_from_ifc(fc.ifc, disp)
        offsets = np.asarray([(frc-prediction)[:, self.prim_indices == kp].mean(axis=(0, 1))
                              for kp in range(self.num_prim)])
        error = prediction + offsets[self.prim_indices][None, :, :] - frc
        centered_force = frc - frc.mean(axis=0, keepdims=True)
        self.fit_diagnostics = dict(
            frames=nframes, rank_by_basis=rank_diagnostics,
            force_rmse_ev_per_angstrom=float(np.sqrt(np.mean(error**2))),
            force_relative_rmse=float(np.linalg.norm(error)/max(np.linalg.norm(centered_force), 1e-30)),
            constant_force_offsets=offsets.tolist(),
            constraint_relative_change=float(np.linalg.norm(fc.ifc-compact_ifc)/
                                             max(np.linalg.norm(compact_ifc), 1e-30)),
            spatial_symmetrization=bool(self.symmetrize))
        return fc

    def _expand_ifc(self, tensor: np.ndarray) -> np.ndarray:
        blocks = np.empty((self.num_sc, 3, self.num_sc, 3), dtype=float)
        for i, kp in enumerate(self.prim_indices):
            blocks[i] = tensor[kp][:, self.pair_map[i], :]
        return blocks.reshape(3*self.num_sc, 3*self.num_sc)

    def _symmetrize_ifc(self, tensor: np.ndarray) -> np.ndarray:
        """Optional post-fit space-group projection compatible with this cell.

        This is not a symmetry-constrained least-squares optimization. Operations
        incompatible with the finite supercell are excluded explicitly.
        """
        operations = symmetry_operations(self.primitive, self.symmetry_prec)
        average = np.zeros_like(tensor, dtype=float)
        blocks = tensor.transpose(0, 2, 1, 3)
        total = average.transpose(0, 2, 1, 3)
        count = 0
        for perm, matrix, _, images in _supercell_maps(
            self.supercell, self.ref_sc_indices, self.symmetry_prec, operations
        ):
            # Each transformed row is reanchored at its own home cell. No
            # full supercell Hessian or wrapping along vacuum axes is needed.
            total[perm[:, None], images] += matrix.T @ blocks @ matrix
            count += 1
        if not count:
            raise ValueError("No compatible TDEP reference symmetry operations.")
        self.diagnostics["compatible_symmetry_operations"] = count
        return average / count

    def _canonical_displacements(self, fc: StrictForceConstants, count: int,
                                 scale: float, rng: np.random.Generator) -> np.ndarray:
        """Harmonic canonical covariance in the translation-free normal modes."""
        hessian = self._expand_ifc(fc.ifc)
        residual = np.linalg.norm(hessian-hessian.T)/max(np.linalg.norm(hessian), 1e-30)
        if residual > 1e-7:
            raise ValueError("Canonical sampling requires pair-symmetric reference IFCs")
        mass = np.repeat(np.asarray(self.supercell.masses)*AMU_TO_EV_FS2_PER_ANG2, 3)
        root_mass = np.sqrt(mass)
        dynamical = .5*(hessian+hessian.T)/np.outer(root_mass, root_mass)
        translation = np.zeros((3*self.num_sc, 3))
        for axis in range(3):
            translation[axis::3, axis] = root_mass[axis::3]
        basis = np.linalg.qr(translation, mode='complete')[0][:, 3:]
        if basis.shape[1] == 0:
            raise ValueError("No internal modes: use a larger TDEP sampling supercell")
        eigenvalues, vectors = np.linalg.eigh(basis.T @ dynamical @ basis)
        tolerance = max(float(np.max(np.abs(eigenvalues)))*1e-10, 1e-14)
        if np.any(eigenvalues <= tolerance):
            raise ValueError(
                "Canonical sampling requires positive internal-mode stiffnesses; "
                "use MD sampling or supply stable baseline_fc. Soft/imaginary modes "
                "are not replaced by absolute values or arbitrary frequency floors.")
        if self.quantum_sampling:
            omega = np.sqrt(eigenvalues)  # rad/fs
            hbar = HBAR_EV_S * 1e15      # eV fs
            if self.temperature_k == 0:
                variance = hbar/(2*omega)
            else:
                x = hbar*omega/(2*BOLTZMANN_CONSTANT_EV_K*self.temperature_k)
                variance = hbar/(2*omega)/np.tanh(x)
        else:
            variance = BOLTZMANN_CONSTANT_EV_K*self.temperature_k/eigenvalues
        # Use the symmetric covariance square root in a fixed internal basis.
        # Eigenvector signs/rotations in a degenerate multiplet then cannot
        # change the finite-sample ensemble during common-seed iterations.
        covariance_root = (vectors * np.sqrt(variance)[None, :]) @ vectors.T
        normals = rng.normal(size=(count, len(eigenvalues)))
        displacement = (normals @ covariance_root @ basis.T)/root_mass[None, :]
        return (scale*displacement).reshape(count, self.num_sc, 3)

    def sample_stochastic_configurations(
        self,
        num_samples: int = 40,
        amplitude_scale: float = 1.0,
        random_seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample a harmonic canonical ensemble, or explicit legacy probes.

        Classical sampling uses kBT/omega^2 in mass-weighted normal coordinates;
        quantum_sampling additionally supports Bose zero-point fluctuations.
        Rigid translations are projected out. legacy is the former isotropic
        heuristic and is not a thermodynamic ensemble.
        """
        if int(num_samples) != num_samples or num_samples < 2:
            raise ValueError("num_samples must be an integer >= 2")
        if not np.isfinite(amplitude_scale) or amplitude_scale <= 0:
            raise ValueError("amplitude_scale must be positive and finite")
        rng = np.random.default_rng(random_seed)
        reference_fc = getattr(self, "_sampling_reference", self.baseline_fc)
        if self.stochastic_sampling == "legacy":
            spring = [abs(float(reference_fc.ifc[kp, a, i, a]))
                      for kp, i in enumerate(self.ref_sc_indices) for a in range(3)]
            k_eff = max(float(np.mean(spring)), 1.0)
            sigma = np.sqrt(8.617333262145e-5*max(self.temperature_k, 1.0)/k_eff)*amplitude_scale
            noises = rng.normal(0.0, sigma, size=(int(num_samples), self.num_sc, 3))
            noises -= noises.mean(axis=1, keepdims=True)
        else:
            noises = self._canonical_displacements(reference_fc, int(num_samples), amplitude_scale, rng)
        reference = np.asarray(self.supercell.cartesian_coords, dtype=float)
        positions, forces = [], []

        def snapshots():
            # Sample once in the parent and preserve the unwrapped coordinates.
            for noise in noises:
                sample = self.supercell.copy()
                sample.cartesian_coords = reference + noise
                positions.append(np.asarray(sample.cartesian_coords, dtype=float).copy())
                yield sample

        with force_evaluator(self.potential, self._execution_params) as evaluate:
            for values in evaluate(snapshots()):
                f = np.asarray(values, dtype=float)
                if f.shape != reference.shape or not np.all(np.isfinite(f)):
                    raise ValueError("Potential returned invalid sampled forces")
                forces.append(f.copy())
        if len(forces) != len(noises):
            raise ValueError("Incomplete TDEP ensemble")
        return np.asarray(positions), np.asarray(forces)

    def run(
        self,
        mode: str = "stochastic",
        num_samples: int = 40,
        md_steps: int = 2000,
        stride: int = 20,
    ) -> StrictForceConstants:
        """Run stochastic or NVT trajectory fitting, preserving legacy API."""
        if str(mode).strip().lower() == "md" and (
            self._execution_params["num_workers"] > 1
            or self._execution_params["parallel_backend"] == "mpi"
            or self._execution_params["inference_batch"] > 1
        ):
            raise ValueError("A continuous TDEP MD trajectory requires serial execution")
        with reuse_force_workers(self.potential):
            return self._run(mode, num_samples, md_steps, stride)

    def _run(self, mode, num_samples, md_steps, stride):
        """Advance the fit only after the current ensemble is complete."""
        started = time.time()
        normalized = str(mode).strip().lower()
        if normalized not in ("stochastic", "md"):
            raise ValueError("mode must be 'stochastic' or 'md'")
        sys.stdout.write("=" * 80 + "\n")
        sys.stdout.write(f"{'CANVAS TDEP EFFECTIVE IFC2 FIT':^80}\n")
        sys.stdout.write(f"  Target Temperature : {self.temperature_k:.1f} K\n")
        sys.stdout.write(f"  Sampling Scheme    : {normalized.upper()}\n")
        sys.stdout.write("=" * 80 + "\n")
        self.fit_diagnostics = {}
        self.diagnostics = dict(mode=normalized, target_temperature_k=self.temperature_k,
                                stochastic_sampling=self.stochastic_sampling,
                                quantum_sampling=bool(self.quantum_sampling),
                                random_seed=self.random_seed, iterations=[])
        if normalized == "stochastic":
            if isinstance(num_samples, (bool, np.bool_)) or int(num_samples) != num_samples or num_samples < 2:
                raise ValueError("num_samples must be an integer >= 2")
            if self.temperature_k == 0 and not self.quantum_sampling and self.stochastic_sampling == "canonical":
                fitted = copy.copy(self.baseline_fc)
                fitted.ifc = self.baseline_fc.ifc.copy()
                self.diagnostics.update(status="classical_zero_temperature_baseline", converged=None)
                return fitted
            current = copy.copy(self.baseline_fc)
            current.ifc = self.baseline_fc.ifc.copy()
            converged = False
            try:
                for iteration in range(self.max_iterations):
                    self._sampling_reference = current
                    # Common random numbers reduce noise in the self-consistency
                    # residual while retaining the correct ensemble at each step.
                    coordinates, forces = self.sample_stochastic_configurations(
                        num_samples=num_samples, random_seed=self.random_seed)
                    # This sampler returns unwrapped positions used in the
                    # force evaluation. A minimum image can change the sample.
                    disp = coordinates - self.supercell.cartesian_coords
                    fitted = self.fit_force_constants(disp, forces)
                    change = float(np.linalg.norm(fitted.ifc-current.ifc)/max(np.linalg.norm(current.ifc), 1e-30))
                    self.diagnostics['iterations'].append(dict(iteration=iteration+1,
                        relative_ifc_change=change, fit=dict(self.fit_diagnostics)))
                    if self.max_iterations == 1 or change <= self.convergence_tol:
                        converged = change <= self.convergence_tol
                        break
                    # Return the raw fitted IFC if this is the last allowed step.
                    if iteration+1 < self.max_iterations:
                        current = copy.copy(fitted)
                        current.ifc = self.mixing*fitted.ifc + (1-self.mixing)*self._sampling_reference.ifc
            finally:
                self.__dict__.pop('_sampling_reference', None)
            self.diagnostics.update(status=("single_pass" if self.max_iterations == 1 else
                                            "self_consistent" if converged else "iteration_limit"),
                                    converged=converged if self.max_iterations > 1 else None)
            if self.max_iterations > 1 and not converged:
                warnings.warn("TDEP self-consistency did not converge within max_iterations; "
                              "returning the last fit with diagnostics['converged']=False.",
                              RuntimeWarning, stacklevel=2)
        else:
            if int(md_steps) != md_steps or md_steps < 2:
                raise ValueError("md_steps must be an integer >= 2")
            if int(stride) != stride or stride <= 0:
                raise ValueError("stride must be a positive integer")
            if self.temperature_k == 0:
                raise ValueError("NVT TDEP sampling requires temperature_k > 0; use FD at 0 K")
            if self.equilibration_steps is not None and self.equilibration_steps >= md_steps:
                raise ValueError("equilibration_steps must be smaller than md_steps")
            md_params = {
                "ensemble": "nvt_bussi", "steps": int(md_steps), "timestep_fs": self.dt_fs,
                "temperature_k": self.temperature_k, "random_seed": self.random_seed,
                "log_interval": max(10, int(md_steps) // 4),
                "trajectory_interval": int(stride), "output_prefix": "tdep_sampling",
                # Never replace the displacement pairs with the MD journal.
                # An interruption can precede the first MD step. Only resume
                # an existing trajectory, using MD's normal identity checks.
                "checkpoint_file": str(self._md_checkpoint),
                "resume_calc": self._resume and self._md_checkpoint.is_file(),
            }
            if self._auto_plot is not None:
                md_params["auto_plot"] = self._auto_plot
            result = MDEngine(struct=self.supercell, potential=self.potential, params=md_params).run()
            all_coords = np.asarray(result.trajectory_coords, dtype=float)
            all_forces = np.asarray(result.trajectory_forces, dtype=float)
            if all_coords.shape != all_forces.shape or all_coords.ndim != 3:
                raise ValueError("MD trajectory coordinates and forces must have identical 3D shapes")
            if self.equilibration_steps is None:
                discard = int(len(all_coords)*0.3)  # Historical default.
            else:
                # MDEngine records step zero and then each multiple of stride.
                discard = int(np.searchsorted(np.arange(len(all_coords))*int(stride),
                                               self.equilibration_steps, side='left'))
            coordinates, forces = all_coords[discard:], all_forces[discard:]
            if len(coordinates) < 2:
                raise ValueError("Fewer than two MD snapshots remain after equilibration")
            disp = self.compute_mic_displacements(coordinates)
            self._record_md_diagnostics(result, disp, discard, int(stride))
            fitted = self.fit_force_constants(disp, forces)
            self.diagnostics.update(status="md_fit", fit=dict(self.fit_diagnostics))
        sys.stdout.write(f">>> [TDEPEngine] IFC2 fitting completed in {time.time() - started:.2f} s.\n")
        return fitted

    def _record_md_diagnostics(self, result: Any, disp: np.ndarray, discard: int, stride: int) -> None:
        centered = (disp-disp.mean(axis=0, keepdims=True)).reshape(len(disp), -1)
        variance = float(np.mean(np.sum(centered*centered, axis=1)))
        autocorrelation_sum = 0.0
        if variance > 1e-30:
            for lag in range(1, min(len(disp)//2, 100)):
                rho = float(np.mean(np.sum(centered[:-lag]*centered[lag:], axis=1))/variance)
                if rho <= 0:
                    break
                autocorrelation_sum += rho
        effective = len(disp)/(1+2*autocorrelation_sum)
        self.diagnostics.update(retained_frames=len(disp), discarded_frames=discard,
                                effective_frames_estimate=float(effective), dt_fs=self.dt_fs,
                                trajectory_stride=stride)
        temperatures = np.asarray(getattr(result, 'temperatures', []), dtype=float)
        times = np.asarray(getattr(result, 'time_points_fs', []), dtype=float)
        if temperatures.shape == times.shape and temperatures.ndim == 1 and temperatures.size:
            retained = temperatures[times >= discard*stride*self.dt_fs]
            if retained.size and np.all(np.isfinite(retained)):
                mean = float(retained.mean())
                self.diagnostics['retained_temperature_mean_k'] = mean
                self.diagnostics['retained_temperature_std_k'] = float(retained.std())
                if abs(mean-self.temperature_k) > .1*self.temperature_k:
                    warnings.warn(f"Retained MD mean temperature {mean:.2f} K differs "
                                  f"from target {self.temperature_k:.2f} K by more than 10%.",
                                  RuntimeWarning, stacklevel=2)
        if effective < 10:
            warnings.warn(f"TDEP MD has only about {effective:.1f} effective frames; "
                          "check trajectory length and sampling correlation.", RuntimeWarning, stacklevel=2)


__all__ = ["TDEPEngine"]
