"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.correlation
Author: CANVAS Core Development Team

Theoretical Foundations & Mathematical Formulations:
=====================================================
1. Supercell Dynamical Matrix Diagonalization:
   Constructs the real-space mass-weighted dynamical matrix in the supercell:
       D_{a alpha, b beta} = Phi_{a alpha, b beta} / sqrt(M_a * M_b)
   Solving the real symmetric eigenvalue problem yields eigenvalues omega_mu^2
   and orthonormal polarization eigenvectors e_mu.

2. Quantum Thermal Displacement Variance (Mode Length Squared a_mu^2):
   For each normal mode mu with linear frequency nu_mu (in THz) at temperature T:
       a_mu^2(T) = (hbar / (4 * pi * nu_mu)) * coth( hbar * 2 * pi * nu_mu / (2 * k_B * T) )
   Physical unit of a_mu^2 is [AMU * Angstrom^2].

3. Displacement-Displacement Correlation Matrix (Psi) and Inverse (Upsilon):
       Psi_{i, j}(T)     = sum_{mu} (a_mu^2 / sqrt(M_i * M_j)) * e_{i, mu} * e_{j, mu}   [Angstrom^2]
       Upsilon_{i, j}(T) = sum_{mu} (sqrt(M_i * M_j) / a_mu^2) * e_{i, mu} * e_{j, mu}   [1 / Angstrom^2]
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np

from canvas.constants import (
    AMU_TO_KG,
    BOLTZMANN_CONSTANT_EV_K,
    EV_TO_JOULE,
    HBAR_PLANCK_EV_PER_THZ,
    HBAR_SI,
)
from canvas.core.structure import Structure


class SupercellCorrelationMatrix:
    """
    Computes exact quantum-statistical displacement correlation matrices (Psi and Upsilon)
    and generates stochastic atomic displacement ensembles in the supercell.
    """

    def __init__(
        self,
        supercell: Structure,
        fc2_full: np.ndarray,
        cutoff_frequency_thz: float = 0.05,
    ) -> None:
        self.supercell = supercell
        self.num_sc = supercell.num_atoms
        self.dim = 3 * self.num_sc
        self.cutoff_freq = max(1e-4, float(cutoff_frequency_thz))
        self._sqrt_mass = np.sqrt(np.repeat(np.asarray(supercell.masses, dtype=float), 3))

        # Canonical (atom, Cartesian, atom, Cartesian) takes precedence when
        # three atoms make the legacy layout indistinguishable by shape.
        fc = np.asarray(fc2_full, dtype=np.float64)
        if fc.shape != (self.num_sc, 3, self.num_sc, 3) and fc.shape == (
            self.num_sc, self.num_sc, 3, 3
        ):
            fc = np.transpose(fc, (0, 2, 1, 3))
        self.fc2_2d = fc.reshape(self.dim, self.dim)
        self.fc2_2d = 0.5 * (self.fc2_2d + self.fc2_2d.T)

        # Conversion factor from sqrt(eV / (Angstrom^2 * AMU)) to linear THz
        self.factor_to_thz = (
            math.sqrt(EV_TO_JOULE / (1e-20 * AMU_TO_KG)) / (2.0 * math.pi * 1e12)
        )

        # Quantum variance prefactor: hbar / (4 * pi * 10^12 * AMU_TO_KG) in [AMU * Angstrom^2 * THz]
        self.hbar_over_4pi_amu_ang2 = (
            HBAR_SI / (4.0 * math.pi * 1e12 * AMU_TO_KG * 1e-20)
        )

        self.frequencies_thz: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.eigenvectors: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.psi_matrix: Optional[np.ndarray] = None
        self.upsilon_matrix: Optional[np.ndarray] = None

        self._solve_supercell_phonons()

    def full_spectrum_thz(self) -> np.ndarray:
        """Reproduce the signed, unprojected spectrum of older FC2 archives.

        Return all 3*Ns modes in THz, including numerical translation roots.
        This diagnostic needs the original pre-export Hessian and LAPACK
        convention for reproducibility near zero. It never enters sampling.
        """
        inverse = 1.0 / self._sqrt_mass
        dynamical = inverse[:, None] * self.fc2_2d * inverse[None, :]
        # The historical code used the lower triangle and requested vectors.
        # A values-only driver can change the sqrt(eps) acoustic frequencies.
        values, _ = np.linalg.eigh(0.5 * (dynamical + dynamical.T))
        return np.sign(values) * np.sqrt(np.abs(values)) * self.factor_to_thz

    def _solve_supercell_phonons(self) -> None:
        """Diagonalize only the internal, mass-weighted subspace."""
        dynmat = self.fc2_2d / np.outer(self._sqrt_mass, self._sqrt_mass)
        translations = np.kron(self._sqrt_mass[::3, None], np.eye(3))
        basis = np.linalg.qr(translations, mode="complete")[0]
        internal = basis[:, 3:]
        reduced = internal.T @ dynmat @ internal
        eigvals, vectors = np.linalg.eigh(0.5 * (reduced + reduced.T))
        tolerance = np.finfo(float).eps * self.dim * np.max(np.abs(eigvals), initial=0.0)
        eigvals[np.abs(eigvals) <= tolerance] = 0.0
        internal_freqs = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * self.factor_to_thz
        self.internal_frequencies_thz = internal_freqs

        frequencies = np.concatenate((np.zeros(3), internal_freqs))
        order = np.argsort(frequencies, kind="stable")
        self.frequencies_thz = frequencies[order]
        self.eigenvectors = np.column_stack((basis[:, :3], internal @ vectors))[:, order]
        self._internal_modes = order >= 3

    def _mode_variances(self, temperature_k: float, fold_imaginary: bool) -> np.ndarray:
        if not np.isfinite(temperature_k) or temperature_k < 0:
            raise ValueError("SSCHA requires a finite nonnegative temperature.")

        frequencies = self.frequencies_thz
        active = self._internal_modes & (fold_imaginary | (frequencies > 0.0))
        trial = frequencies[active]
        # A nonpositive internal mode needs a finite Gaussian trial width.
        # Positive modes always use their actual frequency, even below the floor.
        trial = np.where(trial > 0.0, trial, np.maximum(-trial, self.cutoff_freq))
        variance = self.hbar_over_4pi_amu_ang2 / trial
        if temperature_k > 0.0:
            x = trial * HBAR_PLANCK_EV_PER_THZ / (2.0 * BOLTZMANN_CONSTANT_EV_K * temperature_k)
            variance /= np.tanh(x)
        out = np.zeros(self.dim)
        out[active] = variance
        return out

    def _set_matrices(self, variance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        precision = np.divide(1.0, variance, out=np.zeros_like(variance), where=variance > 0.0)
        scaled_e_psi = self.eigenvectors / self._sqrt_mass[:, None]
        psi = (scaled_e_psi * variance) @ scaled_e_psi.T
        self.psi_matrix = 0.5 * (psi + psi.T)
        scaled_e_ups = self._sqrt_mass[:, None] * self.eigenvectors
        upsilon = (scaled_e_ups * precision) @ scaled_e_ups.T
        self.upsilon_matrix = 0.5 * (upsilon + upsilon.T)
        return self.psi_matrix, self.upsilon_matrix

    def compute_matrices(
        self,
        temperature_k: float,
        fold_imaginary: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the displacement covariance and its inverse on the internal
        subspace at temperature T (in Kelvin). If fold_imaginary is false,
        include only positive internal modes.
        """
        return self._set_matrices(self._mode_variances(temperature_k, fold_imaginary))

    def sample_displacements(
        self,
        num_samples: int,
        temperature_k: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Draws random atomic displacement snapshots distributed according to the
        quantum Gaussian density matrix:
            rho(u) ~ exp( -1/2 * u^T * Upsilon * u )
        """
        if rng is None:
            rng = np.random.default_rng(42)

        variance = self._mode_variances(temperature_k, fold_imaginary=True)
        self._set_matrices(variance)
        transform_mat = self.eigenvectors * np.sqrt(variance) / self._sqrt_mass[:, None]

        # Generate antithetic pairs (+z and -z) for variance reduction
        half_n = max(1, (num_samples + 1) // 2)
        z_half = rng.standard_normal((half_n, self.dim))
        z_full = np.vstack([z_half, -z_half])[:num_samples]

        u_flat = z_full @ transform_mat.T
        u_cart = u_flat.reshape(num_samples, self.num_sc, 3)

        # Strictly remove mass-weighted center-of-mass translation drift per snapshot
        atom_masses = self._sqrt_mass[::3]**2
        total_mass = float(np.sum(atom_masses))
        com_drift = np.sum(u_cart * atom_masses[None, :, None], axis=1, keepdims=True) / total_mass
        u_cart -= com_drift

        return u_cart


__all__ = ["SupercellCorrelationMatrix"]
