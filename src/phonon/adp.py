"""CANVAS harmonic atomic-displacement parameters and Debye-temperature inversion.

The PUBLIC API of this module is unchanged:
    AtomicDisplacementEngine(solver, mesh=(16, 16, 16))
    compute_adp_tensors(temperatures)
    invert_debye_temperatures(temperatures, cv_molar)
    save_adp_dat(filename='phonon_adp.dat', temperatures=None)

All phonon frequencies are *cyclic* frequencies in THz, not angular
frequencies. Accordingly, E = h * nu and omega = 2*pi*nu. Mass-weighted
polarization vectors returned by StrictPhononSolver are assumed orthonormal.

U_ab(k,T) = [hbar/(2*M_k*Nq)] * sum_{q,s} [coth(h*nu/(2*kBT))/omega]
             * Re[e_{k,a}(q,s) * conj(e_{k,b}(q,s))].

U is a physical Cartesian tensor in square angstroms. The returned 'msd'
retains the historical CANVAS convention, trace(U)/3 (one-direction mean
square displacement), *not* trace(U) (the total 3D displacement variance).

The reciprocal mesh is Gamma-centered. For a 3D crystal, its single q=Gamma
point has three unphysical rigid-translation modes; those three modes are
excluded, while finite-frequency optical modes at Gamma remain included.
The error associated with excluding these modes vanishes as Nq grows.
For 2D/1D and exceptionally soft modes, ADP convergence requires additional
physical care; regularization of their divergences is not introduced silently.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from canvas.constants import (
    AMU_TO_EV_FS2_PER_ANG2,
    BOLTZMANN_CONSTANT_EV_K,
    GAS_CONSTANT_R,
    HBAR_PLANCK_EV_PER_THZ,
)
from canvas.phonon.nac import SheetNAC
from canvas.phonon.solver import StrictPhononSolver

# hbar/[2 (1 amu) (2*pi*1 THz)] in Angstrom^2. The 2*pi is already included.
ADP_PREFACTOR_ANG2: float = HBAR_PLANCK_EV_PER_THZ * 1e6 / (8 * math.pi**2 * AMU_TO_EV_FS2_PER_ANG2)

# Order-96 Gauss-Legendre quadrature is smooth and accurate for finite Debye
# integration bounds; the x>60 tail is handled analytically/asymptotically.
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(96)
_FULL_DEBYE_INTEGRAL = 4.0 * math.pi**4 / 15.0


def _debye_heat_capacity(theta: float, temperature: float, natoms: int) -> float:
    """Compute Debye Cv in J/(mole of primitive cells K), without overflow.

    The Debye integral is 9*n*R*(T/theta)^3*I(theta/T), where
    I(y) = integral_0^y x^4*exp(x)/(exp(x)-1)^2 dx.
    The equivalent integrand x^4*exp(-x)/(1-exp(-x))^2 is stable for x>0.
    """
    limit = 3.0 * natoms * GAS_CONSTANT_R
    if theta <= 0.0:
        return limit
    if temperature <= 0.0:
        return 0.0
    y = theta / temperature
    if y < 1.0e-3:
        # Debye's high-temperature expansion, including the first two terms.
        return limit * (1.0 - y*y/20.0 + y**4/560.0)
    if y >= 65.0:
        integral = _FULL_DEBYE_INTEGRAL
    else:
        x = 0.5 * y * (_GAUSS_X + 1.0)
        emx = np.exp(-x)
        kernel = x**4 * emx / (-np.expm1(-x))**2
        integral = float(0.5*y*np.dot(_GAUSS_W, kernel))
    return float(9.0*natoms*GAS_CONSTANT_R*integral/(y**3))


class AtomicDisplacementEngine:
    """BZ-integrated anisotropic harmonic ADPs and effective Debye temperatures."""

    def __init__(
        self,
        solver: StrictPhononSolver,
        mesh: Tuple[int, int, int] = (16, 16, 16),
    ) -> None:
        """Initialize without changing the existing constructor signature.

        The mesh must be a tuple of three strictly positive integer divisions.
        The first Brillouin-zone mesh is Gamma-centered for consistency with
        existing CANVAS phonon DOS and scattering workflows.
        """
        if len(mesh) != 3 or any(int(v) != v or int(v) < 1 for v in mesh):
            raise ValueError("ADP mesh must consist of three positive integers.")
        self.solver = solver
        self.mesh = tuple(int(v) for v in mesh)
        self.primitive = solver.fc.primitive
        self.num_prim = solver.num_prim
        self.dim = solver.dim
        if self.dim != 3 * self.num_prim:
            raise ValueError("Solver mode count must be three times the primitive atom count.")

    def compute_adp_tensors(
        self,
        temperatures: Sequence[float],
    ) -> Dict[str, np.ndarray]:
        """Return Cartesian U, legacy directional MSD, and CIF-order components.

        Output keys and shapes remain unchanged:
            T      : (N_T,), K
            U_cart : (N_T, N_atom, 3, 3), Angstrom^2
            msd    : (N_T, N_atom), trace(U)/3, Angstrom^2
            u_cif  : (N_T, N_atom, 6), (11,22,33,23,13,12), Angstrom^2

        Negative frequencies from the solver denote imaginary modes. Significant
        imaginary frequencies invalidate an equilibrium harmonic ADP and cause
        an error rather than being silently discarded. At the exactly Gamma
        point, only three translation modes with near-zero frequencies are
        excluded. Any additional near-zero mode is explicitly rejected.
        """
        grid_indices = np.indices(self.mesh).reshape(3, -1).T
        q_frac = grid_indices / np.asarray(self.mesh, dtype=np.float64)
        b_recip = self.primitive.reciprocal_lattice
        if isinstance(getattr(self.solver, "nac", None), SheetNAC):
            b_recip = SheetNAC.reciprocal(self.primitive)
        return self._integrate_adp_tensors(
            # Eigenvectors and displacement prefactors must use the same isotope
            # masses. U(0) scales as M**(-1/2) for a fixed harmonic IFC.
            self.solver.solve_eigenvalues, self.solver._masses(),
            b_recip, q_frac, temperatures,
        )

    @staticmethod
    def _integrate_adp_tensors(solve, masses, b_recip, q_frac, temperatures):
        """Integrate mass-weighted eigenpairs in the cell and basis of the supplied solver."""
        t_arr = np.asarray(temperatures, dtype=np.float64)
        if t_arr.ndim != 1 or not np.all(np.isfinite(t_arr)) or np.any(t_arr < 0):
            raise ValueError("temperatures must be a 1D array of finite, nonnegative K values.")
        masses = np.asarray(masses, dtype=np.float64)
        num_atoms = masses.size
        dim = 3 * num_atoms
        if masses.ndim != 1 or np.any(~np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("Site masses must be positive and finite (amu).")
        b_recip = np.asarray(b_recip, dtype=np.float64)
        if b_recip.shape != (3, 3) or not np.all(np.isfinite(b_recip)):
            raise ValueError("Invalid reciprocal-lattice matrix.")

        total_q = len(q_frac)
        q_cart_grid = q_frac @ b_recip
        u_cart = np.zeros((t_arr.size, num_atoms, 3, 3), dtype=np.float64)
        cutoff_thz = 1.0e-4  # numerical rigid-translation cutoff only at Gamma

        for frac, q_cart in zip(q_frac, q_cart_grid):
            freqs, eigvecs = solve(q_cart)
            freqs = np.asarray(freqs, dtype=np.float64)
            eigvecs = np.asarray(eigvecs, dtype=np.complex128)
            if freqs.shape != (dim,) or eigvecs.shape != (dim, dim):
                raise ValueError("Solver returned inconsistent phonon mode shapes.")
            if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(eigvecs)):
                raise ValueError("Non-finite phonon frequencies or eigenvectors encountered.")

            is_gamma = bool(np.max(np.abs(frac)) < 1.0e-12)
            near_zero = np.flatnonzero(np.abs(freqs) <= cutoff_thz)
            if is_gamma:
                if near_zero.size < 3:
                    raise ValueError("Gamma-point acoustic modes are not near zero; verify IFC2 ASR.")
                if near_zero.size > 3:
                    raise ValueError("Extra Gamma-point zero modes make harmonic ADP divergent.")
                skip_modes = set(int(v) for v in near_zero)
            else:
                skip_modes = set()
                if near_zero.size:
                    raise ValueError(
                        "Near-zero modes at non-Gamma q: ADP requires mesh-convergence "
                        "analysis or physical regularization, not silent deletion."
                    )
            if np.any(freqs < -cutoff_thz):
                raise ValueError("Imaginary phonon mode found; harmonic ADP is not defined for this state.")

            for mode in range(dim):
                if mode in skip_modes:
                    continue
                nu = float(freqs[mode])
                if nu <= 0.0:
                    raise ValueError("Unexpected non-positive phonon frequency.")
                # coth[x/2] = 1 + 2/(exp(x)-1), x = h*nu/(k_B*T).
                # Avoid overflow for large x; use expm1 for small x.
                coth = np.ones(t_arr.size, dtype=np.float64)
                positive_t = t_arr > 0.0
                if np.any(positive_t):
                    x = (HBAR_PLANCK_EV_PER_THZ*nu) / (BOLTZMANN_CONSTANT_EV_K*t_arr[positive_t])
                    occupation = np.zeros_like(x)
                    finite_x = x < 700.0
                    occupation[finite_x] = 1.0 / np.expm1(x[finite_x])
                    coth[positive_t] += 2.0*occupation

                e_mode = eigvecs[:, mode]
                for kp in range(num_atoms):
                    ek = e_mode[3*kp:3*kp+3]
                    # Hermitian eigenvectors can have arbitrary phases: the
                    # product e_a*conj(e_b) is invariant under phase changes.
                    polarization = np.real(np.outer(ek, ek.conj()))
                    prefactor = ADP_PREFACTOR_ANG2/(masses[kp]*nu*total_q)
                    u_cart[:, kp, :, :] += (prefactor*coth)[:, None, None]*polarization

        u_cart = 0.5*(u_cart + np.swapaxes(u_cart, -1, -2))
        msd = np.trace(u_cart, axis1=-2, axis2=-1)/3.0
        u_cif = u_cart[:, :, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        return {"T": t_arr, "U_cart": u_cart, "msd": msd, "u_cif": u_cif}

    def invert_debye_temperatures(
        self,
        temperatures: Sequence[float],
        cv_molar: Sequence[float],
    ) -> np.ndarray:
        """Invert Debye Cv(T, theta) using stable quadrature and monotone bisection.

        Both inputs must have identical one-dimensional shapes. Cv must be in
        J/(mole of *primitive cells* K), including 3*N_primitive vibrational
        degrees of freedom; the corresponding Dulong-Petit limit is 3*N*R.

        T=0 provides no information about theta because Cv(0)=0 for all
        positive Debye temperatures: return NaN rather than invent 500 K.
        Cv=0 at finite T implies theta -> infinity; return +inf.
        Cv=3*N*R implies theta -> 0; return 0.
        Values outside this physical interval raise an error.
        """
        t_arr = np.asarray(temperatures, dtype=np.float64)
        cv_arr = np.asarray(cv_molar, dtype=np.float64)
        if (t_arr.ndim != 1 or cv_arr.shape != t_arr.shape or
                not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(cv_arr)) or
                np.any(t_arr < 0)):
            raise ValueError("T and Cv must be same-length finite 1D arrays; T >= 0.")
        limit = 3.0*self.num_prim*GAS_CONSTANT_R
        if np.any(cv_arr < -1e-10*limit) or np.any(cv_arr > limit*(1.0+1e-8)):
            raise ValueError("Cv lies outside the Debye interval [0, 3*N*R].")

        theta_d = np.empty_like(t_arr)
        for i, (temp, cv) in enumerate(zip(t_arr, cv_arr)):
            if temp == 0.0:
                theta_d[i] = np.nan
                continue
            if cv <= 0.0:
                theta_d[i] = np.inf
                continue
            if cv >= limit:
                theta_d[i] = 0.0
                continue
            # Adaptive bracketing avoids the old artificial [10,3000] K limit.
            lo, hi = 0.0, max(10.0*temp, 100.0)
            for _ in range(1024):
                if _debye_heat_capacity(hi, temp, self.num_prim) <= cv:
                    break
                hi *= 2.0
                if not math.isfinite(hi):
                    raise OverflowError("Unable to bracket Debye temperature.")
            else:
                raise RuntimeError("Debye temperature bracketing did not converge.")

            for _ in range(85):
                mid = 0.5*(lo+hi)
                if _debye_heat_capacity(mid, temp, self.num_prim) > cv:
                    lo = mid
                else:
                    hi = mid
            theta_d[i] = 0.5*(lo+hi)
        return theta_d

    def save_adp_dat(
        self,
        filename: str = "phonon_adp.dat",
        temperatures: Optional[Sequence[float]] = None,
    ) -> None:
        """Save the unchanged text table: T, atom, element, MSD, six CIF U values."""
        if temperatures is None:
            temperatures = np.linspace(0.0, 1000.0, 101)
        data = self.compute_adp_tensors(temperatures)
        out_path = Path(filename).expanduser().resolve()
        elements = self.primitive.elements
        lines = [
            "# CANVAS Atomic Displacement Parameters (ADP / Debye-Waller U_ij)",
            "# Format: Temperature (K), MSD (A^2), U11, U22, U33, U23, U13, U12 (A^2)",
        ]
        header = f"# {'T(K)':>8} | {'Atom':^6} | {'Elem':^4} | {'MSD(A^2)':>12} | " + " ".join(
            f"{label:>12}" for label in ("U11", "U22", "U33", "U23", "U13", "U12")
        )
        lines.extend((header, "#" + "-"*105))
        for it, temp in enumerate(data["T"]):
            for kp in range(self.num_prim):
                values = " ".join(f"{v:12.6e}" for v in data["u_cif"][it, kp])
                lines.append(
                    f"  {temp:8.2f} | {kp+1:6d} | {elements[kp]:^4} | "
                    f"{data['msd'][it,kp]:12.6e} | {values}"
                )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.stdout.write(f">>> [AtomicDisplacementEngine] ADP report saved to: '{out_path}'\n")
        sys.stdout.flush()


__all__ = ["AtomicDisplacementEngine"]
