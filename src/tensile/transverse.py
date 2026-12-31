"""Joint ionic and transverse log-length minimization for tensile loading."""

import numpy as np
from scipy.optimize import minimize

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA as GPA
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.solvers import guarded_lbfgs


def length_stress(lattice, stress, axes):
    """Return the stresses conjugate to scaling individual lattice rows."""
    return np.diag(lattice @ stress @ np.linalg.inv(lattice))[axes]


class FreeShear:
    """Five cell variables in an orthonormal frame along the fixed load."""

    def __init__(self, lattice, axes):
        self.load, = set(range(3)).difference(axes)
        self.base = lattice.copy()
        e0 = lattice[self.load] / np.linalg.norm(lattice[self.load])
        e2 = np.cross(e0, lattice[axes[0]])
        e2 /= np.linalg.norm(e2)
        self.frame = np.stack((e0, np.cross(e2, e0), e2))

    @staticmethod
    def transform(q):
        """Lower triangular row deformation removes rotation about the load."""
        return np.array([
            [1., 0., 0.],
            [q[2], np.exp(q[0]), 0.],
            [q[3], q[4], np.exp(q[1])],
        ])

    def lattice(self, q):
        if not np.any(q):
            return self.base.copy()
        cell = self.base @ self.frame.T @ self.transform(q) @ self.frame
        cell[self.load] = self.base[self.load]
        return cell

    def residual(self, stress):
        """Two lateral normal and three shear stresses in the loading frame."""
        local = self.frame @ stress @ self.frame.T
        return local[[1, 2, 1, 2, 2], [1, 2, 0, 0, 1]]

    def gradient(self, q, stress):
        """Return dE/dq per current volume, including finite shear terms."""
        t = self.transform(q)
        local = self.frame @ stress @ self.frame.T
        g = np.linalg.solve(t.T, local)
        return np.array([
            g[1, 1] * t[1, 1], g[2, 2] * t[2, 2], g[1, 0], g[2, 0], g[2, 1]
        ])


class JointTransverse:
    """Minimize at fixed loading vectors using scaled displacements."""

    def __init__(self, structure, potential, axes, force_tol, stress_tol, *, relax_shear=False):
        self.opt = StructureOptimizer(
            structure,
            potential,
            relax_mode="positions",
            force_tol=force_tol,
            verbose=False,
            nprint=0,
            traj_interval=0,
        )
        self.base = self.opt.init_struct
        self.axes = list(axes)
        self.tol = stress_tol
        self.mask = self.base.selective_mask
        # Scale both blocks to sqrt(eV) with approximate diagonal stiffnesses
        # of 10 eV/Å² for displacements and 100 GPa for log strains.
        lengths = np.linalg.norm(self.base.lattice, axis=1)
        self.atom_scale = lengths * np.sqrt(10.0)
        self.cell_scale = np.sqrt(self.base.volume * 100.0 / GPA)
        self.shear = FreeShear(self.base.lattice, axes) if relax_shear else None
        self.ncell = 5 if relax_shear else len(axes)
        self.origin = np.zeros(self.ncell + self.mask.sum())
        self.accepted = None

    def geometry(self, x):
        """Apply affine cell changes and free fractional displacements."""
        n = self.ncell
        s = self.base.copy()
        q = x[:n] / self.cell_scale
        if self.shear:
            s.lattice = self.shear.lattice(q)
        else:
            lattice = s.lattice.copy()
            lattice[self.axes] *= np.exp(q)[:, None]
            s.lattice = lattice
        delta = np.zeros_like(s.frac_coords)
        delta[self.mask] = x[n:]
        s.frac_coords = self.base.frac_coords + delta / self.atom_scale
        return s

    def objective(self, x):
        """Return energy and its exact derivative in the scaled variables."""
        s = self.geometry(x)
        self.opt._validate_geometry(s)
        energy, forces, stress = self.opt._evaluate_potential(s)
        if stress is None:
            raise ValueError("Transverse relaxation requires Cauchy stress")
        normal = (
            self.shear.gradient(x[:self.ncell] / self.cell_scale, stress)
            if self.shear else length_stress(s.lattice, stress, self.axes)
        )
        atomic = -(forces @ s.lattice.T) / self.atom_scale
        grad = np.concatenate((s.volume * normal / self.cell_scale, atomic[self.mask]))
        return energy, grad

    def limit_step(self, x, direction, max_step):
        """Bound the log strain and nonaffine Cartesian displacement together."""
        n = self.ncell
        delta = np.zeros_like(self.base.frac_coords)
        delta[self.mask] = direction[n:]
        lattice = self.geometry(x).lattice
        dr = (delta / self.atom_scale) @ lattice
        largest = np.linalg.norm(dr, axis=1).max(initial=0.0)
        strain = np.max(np.abs(direction[:n])) / self.cell_scale
        return direction / max(1.0, strain / 0.03, largest / max_step)

    def accept(self, x):
        """Check both physical residuals only at accepted geometries."""
        s = self.geometry(x)
        energy, forces, stress = self.opt._evaluate_potential(s)
        self.accepted = (s, energy, forces, stress)
        self.opt.struct = s
        return self._converged(s, forces, stress)

    def _converged(self, s, forces, stress):
        residual = (
            self.shear.residual(stress) if self.shear
            else length_stress(s.lattice, stress, self.axes)
        )
        # A shear changes the Cartesian span of mobile fractional components.
        previous = self.opt.struct
        self.opt.struct = s
        try:
            return (
                self.opt._is_converged(forces, stress)
                and np.max(np.abs(residual)) * GPA < self.tol
            )
        finally:
            self.opt.struct = previous

    def _stationary_trial(self, x, energy_change, predicted_drop):
        """Allow sub-micro-eV noise only at a physically converged endpoint."""
        if energy_change > min(1e-6, predicted_drop):
            return False
        # The trial was already evaluated and is available in the cache.
        s = self.geometry(x)
        _, forces, stress = self.opt._evaluate_potential(s)
        return self._converged(s, forces, stress)

    def solve(self, max_iters):
        """Return the last accepted state and a fallback reason, if needed."""

        class Converged(Exception):
            pass

        def check(x):
            if self.accept(x):
                raise Converged

        self.objective(self.origin)
        if self.accept(self.origin):
            return self.accepted, None
        try:
            result = minimize(
                self.objective,
                self.origin,
                method=guarded_lbfgs,
                jac=True,
                callback=check,
                options=dict(
                    maxiter=max_iters,
                    gtol=0.0,
                    maxls=10,
                    step_limiter=self.limit_step,
                    stationary_trial=self._stationary_trial,
                ),
            )
        except Converged:
            return self.accepted, None
        return self.accepted, str(result.message)
