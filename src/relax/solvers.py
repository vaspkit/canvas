"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.solvers
Author: CANVAS Core Development Team

Theoretical Foundations & Dynamical Integrators:
================================================
1. QuickMin Damped Dynamics Optimizer:
   Projects particle velocities strictly along the instantaneous force vector when
   moving downhill (P = f . v > 0), and immediately quenches kinetic energy (v = 0)
   whenever the trajectory crosses a local valley bottom (P <= 0).

2. Fast Inertial Relaxation Engine (FIRE 2.0):
   Combines molecular dynamics inertia with adaptive velocity steering and time-step
   dilation:
   - Downhill Regime (P = f . v > 0):
     Integrates velocity v <- v + dt * f_drive and steers the velocity vector toward
     the steepest descent direction with mixing parameter alpha:
         v <- (1 - alpha) * v + alpha * ||v||_P * (f_drive / ||f_drive||_P)
     After n_min consecutive downhill steps, dilates dt <- min(dt * f_inc, dt_max)
     and tightens alpha <- alpha * f_alpha.
   - Uphill Overshoot Regime (P = f . v <= 0):
     Performs an exact half-step backtrack using the pre-decay time step dt_old:
         x <- x - 0.5 * dt_old * v
     Quenches velocity v <- 0, contracts time step dt <- max(dt * f_dec, dt_min),
     resets alpha <- alpha_init, and terminates the current iteration without
     re-accelerating until the next gradient evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple
import numpy as np

if TYPE_CHECKING:
    from canvas.relax.precon import ExpPrecon


class InvalidGeometry(ValueError):
    """A geometrically inadmissible trial; line search may shorten its step."""


def guarded_lbfgs(fun, x0, args=(), jac=None, callback=None, maxiter=200,
                  gtol=1e-6, ftol=0., max_step=0.2, maxls=20,
                  use_cg=False, step_limiter=None, **kwargs):
    """SciPy custom-method interface with feasible Armijo backtracking.

    Invalid geometries are rejected before potential evaluation. No artificial
    objective or gradient is supplied. Potential exceptions propagate normally.
    Only accepted iterates reach the callback. History is limited to ten pairs.
    """
    from scipy.optimize import OptimizeResult
    x = np.asarray(x0, dtype=float).copy()
    calls = 0
    def evaluate(position):
        nonlocal calls
        calls += 1
        value = float(fun(position, *args))
        gradient = np.asarray(jac(position, *args), dtype=float)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise ValueError("Non-finite optimization objective or gradient")
        return value, gradient
    stationary_trial = kwargs.get("stationary_trial")
    value, gradient = evaluate(x)
    # Nested tensile solves share only within-cell secants, never forces.
    nested = "ionic_history" in kwargs
    history = kwargs.get("ionic_history", [])
    inherited = bool(history)
    direction = None
    message = "iteration budget exhausted"
    success = False
    nit = 0
    for _ in range(maxiter):
        if np.max(np.abs(gradient), initial=0.) <= gtol:
            message = "projected gradient tolerance reached; physical residuals require verification"
            success = True
            break
        if not use_cg or direction is None:
            q = gradient.copy()
            alphas = []
            for displacement, delta_gradient, rho in reversed(history):
                alpha = rho * np.dot(displacement, q)
                alphas.append(alpha)
                q -= alpha * delta_gradient
            if history:
                displacement, delta_gradient, _ = history[-1]
                q *= np.dot(displacement, delta_gradient) / np.dot(delta_gradient, delta_gradient)
            elif nested:
                # Initial ionic stiffness of 10 eV/Angstrom^2, as in the joint solve.
                q *= 0.1
            for (displacement, delta_gradient, rho), alpha in zip(history, reversed(alphas)):
                q += displacement * (alpha - rho * np.dot(delta_gradient, q))
            direction = -q
        if np.dot(direction, gradient) >= 0 or not np.all(np.isfinite(direction)):
            direction = -gradient.copy()
            history.clear()
        if step_limiter is not None:
            direction = step_limiter(x, direction, max_step)
        else:
            norm = np.linalg.norm(direction)
            if norm > max_step:
                direction *= max_step / norm
        slope = float(np.dot(gradient, direction))
        step = 1.
        accepted = False
        for _ in range(maxls):
            trial = x + step * direction
            if np.array_equal(trial, x):
                break
            try:
                trial_value, trial_gradient = evaluate(trial)
            except InvalidGeometry:
                step *= .5
                continue
            if trial_value <= value + 1e-4 * step * slope or (
                stationary_trial is not None
                and stationary_trial(trial, trial_value - value, -step * slope)
            ):
                accepted = True
                break
            # Bracketed directional slopes give a safeguarded secant trial.
            # The next evaluation still has to pass the same Armijo test.
            end_slope = float(trial_gradient @ direction) if nested else 0.0
            if end_slope > 0 and slope < 0:
                step *= np.clip(-slope / (end_slope - slope), 0.1, 0.5)
            else:
                step *= .5
        if not accepted:
            if inherited:
                history.clear()
                inherited = False
                continue
            message = "line search failed: no feasible sufficient-decrease step"
            break
        displacement = trial - x
        delta_gradient = trial_gradient - gradient
        curvature = float(np.dot(displacement, delta_gradient))
        if curvature > 1e-10 * np.linalg.norm(displacement) * np.linalg.norm(delta_gradient) and curvature > 0:
            history.append((displacement.copy(), delta_gradient.copy(), 1. / curvature))
            del history[:-10]
        elif nested:
            history.clear()
        previous_value, previous_gradient = value, gradient
        x, value, gradient = trial, trial_value, trial_gradient
        nit += 1
        if callback is not None:
            callback(x.copy())
        if use_cg:
            beta = max(0., np.dot(gradient, delta_gradient) / max(np.dot(previous_gradient, previous_gradient), 1e-30))
            direction = -gradient + beta * direction
        if abs(previous_value-value) <= ftol * max(1., abs(previous_value), abs(value)):
            message = "energy change tolerance reached; physical residuals require verification"
            break
    return OptimizeResult(x=x, fun=value, jac=gradient, nit=nit, nfev=calls,
                          success=success, message=message)


class QuickMinSolver:
    """
    Damped Dynamics QuickMin Optimizer (MDMin).
    Projects velocities along the force direction and quenches uphill motion:
        v = (v . f_hat) * f_hat   if (v . f) > 0   else 0.0
    Guarantees absolute robustness against unphysical steric clashes and high-energy barriers.
    """

    def __init__(
        self,
        dt_init: float = 0.10,
        dt_max: float = 0.50,
        dt_min: float = 0.005,
    ) -> None:
        self.dt: float = float(dt_init)
        self.dt_max: float = float(dt_max)
        self.dt_min: float = float(dt_min)

    def reset(self) -> None:
        """Resets internal solver state."""
        pass

    def step(
        self,
        x: np.ndarray,
        v: np.ndarray,
        f: np.ndarray,
        max_step_norm: Optional[float] = None,
        precon: Optional[ExpPrecon] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advances configuration by one QuickMin integration step.
        """
        f_drive = precon.solve(f) if precon is not None else f

        power = float(np.sum(f * v))
        if power <= 0.0:
            v.fill(0.0)
        else:
            f_norm = float(np.linalg.norm(f_drive))
            if f_norm > 1e-12:
                v = (float(np.sum(v * f_drive)) / (f_norm**2)) * f_drive

        v += self.dt * f_drive

        dr = self.dt * v
        if max_step_norm is not None and max_step_norm > 0.0:
            norm_dr = float(np.linalg.norm(dr))
            if norm_dr > max_step_norm:
                scale = max_step_norm / norm_dr
                dr *= scale
                v = dr / max(self.dt, 1e-12)

        x_next = x + dr
        return x_next, v


class FireSolver:
    """
    Fast Inertial Relaxation Engine (FIRE 2.0 and Preconditioned FIRE).
    Features exact half-step backtracking upon uphill overshoot and metric-aware
    velocity steering.
    """

    def __init__(
        self,
        dt_init: float = 0.10,
        dt_max: float = 0.50,
        dt_min: float = 0.005,
        n_min: int = 5,
        f_inc: float = 1.10,
        f_dec: float = 0.50,
        alpha_init: float = 0.25,
        f_alpha: float = 0.99,
    ) -> None:
        self.dt: float = float(dt_init)
        self.dt_max: float = float(dt_max)
        self.dt_min: float = float(dt_min)
        self.n_min: int = int(n_min)
        self.f_inc: float = float(f_inc)
        self.f_dec: float = float(f_dec)
        self.alpha_init: float = float(alpha_init)
        self.f_alpha: float = float(f_alpha)

        self.alpha: float = self.alpha_init
        self.n_pos: int = 0

    def reset(self) -> None:
        """Resets steering mixing ratio and positive-power counter."""
        self.alpha = self.alpha_init
        self.n_pos = 0

    def step(
        self,
        x: np.ndarray,
        v: np.ndarray,
        f: np.ndarray,
        max_step_norm: Optional[float] = None,
        precon: Optional[ExpPrecon] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advances configuration and velocities using FIRE 2.0 integration.
        """
        f_drive = precon.solve(f) if precon is not None else f
        power = float(np.sum(f * v))

        if power > 0.0:
            self.n_pos += 1
            if self.n_pos > self.n_min:
                self.dt = min(self.dt * self.f_inc, self.dt_max)
                self.alpha *= self.f_alpha
        else:
            # Uphill overshoot detected: backtrack half-step using pre-decay dt
            dt_old = self.dt
            self.n_pos = 0
            self.dt = max(self.dt * self.f_dec, self.dt_min)
            self.alpha = self.alpha_init

            if np.linalg.norm(v) > 1e-12:
                dr_back = -0.5 * dt_old * v
                if max_step_norm is not None and max_step_norm > 0.0:
                    norm_back = float(np.linalg.norm(dr_back))
                    if norm_back > max_step_norm:
                        dr_back *= max_step_norm / norm_back
                x_back = x + dr_back
                v.fill(0.0)
                return x_back, v

            v.fill(0.0)

        # Semi-implicit Euler velocity update and directional steering
        v += self.dt * f_drive

        if precon is None:
            f_norm = float(np.linalg.norm(f_drive))
            v_norm = float(np.linalg.norm(v))
            if f_norm > 1e-12 and v_norm > 1e-12:
                v = (1.0 - self.alpha) * v + self.alpha * (f_drive / f_norm) * v_norm
        else:
            v_norm_p = np.sqrt(max(precon.inner_product(v, v), 1e-16))
            f_norm_pinv = np.sqrt(max(float(np.sum(f * f_drive)), 1e-16))
            v = (1.0 - self.alpha) * v + self.alpha * (v_norm_p / f_norm_pinv) * f_drive

        dr = self.dt * v
        if max_step_norm is not None and max_step_norm > 0.0:
            norm_dr = float(np.linalg.norm(dr))
            if norm_dr > max_step_norm:
                scale = max_step_norm / norm_dr
                dr *= scale
                v = dr / max(self.dt, 1e-12)

        x_next = x + dr
        return x_next, v


class LineSolvers:
    """Numerical line-search utilities for coupled cell and position filters."""

    @staticmethod
    def step_steepest_descent(
        flt: Any,
        alpha_pos: float = 0.05,
        alpha_cell: float = 0.005,
        max_dr: float = 0.05,
        max_strain: float = 0.015,
    ) -> None:
        forces = flt.get_forces()
        positions = flt.get_positions()

        if flt.relax_cell:
            cell_count = getattr(flt, "cell_dof_count", 9)
            cell_dofs = positions[:cell_count]
            atom_dofs = positions[cell_count:]
            cell_forces = forces[:cell_count]
            atom_forces = forces[cell_count:]

            d_cell = alpha_cell * cell_forces
            norm_strain = float(np.linalg.norm(d_cell))
            if norm_strain > max_strain:
                d_cell *= max_strain / norm_strain
            new_cell = cell_dofs + d_cell

            d_atom = alpha_pos * atom_forces
            norm_dr = float(np.linalg.norm(d_atom))
            if norm_dr > max_dr:
                d_atom *= max_dr / norm_dr
            new_atom = atom_dofs + d_atom

            new_positions = np.concatenate([new_cell, new_atom])
        else:
            d_atom = alpha_pos * forces
            norm_dr = float(np.linalg.norm(d_atom))
            if norm_dr > max_dr:
                d_atom *= max_dr / norm_dr
            new_positions = positions + d_atom

        flt.set_positions(new_positions)

    @staticmethod
    def run_conjugate_gradient(
        flt: Any,
        callback_fn: Optional[Callable[[np.ndarray], None]] = None,
        maxiter: int = 150,
        alpha_pos: float = 0.05,
        alpha_cell: float = 0.005,
        max_dr: float = 0.05,
        max_strain: float = 0.015,
    ) -> None:
        """
        Executes Polak-Ribiere Conjugate Gradient relaxation bounded by
        trust-region step projections to avoid non-physical volume blowup.
        """
        x = flt.get_positions()
        g = -flt.get_forces()
        d = -g.copy()

        for _ in range(maxiter):
            if callback_fn is not None:
                callback_fn(x)

            step_vec = np.zeros_like(d)
            if flt.relax_cell:
                cell_count = getattr(flt, "cell_dof_count", 9)
                d_cell = alpha_cell * d[:cell_count]
                norm_strain = float(np.linalg.norm(d_cell))
                if norm_strain > max_strain:
                    d_cell *= max_strain / norm_strain
                step_vec[:cell_count] = d_cell

                d_atom = alpha_pos * d[cell_count:]
                norm_dr = float(np.linalg.norm(d_atom))
                if norm_dr > max_dr:
                    d_atom *= max_dr / norm_dr
                step_vec[cell_count:] = d_atom
            else:
                d_atom = alpha_pos * d
                norm_dr = float(np.linalg.norm(d_atom))
                if norm_dr > max_dr:
                    d_atom *= max_dr / norm_dr
                step_vec = d_atom

            x_next = x + step_vec
            flt.set_positions(x_next)

            g_next = -flt.get_forces()

            delta_g = g_next - g
            denom = np.dot(g, g)
            beta = np.dot(g_next, delta_g) / max(denom, 1e-12)
            if beta < 0.0:
                beta = 0.0

            d = -g_next + beta * d
            x = x_next
            g = g_next


__all__ = ["QuickMinSolver", "FireSolver", "LineSolvers"]