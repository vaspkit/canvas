"""Metric-consistent string paths on periodic or bounded GSFE surfaces.

Dijkstra paths initialize a string; they are not certified global saddle paths.
A returned relaxed string has fixed, exact endpoints and a checked perpendicular
force residual. Failed relaxation raises instead of exporting a nominal MEP.
"""

from __future__ import annotations

import heapq
from itertools import product
from typing import List, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_banded
from scipy.ndimage import minimum_filter
from scipy.optimize import least_squares, minimize
from scipy.sparse import lil_matrix
from scipy.signal import resample

from canvas.gsfe.stress import _validate_lattice


class GSFEMEPSolver:
    """Find locally relaxed paths while retaining legacy method signatures."""

    def __init__(
        self,
        gamma_grid: np.ndarray,
        lattice_2d: np.ndarray,
        is_periodic: bool = True,
    ) -> None:
        grid = np.asarray(gamma_grid, dtype=float)
        minimum_size = 3 if is_periodic else 4
        if (grid.ndim != 2 or min(grid.shape) < minimum_size
                or not np.isfinite(grid).all()):
            raise ValueError(f'gamma_grid must be finite, at least {minimum_size} x '
                             f'{minimum_size}')
        self.raw_gamma = grid.copy()
        self.n1, self.n2 = grid.shape
        self.lat = _validate_lattice(lattice_2d).copy()
        self.is_periodic = bool(is_periodic)
        self.converged = False
        self.residual = np.inf
        if self.is_periodic:
            # Split even-grid Nyquist modes symmetrically before differentiation.
            spectral_grid = grid
            for axis, size in enumerate(grid.shape):
                if size % 2 == 0:
                    spectral_grid = resample(spectral_grid, size + 1, axis=axis)
            self._coefficients = np.fft.fftn(spectral_grid) / spectral_grid.size
            self._wave1 = 2 * np.pi * np.fft.fftfreq(spectral_grid.shape[0])
            self._wave1 *= spectral_grid.shape[0]
            self._wave2 = 2 * np.pi * np.fft.fftfreq(spectral_grid.shape[1])
            self._wave2 *= spectral_grid.shape[1]
        else:
            axes = (np.linspace(0, 1, self.n1), np.linspace(0, 1, self.n2))
            self._bounded = RegularGridInterpolator(
                axes, grid, method='cubic', bounds_error=True,
            )
        self.interp = self._interpolate

    def _points(self, points):
        """Validate point coordinates and enforce the declared domain."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Coordinates must be a finite (N, 2) array')
        if self.is_periodic:
            return points % 1.0
        if np.any(points < -1e-12) or np.any(points > 1 + 1e-12):
            raise ValueError('Nonperiodic MEP coordinates must lie in [0, 1]^2')
        return np.clip(points, 0, 1)

    def _spectral_value(self, points, derivative=None):
        """Evaluate a real Fourier interpolant or its analytic derivative."""
        coefficients = self._coefficients
        if derivative == 0:
            coefficients = 1j * self._wave1[:, None] * coefficients
        elif derivative == 1:
            coefficients = 1j * self._wave2[None, :] * coefficients
        values = []
        for first in range(0, len(points), 1024):
            chunk = points[first:first + 1024]
            phase1 = np.exp(1j * chunk[:, :1] * self._wave1)
            phase2 = np.exp(1j * chunk[:, 1:] * self._wave2)
            values.append(np.einsum(
                'pi,ij,pj->p', phase1, coefficients, phase2, optimize=True,
            ).real)
        return np.concatenate(values) if values else np.empty(0)

    def _interpolate(self, u_pts):
        points = self._points(u_pts)
        if self.is_periodic:
            return self._spectral_value(points)
        return self._bounded(points)

    def energy_and_gradient(self, u_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return energies and analytic fractional-coordinate derivatives."""
        points = self._points(u_pts)
        if self.is_periodic:
            energy = self._spectral_value(points)
            gradient = np.column_stack([
                self._spectral_value(points, 0), self._spectral_value(points, 1),
            ])
        else:
            energy = self._bounded(points)
            gradient = np.column_stack([
                self._bounded(points, nu=(1, 0)),
                self._bounded(points, nu=(0, 1)),
            ])
        return energy, gradient

    def find_unitcell_minima(self) -> List[Tuple[float, float, float]]:
        """Refine distinct grid minima; periodic copies remain equivalent."""
        grid = self.raw_gamma
        if np.ptp(grid) <= 1e-12 * max(1., np.max(np.abs(grid))):
            return [(float(grid.min()), 0., 0.)]
        mode = 'wrap' if self.is_periodic else 'nearest'
        candidates = np.argwhere(minimum_filter(grid, size=3, mode=mode) == grid)
        denominator = np.array(grid.shape) - (0 if self.is_periodic else 1)
        minima = []
        for indices in candidates:
            seed = indices / denominator
            def objective(point):
                energy, gradient = self.energy_and_gradient(point[None, :])
                return float(energy[0]), gradient[0]
            fit = minimize(
                objective, seed, jac=True, method='L-BFGS-B',
                bounds=None if self.is_periodic else [(0., 1.), (0., 1.)],
                options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 200},
            )
            point = fit.x % 1 if self.is_periodic else fit.x
            if not np.isfinite(fit.fun):
                continue
            value, gradient = self.energy_and_gradient(point[None, :])
            projected = gradient[0].copy()
            if not self.is_periodic:
                projected[(point < 1e-8) & (projected > 0)] = 0.
                projected[(point > 1 - 1e-8) & (projected < 0)] = 0.
            scale = max(float(np.ptp(grid)), 1.)
            if np.linalg.norm(projected) > 1e-6 * scale:
                continue
            # A stationary point must also be locally minimal, not an
            # interpolation-induced saddle reached by an unsuccessful fit.
            offsets = np.array([
                [i, j] for i, j in product((-1, 0, 1), repeat=2) if i or j
            ]) * 1e-3
            neighbors = point + offsets
            if not self.is_periodic:
                neighbors = np.clip(neighbors, 0., 1.)
            if np.min(self.interp(neighbors)) < value[0] - 1e-9 * scale:
                continue
            duplicate = False
            for _, first, second in minima:
                delta = point - [first, second]
                if self.is_periodic:
                    delta -= np.round(delta)
                if np.linalg.norm(delta @ self.lat) < 1e-5:
                    duplicate = True
                    break
            if not duplicate:
                minima.append((float(fit.fun), float(point[0]), float(point[1])))
        if not minima:
            raise RuntimeError('No finite stacking minimum could be resolved')
        return sorted(minima)

    @staticmethod
    def _count(value, name, minimum=2):
        if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
        return int(value)

    def _reparameterize(self, fractional, count, endpoints):
        cartesian = fractional @ self.lat
        distances = np.r_[0., np.cumsum(np.linalg.norm(
            np.diff(cartesian, axis=0), axis=1,
        ))]
        keep = np.r_[True, np.diff(distances) > 1e-13]
        if keep.sum() < 2:
            raise RuntimeError('MEP collapsed to a zero-length string')
        target = np.linspace(0., distances[-1], count)
        path = np.column_stack([
            np.interp(target, distances[keep], fractional[keep, axis])
            for axis in range(2)
        ])
        path[0], path[-1] = endpoints
        return path

    def _graph_path(self, start, end, count, fine_factor, barrier_penalty):
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        self._points(np.array([start, end]))
        if np.linalg.norm((end - start) @ self.lat) < 1e-12:
            raise ValueError('MEP endpoints must be distinct in unwrapped space')
        factor = self._count(fine_factor, 'fine_factor', 1)
        if not np.isfinite(barrier_penalty) or barrier_penalty < 0:
            raise ValueError('barrier_penalty must be finite and nonnegative')
        if self.is_periodic:
            low, high = np.minimum(start, end) - .5, np.maximum(start, end) + .5
        else:
            low, high = np.zeros(2), np.ones(2)
        # A translated minimum can be one ulp beyond a cell subdivision.
        # Count intervals in fractional coordinates. Suppress only arithmetic
        # roundoff in ceil, never the requested refinement or force tolerance.
        intervals = (high - low) * [self.n1, self.n2] * factor
        eps = 32. * np.finfo(float).eps
        nearest = np.rint(intervals)
        intervals = np.where(abs(intervals - nearest) <= eps * intervals,
                             nearest, intervals)
        shape = np.maximum(3., np.ceil(intervals) + 1)
        if not np.isfinite(shape).all() or np.prod(shape) > 1_000_000:
            raise ValueError('MEP initialization exceeds one million nodes; '
                             'reduce fine_factor or endpoint separation')
        axes = []
        for i in range(2):
            grid = np.linspace(low[i], high[i], int(shape[i]))
            tol = eps * max(1., abs(low[i]), abs(high[i]))
            # Replace coincident grid nodes by exact endpoint coordinates.
            # Keeping both creates spurious zero-length graph edges.
            keep = (abs(grid - start[i]) > tol) & (abs(grid - end[i]) > tol)
            axes.append(np.unique(np.r_[grid[keep], start[i], end[i]]))
        if len(axes[0]) * len(axes[1]) > 1_000_000:
            raise ValueError('MEP initialization exceeds one million nodes; '
                             'reduce fine_factor or endpoint separation')
        self.search_grid_shape = tuple(map(len, axes))
        u, v = np.meshgrid(*axes, indexing='ij')
        energy = self.interp(np.column_stack([u.ravel(), v.ravel()])).reshape(u.shape)
        normalized = (energy - energy.min()) / max(float(np.ptp(energy)), 1e-12)
        weights = 1 + barrier_penalty * normalized ** 3
        origin = tuple(int(np.searchsorted(axes[i], start[i])) for i in range(2))
        goal = tuple(int(np.searchsorted(axes[i], end[i])) for i in range(2))
        distances = np.full(u.shape, np.inf)
        distances[origin] = 0.
        previous = {}
        queue = [(0., origin)]
        moves = [(i, j) for i, j in product((-1, 0, 1), repeat=2) if i or j]
        while queue:
            distance, current = heapq.heappop(queue)
            if distance > distances[current]:
                continue
            if current == goal:
                break
            for di, dj in moves:
                following = (current[0] + di, current[1] + dj)
                if not (0 <= following[0] < len(axes[0])
                        and 0 <= following[1] < len(axes[1])):
                    continue
                delta = np.array([
                    axes[0][following[0]] - axes[0][current[0]],
                    axes[1][following[1]] - axes[1][current[1]],
                ])
                length = np.linalg.norm(delta @ self.lat)
                cost = length * .5 * (weights[current] + weights[following])
                trial = distance + cost
                if trial < distances[following]:
                    distances[following] = trial
                    previous[following] = current
                    heapq.heappush(queue, (trial, following))
        if not np.isfinite(distances[goal]):
            raise RuntimeError('No connecting path exists in the MEP search domain')
        nodes = [goal]
        while nodes[-1] != origin:
            nodes.append(previous[nodes[-1]])
        path = np.array([[axes[0][i], axes[1][j]] for i, j in reversed(nodes)])
        return self._reparameterize(path, count, (start, end))

    def _dijkstra_init(self, start: Tuple[float, float], end: Tuple[float, float],
                       n_nodes: int = 50) -> np.ndarray:
        return self._graph_path(start, end, self._count(n_nodes, 'n_nodes'), 4, 6.)

    def _perpendicular_gradient(self, path):
        energy, gradient = self.energy_and_gradient(path)
        cartesian_gradient = gradient @ np.linalg.inv(self.lat).T
        cartesian = path @ self.lat
        tangents = np.empty_like(cartesian)
        tangents[1:-1] = cartesian[2:] - cartesian[:-2]
        tangents[0] = cartesian[1] - cartesian[0]
        tangents[-1] = cartesian[-1] - cartesian[-2]
        lengths = np.linalg.norm(tangents, axis=1)
        if np.any(lengths <= 1e-13):
            raise RuntimeError('Degenerate tangent in MEP string')
        tangents /= lengths[:, None]
        perpendicular = cartesian_gradient - np.sum(
            cartesian_gradient * tangents, axis=1, keepdims=True,
        ) * tangents
        perpendicular[[0, -1]] = 0.
        return energy, perpendicular

    @staticmethod
    def _check_order(cartesian):
        """A vanishing chord between two neighbors makes a folded tangent."""
        steps = np.diff(cartesian, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        chord = np.linalg.norm(steps[1:] + steps[:-1], axis=1)
        # Reject overlapping backtracks whose normalized tangent amplifies
        # coordinate noise by >100x. A resolved sharp valley is still allowed.
        if np.any(chord <= .01 * np.minimum(lengths[:-1], lengths[1:])):
            raise RuntimeError('Unresolved backtracking in MEP string')

    @staticmethod
    def _refine_periodic(equations, values, budget):
        """Polish an advected periodic string with the full local Jacobian.

        Each interior node has two fractional unknowns and two Cartesian
        residuals. Only three neighboring nodes enter a row. The Jacobian
        therefore has half-bandwidth three. Six non-overlapping coordinate
        sets suffice for central differences with O(N) work and memory.
        Keep only strict descent steps. Leave unused iterations to the
        bounded trust-region solver if local Newton refinement stalls.
        """
        x = values.copy()
        residual = equations(x)
        cols = np.repeat(np.arange(x.size), 6)
        rows = 2 * (cols // 2 - 1) + np.tile(np.arange(6), x.size)
        valid = (rows >= 0) & (rows < x.size)
        rows, cols = rows[valid], cols[valid]
        for iteration in range(budget):
            if np.max(abs(residual)) <= 1e-10:
                return x, iteration, True
            derivatives = []
            for offset in range(min(6, x.size)):
                delta = np.zeros_like(x)
                delta[offset::6] = 1e-6
                derivatives.append(equations(x + delta) - equations(x - delta))
            band = np.zeros((7, x.size))
            span = (x + 1e-6) - (x - 1e-6)
            band[3 + rows - cols, cols] = (
                np.asarray(derivatives)[cols % 6, rows] / span[cols]
            )
            try:
                trial = x + solve_banded((3, 3), band, -residual)
            except np.linalg.LinAlgError:
                return x, iteration + 1, False
            update = equations(trial)
            if not (update @ update < residual @ residual):
                return x, iteration + 1, False
            residual, x = update, trial
        return x, budget, np.max(abs(residual)) <= 1e-10

    def _relax(self, path, max_iters, step_size):
        self.converged = False
        iterations = self._count(max_iters, 'max_iters', 1)
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError('step_size must be finite and positive')
        endpoints = path[[0, -1]].copy()
        lattice_scale = float(np.min(np.linalg.norm(self.lat, axis=1)))
        energy_scale = max(float(np.ptp(self.raw_gamma)), 1e-12)
        tolerance = max(1e-9, 1e-4 * energy_scale / lattice_scale)
        inverse = np.linalg.inv(self.lat)
        time_step = step_size * lattice_scale ** 2 / max(energy_scale, 1.)
        previous_residual = np.inf
        relaxation_steps = min(iterations, 20)
        for iteration in range(relaxation_steps + 1):
            energy, force = self._perpendicular_gradient(path)
            self.residual = float(np.max(np.linalg.norm(force, axis=1)))
            self.iterations = iteration
            if self.residual <= tolerance:
                self._check_order(path @ self.lat)
                self.converged = True
                return path, path @ self.lat, energy
            if iteration == relaxation_steps:
                break
            if self.residual > previous_residual * 1.25:
                time_step *= .5
            previous_residual = self.residual
            effective_step = min(time_step, .02 * lattice_scale / self.residual)
            cartesian = path @ self.lat - effective_step * force
            trial = cartesian @ inverse
            if not self.is_periodic and (np.any(trial < 0) or np.any(trial > 1)):
                time_step *= .5
                continue
            path = self._reparameterize(trial, len(path), endpoints)
        # Solve the local, discretized string equations with a sparse trust
        # region method. Tangential springs distribute nodes; they do not alter
        # the perpendicular stationarity condition. This avoids accepting a
        # fixed iteration count as evidence of convergence.
        remaining = iterations - relaxation_steps
        if remaining > 0:
            spring = energy_scale / lattice_scale ** 2
            # If the normal residual exceeds the restoring force across one
            # segment, a Newton step can pass the next node and fold the
            # string. Full-gradient advection followed by equal-arc sampling
            # stabilizes its ordering. This is an initializer only, with time
            # in length²/energy. Both stages share the user's original budget.
            segments = np.diff(path @ self.lat, axis=0)
            spacing = np.linalg.norm(segments, axis=1).mean()
            advect = self.is_periodic and self.residual > spring * spacing
            warmup = min(len(path), remaining // 2) if advect else 0
            for _ in range(warmup):
                _, gradient = self.energy_and_gradient(path)
                gradient = gradient @ inverse.T
                gradient[[0, -1]] = 0.
                peak = np.linalg.norm(gradient, axis=1).max()
                dt = step_size * lattice_scale ** 2 / max(energy_scale, 1.)
                if peak > 0:
                    dt = min(dt, .02 * lattice_scale / peak)
                trial = path - dt * gradient @ inverse
                path = self._reparameterize(trial, len(path), endpoints)
            remaining -= warmup
            self.iterations += warmup
            count = len(path) - 2
            sparsity = lil_matrix((2 * count, 2 * count), dtype=int)
            for index in range(count):
                for neighbor in range(max(0, index - 1), min(count, index + 2)):
                    sparsity[2 * index:2 * index + 2,
                             2 * neighbor:2 * neighbor + 2] = 1
            def equations(flattened):
                candidate = np.vstack([
                    endpoints[0], flattened.reshape(-1, 2), endpoints[1],
                ])
                _, perpendicular = self._perpendicular_gradient(candidate)
                cartesian = candidate @ self.lat
                lengths = np.linalg.norm(np.diff(cartesian, axis=0), axis=1)
                tangent = cartesian[2:] - cartesian[:-2]
                tangent /= np.linalg.norm(tangent, axis=1)[:, None]
                imbalance = (lengths[1:] - lengths[:-1])[:, None]
                if warmup:
                    # In the local orthonormal frame the identical residual
                    # has components (grad(E).normal, k * length imbalance).
                    # Differentiating in that frame avoids coupling turns in
                    # the string to gradients of nearly satisfied constraints.
                    normal = tangent[:, ::-1] * [-1., 1.]
                    stationarity = np.sum(perpendicular[1:-1] * normal, axis=1)
                    return np.column_stack((stationarity, spring * imbalance)).ravel()
                return (perpendicular[1:-1] - spring * imbalance * tangent).ravel()
            bounds = (-np.inf, np.inf) if self.is_periodic else (0., 1.)
            values = path[1:-1].ravel()
            polished = False
            if warmup:
                values, spent, polished = self._refine_periodic(
                    equations, values, remaining,
                )
                self.iterations += spent
                remaining -= spent
            if remaining and not polished:
                fit = least_squares(
                    equations, values, bounds=bounds,
                    jac_sparsity=sparsity.tocsr(), x_scale='jac',
                    max_nfev=remaining, ftol=1e-12, xtol=1e-12, gtol=1e-12,
                )
                self.iterations += int(fit.nfev)
                values = fit.x
            candidate = np.vstack([
                endpoints[0], values.reshape(-1, 2), endpoints[1],
            ])
            energy, force = self._perpendicular_gradient(candidate)
            self.residual = float(np.max(np.linalg.norm(force, axis=1)))
            if self.residual <= tolerance:
                self._check_order(candidate @ self.lat)
                self.converged = True
                return candidate, candidate @ self.lat, energy
        raise RuntimeError(
            f'MEP string did not converge after {iterations} iterations; '
            f'perpendicular gradient={self.residual:.6g}, tolerance={tolerance:.6g}'
        )

    def find_mep_string(
        self, start_frac: Tuple[float, float], end_frac: Tuple[float, float],
        n_output_pts: int = 80, max_iters: int = 400, step_size: float = 0.005,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = self._count(n_output_pts, 'n_output_pts', 3)
        path = self._dijkstra_init(start_frac, end_frac, count)
        return self._relax(path, max_iters, step_size)

    def find_fundamental_mep(
        self, fine_factor: int = 8, barrier_penalty: float = 6.0, n_pts: int = 80,
        max_iters: int = 400, step_size: float = 0.005,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float],
               Tuple[float, float]]:
        minima = self.find_unitcell_minima()
        start = np.array(minima[0][1:])
        candidates = []
        radius = float(np.min(np.linalg.norm(self.lat, axis=1)))
        bounds = np.ceil(radius * np.linalg.norm(np.linalg.inv(self.lat), axis=0)
                         + 1).astype(int)
        if np.prod(2 * bounds + 1) * len(minima) > 1_000_000:
            raise ValueError('Periodic minimum-image search is too large')
        shifts = list(product(*(range(-b, b + 1) for b in bounds)))
        for _, first, second in minima:
            for shift in shifts if self.is_periodic else [(0, 0)]:
                end = np.array([first, second]) + shift
                distance = np.linalg.norm((end - start) @ self.lat)
                if distance > 1e-7:
                    candidates.append((distance, tuple(end)))
        if not candidates:
            raise RuntimeError('No distinct second minimum exists; provide endpoints')
        # Several translations can be equally near on a Wigner-Seitz face.
        # Compare distances in angstrom, then order unresolved ties by the
        # unwrapped fractional endpoint, independent of solver roundoff.
        shortest = min(distance for distance, _ in candidates)
        tol = 32. * np.finfo(float).eps * max(radius, shortest)
        end = min(point for distance, point in candidates
                  if distance <= shortest + tol)
        path = self._graph_path(start, end, self._count(n_pts, 'n_pts', 3),
                                fine_factor, barrier_penalty)
        fractional, cartesian, energy = self._relax(path, max_iters, step_size)
        return fractional, cartesian, energy, tuple(start), end

    def find_mep_dijkstra(
        self, start_frac: Tuple[float, float] = (0.0, 0.0),
        end_frac: Tuple[float, float] = (1.0, 0.0), fine_factor: int = 4,
        barrier_penalty: float = 3.0, n_output_pts: int = 80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = self._graph_path(
            start_frac, end_frac, self._count(n_output_pts, 'n_output_pts', 3),
            fine_factor, barrier_penalty,
        )
        return self._relax(path, 400, .005)


__all__ = ['GSFEMEPSolver']
