"""Bounded residual-based NEB steps for non-conservative projected forces."""

import numpy as np

from .optimizer import NEBFIREOptimizer


class ProjectedOptimizer(NEBFIREOptimizer):
    """Use the NEB residual directly, without an energy line search."""

    def reset(self):
        super().reset()
        self.memory = []
        self.previous = None

    def __init__(self, **settings):
        super().__init__(**settings)
        self.reset()

    def _lbfgs(self, x, f):
        # Secant pairs s = delta x (Å), y = -delta F (eV/Å). Projected
        # forces need not have a symmetric Jacobian. Reject bad curvature.
        q = f.ravel().copy()
        if self.previous is not None:
            last, residual = self.previous
            s, y = x.ravel()-last, residual-q
            if s@y > 1e-10*np.linalg.norm(s)*np.linalg.norm(y):
                self.memory = (self.memory+[(s, y)])[-8:]
            else:
                self.memory.clear()
        self.previous = (x.ravel().copy(), q.copy())
        coeffs = []
        for s, y in reversed(self.memory):
            a = (s@q)/(s@y)
            q -= a*y
            coeffs.append(a)
        scale = .02
        if self.memory:
            s, y = self.memory[-1]
            scale = (s@y)/(y@y)
        q *= scale
        for (s, y), a in zip(self.memory, reversed(coeffs)):
            q += s*(a-(y@q)/(s@y))
        return q.reshape(x.shape)

    def _fire2(self, f):
        # FIRE 2.0 with semi-implicit Euler. Retreat by half a step on
        # negative power before resetting momentum and reducing dt.
        v, solver = self.velocities, self.solver
        dx = np.zeros_like(f)
        if np.vdot(v, f) > 0:
            solver.n_pos += 1
            if solver.n_pos > self.n_min:
                solver.dt = min(solver.dt*self.f_inc, self.dt_max)
                solver.alpha *= self.f_alpha
        elif np.any(v):
            dx -= .5*solver.dt*v
            solver.dt = max(solver.dt*self.f_dec, self.dt_min)
            solver.alpha, solver.n_pos = self.alpha_start, 0
            v.fill(0.)
        v += solver.dt*f
        norm = np.linalg.norm(f)
        if norm:
            v[:] = (1-solver.alpha)*v + solver.alpha*np.linalg.norm(v)*f/norm
        return dx + solver.dt*v

    def step(self, coords, projected_forces, selective_mask=None):
        x = np.asarray(coords[1:-1], float)
        f = np.asarray(projected_forces, float)
        if selective_mask is not None:
            f = np.where(selective_mask, f, 0.)
        dx = self._lbfgs(x, f) if self.optimizer_type == "lbfgs" else self._fire2(f)
        scale = max(1., np.linalg.norm(dx, axis=-1).max()/self.max_step)
        self.velocities /= scale
        new = x+dx/scale
        if selective_mask is not None:
            new = np.where(selective_mask, new, coords[0])
        return [coords[0].copy(), *new, coords[-1].copy()]

    def state_dict(self):
        return dict(super().state_dict(),
                    previous=None if self.previous is None else
                    [x.tolist() for x in self.previous],
                    pairs=[[s.tolist(), y.tolist()] for s, y in self.memory])

    def load_state_dict(self, state):
        super().load_state_dict(state)
        prev = state["previous"]
        self.previous = None if prev is None else tuple(map(np.asarray, prev))
        self.memory = [tuple(map(np.asarray, row)) for row in state["pairs"]]
