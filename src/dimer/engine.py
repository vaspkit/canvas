"""Fixed-cell dimer dynamics in the mobile Cartesian subspace."""

import numpy as np

from canvas.crystor.fingerprint import same_structure
from canvas.io.checkpoint import (
    atomic_dump_json, calculation_identity, load_checkpoint,
)
from canvas.neb.kinetics import vibration_mask
from canvas.neb.optimizer import NEBFIREOptimizer
from canvas.neb.rigid import stationary_basis
from canvas.neb.validation import _active_basis, projected_hessian, relax_endpoint

from .checkpoint import dimer_contract, pack_dimer, restore_dimer
from .result import DimerResult
from .rotation import rotate
from .schema import resolve_dimer_params


class DimerEngine:
    """Search from a single input geometry with a force-capable potential."""

    cell = None

    def __init__(self, struct, potential, params=None):
        self.params = p = resolve_dimer_params(params)
        from canvas.potentials.derivatives import select_method

        self.actual_method = select_method(potential, p)
        self.potential = potential
        self.initial_structure = s = struct.copy()
        if s.selective_mask is None:
            s.selective_mask = np.ones((len(s), 3), bool)
        if p["select_atoms"] != "all":
            s.selective_mask = vibration_mask([s], p["select_atoms"], p["radius"])
        self.basis = _active_basis(self)
        if not self.basis.shape[1]:
            raise ValueError("No mobile internal coordinates")

    def _evaluate_structure(self, state):
        value = self.potential.compute(state)
        if hasattr(value, "forces"):
            value = value.energy, value.forces
        e, f = float(value[0]), np.asarray(value[1])
        if not np.isfinite(e) or f.shape != (len(state), 3) or not np.isfinite(f).all():
            raise ValueError("Invalid dimer energy or forces")
        return e, f

    def run(self):
        p = self.params
        s = self.initial_structure
        ident = calculation_identity([s], self.potential, p, "DimerEngine")
        contract = dimer_contract(self)
        state = None
        if p["resume_calc"]:
            state = load_checkpoint(p["checkpoint_file"])
            if not state:
                raise ValueError("No valid dimer checkpoint")
            state = restore_dimer(self, state, ident, contract)
        rows = state["rows"] if state else []
        for i in range(len(rows), p["starts"]):
            rows.append(self._search(i, rows, ident, state, contract))
            state = None
        unique = []
        for row in rows:
            if row["status"] != "first_order":
                continue
            image = s.copy()
            image.cartesian_coords = np.array(row["xyz"])
            if not any(same_structure(image, other) for other in unique):
                unique.append(image)
        result = DimerResult(unique, rows)
        result.save(p["output_prefix"])
        atomic_dump_json(pack_dimer(contract, self.basis, ident, rows),
                         p["checkpoint_file"])
        if p["auto_plot"]:
            from .plotter import plot_searches

            plot_searches(rows, p["output_prefix"])
        return result

    def _search(self, i, rows, ident, state, contract=None):
        p, b = self.params, self.basis
        image = self.initial_structure.copy()
        opt = NEBFIREOptimizer(1, len(image), max_step=p["max_step"])
        step = 0
        x = image.cartesian_coords.ravel().copy()
        if state and "step" in state:
            step = state["step"]
            x, n = np.array(state["x"]), np.array(state["n"])
            opt.load_state_dict(state["optimizer"])
        elif i == 0 and p["direction"]:
            n = b.T @ np.asarray(p["direction"], float).ravel()
        else:
            n = np.random.default_rng(p["random_seed"]+i).normal(size=b.shape[1])
        if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-12:
            raise ValueError("No finite initial direction in mobile subspace")
        n /= np.linalg.norm(n)

        def force(y):
            probe = image.copy()
            probe.cartesian_coords = (x + b @ y).reshape(-1, 3)
            return b.T @ self._evaluate_structure(probe)[1].ravel()

        for step in range(step, p["max_iters"]+1):
            if self.actual_method == "autodiff":
                from canvas.potentials.derivatives import compute_hvp

                from .rotation import rotate_product

                image.cartesian_coords = x.reshape(-1, 3)

                def product(v):
                    return b.T @ compute_hvp(self.potential, image, b @ v)

                n, c = rotate_product(product, n, p["rotation_tol"])
            else:
                n, c = rotate(force, np.zeros_like(n), n, p["dimer_separation"],
                              p["rotation_tol"])
            image.cartesian_coords = x.reshape(-1, 3)
            energy, f = self._evaluate_structure(image)
            f = b.T @ f.ravel()
            maximum = np.linalg.norm((b @ f).reshape(-1, 3), axis=1).max()
            row = dict(energy_eV=energy, force_eV_A=float(maximum), step=step,
                       curvature_eV_A2=float(c), xyz=x.reshape(-1, 3).tolist(),
                       derivative_method=self.actual_method,
                       status="unconverged")
            if c < 0 and maximum <= p["force_tol"]:
                internal = stationary_basis(image, image.selective_mask, b)
                h, asym = projected_hessian(self, image.cartesian_coords, internal,
                                             p["dimer_separation"])
                vals, vec = np.linalg.eigh(h)
                row["spectrum"] = vals.tolist()
                if (vals < 0).sum() != 1 or min(abs(vals)) <= max(asym, 1e-5):
                    row["status"] = "unverified"
                    return row
                row["status"] = "first_order"
                if p["downhill_check"]:
                    row["branches"] = []
                    # Orient the Cartesian unstable mode independently of LAPACK.
                    mode = internal @ vec[:, 0]
                    if mode[np.argmax(np.abs(mode))] < 0:
                        mode = -mode
                    for sign in (-1, 1):
                        side = image.copy()
                        shift = sign*p["downhill_step"]*mode
                        side.cartesian_coords = (x+shift).reshape(-1, 3)
                        minimum = relax_endpoint(side, self.potential, p)
                        row["branches"].append(minimum.cartesian_coords.tolist())
                return row
            if step == p["max_iters"]:
                return row
            # Climb only the axial component in a convex basin. At negative
            # curvature reflect F across the plane normal to n.
            axial = (f @ n)*n
            drive = f-2*axial if c < 0 else -axial
            if c >= 0 and np.linalg.norm(axial) < 1e-12:
                drive = n*p["force_tol"]
            q = x.reshape(-1, 3)
            x = opt.step([q]*3, [(b @ drive).reshape(-1, 3)])[1].ravel()
            record = pack_dimer(contract, b, ident, rows, x=x.tolist(), n=n.tolist(),
                                step=step+1, optimizer=opt.state_dict())
            atomic_dump_json(record, p["checkpoint_file"])


def seed_direction(engine, *, vacancy_a=None, radius_a=None):
    """Produce a flattened Cartesian seed for the existing direction option.

    Without a vacancy, choose the lowest curvature in the selected space.
    Otherwise move the nearest active atom in the supplied shell towards
    the vacancy. Equivalent distances are ordered by the input atom index.
    """
    from canvas.core.geometry import minimum_image

    s, b = engine.initial_structure, engine.basis
    if vacancy_a is None:
        h, _ = projected_hessian(engine, s.cartesian_coords, b, engine.params["dimer_separation"])
        d = b @ np.linalg.eigh(h)[1][:,0]
        if d[abs(d).argmax()] < 0:
            d = -d
    else:
        if radius_a is None or not 0 < radius_a < np.inf or np.shape(vacancy_a) != (3,):
            raise ValueError("Supply a vacancy position and a positive radius in angstrom.")
        dx = minimum_image(vacancy_a-s.cartesian_coords, s.lattice, s.pbc)
        distances = np.linalg.norm(dx, axis=1)
        candidates = np.flatnonzero((distances <= radius_a) & (distances > 1e-12)
                                    & np.any(dx*s.selective_mask, axis=1))
        if not len(candidates):
            raise ValueError("No active atoms within the vacancy shell.")
        i = candidates[np.argmin(distances[candidates])]
        direction = np.zeros_like(dx)
        direction[i] = dx[i]
        d = b @ (b.T @ direction.ravel())
    if np.linalg.norm(d) <= 1e-12:
        raise ValueError("Direction has no projection onto the mobile subspace.")
    return (d/np.linalg.norm(d)).tolist()


def search_catalogue(result, direction_type, force_calls):
    """Summarize one search budget and preserve both signed relaxed endpoints."""
    if type(force_calls) is not int or force_calls <= 0 or not direction_type:
        raise ValueError("Supply a measured force count and initial direction type.")
    events = [r for r in result.searches if r["status"] == "first_order"
              and len(r.get("branches", [])) == 2]
    return dict(direction_type=direction_type, force_calls=force_calls, events=events,
                failures=sum(r["status"] != "first_order" for r in result.searches),
                unique_saddles=len(result.transition_states), attempts=len(result.searches))


def compare_searches(runs, cell_a, pbc, position_tol_a):
    """Count labelled, connected index-one channels at equal force budgets.

    Input rows are Dimer search reports with measured force calls. Require a
    common cell, atom order, movable subspace and initial state. Two hits
    must agree at the saddle and both endpoints up to path reversal and an
    overall lattice translation per labelled atom. Preserve branch winding.
    """
    from canvas.core.geometry import minimum_image

    if (len(runs) < 2 or not 0 < position_tol_a < np.inf
            or len({r["direction_type"] for r in runs}) != len(runs)
            or len({r["force_calls"] for r in runs}) != 1):
        raise ValueError("Compare distinct direction types under a common force budget.")
    budget = runs[0]["force_calls"]
    if type(budget) is not int or budget <= 0:
        raise ValueError("Supply a positive measured force count.")
    results = []
    shape = None
    for run in runs:
        accepted, hits = [], []
        for row in run["searches"]:
            if row["status"] != "first_order" or len(row.get("branches", [])) != 2:
                continue
            spectrum = np.asarray(row["spectrum"], float)
            if (spectrum.ndim != 1 or not np.isfinite(spectrum).all()
                    or (spectrum < 0).sum() != 1 or min(abs(spectrum)) <= 1e-5):
                continue
            x = np.array([row["xyz"], *row["branches"]], float)
            if (x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(x).all()
                    or not x.shape[1] or shape is not None and x.shape != shape):
                raise ValueError("Require matched Cartesian (atoms, 3) search coordinates.")
            shape = x.shape
            if np.max(np.linalg.norm(x[1]-x[2], axis=1)) <= position_tol_a:
                continue
            for i, reference in enumerate(accepted):
                delta = x[0] - reference[0]
                image = delta - minimum_image(delta, cell_a, pbc)
                if any(np.linalg.norm(x-image-y, axis=2).max() <= position_tol_a
                       for y in (reference, reference[[0, 2, 1]])):
                    hits[i] += 1
                    break
            else:
                accepted.append(x)
                hits.append(1)
        results.append(dict(direction_type=run["direction_type"], hits=hits,
                            unique_channels=len(accepted), force_calls=budget,
                            excluded=len(run["searches"])-sum(hits)))
    return results
