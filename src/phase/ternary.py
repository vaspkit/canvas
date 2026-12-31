"""Common tangent planes of one ternary regular solid solution."""

from itertools import combinations

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.special import log_softmax, xlogy

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from .solution import solution_diagram


def _support_bound(kt, matrix, mu):
    """Lower-bound G(x)-mu.x on the entire simplex in eV/atom.

    The ideal entropy term lies above its tangent at each triangle's
    centroid. Bound the excess quadratic remainder below by -L|dx|^2/2,
    where -L <= min eigenvalue of the interaction matrix. The resulting
    concave lower bound attains its minimum at a vertex. Refine only
    inconclusive triangles. Fail closed near unresolved critical points.
    """
    triangles = np.eye(3)[None, :, :]
    lower = np.inf
    curvature = max(0., -np.linalg.eigvalsh(matrix)[0])
    for _ in range(32):
        c = triangles.mean(axis=1)
        d = triangles - c[:, None, :]
        gradient = kt*np.log(c) + c @ matrix - mu
        gap = np.sum(c*(gradient - .5*(c @ matrix)), axis=1)
        if np.min(gap) < -1e-10:
            raise ValueError("A lower free energy lies below this tangent plane")
        bound = gap + np.min(np.sum(
            d*gradient[:, None, :] - .5*curvature*d*d, axis=2), axis=1)
        safe = bound >= -1e-10
        if safe.any():
            lower = min(lower, float(np.min(bound[safe])))
        if safe.all():
            return lower
        if np.count_nonzero(~safe) > 50000:
            break
        a, b, c = triangles[~safe].transpose(1, 0, 2)
        p, q, r = (a+b)/2, (b+c)/2, (c+a)/2
        triangles = np.concatenate([np.stack(v, axis=1) for v in
                                    ((a,p,r), (p,b,q), (r,q,c), (p,q,r))])
    raise RuntimeError("Could not certify global tangent support at 1e-10 eV/atom")


def ternary_solution(target, temperature_k, interaction_ev_atom):
    """Find one to three coexisting phases at fixed T and pressure.

    Use mole fractions (A,B,C), pair energies (AB,AC,BC) in eV/atom,
    G = kT sum(x log x) + x.W.x/2 relative to pure end members.
    A discrete LP initializes continuous contacts only. Their partial
    molar energies kT log x + W.x - x.W.x/2 must agree, their fractions
    must balance, and their common tangent must support the whole simplex.
    """
    x, w = np.asarray(target, float), np.asarray(interaction_ev_atom, float)
    if (x.shape != (3,) or w.shape != (3,) or not np.isfinite([x,w]).all()
            or min(x) < 0 or abs(sum(x)-1) > 1e-12 or not 0 < temperature_k < np.inf):
        raise ValueError("Use normalized ternary fractions, three pair energies and T > 0")
    ab, ac, bc = w
    W = np.array([[0.,ab,ac],[ab,0.,bc],[ac,bc,0.]])
    kt = BOLTZMANN_CONSTANT_EV_K*temperature_k
    if min(x) == 0:
        i = int(np.argmin(x))
        j, k = [a for a in range(3) if a != i]
        point = solution_diagram(dict(
            temperatures_k=[temperature_k], solute_fractions=[float(x[k])],
            solution_ev_atom=[float(W[j,k])]))["grid"][0]["points"][0]
        t = np.asarray(point["phase_compositions"])
        sites = np.zeros((len(t), 3))
        sites[:, j], sites[:, k] = 1-t, t
        return dict(phase_compositions=sites.tolist(),
                    phase_fractions=point["phase_fractions"],
                    equilibrium_ev_atom=point["equilibrium_ev_atom"],
                    mu_ev=None, support_lower_ev=None, branch="binary")

    def chemical(y, log_y):
        field = y @ W
        return kt*log_y + field - .5*np.sum(y*field, axis=-1, keepdims=True)

    grid = np.array([(i,j,24-i-j) for i in range(25) for j in range(25-i)])/24
    energy = np.sum(kt*xlogy(grid,grid) + .5*grid*(grid @ W), axis=1)
    fit = linprog(energy, A_eq=grid.T, b_eq=x, method="highs")
    if not fit.success:
        raise RuntimeError("No balanced initialization for ternary phase search")
    support = np.flatnonzero(fit.x > 1e-12)
    seeds = [x[None, :]]
    for n in (3, 2):
        seeds.extend(grid[list(idx)] for idx in combinations(support, n))

    for seed in seeds:
        n = len(seed)
        if n == 1:
            sites, weights = seed, np.ones(1)
            mus = chemical(sites, np.log(sites))
        else:
            # Only the initial guess is moved off edges for finite logits.
            initial = .999*seed + .001/3

            def unpack(u):
                logits = np.column_stack((u[:2*n].reshape(n,2), np.zeros(n)))
                logs = log_softmax(logits, axis=1)
                sites = np.exp(logs)
                return sites, u[2*n:], chemical(sites, logs)

            def residual(u):
                y, f, m = unpack(u)
                return np.r_[((m[1:]-m[0])/kt).ravel(), f@y-x]

            u = np.r_[np.log(initial[:,:2]/initial[:,2:]).ravel(), np.ones(n)/n]
            ans = least_squares(residual, u, gtol=1e-14, xtol=1e-14, ftol=1e-14,
                                max_nfev=250)
            if not ans.success:
                continue
            sites, weights, mus = unpack(ans.x)
        balance = float(np.max(abs(weights@sites-x)))
        mismatch = float(np.max(abs(mus-mus[0])))
        if (min(weights) <= 0 or balance > 1e-10 or mismatch > 1e-10
                or np.linalg.matrix_rank(sites, tol=1e-10) != n):
            continue
        try:
            lower = _support_bound(kt, W, mus[0])
        except ValueError:
            continue
        order = sorted(range(n), key=lambda i:tuple(-sites[i].round(12)))
        return dict(phase_compositions=sites[order].tolist(),
                    phase_fractions=weights[order].tolist(),
                    equilibrium_ev_atom=float(x@mus[0]), mu_ev=mus[0].tolist(),
                    support_lower_ev=lower, balance_error=balance,
                    tangent_error_ev=mismatch, branch="ternary")
    raise RuntimeError("No certified ternary equilibrium at the requested composition")
