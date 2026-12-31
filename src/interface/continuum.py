"""Discrete elastic reconstruction driven by a periodic adhesion surface."""

import numpy as np
from scipy.optimize import minimize

from canvas.core.response_fit import finite_array


def relax_registry(registry_a, links, stiffness_ev_a2, wavevectors_inv_a,
                   cosine_ev, sine_ev, *, atomistic_displacement_a=None,
                   atomistic_delta_ev=None, force_tol=1e-7, max_iters=500):
    """Relax relative layer shifts at N equally weighted quadrature nodes.

    registry_a[N,2] contains the unrelaxed local disregistry. Links index
    unordered in-plane neighbours, including periodic seam links once.
    Each link carries a symmetric positive definite 2x2 elastic block.
    Fourier energies are per node. Reciprocal wavevectors include 2 pi.
    Optional atomistic data must be unwrapped relative shifts in the same
    frame/order and a relaxed minus initial energy for the same patch.
    """
    r = finite_array(registry_a, 2)
    g = finite_array(wavevectors_inv_a, 2)
    cos, sin = finite_array(cosine_ev, 1), finite_array(sine_ev, 1)
    edges = np.asarray(links)
    k = finite_array(stiffness_ev_a2, 3)
    if (r.shape[1] != 2 or g.shape[1] != 2 or len(g) != len(sin)
            or cos.shape != sin.shape or k.shape[1:] != (2, 2)
            or edges.shape != (len(k), 2) or edges.dtype.kind not in "iu"
            or edges.min() < 0 or edges.max() >= len(r)
            or np.any(edges[:, 0] == edges[:, 1])
            or len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges)
            or not np.allclose(k, k.transpose(0, 2, 1), atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(k).min() <= 0 or not 0 < force_tol < np.inf
            or type(max_iters) is not int or max_iters < 1):
        raise ValueError("Check grid, undirected elastic links and Fourier modes")
    i, j = edges.T

    def objective(flat):
        u = flat.reshape(r.shape)
        # E = sum_ij du.K.du/2 + sum_i V(r_i + u_i).
        du = u[i]-u[j]
        traction = np.einsum("nij,nj->ni", k, du)
        phase = (r+u) @ g.T
        a, b = np.cos(phase), np.sin(phase)
        energy = .5*np.sum(du*traction) + (a @ cos + b @ sin).sum()
        grad = (a*sin-b*cos) @ g
        np.add.at(grad, i, traction)
        np.add.at(grad, j, -traction)
        return energy, grad.ravel()

    initial = np.zeros(r.size)
    e0 = objective(initial)[0]
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   options=dict(gtol=force_tol/np.sqrt(2.), ftol=0., maxiter=max_iters))
    residual = np.linalg.norm(fit.jac.reshape(r.shape), axis=1).max()
    if not fit.success or residual > force_tol:
        raise RuntimeError(f"Registry force residual {residual} eV/A, {fit.message}")
    u = fit.x.reshape(r.shape)
    result = dict(displacement_a=u, delta_ev=fit.fun-e0, residual_ev_a=residual)
    if atomistic_displacement_a is not None:
        direct = finite_array(atomistic_displacement_a, 2)
        if direct.shape != r.shape:
            raise ValueError("Atomistic and continuum node order must agree")
        diff = np.linalg.norm(u-direct, axis=1)
        result.update(rms_error_a=np.sqrt(np.mean(diff**2)), max_error_a=diff.max(),
                      direct_force_ev_a=-objective(direct.ravel())[1].reshape(r.shape))
    if atomistic_delta_ev is not None:
        if not np.isfinite(atomistic_delta_ev):
            raise ValueError("Require finite direct energy change")
        result["error_ev_node"] = (fit.fun-e0-atomistic_delta_ev)/len(r)
    return result
