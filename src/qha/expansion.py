"""Thermal expansion from modal pressure derivatives or a biaxial surface."""

import numpy as np

from canvas.constants import (
    BOLTZMANN_CONSTANT_EV_K as KB,
    EV_PER_ANGSTROM_CUBED_TO_GPA as GPA,
    HBAR_PLANCK_EV_PER_THZ as H,
)


def modal_expansion(result, frequencies_thz, gruneisen, q_weights, bin_edges_thz,
                    *, translation_mask=None):
    """Partition volumetric expansion of a stable 3D cell on its QHA grid.

    Supply matched [T,q,branch] or fixed [q,branch] cyclic frequencies
    and logarithmic volume derivatives -d ln(f)/d ln(V). The optional
    boolean [q,branch] mask identifies zero-frequency translations only.
    """
    t, v, b, ref, w, edges = map(lambda a: np.asarray(a, float), (
        result.temperatures, result.v0_t, result.b_t, result.alpha_v, q_weights,
        bin_edges_thz))
    if (t.ndim != 1 or not t.size or any(x.shape != t.shape for x in (v, b, ref))
            or np.any(t < 0) or np.any(b <= 0) or np.any(v <= 0)
            or not np.isfinite([t, v, b, ref]).all()):
        raise ValueError("Use finite QHA arrays with T >= 0, V and B_T > 0.")
    if w.ndim != 1 or np.any(w < 0) or not np.isclose(w.sum(), 1., rtol=1e-9):
        raise ValueError("Supply nonnegative normalized q weights.")
    f, g = (np.asarray(a, float) for a in (frequencies_thz, gruneisen))
    if (f.ndim not in (2, 3) or not f.shape[-1] or f.shape[-2] != len(w)
            or g.shape not in (f.shape[-2:], (len(t), *f.shape[-2:]))
            or f.ndim == 3 and len(f) != len(t)):
        raise ValueError("Provide frequencies and Gruneisen data on [T,q,branch].")
    f, g = [np.broadcast_to(a, (len(t), *f.shape[-2:])) for a in (f, g)]
    mask = (np.zeros(f.shape[1:], bool) if translation_mask is None
            else np.asarray(translation_mask))
    if (mask.shape != f.shape[1:] or mask.dtype != bool or np.any(mask.all())
            or np.any(abs(f[:, mask]) > 1e-7) or np.any(f[:, ~mask] <= 0)
            or not np.isfinite(f).all() or not np.isfinite(g[:, ~mask]).all()):
        raise ValueError("Require stable finite modes and explicit zero translations.")
    if (edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0)
            or not np.isfinite(edges).all()
            or edges[0] > f[:, ~mask].min() or edges[-1] < f[:, ~mask].max()):
        raise ValueError("Supply increasing bin edges covering all active modes.")
    x = np.divide(H * f, KB * t[:, None, None], out=np.zeros_like(f),
                  where=(t[:, None, None] > 0) & ~mask)
    # exp(-x/2) avoids overflow in the low temperature limit.
    y = np.divide(x * np.exp(-x / 2), -np.expm1(-x),
                  out=np.zeros_like(f), where=x > 0)
    modes = KB * GPA * w[None, :, None] * y**2 * np.where(mask, 0., g)
    modes /= (b * v)[:, None, None]
    total = modes.sum(axis=(1, 2))
    bins = np.array([np.histogram(freq, edges, weights=a)[0] for freq, a in zip(f, modes)])
    return dict(temperature_k=t, mode_per_k=modes, branch_per_k=modes.sum(axis=1),
                q_per_k=modes.sum(axis=2), bin_per_k=bins, bin_edges_thz=edges,
                negative_per_k=np.minimum(0., modes).sum(axis=(1, 2)),
                alpha_v_per_k=total, qha_per_k=ref, residual_per_k=total - ref)


def biaxial_expansion(symmetry, temperature_k, a0_a, c0_a, strain_a, strain_c, free_energy_ev):
    """Minimize F(T, ea, ec) locally for a tetragonal or hexagonal cell."""
    if symmetry not in ("tetragonal", "hexagonal"):
        raise ValueError("Use volume QHA for cubic symmetry and separate 2D conventions.")
    t, a, c, f = [np.asarray(x, float) for x in (
        temperature_k, strain_a, strain_c, free_energy_ev)]
    if (any(x.ndim != 1 or x.size < 3 or not np.isfinite(x).all()
            or (np.diff(x) <= 0).any() for x in (t, a, c))
            or not np.isfinite([a0_a, c0_a]).all() or min(a0_a, c0_a) <= 0
            or min(a[0], c[0]) <= -1 or t[0] < 0 or not np.isfinite(f).all()
            or f.shape != (len(t), len(a), len(c))):
        raise ValueError("Use increasing T and strain axes and a complete [T,a,c] grid.")
    x, z = np.meshgrid(a, c, indexing="ij")
    design = np.stack([np.ones_like(x), x, z, .5*x*x, x*z, .5*z*z], -1).reshape(-1, 6)
    data = f.reshape(len(t), -1).T
    coef, _, rank, _ = np.linalg.lstsq(design, data, rcond=None)
    if rank < 6:
        raise ValueError("Insufficient independent strain data.")
    hess = coef[[3, 4, 4, 5]].T.reshape(-1, 2, 2)
    if np.any(np.linalg.eigvalsh(hess) <= 0):
        raise ValueError("No locally stable minimum.")
    eps = np.linalg.solve(hess, -coef[1:3].T[..., None])[..., 0]
    if np.any(eps <= [a[0], c[0]]) or np.any(eps >= [a[-1], c[-1]]):
        raise ValueError("Extend strain sampling around the boundary minimum.")
    lengths = np.array([a0_a, c0_a]) * (1 + eps)
    volume = lengths[:, 0]**2 * lengths[:, 1]
    if symmetry == "hexagonal":
        volume *= np.sqrt(3.) / 2.
    aa, ac = np.gradient(lengths, t, axis=0, edge_order=2).T / lengths.T
    av = np.gradient(volume, t, edge_order=2) / volume
    return dict(temperature_k=t, a_a=lengths[:, 0], c_a=lengths[:, 1], volume_a3=volume,
                hessian_ev=hess, fit_rms_ev=np.sqrt(np.mean((design @ coef - data)**2, axis=0)),
                alpha_a_per_k=aa, alpha_c_per_k=ac, alpha_v_per_k=av,
                closure_per_k=av - (2 * aa + ac))


def sheet_expansion(temperature_k, areas_a2, free_energy_ev):
    """Minimize fixed-shape 2D free energies without a vacuum length.

    For A in Å², F in eV per reference sheet cell, B_A = A d²F/dA²
    in eV/Å² is converted to N/m. No bulk modulus is implied.
    """
    t, area, f = [np.asarray(x, float) for x in (
        temperature_k, areas_a2, free_energy_ev)]
    if (any(x.ndim != 1 or len(x) < 3 or np.any(np.diff(x) <= 0)
            or not np.isfinite(x).all() for x in (area, t))
            or t[0] < 0 or area[0] <= 0 or f.shape != (len(t), len(area))
            or not np.isfinite(f).all()):
        raise ValueError("Supply positive sampled areas and F[T,A] at increasing T.")
    a0 = area.mean()
    x = area / a0 - 1
    design = np.column_stack((np.ones_like(x), x, .5 * x*x))
    coeff, _, rank, _ = np.linalg.lstsq(design, f.T, rcond=None)
    if rank < 3 or np.any(coeff[2] <= 0):
        raise ValueError("No resolved stable areal minimum.")
    optimum = a0 * (1 - coeff[1] / coeff[2])
    if np.any(optimum <= area[0]) or np.any(optimum >= area[-1]):
        raise ValueError("Extend area sampling around the boundary minimum.")
    from scipy.constants import elementary_charge

    return dict(temperature_k=t, area_a2=optimum,
                alpha_area_per_k=np.gradient(optimum, t, edge_order=2) / optimum,
                modulus_n_m=optimum * coeff[2] / a0**2 * elementary_charge * 1e20,
                fit_rms_ev=np.sqrt(np.mean((design @ coeff - f.T)**2, axis=0)))
