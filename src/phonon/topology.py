"""Gauge-covariant links of an isolated mass-weighted phonon subspace."""

import numpy as np


def subspace_topology(frequency_thz, eigenvectors, bands, *, gap_tolerance_thz):
    """Wilson phases and oriented plaquette flux on a periodic two-dimensional mesh."""
    f, u, ids = np.asarray(frequency_thz,float), np.asarray(eigenvectors,complex), np.asarray(bands)
    if (f.ndim!=3 or min(f.shape[:2])<3 or u.shape!=(*f.shape,f.shape[-1])
            or not np.isfinite(f).all() or not np.isfinite(u).all()
            or ids.ndim!=1 or ids.dtype.kind not in "iu" or len(ids)==0
            or len(set(ids))!=len(ids) or ids.min()<0 or ids.max()>=f.shape[-1]
            or not np.isfinite(gap_tolerance_thz) or gap_tolerance_thz<=0):
        raise ValueError("Supply a periodic 2D eigensystem, zero-based bands and a gap tolerance.")
    other = np.setdiff1d(np.arange(f.shape[-1]),ids)
    if not len(other):
        raise ValueError("Specify a proper subspace.")
    gap = min(float(abs(f[...,i,None]-f[...,other]).min()) for i in ids)
    if gap<=gap_tolerance_thz:
        raise ValueError("The chosen phonon subspace is not isolated.")
    v = u[...,ids]
    adj = v.swapaxes(-1,-2).conj()
    if not np.allclose(adj @ v,np.eye(len(ids)),atol=1e-8,rtol=0):
        raise ValueError("Require mass-weighted orthonormal columns.")
    links = []
    minimum = 1.
    for axis in (0,1):
        left,s,right = np.linalg.svd(adj @ np.roll(v,-1,axis=axis))
        minimum = min(minimum,float(s.min()))
        if minimum<1e-8:
            raise ValueError("Singular neighboring overlap. Refine the mesh.")
        links.append(left @ right)
    x,y = links
    loop = np.linalg.det(x)*np.roll(np.linalg.det(y),-1,axis=0)
    loop *= (np.roll(np.linalg.det(x),-1,axis=1)*np.linalg.det(y)).conj()
    flux = np.angle(loop)
    wilson = np.broadcast_to(np.eye(len(ids)),x.shape[1:])
    for step in x:
        wilson = wilson @ step
    return dict(minimum_gap_thz=gap, minimum_link_singular_value=minimum,
                flux_rad=flux, flux_over_2pi=float(flux.sum()/(2*np.pi)),
                berry_phase_x_rad=np.angle(np.linalg.det(wilson)),
                wilson_phases_x_rad=np.sort(np.angle(np.linalg.eigvals(wilson)),axis=-1))


def boundary_projection(frequency_thz, eigenvectors, layers, *, edge_layers=1,
                        tolerance_thz=1e-5):
    """Layer-resolved mass-weighted spectral traces for a slab ribbon.

    Columns of U[k,3N,3N] are normalized phonons. Tr(P_group P_edge)
    is invariant to unitary rotations in a degenerate frequency group.
    A large boundary projection alone does not imply nontrivial topology.
    """
    from .mode_analysis import _groups, layer_indices

    f, u = np.asarray(frequency_thz, float), np.asarray(eigenvectors, complex)
    sites = layer_indices(layers)
    n = 3 * len(sites)
    if (f.ndim != 2 or not len(f) or f.shape[1] != n or u.shape != (len(f), n, n)
            or type(edge_layers) is not int or not 0 < 2*edge_layers < sites.max()
            or not np.isfinite(tolerance_thz) or tolerance_thz < 0
            or not np.isfinite(f).all() or not np.isfinite(u).all()):
        raise ValueError("Require [k,3N] frequencies, columns and distinct interior.")
    ids = np.repeat(sites, 3)
    groups = []
    for freq, basis in zip(f, u):
        if not np.allclose(basis.T.conj() @ basis, np.eye(n), rtol=0., atol=1e-8):
            raise ValueError("Supply orthonormal mass-weighted columns.")
        rows = []
        for group in _groups(freq, tolerance_thz):
            profile = np.bincount(ids, weights=(abs(basis[:, group])**2).sum(axis=1))
            rows.append(dict(bands=group, frequency_thz=freq[group],
                             trace=profile[1:], left=profile[1:edge_layers+1].sum(),
                             right=profile[-edge_layers:].sum()))
        groups.append(rows)
    return dict(groups=groups, edge_layers=edge_layers, tolerance_thz=tolerance_thz)


def gap_candidates(frequency_thz, *, lower_band, tolerance_thz):
    """Locate sampled closings of an ordered adjacent gap, without assigning charge."""
    f = np.asarray(frequency_thz, float)
    if (f.ndim < 2 or not f.size or type(lower_band) is not int
            or not 0 <= lower_band < f.shape[-1]-1 or np.any(np.diff(f,axis=-1)<0)
            or not np.isfinite(f).all() or tolerance_thz < 0
            or not np.isfinite(tolerance_thz)):
        raise ValueError("Supply sorted finite frequencies and an adjacent band pair.")
    gap = f[..., lower_band+1] - f[..., lower_band]
    return dict(indices=np.argwhere(gap <= tolerance_thz), minimum_thz=gap.min(),
                sampled_gap_thz=gap)
