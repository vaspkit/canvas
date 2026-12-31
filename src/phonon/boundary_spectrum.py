"""Signed projected spectra and candidate degeneracies of harmonic blocks."""

import numpy as np
from scipy.optimize import minimize

from canvas.core.response_fit import finite_array


def _block(matrix):
    if isinstance(matrix, dict):
        real = finite_array(matrix["real"], 2)
        imag = finite_array(matrix["imag"], 2)
        if real.shape != imag.shape:
            raise ValueError("Real and imaginary layer shapes differ")
        matrix = real + 1j*imag
    values = np.asarray(matrix, complex)
    if (values.ndim != 2 or not len(values) or values.shape[0] != values.shape[1]
            or not np.isfinite(values).all()):
        raise ValueError("Expected a finite square principal-layer matrix")
    return values


def _hermitian(matrix):
    if not np.allclose(matrix, matrix.conj().T, rtol=0, atol=1e-11):
        raise ValueError("Expected Hermitian on-site block")


def surface_spectrum(layer_thz2, coupling_thz2, frequencies_thz, eta_thz2,
                     termination_thz2=None, *, bulk_samples=128):
    """Retarded half-chain Green functions at fixed in-plane wavevector.

    D[n,n+1] = coupling, with onsite and hopping blocks mass scaled in
    THz^2 (cyclic frequencies). Group longer-range IFC into thicker layers.
    Spectra are -Im Tr G/pi per THz^2, *not* normalized or broadened per
    THz. Negative f samples the unstable branch at -f^2. Broadening leaks
    bulk weight into gaps, so contrast alone cannot certify topology.
    """
    d, a = map(_block, (layer_thz2, coupling_thz2))
    edge = d if termination_thz2 is None else _block(termination_thz2)
    _hermitian(d)
    _hermitian(edge)
    if d.shape != a.shape or edge.shape != d.shape or not 0 < eta_thz2 < np.inf:
        raise ValueError("Use matching layer blocks and positive broadening")
    f = finite_array(frequencies_thz, 1)
    if type(bulk_samples) is not int or bulk_samples < 2:
        raise ValueError("Use at least two normal wavevectors")
    # Weyl bound: every eigenvalue between sampled k is within
    # 4 ||a||_2 sin(pi/(2N)) of the same ordered band at a nearest sample.
    # A gap outside these enclosures is certified. Overlap is inconclusive.
    lower = np.full(len(d), np.inf)
    upper = -lower
    for phase in np.exp(2j*np.pi*np.arange(bulk_samples)/bulk_samples):
        levels = np.linalg.eigvalsh(d+phase*a+phase.conjugate()*a.conj().T)
        lower = np.minimum(lower, levels)
        upper = np.maximum(upper, levels)
    margin = 4*np.linalg.norm(a, 2)*np.sin(np.pi/(2*bulk_samples))
    z2 = (f*abs(f))[:, None]
    outside = np.all((z2 < lower-margin) | (z2 > upper+margin), axis=1)
    eye = np.eye(len(d))
    result = []
    for value in f:
        z = (value*abs(value) + 1j*eta_thz2) * eye
        bulk, surface, left, right = d, edge, a, a.conj().T
        # Eliminate alternate layers. Only the bulk site has two neighbours.
        for step in range(64):
            green = np.linalg.solve(z-bulk, eye)
            lg, rg = left @ green, right @ green
            surface = surface + lg @ right
            bulk = bulk + lg @ right + rg @ left
            left, right = lg @ left, rg @ right
            if max(np.linalg.norm(left), np.linalg.norm(right)) < 1e-12*eta_thz2:
                break
        else:
            raise RuntimeError("Layer decimation failed to converge")
        result.append([-np.trace(np.linalg.solve(z-block, eye)).imag/np.pi
                       for block in (surface, bulk)])
    surface, bulk = np.asarray(result).T
    return dict(frequencies_thz=f, surface_per_thz2=surface,
                certified_bulk_gap=outside, enclosure_margin_thz2=margin,
                bulk_per_thz2=bulk, excess_per_thz2=surface-bulk)


def locate_nodes(translations, blocks_thz2, band, mesh, gap_tol_thz):
    """Refine sampled minima of one adjacent gap on a periodic torus.

    Include both signs of integer translations R. Use D(q)=sum_R
    D_R exp(2 pi i q.R) in the cell gauge. A mesh entry of one fixes
    that reduced component to zero. band is zero based. These minima
    are candidates only, with no inferred charge or completeness.
    """
    r = finite_array(translations, 2)
    b = np.asarray(blocks_thz2, complex)
    m = np.asarray(mesh)
    if (r.shape[1] != 3 or np.any(r != np.rint(r)) or b.ndim != 3
            or b.shape[0] != len(r) or b.shape[1] != b.shape[2]
            or not np.isfinite(b).all() or type(band) is not int
            or not 0 <= band < b.shape[1]-1 or m.shape != (3,)
            or m.dtype.kind not in "iu" or np.any(m < 1) or m.max() < 2
            or not 0 < gap_tol_thz < np.inf):
        raise ValueError("Check integer images, blocks, adjacent bands and mesh")
    blocks = {tuple(key): value for key, value in zip(r, b)}
    if len(blocks) != len(r) or any(
        tuple(-key) not in blocks or not np.allclose(
            value, blocks[tuple(-key)].conj().T, atol=1e-11, rtol=0)
        for key, value in zip(r, b)
    ):
        raise ValueError("Supply unique, adjoint-paired image blocks")

    def gap(q):
        matrix = np.einsum("i,ijk->jk", np.exp(2j*np.pi*(r @ q)), b)
        eig = np.linalg.eigvalsh(matrix)[band:band+2]
        f = np.sign(eig)*np.sqrt(np.abs(eig))
        return f[1]-f[0]

    values = np.empty(m)
    for index in np.ndindex(*m):
        values[index] = gap(index/m)
    mask = np.ones(m, bool)
    for axis in range(3):
        for offset in (-1, 1):
            mask &= values <= np.roll(values, offset, axis)
    nodes = []
    active = m > 1
    for q in np.argwhere(mask)/m:
        def objective(delta):
            probe = q.copy()
            probe[active] += delta
            return gap(probe)**2

        opt = minimize(objective, np.zeros(active.sum()), method="Powell",
                       bounds=[(-1/n, 1/n) for n in m[active]],
                       options={"xtol": 1e-12, "ftol": 1e-14})
        if not opt.success:
            raise RuntimeError("Gap minimization failed")
        if opt.fun < gap(q)**2:
            q[active] += opt.x
        q %= 1
        if gap(q) <= gap_tol_thz and not any(
                np.linalg.norm((q-item["q_frac"]+.5) % 1-.5) < 1e-7
                for item in nodes):
            nodes.append(dict(q_frac=q, gap_thz=gap(q)))
    return dict(band=band, candidates=nodes, sampled_gap_thz=values.min())
