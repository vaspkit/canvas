"""Antipodal pole figures and a normalized texture kernel on SO(3)."""

import numpy as np
from scipy.special import i0e, i1e
from scipy.spatial.transform import Rotation


def orientation_texture(rotations, weights, pole, specimen_axis, *, group="C1",
                        concentration=10., queries=None):
    """Evaluate pole positions and an orientation density in multiples of random.

    Matrices R map crystal Cartesian columns to specimen columns. For each
    proper crystal symmetry S, R S n is a specimen pole and Sᵀ Rᵀ a an
    inverse pole. Directions are Cartesian, not Miller indices. Directions
    ±n are identified for diffraction. The kernel exp[k(cos θ - 1)] has
    Haar mean i0e(k)-i1e(k) because the angle measure is (1-cos θ)/π.
    """
    def matrices(data):
        r = np.asarray(data, float)
        if (r.ndim != 3 or r.shape[1:] != (3, 3) or len(r) == 0
                or not np.isfinite(r).all()
                or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3),
                                   atol=1.e-8, rtol=0.)
                or not np.allclose(np.linalg.det(r), 1., atol=1.e-8, rtol=0.)):
            raise ValueError("Supply proper orthogonal rotations with shape (N,3,3)")
        return r

    def direction(x):
        v = np.asarray(x, float)
        if v.shape != (3,) or not np.isfinite(v).all() or not np.linalg.norm(v):
            raise ValueError("Use a finite nonzero Cartesian direction")
        return v/np.linalg.norm(v)

    def upper(v):
        # Pick the antipode using z, then y and x on the equator.
        for i in range(3):
            v = np.where((v[..., i] < -1.e-12)[..., None], -v, v)
        return v

    r = matrices(rotations)
    q = r if queries is None else matrices(queries)
    w = np.asarray(weights, float)
    if (w.shape != (len(r),) or np.any(w < 0.) or not 0 < w.sum() < np.inf
            or not 0. <= concentration <= 1.e5):
        raise ValueError("Require positive total grain weight and concentration in [0, 1e5]")
    w = w/w.sum()
    sym = Rotation.create_group(group).as_matrix()
    equivalent = r[:, None] @ sym
    poles = upper(equivalent @ direction(pole))
    inverse = upper(equivalent.transpose(0, 1, 3, 2) @ direction(specimen_axis))
    folded = []
    for orbit in inverse:
        folded.append(orbit[max(range(len(sym)),
                                key=lambda j: tuple(np.round(orbit[j, ::-1], 12)))])
    k = float(concentration)
    norm = i0e(k)-i1e(k)
    odf = []
    for query in q:
        # tr(Q^T R S) = 1 + 2 cos θ. Evaluate one query at a time.
        trace = np.einsum("ij,ngij->ng", query, equivalent)
        density = np.exp(.5*k*(trace-3.)).mean(axis=1)
        odf.append(float(w @ density / norm))
    return dict(group=group, multiplicity=len(sym), weights=w,
                pole_weights=np.repeat(w/len(sym), len(sym)),
                poles=poles.reshape((-1, 3)), inverse_poles=np.array(folded),
                pole_stereographic=(poles[..., :2]/(1+poles[..., 2:])).reshape(-1, 2),
                inverse_stereographic=[v[:2]/(1+v[2]) for v in folded], odf_mrd=odf)
