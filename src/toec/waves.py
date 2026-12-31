"""Small waves superposed on a homogeneous finite Green strain."""
import numpy as np

from canvas.soec.deformations import voigt_to_elastic_tensor
from .deformations import voigt_to_strain_tensor, strain_tensor_to_deformation_gradient


def acoustoelastic(c2_gpa, c3_gpa, eta, direction, density_kg_m3):
    """Push forward the tangent of a third-order expansion with zero initial stress."""
    c2 = np.asarray(c2_gpa, float)
    c3 = np.asarray(c3_gpa, float)
    x, n = np.asarray(eta, float), np.asarray(direction, float)
    if (c2.shape != (6, 6) or c3.shape != (6,)*3 or x.shape != (6,) or n.shape != (3,)
            or not 0 < density_kg_m3 < np.inf or np.linalg.norm(n) == 0
            or not all(np.isfinite(a).all() for a in (c2, c3, x, n))
            or not np.allclose(c3, c3.transpose(1, 2, 0))
            or not np.allclose(c3, c3.transpose(1, 0, 2))):
        raise ValueError("Use symmetric 3D tensors, six engineering strains and finite direction")
    voigt_to_elastic_tensor(c2)
    n = n/np.linalg.norm(n)
    f = strain_tensor_to_deformation_gradient(voigt_to_strain_tensor(x))
    j = np.linalg.det(f)
    dc = c3 @ x
    tangent = voigt_to_elastic_tensor(c2+dc)
    second = (c2+.5*dc) @ x
    second = voigt_to_strain_tensor(second*np.array([1., 1., 1., 2., 2., 2.]))
    sigma = f @ second @ f.T / j
    m = f.T @ n
    q = f @ np.einsum("ijkl,j,l->ik", tangent, m, m) @ f.T / j
    values, vectors = np.linalg.eigh(q + np.eye(3)*(n @ sigma @ n))
    if np.min(values) <= 0.:
        raise ValueError("Non-positive acoustic stiffness")
    return dict(speeds_m_s=np.sqrt(values * 1.e9*j/density_kg_m3), polarizations=vectors.T,
                density_kg_m3=float(density_kg_m3/j), stress_gpa=sigma)


def wave_slopes(strains, speeds_m_s, *, windows):
    """Fit centered strain windows on one pre-tracked acoustic branch.

    Return m/s per unit strain. Two points determine a slope but provide
    no residual degrees of freedom for a standard error.
    """
    from scipy.stats import linregress

    x, y = np.asarray(strains, float), np.asarray(speeds_m_s, float)
    if (x.ndim != 1 or y.shape != x.shape or not np.isfinite([x, y]).all()
            or np.any(y < 0.) or not len(windows)):
        raise ValueError("Supply finite strains, speeds and fit windows")
    rows = []
    for size in windows:
        keep = abs(x) <= size
        u = x[keep]
        if not 0. < size < np.inf or len(u) < 2 or not u.min() < 0 < u.max():
            raise ValueError("Each finite fit window must bracket zero strain")
        fit = linregress(u, y[keep])
        rows.append(dict(window=size, count=len(u), slope_m_s=fit.slope,
                         stderr_m_s=fit.stderr if len(u) > 2 else None))
    return rows
