"""Resolve internal relaxation and load corrections in engineering Voigt form."""

import numpy as np

from .deformations import voigt_to_elastic_tensor


def internal_relaxation(clamped, relaxed, *, clamped_path, relaxed_path,
                        force_constants=None, coupling=None):
    """Separate frozen and relaxed stiffness measured on identical paths.

    Supply energy-density Hessian and mixed derivatives in a common internal
    coordinate basis, excluding constrained and translational modes.
    """
    for key in ("reference", "strain_measure", "strains", "residual_stress",
                "constraints", "unit"):
        if (clamped_path.get(key) is None or relaxed_path.get(key) is None
                or not np.array_equal(clamped_path[key], relaxed_path[key])):
            raise ValueError(f"Missing or mismatched path field {key}")
    fixed, free = np.asarray(clamped, float), np.asarray(relaxed, float)
    for matrix in (fixed, free):
        voigt_to_elastic_tensor(matrix)
    if (fixed.shape != free.shape or clamped_path["unit"] !=
            ("GPa" if len(fixed) == 6 else "N/m")):
        raise ValueError("Use common stiffness dimensions and matching units")
    change = free - fixed
    report = dict(clamped=fixed.tolist(), relaxed=free.tolist(),
                  internal=change.tolist(), unit=clamped_path["unit"])
    if force_constants is None and coupling is None:
        return report
    k, g = np.asarray(force_constants, float), np.asarray(coupling, float)
    if (k.ndim != 2 or not len(k) or k.shape != (len(k), len(k))
            or g.shape != (len(k), len(fixed)) or not np.isfinite(k).all()
            or not np.isfinite(g).all() or not np.allclose(k, k.T, rtol=1e-10, atol=1e-12)):
        raise ValueError("Require a symmetric internal Hessian and mixed derivatives")
    values, vectors = np.linalg.eigh(k)
    if values[0] <= 1e-12 * values[-1]:
        raise ValueError("Remove translations and unstable or singular modes first")
    projected = vectors.T @ g
    terms = -np.einsum("mi,mj->mij", projected, projected) / values[:, None, None]
    groups = np.split(np.arange(len(k)), np.where(np.diff(values) > 1e-9 * values[-1])[0]+1)
    modes = []
    for group in groups:
        contribution = terms[group].sum(axis=0)
        modes.append(dict(indices=group.tolist(), eigenvalues=values[group].tolist(),
                          norm=float(np.linalg.norm(contribution)),
                          contribution=contribution.tolist()))
    total = fixed + terms.sum(axis=0)
    report.update(modes=sorted(modes, key=lambda row: -row["norm"]),
                  reconstructed=total.tolist(), residual=(free-total).tolist())
    return report


def pressure_stability(stiffness_gpa, pressure_gpa):
    """Hydrostatic pressure correction at the loaded reference, positive compression.

    Input is the material Green-strain energy Hessian per current volume.
    The returned stiffness is the Hessian of E + P V at fixed pressure.
    """
    c = np.asarray(stiffness_gpa, float)
    if c.shape != (6, 6) or not np.isfinite(pressure_gpa):
        raise ValueError("Use finite pressure and 3D stiffness")
    voigt_to_elastic_tensor(c)
    correction = -np.eye(6)
    correction[:3, :3] = 1. - 2*np.eye(3)
    b = c + pressure_gpa * correction
    factors = np.sqrt([1., 1., 1., 2., 2., 2.])
    values, vectors = np.linalg.eigh(b * np.outer(factors, factors))
    return dict(incremental_gpa=b, eigenvalues_gpa=values,
                soft_engineering_strain=factors*vectors[:, 0],
                stable=bool(values[0] > 0.))


def stress_tangent(stiffness_gpa, stress_gpa):
    """Cauchy stress derivative under symmetric deformation of a loaded state.

    For F = I + e and Lagrangian stiffness C at the current configuration,
    dσ = C:e + eσ + σe - tr(e)σ. Tensile stresses are positive. Columns
    use engineering strains xx, yy, zz, yz, xz, xy. The tangent need not
    be symmetric for deviatoric loads. It is not a stability Hessian.
    """
    from canvas.toec.deformations import voigt_to_strain_tensor

    c, sigma = np.asarray(stiffness_gpa, float), np.asarray(stress_gpa, float)
    if (c.shape != (6, 6) or sigma.shape != (3, 3)
            or not np.isfinite(sigma).all()
            or not np.allclose(sigma.T, sigma, rtol=1.e-10, atol=1.e-12)):
        raise ValueError("Provide 3D stiffness and symmetric Cauchy stress")
    voigt_to_elastic_tensor(c)
    tangent = c.copy()
    for col, vec in enumerate(np.eye(6)):
        e = voigt_to_strain_tensor(vec)
        d = e @ sigma + sigma @ e - np.trace(e)*sigma
        tangent[:, col] += d[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    return tangent


def texture_average(stiffness_gpa, rotations, weights):
    """Rotate each single crystal into the specimen frame and homogenize."""
    from scipy.spatial.transform import Rotation
    from .deformations import elastic_tensor_to_voigt

    r = np.asarray(rotations, float)
    w = np.asarray(weights, float)
    c = voigt_to_elastic_tensor(stiffness_gpa)
    if (c.shape != (3,)*4 or np.linalg.eigvalsh(stiffness_gpa)[0] <= 0.
            or w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w < 0.)
            or w.sum() <= 0. or r.shape != (len(w), 3, 3)
            or not np.allclose(r.swapaxes(-1,-2) @ r, np.eye(3), atol=1e-8, rtol=0.)
            or not np.allclose(np.linalg.det(r), 1.)):
        raise ValueError("Require proper rotations, stable 3D stiffness and normalized positive mass")
    w = w/w.sum()
    tensors = np.einsum("nia,njb,nkc,nld,abcd->nijkl", r, r, r, r, c, optimize=True)
    single = np.array([elastic_tensor_to_voigt(x) for x in tensors])
    upper = np.einsum("n,nij->ij", w, single)
    lower = np.linalg.inv(np.einsum("n,nij->ij", w, np.linalg.inv(single)))
    return dict(voigt_gpa=upper, reuss_gpa=lower, hill_gpa=(upper+lower)/2,
                weights=w, crystal_001_poles=r[:, :, 2], sample_z_in_crystal=r[:, 2, :],
                quaternions_xyzw=Rotation.from_matrix(r).as_quat())
