"""Engineering strain, point-group reconstruction and SI constitutive laws."""

import numpy as np

from canvas.soec.deformations import voigt_to_strain_tensor

PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
LABELS = ("xx", "yy", "zz", "yz", "xz", "xy")
EPSILON_0 = 8.8541878128e-12  # F/m


def engineering(tensor):
    """Convert symmetric strain, doubling off-diagonal elements only."""
    return np.array([tensor[i, j] * (1 if i == j else 2) for i, j in PAIRS])


def components(struct):
    """Use only physical stress directions of Cartesian-aligned sheets."""
    periodic = np.flatnonzero(struct.pbc)
    if len(periodic) not in (2, 3):
        raise ValueError("Piezoelectricity requires bulk or a periodic sheet")
    if len(periodic) == 2:
        normal = np.flatnonzero(np.logical_not(struct.pbc))[0]
        if np.max(abs(struct.lattice[periodic, normal])) > 1e-9:
            raise ValueError("Align the sheet normal with its nonperiodic axis")
    return [k for k, (i, j) in enumerate(PAIRS) if i in periodic and j in periodic]


def operations(struct, ids, tol):
    """Build Cartesian vector and engineering-strain representations."""
    import spglib

    cell = struct.get_spglib_cell()
    if len(ids) == 6:
        data = spglib.get_symmetry_dataset(cell, symprec=tol)
    else:
        normal = int(np.flatnonzero(np.logical_not(struct.pbc))[0])
        data = spglib.get_symmetry_layerdataset(cell, normal, symprec=tol)
    if data is None:
        raise ValueError("No symmetry data for the reference cell")
    lattice = struct.lattice.T
    result = []
    for op in np.unique(data.rotations, axis=0):
        rotation = lattice @ op @ np.linalg.inv(lattice)
        u, singular, vt = np.linalg.svd(rotation)
        if max(abs(singular - 1)) > 1e-5:
            raise ValueError("Inconsistent symmetry tolerance and cell metric")
        rotation = u @ vt
        columns = []
        for j in ids:
            strain = voigt_to_strain_tensor(np.eye(6)[j])
            columns.append(engineering(rotation @ strain @ rotation.T)[ids])
        result.append((rotation, np.array(columns).T))
    return result


def independent(ops):
    """Select a minimal spanning subset of Cartesian engineering strains."""
    from itertools import combinations

    size = len(ops[0][1])
    for count in range(1, size + 1):
        for subset in combinations(range(size), count):
            x = np.hstack([t[:, subset] for _, t in ops])
            if np.linalg.matrix_rank(x, tol=1e-8) == size:
                return list(subset)
    raise ValueError("Incomplete symmetry strain space")


def reconstruct(raw, selected, ops, *, stress=False):
    """Fit orbits. Stress transforms contragrediently to engineering strain."""
    x = np.hstack([t[:, selected] for _, t in ops])
    y = np.hstack([np.linalg.solve(t.T, raw) if stress else r @ raw for r, t in ops])
    solution, _, rank, _ = np.linalg.lstsq(x.T, y.T, rcond=1e-9)
    if rank != x.shape[0]:
        raise ValueError("Missing independent strain columns")
    return solution.T


def elastic(stiffness, e, dimension):
    """Symmetrize C, verify stability, then solve for S and d."""
    c = (stiffness + stiffness.T) / 2
    eig = np.linalg.eigvalsh(c)
    condition = float(np.linalg.cond(c))
    info = dict(
        stiffness=c.tolist(),
        compliance=None,
        d_pc_n=None,
        c_eigenvalues=eig.tolist(),
        c_condition=condition if np.isfinite(condition) else None,
        c_asymmetry=float(np.linalg.norm(stiffness - stiffness.T)),
        elastic_status="stable",
    )
    if eig[0] <= 0 or condition > 1e10:
        info["elastic_status"] = "unstable" if eig[0] <= 0 else "ill_conditioned"
        return info
    s = np.linalg.solve(c, np.eye(len(c)))
    factor = 1e3 if dimension == 3 else 1e12
    d = factor * np.linalg.solve(c, e.T).T
    info.update(
        compliance=s.tolist(),
        d_pc_n=d.tolist(),
        d_c_error=float(np.max(abs(d @ c / factor - e))),
    )
    return info


def inverse_root(tensor):
    """Return the symmetric inverse square root of a positive tensor."""
    values, vectors = np.linalg.eigh(tensor)
    if values.min() <= 0:
        raise ValueError("Nonpositive dielectric or compliance tensor")
    return (vectors / np.sqrt(values)) @ vectors.T


def electromechanical(e, s, relative):
    """Use SI compliance and absolute, static permittivities at two boundaries."""
    if not np.allclose(relative, relative.T, atol=1e-8, rtol=1e-8):
        raise ValueError("Asymmetric static dielectric tensor")
    fixed = EPSILON_0 * (relative + relative.T) / 2
    inverse_root(fixed)
    d = e @ s
    free = fixed + d @ e.T
    k = np.abs(d) / np.sqrt(np.outer(np.diag(free), np.diag(s)))
    principal = np.linalg.svd(
        inverse_root(free) @ d @ inverse_root(s), compute_uv=False
    )
    if np.max(k) >= 1 or principal[0] >= 1:
        raise ValueError("Coupling outside the stable range [0, 1)")
    return dict(
        epsilon_eta_f_m=fixed.tolist(),
        epsilon_sigma_f_m=free.tolist(),
        g_v_m_n=np.linalg.solve(free, d).tolist(),
        h_v_m=np.linalg.solve(fixed, e).tolist(),
        k=k.tolist(),
        k_squared=(k**2).tolist(),
        principal_k=principal.tolist(),
    )
