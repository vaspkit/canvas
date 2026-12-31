"""Branch tracking for externally calculated insulating Berry paths."""

import numpy as np

from .normalization import E_A2_TO_C_M2


def unwrap_berry_path(polarization_c_m2, lattices_a, insulating, *, max_step=.5):
    """Unwrap total bulk Berry polarization in the first cell's basis.

    For lattice rows A in angstrom, the quantum matrix is Q=e A/volume.
    With r=P inv(Q), require each true reduced increment to have magnitude
    strictly below max_step in each component. The caller must supply a
    continuous cell correspondence and verify insulating segments externally.
    """
    p = np.asarray(polarization_c_m2, float)
    cells = np.asarray(lattices_a, float)
    flags = np.asarray(insulating)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all()
            or cells.shape != (len(p), 3, 3) or not np.isfinite(cells).all()):
        raise ValueError("Expected finite Berry P[n,3] in C/m² and lattices[n,3,3] in Å.")
    if flags.shape != (len(p),) or flags.dtype.kind != "b" or not flags.all():
        raise ValueError("Provide a verified insulating path. Do not bridge metallic "
                         "or unknown states. Refine the path and check the gap.")
    if type(max_step) not in (float, int) or not 0 < max_step <= .5:
        raise ValueError("max_step must be positive and at most half a quantum.")
    volume = np.linalg.det(cells)
    if (np.any(np.sign(volume) != np.sign(volume[0])) or np.any(volume == 0)
            or np.any(np.linalg.cond(cells) > 1e10)):
        raise ValueError("Use nonsingular cells with consistent ordered lattice rows.")
    quantum = E_A2_TO_C_M2 * cells / abs(volume[:, None, None])
    reduced = np.linalg.solve(quantum.transpose(0, 2, 1), p[..., None])[..., 0]
    shifts = np.zeros_like(reduced, dtype=np.int64)
    for i, delta in enumerate(np.diff(reduced, axis=0), start=1):
        jump = np.rint(delta)
        if np.any(abs(delta - jump) >= max_step - 1e-12):
            raise ValueError(f"Ambiguous Berry branch between points {i} and {i+1}. "
                             "Sample intermediate insulating states.")
        shifts[i] = shifts[i-1] - jump.astype(np.int64)
    continuous = reduced + shifts
    common = continuous @ quantum[0]
    return dict(raw_c_m2=p.copy(), quantum_c_m2=quantum, added_quanta=shifts,
                reduced=continuous, common_c_m2=common, delta_c_m2=common - common[0],
                unwrapped_c_m2=np.einsum("ni,nij->nj", continuous, quantum),
                reference_lattice_a=cells[0].copy(), max_step=max_step)


def born_path_contributions(positions_a, born_e, volume_a3, sublattices, berry):
    """Compare fixed and trapezoidal Born estimates on a fixed bulk branch.

    Supply unwrapped Cartesian positions and Z*[step,site,P,displacement]
    already mapped to the same ordered reference sites at every step.
    """
    r = np.asarray(positions_a, float)
    z = np.asarray(born_e, float)
    labels = np.asarray(sublattices)
    exact = np.asarray(berry["delta_c_m2"], float)
    q = np.asarray(berry["quantum_c_m2"])
    if (r.ndim != 3 or r.shape[-1] != 3 or len(r) < 2
            or z.shape != (*r.shape, 3) or labels.shape != (r.shape[1],)
            or exact.shape != (len(r), 3) or not np.isfinite(r).all()
            or not np.isfinite(z).all() or not np.isfinite(exact).all()
            or q.shape != (len(r), 3, 3) or not np.allclose(q, q[0], atol=1e-10, rtol=0)
            or not np.isfinite(volume_a3) or volume_a3 <= 0
            or not np.isclose(volume_a3, abs(np.linalg.det(berry["reference_lattice_a"])),
                              rtol=1e-9, atol=0)):
        raise ValueError("Supply a common fixed cell, atom mapping and Berry branch.")
    dr = np.diff(r, axis=0)
    scale = E_A2_TO_C_M2 / volume_a3
    integrated = np.einsum("taij,taj->tai", (z[1:] + z[:-1]) / 2, dr)
    fixed = np.einsum("aij,taj->tai", z[0], dr)
    names = np.unique(labels)
    result = dict(sublattices=names, berry_c_m2=exact[1:],
                  charge_sum_e=z.sum(axis=1), reference_positions_a=r[0])
    for name, increments in (("fixed", fixed), ("integrated", integrated)):
        sites = scale * np.cumsum(increments, axis=0)
        parts = np.stack([sites[:, labels == key].sum(axis=1) for key in names], axis=1)
        result[name] = dict(sites_c_m2=sites, sublattices_c_m2=parts,
                            reconstructed_c_m2=parts.sum(axis=1),
                            residual_c_m2=parts.sum(axis=1) - exact[1:])
    return result
