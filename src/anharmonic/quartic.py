"""Direct small-mesh four-phonon linewidths from ordered real-space IFC4."""

from contextlib import nullcontext
from io import BytesIO

import numpy as np

from canvas.anharmonic.integration import _multiplets
from canvas.constants import HBAR_PLANCK_EV_PER_THZ
from canvas.phonon.adp import ADP_PREFACTOR_ANG2


def _load_fc4(path, primitive):
    """Check the reference cell, ordered permutations and acoustic sum rule."""
    with np.load(path, allow_pickle=False) as data:
        for key in ("elements", "lattice", "frac_coords"):
            target = np.asarray(getattr(primitive, key))
            actual = data[key]
            if actual.shape != target.shape or not (
                np.array_equal(actual, target)
                if key == "elements"
                else np.allclose(actual, target, atol=1e-8, rtol=0)
            ):
                raise ValueError(f"IFC4 {key} differs from the primitive cell.")
        dof, images, values = (data[key] for key in ("dof", "images", "values"))
    size = values.size
    if (
        not size
        or dof.shape != (size, 4)
        or images.shape != (size, 3, 3)
        or values.shape != (size,)
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
        or dof.dtype.kind not in "iu"
        or images.dtype.kind not in "iu"
        or dof.min() < 0
        or dof.max() >= 3 * primitive.num_atoms
    ):
        raise ValueError("Invalid IFC4 indices, translations or values.")
    translations = np.zeros((size, 4, 3), dtype=np.int64)
    translations[:, 1:] = images
    entries = {}
    sums = {}
    for indices, shifts, value in zip(dof, translations, values.astype(float)):
        key = (*indices, *shifts[1:].flat)
        if key in entries:
            raise ValueError("Duplicate IFC4 component.")
        entries[key] = value
        partial = (*indices[:3], int(indices[3]) % 3, *shifts[1:3].flat)
        sums[partial] = sums.get(partial, 0.0) + value
    tol = 1e-8 * max(1.0, max(map(abs, entries.values())))
    if max(map(abs, sums.values())) > tol:
        raise ValueError("IFC4 violates the acoustic sum rule.")
    # Adjacent transpositions generate all 24 permutations.
    for order in ([1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]):
        shifted = translations[:, order[1:]] - translations[:, order[:1]]
        for indices, shifts, value in zip(dof[:, order], shifted, values):
            if abs(entries.get((*indices, *shifts.flat), 0.0) - float(value)) > tol:
                raise ValueError("IFC4 violates permutation symmetry.")
    return dof.T, images, values.astype(float)


def four_phonon_widths(engine, indices, points, frequencies, eigenvectors, bose):
    """Return HWHM (THz) for splitting, redistribution and combination."""
    dof, images, values = _load_fc4(engine.input_fc4_file, engine.primitive)
    nq, bands = frequencies.shape
    required = 96 * bands**4 + 96 * len(values) * (bands**2 + nq)
    if required > engine.scattering_memory_mb * 1024**2:
        raise MemoryError("Increase scattering_memory_mb for the IFC4 contraction.")
    masses = np.repeat(engine.primitive.masses, 3)
    scale = np.zeros_like(frequencies)
    np.divide(
        ADP_PREFACTOR_ANG2,
        frequencies,
        out=scale,
        where=frequencies > engine.freq_cutoff,
    )
    waves = eigenvectors.reshape(nq, bands, bands) * np.sqrt(
        scale[:, None, :] / masses[None, :, None]
    )
    phase = np.exp(2j * np.pi * np.einsum("qi,nki->qnk", points, images))
    widths = np.zeros((3, *bose.shape))
    prefactor = np.pi / (HBAR_PLANCK_EV_PER_THZ * nq) ** 2
    prefactor /= np.sqrt(2 * np.pi) * engine.sigma

    # Each outgoing leg uses the complex conjugate Bloch displacement.
    def leg(i, slot, sign):
        amplitude = waves[i, dof[slot]]
        if slot:
            amplitude = amplitude * phase[i, :, slot - 1, None]
        return amplitude if sign > 0 else amplitude.conj()

    for i, origin in enumerate(indices):
        first = leg(i, 0, 1)
        f0 = frequencies[i, :, None, None, None]
        for channel, (s, t, weight) in enumerate(
            ((-1, -1, 1 / 6), (1, -1, 0.5), (1, 1, 0.5))
        ):
            for j, partner in enumerate(indices):
                last = (origin + s * partner + t * indices) % engine.mesh
                left = (
                    first[:, :, None] * leg(j, 1, s)[:, None, :] * values[:, None, None]
                )
                matrix = left.reshape(len(values), -1).T
                mismatch = f0 + s * frequencies[j, None, :, None, None]
                for k, l in enumerate(np.ravel_multi_index(last.T, engine.mesh)):
                    right = leg(k, 2, t)[:, :, None] * leg(l, 3, -1)[:, None, :]
                    vertex = matrix @ right.reshape(len(values), -1)
                    delta = (
                        mismatch
                        + t * frequencies[k, None, None, :, None]
                        - frequencies[l]
                    )
                    kernel = abs(vertex.reshape(delta.shape)) ** 2
                    kernel *= np.exp(-0.5 * (delta / engine.sigma) ** 2)
                    if channel == 1:
                        # A return to the same two mode subspaces is forward scattering.
                        f1 = frequencies[j, None, :, None, None]
                        f2 = frequencies[k, None, None, :, None]
                        if i == k and j == l:
                            kernel *= ~(
                                (abs(f0 - f2) < 1e-4)
                                & (abs(f1 - frequencies[l]) < 1e-4)
                            )
                        if i == l and j == k:
                            kernel *= ~(
                                (abs(f0 - frequencies[l]) < 1e-4)
                                & (abs(f1 - f2) < 1e-4)
                            )
                    for it, n in enumerate(bose):
                        # Positive on-shell form of the detailed balance factor.
                        widths[channel, it, i] += (
                            weight
                            * np.einsum(
                                "abcd,b,c,d->a",
                                kernel,
                                n[j] + (s < 0),
                                n[k] + (t < 0),
                                n[l] + 1,
                            )
                            / (1 + n[i])
                        )
        for group in _multiplets(frequencies[i]):
            if np.all(frequencies[i, group] > engine.freq_cutoff):
                block = widths[:, :, i, group]
                block[:] = block.mean(axis=-1, keepdims=True)
    widths *= prefactor
    if not np.isfinite(widths).all():
        raise FloatingPointError("Nonfinite four-phonon linewidth.")
    return widths


def fit_cell_quartic(primitive, displacement_a, residual_force_ev_a, directions, *,
                     held_out, output_file, memory_mb):
    """Fit sparse intra-cell terms c*(direction dot displacement)^4/24."""
    from itertools import product

    u, force, basis = [np.asarray(a,float) for a in
                       (displacement_a, residual_force_ev_a, directions)]
    test = np.asarray(held_out)
    if (u.ndim != 3 or u.shape[1:] != (primitive.num_atoms,3) or force.shape != u.shape
            or basis.ndim != 3 or basis.shape[1:] != u.shape[1:] or not len(basis)
            or test.dtype != bool or test.shape != (len(u),) or not test.any() or test.all()
            or not all(np.isfinite(a).all() for a in (u,force,basis))
            or not np.allclose(basis.sum(axis=1), 0., atol=1e-12)
            or not np.isfinite(memory_mb) or memory_mb<=0):
        raise ValueError("Use finite [sample,atom,3] data, internal directions and holdout mask.")
    # Estimate includes the force design, its solve copy and sparse ordered terms.
    count = sum(int(np.count_nonzero(v))**4 for v in basis)
    required = 8*u.size*(3*len(basis)+2)+count*512
    if required > memory_mb*1024**2:
        raise MemoryError("Sparse quartic fit exceeds the supplied memory estimate.")
    projection = np.einsum("sij,mij->sm",u,basis)
    design = -np.einsum("sm,mij->sijm",projection**3/6,basis)
    train = design[~test].reshape(-1,len(basis))
    coefficients, _, rank, sv = np.linalg.lstsq(train,force[~test].ravel(),rcond=None)
    if rank != len(basis):
        raise ValueError("Insufficient independent displacement information.")
    residual = design @ coefficients-force
    entries = {}
    for c, direction in zip(coefficients,basis.reshape(len(basis),-1)):
        for key in product(np.flatnonzero(direction).tolist(),repeat=4):
            entries[key] = entries.get(key,0.) + c*np.prod(direction[list(key)])
    dof = np.array(list(entries),dtype=int)
    values = np.array(list(entries.values()))
    # File paths retain exclusive creation. Request clients may instead
    # supply their own in-memory destination and retain ownership of it.
    target = (nullcontext(output_file) if isinstance(output_file, BytesIO)
              else open(output_file, "xb"))
    with target as stream:
        np.savez_compressed(stream, elements=primitive.elements, lattice=primitive.lattice,
                            frac_coords=primitive.frac_coords, dof=dof, values=values,
                            images=np.zeros((len(dof),3,3),dtype=int))
    return dict(coefficients_ev_a4=coefficients, condition=sv[0]/sv[-1],
                terms=len(entries), estimated_bytes=required,
                training_rms_ev_a=np.sqrt(np.mean(residual[~test]**2)),
                held_rms_ev_a=np.sqrt(np.mean(residual[test]**2)),
                held_max_ev_a=abs(residual[test]).max())
