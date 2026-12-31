"""Signed longitudinal and fixed-electrode response on a circle or sphere."""

import numpy as np
from scipy.optimize import minimize

from .tensors import PAIRS


def full_d(d, ids):
    """Map physical shear stress to a symmetric Cartesian tensor."""
    tensor = np.zeros((3, 3, 3))
    for col, index in enumerate(ids):
        i, j = PAIRS[index]
        tensor[:, i, j] = tensor[:, j, i] = d[:, col] / (1 if i == j else 2)
    return tensor


def unit(axis):
    """Normalize an already validated nonzero Cartesian axis."""
    axis = np.asarray(axis, float)
    scaled = axis / abs(axis).max()
    return scaled / np.linalg.norm(scaled)


def effective(tensor, n, probe=None):
    """Evaluate p_i d_ijk n_j n_k for one or more unit load axes."""
    return np.einsum(
        "...i,ijk,...j,...k->...", n if probe is None else probe, tensor, n, n
    )


def directions(d, ids, params, operations):
    """Retain signed grid data, refined extrema and their symmetry images."""
    tensor = full_d(d, ids)
    axes = [i for i in ids if i < 3]
    sheet = len(axes) == 2
    step = params["angular_step"]
    probe = params["measurement_axis"]
    if probe is not None:
        probe = unit(probe)

    def vectors(phi, theta):
        phi, theta = np.deg2rad(phi), np.deg2rad(theta)
        n = np.zeros(np.shape(phi) + (3,))
        n[..., axes[0]] = np.cos(phi) * np.sin(theta)
        n[..., axes[1]] = np.sin(phi) * np.sin(theta)
        if not sheet:
            n[..., 2] = np.cos(theta)
        return n

    phi, theta = np.meshgrid(
        np.arange(0, 361, step), [90] if sheet else np.arange(0, 181, step)
    )
    n = vectors(phi, theta)
    grid = effective(tensor, n, probe)
    result = dict(
        shape=list(grid.shape),
        step_deg=step,
        measurement_axis=None if probe is None else probe.tolist(),
        columns=["azimuth_deg", "polar_deg", "nx", "ny", "nz", "d_pc_n"],
        grid=np.column_stack(
            (phi.ravel(), theta.ravel(), n.reshape(-1, 3), grid.ravel())
        ).tolist(),
    )
    if params["load_axis"] is not None:
        load = unit(params["load_axis"])
        if not np.isclose(np.linalg.norm(load[axes]), 1, atol=1e-12, rtol=0):
            raise ValueError("Sheet load_axis must lie in the periodic plane")
        result.update(
            load_axis=load.tolist(),
            effective_pc_n=float(effective(tensor, load, probe)),
        )
    for key, sign in (("minimum", 1), ("maximum", -1)):
        index = np.unravel_index(np.argmin(sign * grid), grid.shape)
        start = [phi[index], theta[index]]

        def objective(angles):
            return sign * effective(tensor, vectors(*angles), probe)

        solution = minimize(
            objective,
            start,
            method="Powell",
            bounds=[(-360, 720), (90, 90) if sheet else (-180, 360)],
        )
        angles = (
            solution.x
            if solution.success and solution.fun < objective(start)
            else start
        )
        axis = vectors(*angles)
        value = float(effective(tensor, axis, probe))
        images = []
        for r, _ in operations:
            other = r @ axis
            if probe is not None and not np.allclose(r @ probe, probe, atol=1e-9):
                continue
            if np.isclose(
                effective(tensor, other, probe), value, atol=1e-8
            ) and not any(np.allclose(other, x, atol=1e-7) for x in images):
                images.append(other.tolist())
        result[key] = dict(
            axis=axis.tolist(),
            d_pc_n=value,
            symmetry_axes=images,
            grid_delta_pc_n=float(abs(value - grid[index])),
        )
    return result
