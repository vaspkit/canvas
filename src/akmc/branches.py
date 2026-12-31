"""Optional saddle seeds and signed transverse probes for fixed-cell AKMC."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.neb.rigid import stationary_basis
from canvas.neb.validation import projected_hessian


def periodic_starts(structure, active):
    """Enumerate one midpoint per mobile atom and compatible periodic row.

    The two midpoints x +/- A[i]/2 differ by an integer atom image. Never
    project a nonperiodic or partially frozen lattice vector into a new hop.
    """
    starts = []
    for atom in np.flatnonzero(active.any(axis=1)):
        for axis in np.flatnonzero(structure.pbc):
            if not np.any(structure.lattice[axis, ~active[atom]]):
                starts.append((int(atom), int(axis)))
    if not starts:
        raise ValueError("periodic_seeds needs a mobile periodic lattice vector")
    return starts


def refine_midpoint(probe, image, tol):
    """Local stationarity search seeded halfway to a periodic image.

    Solve (B.T H B) dq = B.T F in active coordinates, retaining curvature
    signs. H is in eV/Å², F in eV/Å. Bound the Cartesian step norm and
    require both a small residual and a sub-resolution Newton correction.
    Return only a proposal. The ordinary index and endpoint checks follow.
    """
    b = probe.basis
    p = probe.params
    for step in range(p["max_iters"] + 1):
        xyz = image.cartesian_coords
        force = b.T @ probe._evaluate_structure(image)[1].ravel()
        h, asym = projected_hessian(probe, xyz, b, p["dimer_separation"])
        if min(abs(np.linalg.eigvalsh(h))) <= max(tol, asym):
            return step, "Unresolved curvature near periodic seed"
        dx = b @ np.linalg.solve(h, force)
        norm = np.linalg.norm(dx)
        if np.linalg.norm(force) <= p["force_tol"] and norm <= 1e-8:
            return step, None
        if step < p["max_iters"]:
            image.cartesian_coords = xyz + (
                dx * min(1., p["max_step"] / norm)
            ).reshape(-1, 3)
    return step, "Periodic seed did not converge"


def transverse_directions(probe, state, saddle):
    """Project the nearest labelled return into the stable tangent plane.

    Complete the transverse frame by projecting a Cartesian unit vector
    with maximal residual norm. Sampling both diagonals avoids remaining
    trapped in a mirror plane. The bounded fan is not an exhaustive scan
    of a high-dimensional tangent space. A 1D problem has no tilt.
    """
    image = state.copy()
    image.cartesian_coords = np.asarray(saddle["xyz"])
    basis = stationary_basis(image, state.selective_mask, probe.basis)
    if basis.shape[1] < 2:
        return []
    mode = np.asarray(saddle["mode"]).ravel()
    delta = minimum_image(state.cartesian_coords - image.cartesian_coords,
                          state.lattice, state.pbc).ravel()
    tangent = basis @ (basis.T @ delta) - mode * (mode @ delta)
    if np.linalg.norm(tangent) <= 1e-10 * max(1., np.linalg.norm(delta)):
        k = np.argmax(np.sum(basis**2, axis=1) - mode**2)
        tangent = basis @ basis[k] - mode * mode[k]
    tangent /= np.linalg.norm(tangent)
    if basis.shape[1] == 2:
        return [tangent.reshape(-1, 3)]
    k = np.argmax(np.sum(basis**2, axis=1) - mode**2 - tangent**2)
    other = basis @ basis[k] - mode * mode[k] - tangent * tangent[k]
    other /= np.linalg.norm(other)
    return [((tangent + s*other) / np.sqrt(2.)).reshape(-1, 3) for s in (1, -1)]


def same_path(a, b, params):
    """Compare *oriented*, unwrapped paths independent of the mode sign."""
    for field in ("saddle_displacement_A", "displacement_A"):
        diff = np.subtract(a[field], b[field])
        if np.linalg.norm(diff, axis=1).max() > params.get("position_tol", .01):
            return False
    return abs(a["target"]["energy_eV"] - b["target"]["energy_eV"]) <= (
        params.get("energy_tol", 1e-5)
    )
