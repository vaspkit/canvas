"""Restricted cell coordinates and rigid centers for pressure sampling."""

import numpy as np
from scipy.spatial.transform import Rotation


class Centers:
    """Represent each unwrapped molecule by one center and Cartesian offsets.

    The user supplies one integer group ID per atom. Different molecules
    may have different compositions. Coordinates must already be unwrapped
    inside each group. Rotations use normalized Haar measure on SO(3).
    """

    def __init__(self, struct, groups):
        labels = np.asarray(groups, float)
        if (labels.shape != (struct.num_atoms,) or not np.isfinite(labels).all()
                or not np.equal(labels, np.floor(labels)).all()):
            raise ValueError("Provide one integer molecule ID per atom")
        self.members = [np.flatnonzero(labels == k) for k in dict.fromkeys(labels)]
        cart = struct.cart_coords
        masses = struct.masses
        means = np.array([np.average(cart[idx], axis=0, weights=masses[idx])
                          for idx in self.members])
        self.centers = means @ np.linalg.inv(struct.lattice)
        self.offsets = np.empty_like(cart)
        for idx, com in zip(self.members, means):
            self.offsets[idx] = cart[idx]-com

    def rotate(self, index, rng):
        """Symmetric independent orientation proposal for a rigid group."""
        idx = self.members[index]
        if len(idx) > 1:
            self.offsets[idx] = Rotation.random(random_state=rng).apply(self.offsets[idx])


def shape_move(cell, periodic, initial, axes, mode, limit, step, rng):
    """Propose a row stretch or unit-determinant lower triangular shear.

    L = A A0^+ for the periodic rows A. Shape coordinates are log row
    stretches and reduced shears L_ij/L_ii, with flat measure in each
    coordinate. A row stretch preserves the reduced shears. Reverse shear
    has the same scale because only a strict lower triangular entry changes.
    Reject outside the fixed strain box without redraw.
    """
    ids = np.flatnonzero(periodic)
    rows = cell[ids].copy()
    ref = initial[ids]
    choice = int(rng.choice(np.flatnonzero(axes[ids])))
    delta = rng.uniform(-step, step)
    shear = mode == "shear" and choice > 0 and rng.random() < .5
    inverse = np.linalg.pinv(ref)
    if shear:
        column = int(rng.integers(choice))
        diagonal = rows[choice] @ inverse[:, choice]
        rows[choice] += delta*diagonal*ref[column]
    else:
        rows[choice] *= np.exp(delta)
    transform = rows @ inverse
    diagonal = np.diag(transform)
    if (np.any(diagonal <= 0) or np.any(abs(np.log(diagonal)) > limit)
            or np.any(abs(np.tril(transform, -1)/diagonal[:, None]) > limit)):
        return False
    cell[ids] = rows
    return True
