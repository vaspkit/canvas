"""Reference-frame coordinates for bulk and slab solid-state bands."""

import numpy as np
from scipy.linalg import expm, polar

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA as GPA
from canvas.core.geometry import minimum_image
from canvas.relax.gradients import (
    frechet_strain_gradient,
    mandel_voigt_to_symmetric_tensor as tensor,
    symmetric_tensor_to_mandel_voigt as mandel,
)


class BandCell:
    """Use row lattices L=L0 exp(S) and unwrapped positions X=f L0.

    Q has shape (N+2,3) in angstrom. Its last two rows store J Mandel(S).
    J=sqrt(N)*(measure/N)^(1/d) makes the squared cell distance extensive
    under replication and independent of the vacuum in a slab.
    """

    def __init__(self, initial, final, params):
        self.reference = initial.lattice.copy()
        self.pbc = np.array(initial.pbc, dtype=bool)
        self.slab = self.pbc.sum() == 2
        if self.pbc.sum() < 2:
            raise ValueError("SSNEB requires two or three periodic directions")
        for state in (initial, final):
            if not np.isfinite(state.lattice).all() or np.linalg.det(state.lattice) <= 0:
                raise ValueError("SSNEB requires finite right-handed cells")
        self.projector = np.eye(3)
        measure = initial.volume
        self.pressure = params["target_pressure"] / GPA
        self.unit = "GPa"
        self.tol = params["stress_tol"]
        if self.slab:
            if self.pressure:
                raise ValueError("Bulk target_pressure is undefined for a slab")
            for state in (initial, final):
                normal = np.cross(*state.lattice[self.pbc])
                normal /= np.linalg.norm(normal)
                vacuum = state.lattice[~self.pbc][0]
                if np.linalg.norm(np.cross(vacuum, normal)) > 1e-8:
                    raise ValueError("SSNEB needs a vacuum vector normal to the slab")
            a, b = self.reference[self.pbc]
            measure = np.linalg.norm(np.cross(a, b))
            self.projector -= np.outer(np.cross(a, b), np.cross(a, b)) / measure**2
            self.unit = "N/m"
            self.tol = params["in_plane_stress_tol"]
        n = initial.num_atoms
        self.scale = np.sqrt(n) * (measure / n) ** (1 / self.pbc.sum())

        # F = U R for row vectors. Remove the rigid rotation on the right.
        rotation, stretch = polar(np.linalg.solve(self.reference, final.lattice),
                                  side="left")
        aligned = final.lattice @ rotation.T
        if self.slab and not np.allclose(
            aligned[~self.pbc], self.reference[~self.pbc], atol=1e-8, rtol=0
        ):
            raise ValueError("SSNEB endpoints must have the same vacuum height")
        values, axes = np.linalg.eigh(stretch)
        strain = (axes * np.log(values)) @ axes.T
        x = initial.cartesian_coords
        delta = final.frac_coords @ self.reference - x
        if params["use_mic"]:
            delta = minimum_image(delta, self.reference, initial.pbc)
        mask = initial.selective_mask
        if mask is not None and np.any(np.abs(delta[~mask]) > 1e-7):
            raise ValueError("Frozen reference coordinates differ between endpoints")
        self.start = np.vstack((x, np.zeros((2, 3))))
        self.end = np.vstack((x + delta, self.pack(strain)))
        if np.linalg.norm(self.end - self.start) < 1e-10:
            raise ValueError("SSNEB endpoints coincide after alignment")

    def pack(self, matrix):
        active = self.projector @ matrix @ self.projector
        return mandel(active).reshape(2, 3) * self.scale

    def image(self, template, q):
        stretch = expm(tensor(q[-2:].ravel() / self.scale))
        image = template.copy()
        image.lattice = self.reference @ stretch
        if self.slab:
            image.lattice[~self.pbc] = self.reference[~self.pbc]
        image.frac_coords = np.linalg.solve(self.reference.T, q[:-2].T).T
        return image

    def force(self, image, forces, stress):
        """Return -d(E+PV)/dQ in eV/Å, with tensile Cauchy stress in eV/Å³."""
        stretch = np.linalg.solve(self.reference, image.lattice)
        atoms = forces @ stretch.T
        if image.selective_mask is not None:
            atoms = np.where(image.selective_mask, atoms, 0.0)
        gradient = frechet_strain_gradient(
            image.lattice, self.reference, stress + self.pressure * np.eye(3)
        )
        return np.vstack((atoms, -self.pack(tensor(gradient)) / self.scale**2))

    def residual(self, image, projected):
        """Largest absolute principal projected log-strain force per volume/area."""
        virial = tensor(projected[-2:].ravel()) * self.scale
        value = np.max(np.abs(np.linalg.eigvalsh(virial)))
        if self.slab:
            area = np.linalg.norm(np.cross(*image.lattice[self.pbc]))
            return value * (GPA / 10) / area
        return value * GPA / image.volume
