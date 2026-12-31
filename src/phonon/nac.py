"""Long-range dipole corrections for insulating bulk crystals and sheets."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from canvas.core.geometry import minimum_image


@dataclass(frozen=True)
class WangNAC:
    """Cartesian Born tensors, electronic dielectric tensor and eV Å factor."""

    factor: float
    dielectric: np.ndarray
    born: np.ndarray
    gamma_direction: np.ndarray

    @classmethod
    def from_file(cls, filename, gamma_direction=None):
        """Read the full VASPKIT Born file in primitive POSCAR atom order.

        The first row is the Coulomb conversion factor in eV Å. The next
        row is the electronic dielectric tensor, followed by one Born tensor
        per atom. All tensors use nine row-major Cartesian components.
        An optional Γ approach direction uses fractional reciprocal coordinates.
        """
        path = Path(filename)
        rows = []
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].split("!", 1)[0].strip()
            if line:
                rows.append(line.split())
        if len(rows) < 3 or len(rows[0]) != 1 or any(len(row) != 9 for row in rows[1:]):
            raise ValueError(f"{path}: expected a factor, dielectric tensor and full Born tensors.")
        convert = lambda token: float(token.replace("D", "E").replace("d", "e"))
        factor = convert(rows[0][0])
        tensors = np.array([[convert(token) for token in row] for row in rows[1:]]).reshape(-1, 3, 3)
        dielectric, born = tensors[0], tensors[1:]
        direction = np.zeros(3) if gamma_direction is None else np.asarray(gamma_direction, dtype=float)
        if (not np.isfinite(factor) or factor <= 0 or not np.isfinite(tensors).all()
                or direction.shape != (3,) or not np.isfinite(direction).all()):
            raise ValueError(f"{path}: invalid factor, tensor or Gamma direction.")
        if (not np.allclose(dielectric, dielectric.T, rtol=0, atol=1e-8)
                or np.min(np.linalg.eigvalsh(dielectric)) <= 0):
            raise ValueError(f"{path}: electronic dielectric tensor must be symmetric positive definite.")
        # Enforce the acoustic charge-neutrality sum rule in the same way as VASPKIT.
        born = born - born.mean(axis=0)
        return cls(factor, dielectric, born, direction.copy())

    def effective_charges(self, q_cart, reciprocal):
        """Get Zᵀq̂ and the dielectric screening for the nearest reciprocal image."""
        fractional = np.linalg.solve(reciprocal.T, q_cart)
        if np.linalg.norm(fractional - np.rint(fractional)) < 1e-10:
            q_cart = self.gamma_direction @ reciprocal
        else:
            q_cart = minimum_image(q_cart, reciprocal)
        magnitude = np.linalg.norm(q_cart)
        if magnitude <= 1e-10:
            return None
        direction = q_cart / magnitude
        return direction @ self.born, float(direction @ self.dielectric @ direction)


@dataclass(frozen=True)
class SheetNAC:
    """Long-wavelength 2D correction with isotropic dielectric surroundings."""

    born: np.ndarray
    screening_length_a: float
    epsilon_top: float
    epsilon_bottom: float
    factor: float = 14.3996454784

    def __post_init__(self):
        z = np.asarray(self.born, float)
        if (z.ndim != 3 or z.shape[1:] != (3, 3) or not np.isfinite(z).all()
                or not np.allclose(z.sum(axis=0), 0., atol=1e-7)):
            raise ValueError("Require charge-neutral Cartesian Born tensors.")
        object.__setattr__(self, "born", z)
        values = [self.epsilon_top, self.epsilon_bottom, self.factor]
        if (not np.isfinite(values+[self.screening_length_a]).all()
                or min(values) <= 0 or self.screening_length_a < 0):
            raise ValueError("Use positive dielectric constants and nonnegative screening length.")

    @classmethod
    def from_file(cls, filename, primitive):
        """Read a dedicated sheet response without a bulk dielectric tensor."""
        from canvas.io.json_files import read_json

        row = read_json(filename)
        if (sum(primitive.pbc) != 2 or row.get("elements") != list(primitive.elements)
                or any(k not in row for k in ("born_e", "screening_length_a",
                                              "epsilon_top", "epsilon_bottom"))):
            raise ValueError("Match ordered sheet elements, charges and screening.")
        return cls(np.asarray(row["born_e"], float), float(row["screening_length_a"]),
                   float(row["epsilon_top"]), float(row["epsilon_bottom"]))

    @staticmethod
    def reciprocal(struct):
        """Return reciprocal rows in Å⁻¹ with periodic rows tangent to the sheet.

        For the two direct lattice rows A, the sheet dual B satisfies
        B Aᵀ = 2π I and B n = 0. Removing the normal component of the
        3D dual leaves B Aᵀ unchanged, including for tilted vacuum vectors.
        Keep the open row so that an invalid vacuum component cannot vanish.
        """
        active = np.asarray(struct.pbc, dtype=bool)
        if active.sum() != 2:
            raise ValueError("Sheet NAC needs two periodic axes.")
        basis = np.array(struct.reciprocal_lattice, dtype=float, copy=True)
        normal = basis[~active][0]
        normal = normal / np.linalg.norm(normal)
        basis[active] -= np.outer(basis[active] @ normal, normal)
        return basis

    def correction(self, struct, q_cart, masses):
        """Return the mass-weighted dipole contribution in eV/(amu Å²)."""
        lattice = np.asarray(struct.lattice)[np.asarray(struct.pbc, bool)]
        if len(lattice) != 2:
            raise ValueError("Sheet NAC needs two periodic axes.")
        normal = np.cross(*lattice)
        area = np.linalg.norm(normal)
        if abs(q_cart @ normal) > 1e-10 * area:
            raise ValueError("Supply an in-plane Cartesian wavevector.")
        # Evaluate the linear long-wave kernel at the nearest in-plane
        # reciprocal image. Equivalent q and q + G share the same correction.
        q_cart = minimum_image(q_cart, self.reciprocal(struct), struct.pbc)
        k = np.linalg.norm(q_cart)
        if k == 0:
            return np.zeros((3*len(masses),)*2)
        charge = (q_cart/k @ self.born) / np.sqrt(masses[:, None])
        screening = (self.epsilon_top+self.epsilon_bottom)/2 + self.screening_length_a*k
        return (2*np.pi*self.factor*k/(area*screening))*np.outer(charge, charge)
