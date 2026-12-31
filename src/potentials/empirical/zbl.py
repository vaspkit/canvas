"""Explicit additive ZBL correction for models fitted to residual labels."""

import numpy as np

from canvas.core.neighborlist import buffered_neighbors
from canvas.potentials.base import BasePotential


class ZBLPotential(BasePotential):
    """Combine a residual model with a quintic-tapered screened pair term."""

    def __init__(self, base, inner, outer):
        super().__init__()
        if not 0 < inner < outer < np.inf:
            raise ValueError("Require 0 < zbl_inner < zbl_outer in angstrom")
        from canvas.potentials.empirical.meam import MEAMPotential

        if isinstance(base, MEAMPotential) and np.any(base.table.p["zbl"]):
            raise ValueError("MEAM already includes ZBL screening")
        if isinstance(base, ZBLPotential) or getattr(base, "includes_zbl", False):
            raise ValueError("ZBL already present")
        from canvas.io.checkpoint import calculation_identity

        self.base_identity = calculation_identity([], base, {}, "zbl_residual")
        self._neighbors = None
        self.dtype = getattr(base, "dtype", "float64")
        self.base, self.inner, self.outer = base, inner, outer

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Sum half-list energy, pair forces and tension-positive stress."""
        parts = self.components(struct, compute_forces, compute_stress)
        energy, force, stress = parts["base"]
        zbl, correction, virial = parts["zbl"]
        if correction is not None and force is not None:
            force = np.asarray(force, correction.dtype) + correction
        if virial is not None and stress is not None:
            stress = stress + virial
        return float(energy + zbl), force, stress

    def components(self, struct, compute_forces=True, compute_stress=True):
        """Return each term before summation, in eV, eV/Å and eV/Å³."""
        self._neighbors, i, j, dr = buffered_neighbors(
            struct, self.outer, self._neighbors
        )
        dtype = "float32" if self.dtype == "float32" else "float64"
        dr = dr.astype(dtype, copy=False)
        r = np.linalg.norm(dr, axis=1)
        keep = r < self.outer
        i, j, dr, r = i[keep], j[keep], dr[keep], r[keep]
        z = np.asarray(struct.atomic_numbers, dtype)
        if (z <= 0).any() or (r <= 0).any():
            raise ValueError("ZBL needs distinct atoms and positive atomic numbers")
        base = self.base.compute(
            struct, compute_forces=compute_forces, compute_stress=compute_stress
        )
        a = 0.46850 / (z[i] ** 0.23 + z[j] ** 0.23)
        rates = np.array([3.19980, 0.94229, 0.40290, 0.20162], dtype)
        rates = rates / a[:, None]
        terms = np.exp(-r[:, None] * rates) * np.array(
            [0.18175, 0.50986, 0.28022, 0.02817], dtype
        )
        k = 14.3996454784255 * z[i] * z[j] / r
        u = k * terms.sum(1)
        du = -u / r - k * (terms * rates).sum(1)
        width = self.outer - self.inner
        x = np.clip((r - self.inner) / width, 0, 1)
        switch = (1 - x) ** 3 * (1 + 3 * x + 6 * x * x)
        ds = -30 * x * x * (1 - x) ** 2 / width
        pair = dr * ((du * switch + u * ds) / r)[:, None]
        force = None
        if compute_forces:
            force = np.zeros((len(z), 3), dtype)
            np.add.at(force, i, pair)
            np.add.at(force, j, -pair)
        stress = dr.T @ pair / struct.volume if compute_stress else None
        return {"base": base, "zbl": (float((u * switch).sum()), force, stress)}
