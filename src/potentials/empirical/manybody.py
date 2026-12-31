"""Periodic directed bonds and Cartesian derivatives for short-range potentials."""

from abc import abstractmethod
from itertools import product
import os
import re

import numpy as np

from canvas.core import _native
from canvas.core.neighborlist import buffered_neighbors
from canvas.potentials.base import BasePotential


def _read_parameters(path, width):
    """Read ordered I J K records, including multiline LAMMPS tables."""
    text = path.read_text(encoding="utf-8")
    units = re.findall(r"\bUNITS:\s*(\S+)", text)
    if any(unit.lower() != "metal" for unit in units):
        raise ValueError(f"{path}: expected LAMMPS metal units")
    tokens = [word for line in text.splitlines() for word in line.split("#")[0].split()]
    stride = width + 3
    if not tokens or len(tokens) % stride:
        raise ValueError(
            f"{path}: expected three labels and {width} numbers per record"
        )
    records = {}
    for offset in range(0, len(tokens), stride):
        labels = tuple(tokens[offset : offset + 3])
        if labels in records:
            raise ValueError(f"{path}: duplicate triplet {labels}")
        values = np.array(tokens[offset + 3 : offset + stride], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: nonfinite parameters for {labels}")
        records[labels] = values
    return records


def _angles(center):
    """Generate ordered distinct bond indices for a sorted center array."""
    count = np.bincount(center)
    start = np.cumsum(count) - count
    repeats = count[center] - 1
    first = np.repeat(np.arange(len(center)), repeats)
    offset = np.arange(len(first)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    second = start[center[first]] + offset
    return first, second + (second >= first)


def angular_gradient(unit, distance, first, second, cosine, derivative):
    """Differentiate a function of cos(theta) with respect to both bond vectors."""
    # Small central-atom blocks alternate with long scalar sections. Busy
    # waiting in the native team can starve those sections on shared cores.
    passive = os.environ.get("OMP_WAIT_POLICY", "").lower() == "passive"
    native = _native.select("angles", len(first) >= 4096 and passive)
    if (native and len(first) and unit.shape == (len(distance), 3)
            and distance.ndim == first.ndim == 1
            and first.shape == second.shape == cosine.shape == derivative.shape
            and first.dtype == second.dtype == np.int64
            and unit.dtype == distance.dtype == cosine.dtype == derivative.dtype
            == np.float64):
        gradient = np.zeros(unit.shape)
        arrays = (unit, distance, first, second, cosine, derivative)
        native(len(first), len(unit), *map(np.ascontiguousarray, arrays), gradient)
        return gradient
    gradient = np.zeros_like(unit)
    for a, b in ((first, second), (second, first)):
        tangent = unit[b] - cosine[:, None] * unit[a]
        np.add.at(gradient, a, (derivative / distance[a])[:, None] * tangent)
    return gradient


class ManyBodyPotential(BasePotential):
    """Use a directed site-energy partition and tension-positive cell stress."""

    ifc3_space_group = True

    def __init__(self, model_path):
        with self._model_file_load(model_path) as path:
            records = _read_parameters(path, self.width)
        self.model_path = str(path)
        self.dtype = "float64"
        super().__init__(model_path=self.model_path)
        self.elements = tuple(sorted({label for key in records for label in key}))
        self._index = {element: i for i, element in enumerate(self.elements)}
        # Parameter labels may refer to more species than the active structure.
        shape = (len(self.elements),) * 3
        self._table = np.full((*shape, self.width), np.nan)
        for key, values in records.items():
            indices = tuple(self._index[s] for s in key)
            self._table[indices] = values
        self.cutoff = float(max(self._radius(row) for row in records.values()))
        self._cache = None
        self._validated = set()

    def validate_elements(self, elements):
        """Require all triplets for the active species, including dilute species."""
        labels = tuple(sorted(set(elements)))
        if labels in self._validated:
            return
        missing = set(labels).difference(self.elements)
        if missing:
            raise ValueError(f"{self.model_path}: missing elements {sorted(missing)}")
        required = list(product(labels, repeat=3))
        for key in required:
            indices = tuple(self._index[s] for s in key)
            row = self._table[indices]
            if not np.isfinite(row).all():
                raise ValueError(f"{self.model_path}: missing triplet {key}")
        for key in required:
            indices = tuple(self._index[s] for s in key)
            self._validate_row(*indices, self._table[indices])
        self._validated.add(labels)

    @abstractmethod
    def _radius(self, row):
        """Return the largest interaction distance for this parameter row."""

    @abstractmethod
    def _validate_row(self, i, j, k, row):
        """Validate active pair and angular parameters."""

    @abstractmethod
    def _bonds(self, pair, triplet, distance, unit, first, second, cosine):
        """Return directed bond energies and total energy gradients."""

    def _neighbors(self, struct):
        self._cache, i, j, dr = buffered_neighbors(struct, self.cutoff, self._cache)
        return i, j, dr

    def _evaluate(self, struct, compute_forces, compute_stress, atomic=False):
        self.validate_elements(struct.elements)
        types = np.array([self._index[s] for s in struct.elements], dtype=int)
        n = len(types)
        i, j, dr = self._neighbors(struct)
        dr = dr.astype(self.dtype, copy=False)
        distance = np.linalg.norm(dr, axis=1)
        if np.any(distance <= 1e-12):
            raise ValueError("Overlapping atoms in a many-body potential")
        keep = distance < self.cutoff
        i, j, dr, distance = i[keep], j[keep], dr[keep], distance[keep]
        center = np.r_[i, j]
        order = np.argsort(center, kind="stable")
        center, other = center[order], np.r_[j, i][order]
        dr = np.concatenate((dr, -dr))[order]
        distance = np.tile(distance, 2)[order]
        unit = dr / distance[:, None]
        energy = np.zeros(len(center), dtype=self.dtype)
        gradient = np.zeros_like(dr)
        # Never split the environment of one central atom across blocks.
        offsets = np.r_[0, np.cumsum(np.bincount(center, minlength=n))]
        start = 0
        while start < len(center):
            end = int(offsets[center[min(start + 4095, len(center) - 1)] + 1])
            block = slice(start, end)
            a, b = types[center[block]], types[other[block]]
            first, second = _angles(center[block] - center[start])
            cosine = np.einsum("ij,ij->i", unit[block][first], unit[block][second])
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                energy[block], gradient[block] = self._bonds(
                    self._table[a, b, b].T,
                    self._table[a[first], b[first], b[second]].T,
                    distance[block],
                    unit[block],
                    first,
                    second,
                    cosine,
                )
            start = end
        if atomic:
            sites = np.zeros(n, dtype=self.dtype)
            virial = np.zeros((n, 3, 3), dtype=self.dtype)
            np.add.at(sites, center, energy)
            np.add.at(virial, center, -dr[:, :, None] * gradient[:, None, :])
            return sites, virial
        forces = stress = None
        if compute_forces:
            forces = np.zeros((n, 3), dtype=self.dtype)
            np.add.at(forces, center, gradient)
            np.add.at(forces, other, -gradient)
        if compute_stress and any(struct.pbc):
            if not np.isfinite(struct.volume) or struct.volume <= 0:
                raise ValueError("Stress requires a positive cell volume")
            stress = dr.T @ gradient / struct.volume
            stress = (stress + stress.T) * 0.5
        return float(energy.sum()), forces, stress

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return total eV, eV/Å forces and eV/Å³ stress when periodic."""
        return self._evaluate(struct, compute_forces, compute_stress)

    def atomic_energy_virial(self, struct):
        """Return central-site energies and configurational virials in eV."""
        return self._evaluate(struct, False, False, atomic=True)
