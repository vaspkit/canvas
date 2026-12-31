"""Native EAM, EAM/alloy and EAM/FS using LAMMPS tabulated potentials."""

from collections.abc import Mapping
import hashlib
import json
import warnings

import numpy as np

from canvas.core.neighborlist import buffered_neighbors
from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from .eam_reader import mix_funcfl, read_table
from .eam_spline import EAMSpline


def _site_sum(indices, weights, minlength):
    """Preserve single precision where bincount would promote to double."""
    if weights.dtype == np.float64:
        return np.bincount(indices, weights, minlength=minlength)
    result = np.zeros(minlength, dtype=weights.dtype)
    np.add.at(result, indices, weights)
    return result


class EAMPotential(BasePotential):
    """Evaluate LAMMPS EAM tables in eV and Å without an external calculator."""

    def __init__(self, model_path, pair_style=None):
        styles = {".eam.alloy": "eam/alloy", ".eam.fs": "eam/fs", ".eam": "eam"}
        multiple = isinstance(model_path, Mapping)
        if multiple:
            if not model_path:
                raise ValueError("[EAM] Empty funcfl element mapping")
            files = sorted(model_path.items())
            for element, _ in files:
                if element not in Structure.ELEMENT_TO_Z:
                    raise ValueError(f"[EAM] Unknown element {element!r} in funcfl mapping")
            style = pair_style or "eam"
            if style != "eam":
                raise ValueError("[EAM] Element mappings require pair_style='eam'")
        else:
            model_path = self.require_potential_file(model_path, owner="EAMPotential")
            files = [(None, model_path)]
            style = pair_style or next((v for k,v in styles.items()
                                        if model_path.name.lower().endswith(k)), None)
        if style not in styles.values():
            raise ValueError(f"[EAM] {model_path}: specify eam, eam/alloy or eam/fs")

        tables = []
        identities = {}
        for element, file in files:
            with self._model_file_load(file) as path:
                table = read_table(path, style, element)
            tables.append(table)
            identities[element or "file"] = dict(self._loaded_model_file_identity)

        self._model_identities = identities
        self.model_path = ({element: entry["path"] for element,entry in identities.items()}
                           if multiple else str(model_path))
        if multiple:
            self._loaded_model_file_identity = None
        self.dtype = "float64"
        super().__init__(model_path=self.model_path, pair_style=style)
        self.pair_style = style
        self.checkpoint_fingerprint = hashlib.sha256(json.dumps(
            ["canvas-eam-v1", style, {k:v["sha256"] for k,v in identities.items()}],
            sort_keys=True,
        ).encode()).hexdigest()

        table = mix_funcfl(tables) if style == "eam" else tables[0]
        self.elements = table.elements
        self.cutoff = table.cutoff
        self._rhomax = table.rhomax
        self._element_index = {symbol: i for i,symbol in enumerate(self.elements)}
        self._embedding = EAMSpline(table.embedding, table.drho)
        self._density = EAMSpline(table.density, table.dr)
        self._pair = EAMSpline(table.pair, table.dr)
        self._warned_density = False
        self._neighbor_cache = None

    def _checkpoint_model_file(self):
        if isinstance(self.model_path, dict):
            return {key: dict(value) for key,value in self._model_identities.items()}
        return super()._checkpoint_model_file()

    def _half_neighbors(self, struct):
        """Cache candidate indices only. Each endpoint may move by half the buffer."""
        self._neighbor_cache, i, j, dr = buffered_neighbors(
            struct, self.cutoff, self._neighbor_cache
        )
        dr = dr.astype(self.dtype, copy=False)
        r2 = np.einsum("ij,ij->i", dr, dr)
        keep = r2 < self.cutoff**2
        if not keep.all():
            i, j, dr, r2 = i[keep], j[keep], dr[keep], r2[keep]
        r = np.sqrt(r2)
        if np.any(r == 0.0):
            raise ValueError("[EAM] Coincident interacting atoms")
        return i, j, dr, r

    def _neighbors(self, struct):
        """Directed view for callers inspecting the neighbor list."""
        i, j, dr, r = self._half_neighbors(struct)
        return (np.concatenate((i, j)), np.concatenate((j, i)),
                np.concatenate((dr, -dr)), np.tile(r, 2))

    def compute(self, struct, compute_forces=True, compute_stress=True):
        return self._evaluate(struct, compute_forces, compute_stress)

    def atomic_energy_virial(self, struct):
        """Return site embedding plus half-pair energy and virial in eV."""
        return self._evaluate(struct, True, False, atomic=True)

    def atomic_heat_terms(self, struct):
        """Return site energies and Hardy tensors in eV for energy transport."""
        return self._evaluate(struct, True, False, atomic="heat")

    def _evaluate(self, struct, compute_forces, compute_stress, atomic=False):
        try:
            types = np.array([self._element_index[e] for e in struct.elements], dtype=int)
        except KeyError as exc:
            raise ValueError(f"[EAM] Element {exc.args[0]} missing from potential table") from exc

        stress_requested = compute_stress and any(struct.pbc)
        if stress_requested and struct.volume == 0.:
            raise ValueError("[EAM] Stress requires a nonzero cell volume")
        derivatives = compute_forces or stress_requested
        i, j, dr, r = self._half_neighbors(struct)
        a, b = types[i], types[j]
        fs = self.pair_style == "eam/fs"
        forward = (a,b) if fs else (b,)
        reverse = (b,a) if fs else (a,)

        def sample(table, lookup):
            if derivatives:
                return table._value_derivative(lookup, r)
            return table.evaluate(lookup, r), None

        # For FS the density depends on both receiver and source species.
        fij, dfij = sample(self._density, forward)
        fji, dfji = (fij, dfij) if np.array_equal(a, b) else sample(self._density, reverse)
        n = len(types)
        rho = _site_sum(i, fij, minlength=n) + _site_sum(j, fji, minlength=n)
        pair, dpair = sample(self._pair, (a,b))
        pair_energy = pair / r
        above = rho > self._rhomax
        if derivatives or np.any(above):
            embedding, fp = self._embedding._value_derivative((types,), rho)
        else:
            embedding = self._embedding.evaluate((types,), rho)
        energy = float(embedding.sum() + pair_energy.sum())
        if np.any(above):
            energy += float(fp[above] @ (rho[above] - self._rhomax))
            if not self._warned_density:
                warnings.warn("[EAM] Density exceeds the table; extrapolating embedding energy",
                              RuntimeWarning, stacklevel=2)
                self._warned_density = True
        if not (compute_forces or stress_requested):
            return energy, None, None

        radial = (dpair - pair_energy) / r + fp[i]*dfij + fp[j]*dfji
        contribution = (radial/r)[:, None]*dr
        if atomic:
            from ..capabilities import atomic_terms

            site, virial = atomic_terms(n, i, j, pair_energy, -dr, contribution)
            if atomic == "heat":
                # v_i multiplies dU_j/dr_i, not the mean embedding derivative.
                # Transfer the antisymmetric difference between sites. The
                # configurational sum -V sigma is unchanged, even for images.
                delta = .5 * (fp[i]*dfij - fp[j]*dfji) / r
                transfer = delta[:, None, None] * dr[:, :, None] * dr[:, None, :]
                np.add.at(virial, i, transfer)
                np.add.at(virial, j, -transfer)
            site += embedding
            site[above] += fp[above] * (rho[above] - self._rhomax)
            return site, virial
        forces = None
        if compute_forces:
            forces = np.column_stack([
                _site_sum(i, component, minlength=n) - _site_sum(j, component, minlength=n)
                for component in contribution.T
            ])
        stress = None
        if stress_requested:
            stress = (dr.T @ contribution) / struct.volume
            stress = 0.5*(stress + stress.T)
        return energy, forces, stress
