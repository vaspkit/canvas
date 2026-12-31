"""HyFF (Hyra Foundation Force Field) energy, force and stress evaluation.

Loads an explicit local HyFF checkpoint through the optional ``hyff`` Python
package. Isolated structures (all open axes) use the isolated evaluation path;
fully periodic cells use the stress-capable path. Mixed periodicity is rejected
because the HyFF API accepts either a 3x3 cell or no cell.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.potentials.precision import resolve_dtype


def validate_options(device, dtype="auto", head=None):
    """HyFF chooses precision internally and has no model-head selector."""
    name = str(device).strip().lower()
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", name):
        raise ValueError(f"[HyFFPotential] Unsupported compute_device: {device!r}")
    if resolve_dtype(dtype) != "auto":
        raise ValueError("HyFF fixes its own inference precision; tensor_dtype must be auto")
    if head not in (None, "", "auto"):
        raise ValueError("HyFF does not support dataset_type")
    return name


def _architecture(path):
    """Track the optional sibling architecture as part of the loaded model."""
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.is_file():
        return None
    return {"path": str(sidecar), "sha256": BasePotential._model_file_digest(sidecar)}



class HyFFPotential(BasePotential):
    """Evaluate a trusted local HyFF checkpoint on CANVAS structures."""

    implemented_properties = ("energy", "forces", "stress")

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        # Fail before importing hyff/Torch when no explicit local checkpoint exists.
        self.model_path = self.require_potential_file(model_path, owner="HyFFPotential")
        if self.model_path.suffix != ".safetensors":
            raise ValueError("HyFF requires a local .safetensors checkpoint")
        if not self.model_path.stat().st_size:
            raise ValueError(f"Empty HyFF checkpoint: {self.model_path}")
        self.device = validate_options(
            device, kwargs.pop("tensor_dtype", "auto"), kwargs.pop("dataset_type", None)
        )
        validate_options(device, kwargs.pop("dtype", "auto"), kwargs.pop("head", None))
        super().__init__(
            model_path=str(self.model_path), device=self.device, **kwargs
        )
        try:
            import hyff
        except ImportError as exc:
            raise ImportError(
                "[HyFFPotential] The optional 'hyff' package is required. "
                "Install it in the interpreter that runs CANVAS.\n"
                f"Original Error: {exc}"
            ) from exc
        self.package_version = str(getattr(hyff, "__version__", "unknown"))
        self.architecture = _architecture(self.model_path)
        with self._model_file_load(self.model_path) as path:
            try:
                self._model = hyff.load(weights=str(path), device=self.device)
            except Exception as exc:
                raise RuntimeError(
                    f"[HyFFPotential] Failed to load HyFF checkpoint '{path}': {exc}"
                ) from exc
        if _architecture(self.model_path) != self.architecture:
            raise ValueError("HyFF architecture changed while the model was loading")
        # A NumPy float64 result does not imply double-precision inference.
        self.dtype = "unknown"
        network = getattr(getattr(self._model, "_potential", None), "model", None)
        if hasattr(network, "parameters"):
            types = {str(p.dtype).split(".")[-1] for p in network.parameters()}
            if types:
                self.dtype = next(iter(types)) if len(types) == 1 else "mixed"
        self.cutoff = getattr(self._model, "cutoff", None)
        self.checkpoint_fingerprint = (
            f"hyff:{self.package_version}:{self._checkpoint_model_file()['sha256']}"
        )
        if self.architecture:
            self.checkpoint_fingerprint += ":" + self.architecture["sha256"]

    def verify_files(self):
        """Reject stale weights or architecture before worker reload or reuse."""
        identity = self._checkpoint_model_file()
        if self._model_file_digest(self.model_path) != identity["sha256"]:
            raise ValueError("HyFF checkpoint changed after loading. Reload the model.")
        if _architecture(self.model_path) != self.architecture:
            raise ValueError("HyFF architecture changed after loading. Reload the model.")
        return identity

    @staticmethod
    def validate_structure(struct):
        """HyFF has a single all-or-none cell argument for periodicity."""
        if "Vac" in struct.elements:
            raise ValueError("Pass physical atoms, not vacancy occupancies, to HyFF")
        if any(struct.pbc) and not all(struct.pbc):
            raise ValueError(
                "HyFFPotential requires an isolated (all open) or fully periodic "
                f"cell, received pbc={tuple(bool(flag) for flag in struct.pbc)}"
            )

    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return energy in eV, forces in eV/Å and stress in eV/Å³."""
        self.validate_structure(struct)
        periodic = all(struct.pbc)
        positions = np.asarray(struct.cartesian_coords, dtype=np.float64)
        numbers = np.asarray(struct.atomic_numbers, dtype=np.int64)
        if periodic and compute_stress:
            energy, forces, stress = self._model.energy_forces_stress(
                positions,
                numbers,
                np.asarray(struct.lattice, dtype=np.float64),
                charge=0.0,
                multiplicity=1,
                voigt=False,
            )
            # Rows of H are lattice vectors in Å. At fixed fractional coordinates
            # sigma = (1/V) dE/d(strain) is tensile-positive in eV/Å³.
            stress = np.asarray(stress, dtype=np.float64)
            if stress.shape != (3, 3) or not np.isfinite(stress).all():
                raise ValueError("Expected a finite (3, 3) HyFF stress tensor")
            stress = 0.5 * (stress + stress.T)
        else:
            cell = np.asarray(struct.lattice, dtype=np.float64) if periodic else None
            energy, forces = self._model.energy_forces(
                positions, numbers, cell=cell, charge=0.0, multiplicity=1
            )
            stress = None
        # F[i, a] = -dE/dx[i, a] in eV/Å, in the input atom order.
        forces = np.asarray(forces, dtype=np.float64)
        if forces.shape != positions.shape or not np.isfinite(forces).all():
            raise ValueError("Expected finite (N, 3) HyFF forces")
        if not np.isfinite(float(energy)):
            raise ValueError("Expected a finite HyFF energy")
        return (
            float(energy),
            forces if compute_forces else None,
            stress if compute_stress else None,
        )


__all__ = ["HyFFPotential"]
