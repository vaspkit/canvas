"""HyFF (Hyra Foundation Force Field) energy, force and stress evaluation.

Loads an explicit local HyFF checkpoint through the optional ``hyff`` Python
package. Isolated structures (all open axes) use the isolated evaluation path;
fully periodic cells use the stress-capable path. Mixed periodicity is rejected
because the HyFF API accepts either a 3x3 cell or no cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential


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
        resolved_device = str(device).strip().lower()
        if resolved_device.split(":", 1)[0] not in ("cpu", "cuda"):
            raise ValueError(
                f"[HyFFPotential] Unsupported compute_device: {device!r}"
            )
        self.device = resolved_device
        super().__init__(
            model_path=str(self.model_path), device=resolved_device, **kwargs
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
        with self._model_file_load(self.model_path) as path:
            if not path.stat().st_size:
                raise ValueError(f"Empty HyFF checkpoint: {path}")
            try:
                self._model = hyff.load(weights=str(path), device=resolved_device)
            except Exception as exc:
                raise RuntimeError(
                    f"[HyFFPotential] Failed to load HyFF checkpoint '{path}': {exc}"
                ) from exc
        self.checkpoint_fingerprint = (
            f"hyff:{self.package_version}:"
            f"{self._checkpoint_model_file()['sha256']}"
        )
        self.dtype = "unknown"

    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return energy in eV, forces in eV/Å and stress in eV/Å³."""
        if "Vac" in struct.elements:
            raise ValueError("Pass physical atoms, not vacancy occupancies, to HyFF")
        flags = np.asarray(struct.pbc, dtype=bool)
        if bool(flags.any()) and not bool(flags.all()):
            raise ValueError(
                "HyFFPotential requires an isolated (all open) or fully periodic "
                f"cell, received pbc={tuple(bool(flag) for flag in flags)}"
            )
        periodic = bool(flags.all())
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
            stress = np.asarray(stress, dtype=np.float64).reshape(3, 3)
            stress = 0.5 * (stress + stress.T)
        else:
            cell = np.asarray(struct.lattice, dtype=np.float64) if periodic else None
            energy, forces = self._model.energy_forces(
                positions, numbers, cell=cell, charge=0.0, multiplicity=1
            )
            stress = None
        forces = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
        return (
            float(energy),
            forces if compute_forces else None,
            stress if compute_stress else None,
        )


__all__ = ["HyFFPotential"]
