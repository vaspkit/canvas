"""Native MACE energy, Cartesian force and input-volume stress evaluation."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential


class MACEPotential(BasePotential):
    """Evaluate a trusted local MACE energy checkpoint."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        dtype: str = "float64",
        dataset_type: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        # Fail before importing torch/MACE or allocating a backend calculator.
        self.model_path = self.require_potential_file(model_path, owner="MACEPotential")
        from ..precision import resolve_dtype

        dtype = resolve_dtype(kwargs.pop("tensor_dtype", dtype), "float64")
        if str(device).lower() == "mps" and dtype == "float64":
            raise ValueError("MPS requires tensor_dtype=float32")
        reserved = {"model_paths", "models"}.intersection(kwargs)
        if reserved:
            raise ValueError(
                f"[MACEPotential] Backend model overrides are not supported: {sorted(reserved)}. "
                "Specify the local checkpoint through model_path."
            )
        super().__init__(
            model_path=str(self.model_path),
            device=device,
            dtype=dtype,
            dataset_type=dataset_type,
            **kwargs,
        )
        self.device = str(device).lower()
        self.dtype = str(dtype).lower()
        self.calculator_kwargs = dict(kwargs)

        # Canonicalize dataset_type with fallback to legacy alias keys
        legacy_heads = [
            self.calculator_kwargs.pop(key, None)
            for key in ("head", "model_head", "target_dataset")
        ]
        selected_head = dataset_type or next(
            (value for value in legacy_heads if value), None
        )
        self.dataset_type: Optional[str] = (
            str(selected_head).strip() if selected_head is not None else None
        )
        if self.dataset_type and self.dataset_type.lower() in ("none", "null"):
            self.dataset_type = None

        self._calculator = None
        with self._model_file_load(self.model_path):
            self._init_calculator()
        from ..workers import _mace_state

        self._worker_state = _mace_state(self)

    def _init_calculator(self) -> None:
        """Resolve model precision and head once, before any graph is built."""
        import torch

        from .mace_loader import load_model, precision

        opts = self.calculator_kwargs.copy()
        energy = float(opts.pop("energy_units_to_eV", 1))
        length = float(opts.pop("length_units_to_A", 1))
        if min(energy, length) <= 0 or not np.isfinite([energy, length]).all():
            raise ValueError("Unit factors must be finite and positive")
        if opts.pop("model_type", "MACE") != "MACE" or opts:
            raise ValueError(
                f"Only native energy models are supported. Options: {sorted(opts)}"
            )
        if self.dtype not in ("float32", "float64"):
            raise ValueError("Expected float32 or float64")
        with precision(getattr(torch, self.dtype)):
            model = load_model(self.model_path)
        if hasattr(model, "field_feats"):
            raise ValueError("Use potential_type=mace_field with a field checkpoint")
        weight_types = {
            str(x.dtype).split(".")[-1]
            for x in model.parameters() if x.is_floating_point()
        }
        self.checkpoint_dtype = (
            next(iter(weight_types)) if len(weight_types) == 1
            else "mixed" if weight_types else "unknown"
        )
        model.to(device=self.device, dtype=getattr(torch, self.dtype)).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        heads = list(getattr(model, "heads", ["Default"]))
        priority = [
            "default",
            "omat_pbe",
            "mp_pbe_refit_add",
            "matpes_r2scan",
            "oc20_usemppbe",
            "omol",
            "spice_wb97m",
        ]
        choices = {h.lower(): h for h in heads}
        head = (
            self.dataset_type
            or getattr(model, "canvas_head", None)
            or next((choices[h] for h in priority if h in choices), heads[0])
        )
        if head.lower() == "default":
            head = choices.get("default", head)
        if head not in heads:
            raise ValueError(f"Unknown MACE head {head!r}. Available heads: {heads}")
        self._calculator = types.SimpleNamespace(
            models=[model],
            head=head,
            available_heads=heads,
            device=self.device,
            default_dtype=self.dtype,
            r_max=float(model.r_max),
            z_table=types.SimpleNamespace(zs=model.atomic_numbers.tolist()),
            energy_units_to_eV=energy,
            length_units_to_A=length,
            native_graph=True,
            model_type="MACE",
            use_compile=False,
        )

    def atomic_energy_virial(self, structure):
        """Site energies and unsymmetrized Hardy heat tensors, both in eV."""
        from .mace_heat import atomic_energy_virial

        return atomic_energy_virial(self, structure)

    def validate_batch_forces(self) -> None:
        """Require an available checkpoint before displacement sampling."""
        self.require_potential_file(self.model_path, owner="MACEPotential")

    def _predict(self, structures, forces, stress):
        import torch

        from ._fused import _inference
        from .graph import _InferenceCache, _inference_graphs
        from .mace_loader import precision

        calc = self._calculator
        model = calc.models[0]
        head = calc.available_heads.index(calc.head)
        groups = []

        def values(output, key, power):
            raw = output[key].detach().cpu().double().numpy()
            return raw * calc.energy_units_to_eV / calc.length_units_to_A**power

        with precision(getattr(torch, self.dtype)), torch.enable_grad():
            if not hasattr(calc, "_graph_cache"):
                calc._graph_cache = _InferenceCache()
            # Inference-mode tensors lack version counters. Never retain
            # them for a subsequent differentiable call.
            cache = None if torch.is_inference_mode_enabled() else calc._graph_cache
            for graph in _inference_graphs(structures, model, head, cache):
                with _inference(model, cache):
                    output = model(
                        graph,
                        training=False,
                        compute_force=bool(forces or stress),
                        compute_stress=bool(stress),
                    )

                # Detach and copy before advancing, so no activation graph
                # survives to the next forward. Concatenation follows frame
                # order for eV and eV/Å³, and node order for eV/Å.
                groups.append((
                    values(output, "energy", 0),
                    values(output, "forces", 1) if forces else None,
                    values(output, "stress", 3) if stress else None,
                ))
                del output, graph
        if len(groups) == 1:
            return groups[0]
        return tuple(
            np.concatenate(parts) if parts[0] is not None else None
            for parts in zip(*groups)
        )

    native_batch = True

    def compute_batch(self, structures, compute_forces=True, compute_stress=True):
        """Evaluate disconnected graphs with the input volume of each frame."""
        cells = list(structures)
        if not cells:
            return []
        self.validate_batch_forces()
        periodic = [cell.is_crystal and any(cell.pbc) for cell in cells]
        if compute_stress and any(periodic) and not all(periodic):
            return super().compute_batch(cells, compute_forces, compute_stress)
        want = compute_stress and all(periodic)
        energies, forces, stress = self._predict(cells, compute_forces, want)
        blocks = (
            np.split(forces, np.cumsum([len(cell) for cell in cells])[:-1])
            if compute_forces else [None] * len(cells)
        )
        return [
            (float(energies[i]), blocks[i], stress[i] if want else None)
            for i in range(len(cells))
        ]

    def compute_batch_forces(self, structures: List[Structure]) -> List[np.ndarray]:
        """Split one batched force evaluation in input order."""
        self.validate_batch_forces()
        if not structures:
            return []
        forces = self._predict(structures, True, False)[1]
        return np.split(forces, np.cumsum([s.num_atoms for s in structures])[:-1])

    def _compute_force_only(self, structure):
        return self.compute_batch_forces([structure])[0]

    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return energy in eV, forces in eV/Å and stress in eV/Å³."""
        self.validate_batch_forces()
        want = compute_stress and struct.is_crystal and any(struct.pbc)
        e, f, s = self._predict([struct], compute_forces, want)
        return float(e[0]), f, s[0] if want else None
