"""Optional ML evaluators backed by explicit, local model checkpoints."""

from contextlib import contextmanager
from importlib.metadata import version

import numpy as np

from ..base import BasePotential

PACKAGES = {
    "sevennet": "sevenn",
    "chgnet": "chgnet",
    "mattersim": "mattersim",
    "orb": "orb-models",
    "deepmd": "deepmd-kit",
    "nep": "torch",
}
ML_TYPES = tuple(PACKAGES)
# Inference-only adapters must not register themselves as fine-tuning backends.
INFERENCE_TYPES = (*ML_TYPES, "hyff")


@contextmanager
def _orb_precision():
    """Restore Torch defaults changed by the ORB loader and featurizer."""
    import torch

    dtype = torch.get_default_dtype()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("high")
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_float32_matmul_precision(precision)


def from_parameters(params):
    """Use the public potential factory for every calculation entry point."""
    from .. import get_potential

    path = params.get(
        "potential_file", params.get("potential_path", params.get("model_path"))
    )
    return get_potential(
        params["potential_type"],
        model_path=path,
        device=params.get("compute_device", "cpu"),
        dataset_type=params.get("dataset_type"),
        tensor_dtype=params.get("tensor_dtype", params.get("dtype", "auto")),
    )


class MLCalculatorPotential(BasePotential):
    """Evaluate periodic cells using the configured model precision."""

    def __init__(self, kind, model_path=None, device="cpu", dataset_type=None):
        super().__init__(potential_type=kind, dataset_type=dataset_type)
        if kind != "nep" and device != "cpu":
            raise ValueError(f"{kind} currently requires compute_device=cpu")
        self.kind = kind
        self.force_source = "direct" if kind == "orb" else "energy_gradient"
        self.device = device
        self.dataset_type = dataset_type
        self.model_path = self.require_potential_file(model_path, owner=kind)
        with self._model_file_load(self.model_path) as path:
            if not path.stat().st_size:
                raise ValueError(f"Empty {kind} checkpoint: {path}")
            try:
                from .native_ml import CHGNet, DeepMD, MatterSim, SevenNet

                if dataset_type and kind not in ("sevennet", "deepmd"):
                    raise ValueError(f"{kind} does not accept dataset_type")
                loaders = {
                    "deepmd": DeepMD,
                    "sevennet": SevenNet,
                    "chgnet": CHGNet,
                    "mattersim": MatterSim,
                }
                self._compat_calc = None
                self._native = (
                    loaders[kind](str(path), dataset_type) if kind in loaders else None
                )
                if kind == "nep":
                    from .nep import NEP

                    self._native = NEP(path).to_device(device).eval()
                if kind == "orb":
                    from canvas.potentials.mlip.networks.orb_models.forcefield import pretrained

                    from .native_ml import OrbV2

                    with _orb_precision():
                        result = pretrained.orb_d3_xs_v2(
                            weights_path=str(path), device="cpu", compile=False
                        )
                        if isinstance(result, tuple):
                            raise ValueError("Use the direct ORB v2 architecture")
                        self._native = OrbV2(result)
                backend = self._native
            except ImportError as exc:
                raise ImportError(
                    f"{kind} network dependency missing: {exc}"
                ) from exc
        self.package_version = {
            "sevennet": "0.13.0", "chgnet": "0.4.2",
            "mattersim": "1.2.5", "orb": "0.5.5",
        }.get(kind) or version(PACKAGES[kind])
        self.dtype = str(getattr(backend, "dtype", "backend")).split(".")[-1]
        self.cutoff = getattr(backend, "cutoff", None)
        self.elements = getattr(backend, "elements", None)
        model = getattr(backend, "model", None)
        if hasattr(model, "parameters"):
            param = next(model.parameters(), None)
            if param is not None:
                self.dtype = str(param.dtype).split(".")[-1]
                if param.device.type != device:
                    raise ValueError(f"Expected {device} weights, found {param.device}")

    @property
    def calc(self):
        """Expose the loaded native backend without creating a second calculator."""
        return self._native

    implemented_properties = ("energy", "forces", "stress")

    @property
    def checkpoint_fingerprint(self):
        """Include the evaluator and selected model head in restart identity."""
        digest = self._checkpoint_model_file()["sha256"]
        return (f"{self.kind}:{self.package_version}:{self.dataset_type!r}:"
                f"{self.dtype}:{digest}")

    def validate_structure(self, struct):
        """Prevent accidental three-dimensional wrapping of a slab or cluster."""
        if not all(struct.pbc):
            raise ValueError(f"{self.kind} currently requires 3D periodicity")
        if self.elements is not None:
            missing = set(struct.elements) - self.elements
            if missing:
                raise ValueError(f"{self.kind} missing elements: {sorted(missing)}")

    @property
    def native_batch(self):
        return callable(getattr(self._native, "evaluate_batch", None))

    def compute_batch_forces(self, structures):
        return [item[1] for item in self.compute_batch(structures, True, False)]

    def compute_batch(self, structures, compute_forces=True, compute_stress=True):
        """Validate every frame before a native batch or ordered fallback."""
        cells = list(structures)
        if not cells:
            return []
        for cell in cells:
            self.validate_structure(cell)
        if not self.native_batch:
            return super().compute_batch(cells, compute_forces, compute_stress)
        results = self._native.evaluate_batch(cells, compute_stress)
        if len(results) != len(cells):
            raise ValueError("Backend returned an incomplete batch")
        return [
            self._checked(cell, *values, compute_forces, compute_stress)
            for cell, values in zip(cells, results)
        ]

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return total eV, eV/Å and tensile-positive eV/Å³ in atom order."""
        self.validate_structure(struct)
        if self.kind == "orb":
            with _orb_precision():
                energy, forces, stress = self._native.evaluate(struct)
        else:
            energy, forces, stress = self._native.evaluate(struct)
        return self._checked(struct, energy, forces, stress, compute_forces, compute_stress)

    def _checked(self, struct, energy, forces, stress, compute_forces, compute_stress):
        if (compute_forces and forces is None) or (compute_stress and stress is None):
            raise ValueError(f"{self.kind} omitted a requested property")
        energy = float(energy)
        if not compute_forces:
            forces = None
        if not compute_stress:
            stress = None
        if not np.isfinite(energy):
            raise ValueError(f"{self.kind} returned non-finite energy")
        for name, values, shape in (
            ("forces", forces, (len(struct), 3)),
            ("stress", stress, (3, 3)),
        ):
            if values is not None and (
                values.shape != shape or not np.isfinite(values).all()
            ):
                raise ValueError(f"{self.kind} returned invalid {name}")
        return energy, forces, stress
