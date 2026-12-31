"""Native periodic electric enthalpy and Cartesian electric response."""

from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace

import numpy as np

from canvas.potentials.base import BasePotential
from canvas.potentials.precision import resolve_dtype

# Vacuum permittivity in e/(V Å).
EPSILON_0 = 8.8541878128e-12 / 1.602176634e-19 / 1e10


def field_vector(value):
    """Validate a uniform Cartesian field in V/Angstrom."""
    if isinstance(value, (list, tuple)) and any(
        isinstance(x, (bool, np.bool_)) for x in value
    ):
        raise ValueError("electric_field cannot contain booleans")
    field = np.asarray(value)
    if (
        field.shape != (3,)
        or field.dtype.kind not in "iuf"
        or not np.isfinite(field).all()
    ):
        raise ValueError("electric_field must contain three finite numbers in V/A")
    return field.astype(float)


class MACEFieldPotential(BasePotential):
    """Evaluate trusted MACE-Field checkpoints using the local MACE network."""

    def __init__(
        self,
        model_path=None,
        device="cpu",
        dtype="float64",
        dataset_type=None,
        electric_field=(0.0, 0.0, 0.0),
    ):
        self.model_path = self.require_potential_file(model_path, owner="MACEField")
        self.device = device
        self.dtype = resolve_dtype(dtype, "float64")
        self.electric_field = tuple(field_vector(electric_field).tolist())
        import torch

        from .mace_loader import load_model, precision

        dtype = getattr(torch, self.dtype)
        with self._model_file_load(self.model_path) as path, precision(dtype):
            network = load_model(path)
            if not hasattr(network, "field_feats") or not hasattr(
                network, "field_linear"
            ):
                raise ValueError("Expected an electric-field MACE checkpoint")

            # Reloaded ScriptModule lists lack Python's len(). Each interaction
            # except the last must have both halves of the field coupling.
            def layer_count(layers):
                if isinstance(layers, torch.jit.ScriptModule):
                    return len(list(layers.children()))
                return len(layers)

            count = layer_count(network.interactions) - 1
            if (
                layer_count(network.field_feats) != count
                or layer_count(network.field_linear) != count
            ):
                raise ValueError("Incompatible field coupling layers")
            network.to(device=device, dtype=dtype).eval()
            # Freeze weights only. The field and positions need input gradients.
            for parameter in network.parameters():
                parameter.requires_grad_(False)
        heads = list(network.heads)
        if dataset_type is None:
            dataset_type = (
                heads[0]
                if len(heads) == 1
                else next((name for name in heads if name.lower() == "default"), None)
            )
        if dataset_type not in heads:
            raise ValueError(
                f"Unknown field head {dataset_type!r}. Choose from {heads}"
            )
        self.dataset_type = dataset_type
        self._calculator = SimpleNamespace(
            models=[network],
            head=dataset_type,
            available_heads=heads,
            z_table=SimpleNamespace(zs=network.atomic_numbers.tolist()),
            r_max=float(network.r_max),
        )
        self.calculator_kwargs = {"electric_field": self.electric_field}
        super().__init__(
            model_path=str(self.model_path),
            device=device,
            dtype=self.dtype,
            dataset_type=self.dataset_type,
            electric_field=self.electric_field,
        )

    def with_field(self, field):
        """Share frozen weights while keeping each bias and cache identity local."""
        view = copy(self)
        view.electric_field = tuple(field_vector(field).tolist())
        view.calculator_kwargs = dict(
            self.calculator_kwargs, electric_field=view.electric_field
        )
        view.config = dict(self.config, electric_field=view.electric_field)
        return view

    def _evaluate(self, struct, field, forces, stress, response, tensors):
        import torch

        from .graph import atomic_graph
        from .mace_loader import precision

        if not any(struct.pbc) or not np.isfinite(struct.volume) or struct.volume <= 0:
            raise ValueError("MACE-Field requires a finite 1D, 2D or 3D periodic cell")
        calc = self._calculator
        model = calc.models[0]
        index = calc.available_heads.index(self.dataset_type)
        # After warm-up, TorchScript can reuse a profiled backward graph with
        # incompatible shapes when the atom/edge counts change. Keep the full
        # scripted forward and field derivatives on the generic execution plan.
        field_gradients = response and isinstance(model, torch.jit.ScriptModule)
        execution = (
            torch.jit.optimized_execution(False) if field_gradients else nullcontext()
        )
        with precision(getattr(torch, self.dtype)), torch.enable_grad(), execution:
            graph = atomic_graph([struct], model, index)
            xyz = graph["positions"]
            external = xyz.new_tensor(field_vector(field), requires_grad=response)
            graph["electric_field"] = external
            output = model(
                graph,
                training=False,
                compute_force=forces or stress,
                compute_stress=stress,
            )
            energy = output["energy"].sum()
            result = {"energy_ev": energy}
            if forces:
                result["forces"] = output["forces"]
            if stress:
                result["stress"] = output["stress"].reshape(3, 3)
            if response:
                dipole = -torch.autograd.grad(energy, external, create_graph=tensors)[0]
                if all(struct.pbc):
                    result["polarization_e_a2"] = dipole / struct.volume
                else:
                    result["dipole_e_a"] = dipole
                if tensors:
                    # Rows correspond to dipole components, columns to x, y, z.
                    rows = [
                        torch.autograd.grad(
                            dipole[i], (xyz, external), retain_graph=i < 2
                        )
                        for i in range(3)
                    ]
                    result["born_e"] = torch.stack([row[0] for row in rows], dim=1)
                    alpha = torch.stack([row[1] for row in rows])
                    if all(struct.pbc):
                        eye = torch.eye(3, device=xyz.device)
                        result["dielectric"] = eye + alpha / (struct.volume * EPSILON_0)
                    else:
                        result["polarizability_e_a2_v"] = alpha
            result = {k: v.detach().cpu().double().numpy() for k, v in result.items()}
        result["energy_ev"] = float(result["energy_ev"])
        if any(not np.isfinite(v).all() for v in result.values()):
            raise ValueError("Nonfinite MACE-Field response")
        return result

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return electric enthalpy, Cartesian forces and tensile-positive stress."""
        r = self._evaluate(
            struct, self.electric_field, compute_forces, compute_stress, False, False
        )
        return r["energy_ev"], r.get("forces"), r.get("stress")

    def electric_response(self, struct, *, tensors=True):
        """Return bulk P and permittivity or open-cell dipole and polarizability."""
        return self._evaluate(struct, self.electric_field, False, False, True, tensors)

    def at_field(self, struct, field, *, response=False):
        """Probe one field without changing the model or its configured field."""
        return self._evaluate(struct, field, not response, False, response, False)
