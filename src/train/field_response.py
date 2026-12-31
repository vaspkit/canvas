"""Zero-field Cartesian tensor labels and balanced MACE-Field losses."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import gcd

import numpy as np
import torch

from canvas.core.structure import Structure
from canvas.potentials.mlip.graph import atomic_graph
from canvas.potentials.mlip.mace_field import EPSILON_0

PARAMETERS = {
    "e0": "piezo",
    "born": "born",
    "dielectric": "dielectric",
    "trend": "trend",
    "replay": "replay",
}


@dataclass
class TensorLabel:
    """Observed entries of one reference-cell response, in row-major order."""

    group: str
    frame: int
    material: str
    kind: str
    cell: Structure
    mask: np.ndarray
    target: np.ndarray
    head: str = ""


def material_key(cell, info):
    """Group equivalent stoichiometries unless a material ID is supplied."""
    if "material_id" in info:
        key = str(info["material_id"]).strip()
        if not key:
            raise ValueError("Empty material_id")
        return key
    counts = Counter(cell.elements)
    divisor = gcd(*counts.values())
    return "".join(f"{s}{n // divisor}" for s, n in sorted(counts.items()))


def tensor_labels(frame, cell, group, index, material, where):
    """Read Z*[atom, polarization, displacement] and relative epsilon infinity."""
    info, props = frame["info"], frame["properties"]
    if "born_e" in props and "born_e" in info:
        raise ValueError(f"Duplicate born_e targets in {where}")
    if "epsilon_inf" in props:
        raise ValueError(f"epsilon_inf belongs in the frame header in {where}")
    for name, kind, size in (
        ("born_e", "born", 9 * len(cell.elements)),
        ("epsilon_inf", "dielectric", 9),
    ):
        if name not in info and name not in props:
            continue
        if not all(cell.pbc):
            raise ValueError(f"{name} training requires a 3D periodic cell in {where}")
        raw = props[name] if name in props else info[name]
        tokens = raw.split() if isinstance(raw, str) else np.asarray(raw).ravel()
        mask = np.array([str(t) != "*" for t in tokens], dtype=bool)
        if len(tokens) != size or not mask.any():
            raise ValueError(f"Expected {size} entries with observed {name} in {where}")
        values = np.array([float(t) for t in tokens if str(t) != "*"])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name} in {where}")
        yield TensorLabel(group, index, material, kind, cell, mask, values)


def tensor_predictions(model, head, items, training):
    """Differentiate graph dipoles, retaining mixed derivatives for backprop.

    M = -dH/dE in e angstrom. Rows are Cartesian dipole components.
    Independent fields and disjoint graphs make summed row derivatives local.
    """
    cells = {id(r.cell): r.cell for r in items}
    index = {key: i for i, key in enumerate(cells)}
    graph = atomic_graph(list(cells.values()), model, head)
    xyz = graph["positions"]
    field = xyz.new_zeros((len(cells), 3), requires_grad=True)
    graph["electric_field"] = field[graph["batch"]]
    energy = model(graph, training=training, compute_force=False, compute_stress=False)
    dipole = -torch.autograd.grad(energy["energy"].sum(), field, create_graph=True)[0]
    kinds = {r.kind for r in items}
    inputs = {k: v for k, v in (("born", xyz), ("dielectric", field)) if k in kinds}
    rows = [
        torch.autograd.grad(
            dipole[:, axis].sum(),
            tuple(inputs.values()),
            retain_graph=training or axis < 2,
            create_graph=training,
        )
        for axis in range(3)
    ]
    tensors = {k: torch.stack(col, dim=1) for k, col in zip(inputs, zip(*rows))}
    if "dielectric" in tensors:
        volume = field.new_tensor([c.volume for c in cells.values()])[:, None, None]
        identity = torch.eye(3, device=field.device, dtype=field.dtype)
        tensors["dielectric"] = identity + tensors["dielectric"] / (volume * EPSILON_0)
    if "born" in tensors:
        sizes = [len(c.elements) for c in cells.values()]
        tensors["born"] = torch.split(tensors["born"], sizes)
    result = []
    for item in items:
        value = tensors[item.kind][index[id(item.cell)]].reshape(-1)
        result.append(value[torch.as_tensor(item.mask, device=value.device)])
    return result


def _groups(data):
    """Count observed scalar entries per material and observable."""
    counts = defaultdict(Counter)
    for item in data:
        counts[item.material][item.kind] += item.target.size
    return counts


def balance(splits, params, *, force_balanced=False):
    """Build global coefficients for the dimensionless loss on each split.

    Average over materials, then over present properties with relative weights,
    then over their measured entries. Scales are fitted only on the train set.
    """
    train, valid = splits
    kinds = {r.kind for r in train}
    valid_kinds = {r.kind for r in valid}
    if not kinds and not valid_kinds:
        raise ValueError("Enable at least one labelled response with a positive weight")
    if kinds != valid_kinds:
        names = {
            "e0": "e0_*",
            "born": "born_e",
            "dielectric": "epsilon_inf",
            "trend": "background_strain pairs",
            "replay": "REF_forces",
        }
        missing = [
            f"{names[k]} in {'validation' if k in kinds else 'training'}"
            for k in sorted(kinds ^ valid_kinds)
        ]
        raise ValueError(
            "Training and validation need the same active properties. "
            f"Supply {', '.join(missing)} or disable the corresponding weight"
        )
    for key, prefix in PARAMETERS.items():
        if key not in kinds and (
            params.get(prefix + "_weight", 0) > 0 or prefix + "_scale" in params
        ):
            raise ValueError(f"No active labels for {prefix}")
    if (
        not force_balanced
        and kinds == {"e0"}
        and "piezo_weight" not in params
        and "piezo_scale" not in params
    ):
        return None
    weights = {k: params.get(PARAMETERS[k] + "_weight", 1.0) for k in sorted(kinds)}
    counts = _groups(train)
    scales = {}
    for k in weights:
        sums = defaultdict(float)
        for r in train:
            if r.kind == k:
                sums[r.material] += float(r.target @ r.target) / counts[r.material][k]
        rms = float(np.sqrt(np.mean(list(sums.values()))))
        scale = params.get(PARAMETERS[k] + "_scale", rms or 1.0)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid scale for {k}")
        scales[k] = scale
    coefficients = {}
    for data in splits:
        groups = _groups(data)
        for r in data:
            quantities = groups[r.material]
            total = sum(weights[k] for k in quantities)
            scale = scales[r.kind]
            denominator = scale * scale
            if not 0 < denominator < np.inf:
                raise ValueError(f"Unrepresentable squared scale for {r.kind}")
            factor = (
                weights[r.kind] / total / len(groups) / quantities[r.kind] / denominator
            )
            if not 0 < factor < np.inf:
                raise ValueError(f"Invalid loss coefficient for {r.kind}")
            coefficients[id(r)] = factor
    return FieldLoss(weights, scales, coefficients)


@dataclass
class FieldLoss:
    """Per-entry factors and per-property physical RMSE curves."""

    weights: dict
    scales: dict
    factors: dict

    def coefficients(self, data):
        """Return coefficient vector in prediction order."""
        return np.repeat(
            [self.factors[id(r)] for r in data], [r.target.size for r in data]
        )

    def masks(self, data):
        """Map the flattened predictions back to each physical property."""
        tags = np.repeat([r.kind for r in data], [r.target.size for r in data])
        return {kind: tags == kind for kind in self.weights}
