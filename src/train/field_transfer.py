"""Strain series, native MACE-Field heads and zero-field force replay."""

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from canvas.potentials.mlip.graph import atomic_graph

from .field_response import FieldLoss, PARAMETERS, balance

if TYPE_CHECKING:
    from .mace_field import Column


@dataclass
class Trend:
    """Adjacent secant of the same observed proper piezoelectric entries."""

    left: "Column"
    right: "Column"
    target: np.ndarray
    head: str = ""
    kind: str = "trend"

    @property
    def group(self):
        return self.left.group

    @property
    def material(self):
        return self.left.material

    @property
    def unit(self):
        return self.left.unit

    @property
    def interval(self):
        return self.right.background - self.left.background


def trends(records):
    """Form differences within one trajectory, never across splits or heads."""
    series = defaultdict(list)
    for r in records:
        if r.kind == "e0" and r.background is not None:
            series[r.group, r.material, r.strain].append(r)
    for key, items in series.items():
        items.sort(key=lambda r: r.background)
        if len(items) < 2:
            raise ValueError(f"Need two background_strain values for {key}")
        for a, b in zip(items, items[1:]):
            delta = b.background - a.background
            if (
                not 0 < delta < np.inf
                or a.step != b.step
                or a.unit != b.unit
                or a.cells[0].elements != b.cells[0].elements
                or not np.array_equal(a.mask, b.mask)
            ):
                raise ValueError(
                    f"Incompatible or repeated background_strain for {key}"
                )
            slope = (b.target - a.target) / delta
            if not np.isfinite(slope).all():
                raise ValueError(f"Nonfinite trend for {key}")
            yield Trend(a, b, slope)


def configure_layers(model, choice):
    """Keep offsets, species embedding, basis and head readouts frozen."""
    model.requires_grad_(False)
    model.field_feats.requires_grad_(True)
    model.field_linear.requires_grad_(True)
    if choice in ("last_product", "last_block"):
        model.products[-1].requires_grad_(True)
    if choice in ("last_interaction", "last_block"):
        model.interactions[-1].requires_grad_(True)
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def replay_forces(model, head, batch, training):
    """Use labelled zero-field forces without mixing reference energy origins."""
    graph = atomic_graph([r.cell for r in batch], model, head)
    graph["electric_field"] = graph["positions"].new_zeros(3)
    out = model(graph, training=training, compute_force=True, compute_stress=False)
    return out["forces"].reshape(-1)


def routed_predictions(model, batch, training, predict):
    """Deduplicate strain endpoints per head and restore record order."""
    groups = defaultdict(dict)
    for r in batch:
        for item in (r.left, r.right) if isinstance(r, Trend) else (r,):
            groups[r.head][id(item)] = item
    values = {}
    for name, records in groups.items():
        items = list(records.values())
        head = model.heads.index(name)
        if items[0].kind == "replay":
            predicted = replay_forces(model, head, items, training)
        else:
            predicted = predict(model, head, items, training=training)
        parts = predicted.split([r.target.size for r in items])
        values.update(zip(records, parts))
    result = torch.cat(
        [
            (
                (values[id(r.right)] - values[id(r.left)]) / r.interval
                if isinstance(r, Trend)
                else values[id(r)]
            )
            for r in batch
        ]
    )
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite MACE-Field response or replay force")
    return result


def objective_for_heads(splits, params):
    """Assign unit mass to each downstream head, then weight force replay."""
    kinds = {r.kind for r in splits[0]}
    for kind, key in PARAMETERS.items():
        if kind not in kinds and (
            params.get(key + "_weight", 0) > 0 or key + "_scale" in params
        ):
            raise ValueError(f"No training labels for {key}")
    names = sorted({r.head for r in splits[0]})
    if not names or set(names) != {r.head for r in splits[1]}:
        raise ValueError("Each head needs active training and validation responses")
    # Fit common property scales using only training data. Equal head mass
    # prevents large replay files from overwhelming sparse response labels.
    common = balance(splits, params, force_balanced=True)
    shares = {name: 1.0 for name in names}
    if "replay" in kinds:
        shares["pt_head"] = params.get("replay_weight", 1.0)
    total = sum(shares.values())
    factors = {}
    for name in names:
        pair = [[r for r in data if r.head == name] for data in splits]
        local = {}
        for kind in {r.kind for r in pair[0]}:
            prefix = PARAMETERS[kind]
            local[prefix + "_scale"] = common.scales[kind]
            local[prefix + "_weight"] = common.weights[kind]
        obj = balance(pair, local, force_balanced=True)
        factors.update({k: v * (shares[name] / total) for k, v in obj.factors.items()})
    return FieldLoss(common.weights, common.scales, factors)


def gradient_factors(model, train, size, objective, predict):
    """Equalize initial normalized task gradients before user priorities.

    Accumulate the gradient of each full training MSE in bounded batches.
    The adjustment is frozen for all optimizer steps and never used to
    select the validation checkpoint.
    """
    parameters = [v for v in model.parameters() if v.requires_grad]
    norms = {}
    for kind, scale in objective.scales.items():
        records = [r for r in train if r.kind == kind]
        count = sum(r.target.size for r in records)
        model.zero_grad(set_to_none=True)
        for i in range(0, len(records), size):
            batch = records[i : i + size]
            pred = predict(model, None, batch, training=True)
            target = pred.new_tensor(np.concatenate([r.target for r in batch]))
            (((pred - target) / scale).square().sum() / count).backward()
        squared = sum(
            float(w.grad.detach().double().square().sum())
            for w in parameters
            if w.grad is not None
        )
        norm = float(np.sqrt(squared))
        if not 0 < norm < np.inf:
            raise ValueError(
                f"Invalid initial {kind} gradient. Check labels or use fixed balancing"
            )
        norms[kind] = norm
    model.zero_grad(set_to_none=True)
    smallest = min(norms.values())
    ratios = {k: smallest / v for k, v in norms.items()}
    multipliers = {k: v * len(norms) / sum(ratios.values()) for k, v in ratios.items()}
    return norms, multipliers


def heldout(model, data, size, evaluate):
    """Measure signed predictions for each checkpoint head, never used in fitting."""
    return {
        name: evaluate(model, index, data, size)
        for index, name in enumerate(model.heads)
    }


def compare_heldout(data, initial, selected):
    """Report head-specific errors per material against the same fixed labels."""
    groups = defaultdict(list)
    offset = 0
    for item in data:
        last = offset + item.target.size
        groups[item.material, item.kind].extend(range(offset, last))
        offset = last
    target = np.concatenate([r.target for r in data])
    rows = []
    for name in initial:
        for (material, prop), idx in groups.items():
            before = initial[name][idx] - target[idx]
            after = selected[name][idx] - target[idx]
            a, b = [float(np.sqrt(np.mean(e**2))) for e in (before, after)]
            rows.append(
                dict(
                    head=name,
                    material=material,
                    property=prop,
                    count=len(idx),
                    initial_rmse=a,
                    selected_rmse=b,
                    delta_rmse=b - a,
                    initial_mae=float(np.mean(abs(before))),
                    selected_mae=float(np.mean(abs(after))),
                    target=target[idx].tolist(),
                    initial=initial[name][idx].tolist(),
                    selected=selected[name][idx].tolist(),
                )
            )
    return rows
