"""Fine-tune shared MACE-Field couplings on zero-field responses."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import Structure, structure_from_frame
from canvas.io.config_paths import check_output_path, overwrite_enabled
from canvas.io.extxyz import read_frames
from canvas.io.json_files import atomic_write, digest_file
from canvas.piezoelectricity.tensors import LABELS, components
from canvas.polarization.normalization import SI_FACTORS, periodic_measure
from canvas.potentials.mlip.graph import atomic_graph
from canvas.potentials.mlip.mace_field import MACEFieldPotential
from canvas.potentials.mlip.mace_loader import precision
from canvas.soec.deformations import apply_affine_strain, voigt_to_strain_tensor

from .dataset import geometry_key
from .field_response import (
    PARAMETERS,
    TensorLabel,
    balance,
    material_key,
    tensor_labels,
    tensor_predictions,
)
from .field_transfer import (
    Trend,
    compare_heldout,
    configure_layers,
    gradient_factors,
    heldout,
    objective_for_heads,
    routed_predictions,
    trends,
)
from .result import TrainResult


@dataclass
class Column:
    """One supervised engineering strain column and its two affine endpoints."""

    group: str
    frame: int
    strain: str
    step: float
    unit: str
    cells: tuple[Structure, Structure]
    transforms: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    material: str = ""
    kind: str = "e0"
    head: str = ""
    background: float | None = None


def columns(path, seen, min_distance=0.0, *, replay=False, formulas=None):
    """Read reference frames. A star omits a Cartesian component from the loss."""
    result = []
    for index, frame in enumerate(read_frames(path), 1):
        cell = structure_from_frame(frame)
        info = frame["info"]
        where = f"{path} frame {index}"
        group = str(info.get("trajectory_id", "")).strip()
        if "electric_field" in info:
            values = np.array(str(info["electric_field"]).split(), float)
            if values.shape != (3,) or np.any(values != 0):
                raise ValueError(f"Expected zero field in {where}")
        if not group:
            raise ValueError(f"Missing trajectory_id in {where}")
        key = geometry_key(cell)
        if key in seen:
            raise ValueError(f"Duplicate geometry in {where} and {seen[key]}")
        seen[key] = where
        if min_distance and len(
            half_neighbors(cell.cartesian_coords, cell.lattice, cell.pbc, min_distance)[
                0
            ]
        ):
            raise ValueError(f"Distance below min_distance in {where}")
        if formulas is not None:
            formulas.add(material_key(cell, {}))
        if replay:
            force = np.asarray(frame["properties"].get("REF_forces"), float)
            if (
                force.shape != (len(cell.elements), 3)
                or not np.isfinite(force).all()
                or not all(cell.pbc)
            ):
                raise ValueError(f"Replay requires periodic REF_forces in {where}")
            result.append(
                TensorLabel(
                    group,
                    index,
                    material_key(cell, info),
                    "replay",
                    cell,
                    np.ones(force.size, bool),
                    force.ravel(),
                )
            )
            continue
        dim, measure = periodic_measure(cell)
        ids = components(cell)
        unit = "C/m2" if dim == 3 else "pC/m"
        material = material_key(cell, info)
        tensors = list(tensor_labels(frame, cell, group, index, material, where))
        result.extend(tensors)
        keys = {k for k in info if k.startswith("e0_")} - {"e0_unit"}
        if tensors and not keys:
            continue
        if info.get("e0_unit") != unit:
            raise ValueError(f"Expected e0_unit={unit} in {where}")
        background = info.get("background_strain")
        if background is not None:
            background = float(background)
            if not np.isfinite(background):
                raise ValueError(f"Invalid background_strain in {where}")
        step = float(info.get("strain_amplitude", 0))
        if not 0 < step < 1:
            raise ValueError(f"Invalid strain_amplitude in {where}")
        if not keys or keys - {"e0_" + LABELS[j] for j in ids}:
            raise ValueError(f"Missing or incompatible clamped columns in {where}")
        for j in ids:
            name = LABELS[j]
            if "e0_" + name not in keys:
                continue
            raw = info["e0_" + name]
            if not isinstance(raw, str):
                raise ValueError(f"Expected a three-component e0_{name} in {where}")
            tokens = raw.split()
            mask = np.array([t != "*" for t in tokens], bool)
            target = np.array([float(t) for t in tokens if t != "*"])
            if len(tokens) != 3 or not target.size or not np.isfinite(target).all():
                raise ValueError(f"Invalid e0_{name} in {where}")
            strain = step * np.eye(6)[j]
            cells = tuple(apply_affine_strain(cell, s * strain) for s in (-1, 1))
            # det(F) P(F) pulled back to the reference cell equals
            # inv(F) @ dipole(F) / reference_measure, also for in-plane strain.
            deformation = voigt_to_strain_tensor(strain)
            gradients = np.stack([np.eye(3) - deformation, np.eye(3) + deformation])
            scale = SI_FACTORS[dim] * (1e12 if dim == 2 else 1)
            transforms = np.linalg.inv(gradients) * scale / measure
            result.append(
                Column(
                    group,
                    index,
                    name,
                    step,
                    unit,
                    cells,
                    transforms,
                    target,
                    mask,
                    material,
                    background=background,
                )
            )
    if not result:
        raise ValueError(f"No electric response labels in {path}")
    return result


def predict(model, head, batch, *, training):
    """Differentiate each graph's enthalpy with respect to its own field."""
    if head is None:
        return routed_predictions(model, batch, training, predict)
    tensors = [r for r in batch if isinstance(r, TensorLabel)]
    if tensors:
        # TorchScript profiling can change the reduction order of second
        # derivatives after warm-up. Use one execution plan for a fresh
        # checkpoint and later epochs, keeping the reload check exact.
        with torch.jit.optimized_execution(False):
            values = iter(tensor_predictions(model, head, tensors, training))
        pairs = [r for r in batch if isinstance(r, Column)]
        piezo = iter(())
        if pairs:
            slopes = predict(model, head, pairs, training=training)
            piezo = iter(slopes.split([r.target.size for r in pairs]))
        result = torch.cat(
            [
                next(piezo) if isinstance(item, Column) else next(values)
                for item in batch
            ]
        )
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite electric response")
        return result
    cells = [cell for pair in batch for cell in pair.cells]
    graph = atomic_graph(cells, model, head)
    field = graph["positions"].new_zeros((len(cells), 3), requires_grad=True)
    # The native coupling consumes a field per node. Never expand one field
    # over multiple graphs before differentiating the summed enthalpy.
    graph["electric_field"] = field[graph["batch"]]
    result = model(graph, training=training, compute_force=False, compute_stress=False)
    energy = result["energy"]
    dipoles = -torch.autograd.grad(energy.sum(), field, create_graph=training)[0]
    transforms = field.new_tensor(np.stack([r.transforms for r in batch]))
    proper = torch.einsum("bsij,bsj->bsi", transforms, dipoles.reshape(-1, 2, 3))
    steps = field.new_tensor([r.step for r in batch])
    slopes = (proper[:, 1] - proper[:, 0]) / (2 * steps[:, None])
    mask = torch.as_tensor(np.stack([r.mask for r in batch]), device=field.device)
    values = slopes[mask]
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite clamped piezoelectric response")
    return values


def evaluate(model, head, data, size):
    """Use the same valid Cartesian components for every epoch."""
    return np.concatenate(
        [
            predict(model, head, data[i : i + size], training=False)
            .detach()
            .double()
            .cpu()
            .numpy()
            for i in range(0, len(data), size)
        ]
    )


def optimize(
    model, head, train, valid, p, *, objective=None, curves=None, multipliers=None
):
    """Keep the lowest validation MSE including the unmodified foundation."""
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.AdamW if p["optimizer_type"] == "adamw" else torch.optim.Adam
    optimizer = opt(
        params,
        lr=p["learning_rate"],
        weight_decay=p.get("weight_decay", 0.0),
        amsgrad=p.get("amsgrad", False),
    )
    rng = np.random.default_rng(p["random_seed"])
    size = p["batch_size"]
    splits = (train, valid)
    targets = [np.concatenate([r.target for r in data]) for data in splits]
    if objective is not None:
        factors = [objective.coefficients(d) for d in splits]
        masks = [objective.masks(d) for d in splits]
    history = []
    best_epoch = 0
    for epoch in range(p["total_epochs"] + 1):
        if epoch:
            order = np.arange(len(train))
            if p["shuffle"]:
                rng.shuffle(order)
            for start in range(0, len(order), size):
                batch = [train[i] for i in order[start : start + size]]
                optimizer.zero_grad(set_to_none=True)
                pred = predict(model, head, batch, training=True)
                ref = pred.new_tensor(np.concatenate([r.target for r in batch]))
                squared = (pred - ref).square()
                if objective is None:
                    loss = squared.mean()
                else:
                    # Uniform sampling of records gives an unbiased estimate
                    # of the full objective, including incomplete batches.
                    factors_batch = objective.coefficients(batch)
                    if multipliers:
                        factors_batch *= np.repeat(
                            [multipliers[r.kind] for r in batch],
                            [r.target.size for r in batch],
                        )
                    weights = pred.new_tensor(factors_batch)
                    if not torch.all(torch.isfinite(weights) & (weights > 0)):
                        raise ValueError("Loss coefficient outside model precision")
                    loss = (squared * weights).sum() * (len(train) / len(batch))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite field loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    params, p.get("clip_grad", float("inf")), error_if_nonfinite=True
                )
                optimizer.step()
        values = [evaluate(model, head, d, size) for d in splits]
        errors = []
        for i, (x, y) in enumerate(zip(values, targets)):
            squared = (x - y) ** 2
            if objective is None:
                errors.append(float(np.mean(squared)))
            else:
                errors.append(float(factors[i] @ squared))
                if curves is not None:
                    for kind, mask in masks[i].items():
                        name = ("train_", "valid_")[i] + kind
                        curves.setdefault(name, []).append(
                            float(np.sqrt(squared[mask].mean()))
                        )
        if not np.isfinite(errors).all():
            raise FloatingPointError("Nonfinite field metrics")
        history.append(errors)
        if epoch == 0:
            initial = values
        if epoch == 0 or errors[1] < history[best_epoch][1]:
            best = [v.detach().clone() for v in params]
            best_epoch = epoch
            selected = values
        if epoch - best_epoch >= p["early_stopping_patience"]:
            break
    with torch.no_grad():
        for v, weight in zip(params, best):
            v.copy_(weight)
    return np.array(history), best_epoch, targets, initial, selected


def train(engine):
    """Deploy a separate CANVAS checkpoint after reloading its field response."""
    p = engine.params
    mode = (
        p.get("multiheads_finetuning")
        or p.get("trend_weight", 0) > 0
        or p["field_balance"] != "fixed"
        or p["unfreeze_layers"] != "none"
    )
    files = {p["foundation_head"]: (engine.train_file, engine.valid_file)}
    for name, paths in p.get("additional_heads", {}).items():
        files[name] = (Path(paths["train_file"]), Path(paths["valid_file"]))
    if p.get("pt_train_file"):
        files["pt_head"] = (p["pt_train_file"], p["pt_valid_file"])
    train_set, valid = [], []
    sets = (train_set, valid)
    geometries = [set(), set()]
    names = set()
    formulas = set()
    inputs = [engine.potential_path, engine.raw_train_file]
    by_file = {}
    for name, pair in files.items():
        replay = name == "pt_head" and bool(p.get("pt_train_file"))
        for i, path in enumerate(pair):
            seen = {}
            records = columns(
                path, seen, p["min_distance"], replay=replay, formulas=formulas
            )
            geometries[i].update(seen)
            inputs.append(path)
            by_file[name, i] = path
            if p.get("trend_weight", 0) > 0:
                records.extend(list(trends(records)))
            for item in records:
                item.head = name
            names.update(r.material for r in records)
            active = [
                r for r in records if p.get(PARAMETERS[r.kind] + "_weight", 1.0) > 0
            ]
            if not active:
                raise ValueError(f"No active labels in {path}")
            sets[i].extend(active)
    if geometries[0] & geometries[1]:
        raise ValueError("Duplicate geometry across training and validation")
    if {r.group for r in train_set} & {r.group for r in valid}:
        raise ValueError("trajectory_id overlaps between training and validation")
    flags = {
        getattr(r, "unit", None) == "pC/m"
        for r in train_set + valid
        if r.kind != "replay"
    }
    if len(flags) != 1:
        raise ValueError("Keep sheet and bulk training in separate runs")
    objective = objective_for_heads(sets, p) if mode else balance(sets, p)
    test = []
    if p.get("test_file"):
        inputs.append(p["test_file"])
        seen = {}
        independent = set()
        test = columns(p["test_file"], seen, p["min_distance"], formulas=independent)
        if (
            independent & formulas
            or {r.material for r in test} & names
            or {r.group for r in test} & {r.group for r in train_set + valid}
            or set(seen) & (geometries[0] | geometries[1])
        ):
            raise ValueError(
                "test_file must hold out independent compositions, materials and trajectories"
            )
        if any(
            (r.kind == "e0" and r.unit == "pC/m") != next(iter(flags)) for r in test
        ):
            raise ValueError("Use matching bulk or sheet units in test_file")
    curves = {}
    stem = engine.output_prefix + "_" if engine.output_prefix else ""

    def output(suffix):
        dest = check_output_path(engine.output_dir / (stem + suffix), inputs)
        if dest.exists() and not overwrite_enabled(p):
            raise FileExistsError(f"Output exists: {dest}")
        return dest

    path = output("field.model")
    table = output("field.json")
    for suffix in ("train_loss.dat", "train_summary.txt", "train_loss.pdf"):
        output(suffix)
    if objective:
        for key in objective.weights:
            output(f"train_{key}_rmse.pdf")
    options = dict(
        device=p["compute_device"],
        dtype=p["tensor_dtype"],
        dataset_type=p["foundation_head"],
    )
    extra = {}
    with precision(getattr(torch, p["tensor_dtype"])), torch.enable_grad(), (
        torch.jit.optimized_execution(False) if mode else nullcontext()
    ):
        potential = MACEFieldPotential(engine.potential_path, **options)
        model = potential._calculator.models[0]
        unknown = set(files) - set(model.heads)
        if unknown:
            raise ValueError(
                f"Unknown field heads {sorted(unknown)}. Available: {model.heads}"
            )
        head = None if mode else model.heads.index(p["foundation_head"])
        fields = configure_layers(model, p["unfreeze_layers"])
        original = {k: v.detach().clone() for k, v in fields.items()}
        multipliers = None
        if mode:
            extra.update(
                heads=list(files),
                unfreeze_layers=p["unfreeze_layers"],
                field_balance=p["field_balance"],
                input_hashes={
                    n: {
                        s: digest_file(by_file[n, i])
                        for i, s in enumerate(("train", "valid"))
                    }
                    for n in files
                },
            )
        if p["field_balance"] == "gradient":
            norms, multipliers = gradient_factors(
                model, train_set, p["batch_size"], objective, predict
            )
            extra.update(gradient_norms=norms, gradient_multipliers=multipliers)
        history, epoch, refs, before, after = optimize(
            model,
            head,
            train_set,
            valid,
            p,
            objective=objective,
            curves=curves,
            multipliers=multipliers,
        )
        changes = {
            k: float((v.detach() - original[k]).abs().max()) for k, v in fields.items()
        }
        if test:
            # Test data never enter scales, gradient calibration or selection.
            foundation = MACEFieldPotential(
                engine.potential_path, **options
            )._calculator.models[0]
            baseline = heldout(foundation, test, p["batch_size"], evaluate)
            extra["test_sha256"] = digest_file(p["test_file"])
            extra["test_materials"] = sorted({r.material for r in test})
        with TemporaryDirectory(dir=engine.output_dir) as tmp:
            staged = Path(tmp) / path.name
            torch.save(model.requires_grad_(False).cpu(), staged)
            restored = MACEFieldPotential(staged, **options)._calculator.models[0]
            for data, expected in zip(sets, after):
                actual = evaluate(restored, head, data, p["batch_size"])
                np.testing.assert_array_equal(actual, expected)
            if test:
                selected = heldout(restored, test, p["batch_size"], evaluate)
                checks = compare_heldout(test, baseline, selected)
            staged.replace(path)
    meta = dict(
        potential_type="mace_field",
        foundation_head=p["foundation_head"],
        e0_unit=next((r.unit for r in valid if r.kind in ("trend", "e0")), None),
        best_epoch=epoch,
        train_columns=len(train_set),
        valid_columns=len(valid),
        train_groups=sorted({r.group for r in train_set}),
        valid_groups=sorted({r.group for r in valid}),
        train_components=len(refs[0]),
        valid_components=len(refs[1]),
        optimizer=p["optimizer_type"],
        batch_size=p["batch_size"],
        random_seed=p["random_seed"],
        field_layers_shared_by=list(model.heads),
        updated_max_abs=changes,
        learning_rate=p["learning_rate"],
        tensor_dtype=p["tensor_dtype"],
        foundation_sha256=digest_file(engine.potential_path),
        train_sha256=digest_file(engine.train_file),
        valid_sha256=digest_file(engine.valid_file),
    )
    meta.update(extra)
    metrics, parity, tensor_rows = {}, {}, []
    trend_rows = []
    replay_rows = []
    if objective:
        meta.update(
            loss="material_balanced",
            response_scales=objective.scales,
            response_weights=objective.weights,
            train_columns=sum(r.kind == "e0" for r in train_set),
            valid_columns=sum(r.kind == "e0" for r in valid),
            train_materials=sorted({r.material for r in train_set}),
            valid_materials=sorted({r.material for r in valid}),
        )
        masks = objective.masks(valid)
        meta["response_counts"] = {
            kind: int(mask.sum()) for kind, mask in masks.items()
        }
    else:
        masks = {"e0": slice(None)}
    for key, mask in masks.items():
        ref, pred = refs[1][mask], after[1][mask]
        parity[key + "_ref"], parity[key + "_pred"] = ref, pred
        metrics[key + "_mae"] = float(np.mean(abs(pred - ref)))
        metrics[key + "_rmse"] = float(np.sqrt(np.mean((pred - ref) ** 2)))
    rows = []
    for label, data, start, end in zip(
        ("train", "valid"), (train_set, valid), before, after
    ):
        offset = 0
        for item in data:
            if isinstance(item, Trend) or item.kind == "replay":
                last = offset + item.target.size
                row = dict(
                    split=label,
                    material=item.material,
                    head=item.head,
                    trajectory_id=item.group,
                    target=item.target.tolist(),
                    initial=start[offset:last].tolist(),
                    deployed=end[offset:last].tolist(),
                )
                if isinstance(item, Trend):
                    row.update(
                        strain=item.left.strain,
                        components=np.array(list("xyz"))[item.left.mask].tolist(),
                        interval=[item.left.background, item.right.background],
                    )
                    trend_rows.append(row)
                else:
                    row.update(frame=item.frame)
                    replay_rows.append(row)
                offset = last
                continue
            if isinstance(item, TensorLabel):
                for index, value in zip(np.flatnonzero(item.mask), item.target):
                    atom, component = divmod(int(index), 9)
                    tensor_rows.append(
                        dict(
                            split=label,
                            material=item.material,
                            frame=item.frame,
                            trajectory_id=item.group,
                            property=item.kind,
                            atom=atom + 1 if item.kind == "born" else None,
                            component="xyz"[component // 3] + "xyz"[component % 3],
                            target=float(value),
                            initial=float(start[offset]),
                            deployed=float(end[offset]),
                        )
                    )
                    if mode:
                        tensor_rows[-1]["head"] = item.head
                    offset += 1
                continue
            for axis, value in zip(np.array(list("xyz"))[item.mask], item.target):
                rows.append(
                    dict(
                        split=label,
                        frame=item.frame,
                        trajectory_id=item.group,
                        strain=item.strain,
                        strain_amplitude=item.step,
                        component=str(axis),
                        target=float(value),
                        initial=float(start[offset]),
                        deployed=float(end[offset]),
                    )
                )
                if mode:
                    rows[-1]["head"] = item.head
                    rows[-1]["background_strain"] = item.background
                if objective:
                    rows[-1]["material"] = item.material
                offset += 1
    payload = dict(metadata=meta, columns=rows, epoch_mse=history.tolist())
    if objective:
        payload.update(tensors=tensor_rows, physical_rmse=curves)
    if mode:
        payload.update(trends=trend_rows, replay=replay_rows)
    if test:
        payload["heldout"] = checks
        meta["test_metrics"] = [
            {k: v for k, v in row.items() if k not in ("target", "initial", "selected")}
            for row in checks
        ]
    atomic_write(table, payload)
    return TrainResult(
        epochs=np.arange(len(history)),
        train_loss=history[:, 0],
        valid_loss=history[:, 1],
        loss_components={k: np.asarray(v) for k, v in curves.items()},
        parity_data=parity,
        metrics=metrics,
        deployed_model_path=path,
        is_finetune=True,
        base_model_path=engine.potential_path,
        total_time=0.0,
        metadata=meta,
    )
