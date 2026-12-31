"""Native MACE training on CANVAS ExtXYZ frames."""

import ast
import json
import warnings
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from e3nn import o3
from e3nn.util.jit import compile as compile_model

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.core.neighborlist import half_neighbors
from canvas.potentials.mlip.graph import atomic_graph
from canvas.potentials.mlip.mace_core.modules import blocks, models
from canvas.potentials.mlip.mace_loader import load_model, precision
from canvas.train.dataset import file_hash, frame_weight
from canvas.train.finetune import _TrainingFrames
from canvas.train.result import TrainResult


class _Species:
    """Validate the training and validation basis before inference."""

    def __init__(self, numbers):
        self.numbers = set(numbers)

    def validate_structure(self, cell):
        if not self.numbers.issuperset(cell.atomic_numbers):
            raise ValueError("Species outside the training basis")


def _references(setting, numbers, frames):
    """Map atomic references to the actual graph basis."""
    if setting == "average":
        counts = [
            [list(cell.atomic_numbers).count(z) for z in numbers] for cell, *_ in frames
        ]
        values = np.linalg.lstsq(counts, [f[1] for f in frames], rcond=None)[0]
    else:
        if isinstance(setting, str):
            setting = (
                json.loads(Path(setting).read_text())
                if setting.endswith(".json")
                else ast.literal_eval(setting)
            )
        refs = {
            int(ATOMIC_NUMBER_MAP.get(key, key)): float(v) for key, v in setting.items()
        }
        if not set(numbers) <= refs.keys():
            raise ValueError("Missing atomic reference energies")
        values = np.array([refs[z] for z in numbers])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite reference energies")
    return values


def _scratch_order(count, p, rng):
    """Use full shuffled batches for Adam, retaining tiny and ordered sets."""
    if not p["shuffle"]:
        return np.arange(count)
    size = p["batch_size"]
    loader = torch.utils.data.DataLoader(
        range(count),
        batch_size=size,
        shuffle=True,
        drop_last=count >= size and p["optimizer_type"] in ("adam", "adamw"),
        generator=rng,
    )
    return torch.cat(list(loader)).numpy()


@contextmanager
def _training_head(model, head, *, replay=False, extra_heads=()):
    """Project one source head into a single readout or trainable replay heads."""
    heads = getattr(model, "heads", ["Default"])
    count = len(heads)
    if count == 1 and not replay:
        yield head
        return

    size = 2 + len(extra_heads) if replay else 1
    outputs = o3.Irreps(f"{size}x0e")
    readouts = model.readouts
    selected = torch.nn.ModuleList()
    projections = []
    for block in readouts:
        if type(block) is blocks.LinearReadoutBlock:
            linear = block.linear
            single = blocks.LinearReadoutBlock(linear.irreps_in, outputs)
            column = linear.weight.view(-1, count)[:, head : head + 1]
            projections.append((column, single.linear, 1.0))
        elif type(block) is blocks.NonLinearReadoutBlock:
            width = block.linear_2.irreps_in.dim // count
            single = blocks.NonLinearReadoutBlock(
                block.linear_1.irreps_in,
                o3.Irreps(f"{width * size}x0e"),
                block.non_linearity.acts[0].f,
                outputs,
                size,
            )
            hidden = block.linear_1.weight.view(-1, count, width)[:, head]
            output = block.linear_2.weight.view(count, width, count)[head, :, head]
            # e3nn normalizes by the square root of the input multiplicity.
            projections.append((hidden, single.linear_1, 1.0))
            projections.append((output, single.linear_2, count**0.5))
        else:
            if replay:
                raise ValueError("MACE replay requires scalar linear or MLP readouts")
            # Preserve the full-model path for other readout architectures.
            yield head
            return
        selected.append(single)

    references = model.atomic_energies_fn
    scaling = model.scale_shift
    energies, scale, shift = references.atomic_energies, scaling.scale, scaling.shift
    with torch.no_grad():
        for source, target, factor in projections:
            weight = (source / factor).to(target.weight)
            if replay:
                # The final MLP maps all masked hidden blocks to all heads.
                if weight.ndim == 1:
                    weight = weight[:, None].repeat(size, size) / (1 / size) ** 0.5
                else:
                    weight = weight.repeat(1, size)
            target.weight.copy_(weight.flatten())
    model.readouts = selected
    if replay:
        model.heads = ["pt_head", *extra_heads, "Default"]
        model.canvas_head = "Default"
        table = energies.reshape(count, -1)
        references.atomic_energies = table[head : head + 1].repeat(size, 1)
        scaling.scale = scale.reshape(-1)[head].repeat(size)
        scaling.shift = shift.reshape(-1)[head].repeat(size)
        yield size - 1
        return
    model.heads = [heads[head]]
    references.atomic_energies = energies[head : head + 1]
    scaling.scale = scale[head : head + 1]
    scaling.shift = shift[head : head + 1]
    try:
        yield 0
        with torch.no_grad():
            for source, target, factor in projections:
                source.copy_((target.weight * factor).view_as(source))
    finally:
        model.readouts = readouts
        model.heads = heads
        references.atomic_energies = energies
        scaling.scale, scaling.shift = scale, shift


def _network(engine, numbers, frames):
    """Construct ScaleShiftMACE or retain the foundation architecture and basis."""
    p = engine.params
    if engine.is_finetune:
        model = load_model(engine.potential_path)
        if isinstance(model, torch.jit.ScriptModule):
            raise ValueError("Use the trainable .model for fine-tuning")
        heads = list(getattr(model, "heads", ["Default"]))
        head = p.get("foundation_head") or (heads[0] if len(heads) == 1 else None)
        if head not in heads:
            raise ValueError(f"Specify foundation_head from {heads}")
        basis = model.atomic_numbers.tolist()
        if not set(numbers) <= set(basis):
            raise ValueError("Foundation model lacks training species")
        index = heads.index(head)
        if p.get("E0s") not in (None, "foundation"):
            refs = _references(p["E0s"], numbers, frames)
            table = model.atomic_energies_fn.atomic_energies.reshape(len(heads), -1)
            table[index, [basis.index(z) for z in numbers]] = table.new_tensor(refs)
        model.canvas_head = head
        p["dataset_type"] = "Default" if p.get("multiheads_finetuning") else head
        return model.requires_grad_(True), index

    cutoff = p["cutoff_radius"]
    references = _references(p["E0s"], numbers, frames)
    by_number = dict(zip(numbers, references))
    # MACE makes separate shuffled passes for neighbor counts and scaling.
    # Select their frames in advance so a streaming dataset is read only once.
    rng = torch.Generator().manual_seed(engine.random_seed)
    selected = np.zeros((2, len(frames)), dtype=bool)
    for mask in selected:
        mask[_scratch_order(len(frames), p, rng)] = True
    samples = int(selected[1].sum())
    if samples < len(frames):
        warnings.warn(
            f"MACE uses {samples}/{len(frames)} shuffled frames per training "
            "pass. Choose a batch_size dividing the training count to use all.",
            stacklevel=2,
        )
    bonds = receivers = components = 0
    residual_sum = force_squares = 0.0
    for k, (cell, energy, forces, _) in enumerate(frames):
        if selected[0, k]:
            i, j, *_ = half_neighbors(
                cell.cartesian_coords, cell.lattice, cell.pbc, cutoff
            )
            bonds += 2 * len(i)
            receivers += np.unique(np.concatenate((i, j))).size
        if selected[1, k]:
            baseline = sum(by_number[z] for z in cell.atomic_numbers)
            residual_sum += (energy - baseline) / len(cell)
            force_squares += np.sum(np.square(forces, dtype=float))
            components += forces.size
    if not bonds:
        raise ValueError("No neighbors inside the training cutoff")
    # The shift averages structures, whereas the scale averages force components.
    scale = np.sqrt(force_squares / components) if force_squares else 1.0
    width = p["channel_width"]
    degree = p["max_harmonic_l"]
    hidden = o3.Irreps([(width, (l, (-1) ** l)) for l in range(degree + 1)])
    net = models.ScaleShiftMACE(
        r_max=cutoff,
        num_bessel=p.get("num_radial_basis", 8),
        radial_type=p.get("radial_type", "bessel"),
        num_polynomial_cutoff=5,
        max_ell=max(3, degree),
        interaction_cls=blocks.RealAgnosticResidualInteractionBlock,
        interaction_cls_first=blocks.RealAgnosticResidualInteractionBlock,
        num_interactions=p["interaction_layers"],
        num_elements=len(numbers),
        hidden_irreps=hidden,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=references[None, :],
        avg_num_neighbors=bonds / receivers,
        atomic_numbers=numbers,
        correlation=p["correlation_order"],
        gate=torch.nn.functional.silu,
        atomic_inter_scale=scale,
        atomic_inter_shift=residual_sum / samples,
        heads=[p.get("dataset_type") or "Default"],
        use_reduced_cg=False,
    )
    return net, 0


def _universal_loss(out, counts, energies, forces, stresses, weights, delta):
    """Use MACE's universal Huber reduction, including unlabeled replay frames."""
    huber = torch.nn.functional.huber_loss
    energy = out["energy"]
    value = weights[0] * huber(
        energy.new_tensor(energies) / counts, energy / counts, delta=delta
    )
    predicted = out["forces"]
    reference = predicted.new_tensor(np.concatenate(forces))
    magnitude = reference.norm(dim=-1)
    thresholds = delta * reference.new_tensor([1.0, 0.7, 0.4, 0.1])
    errors = torch.zeros_like(predicted)
    for i, threshold in enumerate(thresholds):
        mask = magnitude >= i * 100
        if i < 3:
            mask &= magnitude < (i + 1) * 100
        errors[mask] = huber(
            reference[mask], predicted[mask], delta=threshold, reduction="none"
        )
    value = value + weights[1] * errors.mean()
    if weights[2]:
        stress = out["stress"]
        present = stress.new_tensor([s is not None for s in stresses])[:, None, None]
        targets = np.stack([np.zeros((3, 3)) if s is None else s for s in stresses])
        value = value + weights[2] * huber(
            stress.new_tensor(targets), present * stress, delta=delta
        )
    if not torch.isfinite(value):
        raise ValueError("Nonfinite MACE objective")
    return value


def _objective(model, head, p):
    """Average energies and stresses by structure, forces by component."""
    stress = p["compute_stress"]
    weights = [
        p["energy_weight"],
        p["forces_weight"],
        p["stress_weight"] if stress else 0,
    ]
    if not np.isfinite(weights).all() or min(weights) < 0 or not max(weights):
        raise ValueError("Require finite nonnegative weights and a positive objective")

    def loss(*batch, components=False):
        cells, energies, forces, stresses, *heads = zip(*batch)
        if stress and any(not any(cell.pbc) for cell in cells):
            raise ValueError("Stress requires a periodic cell")
        graph = atomic_graph(
            cells, model, heads[0] if heads else head,
            sort_edges=bool(p.get("foundation_head")),
        )
        out = model(
            graph,
            training=model.training,
            compute_force=True,
            compute_stress=stress,
        )
        if heads:
            return _universal_loss(
                out, graph["ptr"].diff(), energies, forces, stresses, weights,
                p["huber_delta"],
            )
        energy = out["energy"]
        factors = energy.new_ones(len(cells))
        if model.training and p.get("config_weights"):
            factors = energy.new_tensor([frame_weight(cell, p) for cell in cells])
        delta_e = (energy - energy.new_tensor(energies)) / graph["ptr"].diff()
        delta_f = out["forces"] - out["forces"].new_tensor(np.concatenate(forces))
        terms = {
            "energy": weights[0] * (factors * delta_e.square()).mean(),
            "forces": weights[1] * (
                factors[graph["batch"], None] * delta_f.square()
            ).mean(),
        }
        if stress:
            delta_s = out["stress"] - out["stress"].new_tensor(np.stack(stresses))
            terms["stress"] = weights[2] * (
                factors[:, None, None] * delta_s.square()
            ).mean()
        if components:
            return {k: v for (k, v), weight in zip(terms.items(), weights) if weight}
        value = terms["energy"]
        value += terms["forces"]
        if stress:
            value += terms["stress"]
        if not torch.isfinite(value):
            raise ValueError("Nonfinite MACE objective")
        return value

    return loss


def _batch_epoch(
    model, frames, order, loss, size, optimizer=None, clip=float("inf"), radial=None,
    adaptive_step=None,
):
    """Evaluate one disconnected graph per batch and optionally update weights."""
    model.train(optimizer is not None)
    total = 0.0
    for start in range(0, len(order), size):
        if optimizer is not None:
            optimizer.zero_grad()
        batch = (frames[i] for i in order[start : start + size])
        if adaptive_step is not None:
            total += adaptive_step(*batch)
        else:
            value = loss(*batch)
            total += value.item()
            if optimizer is not None:
                value.backward()
        if optimizer is not None:
            parameters = list(model.parameters())
            if radial is not None:
                parameters.insert(1, radial)
            torch.nn.utils.clip_grad_norm_(
                parameters, clip, error_if_nonfinite=True
            )
            optimizer.step()
    return total / ((len(order) + size - 1) // size)


def _identity(engine):
    """Allow extending epochs while binding restart to inputs and fit controls."""
    p = engine.params
    paths = [engine.train_file, engine.valid_file, engine.potential_path]
    if p.get("property_targets_file"):
        paths.append(p["property_targets_file"])
    if str(p.get("E0s")).endswith(".json"):
        paths.append(Path(p["E0s"]))
    keys = """foundation_head reference_energies random_seed batch_size shuffle
        valid_batch_size learning_rate optimizer_type weight_decay amsgrad ema ema_decay
        scheduler lr_factor scheduler_patience clip_grad config_weights energy_weight
        forces_weight stress_weight compute_stress energy_key forces_key tensor_dtype
        cutoff_radius channel_width max_harmonic_l interaction_layers correlation_order
        num_radial_basis radial_type eval_interval dataset_type""".split()
    if p.get("adaptive_training"):
        keys.append("adaptive_training")
    if p.get("multiheads_finetuning"):
        paths.extend([p["pt_train_file"], p["pt_valid_file"]])
        keys.extend(["multiheads_finetuning", "huber_delta"])
        if p.get("additional_heads"):
            keys.append("additional_heads")
            for files in p["additional_heads"].values():
                paths.extend(Path(files[key]) for key in ("train_file", "valid_file"))
    return (
        [file_hash(path).hex() for path in paths if path],
        {k: p.get(k) for k in keys},
    )


def _ema_model(model):
    """Clone the weights without trying to pickle e3nn's scripted kernel."""
    # The spherical-harmonic function is stateless. Share only this cached
    # callable so the moving average has its own parameters and buffers.
    memo = {}
    for layer in model.modules():
        if isinstance(layer, o3.SphericalHarmonics):
            kernel = getattr(layer, "sph_func", None)
            if isinstance(kernel, torch.jit.ScriptFunction):
                memo[id(kernel)] = kernel
    return deepcopy(model, memo).eval()


def _decay_groups(model, decay):
    """Regularize product and selected interaction weights as in MACE."""
    regularized, free = [], []
    for key, param in model.named_parameters():
        apply = key.startswith("products.") or (
            key.startswith("interactions.")
            and ("linear.weight" in key or "skip_tp_full.weight" in key)
        )
        (regularized if apply else free).append(param)
    return [
        {"params": regularized, "weight_decay": decay},
        {"params": free, "weight_decay": 0.0},
    ]


def _fit(engine, model, head, frames, valid, restart, identity, audit):
    """Resume optimizer, shuffle order and best validation state together."""
    p = engine.params
    policy = adaptive_step = None
    if p.get("adaptive_training"):
        from .adaptive import AdaptiveFit

        policy = AdaptiveFit(model, head, p, frames, valid)
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}.get(
        p["optimizer_type"]
    )
    schedule_free = p["optimizer_type"] == "schedulefree"
    if schedule_free:
        from schedulefree import AdamWScheduleFree

        cls = AdamWScheduleFree
    if not cls:
        raise ValueError("Expected adam, adamw or schedulefree")
    kwargs = {} if schedule_free else {"amsgrad": p.get("amsgrad", False)}
    parameters = model.parameters()
    if not schedule_free:
        parameters = _decay_groups(model, p.get("weight_decay", 0.0))
    optimizer = cls(
        parameters,
        lr=p["learning_rate"],
        weight_decay=p.get("weight_decay", 0.0),
        **kwargs,
    )
    scheduler = None
    if p.get("scheduler"):
        if p["scheduler"].lower() not in ("plateau", "reducelronplateau"):
            raise ValueError("Use scheduler=plateau")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=p.get("lr_factor", 0.8),
            patience=p.get("scheduler_patience", 5),
        )
    ema = _ema_model(model) if p.get("ema") else None
    # MACE 0.3.16 includes transferred Bessel frequencies in the clipping
    # norm but excludes them from the optimizer. Their clipped gradient
    # therefore carries over to the next step while the basis remains fixed.
    radial = None
    if not policy and engine.is_finetune and not schedule_free and "clip_grad" in p:
        basis = getattr(getattr(model, "radial_embedding", None), "bessel_fn", None)
        if basis is not None and "bessel_weights" in basis._buffers:
            radial = basis.bessel_weights.requires_grad_(True)
    loss = base_loss = _objective(model, head, p)
    evaluate = _objective(ema, head, p) if ema is not None else loss
    if p.get("property_targets_file"):
        from .material_targets import material_objective

        observable = material_objective(model, head, frames, p["property_targets_file"])
        audit["initial"] = observable(report=True)
        original = loss

        def loss(*batch):
            return original(*batch) + observable()

    if policy:
        if "validation_targets" in policy.options:
            from .material_targets import _material_terms

            policy.evaluate = _material_terms(
                ema if ema is not None else model, head, valid,
                policy.options["validation_targets"],
            )

        def adaptive_step(*batch):
            terms = base_loss(*batch, components=True)
            if p.get("property_targets_file"):
                terms.update(observable(components=True))
            return policy.backward(terms, policy.add_retention(base_loss))

    replay = p.get("multiheads_finetuning", False)
    validation_sets = valid if replay else (valid,)

    def validate(net, objective):
        # Evaluate pt_head first. Only the target controls checkpoint selection.
        return [
            _batch_epoch(net, split, range(len(split)), objective, p["valid_batch_size"])
            for split in validation_sets
        ]

    order = np.arange(len(frames))
    rng = torch.Generator().manual_seed(engine.random_seed)
    if p["shuffle"] and not engine.restart_latest:
        # Joint MACE inherits the neighbor statistic and skips one pass.
        for _ in range(1 if replay else 2):
            _scratch_order(len(frames), p, rng)
    history = []
    best = float("inf")
    best_epoch = 0
    if engine.restart_latest:
        state = torch.load(restart, map_location="cpu", weights_only=True)
        if not isinstance(state["rng"], torch.Tensor):
            raise ValueError(
                "This restart predates the current MACE sampler. Start a new "
                "run or fine-tune the saved eager .model in a new directory."
            )
        if state["identity"] != identity:
            raise ValueError("MACE restart inputs or settings changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        if radial is not None and state["radial_grad"] is not None:
            radial.grad = state["radial_grad"].to(radial)
        rng.set_state(state["rng"])
        order = np.array(state["order"])
        history, best_epoch, best_model = (
            state["history"],
            state["epoch"],
            state["best"],
        )
        best = history[best_epoch - 1][1]
        if policy:
            policy.state = state["adaptive"]
            best = next(row[policy.monitor] for row in policy.state["history"]
                        if row["epoch"] == best_epoch)
        if len(history) > p["total_epochs"]:
            raise ValueError("Increase total_epochs to resume")
    if engine.is_finetune:
        # Match MACE's initial validation before the first gradient step.
        # This also warms the scripted kernels in the same evaluation order.
        validate(model, base_loss if policy else loss)
    for epoch in range(len(history) + 1, p["total_epochs"] + 1):
        # An already stopped adaptive run must not take another optimizer step
        # just because it was resumed with a larger total epoch count.
        if (policy and policy.state["history"]
                and policy.state["history"][-1]["epoch"] - best_epoch
                >= p["early_stopping_patience"]):
            break
        if p["shuffle"]:
            order = _scratch_order(len(frames), p, rng)
        if schedule_free:
            optimizer.train()
        training = _batch_epoch(
            model,
            frames,
            order,
            loss,
            p["batch_size"],
            optimizer,
            p.get("clip_grad", float("inf")),
            radial, adaptive_step,
        )
        if schedule_free:
            optimizer.eval()
        model.eval()
        if ema is not None:
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(param, 1 - p.get("ema_decay", 0.99))
        if epoch % p.get("eval_interval", 1) and epoch != p["total_epochs"]:
            history.append((training,) + (float("nan"),) * len(validation_sets))
            continue
        *auxiliary, score = validate(ema if ema is not None else model, evaluate)
        history.append((training, score, *auxiliary))
        if policy:
            score = policy.record(epoch, score)
        if scheduler:
            scheduler.step(score)
        if score < best:
            best, best_epoch = score, epoch
            best_model = deepcopy((ema if ema is not None else model).state_dict())
        if _identity(engine) != identity:
            raise ValueError("MACE training inputs changed")
        with TemporaryDirectory(dir=restart.parent) as tmp:
            path = Path(tmp) / restart.name
            torch.save(
                dict(
                    identity=identity,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler else None,
                    ema=ema.state_dict() if ema is not None else None,
                    history=history,
                    epoch=best_epoch,
                    best=best_model,
                    rng=rng.get_state(),
                    radial_grad=radial.grad if radial is not None else None,
                    order=order.tolist(),
                    **({"adaptive": policy.state} if policy else {}),
                ),
                path,
            )
            path.replace(restart)
        if epoch - best_epoch >= p["early_stopping_patience"]:
            break
    if radial is not None:
        radial.grad = None
        radial.requires_grad_(False)
    model.load_state_dict(best_model)
    if audit:
        audit["best"] = observable(report=True)
    if policy:
        audit["adaptive"] = policy.report(best_epoch)
    return np.array(history), best_epoch


def train(engine):
    """Fit and verify a deployable model alongside its trainable checkpoint."""
    p = engine.params
    if not engine.valid_file or engine.train_file.samefile(engine.valid_file):
        raise ValueError("MACE requires separate training and validation sets")
    if not 0 <= p.get("ema_decay", 0.99) < 1 or not 0 < p["learning_rate"] < float(
        "inf"
    ):
        raise ValueError("Invalid EMA decay or learning rate")
    if (
        min(
            p.get("eval_interval", 1),
            p["batch_size"],
            p["total_epochs"],
            p["early_stopping_patience"],
        )
        < 1
    ):
        raise ValueError("Batch size, epochs and patience must be positive")
    name = engine.output_prefix + "_mace"
    eager, compiled, restart = [
        engine.output_dir / (name + s)
        for s in (".model", "_compiled.model", "_restart.pt")
    ]
    extra = p.get("additional_heads", {})
    audit = {}
    report_path = engine.output_dir / (name + "_properties.json")
    adaptive_path = engine.output_dir / (name + "_adaptive.json")
    outputs = [eager, compiled, restart]
    if p.get("adaptive_training"):
        outputs.append(adaptive_path)
    if p.get("property_targets_file"):
        outputs.append(report_path)
    for path in outputs:
        if path.resolve() in (
            engine.potential_path,
            engine.train_file,
            engine.valid_file,
            p.get("test_file"),
            p.get("property_targets_file"),
            p.get("pt_train_file"),
            p.get("pt_valid_file"),
            *(Path(v) for pair in extra.values() for v in pair.values()),
        ):
            raise ValueError("Training output would overwrite an input")
    numbers = sorted(
        ATOMIC_NUMBER_MAP[s]
        for s in engine.inspect_extxyz(engine.train_file)["elements"]
    )

    replay = p.get("multiheads_finetuning", False)

    def samples(path, index=1 + len(extra), basis=numbers):
        frames = _TrainingFrames(
            engine, _Species(basis), path, head=index if replay else None
        )
        return frames if p["streaming"] else list(frames)

    with torch.random.fork_rng(devices=[]), precision(
        getattr(torch, p["tensor_dtype"])
    ):
        torch.random.default_generator.manual_seed(engine.random_seed)
        inputs = _identity(engine)[0]
        frames, valid = samples(engine.train_file), samples(engine.valid_file)
        model, head = _network(engine, numbers, frames)
        if replay:
            basis = model.atomic_numbers.tolist()
            training = [samples(p["pt_train_file"], 0, basis)]
            validation = [samples(p["pt_valid_file"], 0, basis)]
            for index, files in enumerate(extra.values(), 1):
                training.append(samples(files["train_file"], index, basis))
                validation.append(samples(files["valid_file"], index, basis))
            frames = torch.utils.data.ConcatDataset([*training, frames])
            valid = (*validation, valid)
        identity = _identity(engine)
        if inputs != identity[0]:
            raise ValueError("Training inputs changed during initialization")
        baseline = None
        if engine.is_finetune and p.get("property_targets_file"):
            _, baseline = engine._evaluate_model_accuracy(engine.potential_path)
        with _training_head(model, head, replay=replay, extra_heads=extra) as index:
            model.to(device=p["compute_device"], dtype=torch.get_default_dtype())
            history, best_epoch = _fit(
                engine, model, index, frames, valid, restart, identity, audit
            )
        with TemporaryDirectory(dir=engine.output_dir) as tmp:
            model.to(device="cpu", dtype=torch.get_default_dtype()).eval()
            # e3nn can cache a non-picklable ScriptFunction on this layer.
            # Save the equivalent importable kernel before compiling the model.
            for layer in model.modules():
                if isinstance(layer, o3.SphericalHarmonics) and isinstance(
                    getattr(layer, "sph_func", None), torch.jit.ScriptFunction
                ):
                    from e3nn.o3._spherical_harmonics import _spherical_harmonics

                    layer.sph_func = _spherical_harmonics
            torch.save(model, Path(tmp) / eager.name)
            staged = Path(tmp) / compiled.name
            torch.jit.save(compile_model(model), str(staged))
            parity, metrics = engine._evaluate_model_accuracy(staged)
            if _identity(engine) != identity:
                raise ValueError("Training inputs changed during validation")
            (Path(tmp) / eager.name).replace(eager)
            staged.replace(compiled)
    if p.get("adaptive_training"):
        from canvas.io.json_files import atomic_write

        diagnostics = audit.pop("adaptive")
        diagnostics.update(
            deployed_sha256=file_hash(compiled).hex(),
            train_sha256=file_hash(engine.train_file).hex(),
            valid_sha256=file_hash(engine.valid_file).hex(),
        )
        atomic_write(adaptive_path, diagnostics)
    if audit:
        from canvas.io.json_files import atomic_write

        def available(values):
            if values is not None:
                return {k: v if np.isfinite(v) else None for k, v in values.items()}

        audit.update(
            best_epoch=best_epoch,
            targets_sha256=file_hash(p["property_targets_file"]).hex(),
            train_sha256=file_hash(engine.train_file).hex(),
            valid_sha256=file_hash(engine.valid_file).hex(),
            deployed_sha256=file_hash(compiled).hex(),
            validation_before=available(baseline),
            validation_after=available(metrics),
            validation_units=dict(energy="meV/atom", force="eV/angstrom", stress="GPa"),
        )
        atomic_write(report_path, audit)
    return TrainResult(
        epochs=np.arange(1, len(history) + 1),
        train_loss=history[:, 0],
        valid_loss=history[:, 1],
        loss_components={
            f"{name}_valid_loss": history[:, i]
            for i, name in enumerate(("pt", *extra), 2)
        } if replay else {},
        parity_data=parity,
        metrics=metrics,
        deployed_model_path=compiled,
        is_finetune=engine.is_finetune,
        base_model_path=engine.potential_path,
        total_time=0.0,
        metadata=dict(
            potential_type="mace",
            trainable_model_path=str(eager),
            **({"adaptive_report": str(adaptive_path)}
               if p.get("adaptive_training") else {}),
            **({"property_report": str(report_path)} if audit else {}),
            best_epoch=best_epoch,
            foundation_head=p.get("foundation_head"),
            **({"output_heads": model.heads, "huber_delta": p["huber_delta"]}
               if replay else {}),
            r_max=float(model.r_max),
            **{
                k: p[k]
                for k in (
                    "compute_device",
                    "tensor_dtype",
                    "batch_size",
                    "learning_rate",
                )
            },
        ),
    )
