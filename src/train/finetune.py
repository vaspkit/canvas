"""Train NEP4 and fine-tune supported periodic ML checkpoints."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.potentials import get_potential
from canvas.potentials.mlip.ml import _orb_precision
from canvas.potentials.mlip.native_ml import GPA_TO_EV_A3
from canvas.train.result import TrainResult


def _predict(kind, adapter, model, cell, stress):
    """Keep gradients for energy, force and optional tensile stress in CANVAS units."""
    import torch

    if kind == "nep":
        return model(cell)
    if kind == "deepmd":
        dtype = next(model.parameters()).dtype
        result = model(
            torch.tensor(cell.cartesian_coords[None], dtype=dtype),
            torch.tensor([[adapter.type_dict[el] for el in cell.elements]]),
            torch.tensor(cell.lattice.reshape(1, 9), dtype=dtype),
        )
        virial = result["virial"].reshape(3, 3) if stress else None
        sigma = -(virial + virial.T) / (2 * cell.volume) if stress else None
        return result["energy"].squeeze(), result["force"][0], sigma

    graph = adapter.graph(cell)
    if kind == "chgnet":
        result = model([graph], task="efs" if stress else "ef")
        factor = len(cell) if model.is_intensive else 1
        sigma = result["s"][0] * GPA_TO_EV_A3 if stress else None
        return result["e"].squeeze() * factor, result["f"][0], sigma
    if kind == "mattersim":
        result = model(graph, include_forces=True, include_stresses=stress)
        sigma = None
        if stress:
            raw = result["stresses"][0]
            sigma = (raw + raw.T) * (0.5 * GPA_TO_EV_A3)
        return result["total_energy"].squeeze(), result["forces"], sigma
    if kind == "sevennet":
        import canvas.potentials.mlip.networks.sevenn._keys as keys

        result = model(graph)
        energy = result[keys.PRED_TOTAL_ENERGY]
        forces = result[keys.PRED_FORCE]
        components = -result[keys.PRED_STRESS][[0, 1, 2, 4, 5, 3]] if stress else None
    else:
        result = model.predict(graph)
        energy, forces = result["energy"], result["forces"]
        components = result["stress"].reshape(6) if stress else None
    sigma = components[[0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(3, 3) if stress else None
    return energy.squeeze(), forces, sigma


def _save(kind, model, source, target):
    """Write inference weights without carrying stale optimizer state forward."""
    import torch

    if kind == "nep":
        model.save(target)
        return
    if kind == "deepmd":
        torch.jit.save(model, str(target))
        return
    if kind == "chgnet":
        payload = {"model": model.as_dict()}
    elif kind == "sevennet":
        from canvas.potentials.mlip.networks import sevenn
        from canvas.potentials.mlip.networks.sevenn.util import load_checkpoint

        # The loaded network already includes SevenNet's old-layout patches.
        # Mark the converted weights so loading does not apply them twice.
        config = load_checkpoint(str(source)).config
        config["version"] = sevenn.__version__
        payload = {"config": config, "model_state_dict": model.state_dict()}
    elif kind == "mattersim":
        payload = {
            "model_name": model.model_name,
            "model_args": model.model.get_model_args(),
            "model": model.model.state_dict(),
        }
    else:
        payload = model.state_dict()
    torch.save(payload, target)


class _TrainingFrames:
    """Validate one native training frame at a time on demand."""

    def __init__(self, engine, potential, path, *, head=None):
        from canvas.train.dataset import FrameIndex

        self.head = head

        self.frames = FrameIndex(
            path, preserve_cartesian=bool(engine.params.get("foundation_head"))
        )
        self.params = engine.params
        self.potential = potential

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        from canvas.train.dataset import STRESS_KEYS

        frame = self.frames[index]
        params = self.params
        if self.head == 0 and not any(key in frame[0].info for key in STRESS_KEYS):
            # Replay may lack stress. Never mask a provided but invalid tensor.
            params = dict(params, compute_stress=False)
            frame = (*frame[:3], None)
        sample = _checked(frame, self.potential, params, self.frames.path)
        return sample if self.head is None else (*sample, self.head)


def _samples(engine, potential, path):
    """Require complete labels on every frame, without the parity report cap."""
    from canvas.io.extxyz import read_frames
    from canvas.train.dataset import unpack

    count = 0
    for frame in read_frames(path):
        yield _checked(unpack(frame), potential, engine.params, path)
        count += 1
    if not count:
        raise ValueError(f"No frames in {path}")


def _checked(frame, potential, params, path):
    """Resolve user label keys and check units and shapes."""
    cell, energy, forces, stress = frame
    potential.validate_structure(cell)
    if params.get("energy_key"):
        energy = float(cell.info[params["energy_key"]])
    if params.get("forces_key"):
        forces = np.asarray(cell.site_properties[params["forces_key"]])
    if forces.shape != (len(cell), 3) or not np.isfinite(forces).all():
        raise ValueError(f"Missing or invalid Cartesian forces in {path}")
    if not np.isfinite(energy):
        raise ValueError(f"Missing or invalid total energy in {path}")
    if params["compute_stress"] and not (
        np.isfinite(stress).all() and np.allclose(stress, stress.T)
    ):
        raise ValueError(f"Missing or invalid symmetric stress in {path}")
    return cell, energy, forces, stress


def fine_tune(engine):
    """Fit a trusted local checkpoint and reload the best validation epoch."""
    import torch

    kind = engine.potential_type
    params = engine.params
    context = _orb_precision() if kind == "orb" else nullcontext()
    with context, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(engine.random_seed)
        if kind == "nep" and not engine.is_finetune:
            from canvas.train.nep import initialize

            with TemporaryDirectory(dir=engine.output_dir) as folder:
                potential = initialize(engine, Path(folder) / "initial.nep")
        else:
            potential = get_potential(
                kind,
                model_path=engine.potential_path,
                device=params["compute_device"],
                dataset_type=params.get("dataset_type"),
                tensor_dtype=params["tensor_dtype"],
            )
        adapter = potential._native
        if adapter is None:
            raise ValueError(f"No differentiable graph adapter for {kind}")
        if kind == "deepmd":
            if engine.potential_path.suffix != ".pth" or params.get("dataset_type"):
                raise ValueError(
                    "DeepMD fine-tuning needs a single-head TorchScript .pth"
                )
            model = torch.jit.load(str(engine.potential_path), map_location="cpu")
        else:
            model = adapter.model
        if kind == "orb":
            model.requires_grad_(True)
        if params.get("streaming"):
            train = _TrainingFrames(engine, potential, engine.train_file)
        else:
            train = list(_samples(engine, potential, engine.train_file))
        valid = list(_samples(engine, potential, engine.valid_file))
        if kind == "nep":
            from canvas.train.nep import check_partitions

            test = (
                list(_samples(engine, potential, params["test_file"]))
                if params.get("test_file")
                else []
            )
            check_partitions(train, valid, test)
            del test
        return _fit(engine, adapter, model, train, valid)


def _fit(engine, adapter, model, train, valid):
    """Minimize per-frame weighted MSE with gradient accumulation over batches."""
    import torch

    kind = engine.potential_type
    params = engine.params
    stress = params["compute_stress"]
    weights = [params["energy_weight"], params["forces_weight"]]
    if stress:
        weights.append(params["stress_weight"])
    if not np.isfinite(weights).all() or min(weights) < 0 or max(weights) == 0:
        raise ValueError("Require finite nonnegative weights and a positive objective")
    optimizer_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    options = {}
    if params.get("weight_decay") is not None:
        options["weight_decay"] = params["weight_decay"]
    metadata = {}
    curves = {}
    if kind == "nep":
        metadata["optimizer"] = params["optimizer_type"]
        for key in ("loss_type", "lambda_1", "lambda_2", "snes_ranking", "scheduler"):
            if params.get(key) is not None:
                metadata[key] = params[key]
        if params["compute_device"] == "cpu" and not params.get("streaming"):
            model._geometry_budget = params.get("geometry_cache_mb", 64) * 1024**2
            model._training_geometry(
                frame[0] for subset in (train, valid) for frame in subset
            )
        if params["optimizer_type"] == "snes":
            for key in ("population_size", "population_batch", "initial_sigma"):
                metadata[key] = params[key]
        if not engine.is_finetune:
            from canvas.train.nep import calibrate

            metadata.update(calibrate(model, train, params.get("reference_energies")))
    optimizer = None
    if params["optimizer_type"] != "snes":
        optimizer = optimizer_cls[params["optimizer_type"]](
            model.parameters(), lr=params["learning_rate"], **options
        )

    def loss(frame, capture=None):
        """Use eV/atom, eV/Å and eV/Å³ for energy, force and stress residuals."""
        cell, energy, forces, sigma = frame
        e, f, s = _predict(kind, adapter, model, cell, stress)
        if capture is not None:
            capture.append(
                (
                    float(e.detach()),
                    f.detach().cpu().numpy().copy(),
                    s.detach().cpu().numpy().copy() if stress else None,
                )
            )
        if f.shape[-2:] != forces.shape:
            raise ValueError("Unexpected predicted force shape")
        value = weights[0] * ((e - energy) / len(cell)).square()
        if weights[1] and model.training and not f.requires_grad:
            raise ValueError("Checkpoint does not support force derivatives")
        value = value + weights[1] * (f - f.new_tensor(forces)).square().mean((-2, -1))
        if stress:
            if weights[2] and model.training and not s.requires_grad:
                raise ValueError("Checkpoint does not support stress derivatives")
            value = value + weights[2] * (s - s.new_tensor(sigma)).square().mean(
                (-2, -1)
            )
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite ML objective")
        return value

    rng = np.random.default_rng(engine.random_seed)
    order = np.arange(len(train))
    history = []
    prefix = engine.output_prefix or "canvas"
    extension = "pth" if kind == "deepmd" else kind
    destination = engine.output_dir / f"{prefix}_best.{extension}"
    if destination.resolve() in (
        engine.potential_path,
        engine.train_file,
        engine.valid_file,
        params.get("test_file"),
    ):
        raise ValueError("Fine-tuning output would overwrite an input")
    best = float("inf")
    with TemporaryDirectory(dir=engine.output_dir) as folder:
        checkpoint = Path(folder) / destination.name
        if kind == "nep":
            from canvas.train.nep import optimize

            history, best_epoch, saved, curves = optimize(
                engine, model, train, valid, loss, optimizer, checkpoint
            )
        else:
            from canvas.train.dataset import file_hash

            restart = engine.output_dir / f"{prefix}_{kind}_restart.pt"
            inputs = (engine.train_file, engine.valid_file, engine.potential_path)
            if restart.resolve() in (source.resolve() for source in inputs) or (
                params.get("test_file")
                and restart.resolve() == Path(params["test_file"]).resolve()
            ):
                raise ValueError("Restart would overwrite a training input")
            controls = (
                "dataset_type random_seed batch_size shuffle learning_rate "
                "optimizer_type weight_decay clip_grad config_weights energy_weight "
                "forces_weight stress_weight compute_stress energy_key forces_key "
                "early_stopping_patience"
            ).split()
            identity = (
                kind,
                [file_hash(path).hex() for path in inputs],
                {key: params.get(key) for key in controls},
            )
            if engine.restart_latest:
                if not restart.is_file():
                    raise FileNotFoundError(f"Missing fine-tuning restart: {restart}")
                state = torch.load(restart, map_location="cpu", weights_only=True)
                if state["identity"] != identity:
                    raise ValueError("Restart data, model or settings changed")
                history = state["history"]
                best_epoch = state["best_epoch"]
                if len(history) >= params["total_epochs"]:
                    raise ValueError("Increase total_epochs beyond the saved epoch")
                if len(history) - best_epoch >= params["early_stopping_patience"]:
                    raise ValueError("Training already reached early stopping")
                for name, weight in model.named_parameters():
                    if weight.dtype != state["model"][name].dtype:
                        raise ValueError("Restart tensor_dtype differs from model")
                model.load_state_dict(state["model"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                order = np.array(state["order"])
                rng.bit_generator.state = state["rng"]
                torch.set_rng_state(state["torch_rng"])
                best = history[best_epoch - 1][1]
                best_weights = state["best_weights"]
                del state
            saved = None
            for epoch in range(len(history) + 1, params["total_epochs"] + 1):
                if params["shuffle"]:
                    rng.shuffle(order)
                training = gradient_epoch(model, optimizer, train, order, loss, params)
                model.eval()
                predictions = []
                score = sum(loss(frame, predictions).item() for frame in valid) / len(
                    valid
                )
                history.append((training, score))
                if score < best:
                    best, best_epoch, saved = score, epoch, predictions
                    from copy import deepcopy

                    best_weights = deepcopy(model.state_dict())
                temporary = Path(folder) / restart.name
                torch.save(
                    dict(
                        identity=identity,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        history=history,
                        rng=rng.bit_generator.state,
                        order=order.tolist(),
                        torch_rng=torch.get_rng_state(),
                        best_epoch=best_epoch,
                        best_weights=best_weights,
                    ),
                    temporary,
                )
                temporary.replace(restart)
                if epoch - best_epoch >= params["early_stopping_patience"]:
                    break
            model.load_state_dict(best_weights, strict=True)
            model.eval()
            if saved is None:
                saved = []
                for frame in valid:
                    loss(frame, saved)
            _save(kind, model, engine.potential_path, checkpoint)
        if kind == "mattersim":
            # Verify all parameters and fixed buffers before deployment.
            restored = get_potential(
                kind, tensor_dtype=params["tensor_dtype"], model_path=checkpoint
            )._native.model.model
            state = restored.state_dict()
            serialized = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state.keys() != serialized["model"].keys() or any(
                not torch.equal(value, serialized["model"][key])
                for key, value in state.items()
            ):
                raise ValueError("MatterSim did not restore every model tensor")
        parity, metrics = engine._evaluate_model_accuracy(checkpoint)
        expected = {
            "energy": [item[0] / len(frame[0]) for item, frame in zip(saved, valid)],
            "force": np.concatenate([item[1] for item in saved]).ravel(),
        }
        if stress:
            expected["stress"] = np.asarray([item[2] for item in saved]).ravel()
        for key, values in expected.items():
            actual = parity[key + "_pred"]
            if key == "stress":
                actual = actual * GPA_TO_EV_A3
            if not np.allclose(actual, values, rtol=1e-5, atol=1e-6):
                delta = np.max(abs(actual - values))
                raise ValueError(
                    f"Reloaded {kind} changed validation {key} (max delta {delta:g})"
                )
        if kind == "nep" and params.get("test_file"):
            from canvas.train.nep_loss import report

            test_model = get_potential(
                kind, tensor_dtype=params["tensor_dtype"],
                model_path=checkpoint, device=params["compute_device"]
            )
            test = list(_samples(engine, test_model, params["test_file"]))
            score, errors = report(test_model._native, test, params)
            metadata.update(test_frames=len(test), test_loss=score)
            metadata.update({"test_rmse_" + k: v for k, v in errors.items()})
        checkpoint.replace(destination)
    return TrainResult(
        epochs=np.arange(1, len(history) + 1),
        train_loss=np.asarray(history)[:, 0],
        valid_loss=np.asarray(history)[:, 1],
        loss_components=curves,
        parity_data=parity,
        metrics=metrics,
        deployed_model_path=destination,
        is_finetune=engine.is_finetune,
        base_model_path=engine.potential_path,
        total_time=0.0,
        metadata={
            **metadata,
            "potential_type": kind,
            "best_epoch": best_epoch,
            "compute_device": params["compute_device"],
            "random_seed": engine.random_seed,
            "tensor_dtype": str(next(model.parameters()).dtype),
        },
    )


def gradient_epoch(model, optimizer, train, order, loss, params):
    """Accumulate equal per-frame contributions over shuffled minibatches."""
    import torch

    size = params["batch_size"]
    model.train()
    total = 0.0
    for start in range(0, len(train), size):
        indices = order[start : start + size]
        optimizer.zero_grad()
        for index in indices:
            frame = train[index]
            value = loss(frame)
            if params.get("config_weights"):
                from canvas.train.dataset import frame_weight

                value = value * frame_weight(frame[0], params)
            total += value.item()
            (value / len(indices)).backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            params.get("clip_grad", float("inf")),
            error_if_nonfinite=True,
        )
        optimizer.step()
    return total / len(train)
