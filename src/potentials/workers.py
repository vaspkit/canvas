"""Process-local reconstruction, identity and ordered inference for potentials."""

import pickle


def _mace_state(potential):
    """Identify mutable state that cannot be transferred by reloading a file.

    Torch version counters detect optimizer and in-place changes. Include
    buffers as well as trainable weights and reject process-local callbacks.
    """
    calc = potential._calculator
    models = []
    for model in calc.models:
        for layer in model.modules():
            if (layer._forward_hooks or layer._forward_pre_hooks
                    or layer._backward_hooks or layer._backward_pre_hooks):
                return None
        tensors = (*model.parameters(), *model.buffers())
        models.append((
            id(model), model.training,
            tuple((id(t), t._version, t.device, t.dtype) for t in tensors),
        ))
    return (
        tuple(models), calc.head, calc.energy_units_to_eV, calc.length_units_to_A,
        tuple(getattr(calc, "available_heads", ())),
        getattr(potential, "dataset_type", None), getattr(potential, "device", None),
        getattr(potential, "dtype", None), pickle.dumps(getattr(potential, "config", {})),
        pickle.dumps(getattr(potential, "calculator_kwargs", {})),
    )


def _potential_recipe(potential):
    """Transfer lightweight model configuration rather than initialized torch state."""
    from canvas.potentials.mlip.hyff import HyFFPotential
    from canvas.potentials.mlip.mace import MACEPotential

    if str(getattr(potential, "device", "cpu")).lower() != "cpu":
        raise ValueError("A GPU calculator cannot be sent to CPU workers")
    if isinstance(potential, HyFFPotential):
        if type(potential) is not HyFFPotential or _custom_evaluation(potential):
            raise ValueError("Use num_workers=1 for custom HyFF evaluators")
        potential.verify_files()
        return ("hyff", str(potential.model_path), potential.checkpoint_fingerprint)
    if isinstance(potential, MACEPotential):
        state = _mace_state(potential)
        if (type(potential) is not MACEPotential or state is None
                or state != getattr(potential, "_worker_state", None)
                or _custom_evaluation(potential)):
            raise ValueError(
                "MACE weights, hooks or configuration changed. Reload the "
                "original model or run with num_workers=1."
            )
        loaded = potential._checkpoint_model_file()
        if potential._model_file_digest(potential.model_path) != loaded["sha256"]:
            raise ValueError(
                "Potential file differs from loaded weights; reload the model "
                "before creating CPU workers"
            )
        return (
            "mace",
            dict(
                model_path=str(potential.model_path),
                device="cpu",
                dtype=potential.dtype,
                dataset_type=potential.dataset_type,
                **potential.calculator_kwargs,
            ),
            loaded,
        )
    try:
        return ("pickle", pickle.dumps(potential))
    except (TypeError, pickle.PickleError, AttributeError) as error:
        raise ValueError(
            "Parallel force workers require a serializable potential"
        ) from error


def load_worker_potential(recipe):
    """Recover the same calculator and reject changed weights."""
    if recipe[0] == "hyff":
        from canvas.potentials.mlip.hyff import HyFFPotential

        candidate = HyFFPotential(model_path=recipe[1], device="cpu")
        if candidate.checkpoint_fingerprint != recipe[2]:
            raise ValueError("Worker loaded a different HyFF model or package")
        return candidate
    if recipe[0] == "mace":
        from canvas.potentials.mlip.mace import MACEPotential

        candidate = MACEPotential(**recipe[1])
        if candidate._checkpoint_model_file() != recipe[2]:
            raise ValueError("Worker loaded a different potential artifact")
        return candidate
    else:
        return pickle.loads(recipe[1])


def _force_batch(potential, structures, batched):
    """Return forces in input order and fail explicitly on unsupported batching."""
    if batched:
        method = getattr(potential, "compute_batch_forces", None)
        if method is None:
            raise ValueError("This potential does not implement batched forces")
        rows = method(structures)
        if len(rows) != len(structures):
            raise ValueError("Incomplete force batch")
        return rows
    from canvas.potentials.mlip.mace import MACEPotential

    if type(potential) is MACEPotential and not any(
        name in potential.__dict__ for name in ("compute", "compute_batch_forces")
    ):
        return [potential._compute_force_only(structure) for structure in structures]
    return [potential.compute(structure)[1] for structure in structures]


def _custom_evaluation(potential):
    return any(name in vars(potential) for name in (
        "compute", "compute_batch", "compute_batch_forces", "_predict",
        "_compute_force_only",
    ))


def _force_pool_identity(potential, recipe):
    """Certify unchanged built-in LJ or MACE state before reusing loaded workers.

    Arbitrary calculators may be stateful, so they retain per-call pools.
    The identity is process-local and is never used as a result-cache key.
    """
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
    from canvas.potentials.mlip.mace import MACEPotential

    if type(potential) is LennardJonesPotential and not _custom_evaluation(potential):
        # The built-in LJ law has no trajectory state. Its serialized recipe
        # includes the shifted cutoff, precision and all potential parameters.
        return recipe
    if type(potential) is not MACEPotential or _custom_evaluation(potential):
        return None
    calculator = potential._calculator
    if (
        getattr(calculator, "model_type", None) != "MACE"
        or getattr(calculator, "use_compile", False)
        or not hasattr(calculator, "head")
    ):
        return None
    state = _mace_state(potential)
    if state is None:
        return None
    # _potential_recipe has just verified the loaded artifact. Avoid a
    # second full read of the checkpoint for each reuse of the worker pool.
    digest = (
        recipe[2]["sha256"] if recipe[0] == "mace"
        else potential._model_file_digest(potential.model_path)
    )
    return pickle.dumps(recipe), digest, state
