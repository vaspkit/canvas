"""Validated execution resources and bounded independent force evaluation.

Parallel workers never write simulation outputs or checkpoints. The parent
consumes results in input order and retains the original finite-difference and
persistence algorithms. Spawned CPU workers initialize their own calculators;
CUDA contexts and mutable calculators are never shared between workers.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
import hashlib
import multiprocessing
import os
import pickle
import sys
import warnings

from canvas.io.schema import EXECUTION_SPECS

_CURRENT_EXECUTION = ContextVar("canvas_execution", default={})
_CURRENT_FORCE_SESSION = ContextVar("canvas_force_session", default=None)
_WORKER_POTENTIAL = None
_WORKER_LIMITS = None


def resolve_execution_params(params=None):
    """Validate resources without coercing fractions, booleans or bad strings."""
    params = params or {}
    values = {}
    for spec in EXECUTION_SPECS:
        value = params.get(spec.name, spec.default)
        if value is None and spec.name == "cpu_threads":
            values[spec.name] = None
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{spec.name} must be a positive integer")
        values[spec.name] = value
    return values


def validate_execution_support(params, task=None):
    """Reject unavailable execution modes before calculator construction."""
    resources = resolve_execution_params(params)
    tasks = [task] if task else params.get("task_type", [])
    if isinstance(tasks, str):
        tasks = tasks.replace("->", " ").replace(",", " ").split()
    parallel = resources["num_workers"] > 1
    batched = resources["inference_batch"] > 1
    if not parallel and not batched:
        return resources
    supported = {
        "phonon",
        "harmonic",
        "qha",
        "quasiharmonic",
        "quasi_harmonic",
        "thermal_expansion",
        "unfolding",
        "phonon_unfold",
        "phonon_unfolding",
        "ebs",
    }
    if not parallel and tasks and all(
        str(name).lower() in ("neb", "ci_neb", "climbing_image", "transition_state", "validation")
        for name in tasks
    ):
        return resources
    if not tasks or any(str(name).lower() not in supported for name in tasks):
        raise ValueError(
            "num_workers/inference_batch above one currently require "
            "finite-displacement phonon, QHA or unfolding tasks. NEB and "
            "validation also allow inference_batch with one worker."
        )
    method = str(params.get("phonon_method", params.get("method", "fd"))).lower()
    if method not in ("fd", "finite_displacement"):
        raise ValueError(
            "Parallel/batched force evaluation is not implemented "
            "for TDEP; use num_workers=1 and inference_batch=1"
        )
    device = str(params.get("compute_device", "cpu")).lower()
    if parallel and device != "cpu":
        raise ValueError(
            "GPU force evaluation requires num_workers=1; use "
            "inference_batch for independent GPU configurations"
        )
    return resources


@contextmanager
def execution_context(params=None):
    """Apply and restore CPU thread limits without modifying environment files."""
    resources = resolve_execution_params(params)
    token = _CURRENT_EXECUTION.set(resources)
    threads = resources["cpu_threads"]
    old_torch_threads = None
    limits = None
    try:
        if threads is not None:
            try:
                from threadpoolctl import threadpool_limits
            except ImportError as error:
                raise ImportError("cpu_threads requires threadpoolctl") from error
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None:
                old_torch_threads = torch.get_num_threads()
                torch.set_num_threads(threads)
            limits = threadpool_limits(limits=threads)
        yield resources
    finally:
        if limits is not None:
            limits.restore_original_limits()
        if old_torch_threads is not None:
            sys.modules["torch"].set_num_threads(old_torch_threads)
        _CURRENT_EXECUTION.reset(token)


def _potential_recipe(potential):
    """Transfer lightweight model configuration rather than initialized torch state."""
    from canvas.potentials.mace import MACEPotential
    from canvas.potentials.hyff import HyFFPotential

    if isinstance(potential, (MACEPotential, HyFFPotential)):
        if potential.device != "cpu":
            raise ValueError("A GPU calculator cannot be sent to CPU workers")
        loaded = potential._checkpoint_model_file()
        if potential._model_file_digest(potential.model_path) != loaded["sha256"]:
            raise ValueError(
                "Potential file differs from loaded weights; reload the model "
                "before creating CPU workers"
            )
        if isinstance(potential, HyFFPotential):
            return (
                "hyff",
                dict(model_path=str(potential.model_path), device="cpu"),
                loaded,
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


def _initialize_force_worker(recipe, threads):
    """Construct one process-local potential and keep thread limits active."""
    global _WORKER_POTENTIAL, _WORKER_LIMITS
    _WORKER_LIMITS = execution_context({"cpu_threads": threads})
    _WORKER_LIMITS.__enter__()
    if recipe[0] == "mace":
        from canvas.potentials.mace import MACEPotential

        candidate = MACEPotential(**recipe[1])
        if candidate._checkpoint_model_file() != recipe[2]:
            raise ValueError("Worker loaded a different potential artifact")
        _WORKER_POTENTIAL = candidate
    elif recipe[0] == "hyff":
        from canvas.potentials.hyff import HyFFPotential

        candidate = HyFFPotential(**recipe[1])
        if candidate._checkpoint_model_file() != recipe[2]:
            raise ValueError("Worker loaded a different potential artifact")
        _WORKER_POTENTIAL = candidate
    else:
        _WORKER_POTENTIAL = pickle.loads(recipe[1])


def _force_batch(potential, structures, batched):
    """Return forces in input order and fail explicitly on unsupported batching."""
    if batched:
        method = getattr(potential, "compute_batch_forces", None)
        if method is None:
            raise ValueError("This potential does not implement batched forces")
        return method(structures)
    from canvas.potentials.mace import MACEPotential

    if type(potential) is MACEPotential and not any(
        name in potential.__dict__ for name in ("compute", "compute_batch_forces")
    ):
        return [potential._compute_force_only(structure) for structure in structures]
    return [potential.compute(structure)[1] for structure in structures]


def _worker_force_batch(payload):
    structures, batched = payload
    return _force_batch(_WORKER_POTENTIAL, structures, batched)


@contextmanager
def _force_worker_session(potential):
    """Own a lazy worker pool for one workflow, never across workflow runs."""
    session = dict(potential=potential, pool=None, identity=None, resources=None)
    token = _CURRENT_FORCE_SESSION.set(session)
    try:
        yield
    finally:
        _CURRENT_FORCE_SESSION.reset(token)
        if session["pool"] is not None:
            session["pool"].shutdown(wait=True, cancel_futures=True)


def _force_pool_identity(potential, recipe):
    """Certify unchanged standard MACE state before reusing loaded workers.

    Arbitrary calculators may be stateful, so they retain per-call pools.
    The identity is process-local and is never used as a result-cache key.
    """
    from canvas.potentials.mace import MACEPotential

    if type(potential) is not MACEPotential or any(
        name in potential.__dict__ for name in ("compute", "compute_batch_forces")
    ):
        return None
    calculator = potential._calculator
    if (
        getattr(calculator, "model_type", None) != "MACE"
        or getattr(calculator, "use_compile", False)
        or not hasattr(calculator, "head")
    ):
        return None
    digest = hashlib.sha256()
    with open(potential.model_path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    parameters = tuple(
        (id(model), tuple((id(p), p._version) for p in model.parameters()))
        for model in calculator.models
    )
    return (
        pickle.dumps(recipe),
        digest.digest(),
        calculator.head,
        parameters,
        calculator.energy_units_to_eV,
        calculator.length_units_to_A,
    )


@contextmanager
def force_evaluator(potential, params=None):
    """Yield an ordered, bounded map over independent structure forces.

    A batch contains at most inference_batch configurations; at most num_workers
    batches are queued. Thus checkpoint resume and early failures do not require
    materializing every displaced supercell or every force result in memory.
    """
    values = {**_CURRENT_EXECUTION.get(), **(params or {})}
    resources = resolve_execution_params(values)
    workers = resources["num_workers"]
    size = resources["inference_batch"]
    batched = size > 1
    if workers > 1 and str(getattr(potential, "device", "cpu")) != "cpu":
        raise ValueError("GPU calculators require num_workers=1")
    if batched:
        if not callable(getattr(potential, "compute_batch_forces", None)):
            raise ValueError("inference_batch requires a batched-force potential")
        potential.validate_batch_forces()
    pool = None
    shared_session = None
    outstanding = set()
    with execution_context(resources):
        try:
            if workers > 1:
                threads = resources["cpu_threads"] or 1
                if workers * threads > (os.cpu_count() or 1):
                    warnings.warn(
                        "num_workers * cpu_threads exceeds available "
                        "logical CPUs; oversubscription may reduce speed.",
                        UserWarning,
                        stacklevel=2,
                    )
                recipe = _potential_recipe(potential)
                session = _CURRENT_FORCE_SESSION.get()
                if session is not None and session["potential"] is potential:
                    identity = _force_pool_identity(potential, recipe)
                    if identity is not None:
                        if session["identity"] not in (None, identity):
                            raise RuntimeError(
                                "MACE model or configuration changed during "
                                "the active force-worker workflow."
                            )
                        if session["resources"] in (None, (workers, threads)):
                            shared_session = session
                            pool = session["pool"]
                            session["identity"] = identity
                            session["resources"] = (workers, threads)
                if pool is None:
                    pool = ProcessPoolExecutor(
                        max_workers=workers,
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=_initialize_force_worker,
                        initargs=(recipe, threads),
                    )
                    if shared_session is not None:
                        shared_session["pool"] = pool

            def submit(batch):
                future = pool.submit(_worker_force_batch, (batch, batched))
                outstanding.add(future)
                return future

            def evaluate(structures):
                iterator = iter(structures)

                def next_batch():
                    return list(islice(iterator, size))

                if pool is None:
                    while batch := next_batch():
                        yield from _force_batch(potential, batch, batched)
                    return
                pending = deque()
                for _ in range(workers):
                    batch = next_batch()
                    if batch:
                        pending.append(submit(batch))
                while pending:
                    future = pending.popleft()
                    result = future.result()
                    outstanding.discard(future)
                    batch = next_batch()
                    if batch:
                        pending.append(submit(batch))
                    yield from result

            yield evaluate
        except BaseException:
            # A failed session must not hand a damaged pool to the next volume.
            if shared_session is not None and pool is not None:
                shared_session["pool"] = None
                pool.shutdown(wait=True, cancel_futures=True)
                pool = None
            raise
        finally:
            for future in outstanding:
                future.cancel()
            unfinished = [future for future in outstanding if not future.cancelled()]
            if unfinished:
                wait(unfinished)
            if pool is not None and shared_session is None:
                pool.shutdown(wait=True, cancel_futures=True)
