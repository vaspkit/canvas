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
from functools import partial
from itertools import islice
import multiprocessing
from multiprocessing.util import Finalize
import os
import sys
from time import monotonic_ns
from types import FunctionType

from canvas.core import mpi
from canvas.core.parameters import EXECUTION_SPECS
from canvas.potentials.workers import (
    _force_batch, _force_pool_identity, _potential_recipe, load_worker_potential,
)

_CURRENT_EXECUTION = ContextVar("canvas_execution", default={})
_CURRENT_FORCE_SESSION = ContextVar("canvas_force_session", default=None)
_WORKER_POTENTIAL = None
_WORKER_LIMITS = None


def available_cpus():
    """Return the current CPU budget, including affinity and job allocations."""
    candidates = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        candidates.append(len(os.sched_getaffinity(0)))
    for key in ("SLURM_CPUS_PER_TASK", "PBS_NP"):
        value = os.environ.get(key, "")
        if value.isdecimal() and int(value) > 0:
            candidates.append(int(value))
    return min(candidates)


def resolve_execution_params(params=None):
    """Validate resources without coercing fractions, booleans or bad strings."""
    params = params or {}
    values = {}
    for spec in EXECUTION_SPECS:
        value = params.get(spec.name, spec.default)
        if spec.name == "q_workers" and value is None:
            if "CANVAS_Q_WORKERS" not in os.environ:
                continue
            raw = os.environ["CANVAS_Q_WORKERS"]
            if not raw.isdecimal():
                raise ValueError("CANVAS_Q_WORKERS must be a positive integer")
            value = int(raw)
        if spec.name == "parallel_backend":
            if not isinstance(value, str) or value not in spec.choices:
                raise ValueError(f"parallel_backend must be one of {spec.choices}")
        elif value is None and spec.name == "cpu_threads":
            pass
        elif type(value) is not int or value < 1:
            raise ValueError(f"{spec.name} must be a positive integer")
        values[spec.name] = value
    mpi.resolve(values)
    q_workers = values.get("q_workers", 1)
    if q_workers > 1 and (mpi.size() < 2 or q_workers > (values["cpu_threads"] or 1)):
        if not mpi.in_worker():
            raise ValueError("q_workers > 1 requires MPI and q_workers <= cpu_threads")
    workers = values["num_workers"]
    if values["parallel_backend"] == "serial" and workers != 1:
        raise ValueError("parallel_backend=serial requires num_workers=1")
    if values["parallel_backend"] == "multiprocessing" and workers == 1:
        raise ValueError("parallel_backend=multiprocessing requires num_workers > 1")
    requested = workers * (values["cpu_threads"] or 1)
    available = available_cpus()
    if requested > available:
        raise ValueError(
            f"num_workers * cpu_threads requests {requested} CPUs, "
            f"but only {available} are available"
        )
    if workers > 1 and _WORKER_LIMITS is not None:
        raise ValueError("Nested CANVAS worker pools are not supported")
    return values


def current_execution(params=None):
    """Resolve explicit settings over the current controller's resources."""
    return resolve_execution_params({**_CURRENT_EXECUTION.get(), **(params or {})})


# Capabilities describe independent jobs. A trajectory step, an optimizer
# iteration and a self-consistency update remain sequential barriers.
_WORKER_TASKS = frozenset({
    "phonon", "qha", "unfolding", "anharmonic", "sscha", "eos", "soec",
    "toec", "gsfe", "neb", "akmc", "mc", "crystor", "atomistic",
})
_BATCH_TASKS = (_WORKER_TASKS - {"akmc", "crystor", "atomistic"}) | {
    "validation",
}


def _validate_branch(task, p, workers, batched):
    """Check resource requests against the physical branch before evaluation."""
    model = str(p.get("potential_type", "mace")).lower()
    if model == "vasp" and task == "eos" and not p.get("relax_atoms") and not batched:
        return  # Existing isolated VASP job directories and launcher.
    if model in ("vasp", "gpw"):
        raise ValueError(f"{model} does not support this parallel calculation")
    if workers > 1 and task not in _WORKER_TASKS:
        raise ValueError(f"{task} does not support num_workers > 1")
    if batched and task not in _BATCH_TASKS:
        raise ValueError(f"{task} requires inference_batch=1")
    if task in ("soec", "toec", "eos"):
        if batched and p.get("relax_atoms", True):
            raise ValueError("Independent ionic relaxations require inference_batch=1")
        if task == "soec" and (p.get("temperature_k", 0)
                               or p.get("thermal_temperatures")):
            raise ValueError("Thermal SOEC requires serial execution")
    if task == "gsfe":
        if p.get("calc_polarization"):
            raise ValueError("GSFE polarization tracking requires serial execution")
        if batched and p.get("relax_mode", "relax_z") not in ("clamped", "rigid"):
            raise ValueError("GSFE batching requires clamped or rigid sliding")
    if (task in ("phonon", "qha") and not p.get("input_fc_file")
            and workers > 1 and p.get("derivative_method") == "autodiff"):
        raise ValueError("FC2 autodiff requires num_workers=1")
    if (task in ("soec", "toec", "anharmonic")
            and p.get("derivative_method") == "autodiff"):
        raise ValueError(f"{task} autodiff requires serial execution")
    if batched and (
        task == "phonon" and p.get("input_fc_file")
        or task == "anharmonic" and p.get("input_fc2_file") and p.get("input_fc3_file")
    ):
        raise ValueError("Imported force constants require inference_batch=1")
    if task == "phonon":
        method = p.get("phonon_method", p.get("method", "fd"))
        if (str(method).lower() == "tdep"
                and p.get("tdep_mode", "stochastic") != "stochastic"):
            raise ValueError("A continuous TDEP MD trajectory requires serial execution")
    if task == "mc":
        mode = p.get("mc_mode")
        if p.get("auto_convergence"):
            if p.get("replica_exchange") or p.get("scan_restart"):
                raise ValueError("MC convergence requires independent scalar replicas")
            if not batched and mode in ("gcmc", "npt", "vcsgc", "gibbs"):
                return
        if not (mode == "kmc" or mode == "pt" and not p.get("relax_substeps")
                or mode == "gcmc" and p.get("trial_count", 1) >= 2
                and not p.get("replica_exchange")):
            raise ValueError("Parallel MC needs independent PT, KMC or GCMC trials")
    if task == "crystor":
        if (p.get("search_strategy", "airss") != "airss"
                or p.get("group_sampling") == "adaptive"
                or p.get("stop_on_target_phases", True)
                or not p.get("relax_atoms", True) or model not in ("mace", "lj")):
            raise ValueError(
                "Parallel Crystor requires AIRSS, MACE or LJ, relax_atoms=true "
                "and stop_on_target_phases=false"
            )
    if task == "atomistic" and (
        p.get("method") not in ("ti", "umbrella") or p.get("collective_variables")
    ):
        raise ValueError("Parallel atomistic tasks require scalar TI or umbrella windows")
    key = {"crystor": "quench_workers", "atomistic": "window_workers"}.get(task)
    if key and p.get(key, 1) not in (1, workers):
        raise ValueError(f"{key} conflicts with num_workers")


def validate_execution_support(params, task=None):
    """Reject unavailable execution modes before calculator construction."""
    from canvas.io.json_config import canonical_task

    resources = resolve_execution_params(params)
    workers = resources["num_workers"]
    batched = resources["inference_batch"] > 1
    distributed = resources["parallel_backend"] == "mpi"
    if distributed or resources["parallel_backend"] == "serial":
        for field in ("quench_workers", "vibration_workers", "window_workers"):
            if params.get(field, 1) != 1:
                mode = resources["parallel_backend"]
                raise ValueError(f"parallel_backend={mode} conflicts with {field}")
    if workers == 1 and not batched and not distributed:
        return resources
    device = str(params.get("compute_device", "cpu")).lower()
    if (workers > 1 or distributed) and device != "cpu":
        raise ValueError("GPU force evaluation requires num_workers=1")
    tasks = [task] if task else params.get("task_type", [])
    if isinstance(tasks, str):
        tasks = tasks.replace("->", " ").replace(",", " ").split()
    if not tasks:
        raise ValueError("Parallel execution requires a task_type")
    for name in tasks:
        scoped = params.get("__task_parameters__", {}).get(name, {})
        key = str(name).lower()
        if key == "harmonic":  # Historical execution-layer spelling.
            key = "phonon"
        if key not in _WORKER_TASKS and key not in _BATCH_TASKS:
            key = canonical_task(key)
        settings = {**params, **scoped}
        if distributed:
            if resources.get("q_workers", 1) > 1 and key not in ("phonon", "qha"):
                raise ValueError(f"{key} does not support concurrent q blocks")
            if key not in {"phonon", "qha", "anharmonic", "unfolding", "sscha",
                           "soec", "toec", "eos", "neb", "gsfe"}:
                raise ValueError(f"{key} does not support MPI task distribution")
            if str(settings.get("potential_type", "mace")).lower() not in ("mace", "lj"):
                raise ValueError("MPI supports CPU MACE and LJ potentials only")
        _validate_branch(key, settings, max(workers, mpi.size()), batched)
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
            # A numeric worker should not load a neural-network runtime
            # merely to solve a small matrix. Child-only environment limits
            # cover libraries first imported after the initializer returns.
            torch = sys.modules.get("torch")
            if _WORKER_LIMITS is None and torch is None:
                try:
                    import torch
                except ImportError:
                    torch = None
            if torch is not None:
                old_torch_threads = torch.get_num_threads()
                torch.set_num_threads(threads)
            # Retain stricter per-library limits explicitly set by the caller.
            bounds = {"openmp": threads, "blas": threads}
            for prefix, variable in (("libopenblas", "OPENBLAS_NUM_THREADS"),
                                     ("libmkl_rt", "MKL_NUM_THREADS")):
                value = os.environ.get(variable, "")
                if value.isdecimal() and int(value) > 0:
                    bounds[prefix] = min(int(value), threads)
            limits = threadpool_limits(limits=bounds)
        if resources["num_workers"] > 1 and _CURRENT_FORCE_SESSION.get() is None:
            # Bound reuse to one outer task, including ordinary ordered maps.
            # A controller can enter nested thread scopes without losing its pool.
            with _force_worker_session(None):
                yield resources
        else:
            yield resources
    finally:
        if limits is not None:
            limits.restore_original_limits()
        if old_torch_threads is not None:
            sys.modules["torch"].set_num_threads(old_torch_threads)
        _CURRENT_EXECUTION.reset(token)


def _initialize_limits(threads):
    """Limit libraries loaded both before and after process initialization."""
    global _WORKER_LIMITS
    os.environ["OMP_NUM_THREADS"] = str(threads)
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        bound = os.environ.get(key, "")
        if not bound.isdecimal() or not 0 < int(bound) <= threads:
            os.environ[key] = str(threads)
    _WORKER_LIMITS = execution_context({"cpu_threads": threads})
    _WORKER_LIMITS.__enter__()
    # Exit before module globals are cleared by the child interpreter.
    Finalize(None, _WORKER_LIMITS.__exit__, (None, None, None), exitpriority=10)


def _initialize_force_worker(recipe, threads):
    """Construct one process-local potential and keep thread limits active."""
    global _WORKER_POTENTIAL
    _initialize_limits(threads)
    _WORKER_POTENTIAL = load_worker_potential(recipe)


_WORKER_FUNCTION = None
_TRACE = ContextVar("canvas_execution_trace", default=None)


@contextmanager
def observe_execution(callback):
    """Send per-job timing and ownership to a parent-only diagnostic callback.

    Job indices start at zero in each ordered map. No callback, file handle or
    runtime metadata travels in a scientific result or a checkpoint.
    """
    token = _TRACE.set(callback)
    try:
        yield
    finally:
        _TRACE.reset(token)


def _timed(fn, item):
    start = monotonic_ns()
    result = fn(item)
    return result, os.getpid(), start, monotonic_ns()


def _bounded_results(pool, fn, items, limit, outstanding):
    """Commit jobs in input order with at most one pending job per worker."""
    iterator = enumerate(items)
    trace = _TRACE.get()
    if trace is not None:
        fn = partial(_timed, fn)
    pending = deque()

    def submit():
        for index, item in iterator:
            future = pool.submit(fn, item)
            outstanding.add(future)
            pending.append((index, future))
            return

    for _ in range(limit):
        submit()
    while pending:
        index, future = pending.popleft()
        try:
            result = future.result()
        except Exception as error:
            if hasattr(error, "add_note"):
                error.add_note(f"CANVAS ordered job index {index}")
            raise
        finally:
            outstanding.discard(future)
        if trace is not None:
            result, pid, start, stop = result
            trace(dict(index=index, pid=pid, start_ns=start, stop_ns=stop))
        yield result
        submit()


def _initialize_map(function, recipe, threads):
    """Transfer immutable context once per worker, never once per q point."""
    global _WORKER_FUNCTION
    if recipe is None:
        _initialize_limits(threads)
        _WORKER_FUNCTION = function
    else:
        _initialize_force_worker(recipe, threads)
        _WORKER_FUNCTION = partial(function, _WORKER_POTENTIAL)


def _apply_item(item):
    return _WORKER_FUNCTION(item)


def ordered_map(function, items, params=None):
    """Lazily map a picklable unary function over independent CPU jobs."""
    return _map(function, items, params, None)


def _ordered_histories(potential, function, jobs, params, cell, steps):
    """Avoid cold launches for short fixed-population LJ replicas only.

    The proxy counts ordered atom pairs across all steps and replicas.
    It is a dispatch hint, never an interaction cutoff or sampling limit.
    """
    from canvas.potentials.empirical.lennard_jones import LennardJonesPotential
    from canvas.potentials.workers import _custom_evaluation

    small = (type(potential) is LennardJonesPotential
             and not _custom_evaluation(potential)
             and steps * cell.num_atoms**2 <= 1024)
    return _ordered_blocks(function, jobs, small=small, params=params,
                           potential=potential)


def _ordered_blocks(function, blocks, *, small, params=None, potential=None):
    """Use the original partition even when auto avoids a cold spawn."""
    resources = current_execution(params)
    scope = _CURRENT_FORCE_SESSION.get()
    warm = scope is not None and scope["pool"] is not None and not scope["busy"]
    if (not small or warm or resources["parallel_backend"] != "auto"
            or resources["num_workers"] == 1):
        return list(_map(function, blocks, resources, potential))

    if potential is not None:
        function = partial(function, potential)

    # Limits are already applied by the outer execution context. Only the
    # logical worker count changes, to avoid recursively splitting a block.
    serial = dict(resources, num_workers=1)
    if potential is not None:
        # Native Python callers need not have entered a thread limit scope.
        serial["cpu_threads"] = resources["cpu_threads"] or 1
    with execution_context(serial):
        trace = _TRACE.get()
        if trace is None:
            return list(map(function, blocks))
        results = []
        for index, item in enumerate(blocks):
            result, pid, start, stop = _timed(function, item)
            trace(dict(index=index, pid=pid, start_ns=start, stop_ns=stop))
            results.append(result)
        return results


def ordered_q_map(function, items, params=None):
    """Schedule independent q points, retaining the solver's serial block sizes."""
    session = mpi.current()
    if session is None:
        return ordered_map(function, items, params)
    resources = current_execution(params)
    return session.ordered(function, items, resources, None, q_points=True)


def ordered_potential_map(potential, function, items, params=None):
    """Map function(local_potential, item) without serializing loaded models."""
    return _map(function, items, params, potential)


def _map(function, items, params, potential):
    resources = current_execution(params)
    workers = resources["num_workers"]
    if mpi.current():
        yield from mpi.current().ordered(function, items, resources, potential)
        return
    if workers == 1:
        if potential is not None:
            function = partial(function, potential)
        yield from map(function, items)
        return
    # Module functions travel by name. A bound solver may own an entire IFC
    # tensor and must still be installed once per child, not sent per q point.
    shared = isinstance(function, FunctionType) and not function.__closure__
    if shared:
        apply = function if potential is None else partial(_with_model, function)
    else:
        apply = _apply_item
    with _worker_pool(potential, resources, None if shared else function) as pool:
        yield from _bounded_results(pool, apply, items, workers, set())


def _with_model(function, value):
    return function(_WORKER_POTENTIAL, value)


@contextmanager
def _worker_pool(potential, resources, initializer_fn=None):
    """Borrow an idle, compatible pool or own a temporary one for this map.

    No object carrying a live calculator crosses the process boundary. Recheck
    the model before every lease, including when the pool is already warm.
    """
    workers = resources["num_workers"]
    if workers == 1:
        yield None
        return
    threads = resources["cpu_threads"] or 1
    key = (workers, threads, os.getcwd())
    scope = _CURRENT_FORCE_SESSION.get()
    if scope is not None and (
        scope["busy"] or initializer_fn is not None
        or scope["resources"] not in (None, key)
        or (potential is not None and scope["potential"] is not None
            and potential is not scope["potential"])
    ):
        scope = None
    pool = None
    try:
        recipe = None if potential is None else _potential_recipe(potential)
        if scope is not None and potential is not None:
            identity = _force_pool_identity(potential, recipe)
            if identity is None:
                scope = None
            elif scope["identity"] is not None and scope["identity"] != identity:
                raise RuntimeError("Model or configuration changed during "
                                   "the active force-worker workflow.")
            else:
                if scope["pool"] is not None and scope["identity"] is None:
                    # Upgrade a pool without a calculator. Never use an old
                    # uninitialized worker for the first potential evaluation.
                    scope["pool"].shutdown(wait=True, cancel_futures=True)
                    scope["pool"] = None
                scope["identity"] = identity
                scope["potential"] = potential
        if scope is not None:
            scope["busy"] = True
            pool = scope["pool"]
        if pool is None:
            if initializer_fn is not None:
                init, args = _initialize_map, (initializer_fn, recipe, threads)
            elif recipe is not None:
                init, args = _initialize_force_worker, (recipe, threads)
            else:
                init, args = _initialize_limits, (threads,)
            pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init,
                initargs=args,
            )
            if scope is not None:
                scope.update(pool=pool, resources=key)
        yield pool
    except BaseException:
        # An unfinished generator or a failed preflight must not leak work
        # into a later scientific stage.
        if scope is not None:
            pool = scope["pool"]
            scope.update(pool=None, busy=False)
            scope = None
        raise
    finally:
        if scope is not None:
            scope["busy"] = False
        elif pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


@contextmanager
def _force_worker_session(potential):
    """Own a lazy worker pool for one workflow, never across workflow runs."""
    session = dict(potential=potential, pool=None, identity=None, resources=None,
                   busy=False)
    token = _CURRENT_FORCE_SESSION.set(session)
    try:
        yield
    finally:
        _CURRENT_FORCE_SESSION.reset(token)
        if session["pool"] is not None:
            session["pool"].shutdown(wait=True, cancel_futures=True)


@contextmanager
def reuse_force_workers(potential):
    """Share a calculation's existing pool with its own subordinate stages."""
    session = _CURRENT_FORCE_SESSION.get()
    if session is not None and (
        session["potential"] is potential or session["potential"] is None
    ):
        yield
    else:
        with _force_worker_session(potential):
            yield


def _energy_batch(potential, structures, batched):
    if batched:
        rows = potential.compute_batch(structures, compute_forces=False,
                                       compute_stress=False)
    else:
        rows = [potential.compute(s) for s in structures]
    if len(rows) != len(structures):
        raise ValueError("Incomplete energy batch")
    return [float(row[0]) for row in rows]


def _properties(potential, structures, batched, *, compute_stress):
    """Keep total eV, Cartesian forces (N,3) and optional Cauchy stress (3,3)."""
    if batched:
        rows = potential.compute_batch(structures, compute_stress=compute_stress)
        if len(rows) != len(structures):
            raise ValueError("Incomplete property batch")
        return rows
    return [potential.compute(cell) for cell in structures]


def _mpi_inference_batches(iterator, size, ranks):
    """Balance one wave of MACE frames across ranks or local workers.

    A width is an upper bound, not a required graph size. When a final
    wave would leave a rank empty, split consecutive frames into groups
    differing by at most one. Do not pad, duplicate or reorder frames.
    """
    while wave := list(islice(iterator, size * ranks)):
        n = len(wave)
        if n > size * (ranks - 1):
            for start in range(0, n, size):
                yield wave[start:start + size]
        else:
            width, extra = divmod(n, ranks)
            start = 0
            for rank in range(min(n, ranks)):
                stop = start + width + (rank < extra)
                yield wave[start:stop]
                start = stop
        del wave


def _rank_batch(potential, structures, *, function, size):
    # A signed FC2 pair belongs to a single rank even for scalar inference.
    rows = []
    for start in range(0, len(structures), size):
        rows.extend(function(potential, structures[start:start + size], size > 1))
    return rows


def _worker_batch(batch_fn, payload):
    return batch_fn(_WORKER_POTENTIAL, *payload)


def force_evaluator(potential, params=None):
    """Ordered bounded force evaluation for independent structures."""
    return _evaluator(potential, params, _force_batch)


def energy_evaluator(potential, params=None):
    """Ordered energy evaluation for independent MC candidates only."""
    return _evaluator(potential, params, _energy_batch)


def property_evaluator(potential, params=None, *, compute_stress=False):
    """Return an ordered evaluator for energy, force and optional stress rows."""
    return _evaluator(
        potential, params, partial(_properties, compute_stress=compute_stress)
    )


@contextmanager
def _evaluator(potential, params, batch_fn):
    """Yield an ordered, bounded map over independent structure forces.

    A batch contains at most inference_batch configurations; at most num_workers
    batches are queued. Thus checkpoint resume and early failures do not require
    materializing every displaced supercell or every force result in memory.
    """
    resources = current_execution(params)
    workers = resources["num_workers"]
    size = resources["inference_batch"]
    batched = size > 1
    if workers > 1 and str(getattr(potential, "device", "cpu")) != "cpu":
        raise ValueError("GPU calculators require num_workers=1")
    # Monitor independent frames exactly once, on the submitting process.
    # Pool workers and MPI ranks receive the unmodified provider. A paused
    # iterator cannot submit its failing frame or advance a signed IFC pair.
    screen = getattr(potential, "_screened_frames", None)
    if screen is not None:
        potential = potential._screened_provider
    worker_fn = partial(_worker_batch, batch_fn)
    if batched and batch_fn is not _force_batch:
        if not callable(getattr(potential, "compute_batch", None)):
            raise ValueError("Potential does not support compute_batch")
    if batched and batch_fn is _force_batch:
        if not callable(getattr(potential, "compute_batch_forces", None)):
            raise ValueError("inference_batch requires a batched-force potential")
        potential.validate_batch_forces()
    outstanding = set()
    with execution_context(resources), _worker_pool(potential, resources) as pool:
        try:
            def evaluate(structures, *, pair_ids=None):
                iterator = iter(structures if screen is None else screen(structures))
                session = mpi.current()
                if session:
                    from canvas.potentials.empirical.lennard_jones import (
                        LennardJonesPotential,
                    )
                    from canvas.potentials.mlip.mace import MACEPotential

                    # Pair IDs are checkpoint units. Never split a signed
                    # FC2 pair, even if a rank would otherwise be idle.
                    pack = (pair_ids is None and size == 1
                            and type(potential) is LennardJonesPotential)
                    if pair_ids is None and batched and type(potential) is MACEPotential:
                        batches = _mpi_inference_batches(
                            iterator, size, session.comm.size
                        )
                    else:
                        width = 2 if pair_ids is not None else size
                        batches = iter(lambda: list(islice(iterator, width)), [])
                    apply = partial(_rank_batch, function=batch_fn, size=size)
                    for rows in session.ordered(
                        apply, batches, resources, potential, ids=pair_ids,
                        pack_small=pack,
                    ):
                        yield from rows
                    return

                def payloads():
                    # For a materialized MACE request fill otherwise idle
                    # workers with consecutive frames. Streaming stencils
                    # keep their original lookahead and checkpoint order.
                    if (pool is not None and batched and pair_ids is None
                            and isinstance(structures, (list, tuple))):
                        from canvas.potentials.mlip.mace import MACEPotential

                        if type(potential) is MACEPotential:
                            for batch in _mpi_inference_batches(iterator, size, workers):
                                yield batch, True
                            return
                    while batch := list(islice(iterator, size)):
                        yield batch, batched

                if pool is None:
                    results = (batch_fn(potential, *job) for job in payloads())
                else:
                    results = _bounded_results(
                        pool, worker_fn, payloads(), workers, outstanding
                    )
                yield from (row for batch in results for row in batch)

            yield evaluate
        finally:
            for future in outstanding:
                future.cancel()
            unfinished = [future for future in outstanding if not future.cancelled()]
            if unfinished:
                wait(unfinished)
