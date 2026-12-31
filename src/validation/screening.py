"""Task-local screening at the force-provider boundary for property scans."""

from copy import copy
from functools import wraps
from inspect import signature

from canvas.io.risk import resolve_risk, risk_specs

from .monitor import RiskMonitor, RiskPause


class _StopScan(BaseException):
    """Escape task loops that recover ordinary per-candidate failures."""


def split_controls(params):
    """Remove shared options before task-specific parameter validation."""
    values = dict(params)
    controls = {
        spec.name: values.pop(spec.name, spec.default)
        for spec in risk_specs("")
    }
    if type(controls["risk_interval"]) is not int:
        raise ValueError("risk_interval must be a positive integer")
    resolve_risk(controls)
    return values, controls


def _screen(model, controls, params, task):
    """Bind a private view of this model. Keep backend type and native batching."""
    if model is None:
        raise ValueError("Risk screening requires a live potential")
    monitor = RiskMonitor(model, dict(controls, output_prefix=params.get("output_prefix")), task)
    return guard_evaluations(model, monitor, monitor.checkpoint_settings(controls, model))


def guard_evaluations(model, monitor, identity):
    """Observe ordered force calls without changing the numerical provider."""
    view = copy(model)
    if view is model:
        raise TypeError("Risk screening needs a copyable potential")
    # Bind reference, thresholds and model to the checkpoint. Switching from
    # pause to warn acknowledges the event without changing the Hamiltonian.
    view.screening_identity = identity
    count = 0

    def observe(cell, batch):
        nonlocal count
        try:
            monitor.observe(cell, count, evaluation=count, batch=batch)
        except RiskPause as error:
            raise _StopScan(error) from error
        count += 1

    def screened_frames(frames):
        for cell in frames:
            observe(cell, True)
            yield cell

    journal = getattr(monitor, "journal", None)
    if journal is None:
        view._screened_frames = screened_frames
        view._screened_provider = model
    view._screen_derivative = lambda cell: observe(cell, False)

    def checked(name, fn, batch):
        argument = next(iter(signature(fn).parameters))

        @wraps(fn)
        def evaluate(*args, **kwargs):
            struct = args[0] if args else kwargs[argument]
            items = list(struct) if batch else [struct]
            for cell in items:
                observe(cell, batch)
            # Use the original bound method so nested scalar calls inside
            # a batch implementation never screen the same entry twice.
            if batch:
                if args:
                    args = (items, *args[1:])
                else:
                    kwargs[argument] = items
            if journal is not None:
                request = signature(fn).bind(*args, **kwargs)
                request.apply_defaults()
                return journal.evaluate(name, fn, request.arguments)
            return fn(*args, **kwargs)

        return evaluate

    for name in ("compute", "compute_batch", "compute_batch_forces"):
        fn = getattr(model, name, None)
        if callable(fn):
            setattr(view, name, checked(name, fn, name != "compute"))
    return view


def run_screened(controller, task, kind, cell, params, resources):
    """Monitor physical evaluations only. Do not pass a local hook to workers."""
    from canvas.core import mpi

    clean, controls = split_controls(params)
    if not controls:
        return controller._dispatch_task(task, cell, clean)
    if (resources["num_workers"] != 1 or mpi.current()) and kind not in {
        "phonon", "anharmonic", "soec", "toec",
    }:
        raise ValueError("Parallel screening needs an ordered frame evaluator")
    if clean.get("derivative_method") not in (None, "finite_difference"):
        raise ValueError("Select finite_difference for explicit scan screening")
    if kind == "crystor":
        # Crystor may create its own model or replace LJ with a PBC adapter.
        from canvas.crystor.engine import CrystorEngine

        engine = CrystorEngine(params=clean, potential=controller.potential)
        if not engine.quench_relaxation:
            raise ValueError("Screening Crystor requires candidate relaxation")
        engine.potential = _screen(engine.potential, controls, clean, kind)
        try:
            return engine.run()
        except _StopScan as stop:
            raise stop.args[0] from None

    original = controller.potential
    controller.potential = _screen(original, controls, clean, kind)
    try:
        return controller._dispatch_task(task, cell, clean)
    except _StopScan as stop:
        raise stop.args[0] from None
    finally:
        controller.potential = original
