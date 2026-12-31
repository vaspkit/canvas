"""Optional progress callbacks at consistent engine boundaries."""

from contextlib import contextmanager
from contextvars import ContextVar


_observer = ContextVar("canvas_progress_observer", default=None)


class CalculationCancelled(RuntimeError):
    """A running computation acknowledged a cooperative stop request."""


@contextmanager
def progress_observer(callback):
    """Attach an observer for the current calculation context."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def report_progress(stage, *, on_cancel=None, **fields):
    """Report an engine boundary and commit resumable state if stopping."""
    observer = _observer.get()
    if observer is not None and observer({"stage": stage, **fields}):
        if on_cancel is not None:
            saved = on_cancel()
            if saved:
                observer({"stage": stage, **fields, **saved})
        raise CalculationCancelled("Stop acknowledged at a calculation boundary.")
