"""Publish single-file exports only after the complete writer succeeds."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def staged_output(filename):
    """Yield a sibling file and preserve the destination on any failure."""
    target = Path(filename).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        yield staged
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
