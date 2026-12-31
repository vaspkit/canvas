"""Optional runtime-compiled C kernel for non-periodic Lennard-Jones.

The C source is compiled lazily on first use into a cache directory and loaded
with :mod:`ctypes`. If no compiler is available, compilation or loading fails,
or ``CANVAS_LJ_KERNEL=0`` is set, the potential transparently uses the pure
NumPy path. The default installation therefore remains pure Python and does
not require a compiler.

Environment variables:
- ``CANVAS_LJ_KERNEL=0`` disables the C path.
- ``CANVAS_LJ_CACHE_DIR`` overrides the cache directory (default
  ``~/.cache/canvas/lj_kernel`` or ``$XDG_CACHE_HOME/canvas/lj_kernel``).
- ``CC`` selects the C compiler; otherwise ``cc``, ``gcc`` and ``clang`` are
  tried in order.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from canvas.core import _native

_LOGGER = logging.getLogger(__name__)

_SOURCE_PATH = Path(__file__).with_name("_lj_kernel.c")
_FUNCTION_NAME = "canvas_lj_energy_forces"
_COMPILE_FLAGS = ["-O3", "-std=gnu11", "-ffp-contract=off", "-fPIC", "-shared"]
_COMPILE_TIMEOUT_S = 120
_DISABLE_VALUES = {"0", "false", "off", "no"}
_NOT_LOADED = object()

_state = {
    "key": _NOT_LOADED,
    "fn": None,
    "lib": None,
    "reason": "",
}


def _disabled_by_env() -> bool:
    return os.environ.get("CANVAS_LJ_KERNEL", "").strip().lower() in _DISABLE_VALUES


def _find_compiler():
    for candidate in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if not candidate:
            continue
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _cache_root() -> Path:
    override = os.environ.get("CANVAS_LJ_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "canvas" / "lj_kernel"


def _cache_path(source: bytes) -> Path:
    compiler = _find_compiler()
    identity = _native.compiler_identity(compiler) if compiler else None
    profile = repr((identity, _COMPILE_FLAGS)).encode()
    digest = hashlib.sha256(source + profile).hexdigest()[:20]
    platform_tag = f"{platform.system().lower()}-{platform.machine().lower()}"
    return _cache_root() / f"canvas_lj_{digest}-{platform_tag}.so"


def _compile(source_path: Path, target: Path):
    """Compile into ``target`` atomically; return an error reason or None."""
    compiler = _find_compiler()
    if compiler is None:
        return "no C compiler found (CC/cc/gcc/clang)"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".so")
        os.close(handle)
    except OSError as exc:
        return f"cannot create build target: {exc}"
    try:
        subprocess.run(
            [compiler, *_COMPILE_FLAGS, str(source_path), "-o", tmp_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=_COMPILE_TIMEOUT_S,
        )
        os.replace(tmp_name, target)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", "") or ""
        detail = detail.strip().splitlines()
        return f"{compiler} failed: {detail[-1] if detail else exc}"
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return None


def _build():
    if _disabled_by_env():
        return None, None, "CANVAS_LJ_KERNEL=0"
    try:
        source = _SOURCE_PATH.read_bytes()
    except OSError as exc:
        return None, None, f"cannot read {_SOURCE_PATH.name}: {exc}"

    try:
        target = _cache_path(source)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, None, f"Cannot identify C compiler: {exc}"
    for attempt in range(2):
        compiled_now = False
        if not target.exists():
            error = _compile(_SOURCE_PATH, target)
            if error is not None:
                return None, None, error
            compiled_now = True

        try:
            lib = ctypes.CDLL(str(target))
            fn = getattr(lib, _FUNCTION_NAME)
        except (OSError, AttributeError) as exc:
            if compiled_now or attempt == 1:
                return None, None, f"cannot load {target.name}: {exc}"
            try:
                target.unlink()
            except OSError:
                pass
            continue

        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        return fn, lib, f"loaded {target.name}"

    return None, None, f"cannot load {target.name}"


def _loaded():
    key = (
        os.environ.get("CC"),
        os.environ.get("CANVAS_LJ_KERNEL", ""),
        os.environ.get("CANVAS_LJ_CACHE_DIR", ""),
    )
    if _state["key"] != key:
        fn, lib, reason = _build()
        _state.update(key=key, fn=fn, lib=lib, reason=reason)
        if fn is None:
            _LOGGER.info("Lennard-Jones C kernel unavailable, using NumPy: %s", reason)
    return _state["fn"], _state["reason"]


def kernel_status():
    """Return ``(available, reason)`` for the optional C kernel."""
    fn, reason = _loaded()
    return fn is not None, reason


def reset_kernel_cache():
    """Reset the process-local load state (useful in tests)."""
    _state.update(key=_NOT_LOADED, fn=None, lib=None, reason="")


def energy_forces(positions, epsilon, sigma, cutoff, v_shift):
    """Return ``(energy, forces)`` or ``None`` if the C kernel is unavailable."""
    if _disabled_by_env():
        return None
    pos = np.ascontiguousarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        return None
    forces = np.zeros_like(pos)
    n = int(pos.shape[0])
    if n == 0:
        return 0.0, forces
    energy = ctypes.c_double(0.0)
    # Up to 32 deterministic strips with at most 64 MiB total scratch.
    native = _native.select("lj", n >= 512) if n <= (64 << 20) // 24 else None
    if native is not None:
        value = np.zeros(1)
        status = native(pos, n, float(epsilon), float(sigma), float(cutoff),
                        float(v_shift), value, forces)
        if status == 2:
            return None
        if status:
            raise ValueError("Coincident atoms are invalid for a divergent LJ potential")
        return float(value[0]), forces
    fn, _ = _loaded()
    if fn is None:
        return None
    status = fn(
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_double(float(epsilon)),
        ctypes.c_double(float(sigma)),
        ctypes.c_double(float(cutoff)),
        ctypes.c_double(float(v_shift)),
        ctypes.byref(energy),
        forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if status == 2:
        # Let NumPy decide which side of the cutoff or overlap limit applies.
        return None
    if status != 0:
        raise ValueError("Coincident atoms are invalid for a divergent LJ potential")
    return float(energy.value), forces
