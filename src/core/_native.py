"""Optional CPU kernels, compiled lazily against one OpenMP runtime.

The process budget comes from execution_context, including spawned workers.
An unavailable toolchain leaves the existing algorithms available. Only
preflight may decline a kernel. Numerical errors always reach the caller.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from threading import Lock

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SOURCES = (
    "potentials/empirical/_lj_kernel.c",
    "potentials/empirical/_interactions.c",
    "phonon/_lattice.c",
    "md/_analysis.c",
)
_OBSERVER = ContextVar("canvas_native_observer", default=None)
_LOCK = Lock()
_LOG = logging.getLogger(__name__)
_BASE = ("-O3", "-std=c11", "-fPIC", "-ffp-contract=off")


@contextmanager
def observe_native(callback, *, require=False):
    """Collect actual work counts. Require also exercises small/one-lane cases.

    This is an internal validation hook, local to the current process and
    context. It never increases the configured thread budget.
    """
    token = _OBSERVER.set((callback, require))
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def _run(command):
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=120,
    ).stdout.strip()


@lru_cache(maxsize=16)
def compiler_identity(compiler):
    """Identify the executable and ABI even for a serial C build."""
    return (compiler, _run([compiler, "--version"]), sysconfig.get_config_var("SOABI"),
            platform.system(), platform.machine(), ct.sizeof(ct.c_void_p))


def _runtime():
    """Reuse the already loaded library, including PyTorch's private SONAME."""
    from threadpoolctl import threadpool_info

    active = {Path(t["filepath"]).resolve() for t in threadpool_info()
              if t["user_api"] == "openmp"}
    if len(active) > 1:
        raise RuntimeError(f"multiple OpenMP runtimes already loaded: {active}")
    if active:
        return active.pop()
    # A pure force worker may not have imported Torch yet. Avoid loading a
    # different copy of its runtime before a later neural-network calculation.
    spec = find_spec("torch")
    if spec and spec.origin:
        package = Path(spec.origin).parent
        if sys.platform == "darwin":
            candidates = (package.parent / "functorch/.dylibs/libiomp5.dylib",
                          package / "lib/libiomp5.dylib")
        else:
            candidates = (package / "lib").glob("libgomp*.so*")
        return next((p.resolve() for p in candidates if p.is_file()), None)
    return None


def _toolchain():
    runtime = _runtime()
    mac = sys.platform == "darwin"
    gnu = runtime and runtime.name.startswith("libgomp")
    cc = os.environ.get("CC") or ("gcc" if gnu else "cc")
    compiler = shutil.which(cc)
    if not compiler:
        raise RuntimeError(f"C compiler unavailable: {cc}")
    identity = compiler_identity(compiler)
    version = identity[1].lower()
    intel = "intel" in version or "icx" in version
    clang = "clang" in version and not intel
    if not runtime:
        if mac:
            roots = [Path(sys.base_prefix), Path(sys.prefix),
                     Path("/usr/local/opt/libomp"), Path("/opt/homebrew/opt/libomp")]
            runtime = next((r / "lib/libomp.dylib" for r in roots
                            if (r / "lib/libomp.dylib").is_file()), None)
        else:
            soname = "libiomp5.so" if intel else "libomp.so" if clang else "libgomp.so.1"
            runtime = Path(_run([compiler, "-print-file-name=" + soname]))
            if intel and not runtime.is_file():
                runtime = Path(compiler).resolve().parents[1] / "lib" / soname
    if runtime is None or not runtime.is_file():
        raise RuntimeError("OpenMP library unavailable")
    runtime = runtime.resolve()
    if runtime.name.startswith("libgomp") != (not intel and not clang):
        raise RuntimeError(f"{cc} incompatible with active runtime {runtime}")
    omp = ["-fiopenmp", "-fp-model=precise"] if intel else ["-fopenmp"]
    if mac and clang:
        omp = ["-Xpreprocessor", "-fopenmp"]
    flags = [*omp, *_BASE, "-I", str(_ROOT / "core")]
    if os.environ.get("OMP_SCHEDULE"):
        flags.append("-DCANVAS_OMP_SCHEDULE")
    link = ["-dynamiclib" if mac else "-shared", str(runtime),
            "-Wl,-rpath," + str(runtime.parent), "-lm"]
    if mac:
        link.append("-Wl,-headerpad_max_install_names")
    return dict(compiler=compiler, identity=identity, flags=flags, link=link,
                runtime=str(runtime), runtime_sha=hashlib.sha256(
                    runtime.read_bytes()).hexdigest())


def _compile(info, target):
    """Compile private objects, probe out of process, then publish atomically."""
    compiler = info["compiler"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        objects = []
        for name in _SOURCES:
            obj = str(Path(work) / (Path(name).stem + ".o"))
            _run([compiler, *info["flags"], "-c", str(_ROOT / name), "-o", obj])
            objects.append(obj)
        temporary = str(Path(work) / target.name)
        # Separate compilation and linking prevent the driver from adding
        # a second, system-wide OpenMP library alongside the selected one.
        _run([compiler, *objects, *info["link"], "-o", temporary])
        if sys.platform == "darwin":
            # Some wheel-bundled OpenMP dylibs carry a build-machine install
            # name. Rewrite only our temporary binary to the observed image.
            runtime = info["runtime"]
            install_id = _run(["otool", "-D", runtime]).splitlines()[-1]
            if install_id != runtime:
                _run(["install_name_tool", "-change", install_id, runtime, temporary])
        probe = (
            "import ctypes,sys; from threadpoolctl import threadpool_info;"
            "from pathlib import Path; runtime=ctypes.CDLL(sys.argv[2]);"
            "lib=ctypes.CDLL(sys.argv[1]);"
            "libs={Path(t['filepath']).resolve() for t in threadpool_info() "
            "if t['user_api']=='openmp'};"
            "sys.exit(0 if libs=={Path(sys.argv[2])} and lib.canvas_probe()==1 "
            "else 'OpenMP runtime mismatch: '+str(libs))"
        )
        _run([sys.executable, "-B", "-c", probe, temporary, info["runtime"]])
        os.replace(temporary, target)


@lru_cache(maxsize=8)
def _load(cc, cache, custom_schedule):
    info = {}
    try:
        info = _toolchain()
        key = hashlib.sha256(json.dumps(info, sort_keys=True).encode())
        for name in (*_SOURCES, "core/_omp.h"):
            key.update((_ROOT / name).read_bytes())
        target = Path(cache).expanduser() / f"canvas_omp_{key.hexdigest()[:24]}.so"
        info["path"] = str(target)
        with _LOCK:
            # A wheel may rename libgomp while retaining its original ELF
            # SONAME. Open its exact path first so the linker reuses it.
            if target.exists():
                try:
                    ct.CDLL(info["runtime"])
                    lib = ct.CDLL(str(target))
                    if lib.canvas_probe() == 1:
                        return lib, info
                except (OSError, AttributeError):
                    pass
            _compile(info, target)
            ct.CDLL(info["runtime"])
            return ct.CDLL(str(target)), info
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        info["reason"] = (getattr(exc, "stderr", "") or str(exc)).strip()[:1500]
        _LOG.info("Optional native acceleration unavailable: %s", info["reason"])
        return None, info


def thread_budget():
    """Read the validated context without rechecking affinity for every block."""
    from .execution import _CURRENT_EXECUTION

    return _CURRENT_EXECUTION.get().get("cpu_threads") or 0


def select(name, eligible=True):
    """Return a bound invocation only for an eligible, budgeted CPU kernel."""
    budget = thread_budget()
    observer = _OBSERVER.get()
    require = observer and observer[1]
    if not budget or (not require and (budget < 2 or not eligible)):
        return None
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = os.environ.get("CANVAS_LJ_CACHE_DIR") or str(base / "canvas/native")
    library, info = _load(
        os.environ.get("CC"), cache, bool(os.environ.get("OMP_SCHEDULE"))
    )
    if library is None:
        if observer:
            observer[0](dict(name=name, requested=budget, effective=0, **info))
        if require:
            raise RuntimeError(info["reason"])
        return None
    # The FFT product is bandwidth bound. With the GNU runtime the team
    # overhead outweighed the saved allocation on long VACF/current traces.
    # Keep the forced path measurable without changing the default algorithm.
    if (name == "power" and not require
            and Path(info["runtime"]).name.startswith("libgomp")):
        return None
    fn = getattr(library, "canvas_" + name)

    def invoke(*args):
        """Pass only native contiguous arrays and 64-bit scalar arguments."""
        counts = np.zeros(budget, dtype=np.int64)
        pointers = []
        for value in args:
            if isinstance(value, np.ndarray):
                if (not value.flags.c_contiguous or not value.flags.aligned
                        or value.dtype not in (np.float64, np.complex128, np.int64)):
                    raise TypeError(f"Invalid native buffer for {name}")
                pointers.append(ct.c_void_p(value.ctypes.data))
            elif isinstance(value, (float, np.floating)):
                pointers.append(ct.c_double(value))
            else:
                pointers.append(ct.c_int64(value))
        status = fn(ct.c_int(budget), ct.c_void_p(counts.ctypes.data), *pointers)
        if observer:
            observer[0](dict(name=name, requested=budget, pid=os.getpid(),
                             effective=int(np.count_nonzero(counts)),
                             work=counts.tolist(), status=status, **info))
        if status < 0:
            raise ArithmeticError(f"{name}: native evaluation failed ({status})")
        return status
    return invoke
