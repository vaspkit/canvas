"""Constrain scientific MCP requests and their child processes to a workspace."""

from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


def _subpath(path):
    return f"(subpath {json.dumps(str(path))})"


def _literal(path):
    return f"(literal {json.dumps(str(path))})"


_LINUX_FLAGS = (
    "--unshare-all", "--unshare-user", "--die-with-parent", "--new-session",
    "--cap-drop", "ALL",
)


def _bubblewrap():
    override = os.environ.get("CANVAS_MCP_BWRAP")
    if override:
        path = Path(override)
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    return shutil.which("bwrap", path=os.defpath)


def _linux_libraries():
    flags = []
    for name in ("/lib", "/lib64", "/usr/lib", "/usr/lib64",
                 "/etc/ld.so.cache", "/usr/share/fonts", "/usr/share/zoneinfo",
                 "/etc/fonts"):
        path = Path(name)
        if path.is_symlink():
            flags.extend(("--symlink", os.readlink(path), name))
        elif path.exists():
            flags.extend(("--ro-bind", name, name))
    return flags


@lru_cache(maxsize=4)
def _probe_linux(program):
    try:
        result = subprocess.run(
            [program, *_LINUX_FLAGS, *_linux_libraries(), "--ro-bind",
             "/usr/bin/true", "/usr/bin/true", "--", "/usr/bin/true"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env={}, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def supported():
    """Check whether this host can start a filesystem sandbox."""
    if sys.platform == "darwin":
        return Path("/usr/bin/sandbox-exec").is_file()
    if sys.platform == "linux":
        program = _bubblewrap()
        return program is not None and _probe_linux(program)
    return False


def external_executable_supported():
    """Report whether explicit host executable rules are available."""
    return sys.platform in ("linux", "darwin") and supported()


def _linux_command(python, runtime, root, scratch, workdir, write):
    # Preserve the executable path and its target for virtual environments.
    mounts = {python, python.resolve(), *runtime}
    standard_prefixes = {Path("/usr"), Path("/usr/local"), Path("/")}
    if mounts & standard_prefixes:
        mounts -= standard_prefixes
        mounts.update(Path(sysconfig.get_path(key)).resolve() for key in
                      ("stdlib", "platstdlib", "purelib", "platlib"))
    if any(root == path or root in path.parents or path in root.parents
           for path in mounts):
        raise ValueError("Use a workspace separate from the Linux Python runtime.")
    command = [
        _bubblewrap(), *_LINUX_FLAGS, *_linux_libraries(),
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm",
    ]
    for path in sorted(mounts):
        if not any(parent in mounts for parent in path.parents):
            command.extend(("--ro-bind", str(path), str(path)))
    command.extend((
        "--bind" if write else "--ro-bind", str(root), str(root),
        "--bind", str(scratch), str(scratch),
        "--chdir", str(workdir), "--",
    ))
    return command


def run_worker(
    arguments, root, workdir, *, write=False, executable=None,
    executable_sha256=None, vasp_tasks=(),
):
    """Run the same request executor under the host filesystem sandbox."""
    if not supported():
        raise RuntimeError(
            "MCP filesystem sandbox is unavailable. On Linux or WSL2, "
            "install Bubblewrap and enable unprivileged user namespaces."
        )
    # Preserve the venv launcher so Python discovers its own pyvenv.cfg.
    python = Path(sys.executable).absolute()
    package = Path(__file__).resolve().parents[1]
    runtime = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), package}

    with TemporaryDirectory(prefix="canvas-mcp-") as scratch_name:
        scratch = Path(scratch_name).resolve()
        if executable is not None and not external_executable_supported():
            raise ValueError("External executable isolation is unavailable.")
        if sys.platform == "linux":
            # Bind the launcher under the same canonical prefix as pyvenv.cfg.
            # Resolving the final symlink would select the base interpreter.
            python = python.parent.resolve() / python.name
            command = _linux_command(python, runtime, root, scratch, workdir, write)
        else:
            command = _macos_command(python, runtime, root, scratch, write, executable)
        environment = {
            "PATH": os.defpath,
            "HOME": str(scratch),
            "MPLCONFIGDIR": str(scratch),
            "MPLBACKEND": "Agg",
            "TMPDIR": str(scratch),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        environment["CANVAS_MCP_VASP_TASKS"] = json.dumps(sorted(vasp_tasks))
        approval = None
        if executable is not None:
            from canvas.io.json_files import digest_file

            if digest_file(executable) != executable_sha256:
                raise ValueError("VASP executable differs from the startup approval")
            approval = [str(executable), executable_sha256]
        environment["CANVAS_MCP_VASP_APPROVAL"] = (
            "validate" if not write and "model_check" not in arguments
            else json.dumps(approval)
        )
        environment["PYTHONPATH"] = str(package.parent)
        if sys.platform == "linux":
            # Conda packages can share a newer C++ runtime than the host.
            # Derive this from the opted-in interpreter, not a client path.
            prefix = Path(sys.base_prefix).resolve()
            if (prefix / "conda-meta").is_dir():
                environment["LD_LIBRARY_PATH"] = str(prefix / "lib")
            if executable is not None:
                # Only the server operator may supply read-only runtime libraries.
                libs = []
                for entry in os.environ.get("CANVAS_MCP_VASP_LIBS", "").split(":"):
                    if not entry:
                        continue
                    path = Path(entry).resolve(strict=True)
                    if (not path.is_dir() or path.name not in {"lib", "lib64"}
                            or root == path or root in path.parents
                            or path in root.parents):
                        raise ValueError("Expected an external VASP library directory")
                    command[-1:-1] = ["--ro-bind", str(path), str(path)]
                    libs.append(str(path))
                environment["LD_LIBRARY_PATH"] = ":".join(
                    libs + [environment.get("LD_LIBRARY_PATH", "")]
                ).rstrip(":")
                environment.update(I_MPI_FABRICS="shm", I_MPI_PIN="0")
                command[-1:-1] = ["--ro-bind", str(executable), str(executable)]
        # The server owns the launcher. No launcher path, argv or rank count
        # is accepted from clients. All ranks remain inside the same sandbox.
        launcher = []
        document = arguments.get("document") or {}
        settings = document.get("execution") or {}
        count = os.environ.get("CANVAS_MCP_MPI_PROCS")
        if (count and isinstance(settings, dict)
                and settings.get("parallel_backend") == "mpi"):
            binary = python.with_name("mpiexec.gforker")
            if sys.platform != "linux" or not binary.is_file() or executable:
                raise ValueError("Sandboxed MPI needs local MPICH on Linux, without VASP")
            if not count.isdecimal() or not 1 <= int(count) <= (os.cpu_count() or 1):
                raise ValueError("Invalid CANVAS_MCP_MPI_PROCS launch allocation")
            launcher = [str(binary), "-n", count]
            environment.update(UCX_TLS="sm,self", UCX_LOG_FILE="/dev/stderr")
            if os.environ.get("CANVAS_MPI_TRACE") == "1":
                environment["CANVAS_MPI_TRACE"] = "1"
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
                str(python.parent.parent / "lib"), environment.get("LD_LIBRARY_PATH")
            )))
        try:
            completed = subprocess.run(
                [*command, *launcher, str(python), "-m", "canvas.mcp.worker"],
                input=json.dumps(arguments, allow_nan=False), text=True,
                stdout=subprocess.PIPE, stderr=sys.stderr, env=environment, cwd=workdir,
                timeout=180 if "model_check" in arguments else None, check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Runtime model preflight exceeded 180 seconds.") from error
        if completed.returncode != 0:
            raise RuntimeError(f"CANVAS worker exited with code {completed.returncode}.")
        return json.loads(completed.stdout)


def _macos_command(python, runtime, root, scratch, write, executable):
    config = [
        "(version 1)",
        "(deny default)",
        "(allow process-fork sysctl-read)",
        "(allow mach-lookup)",
        # LLVM OpenMP registers its runtime using the process ID.
        '(allow ipc-posix-shm (ipc-posix-name-regex #"^/__KMP_REGISTERED_LIB_[0-9]+$"))',
        # Multiprocessing uses named semaphores for its worker queues.
        '(allow ipc-posix-sem (ipc-posix-name-regex #"^/mp-[a-z0-9_]+$"))',
        f"(allow process-exec {_literal(python.resolve())})",
        "(allow file-read-metadata)",
        "(allow file-read* file-map-executable "
        + " ".join([
            *(_subpath(path) for path in sorted(runtime)),
            *(_subpath(path) for path in (
                root, scratch, "/System", "/usr/lib", "/usr/share",
                "/Library/Fonts", "/private/var/db/dyld",
                "/private/var/db/timezone", "/dev/fd",
            )),
            *(_literal(path) for path in (
                "/", "/dev/null", "/dev/urandom", "/dev/random",
                "/private/etc/localtime", "/private/etc/passwd", "/private/etc/group",
            )),
        ]) + ")",
        f"(allow file-write* {_subpath(scratch)} {_literal('/dev/null')})",
    ]
    if write:
        config.append(f"(allow file-write* {_subpath(root)})")
    if executable is not None:
        config.append(f"(allow process-exec {_literal(executable)})")
    return ["/usr/bin/sandbox-exec", "-p", "\n".join(config)]
