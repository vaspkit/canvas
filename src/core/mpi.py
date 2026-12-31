"""Optional MPI task coordination for CPU calculations.

Only the coordinator enters a deck, writes files or advances a solver. Other
ranks execute independent jobs and return to the command loop even on a Python
exception. No communicator, open file or loaded Torch model travels in a job.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from contextvars import ContextVar
from functools import partial, wraps
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import pickle
import sys
from threading import Event, Thread, get_ident
from time import monotonic_ns

_STATE = ContextVar("canvas_mpi", default=None)
_MARKERS = (("PMI_SIZE", "PMI_RANK"), ("OMPI_COMM_WORLD_SIZE",
            "OMPI_COMM_WORLD_RANK"), ("PMIX_JOB_SIZE", "PMIX_RANK"))


def current():
    """Return the active coordinator, never a subordinate task's worker."""
    state = _STATE.get()
    return state if state and not state.busy and state.comm.size > 1 else None


def in_worker():
    state = _STATE.get()
    return bool(state and state.busy)


def size():
    session = current()
    return session.comm.size if session else 1


def _launched():
    if "PMIX_NAMESPACE" in os.environ or any(
        key in os.environ for pair in _MARKERS for key in pair
    ):
        return True
    # An imported singleton must not turn an ordinary serial call into a
    # collective, particularly in a thread of a non-MPI workflow.
    mpi = sys.modules.get("mpi4py.MPI")
    return bool(mpi and mpi.Is_initialized() and not mpi.Is_finalized()
                and mpi.Is_thread_main() and mpi.COMM_WORLD.size > 1)


def _binding():
    try:
        from mpi4py import MPI
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError("MPI requires mpi4py and a matching MPI runtime") from exc
    if not MPI.Is_initialized() or MPI.Is_finalized() or not MPI.Is_thread_main():
        raise ValueError("Run CANVAS on the main thread of a live MPI context")
    return MPI


def _launcher_error(rank, count):
    for pair in _MARKERS:
        for key, expected in zip(pair, (count, rank)):
            value = os.environ.get(key)
            if value is not None and (not value.isdecimal() or int(value) != expected):
                return f"{key}={value} conflicts with MPI.COMM_WORLD ({rank}/{count})"
    if count == 1 and "PMIX_NAMESPACE" in os.environ and not any(
        key in os.environ for key, _ in _MARKERS
    ):
        return "Ambiguous singleton MPI domain under PMIx"


def _digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(mpi, comm):
    import numpy as np
    from canvas.settings import __version__

    error = _launcher_error(comm.rank, comm.size)
    if error:
        raise ValueError(error)
    if mpi.Query_thread() < mpi.THREAD_FUNNELED:
        raise ValueError("MPI_THREAD_FUNNELED or higher is required")
    root = Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".c", ".h", ".so", ".pyd"):
            code.update(str(path.relative_to(root)).encode())
            code.update(bytes.fromhex(_digest(path)))
    return dict(
        code=code.hexdigest(), version=__version__, python=sys.version,
        numpy=np.__version__, byteorder=sys.byteorder, cwd=os.getcwd(),
        library=mpi.Get_library_version().strip(), thread=mpi.Query_thread(),
        argv=hashlib.sha256(pickle.dumps(sys.argv[1:])).hexdigest(),
        omp=os.environ.get("OMP_NUM_THREADS"),
        q_workers=os.environ.get("CANVAS_Q_WORKERS"),
    )


def _trace(**record):
    if os.environ.get("CANVAS_MPI_TRACE") == "1":
        print("CANVAS_MPI " + json.dumps(record), file=sys.stderr, flush=True)


def _check_files(paths):
    return tuple((p, _digest(p)) for p in paths)


def _snapshot(cell):
    """Send atom-ordered arrays only, never the attached calculator/controller."""
    import numpy as np

    fields = ("lattice", "cartesian_coords", "masses", "pbc", "selective_mask")
    arrays = tuple(
        (field, np.ascontiguousarray(value))
        for field in fields if (value := getattr(cell, field, None)) is not None
    )
    return tuple(cell.elements), arrays


def _structure_id(snapshot):
    elements, arrays = snapshot
    digest = hashlib.sha256(json.dumps(elements).encode())
    for field, array in arrays:
        digest.update(str((field, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _check_deck(params, structure):
    # Check the decoded array layout as well as the canonical deck bytes.
    expected, deck = params
    if _structure_id(structure) != expected:
        raise ValueError("MPI changed structure data during transport")
    return expected, hashlib.sha256(deck).hexdigest()


def workflow_threads(cores):
    """Node cpu_cores is a total quota, not the per-rank thread count."""
    if cores < size():
        raise ValueError(f"Workflow node needs at least {size()} cpu_cores for MPI")
    return cores // size()


@contextmanager
def output_lock(params):
    """Keep simultaneous MPI coordinators out of one checkpoint directory."""
    if not current():
        yield
        return
    import fcntl

    directory = Path(params.get("checkpoint_file") or "checkpoint.json").resolve().parent
    while not directory.exists():
        directory = directory.parent
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"MPI output directory is busy: {directory}") from exc
        yield
    finally:
        os.close(descriptor)


def _process_stamp(pid):
    """Linux procfs state and start tick. The command may contain ')'."""
    record = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[-1].split()
    return record[0], int(record[19])


def _local_identity():
    """Limit peer monitoring to a shared Linux boot and PID namespace."""
    if sys.platform.startswith("linux"):
        try:
            return (Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    os.readlink("/proc/self/ns/pid"), _process_stamp("self")[1])
        except (OSError, IndexError, ValueError):
            pass
    return None


def _watch_peer(done, rank, pid, start):
    # One observer per peer in a local ring. Python exceptions take the normal
    # collective error path. Only proven loss of a rank makes that impossible.
    while not done.wait(0.2):
        try:
            state, stamp = _process_stamp(pid)
        except (ProcessLookupError, FileNotFoundError):
            pass
        except (OSError, ValueError, IndexError):
            continue
        else:
            if stamp == start and state not in (b"Z", b"X"):
                continue
        if done.is_set():
            return
        try:
            os.write(2, f"CANVAS MPI local rank {rank} (pid {pid}) exited "
                     "before collective shutdown\n".encode())
        finally:
            # Never call MPI from this thread (MPI_THREAD_FUNNELED). The main
            # thread may be blocked in a collective. Keep the last atomic save.
            os._exit(70)


@contextmanager
def _peer_guard(session):
    """Bound local failure propagation without a scientific runtime timeout."""
    comm, nodes = session.comm, session.nodes
    here = nodes[comm.rank]
    identity = here["process"]
    local = [i for i, node in enumerate(nodes)
             if identity and node["process"] and node["host"] == here["host"]
             and node["process"][:2] == identity[:2]]
    done = Event()
    observer = None
    if len(local) > 1:
        rank = local[(local.index(comm.rank) + 1) % len(local)]
        peer = nodes[rank]
        try:
            start = peer["process"][2]
            if _process_stamp(peer["pid"])[1] == start:
                observer = Thread(target=_watch_peer, daemon=True,
                                  args=(done, rank, peer["pid"], start))
                observer.start()
        except (OSError, RuntimeError, IndexError, ValueError):
            observer = None  # Restricted procfs. Defer to the MPI launcher.
    try:
        comm.Barrier()  # Arm observers before any application callback runs.
        yield
    finally:
        done.set()
        if observer is not None:
            observer.join()
        comm.Barrier()  # A healthy peer must not exit while still observed.


def _topology(mpi):
    from canvas.core.execution import available_cpus

    affinity = (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                else list(range(os.cpu_count() or 1)))
    return dict(host=mpi.Get_processor_name(), cpus=affinity, pid=os.getpid(),
                available=available_cpus(), process=_local_identity())


def _check_budget(nodes, threads):
    """Assign distinct CPU slots within each host's possibly overlapping masks."""
    assigned = defaultdict(dict)

    def place(rank, visited):
        node = nodes[rank]
        slots = assigned[node["host"]]
        for cpu in node["cpus"]:
            if cpu in visited:
                continue
            visited.add(cpu)
            if cpu not in slots or place(slots[cpu], visited):
                slots[cpu] = rank
                return True
        return False

    for rank, node in enumerate(nodes):
        if threads > node["available"] or not all(
            place(rank, set()) for _ in range(threads)
        ):
            raise ValueError(
                f"MPI rank {rank} on {node['host']} cannot reserve {threads} "
                "CPUs per rank within the allocation and affinity masks"
            )


def resolve(values):
    """Validate the rank budget before any calculator or output is created."""
    for name in ("CANVAS_MPI_FFT", "CANVAS_MPI_MATRIX"):
        if os.environ.get(name, "0") != "0":
            raise ValueError(f"{name} requires an unavailable distributed kernel")
    mode = values["parallel_backend"]
    state = _STATE.get()
    if state and state.busy:
        if values["num_workers"] != 1:
            raise ValueError("MPI workers cannot start nested process pools")
        return
    if state is None:
        if mode != "mpi" and not _launched():
            return
        mpi = _binding()
        world = mpi.COMM_WORLD
        error = _launcher_error(world.rank, world.size)
        if error or world.size > 1:
            raise ValueError(error or "Use canvas.core.mpi.run for a raw MPI engine")
        if mode != "mpi":
            return
    if state and state.comm.size == 1 and mode != "mpi":
        return
    if mode not in ("auto", "mpi") or values["num_workers"] != 1:
        raise ValueError("MPI requires parallel_backend=auto or mpi and num_workers=1")
    values["parallel_backend"] = "mpi"
    if values["cpu_threads"] is None:
        raw = os.environ.get("OMP_NUM_THREADS", "1")
        if not raw.isdecimal() or int(raw) < 1:
            raise ValueError("MPI requires one positive integer OMP_NUM_THREADS")
        values["cpu_threads"] = int(raw)
    if state:
        state.reserve(values["cpu_threads"])


def _agree(comm, function, *args):
    """Complete local work and exchange failures before entering the next collective."""
    try:
        result = function(*args)
        error = None
    except BaseException as exc:
        result = None
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    errors = [message for message in comm.allgather(error) if message]
    if errors:
        raise RuntimeError("MPI stage failed on " + " | ".join(errors))
    return result


class _Session:
    def __init__(self, mpi, comm):
        self.comm = comm
        self.byte = mpi.BYTE
        self.busy = False
        self.cache = None
        self.sequence = 0
        self.budgets = set()
        info = _agree(comm, _identity, mpi, comm)
        for i, other in enumerate(comm.allgather(info)):
            fields = [k for k in info if info[k] != other[k]]
            if fields:
                raise ValueError(f"MPI identity mismatch on rank {i}: {fields}")
        self.nodes = comm.allgather(_agree(comm, _topology, mpi))
        if not comm.rank:
            _trace(kind="world", nodes=self.nodes, **info)

    def reserve(self, threads):
        if threads not in self.budgets:
            _check_budget(self.nodes, threads)
            self.budgets.add(threads)
            _trace(kind="budget", threads=threads, ranks=self.comm.size)

    def check(self, function, *args):
        """Verify normalized input content independently on every worker."""
        command = pickle.dumps((function, args), protocol=5)
        self.comm.bcast(("verify", command), root=0)
        self.verify(command)

    def verify(self, command):
        def local():
            function, args = pickle.loads(command)
            return function(*args)

        value = _agree(self.comm, local)
        if any(item != value for item in self.comm.allgather(value)):
            raise ValueError("MPI input file or structure identity mismatch")

    def _prepare(self, payload, original):
        from canvas.potentials.workers import load_worker_potential

        function, recipe, resources, concurrency = pickle.loads(payload)
        if recipe is not None:
            if self.comm.rank == 0:
                model = original
            elif recipe[0] == "mace" and self.cache and self.cache[0] == recipe:
                model = self.cache[1]
            else:
                from canvas.core.execution import execution_context

                with execution_context(resources):
                    model = load_worker_potential(recipe)
                if recipe[0] == "mace" and model._calculator.head != recipe[3]:
                    raise ValueError("MPI worker resolved a different MACE head")
                if recipe[0] == "mace":
                    self.cache = recipe, model
            function = partial(function, model)
        return function, resources, concurrency

    def _scatter(self, packets):
        """Transfer contiguous serialized buffers once, including empty shards."""
        comm = self.comm
        sizes = comm.bcast([len(p) for p in packets] if not comm.rank else None)
        target = _agree(comm, bytearray, sizes[comm.rank])
        # Each round fits the signed count and displacement limits of MPI-3.
        step = max(1, (1 << 28) // comm.size)
        for begin in range(0, max(sizes), step):
            def pack():
                if not comm.rank:
                    parts = [p[begin:begin + step] for p in packets]
                    return b"".join(parts), [len(p) for p in parts], self.byte
            source = _agree(comm, pack)
            comm.Scatterv(source, (memoryview(target)[begin:begin + step], self.byte))
        return target

    def _gather(self, packet):
        comm = self.comm
        sizes = comm.allgather(len(packet))
        step = max(1, (1 << 28) // comm.size)
        if max(sizes) <= step:
            # A single receive allocation, with non-overlapping byte views for
            # decoding. Keep the segmented protocol for MPI-3 count limits.
            def receive():
                if comm.rank:
                    return None, None
                buffer = memoryview(bytearray(sum(sizes)))
                parts = []
                start = 0
                for count in sizes:
                    parts.append(buffer[start:start + count])
                    start += count
                return (buffer, sizes, self.byte), parts

            target, parts = _agree(comm, receive)
            comm.Gatherv((packet, self.byte), target)
            return parts
        result = _agree(comm, lambda: [bytearray(n) for n in sizes]
                        if not comm.rank else None)
        for begin in range(0, max(sizes), step):
            counts = [max(0, min(n - begin, step)) for n in sizes]
            buf = _agree(comm, bytearray, sum(counts) if not comm.rank else 0)
            comm.Gatherv((memoryview(packet)[begin:begin + step], self.byte),
                         (buf, counts, self.byte) if not comm.rank else None)
            if not comm.rank:
                offset = 0
                for dest, count in zip(result, counts):
                    dest[begin:begin + count] = memoryview(buf)[offset:offset + count]
                    offset += count
        return result

    def _apply(self, chunk):
        from canvas.core.execution import execution_context

        function, resources, concurrency = self.work

        def execute(job):
            index, value = job
            start = monotonic_ns()
            try:
                result = function(value)
            except Exception as exc:
                raise RuntimeError(
                    f"{type(exc).__name__} in stage {self.sequence}, "
                    f"task {index}: {exc}"
                ) from exc
            return index, result, os.getpid(), start, monotonic_ns(), get_ident()

        jobs = pickle.loads(chunk)
        if not jobs:
            # Still participate in _agree and Gatherv, without creating pools.
            return pickle.dumps([], protocol=5)
        if concurrency > 1:
            # No MPI calls on q threads. BLAS is process-wide and must be
            # capped before starting the outer pool, never inside each job.
            with execution_context(dict(resources, cpu_threads=1, q_workers=1)):
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    rows = list(pool.map(execute, jobs))
        else:
            with execution_context(resources):
                rows = list(map(execute, jobs))
        return pickle.dumps(rows, protocol=5)

    def _step(self, command, data, original=None):
        """One matched command, including ranks with an empty final shard."""
        self.busy = True
        try:
            if command == "verify":
                self.verify(data)
            elif command == "prepare":
                self.work = _agree(self.comm, self._prepare, data, original)
                self.sequence += 1
            elif command == "jobs":
                chunk = self._scatter(data)
                result = _agree(self.comm, self._apply, chunk)
                return self._gather(result)
        finally:
            self.busy = False

    def serve(self):
        while True:
            command, data = self.comm.bcast(None, root=0)
            if command == "stop":
                status, error = data
                if error:
                    raise RuntimeError(error)
                return status
            try:
                with redirect_stdout(sys.stderr):
                    self._step(command, data)
            except (RuntimeError, ValueError):
                # _agree or verify already raised on the coordinator. It may
                # retry an operation or end the run. Always receive its decision.
                continue

    def ordered(self, function, items, resources, potential, *, ids=None,
                q_points=False, pack_small=False):
        """Round-robin job IDs. Commit in global order only after a complete round."""
        from canvas.core.execution import _TRACE
        from canvas.potentials.workers import _potential_recipe

        recipe = None if potential is None else _potential_recipe(potential)
        if recipe is not None and recipe[0] == "mace":
            recipe = (*recipe, potential._calculator.head)
        concurrency = resources.get("q_workers", 1) if q_points else 1
        block = concurrency
        if q_points:
            if getattr(function, "__name__", "") == "_solve_mesh_job":
                # The solver keeps its Fourier block size and diagonalization
                # order. Probe the returned spectra before pooling more jobs.
                pack_small = True
            else:
                block *= 4
        payload = pickle.dumps((function, recipe, resources, concurrency), protocol=5)
        self.comm.bcast(("prepare", payload), root=0)
        self._step("prepare", payload, potential)
        stage = self.sequence
        target = function.func if isinstance(function, partial) else function
        name = getattr(target, "__qualname__", type(target).__name__)
        iterator = enumerate(items) if ids is None else zip(ids, items, strict=True)
        ranks = self.comm.size
        previous = -1
        while batch := list(islice(iterator, ranks * block)):
            if self.sequence != stage:
                raise RuntimeError("Interleaved MPI maps are not supported")
            groups = [[] for _ in range(ranks)]
            for index, item in batch:
                if index <= previous:
                    raise ValueError("MPI task IDs must be strictly increasing")
                previous = index
                groups[index % ranks].append((index, item))
            chunks = [pickle.dumps(group, protocol=5) for group in groups]
            self.comm.bcast(("jobs", None), root=0)
            packets = self._step("jobs", chunks)
            if pack_small:
                # Amortize thread-limit discovery and collective startup for
                # small request/reply pairs. Never merge the actual model or
                # eigensolver calls. Keep each rank's ID order and checkpoint
                # identity. Large eigenvector replies retain the original cap.
                if max(map(len, chunks + packets)) <= 16 * 1024:
                    block = max(block, 8)
                pack_small = False
            ordered = {}
            for rank, packet in enumerate(packets):
                rows = pickle.loads(packet)
                if [r[0] for r in rows] != [i for i, _ in groups[rank]]:
                    raise RuntimeError("MPI returned missing or misplaced task IDs")
                for index, value, pid, start, stop, thread in rows:
                    ordered[index] = value, pid, start, stop, thread
                _trace(kind="jobs", stage=stage, function=name, rank=rank,
                       ids=[r[0] for r in rows], ns=sum(r[4]-r[3] for r in rows),
                       sent=len(chunks[rank]), received=len(packet),
                       threads=len({r[5] for r in rows}), q_workers=concurrency)
            for index, _ in batch:
                value, pid, start, stop, thread = ordered[index]
                if _TRACE.get():
                    _TRACE.get()(dict(index=index, pid=pid, start_ns=start,
                                      stop_ns=stop, rank=index % ranks, stage=stage,
                                      thread=thread))
                yield value


def verify_files(paths):
    if current():
        current().check(_check_files, sorted(str(Path(p).resolve()) for p in paths))


def verify_deck(params, cell):
    if current():
        deck = pickle.dumps(params, protocol=5)
        snapshot = _snapshot(cell)
        current().check(_check_deck, (_structure_id(snapshot), deck), snapshot)


def run(function, /, *args, **kwargs):
    """Collective Python entry. Only rank zero receives scientific return values.

    Every process calls this once, on its main thread. A duplicate of WORLD
    belongs to this call. The caller retains ownership of MPI initialization
    and finalization. Non-root processes receive CLI exit codes or None.
    """
    if _STATE.get() is not None or not _launched():
        return function(*args, **kwargs)
    mpi = _binding()
    comm = mpi.COMM_WORLD.Dup()
    try:
        state = _Session(mpi, comm)
        with _peer_guard(state):
            token = _STATE.set(state)
            try:
                if comm.rank:
                    return state.serve()
                status, failure = None, None
                try:
                    result = function(*args, **kwargs)
                    if type(result) is int:
                        status = result
                    return result
                except BaseException as exc:
                    failure = f"Coordinator: {type(exc).__name__}: {exc}"
                    raise
                finally:
                    comm.bcast(("stop", (status, failure)), root=0)
            finally:
                _STATE.reset(token)
    finally:
        comm.Free()


def collective(function):
    """Keep public signatures while letting one rank own nested entry points."""
    @wraps(function)
    def entry(*args, **kwargs):
        return run(function, *args, **kwargs)

    return entry
