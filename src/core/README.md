# Structure, periodic geometry and execution

The core package supplies the structures and coordinate conventions used
by CANVAS tasks. Run a physical calculation through its public engine or
the [shared task interfaces](../cli/README.md). The core utilities below
can also be imported directly.

## Reusing a relaxed configuration

```python
from canvas import EAMPotential, Structure
from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import write_extxyz

cell = Structure.from_file("single_1.extxyz", backend="native")
potential = EAMPotential("CuNi.eam.alloy")
energy, forces, stress = potential.compute(cell)
i, j, images, delta, r = half_neighbors(
    cell.cartesian_coords, cell.lattice, cell.pbc, potential.cutoff
)
write_extxyz("checked.extxyz", [cell], [energy], [forces])
```

Use the [Cu Σ5 example](../../examples/segregation/README.md) to generate the
input. Energies are in eV, lengths in Å and forces in eV/Å. Check the
potential's species coverage and units before interpreting the result.

![Structure and site data — Check the cell and site constraints, run the task and verify the exported structure.](figures/core.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart LR
    A["POSCAR, ExtXYZ or Structure"] --> B["Check cell, species, PBC and masks"]
    B --> C["Build cells, select sites or enumerate periodic images"]
    C --> D["Evaluate a task or potential"]
    D --> E["Write coordinates, cell and optional labels"]
    E --> F["Reload and check coordinates, energy and forces"]
```

</details>

## Conventions

- [Structure](structure.py) stores lattice vectors as rows of $A$. An atom
  with fractional row $\mathbf s$ is at $\mathbf r=\mathbf s A$.
  Use `coords_are_cartesian=True` for Cartesian input. A true entry of
  `selective_mask` allows motion along the corresponding lattice vector.
  A true entry of `pbc` enables translations along that row.
  The standard constructor uses the [bundled implementation](../geometry/README.md).
  [Compatibility methods](structure_compat.py) also support explicitly
  requested PyStrukit conversion when the external package is installed.
- [StructureBuilder.make_supercell](builder.py) accepts three repeats or
  an invertible integer matrix $M$. It returns the supercell, primitive
  indices and translations. The new cell is $M A$ and the multiplicity is
  $|\det M|$. Open axes cannot be replicated or mixed.
- [AtomSelector](selector.py) combines species, one-based site expressions
  and Cartesian ranges. `select` returns zero-based indices. Commas form
  unions and semicolons separate channels in `resolve_groups`.
- [minimum_image](geometry.py) minimizes $\|\mathbf d+\mathbf n A\|$
  over integer shifts with zero entries on open axes. Use
  [half_neighbors](neighborlist.py) to enumerate all pairs and images
  within a cutoff. For shift $\mathbf n$, its displacement is
  $\mathbf d_{ij}=\mathbf r_j-\mathbf r_i+\mathbf n A$. Multiple images
  of one pair can contribute. A vector of atomic radii gives pair
  cutoffs $r_i+r_j$.
- [Symmetry](symmetry.py) obtains Cartesian operations from spglib and
  builds invariant second- and third-order elastic bases. The default
  `CrystalSymmetry` tolerance is $10^{-5}$ Å. [KPath](kpath.py) constructs
  reciprocal paths, Brillouin-zone geometry and format-specific exports.
  Specify the dimension when vacuum-based detection is ambiguous.
- [Execution](execution.py) validates CPU threads, worker counts and batch
  sizes before dispatch. The parent owns result ordering and checkpoints.

## Single-node execution

Add this section to a finite-displacement phonon deck and run
`canvas --run task.in` on a machine with at least two available cores.

```ini
[execution]
parallel_backend = auto
num_workers = 2
cpu_threads = 1
inference_batch = 2
```

Omit the section for one process and scalar inference. Explicit `serial`
requires one worker and `multiprocessing` requires at least two. A GPU stays
in one process. A positive batch width sets an upper bound on frames per call.
MACE can [split a graph batch](../potentials/README.md#independent-frames-and-total-virial).
Scalar backends can evaluate ordered chunks one frame at a time.

With `auto`, a local worker count above one provides a CPU budget. Small
MSD/VACF blocks and short fixed-population LJ window or VCSGC histories
can use the caller when starting a pool would dominate. For trajectories
the cutoffs are 65,536 direct frame-pair components (exclusive) or
524,288 padded FFT elements (inclusive). For histories the cutoff is
1,024 atom pairs times steps, summed over replicas. These heuristics
preserve the partition, sampling schedule and reduction order. Use
`multiprocessing` to require workers. A multi-rank launch still uses MPI.

An outer `execution_context` can reuse idle workers across module functions
and force, energy and stress maps. Reuse requires the same worker count,
thread budget and working directory. Only verified CPU MACE and built-in
LJ calculators can persist. A different calculator, a busy pool or a bound
solver with private state gets a separate pool. A failed map discards its
pool. Exiting the outer scope joins its workers. See the
stage four measurements (local archive `benchmark/parallel-validation/stage4-20261230/REPORT.md`).

| Work | Eligible parallel unit | Synchronization point |
| --- | --- | --- |
| Phonon, QHA, unfolding | Independent QHA volumes, signed displacements or independent reciprocal points | Complete pairs, volume boundaries, path ordering and full mesh integration |
| Anharmonic, TDEP, SSCHA | Force stencils, target q blocks, fixed stochastic samples | FC3 reconstruction and self-consistent updates |
| EOS, SOEC, TOEC, GSFE | Independent cells, strains and shifts | Only fixed-ion branches support batching |
| NEB and diffusion | Interior images, paths or independent curvature columns | Tangent, climbing and cell updates follow complete evaluation |
| Relaxation and tension | Independent starts or directions via `run_many` | A single optimization and loading history stay sequential |
| AKMC, MC, Crystor, free energy | Independent searches, candidates, replicas or windows | Preserve acceptance order, clocks, stopping rules and ranking |
| MD analysis, workflows | Offline atoms/replicas and independent DAG nodes | Preserve time origins, dependencies and per-node quotas |

Only eligible algorithm branches accept parallel requests. Protect Python
entry points with `if __name__ == "__main__":` when using spawn. Set
`cpu_threads` per process. The worker default is one, while an unconfigured
serial process retains its environment. The product of workers and threads
must fit CPU availability and any job allocation. Workflow nodes reserve
cores through their existing resource settings. A node does not create an
additional global worker pool. `observe_execution(callback)` records the
ordered job index, actual executing PID and monotonic start/stop times in ns.
An idle worker is not evidence of parallel computation.

## Native OpenMP kernels

Use the same resource section in a task file or the corresponding Python
context. Start with one process, two cores and one BLAS thread. For example,
set the environment before launching a new process.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
canvas --run task.in
```

```ini
[execution]
cpu_threads = 2
num_workers = 1
```

```python
from canvas.core.execution import execution_context

with execution_context({"cpu_threads": 2}):
    result = engine.run()  # an existing CPU engine
```

A budget of at least two enables size-dependent dispatch. With no explicit
budget or a budget of one, the original NumPy and serial C paths remain
available. Set `CANVAS_LJ_KERNEL=0` to keep the nonperiodic LJ pair loop
on NumPy. Other kernels are independent of this switch.
Thread counts are upper bounds. Dynamic scheduling may leave lanes idle.
Compare full task times on the target CPU before increasing the budget.

The first eligible call compiles the bundled sources and probes the library
in a child process. `CC` selects a compiler executable. Match the compiler
to the process runtime, e.g. GCC with PyTorch's GNU runtime or Intel icx
with Intel OpenMP. Apple Clang needs a compatible OpenMP dylib and the
command line tools. Compilation uses separate temporary files and an atomic
rename. The cache is under `$XDG_CACHE_HOME/canvas/native` or
`~/.cache/canvas/native`. `CANVAS_LJ_CACHE_DIR` overrides the location.
Use a private writable directory. The key includes sources, compiler flags,
compiler identity, architecture, Python ABI and OpenMP library identity.
The probe rejects incompatible libraries. No duplicate-runtime override
is needed. Missing compilers, unsupported runtime combinations or a
read-only cache leave the old algorithms usable. Enable INFO logging for
`canvas.core._native` to diagnose preflight. Computational failures propagate.

See the OpenMP report (local archive `benchmark/parallel-validation/stage2-20261229/REPORT.md`)
for single-node CPU timings, including slowdowns.

## MPI task distribution

Use a matching MPI launcher, library and optional `mpi4py` binding
(`pip install "canvas[mpi]"`). A normal single-process invocation needs
none of these. The tested launch uses MPICH on Linux with shared inputs.

```ini
[execution]
parallel_backend = mpi
num_workers = 1
cpu_threads = 2
q_workers = 1
```

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  mpiexec -n 2 canvas --run task.in
mpiexec -n 4 canvas --run task.json --resume
```

For the second example use a deck with one thread per rank on four CPUs.
The two decks must describe the same physical problem. The launcher
sets the number of processes. `auto` recognizes a multi-rank launch.
An explicit `mpi` checks the binding even for a single rank. Keep
`num_workers=1` and disable nested process pools. Use at least
MPI_THREAD_FUNNELED. Only the main thread issues MPI calls. The CPU budget
per rank defaults to OMP_NUM_THREADS or one. Affinity masks must allow
distinct CPU slots per host. Set process binding with the launcher.

The controller accepts supported CPU LJ and MACE branches of phonon,
QHA, anharmonic, unfolding, SSCHA, SOEC, TOEC, EOS, NEB and GSFE.
The branch restrictions for local workers also apply to multiple ranks.
The launcher does not split a single eigensolve or FFT. For phonon and
QHA, `q_workers` can schedule independent q blocks concurrently within
each rank. Omit it to inherit `CANVAS_Q_WORKERS` (default one). Keep
it at most `cpu_threads`. Each concurrent block gets one native thread.
Small meshes that fit in one matrix batch stay local.

Under MPI, both automatic and explicit launches tune message size within
the requested CPU allocation. A first round with requests and replies of
at most 16 KiB per rank allows up to eight small scalar LJ tasks or phonon
mesh blocks per rank in one transfer. Larger replies retain the initial
width. The Fourier blocks, evaluation order within each rank, and global
output order are preserved. The setup does not estimate the fastest rank
count or launch extra processes.

For independent MACE frames, a short final wave that would leave a rank
idle is shared as evenly as possible. For instance, eight frames with
`inference_batch=8` on two ranks use two graphs of four frames each.
Batch width remains an upper bound. Scalar inference stays scalar, and a
signed FC2 pair remains on its original rank. Benchmark the graph sizes
that fit the available memory. Each MPI process loads its own model.

All ranks enter the same CLI or Python request. For raw Python engines,
call `canvas.core.mpi.run(function, *args)` on every rank, with setup and
solver calls inside the function. Only rank zero receives scientific
results. The other ranks return None or the integer command status.
Run the same trusted wheel with the same working directory and visible
files. Workers reconstruct MACE from the checked model file. Rank zero
orders results by task ID, writes outputs and advances one workflow node
at a time. A node's CPU quota must accommodate the whole MPI world.
Set `CANVAS_MPI_TRACE=1` for rank ownership and thread evidence on stderr.

Finite differences commit whole signed pairs. Work in flight can repeat
after interruption. An explicit isotope mass list is part of the restart
identity. Start fresh if the previous checkpoint did not record that list.
An imported raw FC2 can still be used to study multiple isotope masses.
QHA retains volume-local FC2 checkpoints under
`<prefix>_qha_checkpoints/` and rebuilds thermal integrals from them.
On Linux with a shared PID namespace and readable procfs, each rank
observes the next local rank during the collective session. If that process
exits unexpectedly, the observer terminates its own rank without waiting
for another MPI call. The launcher may report a different nonzero status.
A slow calculation or a Python exception does not trigger this mechanism.
Retain a launcher time limit for setup, teardown, unavailable procfs,
stalled live processes and other hosts. Confirm termination before using
`--resume`. See the failure and timing checks (local archive `benchmark/parallel-validation/performance-20261230/REPORT.md`).
Distributed FFT and single-matrix
drivers are unavailable. Leave `CANVAS_MPI_FFT` and `CANVAS_MPI_MATRIX`
unset or zero.

Start the MCP service once outside mpiexec. On Linux with a sandbox and
MPICH gforker beside the Python executable, the server operator can set
`CANVAS_MCP_MPI_PROCS=2` for explicit MPI calculation requests. This is
a local CPU launch. See the MPI checks (local archive `benchmark/parallel-validation/stage3-20261230/REPORT.md`)
for tested configurations and the two-host validation boundary.

## File precision

Native `read_poscar` and `write_poscar` use VASP species blocks. Writing
can reorder interleaved species. Reapply nonperiodic boundaries explicitly
when using POSCAR. Native `read_extxyz` reads frame zero by default.
`write_extxyz` and `ExtXYZWriter` preserve atom order, the cell, PBC,
selective masks and optional fields. Cartesian coordinates use 16
significant digits. Lattice entries retain the historical eight-decimal
format when exact and otherwise use a round-trip representation. This
avoids switching the active periodic image across an EAM cutoff on reload.
Energy labels are rounded to eight decimals. Use the full-precision task
JSON or recompute the potential for quantitative comparisons.

See the same-coordinate LAMMPS checks (local archive `benchmark/interface_segregation_20261212/README.md`)
for adhesion and substitution examples. Other writers and third-party
conversions may use different precision. At an exact force discontinuity,
even a small coordinate change can switch the limiting force.

## Structure edits and physical labels

A cached calculation controller reads the current structure at each run.
Native POSCAR input wraps only periodic components when the dimension is
specified at load time. Set the dimension before loading a slab. Plain
`read_poscar()` keeps its three-dimensional convention. Explicit selective
dynamics flags must contain three valid components.

Use `cell.to_extxyz("frame.extxyz")` to preserve the available energy label.
Omitting energy on an unlabeled structure leaves it unknown. Pass
`energy=0.0` only for a measured zero. A replicated supercell drops source
energy, force and stress labels. Evaluate it again before training.

## Velocity round trips

Native velocity arrays use Å/fs. ExtXYZ exchange uses the declared
`velocity_unit`. The default writer multiplies by 100000 for m/s and the
reader divides by that same scale. For exact binary restart data preserve
the native checkpoint. A unit conversion through decimal text does not
guarantee bitwise recovery for every floating-point velocity.

For [screened property scans](../validation/README.md#screening-property-scans),
the coordinator checks each configuration before sending it to an ordered
force evaluator. Workers receive the original provider. A rejected frame
never enters the queue, though preceding work may already be running.
