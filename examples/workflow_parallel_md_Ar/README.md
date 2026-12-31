# workflow_parallel_md_Ar

```text
initial -> relax -> cold NVE
                 \-> hot NVT
```

Both MD branches read independent copies of the same relaxed structure.
They use different temperatures, ensembles and fixed seeds. With two allocated
CPU cores their worker lifetimes can overlap; no speedup is promised for short jobs.

All inputs are local. The 32-atom Ar cell uses the analytic Lennard-Jones
potential (epsilon=0.01032 eV, sigma=3.405 Angstrom, cutoff=5.0 Angstrom).
The cutoff is below half the shortest box length, including the strained cell.
These short runs test orchestration, structure inheritance and invocation
consistency. They do not establish thermal equilibrium or research convergence.

Run from this directory:

```sh
python run.py --check
python run.py
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --run workflow.json --resume
canvas --workflow-status workflow.json
```

Python contains its own CONFIG dictionary and does not read workflow.json.
Both definitions carry identical scientific settings. Python outputs go under
benchmark/workflow_examples/workflow_parallel_md_Ar/python;
JSON outputs use the sibling json
folder. Explicit --output-dir overrides the Python destination.

## Shared starting state

The additional [controlled JSON](controlled.json) and
[registered INI](controlled.in) requests use the same
[input velocities](../md_Ar/common.extxyz) for both nodes. Select
`workflow_parallel_md_Ar/controlled` in the
[paired launcher](../entry_points/README.md). The INI uses the registered
`[request]` representation of the graph.

This control bypasses the initial relaxation and preserves velocities.
The cold branch takes eight NVE steps. The hot branch takes eight
Nosé–Hoover chain steps at 15 K. Both use 0.25 fs steps. Check that the
initial velocities, trajectory histories and typed final structures agree.
The two slots exercise concurrent workers. The
comparison (external reference `../canvas++/runs/global-parity/r6/checks/flow04.json`)
includes API, INI, JSON, direct flags and MCP for both implementations.

To verify parameters or execute invocation comparisons from examples/:

```sh
python verify_workflows.py --case workflow_parallel_md_Ar
python verify_workflows.py --case workflow_parallel_md_Ar --compare
```

Verification keeps all logs, snapshots and reports under benchmark/.
PLOT.in controls PDF style; enabled native plots remain one property per file.
