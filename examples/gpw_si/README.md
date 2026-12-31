# Silicon GPW checks in CANVAS

Use a WSL2 Python environment with CANVAS and the separate `adonis`
package, NumPy and SciPy. Obtain the original `BASIS_MOLOPT` and
`GTH_POTENTIALS` files from the same CP2K release used as the independent
reference. Point `ADONIS` at the adonis checkout, `CANVAS` at this checkout and
`DATA` at the CP2K data directory. From a fresh working directory run

```sh
python -c 'import canvas, adonis; print(canvas.__file__, adonis.__file__)'
python "$ADONIS/benchmark/silicon.py"
cp "$CANVAS/examples/gpw_si/task.json" .
cp "$DATA/BASIS_MOLOPT" "$DATA/GTH_POTENTIALS" .
python -m canvas.cli --run task.json --validate-only
python -m canvas.cli --run task.json --result-data full --result-file result.json
```

The first command after file preparation checks the configuration, paths and
structure. It does not test SCF. Read the total cell energy in eV from
`data.tasks[0].scalars.energy` in `result.json`. The `arrays` field of that task
indexes Cartesian forces in eV/Å, tensile-positive stress in eV/Å³ and the
cell virial in eV in the NPZ sidecar. For small systems `--result-data full`
also places the arrays in `data.array_values`.

## Verify the interfaces

Use the frozen Si files generated above. The following commands retain the
task inputs, result receipts, trajectories and fresh endpoint calculations
under separate output directories. Each output directory must be new.

```sh
export CP2K_DATA_DIR="$DATA"
check_gpw_si() {
    python "$CANVAS/examples/gpw_si/verify.py" \
        --basis "$DATA/BASIS_MOLOPT" --pseudo "$DATA/GTH_POTENTIALS" \
        --cutoff 100 "$@"
}

check_gpw_si --inputs "$PWD" --out routes --modes single_point quick --routes python cli ini json mcp
check_gpw_si --out optical --structure "$PWD/optical.POSCAR" --modes positions --routes python cli ini json mcp
check_gpw_si --inputs "$PWD" --out relax --modes cell compact --routes python
check_gpw_si --inputs "$PWD" --out si16 --modes replay --max-step 0.2 --routes python
python "$ADONIS/benchmark/relax_paths.py" "$CANVAS/examples/gpw_si/verify.py" fixed positions
python "$ADONIS/benchmark/relax_paths.py" "$CANVAS/examples/gpw_si/verify.py" joint both
```

The single point uses `shift.POSCAR`. The `quick` route check uses
`ideal.POSCAR` with fixed lattice vectors. It can converge at the first
evaluation by symmetry and cannot validate a relaxation path. The optical control
uses opposite displacements of the two Si sublattices. The other commands
cover compressed and expanded cells at fixed fractional coordinates, displaced
Si16 at fixed cell, and the two staged Si8 trajectories. Single-stage L-BFGS
can encounter SCF failures on these Si8 inputs. The staged runner accepts
only the planned intermediate step limits. See the validation report (external reference `../adonis/VALIDATION_REPORT.md`)
for the actual paths. On convergence the driver reads `relaxed.vasp` and recomputes a cold single point
in `cold/`. At zero pressure the force threshold is 0.001 eV/Å and the
active stress threshold is 0.05 GPa. Cold and final evaluations must agree
to 0.00001 eV/atom, 0.0001 eV/Å per force component and 0.005 GPa per
stress component. The trajectory stores the cell virial as minus the volume
times the stress. The runner checks that fixed cell or fractional coordinates
stay fixed. Use `--structure PATH` in place of `--inputs DIR` to supply a
specific Si POSCAR for all selected modes.

The MCP test starts the CANVAS stdio server with one authorized operation
per workspace. Install both Python packages inside the worker environment.
On Linux, Bubblewrap must be available with user namespaces enabled.
The server's Python environment may differ from an interactive shell.
See the [MCP guide](../../src/mcp/README.md) if preflight fails.

These checks compare routes and reproducibility. The independent CP2K
comparison, grid convergence and derivative tests belong to the GPW project.
The example cutoff is a test setting. A Gamma-point Si8 result does not
establish k-point convergence or a bulk equilibrium lattice constant.

The verification driver needs Python 3.11 or newer for its working directory
context. Select `--optimizer cg`, `--optimizer fire` or the default L-BFGS
path, and optionally set `--max-step`. The single-point solver and tolerances
stay the same. For the WSL2 Si16 run use `--modes replay --max-step 0.2`.
For the Si8 tests see the recorded runs (external reference `../adonis/VALIDATION_REPORT.md`)
and reproduction notes (external reference `../adonis/README.md`). A nonzero exit from an
optimization requires inspection of the receipt and final geometry. A saved
structure alone does not certify convergence.

For a same-start comparison with the original CP2K GEO_OPT and CELL_OPT,
follow the Si8 path checks (external reference `../adonis/README.md`) in the adonis checkout.
They start at the raw geometries, check for negative curvature after relaxation
and compare periodic structures after mapping the lattice and sites. The
path analysis (external reference `../adonis/benchmark/path_audit/analysis.md`) explains why the
archived single-start procedures can converge to different local minima.

Use `--relax-steps` to specify a stage budget and `--force-tol` to check a
stricter maximum force on cold replay. The default limits are 100 steps
and 0.001 eV/Å. For the exact sequence of recoveries in the Si8 benchmark
use relax_paths.py (external reference `../adonis/benchmark/relax_paths.py`) and a fresh output
directory. Inspect the final stage even if a previous stage reached its limit.
