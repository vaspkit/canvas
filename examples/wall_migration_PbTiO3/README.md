# Migration of a free 90° PbTiO₃ twin pair

From the CANVAS checkout with the trusted MACEField-MH-1 checkpoint at
`models/MACEField-MH-1.model`, run **one** of the following in a fresh
copy of the example. The model path is relative to the example directory.

```bash
cd examples/wall_migration_PbTiO3
canvas task.in
```

For the JSON and Python alternatives in this directory, use
`canvas --run task.json` or `python run.py`. The Python script imports
`run_ferroelectricity` and reads the same inputs. To run with direct flags, use

```bash
canvas --task ferroelectricity \
  --system.input-structure POSCAR --system.lattice-dim 3D \
  --system.output-prefix twin --system.resume-calc true \
  --potential.potential-type mace_field \
  --potential.potential-file ../../models/MACEField-MH-1.model \
  --potential.dataset-type pt_head --potential.tensor-dtype float64 \
  --potential.compute-device cpu --execution.cpu-threads 1 \
  --ferroelectricity.fe-mode wall_migration \
  --ferroelectricity.polar-reference reference.vasp \
  --ferroelectricity.wall-angle 90 --ferroelectricity.wall-axis 0 \
  --ferroelectricity.wall-periods '[12]' --ferroelectricity.wall-repeat '[1,1]' \
  --ferroelectricity.wall-center between --ferroelectricity.wall-pin false \
  --ferroelectricity.wall-motion pair --ferroelectricity.wall-stability auto \
  --ferroelectricity.wall-start start.vasp --ferroelectricity.wall-final final.vasp \
  --ferroelectricity.polar-displacement 0.001 \
  --ferroelectricity.switch-force-tol 0.0003 \
  --ferroelectricity.switch-images 3 --ferroelectricity.switch-steps 400
```

For MCP, use a client connected to `python -m canvas.mcp --root "$PWD"
--allow-execute --allow-operation ferroelectricity`. Put the model inside
the allowed working directory and use its local filename in the JSON
request. Call `execute_request` with that object as `request` and
`request_id` set to `polar`. The regression client (local archive `benchmark/polar/execute.py`)
shows the complete stdio exchange. The benchmark below runs all five routes.

## What is moving?

`POSCAR` is a polar five-atom cell with a = 3.90 Å and c = 4.15 Å.
`reference.vasp` is its centrosymmetric counterpart. The two adjacent
states of the (101) wall pair are the previously relaxed free endpoints (local archive `benchmark/validation_runs/wall-p0-1798506246349/REPORT.zh.md`).
Each contains 24 formula units and 120 mobile atoms. The four input
files retain the P0 site order. Keep the lattice and ordering unchanged.
Omit both wall filenames to relax newly built endpoints instead.

1. Check the zero-field bulk variants. Compute harmonic force constants
   with paired Cartesian displacements of ±0.001 Å. A negative or unresolved
   internal mode stops the calculation before the band is constructed.
2. Verify both supplied structures at 0.0003 eV/Å without further relaxation.
   Compare polar and Ti–O cage crossings to ensure that both walls move
   by one layer. Remove only the common rigid drift from the relative shift.
3. Check all 357 internal Γ modes per endpoint. Generating the two complete
   Hessians requires 1,440 displaced force evaluations. For an interrupted
   calculation repeat the same command. Keep the model path, inputs and
   prefix unchanged. Use a new directory for a different calculation.
4. Optimize three interior images with climbing-image NEB. The step budget
   is 400. Inspect `twin_ci_report.txt` and `twin_walls.dat`. Look for an
   interior maximum, a converged residual and two advancing wall centers.
   The two endpoints have almost equal energies, so subtract the initial
   energy from the peak, then divide by **twice** the single-wall area.

## Inspect the outputs

`twin_wall_stability.json` stores the signed Γ spectra, the lowest
Cartesian displacement pattern and the minimum Cartesian curvature.
`twin_ferroelectricity.json` adds the migration results on success.
`PLOT.in` controls the four separate PDFs for the wall profile, mean
wall energy, path energy and wall travel. The path plot reports meV
per periodic cell. The reported areal barrier is in mJ/m² per moving
wall. The wall excess energy is a different observable.

A positive Γ spectrum only certifies the tested fixed-cell subspace.
The band is a finite-image estimate for this model and geometry. No
unrestricted first-order saddle or size convergence is inferred.

From the project root, run the benchmark (local archive `benchmark/polar/wall_migration.py`)
with `python benchmark/run.py wall_migration --compute --output benchmark/wall-new`.
The benchmark uses fresh work directories and retains the first run's
checkpoints for the four restart checks.

## Reference run

The WSL2 record (local archive `benchmark/validation_runs/wall-ci-1798522485907/REPORT.zh.md`)
uses model SHA-256
`3e654f1cd043df8df68002f7d7eec626b3e9dce7763dedbbf3710188bff048d0`.
The parent variants have lowest internal frequencies of 2.03 THz.
The two walls are much softer at 0.19531 THz for either endpoint.
Both move 2.84 Å while the climbing image reaches 3.16 meV above
the initial state, or 1.14 mJ/m². The 44.76 mJ/m² mean excess energy
measures wall formation relative to strained bulk and must not be
read as a migration barrier.

| Entry | Execution in the retained run |
| --- | --- |
| INI | Full 72-step path optimization using the two completed endpoint IFC files |
| Direct CLI | Verified native restart |
| JSON | Verified native restart |
| MCP | Verified native restart with Bubblewrap |
| Python API | Verified native restart |

All five scientific JSON files agree byte for byte. The four rendered
PDFs per route match. MCP also retains its own receipt and replot data.
